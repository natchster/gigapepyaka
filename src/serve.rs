use std::{
    convert::Infallible,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::{Arc, mpsc as std_mpsc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail};
use axum::{
    Json, Router,
    extract::{Path, State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

use crate::{
    batch::{BatchRequest, BatchRequestId, BatchResult, BatchSession, BatchToken},
    engine::{DEFAULT_EOS_TOKEN_ID, DEFAULT_PREFILL_CHUNK_SIZE, GigaChat4},
    speculation::SpeculationMode,
    tokenizer::{DEFAULT_REASONING, LocalTokenizer},
};

pub const DEFAULT_MAX_BATCH_SIZE: usize = 1;
pub const DEFAULT_MAX_QUEUE: usize = 8;
const COALESCING_WINDOW: Duration = Duration::from_millis(2);

const TOOL_CALLS_OPEN: &str = "<｜GCML｜tool_calls>";
const TOOL_CALLS_CLOSE: &str = "</｜GCML｜tool_calls>";
const INVOKE_OPEN: &str = "<｜GCML｜invoke";
const INVOKE_CLOSE: &str = "</｜GCML｜invoke>";
const PARAMETER_OPEN: &str = "<｜GCML｜parameter";
const PARAMETER_CLOSE: &str = "</｜GCML｜parameter>";

#[derive(Clone)]
pub struct ServeConfig {
    pub model: String,
    pub model_dir: PathBuf,
    pub host: IpAddr,
    pub port: u16,
    pub max_batch_size: usize,
    pub max_queue: usize,
}

pub fn run(config: ServeConfig) -> Result<()> {
    if config.model.trim().is_empty() {
        bail!("model logical ID must not be empty");
    }
    if config.port == 0 {
        bail!("port must be between 1 and 65535");
    }
    if !matches!(config.max_batch_size, 1 | 2 | 4) {
        bail!("max batch size must be one of 1, 2, or 4");
    }
    if config.max_queue == 0 {
        bail!("max queue must be greater than zero");
    }

    let (jobs_tx, jobs_rx) = std_mpsc::sync_channel(config.max_queue);
    let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
    let model_dir = config.model_dir.clone();
    let max_batch_size = config.max_batch_size;
    thread::Builder::new()
        .name("giga-mlx-worker".to_owned())
        .spawn(move || worker_main(&model_dir, jobs_rx, ready_tx, max_batch_size))
        .context("could not start the dedicated MLX worker thread")?;
    ready_rx
        .recv()
        .context("MLX worker exited during model initialization")?
        .map_err(|message| anyhow!(message))?;

    let backend = Arc::new(WorkerHandle { jobs: jobs_tx });
    let app = router(AppState {
        model: config.model.clone(),
        created: unix_seconds(),
        backend,
    });
    let address = SocketAddr::new(config.host, config.port);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("could not initialize the Tokio runtime")?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address)
            .await
            .with_context(|| format!("could not bind HTTP server at {address}"))?;
        let local_address = listener.local_addr()?;
        eprintln!("giga serve listening on http://{local_address}");
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .context("HTTP server failed")
    })
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[derive(Clone)]
struct AppState {
    model: String,
    created: u64,
    backend: Arc<dyn GenerationBackend>,
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(Arc::new(state))
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn ready(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"status": "ready", "model": state.model}))
}

#[derive(Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

fn model_object(state: &AppState) -> ModelObject {
    ModelObject {
        id: state.model.clone(),
        object: "model",
        created: state.created,
        owned_by: "local",
    }
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [model_object(&state)],
    }))
}

async fn get_model(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    if id != state.model {
        return ApiError::new(
            StatusCode::NOT_FOUND,
            format!("model '{id}' does not exist"),
            "model_not_found",
        )
        .into_response();
    }
    Json(model_object(&state)).into_response()
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    reasoning_effort: Option<String>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    min_p: Option<f64>,
    repetition_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    n: Option<usize>,
    logprobs: Option<bool>,
}

struct ValidatedChat {
    messages: Vec<Value>,
    tools: Vec<Value>,
    reasoning: bool,
    max_tokens: usize,
    stream: bool,
}

impl ChatRequest {
    fn validate(self, expected_model: &str) -> std::result::Result<ValidatedChat, ApiError> {
        if self.model != expected_model {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                format!("model '{}' does not exist", self.model),
                "model_not_found",
            ));
        }
        reject_sampling(&self)?;
        if self.n.is_some_and(|n| n != 1) {
            return Err(bad_request("only n=1 is supported"));
        }
        if self.logprobs == Some(true) {
            return Err(bad_request("logprobs are not supported"));
        }
        let max_tokens = match (self.max_tokens, self.max_completion_tokens) {
            (Some(legacy), Some(modern)) if legacy != modern => {
                return Err(bad_request(
                    "max_tokens and max_completion_tokens must match when both are set",
                ));
            }
            (Some(value), _) | (_, Some(value)) => value,
            (None, None) => 128,
        };
        if max_tokens == 0 {
            return Err(bad_request("max_tokens must be greater than zero"));
        }
        if self.messages.is_empty() {
            return Err(bad_request("messages must contain at least one message"));
        }
        let messages = self
            .messages
            .into_iter()
            .map(normalize_message)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let reasoning = reasoning_setting(self.chat_template_kwargs, self.reasoning_effort)?;
        Ok(ValidatedChat {
            messages,
            tools: self.tools,
            reasoning,
            max_tokens,
            stream: self.stream,
        })
    }
}

fn reject_sampling(request: &ChatRequest) -> std::result::Result<(), ApiError> {
    if request.temperature.is_some_and(|value| value != 0.0) {
        return Err(bad_request(
            "only temperature=0 is supported; nonzero sampling is not implemented",
        ));
    }
    if request.top_p.is_some_and(|value| value != 1.0) {
        return Err(bad_request(
            "only top_p=1 is supported; nucleus sampling is not implemented",
        ));
    }
    if request.top_k.is_some_and(|value| value != 0) {
        return Err(bad_request(
            "only top_k=0 is supported; top-k sampling is not implemented",
        ));
    }
    if request.min_p.is_some_and(|value| value != 0.0) {
        return Err(bad_request("min_p sampling is not implemented"));
    }
    if request.repetition_penalty.is_some_and(|value| value != 1.0) {
        return Err(bad_request("repetition_penalty is not implemented"));
    }
    if request.presence_penalty.is_some_and(|value| value != 0.0)
        || request.frequency_penalty.is_some_and(|value| value != 0.0)
    {
        return Err(bad_request("sampling penalties are not implemented"));
    }
    Ok(())
}

fn normalize_message(message: Value) -> std::result::Result<Value, ApiError> {
    let Value::Object(mut object) = message else {
        return Err(bad_request("each message must be an object"));
    };
    if !object.get("role").is_some_and(Value::is_string) {
        return Err(bad_request("each message requires a string role"));
    }
    let has_tool_calls = object
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    let role = object["role"].as_str().unwrap_or_default();
    match object.get("content") {
        Some(Value::String(_)) => {}
        Some(Value::Null) | None if role == "assistant" && has_tool_calls => {
            object.insert("content".to_owned(), Value::Null);
        }
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let Some(part) = part.as_object() else {
                    return Err(bad_request("message content parts must be objects"));
                };
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(bad_request("only text message content parts are supported"));
                }
                let Some(value) = part.get("text").and_then(Value::as_str) else {
                    return Err(bad_request(
                        "text content parts require a string text field",
                    ));
                };
                text.push_str(value);
            }
            object.insert("content".to_owned(), Value::String(text));
        }
        _ => {
            return Err(bad_request(
                "message content must be text, text parts, or null for an assistant tool call",
            ));
        }
    }
    Ok(Value::Object(object))
}

fn reasoning_setting(
    kwargs: Option<Value>,
    top_level_effort: Option<String>,
) -> std::result::Result<bool, ApiError> {
    let mut selected = None;
    let mut select = |value: bool| -> std::result::Result<(), ApiError> {
        if selected.is_some_and(|selected| selected != value) {
            return Err(bad_request("conflicting reasoning controls"));
        }
        selected = Some(value);
        Ok(())
    };
    if let Some(kwargs) = kwargs {
        let object = kwargs
            .as_object()
            .ok_or_else(|| bad_request("chat_template_kwargs must be an object"))?;
        for key in ["reasoning", "enable_thinking"] {
            if let Some(value) = object.get(key) {
                let value = value.as_bool().ok_or_else(|| {
                    bad_request(format!("chat_template_kwargs.{key} must be boolean"))
                })?;
                select(value)?;
            }
        }
        if let Some(value) = object.get("reasoning_effort") {
            select(parse_reasoning_effort(value)?)?;
        }
    }
    if let Some(value) = top_level_effort {
        select(parse_reasoning_effort(&Value::String(value))?)?;
    }
    Ok(selected.unwrap_or(DEFAULT_REASONING))
}

fn parse_reasoning_effort(value: &Value) -> std::result::Result<bool, ApiError> {
    match value.as_str() {
        Some("none") => Ok(false),
        Some("low" | "medium" | "high") => Ok(true),
        _ => Err(bad_request(
            "reasoning_effort must be none, low, medium, or high",
        )),
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    payload: std::result::Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match payload {
        Ok(request) => request,
        Err(error) => return bad_request(error.body_text()).into_response(),
    };
    let request = match request.validate(&state.model) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let stream = request.stream;
    let generation = GenerationRequest {
        messages: request.messages,
        tools: request.tools,
        reasoning: request.reasoning,
        max_tokens: request.max_tokens,
    };
    let events = match state.backend.start(generation) {
        Ok(events) => events,
        Err(error) => return error.into_response(),
    };
    let completion = CompletionIdentity {
        id: format!("chatcmpl-{}", uuid_like_id()),
        created: unix_seconds(),
        model: state.model.clone(),
    };
    if stream {
        streaming_response(events, completion).into_response()
    } else {
        non_streaming_response(events, completion).await
    }
}

struct CompletionIdentity {
    id: String,
    created: u64,
    model: String,
}

impl CompletionIdentity {
    fn chunk(&self, delta: Value, finish_reason: Option<&str>, usage: Option<Value>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        })
    }
}

async fn non_streaming_response(
    mut events: mpsc::Receiver<WorkerMessage>,
    completion: CompletionIdentity,
) -> Response {
    let mut prompt_tokens = 0;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            WorkerMessage::Started {
                prompt_tokens: count,
            } => prompt_tokens = count,
            WorkerMessage::Delta(ParsedDelta::Content(text)) => content.push_str(&text),
            WorkerMessage::Delta(ParsedDelta::Reasoning(text)) => reasoning.push_str(&text),
            WorkerMessage::Delta(ParsedDelta::ToolCall(call)) => {
                tool_calls.push(tool_call_object(tool_calls.len(), &completion.id, call));
            }
            WorkerMessage::Finished {
                completion_tokens,
                stopped_on_eos,
                timings,
                output_sha256,
            } => {
                let finish_reason = if !tool_calls.is_empty() {
                    "tool_calls"
                } else if stopped_on_eos {
                    "stop"
                } else {
                    "length"
                };
                let usage = usage(prompt_tokens, completion_tokens);
                let mut message = Map::new();
                message.insert("role".to_owned(), Value::String("assistant".to_owned()));
                message.insert(
                    "content".to_owned(),
                    if tool_calls.is_empty() || !content.is_empty() {
                        Value::String(content)
                    } else {
                        Value::Null
                    },
                );
                if !reasoning.is_empty() {
                    message.insert("reasoning_content".to_owned(), Value::String(reasoning));
                }
                if !tool_calls.is_empty() {
                    message.insert("tool_calls".to_owned(), Value::Array(tool_calls));
                }
                return Json(json!({
                    "id": completion.id,
                    "object": "chat.completion",
                    "created": completion.created,
                    "model": completion.model,
                    "choices": [{
                        "index": 0,
                        "message": Value::Object(message),
                        "finish_reason": finish_reason,
                    }],
                    "usage": usage,
                    "giga_timing": timings,
                    "giga_output_sha256": output_sha256,
                }))
                .into_response();
            }
            WorkerMessage::Failed(error) => return error.into_response(),
        }
    }
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "generation ended without a result",
        "generation_error",
    )
    .into_response()
}

fn streaming_response(
    events: mpsc::Receiver<WorkerMessage>,
    completion: CompletionIdentity,
) -> Sse<impl tokio_stream::Stream<Item = std::result::Result<Event, Infallible>>> {
    let initial = completion.chunk(json!({"role": "assistant", "content": ""}), None, None);
    let mut prompt_tokens = 0;
    let mut tool_count = 0;
    let stream = ReceiverStream::new(events).map(move |event| {
        let data = match event {
            WorkerMessage::Started {
                prompt_tokens: count,
            } => {
                prompt_tokens = count;
                return None;
            }
            WorkerMessage::Delta(ParsedDelta::Content(text)) => {
                completion.chunk(json!({"content": text}), None, None)
            }
            WorkerMessage::Delta(ParsedDelta::Reasoning(text)) => {
                completion.chunk(json!({"reasoning_content": text}), None, None)
            }
            WorkerMessage::Delta(ParsedDelta::ToolCall(call)) => {
                let index = tool_count;
                tool_count += 1;
                let call = tool_call_object(index, &completion.id, call);
                completion.chunk(json!({"tool_calls": [call]}), None, None)
            }
            WorkerMessage::Finished {
                completion_tokens,
                stopped_on_eos,
                ..
            } => {
                let reason = if tool_count > 0 {
                    "tool_calls"
                } else if stopped_on_eos {
                    "stop"
                } else {
                    "length"
                };
                completion.chunk(
                    json!({}),
                    Some(reason),
                    Some(usage(prompt_tokens, completion_tokens)),
                )
            }
            WorkerMessage::Failed(error) => error.body(),
        };
        Some(Ok(Event::default().data(data.to_string())))
    });
    let events = tokio_stream::iter([Some(Ok(Event::default().data(initial.to_string())))])
        .chain(stream)
        .filter_map(|event| event)
        .chain(tokio_stream::iter([Ok(Event::default().data("[DONE]"))]));
    Sse::new(events)
}

fn tool_call_object(index: usize, completion_id: &str, call: ParsedToolCall) -> Value {
    json!({
        "index": index,
        "id": format!("call_{}_{}", completion_id, index),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        }
    })
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn uuid_like_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let address = &nanos as *const u128 as usize;
    format!("{nanos:032x}{address:016x}")
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    code: &'static str,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>, code: &'static str) -> Self {
        Self {
            status,
            message: message.into(),
            code,
        }
    }

    fn body(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": if self.status.is_server_error() {
                    "server_error"
                } else {
                    "invalid_request_error"
                },
                "code": self.code,
            }
        })
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

fn bad_request(message: impl Into<String>) -> ApiError {
    ApiError::new(StatusCode::BAD_REQUEST, message, "invalid_request")
}

struct GenerationRequest {
    messages: Vec<Value>,
    tools: Vec<Value>,
    reasoning: bool,
    max_tokens: usize,
}

trait GenerationBackend: Send + Sync {
    fn start(
        &self,
        request: GenerationRequest,
    ) -> std::result::Result<mpsc::Receiver<WorkerMessage>, ApiError>;
}

struct WorkerHandle {
    jobs: std_mpsc::SyncSender<GenerationJob>,
}

struct GenerationJob {
    request: GenerationRequest,
    events: mpsc::Sender<WorkerMessage>,
    enqueued_at: Instant,
}

impl GenerationBackend for WorkerHandle {
    fn start(
        &self,
        request: GenerationRequest,
    ) -> std::result::Result<mpsc::Receiver<WorkerMessage>, ApiError> {
        let (events_tx, events_rx) = mpsc::channel(32);
        let job = GenerationJob {
            request,
            events: events_tx,
            enqueued_at: Instant::now(),
        };
        match self.jobs.try_send(job) {
            Ok(()) => Ok(events_rx),
            Err(std_mpsc::TrySendError::Full(_)) => Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "local generation queue is full; retry later",
                "queue_full",
            )),
            Err(std_mpsc::TrySendError::Disconnected(_)) => Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "local generation worker is unavailable",
                "worker_unavailable",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WorkerTimings {
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub template_seconds: f64,
    pub tokenization_seconds: f64,
    pub prefill_seconds: f64,
    pub ttft_seconds: f64,
    pub decode_seconds: f64,
    pub decode_tokens_per_second: f64,
    pub decode_tpot_seconds: Option<f64>,
    pub detokenization_seconds: f64,
    pub worker_round_trip_seconds: f64,
    /// Enqueue-to-processing delay, separate from the existing worker round trip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_seconds: Option<f64>,
}

enum WorkerMessage {
    Started {
        prompt_tokens: usize,
    },
    Delta(ParsedDelta),
    Finished {
        completion_tokens: usize,
        stopped_on_eos: bool,
        timings: WorkerTimings,
        output_sha256: String,
    },
    Failed(ApiError),
}

fn worker_main(
    model_dir: &PathBuf,
    jobs: std_mpsc::Receiver<GenerationJob>,
    ready: std_mpsc::SyncSender<std::result::Result<(), String>>,
    max_batch_size: usize,
) {
    let initialized = (|| -> Result<(GigaChat4, LocalTokenizer)> {
        let model = GigaChat4::load(model_dir)
            .with_context(|| format!("could not initialize model at {}", model_dir.display()))?;
        let tokenizer = LocalTokenizer::load(model.package())
            .context("could not load the local tokenizer and chat template")?;
        Ok((model, tokenizer))
    })();
    let (model, tokenizer) = match initialized {
        Ok(initialized) => {
            let _ = ready.send(Ok(()));
            initialized
        }
        Err(error) => {
            let _ = ready.send(Err(format!("{error:#}")));
            return;
        }
    };
    while let Ok(first) = jobs.recv() {
        if max_batch_size == 1 {
            run_generation(&model, &tokenizer, first);
            continue;
        }

        let mut cohort = vec![first];
        let deadline = Instant::now() + COALESCING_WINDOW;
        while cohort.len() < max_batch_size {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match jobs.recv_timeout(remaining) {
                Ok(job) => cohort.push(job),
                Err(std_mpsc::RecvTimeoutError::Timeout) => break,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        while cohort.len() < max_batch_size {
            match jobs.try_recv() {
                Ok(job) => cohort.push(job),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => break,
            }
        }
        run_generation_cohort(&model, &tokenizer, cohort);
    }
}

struct PreparedGeneration {
    request: GenerationRequest,
    events: mpsc::Sender<WorkerMessage>,
    enqueued_at: Instant,
    worker_start: Instant,
    prompt_ids: Vec<u32>,
    template_seconds: f64,
    tokenization_seconds: f64,
}

struct PreparationFailure {
    events: mpsc::Sender<WorkerMessage>,
    error: crate::tokenizer::TokenizerError,
}

fn prepare_generation(
    tokenizer: &LocalTokenizer,
    job: GenerationJob,
) -> std::result::Result<PreparedGeneration, PreparationFailure> {
    let GenerationJob {
        request,
        events,
        enqueued_at,
    } = job;
    let worker_start = Instant::now();
    let tokenized = (|| {
        let template_start = Instant::now();
        let rendered =
            tokenizer.render_messages(&request.messages, &request.tools, request.reasoning)?;
        let template_seconds = template_start.elapsed().as_secs_f64();
        let tokenization_start = Instant::now();
        let prompt_ids = tokenizer.encode(&rendered)?;
        let tokenization_seconds = tokenization_start.elapsed().as_secs_f64();
        Ok::<_, crate::tokenizer::TokenizerError>((
            prompt_ids,
            template_seconds,
            tokenization_seconds,
        ))
    })();
    match tokenized {
        Ok((prompt_ids, template_seconds, tokenization_seconds)) => Ok(PreparedGeneration {
            request,
            events,
            enqueued_at,
            worker_start,
            prompt_ids,
            template_seconds,
            tokenization_seconds,
        }),
        Err(error) => Err(PreparationFailure { events, error }),
    }
}

fn tokenization_failed(error: crate::tokenizer::TokenizerError) -> WorkerMessage {
    WorkerMessage::Failed(bad_request(format!(
        "could not render or tokenize the request: {error}"
    )))
}

#[derive(Clone, Copy)]
enum EventPolicy {
    Blocking,
    Nonblocking,
}

fn send_worker_message(
    events: &mpsc::Sender<WorkerMessage>,
    event: WorkerMessage,
    policy: EventPolicy,
) -> Result<()> {
    match policy {
        EventPolicy::Blocking => events
            .blocking_send(event)
            .map_err(|_| anyhow!("streaming client disconnected")),
        EventPolicy::Nonblocking => events.try_send(event).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => {
                anyhow!("streaming client cannot accept more events")
            }
            mpsc::error::TrySendError::Closed(_) => anyhow!("streaming client disconnected"),
        }),
    }
}

fn run_generation(model: &GigaChat4, tokenizer: &LocalTokenizer, job: GenerationJob) {
    let prepared = match prepare_generation(tokenizer, job) {
        Ok(prepared) => prepared,
        Err(failure) => {
            let _ = failure
                .events
                .blocking_send(tokenization_failed(failure.error));
            return;
        }
    };
    if prepared
        .events
        .blocking_send(WorkerMessage::Started {
            prompt_tokens: prepared.prompt_ids.len(),
        })
        .is_err()
    {
        return;
    }
    run_prepared_generation(model, tokenizer, prepared, EventPolicy::Blocking);
}

fn run_generation_cohort(model: &GigaChat4, tokenizer: &LocalTokenizer, jobs: Vec<GenerationJob>) {
    let mut prepared = Vec::with_capacity(jobs.len());
    for job in jobs {
        if job.events.is_closed() {
            continue;
        }
        match prepare_generation(tokenizer, job) {
            Ok(job) => {
                if job
                    .events
                    .try_send(WorkerMessage::Started {
                        prompt_tokens: job.prompt_ids.len(),
                    })
                    .is_err()
                {
                    continue;
                }
                prepared.push(job);
            }
            Err(failure) => {
                let _ = failure.events.try_send(tokenization_failed(failure.error));
            }
        }
    }
    if prepared.is_empty() {
        return;
    }

    let prompt_lengths = prepared
        .iter()
        .map(|job| job.prompt_ids.len())
        .collect::<Vec<_>>();
    if !can_pack_prompt_lengths(&prompt_lengths) {
        for job in prepared {
            run_prepared_generation(model, tokenizer, job, EventPolicy::Nonblocking);
        }
        return;
    }
    run_packed_cohort(model, tokenizer, prepared);
}

fn can_pack_prompt_lengths(lengths: &[usize]) -> bool {
    let Some((&first, remaining)) = lengths.split_first() else {
        return false;
    };
    remaining.iter().all(|&length| length == first)
}

struct BatchRequestState {
    job: PreparedGeneration,
    output_ids: Vec<u32>,
    decoded: String,
    detokenization_elapsed: Duration,
    parser: OutputParser,
}

impl BatchRequestState {
    fn new(job: PreparedGeneration) -> Self {
        let output_ids = Vec::with_capacity(job.request.max_tokens);
        let parser = OutputParser::new(job.request.reasoning);
        Self {
            job,
            output_ids,
            decoded: String::new(),
            detokenization_elapsed: Duration::ZERO,
            parser,
        }
    }
}

fn active_slot_ids<T>(slots: &[Option<T>]) -> Vec<BatchRequestId> {
    slots
        .iter()
        .enumerate()
        .filter_map(|(request_id, slot)| slot.is_some().then_some(request_id))
        .collect()
}

fn take_slot<T>(slots: &mut [Option<T>], request_id: BatchRequestId) -> Option<T> {
    slots.get_mut(request_id)?.take()
}

fn run_packed_cohort(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    prepared: Vec<PreparedGeneration>,
) {
    let requests = prepared
        .iter()
        .map(|job| {
            BatchRequest::new(
                job.prompt_ids.clone(),
                job.request.max_tokens,
                DEFAULT_EOS_TOKEN_ID,
            )
        })
        .collect::<Vec<_>>();
    let mut slots = prepared
        .into_iter()
        .map(|job| Some(BatchRequestState::new(job)))
        .collect::<Vec<_>>();
    let mut session = match model.new_batch_session(
        &requests,
        DEFAULT_PREFILL_CHUNK_SIZE,
        SpeculationMode::Off,
    ) {
        Ok(session) => session,
        Err(error) => {
            fail_batch_slots(&mut slots, &error);
            return;
        }
    };

    if let Err(error) = cancel_closed_batch_requests(&mut session, &mut slots) {
        fail_batch_slots(&mut slots, &error);
        return;
    }
    if session.is_finished() {
        return;
    }
    if let Err(error) = session.prefill(model) {
        fail_batch_slots(&mut slots, &error);
        return;
    }

    while !session.is_finished() {
        if let Err(error) = cancel_closed_batch_requests(&mut session, &mut slots) {
            fail_batch_slots(&mut slots, &error);
            return;
        }
        if session.is_finished() {
            break;
        }
        let step = match session.decode_step(model) {
            Ok(step) => step,
            Err(error) => {
                fail_batch_slots(&mut slots, &error);
                return;
            }
        };

        for BatchToken { request_id, token } in step.emitted {
            let Some(state) = slots.get_mut(request_id).and_then(Option::as_mut) else {
                continue;
            };
            let result = append_batch_token(tokenizer, state, token)
                .and_then(|deltas| emit_batch_deltas(state, deltas));
            match result {
                Ok(()) => {}
                Err(BatchSlotError::Send) => {
                    if let Err(error) = cancel_batch_slot(&mut session, &mut slots, request_id) {
                        fail_batch_slots(&mut slots, &error);
                        return;
                    }
                }
                Err(BatchSlotError::Generation(error)) => {
                    if let Some(state) = slots.get(request_id).and_then(Option::as_ref) {
                        let _ = state
                            .job
                            .events
                            .try_send(WorkerMessage::Failed(ApiError::new(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("generation failed: {error:#}"),
                                "generation_error",
                            )));
                    }
                    if let Err(error) = cancel_batch_slot(&mut session, &mut slots, request_id) {
                        fail_batch_slots(&mut slots, &error);
                        return;
                    }
                }
            }
        }
        for request_id in step.completed {
            if slots.get(request_id).is_none_or(Option::is_none) {
                continue;
            }
            let result = session
                .results()
                .iter()
                .find(|result| result.request_id == request_id)
                .cloned();
            let Some(result) = result else {
                let error = anyhow!("batch core completed slot {request_id} without a result");
                fail_batch_slots(&mut slots, &error);
                return;
            };
            complete_batch_request(&mut slots, request_id, result);
        }
    }
}

fn cancel_closed_batch_requests(
    session: &mut BatchSession,
    slots: &mut [Option<BatchRequestState>],
) -> Result<()> {
    for request_id in active_slot_ids(slots) {
        let closed = slots[request_id]
            .as_ref()
            .is_none_or(|state| state.job.events.is_closed());
        if closed {
            cancel_batch_slot(session, slots, request_id)?;
        }
    }
    Ok(())
}

fn cancel_batch_slot(
    session: &mut BatchSession,
    slots: &mut [Option<BatchRequestState>],
    request_id: BatchRequestId,
) -> Result<()> {
    if session.active_request_ids().contains(&request_id) {
        session.cancel(request_id)?;
    }
    take_slot(slots, request_id);
    Ok(())
}

fn append_batch_token(
    tokenizer: &LocalTokenizer,
    state: &mut BatchRequestState,
    token: u32,
) -> std::result::Result<Vec<ParsedDelta>, BatchSlotError> {
    state.output_ids.push(token);
    let detokenization_start = Instant::now();
    let current = tokenizer
        .decode(&state.output_ids)
        .map_err(|error| anyhow!("could not decode generated token IDs: {error}"))
        .map_err(BatchSlotError::Generation)?;
    state.detokenization_elapsed += detokenization_start.elapsed();
    let suffix = current
        .strip_prefix(&state.decoded)
        .ok_or_else(|| {
            anyhow!(
                "tokenizer output was not incremental at token {}",
                state.output_ids.len()
            )
        })
        .map_err(BatchSlotError::Generation)?;
    let deltas = state.parser.push(suffix);
    state.decoded = current;
    Ok(deltas)
}

fn emit_batch_deltas(
    state: &mut BatchRequestState,
    deltas: Vec<ParsedDelta>,
) -> std::result::Result<(), BatchSlotError> {
    for delta in deltas {
        state
            .job
            .events
            .try_send(WorkerMessage::Delta(delta))
            .map_err(|_| BatchSlotError::Send)?;
    }
    Ok(())
}

enum BatchSlotError {
    Send,
    Generation(anyhow::Error),
}

fn complete_batch_request(
    slots: &mut [Option<BatchRequestState>],
    request_id: BatchRequestId,
    result: BatchResult,
) {
    let Some(mut state) = take_slot(slots, request_id) else {
        return;
    };
    let final_deltas = state.parser.finish();
    if emit_batch_deltas(&mut state, final_deltas).is_err() {
        return;
    }
    let output_tokens = state.output_ids.len();
    let prefill_seconds = result.prefill_seconds.unwrap_or_default();
    let timings = WorkerTimings {
        prompt_tokens: state.job.prompt_ids.len(),
        output_tokens,
        template_seconds: state.job.template_seconds,
        tokenization_seconds: state.job.tokenization_seconds,
        prefill_seconds,
        ttft_seconds: result
            .time_to_first_token_seconds
            .unwrap_or(prefill_seconds),
        decode_seconds: result.decode_seconds.unwrap_or_default(),
        decode_tokens_per_second: result.decode_tokens_per_second.unwrap_or_default(),
        decode_tpot_seconds: result.time_per_output_token_seconds,
        detokenization_seconds: state.detokenization_elapsed.as_secs_f64(),
        worker_round_trip_seconds: state.job.worker_start.elapsed().as_secs_f64(),
        queue_seconds: Some(
            state
                .job
                .worker_start
                .checked_duration_since(state.job.enqueued_at)
                .unwrap_or(Duration::ZERO)
                .as_secs_f64(),
        ),
    };
    let _ = state.job.events.try_send(WorkerMessage::Finished {
        completion_tokens: output_tokens,
        stopped_on_eos: result.stopped_on_eos,
        timings,
        output_sha256: crate::bench::token_ids_sha256(&state.output_ids),
    });
}

fn drain_slots<T>(slots: &mut [Option<T>]) -> Vec<(BatchRequestId, T)> {
    active_slot_ids(slots)
        .into_iter()
        .filter_map(|request_id| take_slot(slots, request_id).map(|slot| (request_id, slot)))
        .collect()
}

fn fail_batch_slots(slots: &mut [Option<BatchRequestState>], error: &anyhow::Error) {
    for (_, state) in drain_slots(slots) {
        let _ = state
            .job
            .events
            .try_send(WorkerMessage::Failed(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("generation failed: {error:#}"),
                "generation_error",
            )));
    }
}

fn run_prepared_generation(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    prepared: PreparedGeneration,
    policy: EventPolicy,
) {
    let PreparedGeneration {
        request,
        events,
        enqueued_at,
        worker_start,
        prompt_ids,
        template_seconds,
        tokenization_seconds,
    } = prepared;
    if matches!(policy, EventPolicy::Nonblocking) && events.is_closed() {
        return;
    }

    let mut output_ids = Vec::with_capacity(request.max_tokens);
    let mut decoded = String::new();
    let mut detokenization_elapsed = Duration::ZERO;
    let mut parser = OutputParser::new(request.reasoning);
    let emit = |deltas: Vec<ParsedDelta>| -> Result<()> {
        if matches!(policy, EventPolicy::Nonblocking) && events.is_closed() {
            return Err(anyhow!("streaming client disconnected"));
        }
        for delta in deltas {
            send_worker_message(&events, WorkerMessage::Delta(delta), policy)?;
        }
        Ok(())
    };
    let generated = model.generate_with_callback(
        &prompt_ids,
        request.max_tokens,
        DEFAULT_EOS_TOKEN_ID,
        DEFAULT_PREFILL_CHUNK_SIZE,
        |token| {
            output_ids.push(token);
            let detokenization_start = Instant::now();
            let current = tokenizer
                .decode(&output_ids)
                .map_err(|error| anyhow!("could not decode generated token IDs: {error}"))?;
            detokenization_elapsed += detokenization_start.elapsed();
            let suffix = current.strip_prefix(&decoded).ok_or_else(|| {
                anyhow!(
                    "tokenizer output was not incremental at token {}",
                    output_ids.len()
                )
            })?;
            let deltas = parser.push(suffix);
            decoded = current;
            emit(deltas)
        },
    );
    match generated {
        Ok(result) => {
            if emit(parser.finish()).is_err() {
                return;
            }
            let output_tokens = result.output_ids.len();
            let decode_steps = output_tokens.saturating_sub(1);
            let timings = WorkerTimings {
                prompt_tokens: prompt_ids.len(),
                output_tokens,
                template_seconds,
                tokenization_seconds,
                prefill_seconds: result.prefill_seconds,
                ttft_seconds: result.prefill_seconds,
                decode_seconds: result.decode_seconds,
                decode_tokens_per_second: result.decode_tokens_per_second,
                decode_tpot_seconds: (decode_steps > 0)
                    .then_some(result.decode_seconds / decode_steps as f64),
                detokenization_seconds: detokenization_elapsed.as_secs_f64(),
                worker_round_trip_seconds: worker_start.elapsed().as_secs_f64(),
                queue_seconds: Some(
                    worker_start
                        .checked_duration_since(enqueued_at)
                        .unwrap_or(Duration::ZERO)
                        .as_secs_f64(),
                ),
            };
            let _ = send_worker_message(
                &events,
                WorkerMessage::Finished {
                    completion_tokens: output_tokens,
                    stopped_on_eos: result.stopped_on_eos,
                    timings,
                    output_sha256: crate::bench::token_ids_sha256(&result.output_ids),
                },
                policy,
            );
        }
        Err(error) => {
            let _ = send_worker_message(
                &events,
                WorkerMessage::Failed(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("generation failed: {error:#}"),
                    "generation_error",
                )),
                policy,
            );
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedToolCall {
    name: String,
    arguments: String,
}

struct OutputParser {
    in_think: bool,
    pending: String,
    tool_buffer: Option<String>,
}

impl OutputParser {
    fn new(reasoning: bool) -> Self {
        Self {
            in_think: reasoning,
            pending: String::new(),
            tool_buffer: None,
        }
    }

    fn push(&mut self, text: &str) -> Vec<ParsedDelta> {
        self.pending.push_str(text);
        let mut output = Vec::new();
        loop {
            if let Some(buffer) = &mut self.tool_buffer {
                buffer.push_str(&self.pending);
                self.pending.clear();
                if let Some(end) = buffer.find(TOOL_CALLS_CLOSE) {
                    let end = end + TOOL_CALLS_CLOSE.len();
                    let remainder = buffer[end..].to_owned();
                    let raw = buffer[..end].to_owned();
                    match parse_gcml_block(&raw) {
                        Ok(calls) if !calls.is_empty() => {
                            output.extend(calls.into_iter().map(ParsedDelta::ToolCall));
                        }
                        _ => push_nonempty(&mut output, ParsedDelta::Content(raw)),
                    }
                    self.tool_buffer = None;
                    self.pending = remainder;
                    continue;
                }
                return output;
            }
            if self.in_think {
                if let Some(end) = self.pending.find("</think>") {
                    let reasoning = self.pending[..end].to_owned();
                    self.pending.drain(..end + "</think>".len());
                    self.in_think = false;
                    push_nonempty(&mut output, ParsedDelta::Reasoning(reasoning));
                    continue;
                }
                let safe = safe_text_len(&self.pending, &["</think>"]);
                let reasoning = self.pending.drain(..safe).collect::<String>();
                push_nonempty(&mut output, ParsedDelta::Reasoning(reasoning));
                return output;
            }

            let think = self.pending.find("<think>");
            let tools = self.pending.find(TOOL_CALLS_OPEN);
            let marker = match (think, tools) {
                (Some(think), Some(tools)) if think < tools => Some((think, "<think>")),
                (Some(_), Some(tools)) => Some((tools, TOOL_CALLS_OPEN)),
                (Some(think), None) => Some((think, "<think>")),
                (None, Some(tools)) => Some((tools, TOOL_CALLS_OPEN)),
                (None, None) => None,
            };
            if let Some((start, marker)) = marker {
                let content = self.pending.drain(..start).collect::<String>();
                self.pending.drain(..marker.len());
                push_nonempty(&mut output, ParsedDelta::Content(content));
                if marker == "<think>" {
                    self.in_think = true;
                } else {
                    self.tool_buffer = Some(TOOL_CALLS_OPEN.to_owned());
                }
                continue;
            }
            let safe = safe_text_len(&self.pending, &["<think>", TOOL_CALLS_OPEN]);
            let content = self.pending.drain(..safe).collect::<String>();
            push_nonempty(&mut output, ParsedDelta::Content(content));
            return output;
        }
    }

    fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut output = Vec::new();
        if let Some(mut buffer) = self.tool_buffer.take() {
            buffer.push_str(&self.pending);
            push_nonempty(&mut output, ParsedDelta::Content(buffer));
        } else if self.in_think {
            push_nonempty(
                &mut output,
                ParsedDelta::Reasoning(std::mem::take(&mut self.pending)),
            );
        } else {
            push_nonempty(
                &mut output,
                ParsedDelta::Content(std::mem::take(&mut self.pending)),
            );
        }
        output
    }
}

fn push_nonempty(output: &mut Vec<ParsedDelta>, delta: ParsedDelta) {
    let empty = match &delta {
        ParsedDelta::Reasoning(text) | ParsedDelta::Content(text) => text.is_empty(),
        ParsedDelta::ToolCall(_) => false,
    };
    if !empty {
        output.push(delta);
    }
}

fn safe_text_len(text: &str, markers: &[&str]) -> usize {
    let mut safe = text.len();
    for marker in markers {
        for length in 1..marker.len() {
            if length <= text.len()
                && text.is_char_boundary(text.len() - length)
                && marker.is_char_boundary(length)
                && text.ends_with(&marker[..length])
            {
                safe = safe.min(text.len() - length);
            }
        }
    }
    safe
}

fn parse_gcml_block(block: &str) -> std::result::Result<Vec<ParsedToolCall>, String> {
    let inner = block
        .strip_prefix(TOOL_CALLS_OPEN)
        .and_then(|block| block.strip_suffix(TOOL_CALLS_CLOSE))
        .ok_or_else(|| "missing GCML tool_calls wrapper".to_owned())?;
    let mut cursor = 0;
    let mut calls = Vec::new();
    while cursor < inner.len() {
        skip_whitespace(inner, &mut cursor);
        if cursor == inner.len() {
            break;
        }
        if !inner[cursor..].starts_with(INVOKE_OPEN) {
            return Err("unexpected text between GCML invocations".to_owned());
        }
        let header_end = inner[cursor..]
            .find('>')
            .map(|index| cursor + index)
            .ok_or_else(|| "unterminated GCML invoke header".to_owned())?;
        let header = &inner[cursor + INVOKE_OPEN.len()..header_end];
        let name = gcml_attribute(header, "name")?;
        let close = inner[header_end + 1..]
            .find(INVOKE_CLOSE)
            .map(|index| header_end + 1 + index)
            .ok_or_else(|| "unterminated GCML invocation".to_owned())?;
        let arguments = parse_gcml_arguments(&inner[header_end + 1..close])?;
        calls.push(ParsedToolCall {
            name,
            arguments: serde_json::to_string(&arguments).map_err(|error| error.to_string())?,
        });
        cursor = close + INVOKE_CLOSE.len();
    }
    Ok(calls)
}

fn parse_gcml_arguments(input: &str) -> std::result::Result<Map<String, Value>, String> {
    let mut arguments = Map::new();
    let mut cursor = 0;
    while cursor < input.len() {
        skip_whitespace(input, &mut cursor);
        if cursor == input.len() {
            break;
        }
        if !input[cursor..].starts_with(PARAMETER_OPEN) {
            return Err("unexpected text in GCML invocation".to_owned());
        }
        let header_end = input[cursor..]
            .find('>')
            .map(|index| cursor + index)
            .ok_or_else(|| "unterminated GCML parameter header".to_owned())?;
        let header = &input[cursor + PARAMETER_OPEN.len()..header_end];
        let name = gcml_attribute(header, "name")?;
        let string = match gcml_attribute(header, "string")?.as_str() {
            "true" => true,
            "false" => false,
            _ => return Err("GCML parameter string must be true or false".to_owned()),
        };
        let close = input[header_end + 1..]
            .find(PARAMETER_CLOSE)
            .map(|index| header_end + 1 + index)
            .ok_or_else(|| "unterminated GCML parameter".to_owned())?;
        let raw = &input[header_end + 1..close];
        let value = if string {
            Value::String(raw.to_owned())
        } else {
            serde_json::from_str(raw)
                .map_err(|error| format!("invalid non-string GCML parameter: {error}"))?
        };
        arguments.insert(name, value);
        cursor = close + PARAMETER_CLOSE.len();
    }
    Ok(arguments)
}

fn gcml_attribute(header: &str, name: &str) -> std::result::Result<String, String> {
    let needle = format!("{name}=\"");
    let start = header
        .find(&needle)
        .map(|index| index + needle.len())
        .ok_or_else(|| format!("GCML attribute {name} is missing"))?;
    let end = header[start..]
        .find('"')
        .map(|index| start + index)
        .ok_or_else(|| format!("GCML attribute {name} is unterminated"))?;
    let value = &header[start..end];
    if value.is_empty() {
        return Err(format!("GCML attribute {name} must not be empty"));
    }
    Ok(value.to_owned())
}

fn skip_whitespace(text: &str, cursor: &mut usize) {
    while let Some(character) = text[*cursor..].chars().next() {
        if !character.is_whitespace() {
            break;
        }
        *cursor += character.len_utf8();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    struct MockBackend {
        request: Mutex<Option<GenerationRequest>>,
        events: Vec<WorkerMessage>,
    }

    impl GenerationBackend for MockBackend {
        fn start(
            &self,
            request: GenerationRequest,
        ) -> std::result::Result<mpsc::Receiver<WorkerMessage>, ApiError> {
            *self.request.lock().unwrap() = Some(request);
            let (tx, rx) = mpsc::channel(32);
            for event in self.events.drain_clone() {
                tx.try_send(event).unwrap();
            }
            drop(tx);
            Ok(rx)
        }
    }

    trait DrainClone {
        fn drain_clone(&self) -> Vec<WorkerMessage>;
    }

    impl DrainClone for Vec<WorkerMessage> {
        fn drain_clone(&self) -> Vec<WorkerMessage> {
            let mut result = Vec::new();
            for event in self {
                result.push(match event {
                    WorkerMessage::Started { prompt_tokens } => WorkerMessage::Started {
                        prompt_tokens: *prompt_tokens,
                    },
                    WorkerMessage::Delta(delta) => WorkerMessage::Delta(delta.clone()),
                    WorkerMessage::Finished {
                        completion_tokens,
                        stopped_on_eos,
                        timings,
                        output_sha256,
                    } => WorkerMessage::Finished {
                        completion_tokens: *completion_tokens,
                        stopped_on_eos: *stopped_on_eos,
                        timings: *timings,
                        output_sha256: output_sha256.clone(),
                    },
                    WorkerMessage::Failed(error) => WorkerMessage::Failed(ApiError::new(
                        error.status,
                        error.message.clone(),
                        error.code,
                    )),
                });
            }
            result
        }
    }

    fn test_timings() -> WorkerTimings {
        WorkerTimings {
            prompt_tokens: 19,
            output_tokens: 7,
            template_seconds: 0.001,
            tokenization_seconds: 0.002,
            prefill_seconds: 0.5,
            ttft_seconds: 0.5,
            decode_seconds: 0.3,
            decode_tokens_per_second: 20.0,
            decode_tpot_seconds: Some(0.05),
            detokenization_seconds: 0.003,
            worker_round_trip_seconds: 0.806,
            queue_seconds: Some(0.01),
        }
    }

    fn test_app(events: Vec<WorkerMessage>) -> (Router, Arc<MockBackend>) {
        let backend = Arc::new(MockBackend {
            request: Mutex::new(None),
            events,
        });
        let app = router(AppState {
            model: "local/gigachat".to_owned(),
            created: 123,
            backend: backend.clone(),
        });
        (app, backend)
    }

    async fn body(response: Response) -> Value {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn generation_request() -> GenerationRequest {
        GenerationRequest {
            messages: Vec::new(),
            tools: Vec::new(),
            reasoning: false,
            max_tokens: 1,
        }
    }

    #[test]
    fn bounded_worker_queue_rejects_overload_and_worker_disconnect() {
        let (jobs, pending) = std_mpsc::sync_channel(1);
        let backend = WorkerHandle { jobs };
        let _first = backend.start(generation_request()).unwrap();
        let error = match backend.start(generation_request()) {
            Err(error) => error,
            Ok(_) => panic!("a full queue must reject admission"),
        };
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "queue_full");
        drop(pending);
        let error = match backend.start(generation_request()) {
            Err(error) => error,
            Ok(_) => panic!("a disconnected worker must reject admission"),
        };
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, "worker_unavailable");
    }

    #[test]
    fn cohort_prompt_lengths_select_packed_or_exact_serial_execution() {
        assert!(can_pack_prompt_lengths(&[19]));
        assert!(can_pack_prompt_lengths(&[19, 19]));
        assert!(can_pack_prompt_lengths(&[19, 19, 19, 19]));
        assert!(!can_pack_prompt_lengths(&[19, 20]));
        assert!(!can_pack_prompt_lengths(&[19, 19, 20, 19]));
        assert!(!can_pack_prompt_lengths(&[]));
    }

    #[test]
    fn early_completion_removes_only_the_finished_slot() {
        let mut slots = [Some("first"), Some("second"), Some("third")];
        assert_eq!(take_slot(&mut slots, 1), Some("second"));
        assert_eq!(active_slot_ids(&slots), [0, 2]);
        assert_eq!(take_slot(&mut slots, 1), None);
        assert_eq!(slots, [Some("first"), None, Some("third")]);
    }

    #[test]
    fn cancellation_does_not_disturb_peer_slots() {
        let mut slots = [Some("first"), Some("second"), Some("third")];
        assert_eq!(take_slot(&mut slots, 0), Some("first"));
        assert_eq!(active_slot_ids(&slots), [1, 2]);
        assert_eq!(slots[1], Some("second"));
        assert_eq!(slots[2], Some("third"));
    }

    #[test]
    fn cohort_failure_drains_only_unresolved_requests() {
        let mut slots = [Some("active"), None, Some("also active"), None];
        let failed = drain_slots(&mut slots);
        assert_eq!(failed, [(0, "active"), (2, "also active")]);
        assert!(active_slot_ids(&slots).is_empty());
        slots[1] = Some("later job");
        assert_eq!(active_slot_ids(&slots), [1]);
    }

    #[test]
    fn worker_timings_deserialize_without_queue_seconds() {
        let mut value = serde_json::to_value(test_timings()).unwrap();
        value.as_object_mut().unwrap().remove("queue_seconds");
        let timings: WorkerTimings = serde_json::from_value(value).unwrap();
        assert_eq!(timings.queue_seconds, None);
    }

    #[tokio::test]
    async fn health_ready_and_model_routes_expose_only_the_logical_model() {
        let (app, _) = test_app(vec![]);
        for path in ["/health", "/ready"] {
            let response = app
                .clone()
                .oneshot(Request::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        let response = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let listed = body(response).await;
        assert_eq!(listed["data"][0]["id"], "local/gigachat");
        assert_eq!(listed["data"][0]["owned_by"], "local");

        let response = app
            .clone()
            .oneshot(
                Request::get("/v1/models/local%2Fgigachat")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(body(response).await["id"], "local/gigachat");
        let response = app
            .oneshot(
                Request::get("/v1/models/other")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn non_streaming_response_has_openai_shape_reasoning_tools_and_usage() {
        let (app, backend) = test_app(vec![
            WorkerMessage::Started { prompt_tokens: 19 },
            WorkerMessage::Delta(ParsedDelta::Reasoning("Думаю.".to_owned())),
            WorkerMessage::Delta(ParsedDelta::Content("Проверю.".to_owned())),
            WorkerMessage::Delta(ParsedDelta::ToolCall(ParsedToolCall {
                name: "weather".to_owned(),
                arguments: "{\"city\":\"Москва\"}".to_owned(),
            })),
            WorkerMessage::Finished {
                completion_tokens: 7,
                stopped_on_eos: true,
                timings: test_timings(),
                output_sha256: "abc123".to_owned(),
            },
        ]);
        let payload = json!({
            "model": "local/gigachat",
            "messages": [{"role": "user", "content": "Погода?"}],
            "tools": [{"type": "function", "function": {"name": "weather"}}],
            "max_completion_tokens": 7,
            "chat_template_kwargs": {"enable_thinking": true},
            "temperature": 0
        });
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response = body(response).await;
        assert_eq!(response["object"], "chat.completion");
        assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            response["choices"][0]["message"]["reasoning_content"],
            "Думаю."
        );
        assert_eq!(
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Москва\"}"
        );
        assert_eq!(response["usage"]["total_tokens"], 26);
        assert_eq!(response["giga_timing"]["worker_round_trip_seconds"], 0.806);
        assert_eq!(response["giga_timing"]["queue_seconds"], 0.01);
        assert_eq!(response["giga_output_sha256"], "abc123");
        let request = backend.request.lock().unwrap();
        let request = request.as_ref().unwrap();
        assert!(request.reasoning);
        assert_eq!(request.max_tokens, 7);
        assert_eq!(request.tools.len(), 1);
    }

    #[tokio::test]
    async fn streaming_response_emits_incremental_sse_and_done() {
        let (app, _) = test_app(vec![
            WorkerMessage::Started { prompt_tokens: 19 },
            WorkerMessage::Delta(ParsedDelta::Content("Столица ".to_owned())),
            WorkerMessage::Delta(ParsedDelta::Content("России — Москва.".to_owned())),
            WorkerMessage::Finished {
                completion_tokens: 8,
                stopped_on_eos: true,
                timings: test_timings(),
                output_sha256: "abc123".to_owned(),
            },
        ]);
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "local/gigachat",
                            "messages": [{"role": "user", "content": "Назови столицу России."}],
                            "stream": true,
                            "max_tokens": 8
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let chunks = text
            .split("\n\n")
            .filter_map(|part| part.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let content = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(content, "Столица России — Москва.");
        assert_eq!(
            chunks.last().unwrap()["choices"][0]["finish_reason"],
            "stop"
        );
        assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 8);
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn rejects_sampling_bad_limits_and_unknown_models() {
        let (app, _) = test_app(vec![]);
        for mut payload in [
            json!({"temperature": 0.7}),
            json!({"top_p": 0.9}),
            json!({"max_tokens": 0}),
            json!({"max_tokens": 2, "max_completion_tokens": 3}),
            json!({"model": "other"}),
        ] {
            let object = payload.as_object_mut().unwrap();
            object
                .entry("model".to_owned())
                .or_insert_with(|| Value::String("local/gigachat".to_owned()));
            object
                .entry("messages".to_owned())
                .or_insert_with(|| json!([{"role": "user", "content": "hello"}]));
            let response = app
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert!([StatusCode::BAD_REQUEST, StatusCode::NOT_FOUND].contains(&response.status()));
            assert!(body(response).await["error"]["message"].is_string());
        }
    }

    #[test]
    fn parser_separates_fragmented_think_and_content() {
        let mut parser = OutputParser::new(true);
        let mut deltas = Vec::new();
        for part in ["Нужно от", "ветить.</th", "ink>\n\nМос", "ква."] {
            deltas.extend(parser.push(part));
        }
        deltas.extend(parser.finish());
        let reasoning = deltas
            .iter()
            .filter_map(|delta| match delta {
                ParsedDelta::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        let content = deltas
            .iter()
            .filter_map(|delta| match delta {
                ParsedDelta::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(reasoning, "Нужно ответить.");
        assert_eq!(content, "\n\nМосква.");
    }

    #[test]
    fn parser_handles_typed_gcml_and_multiple_calls() {
        let block = concat!(
            "<｜GCML｜tool_calls>\n",
            "<｜GCML｜invoke name=\"weather\">\n",
            "<｜GCML｜parameter name=\"city\" string=\"true\">Москва</｜GCML｜parameter>\n",
            "<｜GCML｜parameter name=\"days\" string=\"false\">2</｜GCML｜parameter>\n",
            "</｜GCML｜invoke>\n",
            "<｜GCML｜invoke name=\"noop\">\n</｜GCML｜invoke>\n",
            "</｜GCML｜tool_calls>"
        );
        let mut parser = OutputParser::new(false);
        let mut deltas = Vec::new();
        for character in block.chars() {
            let mut encoded = [0; 4];
            deltas.extend(parser.push(character.encode_utf8(&mut encoded)));
        }
        deltas.extend(parser.finish());
        assert_eq!(
            deltas,
            [
                ParsedDelta::ToolCall(ParsedToolCall {
                    name: "weather".to_owned(),
                    arguments: "{\"city\":\"Москва\",\"days\":2}".to_owned(),
                }),
                ParsedDelta::ToolCall(ParsedToolCall {
                    name: "noop".to_owned(),
                    arguments: "{}".to_owned(),
                }),
            ]
        );
    }

    #[test]
    fn malformed_gcml_falls_back_to_content_without_panicking() {
        for malformed in [
            "<｜GCML｜tool_calls><｜GCML｜invoke name=\"x\">",
            "<｜GCML｜tool_calls><｜GCML｜invoke name=\"x\"><｜GCML｜parameter name=\"n\" string=\"false\">bad</｜GCML｜parameter></｜GCML｜invoke></｜GCML｜tool_calls>",
        ] {
            let mut parser = OutputParser::new(false);
            let mut deltas = parser.push(malformed);
            deltas.extend(parser.finish());
            assert_eq!(deltas, [ParsedDelta::Content(malformed.to_owned())]);
        }
    }

    #[test]
    fn reasoning_aliases_and_text_parts_are_normalized() {
        let request: ChatRequest = serde_json::from_value(json!({
            "model": "local/gigachat",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "При"}, {"type": "text", "text": "вет"}]}],
            "chat_template_kwargs": {"reasoning_effort": "none"}
        }))
        .unwrap();
        let request = request.validate("local/gigachat").unwrap();
        assert!(!request.reasoning);
        assert_eq!(request.messages[0]["content"], "Привет");
    }

    #[test]
    fn gcml_parser_preserves_json_types() {
        let parsed = parse_gcml_arguments(concat!(
            "<｜GCML｜parameter name=\"flag\" string=\"false\">true</｜GCML｜parameter>",
            "<｜GCML｜parameter name=\"items\" string=\"false\">[1,null]</｜GCML｜parameter>"
        ))
        .unwrap();
        assert_eq!(parsed["flag"], true);
        assert_eq!(parsed["items"], json!([1, null]));
    }

    #[test]
    fn safe_marker_prefixes_handle_utf8_boundaries() {
        let mut parser = OutputParser::new(false);
        assert_eq!(
            parser.push("Я<｜GC"),
            [ParsedDelta::Content("Я".to_owned())]
        );
        assert_eq!(parser.finish(), [ParsedDelta::Content("<｜GC".to_owned())]);
    }
}
