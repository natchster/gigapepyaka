use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::Value;

use super::{ApiError, bad_request};
use crate::tokenizer::DEFAULT_REASONING;

#[derive(Debug, Deserialize)]
pub(super) struct ChatRequest {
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

pub(super) struct ValidatedChat {
    pub(super) messages: Vec<Value>,
    pub(super) tools: Vec<Value>,
    pub(super) reasoning: bool,
    pub(super) max_tokens: usize,
    pub(super) stream: bool,
}

impl ChatRequest {
    pub(super) fn validate(
        self,
        expected_model: &str,
    ) -> std::result::Result<ValidatedChat, ApiError> {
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
