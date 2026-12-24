use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use mlx_rs::{Array, ops::indexing, transforms};
use serde::Serialize;

use crate::{
    engine::{GenerationResult, GenerationState, GigaChat4},
    speculation::SpeculationMode,
};

pub const MAX_BATCH_SIZE: usize = 4;
pub type BatchRequestId = usize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRequest {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub eos_token_id: u32,
}

impl BatchRequest {
    pub fn new(prompt_ids: Vec<u32>, max_tokens: usize, eos_token_id: u32) -> Self {
        Self {
            prompt_ids,
            max_tokens,
            eos_token_id,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchResult {
    pub request_id: BatchRequestId,
    pub output_ids: Vec<u32>,
    pub stopped_on_eos: bool,
    pub cancelled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_per_output_token_seconds: Option<f64>,
}

impl BatchResult {
    pub(crate) fn from_single(result: GenerationResult) -> Self {
        let output_count = result.output_ids.len();
        let decode_tokens = output_count.saturating_sub(1);
        Self {
            request_id: 0,
            output_ids: result.output_ids,
            stopped_on_eos: result.stopped_on_eos,
            cancelled: false,
            prefill_seconds: Some(result.prefill_seconds),
            decode_seconds: Some(result.decode_seconds),
            prefill_tokens_per_second: Some(result.prefill_tokens_per_second),
            decode_tokens_per_second: Some(result.decode_tokens_per_second),
            time_to_first_token_seconds: Some(result.prefill_seconds),
            time_per_output_token_seconds: (decode_tokens > 0)
                .then_some(result.decode_seconds / decode_tokens as f64),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct BatchToken {
    pub request_id: BatchRequestId,
    pub token: u32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BatchStep {
    pub emitted: Vec<BatchToken>,
    pub completed: Vec<BatchRequestId>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BatchReadbackPhaseDurations {
    candidate_construction: Duration,
    evaluate: Duration,
    host_copy: Duration,
    candidate_drop: Duration,
    logits_drop: Duration,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BatchStepPhaseDurations {
    consume: Duration,
    forward: Duration,
    readback: Duration,
    readback_breakdown: BatchReadbackPhaseDurations,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BatchStepObservation {
    pub sequence: usize,
    /// Total real observed step time, excluding sacrificial work; it can exceed the phase sum.
    pub elapsed_seconds: f64,
    /// Opt-in diagnostic work before step zero; nonzero values invalidate wall-speed comparisons.
    pub sacrificial_decode_seconds: f64,
    pub consume_seconds: f64,
    pub forward_seconds: f64,
    pub readback_seconds: f64,
    pub candidate_construction_seconds: f64,
    pub evaluate_seconds: f64,
    pub host_copy_seconds: f64,
    pub candidate_drop_seconds: f64,
    pub logits_drop_seconds: f64,
    pub active_requests: usize,
    pub emitted: Vec<BatchToken>,
    pub completed: Vec<BatchRequestId>,
}

impl BatchStepObservation {
    fn new(
        sequence: usize,
        active_requests: usize,
        elapsed: Duration,
        sacrificial_decode: Duration,
        phases: BatchStepPhaseDurations,
        step: BatchStep,
    ) -> Self {
        Self {
            sequence,
            elapsed_seconds: elapsed.as_secs_f64(),
            sacrificial_decode_seconds: sacrificial_decode.as_secs_f64(),
            consume_seconds: phases.consume.as_secs_f64(),
            forward_seconds: phases.forward.as_secs_f64(),
            readback_seconds: phases.readback.as_secs_f64(),
            candidate_construction_seconds: phases
                .readback_breakdown
                .candidate_construction
                .as_secs_f64(),
            evaluate_seconds: phases.readback_breakdown.evaluate.as_secs_f64(),
            host_copy_seconds: phases.readback_breakdown.host_copy.as_secs_f64(),
            candidate_drop_seconds: phases.readback_breakdown.candidate_drop.as_secs_f64(),
            logits_drop_seconds: phases.readback_breakdown.logits_drop.as_secs_f64(),
            active_requests,
            emitted: step.emitted,
            completed: step.completed,
        }
    }
}

#[derive(Debug)]
struct BatchSlot {
    request_id: BatchRequestId,
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    eos_token_id: u32,
    state: GenerationState,
    output_ids: Vec<u32>,
    candidate: Option<u32>,
    decode_started: Option<Instant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchCompletion {
    Eos,
    Limit,
    Cancelled,
}

impl BatchSlot {
    fn finish(
        mut self,
        completion: BatchCompletion,
        completed_at: Instant,
        prefill_elapsed: Option<Duration>,
    ) -> BatchResult {
        let output_count = self.output_ids.len();
        let decode_tokens = output_count.saturating_sub(1);
        let decode_elapsed = self.decode_started.map(|start| {
            completed_at
                .checked_duration_since(start)
                .unwrap_or(Duration::ZERO)
        });
        BatchResult {
            request_id: self.request_id,
            output_ids: std::mem::take(&mut self.output_ids),
            stopped_on_eos: completion == BatchCompletion::Eos,
            cancelled: completion == BatchCompletion::Cancelled,
            prefill_seconds: prefill_elapsed.map(seconds),
            decode_seconds: decode_elapsed.map(seconds),
            prefill_tokens_per_second: prefill_elapsed
                .map(|elapsed| self.prompt_ids.len() as f64 / seconds(elapsed)),
            decode_tokens_per_second: decode_elapsed
                .map(|elapsed| decode_tokens as f64 / seconds(elapsed)),
            time_to_first_token_seconds: prefill_elapsed.map(seconds),
            time_per_output_token_seconds: decode_elapsed.and_then(|elapsed| {
                (decode_tokens > 0).then_some(seconds(elapsed) / decode_tokens as f64)
            }),
        }
    }
}

#[derive(Debug)]
pub struct BatchSession {
    active: Vec<BatchSlot>,
    completed: Vec<BatchResult>,
    request_count: usize,
    prefill_chunk_size: usize,
    prefill_elapsed: Option<Duration>,
    prefilled: bool,
}

impl BatchSession {
    pub(crate) fn new(
        model: &GigaChat4,
        requests: &[BatchRequest],
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
    ) -> Result<Self> {
        validate_batch_request_options(requests, prefill_chunk_size, speculation)?;
        let active = requests
            .iter()
            .enumerate()
            .map(|(request_id, request)| {
                Ok(BatchSlot {
                    request_id,
                    prompt_ids: request.prompt_ids.clone(),
                    max_tokens: request.max_tokens,
                    eos_token_id: request.eos_token_id,
                    state: model.initial_state()?,
                    output_ids: Vec::with_capacity(request.max_tokens),
                    candidate: None,
                    decode_started: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            active,
            completed: Vec::with_capacity(requests.len()),
            request_count: requests.len(),
            prefill_chunk_size,
            prefill_elapsed: None,
            prefilled: false,
        })
    }

    pub fn request_count(&self) -> usize {
        self.request_count
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    pub fn active_request_ids(&self) -> Vec<BatchRequestId> {
        self.active.iter().map(|slot| slot.request_id).collect()
    }

    pub fn is_prefilled(&self) -> bool {
        self.prefilled
    }

    pub fn is_finished(&self) -> bool {
        self.active.is_empty()
    }

    pub fn position(&self, request_id: BatchRequestId) -> Option<usize> {
        self.active
            .iter()
            .find(|slot| slot.request_id == request_id)
            .map(|slot| slot.state.position())
    }

    pub fn output_ids(&self, request_id: BatchRequestId) -> Option<&[u32]> {
        if let Some(slot) = self
            .active
            .iter()
            .find(|slot| slot.request_id == request_id)
        {
            return Some(&slot.output_ids);
        }
        self.completed
            .iter()
            .find(|result| result.request_id == request_id)
            .map(|result| result.output_ids.as_slice())
    }

    pub fn results(&self) -> &[BatchResult] {
        &self.completed
    }

    pub fn into_results(mut self) -> Vec<BatchResult> {
        self.completed.sort_by_key(|result| result.request_id);
        self.completed
    }

    pub fn cancel(&mut self, request_id: BatchRequestId) -> Result<BatchResult> {
        let index = self
            .active
            .iter()
            .position(|slot| slot.request_id == request_id)
            .ok_or_else(|| anyhow::anyhow!("batch request slot {request_id} is not active"))?;
        let result = self.active.remove(index).finish(
            BatchCompletion::Cancelled,
            Instant::now(),
            self.prefill_elapsed,
        );
        self.completed.push(result.clone());
        Ok(result)
    }

    pub fn prefill(&mut self, model: &GigaChat4) -> Result<()> {
        if self.prefilled {
            bail!("batch session has already been prefilled");
        }
        if self.active.is_empty() {
            bail!("cannot prefill a batch with no active requests");
        }
        let started = Instant::now();
        let logits = {
            let owned_prompts = self
                .active
                .iter()
                .map(|slot| slot.prompt_ids.clone())
                .collect::<Vec<_>>();
            let prompts = owned_prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let mut states = self
                .active
                .iter_mut()
                .map(|slot| &mut slot.state)
                .collect::<Vec<_>>();
            model.prefill_batch(&prompts, &mut states, self.prefill_chunk_size)?
        };
        let request_ids = self.active_request_ids();
        let candidates = BatchGreedyCandidate::new(&logits)?.read(&request_ids)?;
        for (slot, candidate) in self.active.iter_mut().zip(candidates) {
            slot.candidate = Some(candidate);
        }
        self.prefill_elapsed = Some(started.elapsed());
        let decode_started = Instant::now();
        for slot in &mut self.active {
            slot.decode_started = Some(decode_started);
        }
        self.prefilled = true;
        Ok(())
    }

    pub fn decode_step(&mut self, model: &GigaChat4) -> Result<BatchStep> {
        self.validate_decode_step()?;
        if self.active.is_empty() {
            return Ok(BatchStep::default());
        }

        let (step, continuations) = self.consume_candidates()?;
        if continuations.is_empty() {
            return Ok(step);
        }
        if continuations.len() != self.active.len() {
            bail!("batch continuation count does not match the compacted active rows");
        }
        let logits = {
            let mut states = self
                .active
                .iter_mut()
                .map(|slot| &mut slot.state)
                .collect::<Vec<_>>();
            model.forward_batch_tokens_for_greedy(&continuations, &mut states)?
        };
        let request_ids = self.active_request_ids();
        let candidates = BatchGreedyCandidate::new(&logits)?.read(&request_ids)?;
        for (slot, candidate) in self.active.iter_mut().zip(candidates) {
            slot.candidate = Some(candidate);
        }
        Ok(step)
    }

    fn validate_decode_step(&self) -> Result<()> {
        if !self.prefilled {
            bail!("batch decode requires a completed batch prefill");
        }
        for slot in &self.active {
            if slot.candidate.is_none() {
                bail!(
                    "batch request slot {} has no greedy candidate",
                    slot.request_id
                );
            }
            if slot.output_ids.len() >= slot.max_tokens {
                bail!(
                    "batch request slot {} remained active after reaching its token limit",
                    slot.request_id
                );
            }
        }
        Ok(())
    }

    fn sacrificial_decode(&self, model: &GigaChat4) -> Result<Duration> {
        self.validate_decode_step()?;
        let started = Instant::now();
        let mut continuations = Vec::with_capacity(self.active.len());
        let mut request_ids = Vec::with_capacity(self.active.len());
        let mut cloned_states = Vec::with_capacity(self.active.len());
        for slot in &self.active {
            let candidate = slot.candidate.expect("candidate checked above");
            if eligible_sacrificial_continuation(
                candidate,
                slot.eos_token_id,
                slot.output_ids.len(),
                slot.max_tokens,
            )
            .is_some()
            {
                continuations.push(candidate);
                request_ids.push(slot.request_id);
                cloned_states.push(slot.state.clone());
            }
        }
        if continuations.is_empty() {
            return Ok(Duration::ZERO);
        }

        let logits = {
            let mut states = cloned_states.iter_mut().collect::<Vec<_>>();
            model.forward_batch_tokens_for_greedy(&continuations, &mut states)?
        };
        let candidate_ids = BatchGreedyCandidate::new(&logits)?.read(&request_ids)?;
        drop(candidate_ids);
        drop(logits);
        drop(cloned_states);
        drop(request_ids);
        drop(continuations);
        Ok(started.elapsed())
    }

    fn decode_step_observed(
        &mut self,
        model: &GigaChat4,
    ) -> Result<(BatchStep, BatchStepPhaseDurations)> {
        self.validate_decode_step()?;
        if self.active.is_empty() {
            return Ok((BatchStep::default(), BatchStepPhaseDurations::default()));
        }
        run_timed_decode_step(
            self,
            |session| session.consume_candidates(),
            |session, continuations| {
                if continuations.len() != session.active.len() {
                    bail!("batch continuation count does not match the compacted active rows");
                }
                let mut states = session
                    .active
                    .iter_mut()
                    .map(|slot| &mut slot.state)
                    .collect::<Vec<_>>();
                model.forward_batch_tokens_for_greedy(&continuations, &mut states)
            },
            |session, logits| {
                let request_ids = session.active_request_ids();
                let construction_started = Instant::now();
                let candidates = BatchGreedyCandidate::new(&logits)?;
                let candidate_construction = construction_started.elapsed();
                let (candidate_ids, mut phases) = candidates.read_observed(&request_ids)?;
                phases.candidate_construction = candidate_construction;
                phases.logits_drop = time_drop(logits);
                for (slot, candidate) in session.active.iter_mut().zip(candidate_ids) {
                    slot.candidate = Some(candidate);
                }
                Ok(phases)
            },
        )
    }

    fn consume_candidates(&mut self) -> Result<(BatchStep, Vec<u32>)> {
        let completed_at = Instant::now();
        let mut step = BatchStep::default();
        let mut continuations = Vec::with_capacity(self.active.len());
        let mut active = std::mem::take(&mut self.active);
        for mut slot in active.drain(..) {
            let candidate = slot.candidate.take().expect("candidate checked above");
            if candidate == slot.eos_token_id {
                step.completed.push(slot.request_id);
                self.completed.push(slot.finish(
                    BatchCompletion::Eos,
                    completed_at,
                    self.prefill_elapsed,
                ));
                continue;
            }

            slot.output_ids.push(candidate);
            step.emitted.push(BatchToken {
                request_id: slot.request_id,
                token: candidate,
            });
            if slot.output_ids.len() == slot.max_tokens {
                step.completed.push(slot.request_id);
                self.completed.push(slot.finish(
                    BatchCompletion::Limit,
                    completed_at,
                    self.prefill_elapsed,
                ));
                continue;
            }
            continuations.push(candidate);
            self.active.push(slot);
        }
        Ok((step, continuations))
    }
}

fn eligible_sacrificial_continuation(
    candidate: u32,
    eos_token_id: u32,
    output_count: usize,
    max_tokens: usize,
) -> Option<u32> {
    if candidate == eos_token_id {
        return None;
    }
    let next_output_count = output_count.checked_add(1)?;
    (next_output_count < max_tokens).then_some(candidate)
}

fn sacrificial_decode_enabled() -> bool {
    std::env::var("GIGA_BATCH_SACRIFICIAL_DECODE").is_ok_and(|value| value == "on")
}

fn time_decode_phase<T>(work: impl FnOnce() -> Result<T>) -> Result<(T, Duration)> {
    let started = Instant::now();
    let output = work()?;
    Ok((output, started.elapsed()))
}

fn time_drop<T>(value: T) -> Duration {
    let started = Instant::now();
    drop(value);
    started.elapsed()
}

fn run_timed_decode_step<T>(
    session: &mut BatchSession,
    consume: impl FnOnce(&mut BatchSession) -> Result<(BatchStep, Vec<u32>)>,
    forward: impl FnOnce(&mut BatchSession, Vec<u32>) -> Result<T>,
    readback: impl FnOnce(&mut BatchSession, T) -> Result<BatchReadbackPhaseDurations>,
) -> Result<(BatchStep, BatchStepPhaseDurations)> {
    let ((step, continuations), consume) = time_decode_phase(|| consume(session))?;
    let mut phases = BatchStepPhaseDurations {
        consume,
        ..BatchStepPhaseDurations::default()
    };
    if continuations.is_empty() {
        return Ok((step, phases));
    }

    let (logits, forward) = time_decode_phase(|| forward(session, continuations))?;
    phases.forward = forward;
    let (readback_breakdown, readback) = time_decode_phase(|| readback(session, logits))?;
    phases.readback = readback;
    phases.readback_breakdown = readback_breakdown;
    Ok((step, phases))
}

fn observe_decode_step(
    sequence: usize,
    active_requests: usize,
    sacrificial_decode: Duration,
    decode_step: impl FnOnce() -> Result<(BatchStep, BatchStepPhaseDurations)>,
) -> Result<BatchStepObservation> {
    let started = Instant::now();
    let (step, phases) = decode_step()?;
    Ok(BatchStepObservation::new(
        sequence,
        active_requests,
        started.elapsed(),
        sacrificial_decode,
        phases,
        step,
    ))
}

impl GigaChat4 {
    pub fn generate_batch_with_step_callback(
        &self,
        requests: &[BatchRequest],
        prefill_chunk_size: usize,
        mut on_step: impl FnMut(BatchStepObservation),
    ) -> Result<Vec<BatchResult>> {
        if requests.len() == 1 {
            return self.generate_batch_with_prefill_chunk_size(requests, prefill_chunk_size);
        }
        validate_batch_request_options(requests, prefill_chunk_size, SpeculationMode::Off)?;

        let mut session =
            self.new_batch_session(requests, prefill_chunk_size, SpeculationMode::Off)?;
        session.prefill(self)?;
        let sacrificial_enabled = sacrificial_decode_enabled();
        let mut sequence = 0;
        while !session.is_finished() {
            let sacrificial_decode = if sequence == 0 && sacrificial_enabled {
                session.sacrificial_decode(self)?
            } else {
                Duration::ZERO
            };
            let observation =
                observe_decode_step(sequence, session.active_len(), sacrificial_decode, || {
                    session.decode_step_observed(self)
                })?;
            on_step(observation);
            sequence += 1;
        }
        Ok(session.into_results())
    }
}

pub(crate) fn validate_batch_request_options(
    requests: &[BatchRequest],
    prefill_chunk_size: usize,
    speculation: SpeculationMode,
) -> Result<()> {
    if speculation != SpeculationMode::Off {
        bail!(
            "batch generation supports only ordinary greedy decoding; {speculation:?} speculation is not supported"
        );
    }
    if requests.is_empty() || requests.len() > MAX_BATCH_SIZE {
        bail!("batch size must be in 1..={MAX_BATCH_SIZE}");
    }
    if prefill_chunk_size == 0 {
        bail!("prefill chunk size must be greater than zero");
    }
    let prompt_tokens = requests[0].prompt_ids.len();
    for (index, request) in requests.iter().enumerate() {
        if request.prompt_ids.is_empty() {
            bail!("batch request slot {index} has an empty prompt");
        }
        if request.prompt_ids.len() != prompt_tokens {
            bail!("packed batch prefill requires equal prompt lengths");
        }
        if request.max_tokens == 0 {
            bail!("batch request slot {index} has zero max_tokens");
        }
        for &token in &request.prompt_ids {
            crate::engine::validate_token(token)
                .with_context(|| format!("batch request slot {index}"))?;
        }
    }
    Ok(())
}

struct BatchGreedyCandidate {
    valid: Array,
    token: Array,
    rows: usize,
}

impl BatchGreedyCandidate {
    fn new(logits: &Array) -> Result<Self> {
        if logits.ndim() != 2 || logits.shape()[0] == 0 || logits.shape()[1] == 0 {
            bail!("batch logits must have a non-empty shape [active requests, vocabulary]");
        }
        let valid = logits.is_finite()?.all_axis(1, false)?;
        let token = indexing::argmax_axis(logits, 1, false)?;
        Ok(Self {
            valid,
            token,
            rows: logits.shape()[0] as usize,
        })
    }

    fn read(&self, request_ids: &[BatchRequestId]) -> Result<Vec<u32>> {
        if request_ids.len() != self.rows {
            bail!("batch greedy candidate rows do not match active request IDs");
        }
        transforms::eval([&self.valid, &self.token])?;
        let valid = self.valid.contiguous()?.to_vec_exact::<bool>()?;
        let tokens = self.token.contiguous()?.to_vec_exact::<u32>()?;
        if valid.len() != self.rows || tokens.len() != self.rows {
            bail!("batch greedy readback returned an unexpected row count");
        }
        for (row, &valid) in valid.iter().enumerate() {
            if !valid {
                bail!(
                    "batch request slot {} produced non-finite logits",
                    request_ids[row]
                );
            }
        }
        Ok(tokens)
    }

    fn read_observed(
        self,
        request_ids: &[BatchRequestId],
    ) -> Result<(Vec<u32>, BatchReadbackPhaseDurations)> {
        if request_ids.len() != self.rows {
            bail!("batch greedy candidate rows do not match active request IDs");
        }
        let evaluate_started = Instant::now();
        transforms::eval([&self.valid, &self.token])?;
        let evaluate = evaluate_started.elapsed();

        let host_copy_started = Instant::now();
        let valid = self.valid.contiguous()?.to_vec_exact::<bool>()?;
        let tokens = self.token.contiguous()?.to_vec_exact::<u32>()?;
        if valid.len() != self.rows || tokens.len() != self.rows {
            bail!("batch greedy readback returned an unexpected row count");
        }
        for (row, &valid) in valid.iter().enumerate() {
            if !valid {
                bail!(
                    "batch request slot {} produced non-finite logits",
                    request_ids[row]
                );
            }
        }
        let host_copy = host_copy_started.elapsed();
        let candidate_drop = time_drop(self);
        Ok((
            tokens,
            BatchReadbackPhaseDurations {
                evaluate,
                host_copy,
                candidate_drop,
                ..BatchReadbackPhaseDurations::default()
            },
        ))
    }
}

fn seconds(duration: Duration) -> f64 {
    duration.as_secs_f64().max(f64::EPSILON)
}

#[cfg(test)]
pub(crate) mod tests {
    use half::bf16;
    use mlx_rs::{Dtype, ops::indexing::TryIndexOp};

    use super::*;

    fn request(prompt: &[u32], max_tokens: usize) -> BatchRequest {
        BatchRequest::new(prompt.to_vec(), max_tokens, 2)
    }

    fn scheduling_slot(
        request_id: BatchRequestId,
        candidate: u32,
        max_tokens: usize,
        output_count: usize,
    ) -> BatchSlot {
        BatchSlot {
            request_id,
            prompt_ids: vec![1],
            max_tokens,
            eos_token_id: 2,
            state: GenerationState::new(Vec::new()),
            output_ids: (0..output_count as u32).map(|token| 100 + token).collect(),
            candidate: Some(candidate),
            decode_started: Some(Instant::now()),
        }
    }

    fn scheduling_session(slots: Vec<BatchSlot>) -> BatchSession {
        let request_count = slots.len();
        BatchSession {
            active: slots,
            completed: Vec::new(),
            request_count,
            prefill_chunk_size: 1,
            prefill_elapsed: Some(Duration::from_millis(1)),
            prefilled: true,
        }
    }

    #[test]
    fn request_validation_accepts_supported_sizes_and_rejects_invalid_inputs() {
        for size in [1, 2, 4] {
            let requests = (0..size).map(|_| request(&[1, 7], 3)).collect::<Vec<_>>();
            assert!(
                validate_batch_request_options(&requests, 32, SpeculationMode::Off).is_ok(),
                "batch size {size}"
            );
        }
        assert!(validate_batch_request_options(&[], 32, SpeculationMode::Off).is_err());
        assert!(
            validate_batch_request_options(
                &vec![request(&[1], 3); MAX_BATCH_SIZE + 1],
                32,
                SpeculationMode::Off
            )
            .is_err()
        );
        assert!(
            validate_batch_request_options(&[request(&[], 3)], 32, SpeculationMode::Off).is_err()
        );
        assert!(
            validate_batch_request_options(&[request(&[1], 0)], 32, SpeculationMode::Off).is_err()
        );
        assert!(
            validate_batch_request_options(&[request(&[1], 3)], 0, SpeculationMode::Off).is_err()
        );
        assert!(
            validate_batch_request_options(&[request(&[128256], 3)], 32, SpeculationMode::Off)
                .is_err()
        );
        assert!(
            validate_batch_request_options(
                &[request(&[1], 3), request(&[1, 2], 3)],
                32,
                SpeculationMode::Off
            )
            .is_err()
        );
    }

    #[test]
    fn speculation_is_rejected_explicitly() {
        for speculation in [SpeculationMode::NextN, SpeculationMode::DFlash] {
            let error = validate_batch_request_options(&[request(&[1], 3)], 32, speculation)
                .unwrap_err()
                .to_string();
            assert!(error.contains("only ordinary greedy"), "{error}");
        }
    }

    #[test]
    fn row_wise_greedy_readback_preserves_rows_and_rejects_every_nonfinite_value() {
        let logits = Array::from_slice(
            &[
                0.0_f32, 4.0, 3.0, -1.0, 8.0, 8.0, 2.0, 1.0, 7.0, 3.0, 6.0, 5.0,
            ],
            &[3, 4],
        );
        assert_eq!(
            BatchGreedyCandidate::new(&logits)
                .unwrap()
                .read(&[10, 20, 30])
                .unwrap(),
            [1, 0, 0]
        );

        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let logits = Array::from_slice(&[0.0_f32, 1.0, 2.0, value], &[2, 2]);
            let error = BatchGreedyCandidate::new(&logits)
                .unwrap()
                .read(&[40, 50])
                .unwrap_err()
                .to_string();
            assert!(error.contains("slot 50"), "{error}");
        }
    }

    #[test]
    fn eos_at_first_and_middle_rows_compacts_without_reordering_ids() {
        let mut session = scheduling_session(vec![
            scheduling_slot(0, 2, 4, 0),
            scheduling_slot(1, 11, 4, 0),
            scheduling_slot(2, 2, 4, 0),
            scheduling_slot(3, 13, 4, 0),
        ]);

        let (step, continuations) = session.consume_candidates().unwrap();

        assert_eq!(step.completed, [0, 2]);
        assert_eq!(
            step.emitted,
            [
                BatchToken {
                    request_id: 1,
                    token: 11,
                },
                BatchToken {
                    request_id: 3,
                    token: 13,
                },
            ]
        );
        assert_eq!(continuations, [11, 13]);
        assert_eq!(session.active_request_ids(), [1, 3]);
        assert_eq!(session.position(1), Some(0));
        assert_eq!(session.position(3), Some(0));
        assert!(session.results()[0].stopped_on_eos);
        assert!(session.results()[0].output_ids.is_empty());

        session.active[0].candidate = Some(2);
        session.active[1].candidate = Some(14);
        let (_, continuations) = session.consume_candidates().unwrap();
        assert_eq!(continuations, [14]);
        assert_eq!(session.active_request_ids(), [3]);
        assert_eq!(session.output_ids(3).unwrap(), [13, 14]);
    }

    #[test]
    fn per_request_limits_finish_without_feeding_an_extra_token() {
        let mut session = scheduling_session(vec![
            scheduling_slot(0, 8, 1, 0),
            scheduling_slot(1, 9, 2, 1),
            scheduling_slot(2, 10, 3, 1),
        ]);

        let (step, continuations) = session.consume_candidates().unwrap();

        assert_eq!(step.completed, [0, 1]);
        assert_eq!(continuations, [10]);
        assert_eq!(session.active_request_ids(), [2]);
        assert_eq!(session.results()[0].output_ids, [8]);
        assert_eq!(session.results()[1].output_ids, [100, 9]);
        assert!(!session.results()[0].stopped_on_eos);
        assert!(!session.results()[1].stopped_on_eos);
    }

    #[test]
    fn sacrificial_continuations_exclude_eos_limit_and_invalid_rows() {
        assert_eq!(eligible_sacrificial_continuation(11, 2, 0, 4), Some(11));
        assert_eq!(eligible_sacrificial_continuation(11, 2, 2, 4), Some(11));
        assert_eq!(eligible_sacrificial_continuation(2, 2, 0, 4), None);
        assert_eq!(eligible_sacrificial_continuation(11, 2, 3, 4), None);
        assert_eq!(eligible_sacrificial_continuation(11, 2, 4, 4), None);
        assert_eq!(eligible_sacrificial_continuation(11, 2, 0, 1), None);
        assert_eq!(eligible_sacrificial_continuation(11, 2, 0, 0), None);
        assert_eq!(
            eligible_sacrificial_continuation(11, 2, usize::MAX, usize::MAX),
            None
        );
    }

    #[test]
    fn step_observation_accounts_for_normal_phases_and_completion_order() {
        let mut session = scheduling_session(vec![
            scheduling_slot(0, 2, 4, 0),
            scheduling_slot(1, 11, 4, 0),
            scheduling_slot(2, 2, 4, 0),
            scheduling_slot(3, 13, 1, 0),
        ]);

        let observation =
            observe_decode_step(0, session.active_len(), Duration::from_millis(3), || {
                run_timed_decode_step(
                    &mut session,
                    |session| session.consume_candidates(),
                    |_session, continuations| {
                        assert_eq!(continuations, [11]);
                        Ok(vec![12])
                    },
                    |session, candidates| {
                        assert_eq!(candidates, [12]);
                        session.active[0].candidate = Some(candidates[0]);
                        Ok(BatchReadbackPhaseDurations::default())
                    },
                )
            })
            .unwrap();

        assert_eq!(observation.sequence, 0);
        assert_eq!(observation.active_requests, 4);
        assert_eq!(observation.sacrificial_decode_seconds, 0.003);
        for elapsed in [
            observation.elapsed_seconds,
            observation.consume_seconds,
            observation.forward_seconds,
            observation.readback_seconds,
            observation.candidate_construction_seconds,
            observation.evaluate_seconds,
            observation.host_copy_seconds,
            observation.candidate_drop_seconds,
            observation.logits_drop_seconds,
        ] {
            assert!(elapsed.is_finite() && elapsed >= 0.0);
        }
        assert!(
            observation.consume_seconds
                + observation.forward_seconds
                + observation.readback_seconds
                <= observation.elapsed_seconds + f64::EPSILON
        );
        assert!(
            observation.candidate_construction_seconds
                + observation.evaluate_seconds
                + observation.host_copy_seconds
                + observation.candidate_drop_seconds
                + observation.logits_drop_seconds
                <= observation.readback_seconds + f64::EPSILON
        );
        assert_eq!(
            observation.emitted,
            [
                BatchToken {
                    request_id: 1,
                    token: 11,
                },
                BatchToken {
                    request_id: 3,
                    token: 13,
                },
            ]
        );
        assert_eq!(observation.completed, [0, 2, 3]);
        assert_eq!(session.active_request_ids(), [1]);
        assert_eq!(session.active[0].candidate, Some(12));

        let fixed_duration = BatchStepObservation::new(
            7,
            2,
            Duration::from_micros(2_000),
            Duration::ZERO,
            BatchStepPhaseDurations {
                consume: Duration::from_micros(250),
                forward: Duration::from_micros(500),
                readback: Duration::from_micros(750),
                readback_breakdown: BatchReadbackPhaseDurations {
                    candidate_construction: Duration::from_micros(100),
                    evaluate: Duration::from_micros(200),
                    host_copy: Duration::from_micros(200),
                    candidate_drop: Duration::from_micros(50),
                    logits_drop: Duration::from_micros(50),
                },
            },
            BatchStep::default(),
        );
        assert_eq!(fixed_duration.elapsed_seconds, 0.002);
        assert_eq!(fixed_duration.sacrificial_decode_seconds, 0.0);
        assert_eq!(fixed_duration.consume_seconds, 0.00025);
        assert_eq!(fixed_duration.forward_seconds, 0.0005);
        assert_eq!(fixed_duration.readback_seconds, 0.00075);
        assert_eq!(fixed_duration.candidate_construction_seconds, 0.0001);
        assert_eq!(fixed_duration.evaluate_seconds, 0.0002);
        assert_eq!(fixed_duration.host_copy_seconds, 0.0002);
        assert_eq!(fixed_duration.candidate_drop_seconds, 0.00005);
        assert_eq!(fixed_duration.logits_drop_seconds, 0.00005);
    }

    #[test]
    fn final_step_observation_zeroes_forward_and_readback_without_running_them() {
        let mut session = scheduling_session(vec![scheduling_slot(0, 2, 4, 0)]);
        let observation = observe_decode_step(1, session.active_len(), Duration::ZERO, || {
            run_timed_decode_step(
                &mut session,
                |session| session.consume_candidates(),
                |_session, _continuations| -> Result<()> {
                    panic!("final step must not construct a forward graph")
                },
                |_session, ()| -> Result<BatchReadbackPhaseDurations> {
                    panic!("final step must not evaluate or read candidates")
                },
            )
        })
        .unwrap();

        assert_eq!(observation.sequence, 1);
        assert_eq!(observation.active_requests, 1);
        assert_eq!(observation.sacrificial_decode_seconds, 0.0);
        assert!(observation.consume_seconds.is_finite());
        assert!(observation.elapsed_seconds >= observation.consume_seconds);
        assert_eq!(observation.forward_seconds, 0.0);
        assert_eq!(observation.readback_seconds, 0.0);
        assert_eq!(observation.candidate_construction_seconds, 0.0);
        assert_eq!(observation.evaluate_seconds, 0.0);
        assert_eq!(observation.host_copy_seconds, 0.0);
        assert_eq!(observation.candidate_drop_seconds, 0.0);
        assert_eq!(observation.logits_drop_seconds, 0.0);
        assert!(observation.emitted.is_empty());
        assert_eq!(observation.completed, [0]);
        assert!(session.is_finished());
    }

    #[test]
    fn observed_drop_timer_completes_drop_before_returning() {
        use std::{cell::Cell, rc::Rc};

        struct DropProbe(Rc<Cell<bool>>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }

        let dropped = Rc::new(Cell::new(false));
        let elapsed = time_drop(DropProbe(dropped.clone()));
        assert!(dropped.get());
        assert!(elapsed.as_secs_f64().is_finite());
    }

    #[test]
    fn cancellation_removes_rows_and_final_results_retain_stable_request_order() {
        let mut session = scheduling_session(vec![
            scheduling_slot(0, 8, 4, 0),
            scheduling_slot(1, 9, 4, 0),
            scheduling_slot(2, 10, 4, 0),
            scheduling_slot(3, 11, 4, 0),
        ]);
        let cancelled = session.cancel(2).unwrap();
        assert!(cancelled.cancelled);
        assert_eq!(session.active_request_ids(), [0, 1, 3]);
        assert!(session.cancel(2).is_err());

        session.active[0].candidate = Some(2);
        session.active[1].candidate = Some(2);
        session.active[2].candidate = Some(2);
        session.consume_candidates().unwrap();
        let cancelled = session.cancel(0).unwrap_err();
        assert!(cancelled.to_string().contains("not active"));
        assert!(session.is_finished());

        let results = session.into_results();
        assert_eq!(
            results
                .iter()
                .map(|result| result.request_id)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(results.len(), 4);
    }

    #[test]
    fn candidate_row_count_must_match_stable_request_ids() {
        let logits = Array::from_slice(&[0.0_f32, 1.0, 2.0, 0.0], &[2, 2]);
        assert!(
            BatchGreedyCandidate::new(&logits)
                .unwrap()
                .read(&[0])
                .is_err()
        );
    }

    fn compare_array(label: &str, actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape(), "{label} shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
        match actual.dtype() {
            Dtype::Bfloat16 => {
                let actual_values = actual.to_vec_exact::<bf16>().unwrap();
                let expected_values = expected.to_vec_exact::<bf16>().unwrap();
                let mut different = 0_usize;
                let mut max_abs = 0.0_f32;
                for (&actual, &expected) in actual_values.iter().zip(&expected_values) {
                    let actual_f32 = actual.to_f32();
                    let expected_f32 = expected.to_f32();
                    assert!(
                        actual_f32.is_finite() && expected_f32.is_finite(),
                        "{label} contains non-finite values"
                    );
                    if actual.to_bits() != expected.to_bits() {
                        different += 1;
                    }
                    max_abs = max_abs.max((actual_f32 - expected_f32).abs());
                }
                assert_eq!(
                    different,
                    0,
                    "{label}: different={different}/{}, max_abs={max_abs}",
                    actual_values.len()
                );
            }
            Dtype::Float32 => {
                let actual_values = actual.to_vec_exact::<f32>().unwrap();
                let expected_values = expected.to_vec_exact::<f32>().unwrap();
                let mut different = 0_usize;
                let mut max_abs = 0.0_f32;
                for (&actual, &expected) in actual_values.iter().zip(&expected_values) {
                    assert!(
                        actual.is_finite() && expected.is_finite(),
                        "{label} contains non-finite values"
                    );
                    if actual.to_bits() != expected.to_bits() {
                        different += 1;
                    }
                    max_abs = max_abs.max((actual - expected).abs());
                }
                assert_eq!(
                    different,
                    0,
                    "{label}: different={different}/{}, max_abs={max_abs}",
                    actual_values.len()
                );
            }
            Dtype::Uint32 => {
                let actual_values = actual.to_vec_exact::<u32>().unwrap();
                let expected_values = expected.to_vec_exact::<u32>().unwrap();
                let different = actual_values
                    .iter()
                    .zip(&expected_values)
                    .filter(|(actual, expected)| actual != expected)
                    .count();
                assert_eq!(
                    different,
                    0,
                    "{label}: different={different}/{}",
                    actual_values.len()
                );
            }
            dtype => panic!("{label} unsupported test dtype {dtype:?}"),
        }
    }

    fn compare_states(label: &str, actual: &GenerationState, expected: &GenerationState) {
        use crate::engine::LayerState;

        assert_eq!(actual.position(), expected.position(), "{label} position");
        for (layer, (actual, expected)) in actual.layers().iter().zip(expected.layers()).enumerate()
        {
            match (actual, expected) {
                (LayerState::GatedDeltaNet(actual), LayerState::GatedDeltaNet(expected)) => {
                    compare_array(
                        &format!("{label} layer {layer} GDN convolution"),
                        &actual.convolution_history,
                        &expected.convolution_history,
                    );
                    compare_array(
                        &format!("{label} layer {layer} GDN recurrent"),
                        &actual.recurrent_state,
                        &expected.recurrent_state,
                    );
                }
                (LayerState::Mla(actual), LayerState::Mla(expected)) => {
                    for (field, actual, expected) in [
                        ("keys", &actual.keys, &expected.keys),
                        ("values", &actual.values, &expected.values),
                        ("index keys", &actual.index_keys, &expected.index_keys),
                    ] {
                        compare_array(
                            &format!("{label} layer {layer} MLA {field}"),
                            actual,
                            expected,
                        );
                    }
                    assert_eq!(
                        actual.last_selected_indices.is_some(),
                        expected.last_selected_indices.is_some()
                    );
                    if let (Some(actual), Some(expected)) = (
                        &actual.last_selected_indices,
                        &expected.last_selected_indices,
                    ) {
                        compare_array(
                            &format!("{label} layer {layer} MLA selected indices"),
                            actual,
                            expected,
                        );
                    }
                }
                _ => panic!("{label} layer {layer} state kind mismatch"),
            }
        }
    }

    pub(crate) fn verify_batch_prefill_and_teacher_forced_decode(model: &GigaChat4) {
        let prompt = crate::test_support::REAL_PROMPT;

        let mut ordinary_prefill_state = model.initial_state().unwrap();
        let ordinary_logits = model
            .prefill_with_chunk_size(&prompt, &mut ordinary_prefill_state, 5)
            .unwrap();
        let mut packed_states = [
            model.initial_state().unwrap(),
            model.initial_state().unwrap(),
        ];
        let packed_logits = {
            let mut states = packed_states.iter_mut().collect::<Vec<_>>();
            model
                .prefill_batch(&[&prompt, &prompt], &mut states, 5)
                .unwrap()
        };
        compare_array(
            "packed prefill row 0 logits",
            &packed_logits.try_index(0).unwrap(),
            &ordinary_logits,
        );
        compare_states(
            "packed prefill row 0",
            &packed_states[0],
            &ordinary_prefill_state,
        );
        assert_eq!(
            BatchGreedyCandidate::new(&ordinary_logits.reshape(&[1, -1]).unwrap())
                .unwrap()
                .read(&[0])
                .unwrap(),
            [9375]
        );
        assert_eq!(
            BatchGreedyCandidate::new(&packed_logits)
                .unwrap()
                .read(&[0, 1])
                .unwrap(),
            [9375, 9375]
        );

        let token = Array::from_slice(&[9375], &[1]);
        let mut ordinary_decode_state = ordinary_prefill_state.clone();
        let ordinary_next = model
            .forward_token_for_greedy(&token, &mut ordinary_decode_state)
            .unwrap();

        let mut isolated_states = [
            ordinary_prefill_state.clone(),
            ordinary_prefill_state.clone(),
        ];
        let isolated_next = {
            let mut states = isolated_states.iter_mut().collect::<Vec<_>>();
            model
                .forward_batch_tokens_for_greedy(&[9375, 9375], &mut states)
                .unwrap()
        };
        compare_array(
            "isolated batch decode row 0 logits",
            &isolated_next.try_index(0).unwrap(),
            &ordinary_next,
        );
        compare_states(
            "isolated batch decode row 0",
            &isolated_states[0],
            &ordinary_decode_state,
        );
        assert_eq!(
            BatchGreedyCandidate::new(&ordinary_next.reshape(&[1, -1]).unwrap())
                .unwrap()
                .read(&[0])
                .unwrap(),
            [10383]
        );
        assert_eq!(
            BatchGreedyCandidate::new(&isolated_next)
                .unwrap()
                .read(&[0, 1])
                .unwrap(),
            [10383, 10383]
        );

        let packed_next = {
            let mut states = packed_states.iter_mut().collect::<Vec<_>>();
            model
                .forward_batch_tokens_for_greedy(&[9375, 9375], &mut states)
                .unwrap()
        };
        compare_array(
            "packed-prefill batch decode row 0 logits",
            &packed_next.try_index(0).unwrap(),
            &ordinary_next,
        );
        compare_states(
            "packed-prefill batch decode row 0",
            &packed_states[0],
            &ordinary_decode_state,
        );

        let expected = [
            9375, 10383, 2356, 3712, 783, 21900, 16, 2, 558, 74920, 28, 13320,
        ];
        for (step, &token) in expected.iter().enumerate().skip(1) {
            let token_array = Array::from_slice(&[token], &[1]);
            let ordinary_next = model
                .forward_token_for_greedy(&token_array, &mut ordinary_decode_state)
                .unwrap();
            let packed_next = {
                let mut states = packed_states.iter_mut().collect::<Vec<_>>();
                model
                    .forward_batch_tokens_for_greedy(&[token, token], &mut states)
                    .unwrap()
            };
            compare_array(
                &format!("teacher-forced step {step} logits"),
                &packed_next.try_index(0).unwrap(),
                &ordinary_next,
            );
            compare_states(
                &format!("teacher-forced step {step} row 0"),
                &packed_states[0],
                &ordinary_decode_state,
            );
        }
    }

    pub(crate) fn verify_batch_greedy_fixed64(model: &GigaChat4) -> GenerationResult {
        let prompt = crate::test_support::REAL_PROMPT;
        let ordinary = model.generate(&prompt, 64, u32::MAX).unwrap();
        assert_eq!(ordinary.output_ids.len(), 64);
        assert_eq!(
            ordinary.output_ids[..7],
            crate::test_support::REAL_OUTPUT_PREFIX
        );
        assert_eq!(
            crate::test_support::token_ids_sha256(&ordinary.output_ids),
            crate::test_support::REAL_FIXED64_SHA256
        );

        // Compare shorter batched prefixes against the full fixed64 ordinary output; the
        // complete fixed64 hash is already checked on the ordinary path above and in DFlash.
        for (batch_size, max_tokens) in [(2, 16), (4, 32)] {
            let requests = (0..batch_size)
                .map(|_| BatchRequest::new(prompt.to_vec(), max_tokens, u32::MAX))
                .collect::<Vec<_>>();
            let results = model.generate_batch(&requests).unwrap();
            assert_eq!(results.len(), batch_size);
            for (request_id, result) in results.iter().enumerate() {
                assert_eq!(result.request_id, request_id);
                assert_eq!(result.output_ids, ordinary.output_ids[..max_tokens]);
            }
        }

        let results = model
            .generate_batch(&[
                BatchRequest::new(prompt.to_vec(), 64, 21900),
                BatchRequest::new(prompt.to_vec(), 12, u32::MAX),
            ])
            .unwrap();
        assert_eq!(results[0].output_ids, ordinary.output_ids[..5]);
        assert!(results[0].stopped_on_eos);
        assert_eq!(results[1].output_ids, ordinary.output_ids[..12]);
        assert!(!results[1].stopped_on_eos);
        ordinary
    }

    pub(crate) fn verify_batch_distinct_128(model: &GigaChat4) {
        use crate::bench::deterministic_prompt;

        const DECODE_STEPS: usize = 8;
        let prompts = [deterministic_prompt(128, 0), deterministic_prompt(128, 1)];
        let mut ordinary_states = prompts
            .iter()
            .map(|prompt| {
                let mut state = model.initial_state().unwrap();
                let logits = model.prefill(prompt, &mut state).unwrap();
                (state, logits)
            })
            .collect::<Vec<_>>();
        let ordinary_outputs = ordinary_states
            .iter()
            .map(|(state, logits)| {
                let mut decode_state = state.clone();
                crate::test_support::greedy_decode_from_prefill(
                    model,
                    logits,
                    &mut decode_state,
                    DECODE_STEPS,
                )
            })
            .collect::<Vec<_>>();
        let mut packed_states = [
            model.initial_state().unwrap(),
            model.initial_state().unwrap(),
        ];
        let packed_logits = {
            let prompts = prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let mut states = packed_states.iter_mut().collect::<Vec<_>>();
            model.prefill_batch(&prompts, &mut states, 1024).unwrap()
        };
        for row in 0..prompts.len() {
            compare_array(
                &format!("distinct 128 prefill row {row} logits"),
                &packed_logits.try_index(row as i32).unwrap(),
                &ordinary_states[row].1,
            );
            compare_states(
                &format!("distinct 128 prefill row {row}"),
                &packed_states[row],
                &ordinary_states[row].0,
            );
        }

        for step in 0..DECODE_STEPS {
            let tokens = [ordinary_outputs[0][step], ordinary_outputs[1][step]];
            let ordinary_logits = ordinary_states
                .iter_mut()
                .zip(tokens)
                .map(|((state, _), token)| {
                    model.forward_token_for_greedy(&Array::from_slice(&[token], &[1]), state)
                })
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let packed_logits = {
                let mut states = packed_states.iter_mut().collect::<Vec<_>>();
                model
                    .forward_batch_tokens_for_greedy(&tokens, &mut states)
                    .unwrap()
            };
            for row in 0..prompts.len() {
                compare_array(
                    &format!("distinct 128 teacher-forced step {step} row {row} logits"),
                    &packed_logits.try_index(row as i32).unwrap(),
                    &ordinary_logits[row],
                );
                compare_states(
                    &format!("distinct 128 teacher-forced step {step} row {row}"),
                    &packed_states[row],
                    &ordinary_states[row].0,
                );
            }
        }

        let results = model
            .generate_batch(&[
                BatchRequest::new(prompts[0].clone(), DECODE_STEPS, u32::MAX),
                BatchRequest::new(prompts[1].clone(), DECODE_STEPS, u32::MAX),
            ])
            .unwrap();
        for row in 0..prompts.len() {
            assert_eq!(results[row].output_ids, ordinary_outputs[row]);
        }
    }
}
