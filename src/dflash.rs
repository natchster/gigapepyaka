use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::Path,
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::{
    Array, Dtype, array, nn, ops,
    ops::indexing::{IntoStrideBy, TryIndexOp},
    transforms,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{
    ops::{GatedNorm, Linear, Mlp, yarn_frequencies},
    weights::{DType, WeightRepository},
};

pub const DFLASH_SOURCE_REVISION: &str = "993ddc4c4fd0167ec4d1c595b77c402e96e2d32e";
pub const DFLASH_WEIGHT_SHA256: &str =
    "38cc13417f9af6de8df16f115a215f2682aa49c2f463f1783e54394d4e8f589c";
pub const DFLASH_TARGET_LAYERS: [usize; 5] = [1, 8, 15, 22, 29];
pub const DFLASH_BLOCK_SIZE: usize = 8;
pub const DFLASH_PROPOSALS: usize = DFLASH_BLOCK_SIZE - 1;

const HIDDEN: i32 = 2560;
const INTERMEDIATE: i32 = 8192;
const HEADS: i32 = 32;
const Q_RANK: i32 = 1536;
const KV_RANK: i32 = 512;
const NOPE: i32 = 128;
const ROPE: i32 = 64;
const VALUE: i32 = 128;
const GROUPS: i32 = 160;
const GROUP_WIDTH: i32 = 16;
const SELECTOR_RANK: i32 = 256;
const SELECTOR_TOP_K: i32 = 16;
const MASK_TOKEN_ID: u32 = 128016;
const DRAFT_TENSOR_COUNT: usize = 165;

#[derive(Debug, Clone)]
struct DynamicConv {
    base_kernel: Array,
    kernel_projection: Linear,
}

#[derive(Debug, Clone)]
struct DraftAttention {
    q_a_proj: Linear,
    q_a_layernorm: GatedNorm,
    q_b_proj: Linear,
    kv_a_proj_with_mqa: Linear,
    kv_a_layernorm: GatedNorm,
    kv_b_proj: Linear,
    gate_proj: Linear,
    o_proj: Linear,
}

#[derive(Debug, Clone)]
struct DraftLayer {
    input_layernorm: GatedNorm,
    attention_conv: DynamicConv,
    attention: DraftAttention,
    post_self_attn_layernorm: GatedNorm,
    post_attention_layernorm: GatedNorm,
    mlp_conv: DynamicConv,
    mlp: Mlp,
    post_feedforward_layernorm: GatedNorm,
}

#[derive(Debug, Clone)]
struct CandidateSelector {
    hidden_projection: Linear,
    predecessor_codebook: Array,
    successor_codebook: Array,
}

#[derive(Debug)]
pub struct DFlashDraft {
    fc: Linear,
    hidden_norm: GatedNorm,
    layers: Vec<DraftLayer>,
    norm: GatedNorm,
    selector: CandidateSelector,
    frequencies: Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashSchedule {
    Draft,
    Skip,
    Fallback,
}

#[derive(Debug, Default)]
pub struct DFlashAdaptivePolicy {
    last_context: Option<usize>,
    last_proposals: usize,
    recent: std::collections::VecDeque<(usize, usize)>,
    skip_remaining: usize,
    probe_next: bool,
    low_bursts: usize,
}

impl DFlashAdaptivePolicy {
    pub fn schedule(&mut self, context_len: usize) -> DFlashSchedule {
        self.observe(context_len);
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            if self.skip_remaining == 0 {
                self.probe_next = true;
            }
            self.record(context_len, 0);
            return DFlashSchedule::Skip;
        }
        if self.probe_next {
            self.probe_next = false;
            return DFlashSchedule::Draft;
        }
        if self.recent.len() == 4 {
            let (proposed, accepted) = self
                .recent
                .iter()
                .fold((0, 0), |(p, a), &(bp, ba)| (p + bp, a + ba));
            if accepted * 5 < proposed {
                self.low_bursts += 1;
                if self.low_bursts >= 2 {
                    return DFlashSchedule::Fallback;
                }
                self.skip_remaining = 3;
                self.record(context_len, 0);
                return DFlashSchedule::Skip;
            }
            self.low_bursts = 0;
        }
        DFlashSchedule::Draft
    }

    #[cfg(test)]
    pub fn should_draft(&mut self, context_len: usize) -> bool {
        self.schedule(context_len) == DFlashSchedule::Draft
    }

    pub fn record(&mut self, context_len: usize, proposals: usize) {
        self.last_context = Some(context_len);
        self.last_proposals = proposals;
    }

    fn observe(&mut self, context_len: usize) {
        let Some(previous) = self.last_context else {
            return;
        };
        if self.last_proposals == 0 {
            return;
        }
        let accepted = context_len
            .saturating_sub(previous)
            .saturating_sub(1)
            .min(self.last_proposals);
        if self.recent.len() == 4 {
            self.recent.pop_front();
        }
        self.recent.push_back((self.last_proposals, accepted));
    }
}

#[derive(Debug, Default)]
pub struct DFlashState {
    context_chunks: Vec<Array>,
    context_len: usize,
    cached_context: Option<Array>,
    pending_features: Vec<Vec<Array>>,
    adaptive: DFlashAdaptivePolicy,
}

impl DFlashState {
    pub fn schedule(&mut self) -> DFlashSchedule {
        self.adaptive.schedule(self.context_len())
    }

    pub fn record_adaptive(&mut self, proposals: usize) {
        self.adaptive.record(self.context_len(), proposals);
    }
    pub fn context_len(&self) -> usize {
        self.context_len + self.pending_features.len()
    }

    pub(crate) fn observe(&mut self, features: Vec<Array>) {
        self.pending_features.push(features);
        self.cached_context = None;
    }

    pub(crate) fn observe_chunk(&mut self, draft: &DFlashDraft, features: &[Array]) -> Result<()> {
        if features.len() != DFLASH_TARGET_LAYERS.len() {
            bail!(
                "DFlash expected five captured feature matrices, got {}",
                features.len()
            );
        }
        let projected = draft.project_features(features)?;
        self.context_len = self
            .context_len
            .checked_add(projected.shape()[0] as usize)
            .context("DFlash context length overflow")?;
        self.context_chunks.push(projected);
        self.cached_context = None;
        Ok(())
    }

    pub(crate) fn evaluate(&self) -> Result<()> {
        for chunk in &self.context_chunks {
            transforms::eval([chunk])?;
        }
        Ok(())
    }

    fn flush_pending(&mut self, draft: &DFlashDraft) -> Result<()> {
        if self.pending_features.is_empty() {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(self.pending_features.len());
        for features in self.pending_features.drain(..) {
            if features.len() != DFLASH_TARGET_LAYERS.len() {
                bail!("DFlash target feature count must be five");
            }
            rows.push(ops::stack(&features, 0)?);
        }
        let stacked = ops::stack(&rows, 0)?;
        let count = stacked.shape()[0];
        let joined = stacked.reshape(&[count, HIDDEN * DFLASH_TARGET_LAYERS.len() as i32])?;
        let projected = draft.hidden_norm.forward(&draft.fc.forward(&joined)?)?;
        self.context_len = self
            .context_len
            .checked_add(count as usize)
            .context("DFlash context length overflow")?;
        self.context_chunks.push(projected);
        self.cached_context = None;
        Ok(())
    }

    fn context(&mut self, draft: &DFlashDraft) -> Result<Array> {
        self.flush_pending(draft)?;
        if let Some(context) = &self.cached_context {
            return Ok(context.clone());
        }
        if self.context_chunks.is_empty() {
            bail!("DFlash requires at least one observed target position");
        }
        let refs = self.context_chunks.iter().collect::<Vec<_>>();
        let context = ops::concatenate(&refs, 0)?;
        self.cached_context = Some(context.clone());
        Ok(context)
    }
}

impl DFlashDraft {
    pub fn load(model_root: &Path) -> Result<Self> {
        let root = model_root.join("dflash_draft");
        let config_path = root.join("config.json");
        let config: DFlashConfig = read_json(&config_path)?;
        config.validate()?;
        let weights_path = root.join("model.safetensors");
        validate_file_sha256(&weights_path, DFLASH_WEIGHT_SHA256)?;
        let repository = WeightRepository::load_single_file(&weights_path)
            .with_context(|| format!("invalid DFlash SafeTensors at {}", weights_path.display()))?;
        validate_tensor_specs(&repository)?;
        let arrays = Array::load_safetensors(&weights_path).with_context(|| {
            format!(
                "could not load DFlash arrays from {}",
                weights_path.display()
            )
        })?;
        if arrays.len() != DRAFT_TENSOR_COUNT {
            bail!(
                "DFlash MLX loader returned {} tensors; expected {DRAFT_TENSOR_COUNT}",
                arrays.len()
            );
        }
        for (name, array) in &arrays {
            let metadata = repository
                .tensor_metadata(name)
                .ok_or_else(|| anyhow!("unexpected DFlash MLX tensor '{name}'"))?;
            let expected_shape = metadata
                .shape
                .iter()
                .map(|&dimension| dimension as i32)
                .collect::<Vec<_>>();
            if array.dtype() != Dtype::Bfloat16 || array.shape() != expected_shape {
                bail!("DFlash MLX tensor '{name}' does not match validated metadata");
            }
        }
        Self::from_arrays(arrays.into_iter().collect())
    }

    fn from_arrays(arrays: BTreeMap<String, Array>) -> Result<Self> {
        let mut weights = DraftWeightMap { arrays };
        let fc = weights.linear("fc")?;
        let hidden_norm = weights.gated_norm("hidden_norm")?;
        let mut layers = Vec::with_capacity(5);
        for index in 0..5 {
            let prefix = format!("layers.{index}");
            layers.push(DraftLayer {
                input_layernorm: weights.gated_norm(&format!("{prefix}.input_layernorm"))?,
                attention_conv: weights.dynamic_conv(&format!("{prefix}.attention_conv"))?,
                attention: DraftAttention {
                    q_a_proj: weights.linear(&format!("{prefix}.self_attn.q_a_proj"))?,
                    q_a_layernorm: weights
                        .gated_norm(&format!("{prefix}.self_attn.q_a_layernorm"))?,
                    q_b_proj: weights.linear(&format!("{prefix}.self_attn.q_b_proj"))?,
                    kv_a_proj_with_mqa: weights
                        .linear(&format!("{prefix}.self_attn.kv_a_proj_with_mqa"))?,
                    kv_a_layernorm: weights
                        .gated_norm(&format!("{prefix}.self_attn.kv_a_layernorm"))?,
                    kv_b_proj: weights.linear(&format!("{prefix}.self_attn.kv_b_proj"))?,
                    gate_proj: weights.linear(&format!("{prefix}.self_attn.gate_proj"))?,
                    o_proj: weights.linear(&format!("{prefix}.self_attn.o_proj"))?,
                },
                post_self_attn_layernorm: weights
                    .gated_norm(&format!("{prefix}.post_self_attn_layernorm"))?,
                post_attention_layernorm: weights
                    .gated_norm(&format!("{prefix}.post_attention_layernorm"))?,
                mlp_conv: weights.dynamic_conv(&format!("{prefix}.mlp_conv"))?,
                mlp: weights.mlp(&format!("{prefix}.mlp"))?,
                post_feedforward_layernorm: weights
                    .gated_norm(&format!("{prefix}.post_feedforward_layernorm"))?,
            });
        }
        let norm = weights.gated_norm("norm")?;
        let selector = CandidateSelector {
            hidden_projection: weights.linear("candidate_selector.hidden_projection")?,
            predecessor_codebook: weights.array("candidate_selector.predecessor_codebook")?,
            successor_codebook: weights.array("candidate_selector.successor_codebook")?,
        };
        if !weights.arrays.is_empty() {
            bail!("unconsumed DFlash tensors: {:?}", weights.arrays.keys());
        }
        Ok(Self {
            fc,
            hidden_norm,
            layers,
            norm,
            selector,
            frequencies: yarn_frequencies()?,
        })
    }

    fn project_features(&self, features: &[Array]) -> Result<Array> {
        if features.len() != DFLASH_TARGET_LAYERS.len() {
            bail!("DFlash requires features from layers 1, 8, 15, 22, and 29");
        }
        let refs = features.iter().collect::<Vec<_>>();
        let joined = ops::concatenate(&refs, -1)?;
        Ok(self.hidden_norm.forward(&self.fc.forward(&joined)?)?)
    }

    pub fn propose(
        &self,
        anchor: u32,
        embeddings: &Array,
        lm_head: &Linear,
        state: &mut DFlashState,
    ) -> Result<Vec<u32>> {
        if anchor >= 128_256 {
            bail!("DFlash anchor {anchor} is outside the target vocabulary");
        }
        let context = state.context(self)?;
        let ids = [
            anchor,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
            MASK_TOKEN_ID,
        ];
        let index = Array::from_slice(&ids, &[DFLASH_BLOCK_SIZE as i32]);
        let mut x = embeddings.take_axis(&index, 0)?;
        for layer in &self.layers {
            let normalized = layer.input_layernorm.forward(&x)?;
            let (attention_input, coefficients) =
                prepare_convolution(&normalized, &layer.attention_conv)?;
            let attention = self.attention(&attention_input, &context, &layer.attention)?;
            let attention = dynamic_convolution(
                &attention,
                &coefficients,
                &layer.attention_conv.base_kernel,
                1,
            )?;
            x = x.add(layer.post_self_attn_layernorm.forward(&attention)?)?;

            let normalized = layer.post_attention_layernorm.forward(&x)?;
            let (mlp_input, coefficients) = prepare_convolution(&normalized, &layer.mlp_conv)?;
            let mlp = layer.mlp.forward(&mlp_input)?;
            let mlp = dynamic_convolution(&mlp, &coefficients, &layer.mlp_conv.base_kernel, 1)?;
            x = x.add(layer.post_feedforward_layernorm.forward(&mlp)?)?;
        }
        let hidden = self
            .norm
            .forward(&x)?
            .try_index(0..DFLASH_PROPOSALS as i32)?;
        let logits = lm_head.forward(&hidden)?.as_dtype(Dtype::Float32)?;
        select_candidate_path(anchor, &logits, &hidden, &self.selector)
    }

    fn attention(&self, x: &Array, context: &Array, weights: &DraftAttention) -> Result<Array> {
        let context_len = context.shape()[0];
        let latent = weights
            .q_a_layernorm
            .forward(&weights.q_a_proj.forward(x)?)?
            .multiply(array!((2560.0_f32 / 1536.0).sqrt()).as_dtype(Dtype::Bfloat16)?)?;
        let query = weights.q_b_proj.forward(&latent)?.reshape(&[
            DFLASH_BLOCK_SIZE as i32,
            HEADS,
            NOPE + ROPE,
        ])?;
        let query_nope = query.try_index((.., .., 0..NOPE))?;
        let query_rope = query.try_index((.., .., NOPE..))?;
        let query_rope = rotary_chunk(&query_rope, &self.frequencies, context_len)?;
        let query = ops::concatenate(&[&query_nope, &query_rope], -1)?;

        let combined = ops::concatenate(&[context, x], 0)?;
        let latents = weights.kv_a_proj_with_mqa.forward(&combined)?;
        let kv = latents.try_index((.., 0..KV_RANK))?;
        let key_rope = latents.try_index((.., KV_RANK..))?;
        let kv = weights
            .kv_a_layernorm
            .forward(&kv)?
            .multiply(array!(5.0_f32.sqrt()).as_dtype(Dtype::Bfloat16)?)?;
        let length = context_len + DFLASH_BLOCK_SIZE as i32;
        let kv = weights
            .kv_b_proj
            .forward(&kv)?
            .reshape(&[length, HEADS, NOPE + VALUE])?;
        let key_nope = kv.try_index((.., .., 0..NOPE))?;
        let values = kv.try_index((.., .., NOPE..))?;
        let key_rope =
            rotary_chunk(&key_rope, &self.frequencies, 0)?.reshape(&[length, 1, ROPE])?;
        let key_rope = ops::broadcast_to(&key_rope, &[length, HEADS, ROPE])?;
        let keys = ops::concatenate(&[&key_nope, &key_rope], -1)?;
        let attended = attention_values(&query, &keys, &values)?;
        let gate = nn::sigmoid(weights.gate_proj.forward(x)?.as_dtype(Dtype::Float32)?)?;
        let gated = attended.multiply(gate)?.as_dtype(Dtype::Bfloat16)?;
        Ok(weights.o_proj.forward(&gated)?)
    }
}

fn prepare_convolution(x: &Array, weights: &DynamicConv) -> Result<(Array, Array)> {
    let delta = weights
        .kernel_projection
        .forward(x)?
        .reshape(&[-1, 2, 2, GROUPS])?;
    let first = delta.try_index((.., 0, .., ..))?;
    let second = delta.try_index((.., 1, .., ..))?;
    Ok((
        dynamic_convolution(x, &first, &weights.base_kernel, 0)?,
        second,
    ))
}

fn dynamic_convolution(
    x: &Array,
    delta: &Array,
    base_kernel: &Array,
    side: usize,
) -> Result<Array> {
    if x.ndim() != 2 || delta.ndim() != 3 || delta.shape()[1] != 2 {
        bail!("invalid DFlash dynamic-convolution input shapes");
    }
    let length = x.shape()[0];
    let width = x.shape()[1];
    let groups = delta.shape()[2];
    if delta.shape()[0] != length || groups == 0 || width % groups != 0 {
        bail!("invalid DFlash dynamic-convolution group shapes");
    }
    let group_width = width / groups;
    if delta.shape() != [length, 2, groups] {
        bail!("invalid DFlash dynamic-convolution delta shape");
    }
    let [sides, taps, base_width] = base_kernel.shape() else {
        bail!("DFlash base kernel must have shape [2, 2, hidden]");
    };
    if *sides != 2 || *taps != 2 || *base_width != width || side >= 2 {
        bail!("invalid DFlash base-kernel shape or side");
    }
    let blocks = x.reshape(&[length, groups, group_width])?;
    let zeros = ops::zeros_like(&blocks.try_index(0..1)?)?;
    let shifted = ops::concatenate(&[&zeros, &blocks.try_index(0..length - 1)?], 0)?;
    let base = base_kernel
        .try_index(side as i32)?
        .reshape(&[1, 2, groups, group_width])?;
    let coefficients = base.add(delta.expand_dims(-1)?)?;
    let current = coefficients.try_index((.., 0, .., ..))?.multiply(&blocks)?;
    let previous = coefficients
        .try_index((.., 1, .., ..))?
        .multiply(&shifted)?;
    Ok(current.add(previous)?.reshape(&[length, width])?)
}

fn rotary_chunk(x: &Array, frequencies: &Array, start: i32) -> Result<Array> {
    let shape = x.shape().to_vec();
    if shape.len() < 2 || shape[0] == 0 || shape[shape.len() - 1] != ROPE {
        bail!("invalid DFlash rotary shape {shape:?}");
    }
    let length = shape[0];
    let rows = x.size() as i32 / ROPE;
    let matrix = x.reshape(&[rows, ROPE])?;
    let even = matrix.try_index((.., (0..ROPE).stride_by(2)))?;
    let odd = matrix.try_index((.., (1..ROPE).stride_by(2)))?;
    let positions = ops::arange::<_, f32>(None, length, None)?
        .add(array!(start as f32))?
        .reshape(&[length, 1])?;
    let positions = ops::broadcast_to(&positions, &[length, rows / length])?.reshape(&[rows, 1])?;
    let angle = positions.multiply(frequencies.reshape(&[1, 32])?)?;
    let cosine = ops::cos(&angle)?.as_dtype(Dtype::Bfloat16)?;
    let sine = ops::sin(&angle)?.as_dtype(Dtype::Bfloat16)?;
    let rotated_even = even.multiply(&cosine)?.subtract(odd.multiply(&sine)?)?;
    let rotated_odd = odd.multiply(cosine)?.add(even.multiply(sine)?)?;
    Ok(ops::concatenate(&[&rotated_even, &rotated_odd], -1)?.reshape(&shape)?)
}

fn attention_values(query: &Array, keys: &Array, values: &Array) -> Result<Array> {
    if query.shape() != [DFLASH_BLOCK_SIZE as i32, HEADS, NOPE + ROPE]
        || keys.ndim() != 3
        || keys.shape()[1..] != [HEADS, NOPE + ROPE]
        || values.shape() != [keys.shape()[0], HEADS, VALUE]
    {
        bail!("invalid DFlash attention shapes");
    }
    let query = query.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 0, 2])?;
    let keys = keys.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 2, 0])?;
    let scale = (1.0 + 0.1 * 32.0_f32.ln()).powi(2) / 192.0_f32.sqrt();
    let scores = query.matmul(keys)?.multiply(array!(scale))?;
    let probabilities = ops::softmax_axis(&scores, -1, None)?;
    let values = values
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?;
    Ok(probabilities
        .matmul(values)?
        .transpose_axes(&[1, 0, 2])?
        .reshape(&[DFLASH_BLOCK_SIZE as i32, HEADS * VALUE])?)
}

fn select_candidate_path(
    anchor: u32,
    logits: &Array,
    hidden: &Array,
    selector: &CandidateSelector,
) -> Result<Vec<u32>> {
    let selector_input = match &selector.hidden_projection {
        Linear::Dense { weight } => weight.shape()[1],
        Linear::AffineQ8 { weight, .. } => weight.shape()[1] * 4,
    };
    if logits.ndim() != 2
        || logits.shape()[0] != DFLASH_PROPOSALS as i32
        || hidden.shape() != [DFLASH_PROPOSALS as i32, selector_input]
        || logits.shape()[1] < SELECTOR_TOP_K
    {
        bail!("invalid DFlash candidate-selection shapes");
    }
    let partitioned = ops::argpartition_axis(logits.negative()?, SELECTOR_TOP_K - 1, -1)?;
    let ids = partitioned.try_index((.., 0..SELECTOR_TOP_K))?;
    let selected_logits = ops::indexing::take_along_axis(logits, &ids, -1)?;
    let unary = ops::tanh(selected_logits / 30.0)? * 30.0;
    let state = selector.hidden_projection.forward(hidden)?;
    let mut chosen = Array::from_slice(&[anchor], &[1]);
    let mut selected = Vec::with_capacity(DFLASH_PROPOSALS);
    for slot in 0..DFLASH_PROPOSALS {
        let slot_ids = ids.try_index(slot as i32)?;
        let successor = selector
            .successor_codebook
            .take_axis(&slot_ids, 0)?
            .as_dtype(Dtype::Float32)?;
        let predecessor = selector
            .predecessor_codebook
            .take_axis(&chosen, 0)?
            .reshape(&[SELECTOR_RANK])?
            .multiply(state.try_index(slot as i32)?)?
            .as_dtype(Dtype::Float32)?;
        let edge = successor.matmul(predecessor)?;
        let scores = unary.try_index(slot as i32)?.add(edge)?;
        let choice = ops::indexing::argmax(&scores, None)?;
        chosen = slot_ids.take_axis(&choice, 0)?.reshape(&[1])?;
        selected.push(chosen.clone());
    }
    let path = ops::concatenate(&selected, 0)?;
    let valid = ops::all(logits.is_finite()?, None)?
        .as_dtype(Dtype::Uint32)?
        .reshape(&[1])?;
    let packed = ops::concatenate(&[&valid, &path], 0)?;
    transforms::eval([&packed])?;
    let packed = packed.to_vec_exact::<u32>()?;
    if packed[0] != 1 {
        bail!("non-finite DFlash logits");
    }
    Ok(packed[1..].to_vec())
}

#[derive(Debug)]
struct DraftWeightMap {
    arrays: BTreeMap<String, Array>,
}

impl DraftWeightMap {
    fn array(&mut self, name: &str) -> Result<Array> {
        self.arrays
            .remove(name)
            .ok_or_else(|| anyhow!("missing DFlash tensor '{name}'"))
    }

    fn linear(&mut self, prefix: &str) -> Result<Linear> {
        let weight = self.array(&format!("{prefix}.weight"))?;
        if weight.dtype() != Dtype::Bfloat16 {
            bail!("DFlash projection '{prefix}' must be BF16");
        }
        Ok(Linear::Dense { weight })
    }

    fn gated_norm(&mut self, prefix: &str) -> Result<GatedNorm> {
        Ok(GatedNorm {
            weight: self.array(&format!("{prefix}.weight"))?,
            gate_up_projection: self.linear(&format!("{prefix}.gate_up_projection"))?,
            gate_down_projection: self.linear(&format!("{prefix}.gate_down_projection"))?,
        })
    }

    fn mlp(&mut self, prefix: &str) -> Result<Mlp> {
        Ok(Mlp {
            gate_proj: self.linear(&format!("{prefix}.gate_proj"))?,
            up_proj: self.linear(&format!("{prefix}.up_proj"))?,
            down_proj: self.linear(&format!("{prefix}.down_proj"))?,
        })
    }

    fn dynamic_conv(&mut self, prefix: &str) -> Result<DynamicConv> {
        Ok(DynamicConv {
            base_kernel: self.array(&format!("{prefix}.base_kernel"))?,
            kernel_projection: self.linear(&format!("{prefix}.kernel_projection"))?,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DFlashConfig {
    hidden_size: usize,
    intermediate_size: usize,
    hidden_act: String,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f64,
    attention_bias: bool,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    q_lora_rank: usize,
    architectures: Vec<String>,
    model_type: String,
    torch_dtype: String,
    num_hidden_layers: usize,
    norm_type: String,
    layernorm_type: String,
    gated_attention: bool,
    use_mla_scaling_factor: bool,
    rope_parameters: RopeConfig,
    dflash_config: NestedDFlashConfig,
    layernorm_gating_weight: f64,
    swiglu_limit: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeConfig {
    beta_fast: usize,
    beta_slow: usize,
    factor: f64,
    mscale: f64,
    mscale_all_dim: f64,
    original_max_position_embeddings: usize,
    rope_type: String,
    rope_theta: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NestedDFlashConfig {
    num_target_layers: usize,
    target_layer_ids: Vec<usize>,
    block_size: usize,
    mask_token_id: u32,
    context_input_norm: String,
    shift_label: bool,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    attention_mode: String,
    final_logit_softcapping: f64,
}

impl DFlashConfig {
    fn validate(&self) -> Result<()> {
        let dimensions = [
            ("hidden_size", self.hidden_size, HIDDEN as usize),
            (
                "intermediate_size",
                self.intermediate_size,
                INTERMEDIATE as usize,
            ),
            ("vocab_size", self.vocab_size, 128_256),
            (
                "max_position_embeddings",
                self.max_position_embeddings,
                1_048_576,
            ),
            (
                "num_attention_heads",
                self.num_attention_heads,
                HEADS as usize,
            ),
            (
                "num_key_value_heads",
                self.num_key_value_heads,
                HEADS as usize,
            ),
            ("qk_nope_head_dim", self.qk_nope_head_dim, NOPE as usize),
            ("qk_rope_head_dim", self.qk_rope_head_dim, ROPE as usize),
            ("v_head_dim", self.v_head_dim, VALUE as usize),
            ("kv_lora_rank", self.kv_lora_rank, KV_RANK as usize),
            ("q_lora_rank", self.q_lora_rank, Q_RANK as usize),
            ("num_hidden_layers", self.num_hidden_layers, 5),
        ];
        for (name, actual, expected) in dimensions {
            if actual != expected {
                bail!("invalid DFlash {name}: expected {expected}, got {actual}");
            }
        }
        if self.architectures != ["GigaChat4DFlash2DraftModel"]
            || self.model_type != "gigachat4"
            || self.torch_dtype != "bfloat16"
            || self.hidden_act != "silu"
            || self.norm_type != "GatedNorm"
            || self.layernorm_type != "pre_post"
        {
            bail!("unsupported DFlash architecture, dtype, activation, or normalization");
        }
        if self.attention_bias
            || !self.gated_attention
            || !self.use_mla_scaling_factor
            || self.rms_norm_eps != 1e-6
            || self.layernorm_gating_weight != 2.0
            || self.swiglu_limit != 10.0
        {
            bail!("unsupported DFlash attention or numerical configuration");
        }
        let rope = &self.rope_parameters;
        if rope.beta_fast != 32
            || rope.beta_slow != 1
            || rope.factor != 32.0
            || rope.mscale != 1.0
            || rope.mscale_all_dim != 1.0
            || rope.original_max_position_embeddings != 32_768
            || rope.rope_type != "yarn"
            || rope.rope_theta != 100_000.0
        {
            bail!("unsupported DFlash YaRN configuration");
        }
        let dflash = &self.dflash_config;
        if dflash.num_target_layers != 32
            || dflash.target_layer_ids != DFLASH_TARGET_LAYERS
            || dflash.block_size != DFLASH_BLOCK_SIZE
            || dflash.mask_token_id != MASK_TOKEN_ID
            || dflash.context_input_norm != "none"
            || !dflash.shift_label
            || dflash.conv_kernel_size != 2
            || dflash.conv_group_size != GROUP_WIDTH as usize
            || dflash.selector_rank != SELECTOR_RANK as usize
            || dflash.selector_top_k != SELECTOR_TOP_K as usize
            || dflash.attention_mode != "mla"
            || dflash.final_logit_softcapping != 30.0
        {
            bail!("unsupported nested DFlash2 configuration");
        }
        Ok(())
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let data = fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
    serde_json::from_slice(&data).with_context(|| format!("could not parse {}", path.display()))
}

fn validate_file_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut file =
        File::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("could not hash {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != expected {
        bail!("DFlash weight SHA-256 mismatch: expected {expected}, got {actual}");
    }
    Ok(())
}

fn expected_tensor_specs() -> BTreeMap<String, (DType, Vec<usize>)> {
    let mut specs = BTreeMap::new();
    let mut insert = |name: String, shape: &[usize]| {
        specs.insert(name, (DType::Bf16, shape.to_vec()));
    };
    insert(
        "candidate_selector.hidden_projection.weight".into(),
        &[256, 2560],
    );
    insert(
        "candidate_selector.predecessor_codebook".into(),
        &[128256, 256],
    );
    insert(
        "candidate_selector.successor_codebook".into(),
        &[128256, 256],
    );
    insert("fc.weight".into(), &[2560, 12800]);
    insert_norm(&mut insert, "hidden_norm", 2560);
    insert_norm(&mut insert, "norm", 2560);
    for layer in 0..5 {
        let prefix = format!("layers.{layer}");
        insert_norm(&mut insert, &format!("{prefix}.input_layernorm"), 2560);
        insert_norm(
            &mut insert,
            &format!("{prefix}.post_self_attn_layernorm"),
            2560,
        );
        insert_norm(
            &mut insert,
            &format!("{prefix}.post_attention_layernorm"),
            2560,
        );
        insert_norm(
            &mut insert,
            &format!("{prefix}.post_feedforward_layernorm"),
            2560,
        );
        for name in ["attention_conv", "mlp_conv"] {
            insert(format!("{prefix}.{name}.base_kernel"), &[2, 2, 2560]);
            insert(
                format!("{prefix}.{name}.kernel_projection.weight"),
                &[640, 2560],
            );
        }
        let attention = format!("{prefix}.self_attn");
        insert(format!("{attention}.q_a_proj.weight"), &[1536, 2560]);
        insert_norm(&mut insert, &format!("{attention}.q_a_layernorm"), 1536);
        insert(format!("{attention}.q_b_proj.weight"), &[6144, 1536]);
        insert(
            format!("{attention}.kv_a_proj_with_mqa.weight"),
            &[576, 2560],
        );
        insert_norm(&mut insert, &format!("{attention}.kv_a_layernorm"), 512);
        insert(format!("{attention}.kv_b_proj.weight"), &[8192, 512]);
        insert(format!("{attention}.gate_proj.weight"), &[4096, 2560]);
        insert(format!("{attention}.o_proj.weight"), &[2560, 4096]);
        insert(format!("{prefix}.mlp.gate_proj.weight"), &[8192, 2560]);
        insert(format!("{prefix}.mlp.up_proj.weight"), &[8192, 2560]);
        insert(format!("{prefix}.mlp.down_proj.weight"), &[2560, 8192]);
    }
    specs
}

fn insert_norm(insert: &mut impl FnMut(String, &[usize]), prefix: &str, hidden: usize) {
    insert(format!("{prefix}.weight"), &[hidden]);
    insert(format!("{prefix}.gate_up_projection.weight"), &[16, hidden]);
    insert(
        format!("{prefix}.gate_down_projection.weight"),
        &[hidden, 16],
    );
}

fn validate_tensor_specs(repository: &WeightRepository) -> Result<()> {
    let expected = expected_tensor_specs();
    if repository.tensor_count() != expected.len() {
        bail!(
            "DFlash tensor count is {}; expected {}",
            repository.tensor_count(),
            expected.len()
        );
    }
    for (name, (dtype, shape)) in expected {
        let metadata = repository
            .tensor_metadata(&name)
            .ok_or_else(|| anyhow!("missing DFlash tensor '{name}'"))?;
        if metadata.dtype != dtype {
            bail!(
                "DFlash tensor '{name}' must be BF16, got {:?}",
                metadata.dtype
            );
        }
        if metadata.shape != shape {
            bail!(
                "DFlash tensor '{name}' has shape {:?}; expected {:?}",
                metadata.shape,
                shape
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use half::bf16;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    use super::*;

    fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
        let values = values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    fn valid_config() -> Value {
        json!({
            "hidden_size": 2560,
            "intermediate_size": 8192,
            "hidden_act": "silu",
            "vocab_size": 128256,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "architectures": ["GigaChat4DFlash2DraftModel"],
            "model_type": "gigachat4",
            "torch_dtype": "bfloat16",
            "num_hidden_layers": 5,
            "norm_type": "GatedNorm",
            "layernorm_type": "pre_post",
            "gated_attention": true,
            "use_mla_scaling_factor": true,
            "rope_parameters": {
                "beta_fast": 32, "beta_slow": 1, "factor": 32.0,
                "mscale": 1.0, "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 32768,
                "rope_type": "yarn", "rope_theta": 100000.0
            },
            "dflash_config": {
                "num_target_layers": 32,
                "target_layer_ids": [1, 8, 15, 22, 29],
                "block_size": 8, "mask_token_id": 128016,
                "context_input_norm": "none", "shift_label": true,
                "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16,
                "attention_mode": "mla", "final_logit_softcapping": 30.0
            },
            "layernorm_gating_weight": 2.0,
            "swiglu_limit": 10.0
        })
    }

    #[test]
    fn config_validation_is_strict_and_checks_nested_dflash_settings() {
        let config: DFlashConfig = serde_json::from_value(valid_config()).unwrap();
        config.validate().unwrap();
        let mut wrong = valid_config();
        wrong["dflash_config"]["target_layer_ids"] = json!([1, 8, 15, 22, 30]);
        let config: DFlashConfig = serde_json::from_value(wrong).unwrap();
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("nested")
        );
        let mut unknown = valid_config();
        unknown["unexpected"] = json!(true);
        assert!(serde_json::from_value::<DFlashConfig>(unknown).is_err());
    }

    #[test]
    fn digest_validation_accepts_only_the_pinned_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        fs::write(&path, b"draft").unwrap();
        let digest = format!("{:x}", Sha256::digest(b"draft"));
        validate_file_sha256(&path, &digest).unwrap();
        assert!(validate_file_sha256(&path, DFLASH_WEIGHT_SHA256).is_err());
        fs::write(&path, b"changed").unwrap();
        assert!(validate_file_sha256(&path, &digest).is_err());
    }

    #[test]
    fn adaptive_dflash_skips_low_acceptance_bursts_and_probes_again() {
        let mut policy = DFlashAdaptivePolicy::default();
        let mut context = 0;
        for _ in 0..4 {
            assert!(policy.should_draft(context));
            policy.record(context, 7);
            context += 1;
        }
        for _ in 0..4 {
            assert!(!policy.should_draft(context));
            context += 1;
        }
        assert!(policy.should_draft(context));
    }

    #[test]
    fn adaptive_dflash_falls_back_after_a_second_low_acceptance_probe() {
        let mut policy = DFlashAdaptivePolicy::default();
        let mut context = 0;
        for _ in 0..4 {
            assert_eq!(policy.schedule(context), DFlashSchedule::Draft);
            policy.record(context, 7);
            context += 1;
        }
        for _ in 0..4 {
            assert_eq!(policy.schedule(context), DFlashSchedule::Skip);
            context += 1;
        }
        assert_eq!(policy.schedule(context), DFlashSchedule::Draft);
        policy.record(context, 7);
        context += 1;
        assert_eq!(policy.schedule(context), DFlashSchedule::Fallback);
    }

    #[test]
    fn adaptive_dflash_keeps_high_acceptance_blocks_enabled() {
        let mut policy = DFlashAdaptivePolicy::default();
        let mut context = 0;
        for _ in 0..12 {
            assert!(policy.should_draft(context));
            policy.record(context, 7);
            context += 8;
        }
    }

    #[test]
    fn schema_contains_all_165_expected_bf16_tensors() {
        let specs = expected_tensor_specs();
        assert_eq!(specs.len(), DRAFT_TENSOR_COUNT);
        assert_eq!(specs["fc.weight"].1, [2560, 12800]);
        assert_eq!(specs["layers.4.self_attn.kv_b_proj.weight"].1, [8192, 512]);
        assert!(specs.values().all(|(dtype, _)| *dtype == DType::Bf16));
    }

    #[test]
    fn dynamic_convolution_uses_zero_prefix_and_both_taps_per_group() {
        let x = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
        let delta = bf16_array(&[0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.25, -0.25], &[2, 2, 2]);
        let base = bf16_array(
            &[
                1.0, 2.0, 3.0, 4.0, 0.5, 1.0, 1.5, 2.0, -1.0, 1.0, 0.5, -0.5, 2.0, 1.0, 0.0, -1.0,
            ],
            &[2, 2, 4],
        );
        let output = dynamic_convolution(&x, &delta, &base, 0).unwrap();
        assert_eq!(output.shape(), [2, 4]);
        assert_eq!(
            output.to_vec_cast::<f32>().unwrap(),
            [1.0, 4.0, 9.0, 16.0, 8.25, 17.5, 21.25, 35.0]
        );
        let other = dynamic_convolution(&x, &delta, &base, 1).unwrap();
        assert_eq!(
            other.to_vec_cast::<f32>().unwrap(),
            [-1.0, 2.0, 1.5, -2.0, -0.25, 11.5, -0.75, -13.0]
        );
    }

    #[test]
    fn attention_softmaxes_over_keys_not_queries_and_preserves_head_values() {
        let length = 16;
        let query = ops::zeros_dtype(&[8, 32, 192], Dtype::Bfloat16).unwrap();
        let keys = ops::zeros_dtype(&[length, 32, 192], Dtype::Bfloat16).unwrap();
        let values = (0..length * 32 * 128)
            .map(|index| bf16::from_f32((index / 128 % 32 + 1) as f32))
            .collect::<Vec<_>>();
        let values = Array::from_slice(&values, &[length, 32, 128]);

        let output = attention_values(&query, &keys, &values).unwrap();

        assert_eq!(output.shape(), [8, 4096]);
        let output = output.to_vec_cast::<f32>().unwrap();
        for token in 0..8 {
            for head in 0..32 {
                let row = &output[(token * 32 + head) * 128..(token * 32 + head + 1) * 128];
                assert!(row.iter().all(|&value| value == (head + 1) as f32));
            }
        }
    }

    #[test]
    fn candidate_selection_matches_sequential_predecessor_successor_reference() {
        let vocab = 20;
        let slots = 7;
        let logits = (0..slots * vocab)
            .map(|index| ((index * 17 + index / vocab * 7) % 41) as f32 * 0.25 - 5.0)
            .collect::<Vec<_>>();
        let hidden = (0..slots * 256)
            .map(|index| ((index * 13) % 19) as f32 * 0.125 - 1.0)
            .collect::<Vec<_>>();
        let predecessor = (0..vocab * 256)
            .map(|index| ((index * 11 + 3) % 17) as f32 * 0.125 - 1.0)
            .collect::<Vec<_>>();
        let successor = (0..vocab * 256)
            .map(|index| ((index * 7 + 5) % 23) as f32 * 0.125 - 1.25)
            .collect::<Vec<_>>();
        let projection = (0..256 * 256)
            .map(|index| if index % 257 == 0 { 0.125 } else { 0.0 })
            .collect::<Vec<_>>();
        let selector = CandidateSelector {
            hidden_projection: Linear::Dense {
                weight: bf16_array(&projection, &[256, 256]),
            },
            predecessor_codebook: bf16_array(&predecessor, &[vocab, 256]),
            successor_codebook: bf16_array(&successor, &[vocab, 256]),
        };

        let actual = select_candidate_path(
            3,
            &bf16_array(&logits, &[slots, vocab]),
            &bf16_array(&hidden, &[slots, 256]),
            &selector,
        )
        .unwrap();

        let round = |value: f32| bf16::from_f32(value).to_f32();
        let mut candidates = Vec::new();
        for slot in 0..slots as usize {
            let mut row = (0..vocab as usize)
                .map(|token| (token as u32, round(logits[slot * vocab as usize + token])))
                .collect::<Vec<_>>();
            row.sort_by(|a, b| b.1.total_cmp(&a.1));
            row.truncate(16);
            candidates.push(row);
        }
        let mut expected = Vec::new();
        let mut chosen = 3_usize;
        for slot in 0..slots as usize {
            let state = (0..256)
                .map(|index| round(hidden[slot * 256 + index]) * 0.125)
                .collect::<Vec<_>>();
            let best = candidates[slot]
                .iter()
                .map(|&(token, logit)| {
                    let unary = 30.0 * (logit / 30.0).tanh();
                    let edge = (0..256).fold(0.0, |sum, index| {
                        let p = round(predecessor[chosen * 256 + index] * state[index]);
                        let s = round(successor[token as usize * 256 + index]);
                        sum + p * s
                    });
                    (token, unary + edge)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            expected.push(best.0);
            chosen = best.0 as usize;
        }
        assert_eq!(actual, expected);
    }

    fn hash_prefill_array(hasher: &mut Sha256, array: &Array) {
        hasher.update(format!("{:?}", array.dtype()).as_bytes());
        for dimension in array.shape() {
            hasher.update(dimension.to_le_bytes());
        }
        match array.dtype() {
            Dtype::Bfloat16 => {
                for value in array.to_vec_exact::<bf16>().unwrap() {
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }
            Dtype::Float32 => {
                for value in array.to_vec_exact::<f32>().unwrap() {
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }
            Dtype::Uint32 => {
                for value in array.to_vec_exact::<u32>().unwrap() {
                    hasher.update(value.to_le_bytes());
                }
            }
            dtype => panic!("unsupported prefill state dtype {dtype:?}"),
        }
    }

    fn hash_prefill_state(
        logits: Option<&Array>,
        state: &crate::engine::GenerationState,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(state.position().to_le_bytes());
        if let Some(logits) = logits {
            hash_prefill_array(&mut hasher, logits);
        }
        for layer in state.layers() {
            match layer {
                crate::engine::LayerState::GatedDeltaNet(state) => {
                    hash_prefill_array(&mut hasher, &state.convolution_history);
                    hash_prefill_array(&mut hasher, &state.recurrent_state);
                }
                crate::engine::LayerState::Mla(state) => {
                    hash_prefill_array(&mut hasher, &state.keys);
                    hash_prefill_array(&mut hasher, &state.values);
                    hash_prefill_array(&mut hasher, &state.index_keys);
                    if let Some(indices) = &state.last_selected_indices {
                        hash_prefill_array(&mut hasher, indices);
                    }
                }
            }
        }
        format!("{:x}", hasher.finalize())
    }

    #[test]
    fn real_greedy_dflash_and_async_prefill_match_established_outputs_and_state() {
        let _guard = crate::test_support::REAL_MODEL_TEST_LOCK.lock().unwrap();
        use std::path::PathBuf;

        use crate::{
            bench::deterministic_prompt, engine::GigaChat4, speculation::SpeculationMode,
            tokenizer::LocalTokenizer,
        };

        let root = std::env::var_os("GIGACHAT_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("HOME")).join(".lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8")
            });
        let model = GigaChat4::load_with_speculation(
            &root,
            crate::moe::MoeBackend::GatherQmm,
            SpeculationMode::DFlash,
        )
        .unwrap_or_else(|error| {
            panic!(
                "local DFlash fixture at {} is required: {error}",
                root.display()
            )
        });
        let prompt = [
            1, 12319, 128000, 128001, 895, 128000, 37612, 342, 262, 80938, 3712, 16, 128001, 558,
            24039, 128000, 128014, 128015, 127825,
        ];
        let ordinary = model
            .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::Off)
            .unwrap();
        let dflash = model
            .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::DFlash)
            .unwrap();
        let expected_prefix = [9375, 10383, 2356, 3712, 783, 21900, 16];
        let tokenizer = LocalTokenizer::load(model.package()).unwrap();
        for result in [&ordinary, &dflash] {
            assert_eq!(result.output_ids[..7], expected_prefix);
            assert_eq!(
                tokenizer.decode(&result.output_ids[..7]).unwrap(),
                "Столица России — Москва."
            );
            let bytes = result
                .output_ids
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes)),
                "dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d"
            );
            assert_eq!(result.output_ids.len(), 64);
        }
        assert!(ordinary.speculation.is_none());
        assert!(dflash.speculation.is_some());

        let prompt = deterministic_prompt(2048, 0);
        let mut reference_state = model.initial_state().unwrap();
        let reference_logits = model
            .prefill_with_chunk_size_and_async(&prompt, &mut reference_state, 2048, false)
            .unwrap();
        for chunk_size in [512, 1024] {
            let mut synchronous_state = model.initial_state().unwrap();
            let synchronous_logits = model
                .prefill_with_chunk_size_and_async(
                    &prompt,
                    &mut synchronous_state,
                    chunk_size,
                    false,
                )
                .unwrap();
            let synchronous_hash =
                hash_prefill_state(Some(&synchronous_logits), &synchronous_state);
            let mut actual_state = model.initial_state().unwrap();
            let actual_logits = model
                .prefill_with_chunk_size_and_async(&prompt, &mut actual_state, chunk_size, true)
                .unwrap();
            assert_eq!(actual_state.position(), 2048);
            assert_eq!(
                hash_prefill_state(Some(&actual_logits), &actual_state),
                synchronous_hash,
                "asynchronous 2K state/logits differ at chunk size {chunk_size}"
            );
            let actual_token = ops::indexing::argmax(&actual_logits, None)
                .unwrap()
                .item_exact::<u32>();
            let reference_token = ops::indexing::argmax(&reference_logits, None)
                .unwrap()
                .item_exact::<u32>();
            assert_eq!(
                actual_token, reference_token,
                "2K greedy output differs from the single-chunk result at chunk size {chunk_size}"
            );
        }

        let sparse_prompt = deterministic_prompt(2049, 0);
        let mut sparse_synchronous_state = model.initial_state().unwrap();
        let sparse_synchronous_logits = model
            .prefill_with_chunk_size_and_async(
                &sparse_prompt,
                &mut sparse_synchronous_state,
                1024,
                false,
            )
            .unwrap();
        let mut sparse_async_state = model.initial_state().unwrap();
        let sparse_async_logits = model
            .prefill_with_chunk_size_and_async(&sparse_prompt, &mut sparse_async_state, 1024, true)
            .unwrap();
        assert_eq!(
            hash_prefill_state(Some(&sparse_async_logits), &sparse_async_state),
            hash_prefill_state(Some(&sparse_synchronous_logits), &sparse_synchronous_state),
            "asynchronous 2049-token sparse output/state differs from synchronous execution"
        );

        let mut invalid_prompt = prompt[..1025].to_vec();
        invalid_prompt[1024] = crate::engine::VOCAB_SIZE;
        let mut failed_state = model.initial_state().unwrap();
        let error = model
            .prefill_with_chunk_size_and_async(&invalid_prompt, &mut failed_state, 1024, true)
            .unwrap_err();
        assert!(error.to_string().contains("outside vocabulary"), "{error}");
        assert_eq!(failed_state.position(), 1024);
        let mut prefix_state = model.initial_state().unwrap();
        let _prefix_logits = model
            .prefill_with_chunk_size_and_async(&prompt[..1024], &mut prefix_state, 1024, false)
            .unwrap();
        assert_eq!(
            hash_prefill_state(None, &failed_state),
            hash_prefill_state(None, &prefix_state),
            "failed async prefill did not preserve the evaluated prefix state"
        );
    }

    #[test]
    fn candidate_selection_rejects_nonfinite_logits() {
        let vocab = 20;
        let selector = CandidateSelector {
            hidden_projection: Linear::Dense {
                weight: bf16_array(&vec![0.0; 256 * 256], &[256, 256]),
            },
            predecessor_codebook: bf16_array(&vec![0.0; vocab as usize * 256], &[vocab, 256]),
            successor_codebook: bf16_array(&vec![0.0; vocab as usize * 256], &[vocab, 256]),
        };
        let mut logits = vec![0.0; 7 * vocab as usize];
        logits[37] = f32::NAN;
        let error = select_candidate_path(
            0,
            &bf16_array(&logits, &[7, vocab]),
            &bf16_array(&vec![0.0; 7 * 256], &[7, 256]),
            &selector,
        )
        .unwrap_err();
        assert!(error.to_string().contains("non-finite"));
    }
}
