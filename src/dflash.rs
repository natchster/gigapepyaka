mod metal;

use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::Path,
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::{
    Array, Dtype, array,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn, ops,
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
const DFLASH_KV_WINDOW: usize = 2048;

#[derive(Debug, Clone)]
struct DynamicConv {
    base_kernel: Array,
    kernel_projection: Linear,
}

#[derive(Debug, Clone)]
struct DraftSplitKv {
    embed_q: Array,
    unembed_out: Array,
}

impl DraftSplitKv {
    fn new(linear: &Linear) -> Result<Self> {
        let weight = match linear {
            Linear::Dense { weight } => weight.clone(),
            Linear::Affine {
                weight,
                scales,
                biases,
                bits,
            } => ops::dequantize(
                weight,
                scales,
                Some(biases),
                ops::DequantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(i32::from(*bits)),
                },
            )?,
        };
        let weight = weight.reshape(&[HEADS, NOPE + VALUE, KV_RANK])?;
        let embed_q = weight
            .try_index((.., 0..NOPE, ..))?
            .swap_axes(-1, -2)?
            .contiguous()?;
        let unembed_out = weight.try_index((.., NOPE.., ..))?.contiguous()?;
        transforms::eval([&embed_q, &unembed_out])?;
        Ok(Self {
            embed_q,
            unembed_out,
        })
    }

    fn embed_query(&self, query: &Array) -> Result<Array> {
        Ok(query
            .transpose_axes(&[1, 0, 2])?
            .matmul(self.embed_q.swap_axes(-1, -2)?)?
            .transpose_axes(&[1, 0, 2])?)
    }

    fn unembed_output(&self, attended: &Array) -> Result<Array> {
        Ok(attended
            .transpose_axes(&[1, 0, 2])?
            .matmul(self.unembed_out.swap_axes(-1, -2)?)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[DFLASH_BLOCK_SIZE as i32, HEADS * VALUE])?)
    }
}

#[derive(Debug, Clone)]
struct DraftAttention {
    q_a_proj: Linear,
    q_a_layernorm: GatedNorm,
    q_b_proj: Linear,
    kv_a_proj_with_mqa: Linear,
    kv_a_layernorm: GatedNorm,
    kv_b_proj: Linear,
    split_kv: RefCell<Option<DraftSplitKv>>,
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

#[derive(Debug, Default, Clone)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DFlashKvCacheMode {
    Off,
    Full,
    Window,
    Latent,
    Absorbed,
}

fn dflash_window_start(mode: DFlashKvCacheMode, context_len: usize) -> usize {
    match mode {
        DFlashKvCacheMode::Off => unreachable!(),
        DFlashKvCacheMode::Full => 0,
        DFlashKvCacheMode::Window | DFlashKvCacheMode::Latent | DFlashKvCacheMode::Absorbed => {
            context_len.saturating_sub(DFLASH_KV_WINDOW)
        }
    }
}

#[derive(Debug, Default, Clone)]
struct DFlashAttentionCache {
    keys: Option<Array>,
    values: Option<Array>,
    latent: Option<Array>,
    rope: Option<Array>,
    start: usize,
    len: usize,
}

#[derive(Debug, Default, Clone)]
pub struct DFlashState {
    context_chunks: Vec<Array>,
    context_len: usize,
    pending_features: Vec<Vec<Array>>,
    attention_caches: Vec<DFlashAttentionCache>,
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
        Ok(())
    }

    fn context(&mut self, draft: &DFlashDraft) -> Result<Array> {
        self.flush_pending(draft)?;
        if self.context_chunks.is_empty() {
            bail!("DFlash requires at least one observed target position");
        }
        let refs = self.context_chunks.iter().collect::<Vec<_>>();
        Ok(ops::concatenate(&refs, 0)?)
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
            let kv_b_proj = weights.linear(&format!("{prefix}.self_attn.kv_b_proj"))?;
            let split_kv = RefCell::new(None);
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
                    kv_b_proj,
                    split_kv,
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
        let mut cache_mode = dflash_kv_cache_mode();
        if cache_mode == DFlashKvCacheMode::Off
            && std::env::var("GIGA_DFLASH_KV_CACHE").as_deref() != Ok("off")
            && state.context_len() > DFLASH_KV_WINDOW
        {
            cache_mode = DFlashKvCacheMode::Absorbed;
        }
        if cache_mode != DFlashKvCacheMode::Off {
            state
                .attention_caches
                .resize_with(self.layers.len(), DFlashAttentionCache::default);
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let normalized = layer.input_layernorm.forward(&x)?;
            let (attention_input, coefficients) =
                prepare_convolution(&normalized, &layer.attention_conv)?;
            let attention = if cache_mode != DFlashKvCacheMode::Off {
                self.attention_cached(
                    &attention_input,
                    &context,
                    &layer.attention,
                    &mut state.attention_caches[layer_index],
                    cache_mode,
                )?
            } else {
                self.attention(&attention_input, &context, &layer.attention)?
            };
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
        let query = self.attention_query(x, context.shape()[0], weights)?;
        let combined = ops::concatenate(&[context, x], 0)?;
        let (keys, values) = self.project_attention_history(&combined, 0, weights)?;
        self.attention_output(x, &query, &keys, &values, weights)
    }

    fn attention_cached(
        &self,
        x: &Array,
        context: &Array,
        weights: &DraftAttention,
        cache: &mut DFlashAttentionCache,
        mode: DFlashKvCacheMode,
    ) -> Result<Array> {
        let context_len = context.shape()[0] as usize;
        let window_start = dflash_window_start(mode, context_len);
        if cache.len > context_len || cache.start > window_start {
            bail!("DFlash attention cache is inconsistent with the committed context");
        }
        let query = self.attention_query(x, context_len as i32, weights)?;
        if matches!(
            mode,
            DFlashKvCacheMode::Latent | DFlashKvCacheMode::Absorbed
        ) {
            return self.attention_cached_latent(x, context, &query, weights, cache, mode);
        }
        let projection_start = if cache.len == 0 {
            window_start
        } else {
            cache.len
        };
        let new_context = context.try_index(projection_start as i32..)?;
        let combined = ops::concatenate(&[&new_context, x], 0)?;
        let (new_keys, new_values) =
            self.project_attention_history(&combined, projection_start as i32, weights)?;
        let (keys, values) = match (&cache.keys, &cache.values) {
            (Some(keys), Some(values)) if cache.len > 0 => (
                ops::concatenate(&[keys, &new_keys], 0)?,
                ops::concatenate(&[values, &new_values], 0)?,
            ),
            (None, None) if cache.len == 0 => (new_keys, new_values),
            _ => bail!("DFlash attention cache is inconsistent"),
        };
        let drop = if cache.len == 0 {
            0
        } else {
            window_start - cache.start
        };
        let keys = if drop > 0 {
            keys.try_index(drop as i32..)?
        } else {
            keys
        };
        let values = if drop > 0 {
            values.try_index(drop as i32..)?
        } else {
            values
        };
        let committed_end = keys.shape()[0] - DFLASH_BLOCK_SIZE as i32;
        cache.keys = Some(keys.try_index(..committed_end)?);
        cache.values = Some(values.try_index(..committed_end)?);
        cache.start = window_start;
        cache.len = context_len;
        self.attention_output(x, &query, &keys, &values, weights)
    }

    fn attention_cached_latent(
        &self,
        x: &Array,
        context: &Array,
        query: &Array,
        weights: &DraftAttention,
        cache: &mut DFlashAttentionCache,
        mode: DFlashKvCacheMode,
    ) -> Result<Array> {
        let context_len = context.shape()[0] as usize;
        let window_start = dflash_window_start(mode, context_len);
        let absorbed = mode == DFlashKvCacheMode::Absorbed;
        let projection_start = if cache.len == 0 {
            window_start
        } else {
            cache.len
        };
        let new_context = context.try_index(projection_start as i32..)?;
        let combined = ops::concatenate(&[&new_context, x], 0)?;
        let (new_latent, new_rope) =
            self.project_latent_history(&combined, projection_start as i32, weights)?;
        let (latent, rope) = match (&cache.latent, &cache.rope) {
            (Some(latent), Some(rope)) if cache.len > 0 => (
                ops::concatenate(&[latent, &new_latent], 0)?,
                ops::concatenate(&[rope, &new_rope], 0)?,
            ),
            (None, None) if cache.len == 0 => (new_latent, new_rope),
            _ => bail!("DFlash latent attention cache is inconsistent"),
        };
        let drop = if cache.len == 0 {
            0
        } else {
            window_start - cache.start
        };
        let latent = if drop > 0 {
            latent.try_index(drop as i32..)?
        } else {
            latent
        };
        let rope = if drop > 0 {
            rope.try_index(drop as i32..)?
        } else {
            rope
        };
        let committed_end = latent.shape()[0] - DFLASH_BLOCK_SIZE as i32;
        cache.latent = Some(latent.try_index(..committed_end)?);
        cache.rope = Some(rope.try_index(..committed_end)?);
        cache.start = window_start;
        cache.len = context_len;
        if absorbed {
            self.attention_absorbed(x, query, &latent, &rope, weights)
        } else {
            let (keys, values) = self.expand_attention_history(&latent, &rope, weights)?;
            self.attention_output(x, query, &keys, &values, weights)
        }
    }

    fn project_latent_history(
        &self,
        x: &Array,
        start: i32,
        weights: &DraftAttention,
    ) -> Result<(Array, Array)> {
        let latents = weights.kv_a_proj_with_mqa.forward(x)?;
        let kv = latents.try_index((.., 0..KV_RANK))?;
        let key_rope = latents.try_index((.., KV_RANK..))?;
        let latent = weights
            .kv_a_layernorm
            .forward(&kv)?
            .multiply(array!(5.0_f32.sqrt()).as_dtype(Dtype::Bfloat16)?)?;
        let rope = rotary_chunk(&key_rope, &self.frequencies, start)?;
        Ok((latent, rope))
    }

    fn expand_attention_history(
        &self,
        latent: &Array,
        rope: &Array,
        weights: &DraftAttention,
    ) -> Result<(Array, Array)> {
        let length = latent.shape()[0];
        let kv = weights
            .kv_b_proj
            .forward(latent)?
            .reshape(&[length, HEADS, NOPE + VALUE])?;
        let key_nope = kv.try_index((.., .., 0..NOPE))?;
        let values = kv.try_index((.., .., NOPE..))?;
        let key_rope = rope.reshape(&[length, 1, ROPE])?;
        let key_rope = ops::broadcast_to(&key_rope, &[length, HEADS, ROPE])?;
        let keys = ops::concatenate(&[&key_nope, &key_rope], -1)?;
        Ok((keys, values))
    }

    fn attention_absorbed(
        &self,
        x: &Array,
        query: &Array,
        latent: &Array,
        rope: &Array,
        weights: &DraftAttention,
    ) -> Result<Array> {
        let split = {
            let mut cached = weights.split_kv.borrow_mut();
            if cached.is_none() {
                *cached = Some(DraftSplitKv::new(&weights.kv_b_proj)?);
            }
            cached.clone().expect("split KV weights initialized")
        };
        let query_nope = query.try_index((.., .., 0..NOPE))?;
        let query_rope = query.try_index((.., .., NOPE..))?;
        let query_latent = split.embed_query(&query_nope)?;
        let attended = absorbed_attention_values(&query_latent, &query_rope, latent, rope)?;
        let attended = split.unembed_output(&attended)?;
        self.attention_finish(x, &attended, weights)
    }

    fn attention_query(
        &self,
        x: &Array,
        context_len: i32,
        weights: &DraftAttention,
    ) -> Result<Array> {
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
        Ok(ops::concatenate(&[&query_nope, &query_rope], -1)?)
    }

    fn project_attention_history(
        &self,
        x: &Array,
        start: i32,
        weights: &DraftAttention,
    ) -> Result<(Array, Array)> {
        let latents = weights.kv_a_proj_with_mqa.forward(x)?;
        let kv = latents.try_index((.., 0..KV_RANK))?;
        let key_rope = latents.try_index((.., KV_RANK..))?;
        let kv = weights
            .kv_a_layernorm
            .forward(&kv)?
            .multiply(array!(5.0_f32.sqrt()).as_dtype(Dtype::Bfloat16)?)?;
        let length = x.shape()[0];
        let kv = weights
            .kv_b_proj
            .forward(&kv)?
            .reshape(&[length, HEADS, NOPE + VALUE])?;
        let key_nope = kv.try_index((.., .., 0..NOPE))?;
        let values = kv.try_index((.., .., NOPE..))?;
        let key_rope =
            rotary_chunk(&key_rope, &self.frequencies, start)?.reshape(&[length, 1, ROPE])?;
        let key_rope = ops::broadcast_to(&key_rope, &[length, HEADS, ROPE])?;
        let keys = ops::concatenate(&[&key_nope, &key_rope], -1)?;
        Ok((keys, values))
    }

    fn attention_output(
        &self,
        x: &Array,
        query: &Array,
        keys: &Array,
        values: &Array,
        weights: &DraftAttention,
    ) -> Result<Array> {
        let attended = attention_values(query, keys, values)?;
        self.attention_finish(x, &attended, weights)
    }

    fn attention_finish(
        &self,
        x: &Array,
        attended: &Array,
        weights: &DraftAttention,
    ) -> Result<Array> {
        let gate = nn::sigmoid(weights.gate_proj.forward(x)?.as_dtype(Dtype::Float32)?)?;
        let gated = attended.multiply(gate)?.as_dtype(Dtype::Bfloat16)?;
        Ok(weights.o_proj.forward(&gated)?)
    }
}

fn dflash_kv_cache_mode() -> DFlashKvCacheMode {
    match std::env::var("GIGA_DFLASH_KV_CACHE").as_deref() {
        Ok("on" | "full") => DFlashKvCacheMode::Full,
        Ok("window") => DFlashKvCacheMode::Window,
        Ok("latent") => DFlashKvCacheMode::Latent,
        Ok("absorbed") => DFlashKvCacheMode::Absorbed,
        _ => DFlashKvCacheMode::Off,
    }
}

fn dflash_quantization_bits() -> Result<i32> {
    match std::env::var("GIGA_DFLASH_QUANT").as_deref() {
        Ok("4") => Ok(4),
        Ok("8") => Ok(8),
        Ok("bf16" | "16") | Err(std::env::VarError::NotPresent) => Ok(16),
        Ok(value) => bail!("unsupported GIGA_DFLASH_QUANT={value}; use 4, 8, or bf16"),
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("GIGA_DFLASH_QUANT must be valid Unicode")
        }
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
    if dflash_metal_convolution_enabled() && x.dtype() == Dtype::Bfloat16 {
        dynamic_convolution_metal(x, delta, base_kernel, side)
    } else {
        dynamic_convolution_mlx(x, delta, base_kernel, side)
    }
}

fn dflash_metal_convolution_enabled() -> bool {
    std::env::var("GIGA_DFLASH_CONV").as_deref() == Ok("metal")
}

fn dynamic_convolution_dimensions(
    x: &Array,
    delta: &Array,
    base_kernel: &Array,
    side: usize,
) -> Result<(i32, i32, i32, i32)> {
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
    Ok((length, width, groups, group_width))
}

fn dynamic_convolution_metal(
    x: &Array,
    delta: &Array,
    base_kernel: &Array,
    side: usize,
) -> Result<Array> {
    let (length, width, groups, group_width) =
        dynamic_convolution_dimensions(x, delta, base_kernel, side)?;
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_dflash_dynamic_convolution",
                &["x", "dyn", "base"],
                &["out"],
                metal::DYNAMIC_CONVOLUTION,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: the grid has one thread for every output element.
            cached.as_ref().unwrap().apply(
                &[x, delta, base_kernel],
                &[MetalKernelOutput {
                    shape: vec![length, width],
                    dtype: Dtype::Bfloat16,
                }],
                (length * width, 1, 1),
                (256, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("T".into(), TemplateArg::Dtype(Dtype::Bfloat16)),
                        ("H".into(), TemplateArg::Int(width)),
                        ("L".into(), TemplateArg::Int(length)),
                        ("GS".into(), TemplateArg::Int(group_width)),
                        ("G".into(), TemplateArg::Int(groups)),
                        ("KS".into(), TemplateArg::Int(2)),
                        ("SIDE".into(), TemplateArg::Int(side as i32)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    })
}

fn dynamic_convolution_mlx(
    x: &Array,
    delta: &Array,
    base_kernel: &Array,
    side: usize,
) -> Result<Array> {
    let (length, width, groups, group_width) =
        dynamic_convolution_dimensions(x, delta, base_kernel, side)?;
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

fn absorbed_attention_values(
    query: &Array,
    query_rope: &Array,
    latent: &Array,
    rope: &Array,
) -> Result<Array> {
    let history = latent.shape()[0];
    if query.shape() != [DFLASH_BLOCK_SIZE as i32, HEADS, KV_RANK]
        || query_rope.shape() != [DFLASH_BLOCK_SIZE as i32, HEADS, ROPE]
        || latent.shape() != [history, KV_RANK]
        || rope.shape() != [history, ROPE]
    {
        bail!("invalid absorbed DFlash attention shapes");
    }
    let query = query.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 0, 2])?;
    let query_rope = query_rope
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?;
    let latent_keys = latent
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0])?
        .expand_dims(0)?;
    let rope_keys = rope
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0])?
        .expand_dims(0)?;
    let rope_keys = ops::broadcast_to(&rope_keys, &[HEADS, ROPE, history])?;
    let scale = (1.0 + 0.1 * 32.0_f32.ln()).powi(2) / 192.0_f32.sqrt();
    let scores = query
        .matmul(latent_keys)?
        .add(query_rope.matmul(rope_keys)?)?
        .multiply(array!(scale))?;
    let probabilities = ops::softmax_axis(&scores, -1, None)?;
    let values = latent.as_dtype(Dtype::Float32)?.expand_dims(0)?;
    Ok(probabilities.matmul(values)?.transpose_axes(&[1, 0, 2])?)
}

fn select_candidate_path(
    anchor: u32,
    logits: &Array,
    hidden: &Array,
    selector: &CandidateSelector,
) -> Result<Vec<u32>> {
    let selector_input = match &selector.hidden_projection {
        Linear::Dense { weight } => weight.shape()[1],
        Linear::Affine { weight, bits, .. } => weight.shape()[1] * 32 / i32::from(*bits),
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
        let bits = dflash_quantization_bits()?;
        if weight.shape()[1] % 64 != 0 || bits == 16 {
            return Ok(Linear::Dense { weight });
        }
        let (weight, scales, biases) = ops::quantize(
            &weight,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(bits),
            },
        )?;
        let biases = biases.context("affine DFlash quantization returned no biases")?;
        transforms::eval([&weight, &scales, &biases])?;
        Ok(Linear::Affine {
            weight,
            scales,
            biases,
            bits: bits as u8,
        })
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
pub(crate) mod tests;
