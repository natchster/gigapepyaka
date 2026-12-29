mod generate;
mod weights;

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::{Array, ops, ops::indexing::TryIndexOp, transforms};
use serde::Serialize;
use weights::{WeightMap, is_aliased_nextn_tensor, nextn_shared_weights_match};

use crate::{
    batch::{BatchRequest, BatchResult, BatchSession},
    dflash::{DFLASH_TARGET_LAYERS, DFlashDraft, DFlashSchedule, DFlashState},
    gdn::{GatedDeltaNet, GatedDeltaNetState},
    mla::{Mla, MlaConfig, MlaState, RotaryCache},
    model::ModelPackage,
    moe::{Moe, MoeBackend},
    ops::{GatedNorm, Linear, Mlp, soft_cap_logits},
    speculation::{
        PairedTarget, SpeculationMode, SpeculationTelemetry, generate_speculative,
        generate_speculative_dflash,
    },
};

pub const NUM_LAYERS: usize = 32;
pub const HIDDEN_SIZE: i32 = 2560;
pub const VOCAB_SIZE: u32 = 128_256;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 2;
pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 1024;
static PREFILL_PROFILE_RUN: AtomicU64 = AtomicU64::new(0);
static DECODE_PROFILE_STEP: AtomicU64 = AtomicU64::new(0);
static SHARED_ROPE_DECODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    GatedDeltaNet,
    Mla,
}

pub const fn attention_kind(layer: usize) -> AttentionKind {
    if layer % 4 == 3 {
        AttentionKind::Mla
    } else {
        AttentionKind::GatedDeltaNet
    }
}

pub const fn has_dense_feedforward(layer: usize) -> bool {
    layer == 0
}

#[derive(Debug, Clone)]
enum FeedForward {
    Dense(Mlp),
    MoE(Moe),
}

// Constructed once per decoder layer; keep both variants inline to avoid per-layer
// pointer indirection in the token loop.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum Attention {
    GatedDeltaNet(GatedDeltaNet),
    Mla(Mla),
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    input_layernorm: GatedNorm,
    attention: Attention,
    post_self_attn_layernorm: GatedNorm,
    post_attention_layernorm: GatedNorm,
    feedforward: FeedForward,
    post_feedforward_layernorm: GatedNorm,
}

impl DecoderLayer {
    fn forward(&self, x: &Array, state: &mut LayerState) -> Result<Array> {
        self.forward_with_rotary(x, state, None)
    }

    fn forward_with_rotary(
        &self,
        x: &Array,
        state: &mut LayerState,
        rotary_cache: Option<&RotaryCache>,
    ) -> Result<Array> {
        let normalized = self.input_layernorm.forward(x)?;
        let attention = match (&self.attention, state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.decode(&normalized, state)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.decode_token_with_rotary(&normalized, state, rotary_cache)?
            }
            _ => bail!("layer attention and generation state types do not match"),
        };
        let x = self
            .post_self_attn_layernorm
            .forward_residual(&attention, x)?;
        let normalized = self.post_attention_layernorm.forward(&x)?;
        let feedforward = match &self.feedforward {
            FeedForward::Dense(mlp) => mlp.forward(&normalized)?,
            FeedForward::MoE(moe) => moe.forward(&normalized)?,
        };
        Ok(self
            .post_feedforward_layernorm
            .forward_residual(&feedforward, &x)?)
    }

    fn forward_pair(
        &self,
        anchor: &Array,
        proposal: &Array,
        anchor_state: &mut LayerState,
        proposal_state: &mut LayerState,
    ) -> Result<(Array, Array)> {
        let anchor_normalized = self.input_layernorm.forward(anchor)?;
        let proposal_normalized = self.input_layernorm.forward(proposal)?;
        let anchor_attention = match (&self.attention, &mut *anchor_state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.decode(&anchor_normalized, state)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.decode_token_with_rotary(&anchor_normalized, state, None)?
            }
            _ => bail!("layer attention and generation state types do not match"),
        };
        *proposal_state = anchor_state.clone();
        let proposal_attention = match (&self.attention, proposal_state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.decode(&proposal_normalized, state)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.decode_token_with_rotary(&proposal_normalized, state, None)?
            }
            _ => bail!("layer attention and generation state types do not match"),
        };
        let anchor = self
            .post_self_attn_layernorm
            .forward_residual(&anchor_attention, anchor)?;
        let proposal = self
            .post_self_attn_layernorm
            .forward_residual(&proposal_attention, proposal)?;
        let anchor_normalized = self.post_attention_layernorm.forward(&anchor)?;
        let proposal_normalized = self.post_attention_layernorm.forward(&proposal)?;
        let (anchor_feedforward, proposal_feedforward) = match &self.feedforward {
            FeedForward::Dense(mlp) => (
                mlp.forward(&anchor_normalized)?,
                mlp.forward(&proposal_normalized)?,
            ),
            FeedForward::MoE(moe) => moe.forward_pair(&anchor_normalized, &proposal_normalized)?,
        };
        let anchor = self
            .post_feedforward_layernorm
            .forward_residual(&anchor_feedforward, &anchor)?;
        let proposal = self
            .post_feedforward_layernorm
            .forward_residual(&proposal_feedforward, &proposal)?;
        Ok((anchor, proposal))
    }

    fn forward_chunk(
        &self,
        x: &Array,
        state: &mut LayerState,
        prompt_tokens: usize,
    ) -> Result<Array> {
        self.forward_chunk_impl(x, state, prompt_tokens, false)
    }

    fn forward_chunk_impl(
        &self,
        x: &Array,
        state: &mut LayerState,
        prompt_tokens: usize,
        final_moe_row_only: bool,
    ) -> Result<Array> {
        let normalized = self.input_layernorm.forward(x)?;
        let attention = match (&self.attention, state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.prefill_chunk(&normalized, state, prompt_tokens)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.prefill_chunk(&normalized, state)?
            }
            _ => bail!("layer attention and generation state types do not match"),
        };
        let x = self
            .post_self_attn_layernorm
            .forward_residual(&attention, x)?;
        let normalized = self.post_attention_layernorm.forward(&x)?;
        if final_moe_row_only {
            let FeedForward::MoE(moe) = &self.feedforward else {
                bail!("final-row pruning requires a MoE feedforward layer");
            };
            let last = normalized.shape()[0] - 1;
            let feedforward = moe.forward_chunk(&normalized.try_index(last..)?)?;
            let x = x.try_index(last..)?;
            return Ok(self
                .post_feedforward_layernorm
                .forward_residual(&feedforward, &x)?);
        }
        let feedforward = match &self.feedforward {
            FeedForward::Dense(mlp) => mlp.forward(&normalized)?,
            FeedForward::MoE(moe) => moe.forward_chunk(&normalized)?,
        };
        Ok(self
            .post_feedforward_layernorm
            .forward_residual(&feedforward, &x)?)
    }

    fn forward_chunk_profiled(
        &self,
        x: &Array,
        state: &mut LayerState,
        prompt_tokens: usize,
        layer_index: usize,
        run: u64,
    ) -> Result<Array> {
        let start = Instant::now();
        let phase_resources = crate::resources::snapshot();
        let normalized = self.input_layernorm.forward(x)?;
        transforms::eval([&normalized])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "input_norm",
            phase_resources,
            crate::resources::snapshot(),
        );
        let input_norm = start.elapsed();
        let attention_start = Instant::now();
        let phase_resources = crate::resources::snapshot();
        let attention = match (&self.attention, state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.prefill_chunk(&normalized, state, prompt_tokens)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.prefill_chunk(&normalized, state)?
            }
            _ => bail!("layer attention and generation state types do not match"),
        };
        transforms::eval([&attention])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "attention",
            phase_resources,
            crate::resources::snapshot(),
        );
        let attention_seconds = attention_start.elapsed();
        let residual_start = Instant::now();
        let phase_resources = crate::resources::snapshot();
        let x = self
            .post_self_attn_layernorm
            .forward_residual(&attention, x)?;
        transforms::eval([&x])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "attention_residual",
            phase_resources,
            crate::resources::snapshot(),
        );
        let attention_residual = residual_start.elapsed();
        let norm_start = Instant::now();
        let phase_resources = crate::resources::snapshot();
        let normalized = self.post_attention_layernorm.forward(&x)?;
        transforms::eval([&normalized])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "post_attention_norm",
            phase_resources,
            crate::resources::snapshot(),
        );
        let post_attention_norm = norm_start.elapsed();
        let feedforward_start = Instant::now();
        let feedforward_resources = crate::resources::snapshot();
        let feedforward = match &self.feedforward {
            FeedForward::Dense(mlp) => mlp.forward(&normalized)?,
            FeedForward::MoE(moe) => moe.forward_chunk(&normalized)?,
        };
        transforms::eval([&feedforward])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "feedforward",
            feedforward_resources,
            crate::resources::snapshot(),
        );
        let feedforward_seconds = feedforward_start.elapsed();
        let output_start = Instant::now();
        let phase_resources = crate::resources::snapshot();
        let output = self
            .post_feedforward_layernorm
            .forward_residual(&feedforward, &x)?;
        transforms::eval([&output])?;
        crate::resources::log_phase(
            run,
            layer_index,
            "output_residual",
            phase_resources,
            crate::resources::snapshot(),
        );
        eprintln!(
            "GIGA_PROFILE run={run} layer={layer_index} kind={:?} input_norm={:.6} attention={:.6} attention_residual={:.6} post_attention_norm={:.6} feedforward={:.6} output_residual={:.6}",
            attention_kind(layer_index),
            input_norm.as_secs_f64(),
            attention_seconds.as_secs_f64(),
            attention_residual.as_secs_f64(),
            post_attention_norm.as_secs_f64(),
            feedforward_seconds.as_secs_f64(),
            output_start.elapsed().as_secs_f64(),
        );
        Ok(output)
    }

    fn forward_batch_decode(
        &self,
        x: &Array,
        states: &mut [&mut GenerationState],
        layer_index: usize,
    ) -> Result<Array> {
        if x.ndim() != 2 || x.shape()[0] as usize != states.len() {
            bail!("batch decode input must have shape [active requests, hidden]");
        }
        let outputs = states
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                self.forward(&x.try_index(row as i32)?, &mut state.layers[layer_index])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ops::stack(&outputs, 0)?)
    }

    fn forward_batch_chunk(
        &self,
        x: &Array,
        states: &mut [&mut GenerationState],
        layer_index: usize,
        prompt_tokens: usize,
    ) -> Result<Array> {
        if x.ndim() != 3 || x.shape()[0] as usize != states.len() {
            bail!("batch prefill input must have shape [active requests, tokens, hidden]");
        }
        let outputs = states
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                self.forward_chunk(
                    &x.try_index(row as i32)?,
                    &mut state.layers[layer_index],
                    prompt_tokens,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ops::stack(&outputs, 0)?)
    }
}

#[derive(Debug, Clone)]
pub enum LayerState {
    GatedDeltaNet(GatedDeltaNetState),
    Mla(MlaState),
}

impl LayerState {
    pub fn kind(&self) -> AttentionKind {
        match self {
            Self::GatedDeltaNet(_) => AttentionKind::GatedDeltaNet,
            Self::Mla(_) => AttentionKind::Mla,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationState {
    layers: Vec<LayerState>,
    position: usize,
}

impl GenerationState {
    pub fn new(layers: Vec<LayerState>) -> Self {
        Self {
            layers,
            position: 0,
        }
    }

    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    pub fn position(&self) -> usize {
        self.position
    }
}

#[derive(Debug, Clone)]
struct PrefixSnapshot {
    prefix: Vec<u32>,
    state: GenerationState,
    final_hidden: Array,
}

#[derive(Debug, Default)]
struct PrefixCache {
    entries: Vec<PrefixSnapshot>,
}

impl PrefixCache {
    fn take(&mut self, ids: &[u32], chunk_size: usize) -> Option<PrefixSnapshot> {
        let index = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, snapshot)| {
                snapshot.prefix.len() <= ids.len()
                    && (snapshot.prefix.len() == ids.len()
                        || snapshot.prefix.len() % chunk_size == 0)
                    && snapshot.prefix == ids[..snapshot.prefix.len()]
            })
            .max_by_key(|(_, snapshot)| snapshot.prefix.len())?
            .0;
        let snapshot = self.entries.remove(index);
        let result = snapshot.clone();
        self.entries.push(snapshot);
        Some(result)
    }

    fn insert(&mut self, snapshot: PrefixSnapshot) {
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.prefix == snapshot.prefix)
        {
            self.entries.remove(index);
        } else if self.entries.len() == 4 {
            self.entries.remove(0);
        }
        self.entries.push(snapshot);
    }
}

#[derive(Debug, Serialize)]
pub struct GenerationResult {
    pub output_ids: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_text: Option<String>,
    pub stopped_on_eos: bool,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub prefill_tokens_per_second: f64,
    pub decode_tokens_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculation: Option<SpeculationTelemetry>,
}

#[derive(Debug, Clone)]
struct NextN {
    embeddings: Array,
    embedding_norm: GatedNorm,
    hidden_norm: GatedNorm,
    projection: Linear,
    layer: DecoderLayer,
    output_norm: GatedNorm,
    output_head: Linear,
}

#[derive(Debug)]
struct NextNState {
    layer: LayerState,
    position: usize,
}

#[derive(Debug)]
enum DraftState {
    NextN(NextNState),
    DFlash(DFlashState),
}

#[derive(Debug, Clone)]
struct DFlashHidden {
    features: Vec<Array>,
}

impl NextNState {
    fn new() -> Result<Self> {
        Ok(Self {
            layer: LayerState::Mla(MlaState::new(&MlaConfig::gigachat4())?),
            position: 0,
        })
    }

    fn validate(&self) -> Result<()> {
        let LayerState::Mla(state) = &self.layer else {
            bail!("NextN state must contain MLA history");
        };
        if state.len() as usize != self.position {
            bail!("NextN MLA history length does not match draft position");
        }
        Ok(())
    }

    fn evaluate(&self) -> Result<()> {
        self.validate()?;
        let LayerState::Mla(state) = &self.layer else {
            unreachable!()
        };
        transforms::eval([&state.keys, &state.values, &state.index_keys])?;
        Ok(())
    }
}

impl NextN {
    fn forward(
        &self,
        token: u32,
        previous_hidden: &Array,
        state: &mut NextNState,
    ) -> Result<Array> {
        validate_token(token)?;
        state.validate()?;
        let index = Array::from_slice(&[token], &[1]);
        let embedding = self
            .embeddings
            .take_axis(&index, 0)?
            .reshape(&[HIDDEN_SIZE])?;
        let embedding = self.embedding_norm.forward(&embedding)?;
        let hidden = self.hidden_norm.forward(previous_hidden)?;
        let inputs = ops::concatenate(&[&embedding, &hidden], 0)?;
        let hidden = self.projection.forward(&inputs)?;
        let hidden = self.layer.forward(&hidden, &mut state.layer)?;
        state.position = state
            .position
            .checked_add(1)
            .context("NextN position overflow")?;
        Ok(self
            .output_head
            .forward(&self.output_norm.forward(&hidden)?)?)
    }
}

fn load_dflash_draft(root: &Path) -> Result<DFlashDraft> {
    DFlashDraft::load(root).context("could not load the matching local DFlash2 draft")
}

#[derive(Debug)]
pub struct GigaChat4 {
    package: ModelPackage,
    embeddings: Array,
    layers: Vec<DecoderLayer>,
    final_norm: GatedNorm,
    lm_head: Linear,
    nextn: Option<NextN>,
    dflash: Option<DFlashDraft>,
    prefill_warm: Cell<bool>,
    prefix_cache: RefCell<PrefixCache>,
    use_prefix_cache: Cell<bool>,
}

impl GigaChat4 {
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_with_moe_backend(model_dir, MoeBackend::GatherQmm)
    }

    pub fn load_with_moe_backend(model_dir: &Path, moe_backend: MoeBackend) -> Result<Self> {
        Self::load_with_speculation(model_dir, moe_backend, SpeculationMode::Off)
    }

    pub fn load_with_speculation(
        model_dir: &Path,
        moe_backend: MoeBackend,
        speculation: SpeculationMode,
    ) -> Result<Self> {
        let wired_limit = wired_limit_override()?;
        let package = ModelPackage::load(model_dir)
            .with_context(|| format!("could not load model at {}", model_dir.display()))?;
        let wired_limit = match wired_limit {
            WiredLimitOverride::Auto => auto_wired_limit_bytes(
                package.summary().quantization.bits,
                package.summary().mapped_bytes,
            )
            .map(|bytes| (bytes, false)),
            WiredLimitOverride::Off => None,
            WiredLimitOverride::Explicit(bytes) => Some((bytes, true)),
        };
        if let Some((bytes, required)) = wired_limit {
            if required {
                mlx_rs::memory::set_wired_limit(bytes)
                    .context("could not set MLX wired memory limit")?;
            } else {
                // Hosts below the 48 GiB Metal ceiling or without residency sets keep
                // the normal lazy allocator rather than failing model load.
                let _ = mlx_rs::memory::set_wired_limit(bytes);
            }
        }
        let root = PathBuf::from(&package.summary().model_path);
        let mut arrays = BTreeMap::new();
        for shard in &package.summary().shards {
            let path = root.join(&shard.path);
            let loaded = Array::load_safetensors(&path)
                .with_context(|| format!("could not load MLX arrays from {}", path.display()))?;
            for (name, array) in loaded {
                if arrays.insert(name.clone(), array).is_some() {
                    bail!("duplicate MLX tensor '{name}'");
                }
            }
        }
        if arrays.len() != package.weights().tensor_count() {
            bail!(
                "MLX loaded {} tensors, but the strict index contains {}",
                arrays.len(),
                package.weights().tensor_count()
            );
        }
        let quantization_bits = package.summary().quantization.bits;
        let load_nextn = speculation == SpeculationMode::NextN;
        let alias_nextn = load_nextn && nextn_shared_weights_match(package.weights())?;
        let required_non_moe = |name: &str| {
            !name.contains(".mlp.experts.")
                && (load_nextn || !name.starts_with("model.layers.32."))
                && !(alias_nextn && is_aliased_nextn_tensor(name))
        };
        let joint_weight_eval = joint_weight_eval_enabled();
        let mut eager = Vec::new();
        if joint_weight_eval {
            eager = arrays
                .iter()
                .filter(|(name, _)| required_non_moe(name))
                .map(|(_, array)| array.clone())
                .collect();
        } else if eager_non_moe_weights_enabled() {
            // Preserve grouped-expert construction and avoid retaining a second raw routed graph
            // while matching applerum's eager non-MoE parameter loading.
            let eager = arrays
                .iter()
                .filter(|(name, _)| required_non_moe(name))
                .map(|(_, array)| array)
                .collect::<Vec<_>>();
            transforms::eval(eager)?;
        }
        let mut weights = WeightMap {
            arrays,
            quantization_bits,
        };
        let embeddings = weights.array("model.embed_tokens.weight")?;
        let final_norm = weights.gated_norm("model.norm")?;
        let lm_head = weights.linear("lm_head")?;
        let nextn = load_nextn
            .then(|| {
                weights
                    .nextn(&embeddings, &lm_head, alias_nextn)
                    .context("NextN layer 32")
            })
            .transpose()?;
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for index in 0..NUM_LAYERS {
            layers.push(
                weights
                    .decoder_layer(index, moe_backend)
                    .with_context(|| format!("layer {index}"))?,
            );
        }
        let dflash = if speculation == SpeculationMode::DFlash {
            Some(load_dflash_draft(package.root())?)
        } else {
            None
        };
        let weight_eval_layers = crate::moe::batch_weight_eval_layers();
        if joint_weight_eval {
            eager.extend(layers.iter().flat_map(|layer| match &layer.feedforward {
                FeedForward::Dense(_) => Vec::new(),
                FeedForward::MoE(moe) => moe.grouped_arrays(),
            }));
            transforms::eval(eager.iter())?;
        } else if weight_eval_layers != 0 {
            for layer_group in layers.chunks(weight_eval_layers) {
                let grouped = layer_group
                    .iter()
                    .flat_map(|layer| match &layer.feedforward {
                        FeedForward::Dense(_) => Vec::new(),
                        FeedForward::MoE(moe) => moe.grouped_arrays(),
                    })
                    .collect::<Vec<_>>();
                transforms::eval(grouped.iter())?;
            }
        }
        if layers
            .iter()
            .any(|layer| matches!(layer.attention, Attention::Mla(_)))
        {
            crate::mla::prewarm_dense_attention();
        }
        crate::ops::prewarm_gated_norm();
        if clear_cache_after_load_enabled(quantization_bits) {
            mlx_rs::memory::clear_cache()?;
        }
        if quantization_bits == 4 {
            crate::ops::prewarm_mpp_q4_dense();
        } else if quantization_bits == 6 {
            crate::ops::prewarm_mpp_q6_dense();
        } else if quantization_bits == 8 {
            crate::ops::prewarm_mpp_q8_dense();
        }
        crate::moe::prewarm_shared_stage(quantization_bits);
        if layers
            .iter()
            .any(|layer| matches!(layer.attention, Attention::GatedDeltaNet(_)))
        {
            crate::gdn::prewarm_mapped_convolution();
            crate::gdn::prewarm_chunked_recurrence();
            crate::gdn::prewarm_prefill_prologue();
        }
        Ok(Self {
            package,
            embeddings,
            layers,
            final_norm,
            lm_head,
            nextn,
            dflash,
            prefill_warm: Cell::new(false),
            prefix_cache: RefCell::new(PrefixCache::default()),
            use_prefix_cache: Cell::new(prefix_cache_enabled()),
        })
    }

    pub fn package(&self) -> &ModelPackage {
        &self.package
    }

    #[cfg(test)]
    pub(crate) fn attach_dflash(&mut self) -> Result<()> {
        if self.dflash.is_none() {
            self.dflash = Some(load_dflash_draft(self.package.root())?);
        }
        Ok(())
    }

    pub fn enable_prefix_cache(&self) {
        if std::env::var("GIGA_PREFIX_CACHE").as_deref() != Ok("off") {
            self.use_prefix_cache.set(true);
        }
    }

    pub fn initial_state(&self) -> Result<GenerationState> {
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.attention {
                Attention::GatedDeltaNet(attention) => {
                    Ok(LayerState::GatedDeltaNet(attention.initial_state()?))
                }
                Attention::Mla(attention) => Ok(LayerState::Mla(MlaState::new(&attention.config)?)),
            })
            .collect::<mlx_rs::error::Result<Vec<_>>>()?;
        Ok(GenerationState::new(layers))
    }

    pub fn forward_token(&self, token: u32, state: &mut GenerationState) -> Result<Array> {
        let hidden = self.forward_hidden_token(token, state)?;
        self.output_logits(&hidden)
    }

    pub(crate) fn forward_token_for_greedy(
        &self,
        token: &Array,
        state: &mut GenerationState,
    ) -> Result<Array> {
        let hidden = self.forward_hidden_token_array(token, state)?;
        self.uncapped_output_logits(&hidden)
    }

    fn output_logits(&self, hidden: &Array) -> Result<Array> {
        let logits = self.uncapped_output_logits(hidden)?;
        Ok(soft_cap_logits(&logits)?)
    }

    fn uncapped_output_logits(&self, hidden: &Array) -> Result<Array> {
        Ok(self.lm_head.forward(&self.final_norm.forward(hidden)?)?)
    }

    fn batch_output_logits(&self, hidden: &Array, uncapped: bool) -> Result<Array> {
        if hidden.ndim() != 2 {
            bail!("batch output hidden state must have shape [active requests, hidden]");
        }
        let outputs = (0..hidden.shape()[0])
            .map(|row| {
                let hidden = hidden.try_index(row)?;
                if uncapped {
                    self.uncapped_output_logits(&hidden)
                } else {
                    self.output_logits(&hidden)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ops::stack(&outputs, 0)?)
    }

    fn forward_dflash_block_for_greedy(
        &self,
        tokens: &[u32],
        state: &mut GenerationState,
    ) -> Result<Vec<(u32, DFlashHidden)>> {
        let prompt_tokens = state
            .position
            .checked_add(tokens.len())
            .context("generation position overflow")?;
        let (hidden, features) = if dflash_hybrid_verify_enabled() {
            self.forward_hidden_verify_chunk(tokens, state, prompt_tokens)?
        } else {
            self.forward_hidden_chunk(tokens, state, true, prompt_tokens, false)?
        };
        evaluate_prefill_boundary(&hidden, state)?;
        let logits = self.batch_output_logits(&hidden, true)?;
        let mut outputs = Vec::with_capacity(tokens.len());
        for row in 0..tokens.len() {
            let prediction = greedy_candidate(&logits.try_index(row as i32)?, true)?.read()?;
            let row_features = features
                .iter()
                .map(|feature| feature.try_index(row as i32))
                .collect::<mlx_rs::error::Result<Vec<_>>>()?;
            outputs.push((
                prediction,
                DFlashHidden {
                    features: row_features,
                },
            ));
        }
        Ok(outputs)
    }

    fn continue_ordinary_after_dflash(
        &self,
        anchor: u32,
        state: &mut GenerationState,
        output_ids: &mut Vec<u32>,
        max_tokens: usize,
        eos_token_id: u32,
        on_token: &mut impl FnMut(u32) -> Result<()>,
    ) -> Result<bool> {
        let anchor = Array::from_slice(&[anchor], &[1]);
        let logits = self.forward_token_for_greedy(&anchor, state)?;
        let mut following = greedy_candidate(&logits, true)?;
        following.async_evaluate()?;
        while output_ids.len() < max_tokens {
            let next_following = if output_ids.len() + 1 < max_tokens {
                let logits = self.forward_token_for_greedy(&following.token, state)?;
                let candidate = greedy_candidate(&logits, true)?;
                candidate.async_evaluate()?;
                Some(candidate)
            } else {
                None
            };
            let next = following.read()?;
            if next == eos_token_id {
                return Ok(true);
            }
            output_ids.push(next);
            on_token(next)?;
            let Some(candidate) = next_following else {
                break;
            };
            following = candidate;
        }
        Ok(false)
    }

    fn forward_nextn_pair_for_greedy(
        &self,
        anchor: u32,
        proposal: u32,
        state: &mut GenerationState,
    ) -> Result<PairedTarget<GenerationState, Array>> {
        let (anchor_hidden, proposal_hidden, anchor_state) =
            self.forward_hidden_pair(anchor, proposal, state)?;
        let anchor_candidate =
            greedy_candidate(&self.uncapped_output_logits(&anchor_hidden)?, true)?;
        let proposal_candidate =
            greedy_candidate(&self.uncapped_output_logits(&proposal_hidden)?, true)?;
        anchor_candidate.async_evaluate()?;
        proposal_candidate.async_evaluate()?;
        Ok(PairedTarget {
            anchor_prediction: anchor_candidate.read()?,
            anchor_hidden,
            proposal_prediction: proposal_candidate.read()?,
            proposal_hidden,
            anchor_state,
            proposal_state: state.clone(),
        })
    }

    fn forward_hidden_pair(
        &self,
        anchor: u32,
        proposal: u32,
        state: &mut GenerationState,
    ) -> Result<(Array, Array, GenerationState)> {
        validate_token(anchor)?;
        validate_token(proposal)?;
        self.validate_state(state)?;
        let position = state.position;
        let anchor_index = Array::from_slice(&[anchor], &[1]);
        let proposal_index = Array::from_slice(&[proposal], &[1]);
        let mut anchor_hidden = self
            .embeddings
            .take_axis(&anchor_index, 0)?
            .reshape(&[HIDDEN_SIZE])?;
        let mut proposal_hidden = self
            .embeddings
            .take_axis(&proposal_index, 0)?
            .reshape(&[HIDDEN_SIZE])?;
        let mut anchor_state = state.clone();
        for (layer, (anchor_layer_state, proposal_layer_state)) in self
            .layers
            .iter()
            .zip(anchor_state.layers.iter_mut().zip(&mut state.layers))
        {
            let (next_anchor, next_proposal) = layer.forward_pair(
                &anchor_hidden,
                &proposal_hidden,
                anchor_layer_state,
                proposal_layer_state,
            )?;
            anchor_hidden = next_anchor;
            proposal_hidden = next_proposal;
        }
        anchor_state.position = position
            .checked_add(1)
            .context("generation position overflow")?;
        state.position = position
            .checked_add(2)
            .context("generation position overflow")?;
        Ok((anchor_hidden, proposal_hidden, anchor_state))
    }

    fn forward_hidden_token(&self, token: u32, state: &mut GenerationState) -> Result<Array> {
        validate_token(token)?;
        self.forward_hidden_token_array(&Array::from_slice(&[token], &[1]), state)
    }

    fn forward_hidden_token_array(
        &self,
        token: &Array,
        state: &mut GenerationState,
    ) -> Result<Array> {
        self.forward_hidden_token_array_internal(token, state, false)
            .map(|(hidden, _)| hidden)
    }

    fn forward_hidden_token_array_internal(
        &self,
        token: &Array,
        state: &mut GenerationState,
        capture_features: bool,
    ) -> Result<(Array, Vec<Array>)> {
        self.validate_state(state)?;

        let index = token.reshape(&[1])?;
        let mut x = self
            .embeddings
            .take_axis(&index, 0)?
            .reshape(&[HIDDEN_SIZE])?;
        let mut features = Vec::with_capacity(DFLASH_TARGET_LAYERS.len());
        let profile = if std::env::var_os("GIGA_PROFILE_DECODE").is_some() {
            static SKIP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let skip = *SKIP.get_or_init(|| {
                std::env::var("GIGA_PROFILE_DECODE_SKIP")
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0)
            });
            let step = DECODE_PROFILE_STEP.fetch_add(1, Ordering::Relaxed);
            (skip..skip + 2).contains(&step)
        } else {
            false
        };
        let shared_rotary = if *SHARED_ROPE_DECODE.get_or_init(|| {
            !matches!(
                std::env::var("GIGA_MLA_SHARED_ROPE").as_deref(),
                Ok("off" | "legacy")
            )
        }) {
            self.layers
                .iter()
                .find_map(|layer| match &layer.attention {
                    Attention::Mla(attention) => {
                        Some(attention.rotary_cache(state.position as i32))
                    }
                    Attention::GatedDeltaNet(_) => None,
                })
                .transpose()?
        } else {
            None
        };
        for (index, (layer, layer_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            if profile {
                let start = Instant::now();
                x = layer.forward_with_rotary(&x, layer_state, shared_rotary.as_ref())?;
                transforms::eval([&x])?;
                eprintln!(
                    "GIGA_DECODE_PROFILE layer={index} kind={:?} seconds={:.6}",
                    attention_kind(index),
                    start.elapsed().as_secs_f64()
                );
            } else {
                x = layer.forward_with_rotary(&x, layer_state, shared_rotary.as_ref())?;
            }
            if capture_features && DFLASH_TARGET_LAYERS.contains(&index) {
                features.push(x.clone());
            }
        }
        state.position += 1;
        Ok((x, features))
    }

    fn forward_hidden_chunk(
        &self,
        tokens: &[u32],
        state: &mut GenerationState,
        capture_features: bool,
        prompt_tokens: usize,
        allow_final_moe_row_pruning: bool,
    ) -> Result<(Array, Vec<Array>)> {
        if tokens.is_empty() {
            bail!("token chunk must contain at least one token ID");
        }
        for &token in tokens {
            validate_token(token)?;
        }
        self.validate_state(state)?;
        let token_count = i32::try_from(tokens.len()).context("token chunk is too large")?;

        let index = Array::from_slice(tokens, &[token_count]);
        let mut x = self.embeddings.take_axis(&index, 0)?;
        let mut features = Vec::with_capacity(DFLASH_TARGET_LAYERS.len());
        let final_chunk = state.position + tokens.len() == prompt_tokens;
        let profile_run = std::env::var_os("GIGA_PROFILE_PREFILL")
            .map(|_| PREFILL_PROFILE_RUN.fetch_add(1, Ordering::Relaxed));
        let layer_pipeline = layer_prefill_pipeline_enabled(
            self.prefill_warm.get(),
            tokens.len(),
            prompt_tokens,
            capture_features,
            allow_final_moe_row_pruning,
            profile_run.is_some(),
        );
        let mut pending: Option<PrefillBoundary> = None;
        for (index, (layer, layer_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            let prune =
                allow_final_moe_row_pruning && final_chunk && index + 1 == self.layers.len();
            let next = if prune {
                layer.forward_chunk_impl(&x, layer_state, prompt_tokens, true)
            } else if let Some(run) = profile_run {
                layer.forward_chunk_profiled(&x, layer_state, prompt_tokens, index, run)
            } else {
                layer.forward_chunk(&x, layer_state, prompt_tokens)
            };
            x = match next {
                Ok(next) => next,
                Err(error) => {
                    if let Some(pending) = pending.take()
                        && let Err(cleanup) = pending.evaluate()
                    {
                        return Err(cleanup.context(format!(
                                "layer pipeline cleanup failed after layer construction failed: {error:#}"
                            )));
                    }
                    return Err(error);
                }
            };
            if capture_features && DFLASH_TARGET_LAYERS.contains(&index) {
                features.push(x.clone());
            }
            if layer_pipeline && index + 1 < self.layers.len() {
                let boundary = PrefillBoundary::for_layer(&x, layer_state);
                if let Some(previous) = pending.take() {
                    previous.evaluate()?;
                }
                boundary.async_evaluate()?;
                pending = Some(boundary);
            }
        }
        if let Some(pending) = pending.take() {
            pending.evaluate()?;
        }
        state.position = state
            .position
            .checked_add(tokens.len())
            .context("generation position overflow")?;
        Ok((x, features))
    }

    fn forward_hidden_verify_chunk(
        &self,
        tokens: &[u32],
        state: &mut GenerationState,
        prompt_tokens: usize,
    ) -> Result<(Array, Vec<Array>)> {
        let token_count = i32::try_from(tokens.len()).context("token chunk is too large")?;
        let index = Array::from_slice(tokens, &[token_count]);
        let mut x = self.embeddings.take_axis(&index, 0)?;
        let mut features = Vec::with_capacity(DFLASH_TARGET_LAYERS.len());
        for (index, (layer, layer_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            if matches!(&layer.attention, Attention::Mla(_)) {
                let mut rows = Vec::with_capacity(tokens.len());
                for row in 0..token_count {
                    rows.push(layer.forward(&x.try_index(row)?, layer_state)?);
                }
                x = ops::stack(&rows, 0)?;
            } else {
                x = layer.forward_chunk(&x, layer_state, prompt_tokens)?;
            }
            if DFLASH_TARGET_LAYERS.contains(&index) {
                features.push(x.clone());
            }
        }
        state.position = state
            .position
            .checked_add(tokens.len())
            .context("generation position overflow")?;
        Ok((x, features))
    }

    fn validate_state(&self, state: &GenerationState) -> Result<()> {
        validate_state_layout(
            self.layers
                .iter()
                .map(|layer| attention_kind_from(&layer.attention)),
            state,
        )
    }

    pub fn prefill(&self, prompt_ids: &[u32], state: &mut GenerationState) -> Result<Array> {
        let chunk_size = automatic_prefill_chunk_size(prompt_ids.len(), self.prefill_warm.get());
        self.prefill_with_chunk_size(prompt_ids, state, chunk_size)
    }

    pub fn prefill_with_chunk_size(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
    ) -> Result<Array> {
        self.prefill_internal(prompt_ids, state, chunk_size, None)
            .map(|(logits, _)| logits)
    }

    fn prefill_internal(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
        draft_state: Option<&mut DraftState>,
    ) -> Result<(Array, Array)> {
        self.prefill_internal_with_async(prompt_ids, state, chunk_size, draft_state, None)
    }

    #[cfg(test)]
    pub(crate) fn prefill_with_chunk_size_and_async(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
        use_async: bool,
    ) -> Result<Array> {
        self.prefill_internal_with_async(prompt_ids, state, chunk_size, None, Some(use_async))
            .map(|(logits, _)| logits)
    }

    fn prefill_internal_with_async(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
        mut draft_state: Option<&mut DraftState>,
        async_override: Option<bool>,
    ) -> Result<(Array, Array)> {
        if prompt_ids.is_empty() {
            bail!("prompt must contain at least one token ID");
        }
        if state.position != 0 {
            bail!("prefill requires a fresh generation state");
        }
        let use_async = async_override.unwrap_or_else(|| {
            draft_state.is_none() && prompt_ids.len() > chunk_size && async_prefill_enabled()
        });
        if use_async {
            let final_hidden = self.prefill_chunks_async(prompt_ids, state, chunk_size)?;
            let logits = self.output_logits(&final_hidden)?;
            self.prefill_warm.set(true);
            return Ok((logits, final_hidden));
        }

        let mut final_hidden = None;
        let mut previous_hidden = None;
        for range in chunk_ranges(prompt_ids.len(), chunk_size)? {
            let capture_features = matches!(draft_state.as_deref(), Some(DraftState::DFlash(_)));
            let (hidden, features) = self.forward_hidden_chunk(
                &prompt_ids[range.clone()],
                state,
                capture_features,
                prompt_ids.len(),
                draft_state.is_none() && final_moe_row_pruning_enabled(),
            )?;
            if pipelined_prefill_decode_enabled(self.prefill_warm.get())
                && draft_state.is_none()
                && prompt_ids.len() <= chunk_size
            {
                PrefillBoundary::new(&hidden, state).async_evaluate()?;
            } else {
                evaluate_prefill_boundary(&hidden, state)?;
            }
            match draft_state.as_deref_mut() {
                Some(DraftState::NextN(draft_state)) => {
                    for (offset, &token) in prompt_ids[range.clone()].iter().enumerate() {
                        if let Some(previous_hidden) = &previous_hidden {
                            self.nextn
                                .as_ref()
                                .expect("checked NextN weights")
                                .forward(token, previous_hidden, draft_state)?;
                            draft_state.evaluate()?;
                        }
                        previous_hidden = Some(hidden.try_index(offset as i32)?);
                    }
                }
                Some(DraftState::DFlash(draft_state)) => {
                    draft_state.observe_chunk(
                        self.dflash.as_ref().expect("loaded DFlash draft"),
                        &features,
                    )?;
                    draft_state.evaluate()?;
                }
                None => {}
            }
            if range.end == prompt_ids.len() {
                final_hidden = Some(hidden.try_index(hidden.shape()[0] - 1)?);
            }
        }
        let final_hidden = final_hidden.expect("nonempty prompt");
        let logits = self.output_logits(&final_hidden)?;
        self.prefill_warm.set(true);
        Ok((logits, final_hidden))
    }

    fn prefill_cached(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
    ) -> Result<(Array, Array)> {
        let cached = self.prefix_cache.borrow_mut().take(prompt_ids, chunk_size);
        let mut final_hidden = None;
        if let Some(snapshot) = cached {
            *state = snapshot.state;
            if snapshot.prefix.len() == prompt_ids.len() {
                final_hidden = Some(snapshot.final_hidden);
            }
        }
        let cached_tokens = state.position;
        for range in chunk_ranges(prompt_ids.len(), chunk_size)? {
            if range.end <= cached_tokens {
                continue;
            }
            if range.start < cached_tokens {
                bail!("prefix cache position is not aligned to the prefill chunk");
            }
            let (hidden, _) = self.forward_hidden_chunk(
                &prompt_ids[range.clone()],
                state,
                false,
                prompt_ids.len(),
                false,
            )?;
            evaluate_prefill_boundary(&hidden, state)?;
            let last = hidden.try_index(hidden.shape()[0] - 1)?;
            final_hidden = Some(last.clone());
            self.prefix_cache.borrow_mut().insert(PrefixSnapshot {
                prefix: prompt_ids[..range.end].to_vec(),
                state: state.clone(),
                final_hidden: last,
            });
        }
        let final_hidden = final_hidden.expect("nonempty prompt");
        let logits = self.output_logits(&final_hidden)?;
        self.prefill_warm.set(true);
        Ok((logits, final_hidden))
    }

    fn prefill_chunks_async(
        &self,
        prompt_ids: &[u32],
        state: &mut GenerationState,
        chunk_size: usize,
    ) -> Result<Array> {
        let mut pending: Option<PrefillBoundary> = None;
        let mut final_hidden = None;
        for range in chunk_ranges(prompt_ids.len(), chunk_size)? {
            let hidden = match self.forward_hidden_chunk(
                &prompt_ids[range.clone()],
                state,
                false,
                prompt_ids.len(),
                final_moe_row_pruning_enabled(),
            ) {
                Ok((hidden, _)) => hidden,
                Err(error) => {
                    if let Some(pending) = pending.take()
                        && let Err(cleanup) = pending.evaluate()
                    {
                        return Err(cleanup.context(format!(
                                "asynchronous prefill cleanup failed after chunk construction failed: {error:#}"
                            )));
                    }
                    return Err(error);
                }
            };
            let boundary = PrefillBoundary::new(&hidden, state);
            if let Some(previous) = pending.take() {
                previous.evaluate()?;
            }
            if range.end == prompt_ids.len() {
                boundary.evaluate()?;
                final_hidden = Some(hidden.try_index(hidden.shape()[0] - 1)?);
            } else {
                boundary.async_evaluate()?;
                pending = Some(boundary);
            }
        }
        Ok(final_hidden.expect("nonempty prompt"))
    }

    pub(crate) fn prefill_batch(
        &self,
        prompt_ids: &[&[u32]],
        states: &mut [&mut GenerationState],
        chunk_size: usize,
    ) -> Result<Array> {
        if prompt_ids.is_empty() || prompt_ids.len() != states.len() {
            bail!("batch prefill requires one non-empty state per request");
        }
        if prompt_ids.len() == 1 {
            return Ok(self
                .prefill_with_chunk_size(prompt_ids[0], &mut *states[0], chunk_size)?
                .reshape(&[1, VOCAB_SIZE as i32])?);
        }
        let batch = prompt_ids.len();
        let prompt_tokens = prompt_ids[0].len();
        if prompt_tokens == 0 {
            bail!("batch prompts must contain at least one token ID");
        }
        if prompt_ids
            .iter()
            .any(|prompt| prompt.len() != prompt_tokens)
        {
            bail!("packed batch prefill requires equal prompt lengths");
        }
        for (index, (&prompt, state)) in prompt_ids.iter().zip(states.iter()).enumerate() {
            if state.position != 0 {
                bail!("batch prefill requires fresh generation states");
            }
            for &token in prompt {
                validate_token(token).with_context(|| format!("batch request slot {index}"))?;
            }
            self.validate_state(state)
                .with_context(|| format!("batch request slot {index} state"))?;
        }

        let batch = i32::try_from(batch).context("batch size is too large")?;
        let mut final_hidden = None;
        for range in chunk_ranges(prompt_tokens, chunk_size)? {
            let chunk_tokens = range.len();
            let flat_tokens = batch
                .checked_mul(i32::try_from(chunk_tokens).context("token chunk is too large")?)
                .context("batch token chunk is too large")?;
            let mut tokens = Vec::with_capacity(batch as usize * chunk_tokens);
            for prompt in prompt_ids {
                tokens.extend_from_slice(&prompt[range.clone()]);
            }
            let index = Array::from_slice(&tokens, &[flat_tokens]);
            let mut x = self.embeddings.take_axis(&index, 0)?.reshape(&[
                batch,
                chunk_tokens as i32,
                HIDDEN_SIZE,
            ])?;
            for (layer_index, layer) in self.layers.iter().enumerate() {
                x = layer.forward_batch_chunk(&x, states, layer_index, prompt_tokens)?;
            }
            for state in states.iter_mut() {
                state.position = state
                    .position
                    .checked_add(chunk_tokens)
                    .context("generation position overflow")?;
            }
            evaluate_batch_prefill_boundary(&x, states)?;
            if range.end == prompt_tokens {
                final_hidden = Some(x.try_index((.., chunk_tokens as i32 - 1, ..))?);
            }
        }
        self.batch_output_logits(&final_hidden.expect("nonempty batch prompt"), false)
    }

    pub(crate) fn forward_batch_tokens_for_greedy(
        &self,
        tokens: &[u32],
        states: &mut [&mut GenerationState],
    ) -> Result<Array> {
        if tokens.is_empty() || tokens.len() != states.len() {
            bail!("batch decode requires one token and state per active request");
        }
        if tokens.len() == 1 {
            let token = Array::from_slice(&tokens[..1], &[1]);
            return Ok(self
                .forward_token_for_greedy(&token, &mut *states[0])?
                .reshape(&[1, VOCAB_SIZE as i32])?);
        }
        for (index, (&token, state)) in tokens.iter().zip(states.iter()).enumerate() {
            validate_token(token).with_context(|| format!("batch request slot {index}"))?;
            self.validate_state(state)
                .with_context(|| format!("batch request slot {index} state"))?;
            state
                .position
                .checked_add(1)
                .context("generation position overflow")?;
        }
        let batch = i32::try_from(tokens.len()).context("batch size is too large")?;
        let index = Array::from_slice(tokens, &[batch]);
        let mut x = self.embeddings.take_axis(&index, 0)?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            x = layer.forward_batch_decode(&x, states, layer_index)?;
        }
        for state in states {
            state.position += 1;
        }
        self.batch_output_logits(&x, true)
    }

    pub fn new_batch_session(
        &self,
        requests: &[BatchRequest],
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
    ) -> Result<BatchSession> {
        BatchSession::new(self, requests, prefill_chunk_size, speculation)
    }

    pub fn generate_batch(&self, requests: &[BatchRequest]) -> Result<Vec<BatchResult>> {
        self.generate_batch_with_prefill_chunk_size(requests, DEFAULT_PREFILL_CHUNK_SIZE)
    }

    pub fn generate_batch_with_prefill_chunk_size(
        &self,
        requests: &[BatchRequest],
        prefill_chunk_size: usize,
    ) -> Result<Vec<BatchResult>> {
        self.generate_batch_with_speculation(requests, prefill_chunk_size, SpeculationMode::Off)
    }

    pub fn generate_batch_with_speculation(
        &self,
        requests: &[BatchRequest],
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
    ) -> Result<Vec<BatchResult>> {
        crate::batch::validate_batch_request_options(requests, prefill_chunk_size, speculation)?;
        if requests.len() == 1 {
            let request = &requests[0];
            let result = self.generate_with_prefill_chunk_size(
                &request.prompt_ids,
                request.max_tokens,
                request.eos_token_id,
                prefill_chunk_size,
            )?;
            return Ok(vec![BatchResult::from_single(result)]);
        }

        let mut session = self.new_batch_session(requests, prefill_chunk_size, speculation)?;
        session.prefill(self)?;
        while !session.is_finished() {
            session.decode_step(self)?;
        }
        Ok(session.into_results())
    }
}

pub(crate) fn validate_token(token: u32) -> Result<()> {
    if token >= VOCAB_SIZE {
        bail!("token ID {token} is outside vocabulary size {VOCAB_SIZE}");
    }
    Ok(())
}

fn validate_state_layout(
    layer_kinds: impl ExactSizeIterator<Item = AttentionKind>,
    state: &GenerationState,
) -> Result<()> {
    if state.layers.len() != layer_kinds.len() {
        bail!(
            "generation state has {} layers; expected {}",
            state.layers.len(),
            layer_kinds.len()
        );
    }
    let position = state.position;
    for (kind, layer_state) in layer_kinds.zip(&state.layers) {
        if kind != layer_state.kind() {
            bail!("layer attention and generation state types do not match");
        }
        if let LayerState::Mla(state) = layer_state
            && state.len() as usize != position
        {
            bail!("MLA history length does not match generation position");
        }
    }
    Ok(())
}

fn automatic_prefill_chunk_size(prompt_tokens: usize, _warm: bool) -> usize {
    if prompt_tokens == 2048 {
        2048
    } else {
        DEFAULT_PREFILL_CHUNK_SIZE
    }
}

fn chunk_ranges(
    token_count: usize,
    chunk_size: usize,
) -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    if chunk_size == 0 {
        bail!("prefill chunk size must be greater than zero");
    }
    Ok((0..token_count)
        .step_by(chunk_size)
        .map(move |start| start..start.saturating_add(chunk_size).min(token_count)))
}

struct PrefillBoundary {
    arrays: Vec<Array>,
}

impl PrefillBoundary {
    fn new(hidden: &Array, state: &GenerationState) -> Self {
        let mut arrays = vec![hidden.clone()];
        for layer in &state.layers {
            match layer {
                LayerState::GatedDeltaNet(state) => {
                    arrays.push(state.convolution_history.clone());
                    arrays.push(state.recurrent_state.clone());
                }
                LayerState::Mla(state) => {
                    arrays.push(state.keys.clone());
                    arrays.push(state.values.clone());
                    arrays.push(state.index_keys.clone());
                    if let Some(indices) = &state.last_selected_indices {
                        arrays.push(indices.clone());
                    }
                }
            }
        }
        Self { arrays }
    }

    fn for_layer(hidden: &Array, layer: &LayerState) -> Self {
        let mut arrays = vec![hidden.clone()];
        match layer {
            LayerState::GatedDeltaNet(state) => {
                arrays.push(state.convolution_history.clone());
                arrays.push(state.recurrent_state.clone());
            }
            LayerState::Mla(state) => {
                arrays.push(state.keys.clone());
                arrays.push(state.values.clone());
                arrays.push(state.index_keys.clone());
                if let Some(indices) = &state.last_selected_indices {
                    arrays.push(indices.clone());
                }
            }
        }
        Self { arrays }
    }

    fn evaluate(&self) -> Result<()> {
        transforms::eval(self.arrays.iter())?;
        Ok(())
    }

    fn async_evaluate(&self) -> Result<()> {
        transforms::async_eval(self.arrays.iter())?;
        Ok(())
    }
}

fn evaluate_prefill_boundary(hidden: &Array, state: &GenerationState) -> Result<()> {
    let mut arrays = vec![hidden];
    for layer in &state.layers {
        match layer {
            LayerState::GatedDeltaNet(state) => {
                arrays.push(&state.convolution_history);
                arrays.push(&state.recurrent_state);
            }
            LayerState::Mla(state) => {
                arrays.push(&state.keys);
                arrays.push(&state.values);
                arrays.push(&state.index_keys);
                if let Some(indices) = &state.last_selected_indices {
                    arrays.push(indices);
                }
            }
        }
    }
    transforms::eval(arrays)?;
    Ok(())
}

fn evaluate_batch_prefill_boundary(hidden: &Array, states: &[&mut GenerationState]) -> Result<()> {
    let mut arrays = vec![hidden];
    for state in states {
        for layer in &state.layers {
            match layer {
                LayerState::GatedDeltaNet(state) => {
                    arrays.push(&state.convolution_history);
                    arrays.push(&state.recurrent_state);
                }
                LayerState::Mla(state) => {
                    arrays.push(&state.keys);
                    arrays.push(&state.values);
                    arrays.push(&state.index_keys);
                    if let Some(indices) = &state.last_selected_indices {
                        arrays.push(indices);
                    }
                }
            }
        }
    }
    transforms::eval(arrays)?;
    Ok(())
}

fn layer_prefill_pipeline_enabled(
    warm_prefill: bool,
    chunk_tokens: usize,
    prompt_tokens: usize,
    capture_features: bool,
    allow_final_moe_row_pruning: bool,
    profiled: bool,
) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_LAYER_PIPELINE").as_deref() == Ok("on"))
        && layer_prefill_pipeline_allowed(
            warm_prefill,
            chunk_tokens,
            prompt_tokens,
            capture_features,
            allow_final_moe_row_pruning,
            profiled,
        )
}

fn layer_prefill_pipeline_allowed(
    warm_prefill: bool,
    chunk_tokens: usize,
    prompt_tokens: usize,
    capture_features: bool,
    allow_final_moe_row_pruning: bool,
    profiled: bool,
) -> bool {
    !warm_prefill
        && prompt_tokens == 19
        && chunk_tokens == prompt_tokens
        && !capture_features
        && !allow_final_moe_row_pruning
        && !profiled
}

fn pipelined_prefill_decode_enabled(warm_prefill: bool) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *MODE.get_or_init(|| match std::env::var("GIGA_PIPELINE_DECODE").as_deref() {
        Ok("on") => Some(true),
        Ok("off") => Some(false),
        _ => None,
    });
    forced.unwrap_or(!warm_prefill)
}

fn prefix_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_PREFIX_CACHE").as_deref() == Ok("on"))
}

fn nextn_pair_verify_enabled() -> bool {
    std::env::var("GIGA_NEXTN_VERIFY").as_deref() == Ok("pair")
}

fn dflash_hybrid_verify_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_DFLASH_VERIFY").as_deref() == Ok("chunk-gdn"))
}

fn dflash_chunked_verify_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("GIGA_DFLASH_VERIFY").as_deref(),
            Ok("chunk" | "chunk-gdn")
        )
    })
}

fn dflash_adaptive_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_DFLASH_ADAPTIVE").as_deref() != Ok("off"))
}

fn async_prefill_enabled() -> bool {
    std::env::var("GIGA_PREFILL_ASYNC").is_ok_and(|value| value.trim().eq_ignore_ascii_case("on"))
}

const DEFAULT_WIRED_LIMIT_BYTES: usize = 48 * (1_u64 << 30) as usize;
const DEFAULT_WIRED_MIN_MAPPED_BYTES: u64 = 24 * (1_u64 << 30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WiredLimitOverride {
    Auto,
    Off,
    Explicit(usize),
}

fn wired_limit_override() -> Result<WiredLimitOverride> {
    parse_wired_limit_override(std::env::var_os("GIGA_WIRED_LIMIT_GIB").as_deref())
}

fn parse_wired_limit_override(value: Option<&std::ffi::OsStr>) -> Result<WiredLimitOverride> {
    let Some(value) = value else {
        return Ok(WiredLimitOverride::Auto);
    };
    let limit = value.to_string_lossy();
    if limit.trim().eq_ignore_ascii_case("off") {
        return Ok(WiredLimitOverride::Off);
    }
    let gib = limit
        .parse::<f64>()
        .map_err(|_| anyhow!("GIGA_WIRED_LIMIT_GIB must be numeric or off"))?;
    if !gib.is_finite() || gib <= 0.0 {
        bail!("GIGA_WIRED_LIMIT_GIB must be positive and finite");
    }
    Ok(WiredLimitOverride::Explicit(
        (gib * (1_u64 << 30) as f64) as usize,
    ))
}

fn auto_wired_limit_bytes(quantization_bits: u8, mapped_bytes: u64) -> Option<usize> {
    (matches!(quantization_bits, 6 | 8) && mapped_bytes >= DEFAULT_WIRED_MIN_MAPPED_BYTES)
        .then_some(DEFAULT_WIRED_LIMIT_BYTES)
}

fn eager_non_moe_weights_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_EAGER_WEIGHTS").as_deref() == Ok("on"))
}

fn joint_weight_eval_value(value: Option<&str>) -> bool {
    match value {
        None | Some("joint") => true,
        Some(_) => false,
    }
}

fn joint_weight_eval_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        joint_weight_eval_value(std::env::var("GIGA_BATCH_WEIGHT_EVAL").ok().as_deref())
    })
}

fn clear_cache_after_load_policy(
    quantization_bits: u8,
    value: Option<&str>,
    joint_weight_eval: bool,
) -> bool {
    match value {
        Some("load") => true,
        Some("off") => false,
        _ => quantization_bits == 8 && joint_weight_eval,
    }
}

fn clear_cache_after_load_enabled(quantization_bits: u8) -> bool {
    clear_cache_after_load_policy(
        quantization_bits,
        std::env::var("GIGA_CLEAR_CACHE").ok().as_deref(),
        joint_weight_eval_enabled(),
    )
}

fn final_moe_row_pruning_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_FINAL_MOE").as_deref() == Ok("last-row"))
}

fn attention_kind_from(attention: &Attention) -> AttentionKind {
    match attention {
        Attention::GatedDeltaNet(_) => AttentionKind::GatedDeltaNet,
        Attention::Mla(_) => AttentionKind::Mla,
    }
}

fn seconds(duration: Duration) -> f64 {
    duration.as_secs_f64().max(f64::EPSILON)
}

struct GreedyCandidate {
    valid: Option<Array>,
    token: Array,
}

impl GreedyCandidate {
    fn evaluate(&self) -> Result<()> {
        if let Some(valid) = &self.valid {
            transforms::eval([valid, &self.token])?;
        } else {
            transforms::eval([&self.token])?;
        }
        Ok(())
    }

    fn async_evaluate(&self) -> Result<()> {
        if let Some(valid) = &self.valid {
            transforms::async_eval([valid, &self.token])?;
        } else {
            transforms::async_eval([&self.token])?;
        }
        Ok(())
    }

    fn read(&self) -> Result<u32> {
        self.evaluate()?;
        if let Some(valid) = &self.valid
            && !valid.item_exact::<bool>()
        {
            bail!("non-finite logits");
        }
        let token = self.token.item_exact::<u32>();
        if self.valid.is_none() && token == u32::MAX {
            bail!("non-finite logits");
        }
        Ok(token)
    }
}

fn greedy_candidate(logits: &Array, uncapped: bool) -> Result<GreedyCandidate> {
    if uncapped && let Some(token) = crate::ops::greedy_argmax_uncapped_metal(logits)? {
        return Ok(GreedyCandidate { valid: None, token });
    }
    let valid = if uncapped {
        ops::all(logits.is_nan()?.logical_not()?, None)?
    } else {
        ops::all(logits.is_finite()?, None)?
    };
    let token = ops::indexing::argmax(logits, None)?;
    Ok(GreedyCandidate {
        valid: Some(valid),
        token,
    })
}

#[cfg(test)]
fn greedy(logits: &Array) -> Result<u32> {
    greedy_candidate(logits, false)?.read()
}

#[cfg(test)]
fn greedy_uncapped(logits: &Array) -> Result<u32> {
    greedy_candidate(logits, true)?.read()
}

#[cfg(test)]
pub(crate) mod tests;
