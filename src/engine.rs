use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::{Array, Dtype, ops, ops::indexing::TryIndexOp, transforms};
use serde::Serialize;

use crate::{
    batch::{BatchRequest, BatchResult, BatchSession},
    dflash::{DFLASH_TARGET_LAYERS, DFlashDraft, DFlashSchedule, DFlashState},
    gdn::{GatedDeltaNet, GatedDeltaNetState, GatedDeltaNetWeights},
    mla::{IndexerWeights, Mla, MlaConfig, MlaState, MlaWeights},
    model::ModelPackage,
    moe::{Moe, MoeBackend, Router},
    ops::{GatedNorm, Linear, Mlp, soft_cap_logits},
    speculation::{
        SpeculationMode, SpeculationTelemetry, generate_speculative, generate_speculative_dflash,
    },
};

pub const NUM_LAYERS: usize = 32;
pub const HIDDEN_SIZE: i32 = 2560;
pub const VOCAB_SIZE: u32 = 128_256;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 2;
pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 1024;
static PREFILL_PROFILE_RUN: AtomicU64 = AtomicU64::new(0);
static DECODE_PROFILE_STEP: AtomicU64 = AtomicU64::new(0);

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
        let normalized = self.input_layernorm.forward(x)?;
        let attention = match (&self.attention, state) {
            (Attention::GatedDeltaNet(attention), LayerState::GatedDeltaNet(state)) => {
                attention.decode(&normalized, state)?
            }
            (Attention::Mla(attention), LayerState::Mla(state)) => {
                attention.decode_token(&normalized, state)?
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
                Ok(self.forward(&x.try_index(row as i32)?, &mut state.layers[layer_index])?)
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
                Ok(self.forward_chunk(
                    &x.try_index(row as i32)?,
                    &mut state.layers[layer_index],
                    prompt_tokens,
                )?)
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

#[derive(Debug)]
pub struct GigaChat4 {
    package: ModelPackage,
    embeddings: Array,
    layers: Vec<DecoderLayer>,
    final_norm: GatedNorm,
    lm_head: Linear,
    nextn: NextN,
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
        let package = ModelPackage::load(model_dir)
            .with_context(|| format!("could not load model at {}", model_dir.display()))?;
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
        let joint_weight_eval = joint_weight_eval_enabled();
        let mut eager = Vec::new();
        if joint_weight_eval {
            eager = arrays
                .iter()
                .filter(|(name, _)| !name.contains(".mlp.experts."))
                .map(|(_, array)| array.clone())
                .collect();
        } else if eager_non_moe_weights_enabled() {
            // Preserve grouped-expert construction and avoid retaining a second raw routed graph
            // while matching applerum's eager non-MoE parameter loading.
            let eager = arrays
                .iter()
                .filter(|(name, _)| !name.contains(".mlp.experts."))
                .map(|(_, array)| array)
                .collect::<Vec<_>>();
            transforms::eval(eager)?;
        }
        let mut weights = WeightMap { arrays };
        let embeddings = weights.array("model.embed_tokens.weight")?;
        let final_norm = weights.gated_norm("model.norm")?;
        let lm_head = weights.linear("lm_head")?;
        let nextn = weights.nextn().context("NextN layer 32")?;
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for index in 0..NUM_LAYERS {
            layers.push(
                weights
                    .decoder_layer(index, moe_backend)
                    .with_context(|| format!("layer {index}"))?,
            );
        }
        let dflash = if speculation == SpeculationMode::DFlash {
            Some(
                DFlashDraft::load(package.root())
                    .context("could not load the matching local DFlash2 draft")?,
            )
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
        if clear_cache_after_load_enabled() {
            mlx_rs::memory::clear_cache()?;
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
        transforms::async_eval([&following.valid, &following.token])?;
        while output_ids.len() < max_tokens {
            let next_following = if output_ids.len() + 1 < max_tokens {
                let logits = self.forward_token_for_greedy(&following.token, state)?;
                let candidate = greedy_candidate(&logits, true)?;
                transforms::async_eval([&candidate.valid, &candidate.token])?;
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
        let profile = std::env::var_os("GIGA_PROFILE_DECODE").is_some()
            && DECODE_PROFILE_STEP.fetch_add(1, Ordering::Relaxed) < 2;
        for (index, (layer, layer_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            if profile {
                let start = Instant::now();
                x = layer.forward(&x, layer_state)?;
                transforms::eval([&x])?;
                eprintln!(
                    "GIGA_DECODE_PROFILE layer={index} kind={:?} seconds={:.6}",
                    attention_kind(index),
                    start.elapsed().as_secs_f64()
                );
            } else {
                x = layer.forward(&x, layer_state)?;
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
                    if let Some(pending) = pending.take() {
                        if let Err(cleanup) = pending.evaluate() {
                            return Err(cleanup.context(format!(
                                "layer pipeline cleanup failed after layer construction failed: {error:#}"
                            )));
                        }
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
                            self.nextn.forward(token, previous_hidden, draft_state)?;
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
                    if let Some(pending) = pending.take() {
                        if let Err(cleanup) = pending.evaluate() {
                            return Err(cleanup.context(format!(
                                "asynchronous prefill cleanup failed after chunk construction failed: {error:#}"
                            )));
                        }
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

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
    ) -> Result<GenerationResult> {
        self.generate_with_prefill_chunk_size(
            prompt_ids,
            max_tokens,
            eos_token_id,
            DEFAULT_PREFILL_CHUNK_SIZE,
        )
    }

    pub fn generate_with_prefill_chunk_size(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
    ) -> Result<GenerationResult> {
        self.generate_with_callback(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            |_| Ok(()),
        )
    }

    pub fn generate_with_callback(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerationResult> {
        self.generate_internal(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            SpeculationMode::Off,
            on_token,
        )
    }

    pub fn generate_auto(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        speculation: SpeculationMode,
    ) -> Result<GenerationResult> {
        self.generate_internal(prompt_ids, max_tokens, eos_token_id, 0, speculation, |_| {
            Ok(())
        })
    }

    pub fn generate_with_speculation(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
    ) -> Result<GenerationResult> {
        self.generate_internal(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            speculation,
            |_| Ok(()),
        )
    }

    fn generate_internal(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
        mut on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerationResult> {
        let warm_prefill = self.prefill_warm.get();
        let mut state = self.initial_state()?;
        let mut draft_state = match speculation {
            SpeculationMode::Off => None,
            SpeculationMode::NextN => Some(DraftState::NextN(NextNState::new()?)),
            SpeculationMode::DFlash => Some(DraftState::DFlash(DFlashState::default())),
        };
        let prefill_start = Instant::now();
        let prefill_chunk_size = if prefill_chunk_size == 0 {
            automatic_prefill_chunk_size(prompt_ids.len(), self.prefill_warm.get())
        } else {
            prefill_chunk_size
        };
        let (logits, final_hidden) =
            if speculation == SpeculationMode::Off && self.use_prefix_cache.get() {
                self.prefill_cached(prompt_ids, &mut state, prefill_chunk_size)?
            } else {
                self.prefill_internal(
                    prompt_ids,
                    &mut state,
                    prefill_chunk_size,
                    draft_state.as_mut(),
                )?
            };
        let mut candidate = greedy_candidate(&logits, false)?;
        let pipeline = speculation == SpeculationMode::Off
            && pipelined_prefill_decode_enabled(warm_prefill)
            && prompt_ids.len() <= prefill_chunk_size
            && max_tokens > 1;
        let mut pipelined_following = None;
        if pipeline {
            transforms::async_eval([&candidate.valid, &candidate.token])?;
            let logits = self.forward_token_for_greedy(&candidate.token, &mut state)?;
            let following = greedy_candidate(&logits, true)?;
            transforms::async_eval([&following.valid, &following.token])?;
            pipelined_following = Some(following);
        } else {
            candidate.evaluate()?;
        }
        let mut prefill_elapsed = None;

        let decode_start = Instant::now();
        let (output_ids, stopped_on_eos, telemetry) = match speculation {
            SpeculationMode::Off => {
                let mut output_ids = Vec::with_capacity(max_tokens);
                let mut stopped_on_eos = false;
                while output_ids.len() < max_tokens {
                    let following = if output_ids.len() + 1 >= max_tokens {
                        None
                    } else if let Some(following) = pipelined_following.take() {
                        Some(following)
                    } else {
                        let logits = self.forward_token_for_greedy(&candidate.token, &mut state)?;
                        let following = greedy_candidate(&logits, true)?;
                        transforms::async_eval([&following.valid, &following.token])?;
                        Some(following)
                    };
                    let next = candidate.read()?;
                    if prefill_elapsed.is_none() {
                        prefill_elapsed = Some(prefill_start.elapsed());
                    }
                    if next == eos_token_id {
                        stopped_on_eos = true;
                        break;
                    }
                    output_ids.push(next);
                    on_token(next)?;
                    let Some(following) = following else {
                        break;
                    };
                    candidate = following;
                }
                (output_ids, stopped_on_eos, None)
            }
            SpeculationMode::NextN => {
                let initial_token = candidate.read()?;
                let Some(DraftState::NextN(draft_state)) = draft_state.as_mut() else {
                    unreachable!()
                };
                let outcome = generate_speculative(
                    initial_token,
                    final_hidden,
                    &mut state,
                    draft_state,
                    max_tokens,
                    eos_token_id,
                    |token, hidden, draft_state| {
                        let logits = self.nextn.forward(token, hidden, draft_state)?;
                        let proposal = greedy_candidate(&logits, true)?.read()?;
                        draft_state.evaluate()?;
                        Ok(vec![proposal])
                    },
                    |token, state| {
                        let hidden = self.forward_hidden_token(token, state)?;
                        let logits = self.uncapped_output_logits(&hidden)?;
                        let prediction = greedy_candidate(&logits, true)?.read()?;
                        Ok((prediction, hidden))
                    },
                    |_, _| Ok(()),
                    |token, previous_hidden, draft_state| {
                        self.nextn.forward(token, previous_hidden, draft_state)?;
                        draft_state.evaluate()
                    },
                    &mut on_token,
                )?;
                (
                    outcome.output_ids,
                    outcome.stopped_on_eos,
                    Some(outcome.telemetry),
                )
            }
            SpeculationMode::DFlash => {
                let initial_token = candidate.read()?;
                let Some(DraftState::DFlash(draft_state)) = draft_state.as_mut() else {
                    unreachable!()
                };
                let adaptive = dflash_adaptive_enabled();
                let outcome = generate_speculative_dflash(
                    initial_token,
                    DFlashHidden {
                        features: Vec::new(),
                    },
                    &mut state,
                    draft_state,
                    max_tokens,
                    eos_token_id,
                    dflash_chunked_verify_enabled(),
                    |draft_state| {
                        if adaptive {
                            draft_state.schedule()
                        } else {
                            DFlashSchedule::Draft
                        }
                    },
                    |token, _, draft_state| {
                        let proposals = self
                            .dflash
                            .as_ref()
                            .expect("loaded DFlash draft")
                            .propose(token, &self.embeddings, &self.lm_head, draft_state)?;
                        if adaptive {
                            draft_state.record_adaptive(proposals.len());
                        }
                        Ok(proposals)
                    },
                    |token, state| {
                        let (hidden, features) = self.forward_hidden_token_array_internal(
                            &Array::from_slice(&[token], &[1]),
                            state,
                            true,
                        )?;
                        let logits = self.uncapped_output_logits(&hidden)?;
                        let prediction = greedy_candidate(&logits, true)?.read()?;
                        Ok((prediction, DFlashHidden { features }))
                    },
                    |tokens, state| self.forward_dflash_block_for_greedy(tokens, state),
                    |hidden, draft_state| {
                        draft_state.observe(hidden.features.clone());
                        Ok(())
                    },
                    |_, previous_hidden, draft_state| {
                        draft_state.observe(previous_hidden.features.clone());
                        Ok(())
                    },
                    &mut on_token,
                )?;
                let mut output_ids = outcome.output_ids;
                let mut stopped_on_eos = outcome.stopped_on_eos;
                if let Some(anchor) = outcome.fallback_token {
                    stopped_on_eos = self.continue_ordinary_after_dflash(
                        anchor,
                        &mut state,
                        &mut output_ids,
                        max_tokens,
                        eos_token_id,
                        &mut on_token,
                    )?;
                }
                (output_ids, stopped_on_eos, Some(outcome.telemetry))
            }
        };
        let prefill_elapsed = prefill_elapsed.unwrap_or_else(|| prefill_start.elapsed());
        let decode_elapsed = decode_start.elapsed();
        let output_len = output_ids.len();
        Ok(GenerationResult {
            output_ids,
            output_text: None,
            stopped_on_eos,
            prefill_seconds: seconds(prefill_elapsed),
            decode_seconds: seconds(decode_elapsed),
            prefill_tokens_per_second: prompt_ids.len() as f64 / seconds(prefill_elapsed),
            decode_tokens_per_second: output_len.saturating_sub(1) as f64 / seconds(decode_elapsed),
            speculation: telemetry,
        })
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
        if let LayerState::Mla(state) = layer_state {
            if state.len() as usize != position {
                bail!("MLA history length does not match generation position");
            }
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

fn clear_cache_after_load_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("GIGA_CLEAR_CACHE").as_deref() {
        Ok("load") => true,
        Ok("off") => false,
        _ => joint_weight_eval_enabled(),
    })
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
    valid: Array,
    token: Array,
}

impl GreedyCandidate {
    fn evaluate(&self) -> Result<()> {
        transforms::eval([&self.valid, &self.token])?;
        Ok(())
    }

    fn read(&self) -> Result<u32> {
        self.evaluate()?;
        if !self.valid.item_exact::<bool>() {
            bail!("non-finite logits");
        }
        Ok(self.token.item_exact::<u32>())
    }
}

fn greedy_candidate(logits: &Array, uncapped: bool) -> Result<GreedyCandidate> {
    let valid = if uncapped {
        ops::all(logits.is_nan()?.logical_not()?, None)?
    } else {
        ops::all(logits.is_finite()?, None)?
    };
    let token = ops::indexing::argmax(logits, None)?;
    Ok(GreedyCandidate { valid, token })
}

#[cfg(test)]
fn greedy(logits: &Array) -> Result<u32> {
    greedy_candidate(logits, false)?.read()
}

#[cfg(test)]
fn greedy_uncapped(logits: &Array) -> Result<u32> {
    greedy_candidate(logits, true)?.read()
}

#[derive(Debug)]
struct WeightMap {
    arrays: BTreeMap<String, Array>,
}

impl WeightMap {
    fn array(&mut self, name: &str) -> Result<Array> {
        self.arrays
            .remove(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}'"))
    }

    fn linear(&mut self, prefix: &str) -> Result<Linear> {
        let weight = self.array(&format!("{prefix}.weight"))?;
        match weight.dtype() {
            Dtype::Bfloat16 => Ok(Linear::Dense { weight }),
            Dtype::Uint32 => Ok(Linear::AffineQ8 {
                weight,
                scales: self.array(&format!("{prefix}.scales"))?,
                biases: self.array(&format!("{prefix}.biases"))?,
            }),
            dtype => bail!("tensor '{prefix}.weight' has unsupported dtype {dtype:?}"),
        }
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

    fn mla(&mut self, prefix: &str) -> Result<Mla> {
        Ok(Mla::new(
            MlaConfig::gigachat4(),
            MlaWeights {
                q_a_proj: self.linear(&format!("{prefix}.q_a_proj"))?,
                q_a_layernorm: self.gated_norm(&format!("{prefix}.q_a_layernorm"))?,
                q_b_proj: self.linear(&format!("{prefix}.q_b_proj"))?,
                kv_a_proj_with_mqa: self.linear(&format!("{prefix}.kv_a_proj_with_mqa"))?,
                kv_a_layernorm: self.gated_norm(&format!("{prefix}.kv_a_layernorm"))?,
                kv_b_proj: self.linear(&format!("{prefix}.kv_b_proj"))?,
                indexer: IndexerWeights {
                    wk: self.linear(&format!("{prefix}.indexer.wk"))?,
                    k_norm: self.array(&format!("{prefix}.indexer.k_norm.weight"))?,
                    wq_b: self.linear(&format!("{prefix}.indexer.wq_b"))?,
                    weights_proj: self.linear(&format!("{prefix}.indexer.weights_proj"))?,
                },
                gate_proj: self.linear(&format!("{prefix}.gate_proj"))?,
                o_proj: self.linear(&format!("{prefix}.o_proj"))?,
            },
        )?)
    }

    fn nextn(&mut self) -> Result<NextN> {
        let prefix = "model.layers.32";
        let attention = self.mla(&format!("{prefix}.self_attn"))?;
        Ok(NextN {
            embeddings: self.array(&format!("{prefix}.embed_tokens.weight"))?,
            embedding_norm: self.gated_norm(&format!("{prefix}.enorm"))?,
            hidden_norm: self.gated_norm(&format!("{prefix}.hnorm"))?,
            projection: self.linear(&format!("{prefix}.eh_proj"))?,
            layer: DecoderLayer {
                input_layernorm: self.gated_norm(&format!("{prefix}.input_layernorm"))?,
                attention: Attention::Mla(attention),
                post_self_attn_layernorm: self
                    .gated_norm(&format!("{prefix}.post_self_attn_layernorm"))?,
                post_attention_layernorm: self
                    .gated_norm(&format!("{prefix}.post_attention_layernorm"))?,
                feedforward: FeedForward::Dense(self.mlp(&format!("{prefix}.mlp"))?),
                post_feedforward_layernorm: self
                    .gated_norm(&format!("{prefix}.post_feedforward_layernorm"))?,
            },
            output_norm: self.gated_norm(&format!("{prefix}.shared_head.norm"))?,
            output_head: self.linear(&format!("{prefix}.shared_head.head"))?,
        })
    }

    fn decoder_layer(&mut self, index: usize, moe_backend: MoeBackend) -> Result<DecoderLayer> {
        let prefix = format!("model.layers.{index}");
        let attention_prefix = format!("{prefix}.self_attn");
        let attention = match attention_kind(index) {
            AttentionKind::GatedDeltaNet => {
                Attention::GatedDeltaNet(GatedDeltaNet::new_gigachat4(GatedDeltaNetWeights {
                    in_proj_qkvz: self.linear(&format!("{attention_prefix}.in_proj_qkvz"))?,
                    in_proj_ba: self.linear(&format!("{attention_prefix}.in_proj_ba"))?,
                    conv1d_weight: self.array(&format!("{attention_prefix}.conv1d.weight"))?,
                    a_log: self.array(&format!("{attention_prefix}.A_log"))?,
                    dt_bias: self.array(&format!("{attention_prefix}.dt_bias"))?,
                    norm_weight: self.array(&format!("{attention_prefix}.norm.weight"))?,
                    out_proj: self.linear(&format!("{attention_prefix}.out_proj"))?,
                }))
            }
            AttentionKind::Mla => Attention::Mla(self.mla(&attention_prefix)?),
        };
        let mlp_prefix = format!("{prefix}.mlp");
        let feedforward = if has_dense_feedforward(index) {
            FeedForward::Dense(self.mlp(&mlp_prefix)?)
        } else {
            let experts = (0..192)
                .map(|expert| self.mlp(&format!("{mlp_prefix}.experts.{expert}")))
                .collect::<Result<Vec<_>>>()?;
            let router = Router::new(
                self.array(&format!("{mlp_prefix}.gate.weight"))?,
                self.array(&format!("{mlp_prefix}.gate.e_score_correction_bias"))?,
            );
            let shared_expert = self.mlp(&format!("{mlp_prefix}.shared_experts"))?;
            let moe = match moe_backend {
                MoeBackend::Legacy => Moe::new(router, experts, shared_expert),
                MoeBackend::GatherQmm => Moe::new_grouped(router, experts, shared_expert)?,
            };
            FeedForward::MoE(moe)
        };
        Ok(DecoderLayer {
            input_layernorm: self.gated_norm(&format!("{prefix}.input_layernorm"))?,
            attention,
            post_self_attn_layernorm: self
                .gated_norm(&format!("{prefix}.post_self_attn_layernorm"))?,
            post_attention_layernorm: self
                .gated_norm(&format!("{prefix}.post_attention_layernorm"))?,
            feedforward,
            post_feedforward_layernorm: self
                .gated_norm(&format!("{prefix}.post_feedforward_layernorm"))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::{gdn::GatedDeltaNetShape, mla::MlaConfig};

    fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
        let values = values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    #[test]
    fn greedy_joint_evaluation_selects_argmax_and_rejects_nonfinite_logits() {
        let logits = Array::from_slice(&[0.5_f32, 3.0, -1.0, 2.0], &[4]);
        assert_eq!(greedy(&logits).unwrap(), 1);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let logits = Array::from_slice(&[0.5_f32, value, -1.0], &[3]);
            assert!(greedy(&logits).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn uncapped_greedy_matches_monotonic_soft_cap_including_infinities_and_ties() {
        for values in [
            vec![-2.0, -2.0, 1.0, 0.0],
            vec![f32::NEG_INFINITY, -1000.0, 30.0, f32::INFINITY],
            vec![1000.0, 30.0, 1000.0, -30.0],
        ] {
            let logits = Array::from_slice(&values, &[values.len() as i32]);
            let expected = greedy(&soft_cap_logits(&logits).unwrap()).unwrap();
            assert_eq!(greedy_uncapped(&logits).unwrap(), expected);
        }
        let logits = Array::from_slice(&[0.0_f32, f32::NAN, 1.0], &[3]);
        assert!(greedy_uncapped(&logits).is_err());
    }

    #[test]
    fn weight_mapping_distinguishes_dense_q8_and_norm_projections() {
        let mut arrays = BTreeMap::new();
        arrays.insert(
            "dense.weight".to_owned(),
            bf16_array(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
        );
        arrays.insert(
            "q8.weight".to_owned(),
            Array::from_slice(&[0_u32; 4], &[2, 2]),
        );
        arrays.insert("q8.scales".to_owned(), bf16_array(&[1.0; 4], &[2, 2]));
        arrays.insert("q8.biases".to_owned(), bf16_array(&[0.0; 4], &[2, 2]));
        arrays.insert("norm.weight".to_owned(), bf16_array(&[1.0; 2], &[2]));
        for (prefix, suffix) in [
            ("norm.gate_up_projection", "weight"),
            ("norm.gate_down_projection", "weight"),
        ] {
            arrays.insert(format!("{prefix}.{suffix}"), bf16_array(&[0.0; 4], &[2, 2]));
        }
        let mut weights = WeightMap { arrays };

        assert!(matches!(
            weights.linear("dense").unwrap(),
            Linear::Dense { .. }
        ));
        assert!(matches!(
            weights.linear("q8").unwrap(),
            Linear::AffineQ8 { .. }
        ));
        let norm = weights.gated_norm("norm").unwrap();
        assert_eq!(norm.weight.shape(), [2]);
        assert!(weights.linear("missing").is_err());
    }

    #[test]
    fn layer_schedule_has_three_gdn_layers_per_mla_layer() {
        let kinds = (0..NUM_LAYERS).map(attention_kind).collect::<Vec<_>>();
        assert_eq!(
            kinds
                .iter()
                .filter(|&&kind| kind == AttentionKind::GatedDeltaNet)
                .count(),
            24
        );
        assert_eq!(
            kinds
                .iter()
                .enumerate()
                .filter_map(|(index, &kind)| (kind == AttentionKind::Mla).then_some(index))
                .collect::<Vec<_>>(),
            [3, 7, 11, 15, 19, 23, 27, 31]
        );
        assert!((0..NUM_LAYERS).any(|layer| has_dense_feedforward(layer)));
        assert_eq!(
            (0..NUM_LAYERS)
                .filter(|&layer| has_dense_feedforward(layer))
                .collect::<Vec<_>>(),
            [0]
        );
    }

    fn test_generation_state() -> GenerationState {
        let gdn = GatedDeltaNetShape::new(2, 1, 2, 2);
        let mla = MlaConfig {
            hidden_size: 2,
            q_lora_rank: 2,
            kv_lora_rank: 2,
            num_heads: 1,
            qk_nope_head_dim: 2,
            qk_rope_head_dim: 2,
            v_head_dim: 2,
            index_num_heads: 1,
            index_head_dim: 2,
            index_rope_head_dim: 2,
            index_topk: 2,
        };
        let layers = (0..NUM_LAYERS)
            .map(|index| match attention_kind(index) {
                AttentionKind::GatedDeltaNet => {
                    LayerState::GatedDeltaNet(GatedDeltaNetState::zeros(&gdn).unwrap())
                }
                AttentionKind::Mla => LayerState::Mla(MlaState::new(&mla).unwrap()),
            })
            .collect::<Vec<_>>();
        GenerationState::new(layers)
    }

    fn prefix_snapshot(prefix: &[u32]) -> PrefixSnapshot {
        PrefixSnapshot {
            prefix: prefix.to_vec(),
            state: GenerationState {
                layers: Vec::new(),
                position: prefix.len(),
            },
            final_hidden: Array::from_slice(&[0.0_f32], &[1]),
        }
    }

    #[test]
    fn prefix_cache_selects_exact_or_aligned_deepest_prefix_and_bounds_lru() {
        let mut cache = PrefixCache::default();
        for prefix in [&[1_u32][..], &[1, 2][..], &[1, 2, 3][..], &[4][..]] {
            cache.insert(prefix_snapshot(prefix));
        }
        let exact = cache.take(&[1, 2, 3], 2).unwrap();
        assert_eq!(exact.prefix, [1, 2, 3]);
        assert_eq!(exact.state.position, 3);
        let aligned = cache.take(&[1, 2, 3, 4], 2).unwrap();
        assert_eq!(aligned.prefix, [1, 2]);
        assert!(cache.take(&[9], 1).is_none());
        cache.insert(prefix_snapshot(&[5]));
        assert_eq!(cache.entries.len(), 4);
    }

    #[test]
    fn generation_state_preserves_layer_types_and_position() {
        let mut state = test_generation_state();

        assert_eq!(state.position(), 0);
        assert_eq!(state.layers().len(), NUM_LAYERS);
        for (index, layer) in state.layers().iter().enumerate() {
            assert_eq!(layer.kind(), attention_kind(index));
            if let LayerState::Mla(mla) = layer {
                assert_eq!(mla.len(), 0);
            }
        }
        state.position = 7;
        assert_eq!(state.position(), 7);
    }

    fn compare_array_bits(label: &str, actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape(), "{label} shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
        match actual.dtype() {
            Dtype::Bfloat16 => assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "{label}"
            ),
            Dtype::Float32 => assert_eq!(
                actual.to_vec_exact::<f32>().unwrap(),
                expected.to_vec_exact::<f32>().unwrap(),
                "{label}"
            ),
            Dtype::Uint32 => assert_eq!(
                actual.to_vec_exact::<u32>().unwrap(),
                expected.to_vec_exact::<u32>().unwrap(),
                "{label}"
            ),
            dtype => panic!("unsupported test dtype {dtype:?} for {label}"),
        }
    }

    fn compare_generation_states(actual: &GenerationState, expected: &GenerationState) {
        assert_eq!(actual.position, expected.position);
        for (layer, (actual, expected)) in actual.layers.iter().zip(&expected.layers).enumerate() {
            match (actual, expected) {
                (LayerState::GatedDeltaNet(actual), LayerState::GatedDeltaNet(expected)) => {
                    compare_array_bits(
                        &format!("GDN convolution layer {layer}"),
                        &actual.convolution_history,
                        &expected.convolution_history,
                    );
                    compare_array_bits(
                        &format!("GDN recurrence layer {layer}"),
                        &actual.recurrent_state,
                        &expected.recurrent_state,
                    );
                }
                (LayerState::Mla(actual), LayerState::Mla(expected)) => {
                    for (name, actual, expected) in [
                        ("keys", &actual.keys, &expected.keys),
                        ("values", &actual.values, &expected.values),
                        ("index keys", &actual.index_keys, &expected.index_keys),
                    ] {
                        compare_array_bits(&format!("MLA {name} layer {layer}"), actual, expected);
                    }
                    assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
                    match (
                        &actual.last_selected_indices,
                        &expected.last_selected_indices,
                    ) {
                        (Some(actual), Some(expected)) => compare_array_bits(
                            &format!("MLA selection layer {layer}"),
                            actual,
                            expected,
                        ),
                        (None, None) => {}
                        _ => panic!("MLA selection presence differs at layer {layer}"),
                    }
                }
                _ => panic!("state kind differs at layer {layer}"),
            }
        }
    }

    fn compare_bf16_within(label: &str, actual: &Array, expected: &Array, max_abs: f32) {
        assert_eq!(actual.shape(), expected.shape(), "{label} shape");
        let actual = actual.to_vec_exact::<bf16>().unwrap();
        let expected = expected.to_vec_exact::<bf16>().unwrap();
        let mut observed_abs = 0.0_f32;
        let mut observed_scaled = 0.0_f32;
        for (actual, expected) in actual.iter().zip(&expected) {
            let difference = (actual.to_f32() - expected.to_f32()).abs();
            observed_abs = observed_abs.max(difference);
            observed_scaled = observed_scaled.max(difference / (1.0 + expected.to_f32().abs()));
        }
        assert!(observed_abs <= max_abs, "{label}: {observed_abs} absolute");
        eprintln!("{label}: max {observed_abs} absolute, {observed_scaled} scaled");
    }

    #[test]
    fn real_final_moe_row_pruning_bounds_hidden_and_preserves_output_and_state() {
        let _guard = crate::test_support::REAL_MODEL_TEST_LOCK.lock().unwrap();
        let root = std::env::var_os("GIGACHAT_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("HOME")).join(".lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8")
            });
        let model = GigaChat4::load(&root).unwrap();
        let tokens = crate::bench::deterministic_prompt(128, 0);
        let mut expected_state = model.initial_state().unwrap();
        let mut actual_state = model.initial_state().unwrap();
        let (expected, expected_features) = model
            .forward_hidden_chunk(&tokens, &mut expected_state, false, tokens.len(), false)
            .unwrap();
        let (actual, actual_features) = model
            .forward_hidden_chunk(&tokens, &mut actual_state, false, tokens.len(), true)
            .unwrap();
        assert!(expected_features.is_empty() && actual_features.is_empty());
        assert_eq!(actual.shape(), [1, HIDDEN_SIZE]);
        compare_bf16_within(
            "final hidden",
            &actual,
            &expected.try_index((127.., ..)).unwrap(),
            0.125,
        );
        let actual_logits = model.output_logits(&actual.try_index(0).unwrap()).unwrap();
        let expected_logits = model
            .output_logits(&expected.try_index(127).unwrap())
            .unwrap();
        assert_eq!(
            greedy(&actual_logits).unwrap(),
            greedy(&expected_logits).unwrap()
        );
        compare_generation_states(&actual_state, &expected_state);
    }

    #[test]
    fn joint_weight_evaluation_is_the_default_with_explicit_fallbacks() {
        for value in [None, Some("joint")] {
            assert!(joint_weight_eval_value(value));
        }
        for value in [Some("on"), Some("off"), Some("4"), Some("invalid")] {
            assert!(!joint_weight_eval_value(value));
        }
    }

    #[test]
    fn decode_pipeline_defaults_to_cold_only() {
        assert!(pipelined_prefill_decode_enabled(false));
        assert!(!pipelined_prefill_decode_enabled(true));
    }

    #[test]
    fn layer_pipeline_is_limited_to_unprofiled_cold_single_chunk_19() {
        assert!(layer_prefill_pipeline_allowed(
            false, 19, 19, false, false, false
        ));
        for args in [
            (true, 19, 19, false, false, false),
            (false, 18, 19, false, false, false),
            (false, 20, 20, false, false, false),
            (false, 19, 19, true, false, false),
            (false, 19, 19, false, true, false),
            (false, 19, 19, false, false, true),
        ] {
            assert!(!layer_prefill_pipeline_allowed(
                args.0, args.1, args.2, args.3, args.4, args.5
            ));
        }
    }

    #[test]
    fn prefill_chunk_ranges_cover_partitions_without_gaps_or_overlap() {
        for (tokens, size, expected) in [
            (1, 1, vec![0..1]),
            (7, 3, vec![0..3, 3..6, 6..7]),
            (8, 4, vec![0..4, 4..8]),
            (8, 256, vec![0..8]),
            (0, 32, vec![]),
        ] {
            let ranges = chunk_ranges(tokens, size).unwrap().collect::<Vec<_>>();
            assert_eq!(ranges, expected, "tokens={tokens}, chunk_size={size}");
        }
        assert_eq!(
            chunk_ranges(128, 1).unwrap().count(),
            128,
            "one-token chunks must cover the entire prompt"
        );
        assert_eq!(
            chunk_ranges(128, 32).unwrap().collect::<Vec<_>>(),
            vec![0..32, 32..64, 64..96, 96..128]
        );
        assert_eq!(
            chunk_ranges(2048, 512).unwrap().collect::<Vec<_>>(),
            vec![0..512, 512..1024, 1024..1536, 1536..2048]
        );
        assert_eq!(
            chunk_ranges(2048, 1024).unwrap().collect::<Vec<_>>(),
            vec![0..1024, 1024..2048]
        );
        assert!(chunk_ranges(1, 0).is_err());
        assert_eq!(automatic_prefill_chunk_size(2048, false), 2048);
        assert_eq!(automatic_prefill_chunk_size(2048, true), 2048);
        for tokens in [1, 19, 128, 512, 1024, 2047, 2049] {
            assert_eq!(
                automatic_prefill_chunk_size(tokens, false),
                DEFAULT_PREFILL_CHUNK_SIZE
            );
            assert_eq!(
                automatic_prefill_chunk_size(tokens, true),
                DEFAULT_PREFILL_CHUNK_SIZE
            );
        }
    }

    #[test]
    fn state_layout_validation_rejects_missing_mismatched_and_misaligned_layers() {
        let state = test_generation_state();
        assert!(
            validate_state_layout((0..NUM_LAYERS).map(attention_kind), &state).is_ok(),
            "the standard layer layout must be accepted"
        );

        let mut missing = test_generation_state();
        missing.layers.pop();
        let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &missing)
            .unwrap_err()
            .to_string();
        assert!(error.contains("generation state has 31 layers"), "{error}");

        let mut mismatched = test_generation_state();
        mismatched.layers.swap(0, 3);
        let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &mismatched)
            .unwrap_err()
            .to_string();
        assert!(error.contains("state types do not match"), "{error}");

        let mut misaligned = test_generation_state();
        misaligned.position = 1;
        let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &misaligned)
            .unwrap_err()
            .to_string();
        assert!(error.contains("MLA history length"), "{error}");
    }
}
