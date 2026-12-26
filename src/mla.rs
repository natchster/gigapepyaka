mod kernels;
mod metal;

use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use mlx_rs::{
    Array, Dtype, array,
    error::{Exception, Result},
    fast, nn, ops,
    ops::indexing::{IntoStrideBy, TryIndexOp, TryIndexUpdateOp, UpdateMode},
    transforms,
};

use crate::ops::{CompiledArrayGraph, GatedNorm, Linear, RMS_EPSILON, yarn_frequencies};

pub const GIGACHAT4_INDEX_TOPK: i32 = 2048;
const HISTORY_CAPACITY_STEP: i32 = 256;
const HISTORY_CAPACITY_THRESHOLD: i32 = 2048;
static MLA_PROFILE_CALL: AtomicU64 = AtomicU64::new(0);

/// Compiles the default dense MLA prefill attention kernels before the first prompt.
pub(crate) fn prewarm_dense_attention() {
    kernels::prewarm_dense_attention();
}

fn profile_mla_phase(call: Option<u64>, phase: &str, value: &Array, start: Instant) -> Result<()> {
    if let Some(call) = call {
        transforms::eval([value])?;
        eprintln!(
            "GIGA_MLA_DETAIL call={} phase={} seconds={:.6}",
            call,
            phase,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaConfig {
    pub hidden_size: i32,
    pub q_lora_rank: i32,
    pub kv_lora_rank: i32,
    pub num_heads: i32,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub index_num_heads: i32,
    pub index_head_dim: i32,
    pub index_rope_head_dim: i32,
    pub index_topk: i32,
}

impl MlaConfig {
    pub const fn gigachat4() -> Self {
        Self {
            hidden_size: 2560,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            num_heads: 32,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            index_num_heads: 64,
            index_head_dim: 128,
            index_rope_head_dim: 64,
            index_topk: GIGACHAT4_INDEX_TOPK,
        }
    }

    pub fn qk_head_dim(&self) -> i32 {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn attention_size(&self) -> i32 {
        self.num_heads * self.v_head_dim
    }

    fn validate(&self) -> Result<()> {
        let dimensions = [
            self.hidden_size,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.index_num_heads,
            self.index_head_dim,
            self.index_rope_head_dim,
            self.index_topk,
        ];
        if dimensions.contains(&0) || dimensions.iter().any(|&dimension| dimension < 0) {
            return Err(Exception::custom(
                "MLA dimensions and top-k must be positive",
            ));
        }
        if self.qk_rope_head_dim % 2 != 0 || self.index_rope_head_dim % 2 != 0 {
            return Err(Exception::custom("MLA rotary dimensions must be even"));
        }
        if self.index_rope_head_dim > self.index_head_dim {
            return Err(Exception::custom(
                "indexer rotary dimension cannot exceed its head dimension",
            ));
        }
        if self.qk_rope_head_dim > 64 || self.index_rope_head_dim > 64 {
            return Err(Exception::custom(
                "legacy YaRN frequencies support at most 64 rotary dimensions",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct IndexerWeights {
    pub wk: Linear,
    pub k_norm: Array,
    pub wq_b: Linear,
    pub weights_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct MlaWeights {
    pub q_a_proj: Linear,
    pub q_a_layernorm: GatedNorm,
    pub q_b_proj: Linear,
    pub kv_a_proj_with_mqa: Linear,
    pub kv_a_layernorm: GatedNorm,
    pub kv_b_proj: Linear,
    pub indexer: IndexerWeights,
    pub gate_proj: Linear,
    pub o_proj: Linear,
}

impl MlaWeights {
    pub fn validate(&self, config: &MlaConfig) -> Result<()> {
        config.validate()?;
        let h = config.hidden_size;
        let qr = config.q_lora_rank;
        let kvr = config.kv_lora_rank;
        let nh = config.num_heads;
        let nope = config.qk_nope_head_dim;
        let rope = config.qk_rope_head_dim;
        let v = config.v_head_dim;
        let ih = config.index_num_heads;
        let id = config.index_head_dim;

        validate_linear("q_a_proj", &self.q_a_proj, qr, h)?;
        validate_gated_norm("q_a_layernorm", &self.q_a_layernorm, qr)?;
        validate_linear("q_b_proj", &self.q_b_proj, nh * (nope + rope), qr)?;
        validate_linear(
            "kv_a_proj_with_mqa",
            &self.kv_a_proj_with_mqa,
            kvr + rope,
            h,
        )?;
        validate_gated_norm("kv_a_layernorm", &self.kv_a_layernorm, kvr)?;
        validate_linear("kv_b_proj", &self.kv_b_proj, nh * (nope + v), kvr)?;
        validate_linear("indexer.wk", &self.indexer.wk, id, h)?;
        validate_array("indexer.k_norm.weight", &self.indexer.k_norm, &[id])?;
        validate_linear("indexer.wq_b", &self.indexer.wq_b, ih * id, qr)?;
        validate_linear("indexer.weights_proj", &self.indexer.weights_proj, ih, h)?;
        validate_linear("gate_proj", &self.gate_proj, nh * v, h)?;
        validate_linear("o_proj", &self.o_proj, h, nh * v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMode {
    Dense,
    Sparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttentionBackend {
    Legacy,
    FastSdpa,
}

impl AttentionBackend {
    fn from_env() -> Self {
        if std::env::var("GIGA_MLA_SDPA").as_deref() == Ok("fast") {
            Self::FastSdpa
        } else {
            Self::Legacy
        }
    }
}

fn applerum_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MLA_GRAPH").as_deref() == Ok("applerum"))
}

fn batched_dsa_topk_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("GIGA_DSA_BATCH_TOPK").as_deref(),
            Ok("off" | "legacy")
        )
    })
}

fn history_capacity_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("late" | "off" | "0" | "false" | "legacy" | "2048")
    )
}

fn early_history_capacity_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        history_capacity_policy(std::env::var("GIGA_MLA_HISTORY_CAPACITY").ok().as_deref())
    })
}

fn mla_input_proj_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

fn mla_input_proj_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| mla_input_proj_policy(std::env::var("GIGA_MLA_INPUT_PROJ").ok().as_deref()))
}

/// Per-layer, per-sequence history with logical lengths independent of capacity.

#[derive(Debug, Clone)]
pub struct MlaState {
    pub keys: Array,
    pub values: Array,
    pub index_keys: Array,
    pub last_attention_mode: Option<AttentionMode>,
    pub last_selected_indices: Option<Array>,
    history_len: i32,
    capacity_enabled: bool,
    latent: Option<Array>,
    rope: Option<Array>,
}

impl MlaState {
    pub fn new(config: &MlaConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            keys: ops::zeros_dtype(
                &[0, config.num_heads, config.qk_head_dim()],
                Dtype::Bfloat16,
            )?,
            values: ops::zeros_dtype(&[0, config.num_heads, config.v_head_dim], Dtype::Bfloat16)?,
            index_keys: ops::zeros_dtype(&[0, config.index_head_dim], Dtype::Bfloat16)?,
            last_attention_mode: None,
            last_selected_indices: None,
            history_len: 0,
            capacity_enabled: false,
            latent: None,
            rope: None,
        })
    }

    pub fn len(&self) -> i32 {
        self.history_len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn next_position(&self) -> i32 {
        self.len()
    }

    fn append_history(&mut self, keys: Array, values: Array, index_keys: Array) -> Result<()> {
        let previous_len = self.len();
        let appended = keys.shape()[0];
        let new_len = previous_len + appended;
        if !self.capacity_enabled
            && (early_history_capacity_enabled() || new_len >= HISTORY_CAPACITY_THRESHOLD)
        {
            self.capacity_enabled = true;
            let capacity = (new_len + HISTORY_CAPACITY_STEP - 1) / HISTORY_CAPACITY_STEP
                * HISTORY_CAPACITY_STEP;
            if previous_len == 0 {
                self.keys = pad_history(&keys, capacity)?;
                self.values = pad_history(&values, capacity)?;
                self.index_keys = pad_history(&index_keys, capacity)?;
                self.history_len = new_len;
                return Ok(());
            }
            self.keys = pad_history(&self.keys, capacity)?;
            self.values = pad_history(&self.values, capacity)?;
            self.index_keys = pad_history(&self.index_keys, capacity)?;
        }
        if self.capacity_enabled {
            let capacity = (new_len + HISTORY_CAPACITY_STEP - 1) / HISTORY_CAPACITY_STEP
                * HISTORY_CAPACITY_STEP;
            if self.keys.shape()[0] < capacity {
                self.keys = pad_history(&self.keys, capacity)?;
                self.values = pad_history(&self.values, capacity)?;
                self.index_keys = pad_history(&self.index_keys, capacity)?;
            }
            self.keys = self
                .keys
                .try_index_update((previous_len..new_len, ..), &keys, UpdateMode::Replace)
                .map_err(|error| Exception::custom(error.to_string()))?;
            self.values = self
                .values
                .try_index_update((previous_len..new_len, ..), &values, UpdateMode::Replace)
                .map_err(|error| Exception::custom(error.to_string()))?;
            self.index_keys = self
                .index_keys
                .try_index_update(
                    (previous_len..new_len, ..),
                    &index_keys,
                    UpdateMode::Replace,
                )
                .map_err(|error| Exception::custom(error.to_string()))?;
        } else {
            self.keys = ops::concatenate(&[&self.keys, &keys], 0)?;
            self.values = ops::concatenate(&[&self.values, &values], 0)?;
            self.index_keys = ops::concatenate(&[&self.index_keys, &index_keys], 0)?;
        }
        self.history_len = new_len;
        Ok(())
    }

    fn history(&self) -> Result<(Array, Array, Array)> {
        if self.capacity_enabled {
            let len = self.len();
            Ok((
                self.keys.try_index(0..len)?,
                self.values.try_index(0..len)?,
                self.index_keys.try_index(0..len)?,
            ))
        } else {
            Ok((
                self.keys.clone(),
                self.values.clone(),
                self.index_keys.clone(),
            ))
        }
    }

    fn append_latent_history(&mut self, latent: Array, rope: Array) -> Result<()> {
        let appended = latent.shape()[0];
        if rope.shape()[0] != appended || appended > self.len() {
            return Err(Exception::custom(
                "latent history append does not match the logical attention history",
            ));
        }
        let previous_len = self.len() - appended;
        let new_len = self.len();
        let capacity =
            (new_len + HISTORY_CAPACITY_STEP - 1) / HISTORY_CAPACITY_STEP * HISTORY_CAPACITY_STEP;
        let append = |current: Option<Array>, value: Array| -> Result<Array> {
            let Some(current) = current else {
                if previous_len == 0 {
                    return Ok(value);
                }
                return Err(Exception::custom(
                    "latent history is missing a nonzero prefix",
                ));
            };
            if current.shape()[0] < previous_len {
                return Err(Exception::custom(
                    "latent history is shorter than its logical prefix",
                ));
            }
            let current = if current.shape()[0] < new_len {
                pad_history(&current, capacity)?
            } else {
                current
            };
            current
                .try_index_update(previous_len..new_len, &value, UpdateMode::Replace)
                .map_err(|error| Exception::custom(error.to_string()))
        };
        let latent = append(self.latent.take(), latent)?;
        let rope = append(self.rope.take(), rope)?;
        self.latent = Some(latent);
        self.rope = Some(rope);
        Ok(())
    }

    fn latent_history(&self) -> Result<(Array, Array)> {
        let Some(latent) = &self.latent else {
            return Err(Exception::custom("absorbed MLA latent history is empty"));
        };
        let rope = self.rope.as_ref().expect("latent RoPE history");
        let len = self.len();
        Ok((latent.try_index(0..len)?, rope.try_index(0..len)?))
    }

    fn validate(&self, config: &MlaConfig) -> Result<()> {
        let capacity = self.keys.shape()[0];
        if self.len() > capacity
            || self.values.shape()[0] != capacity
            || self.index_keys.shape()[0] != capacity
            || (!self.capacity_enabled && self.len() != capacity)
        {
            return Err(Exception::custom(
                "MLA history length and capacity do not match",
            ));
        }
        validate_array(
            "state.keys",
            &self.keys,
            &[capacity, config.num_heads, config.qk_head_dim()],
        )?;
        validate_array(
            "state.values",
            &self.values,
            &[capacity, config.num_heads, config.v_head_dim],
        )?;
        validate_array(
            "state.index_keys",
            &self.index_keys,
            &[capacity, config.index_head_dim],
        )?;
        if applerum_prefill_enabled() && !self.is_empty() {
            let (latent, rope) = self.latent_history()?;
            validate_array("state.latent", &latent, &[self.len(), config.kv_lora_rank])?;
            validate_array("state.rope", &rope, &[self.len(), config.qk_rope_head_dim])?;
        }
        Ok(())
    }
}

fn pad_history(array: &Array, capacity: i32) -> Result<Array> {
    let missing = capacity - array.shape()[0];
    if missing == 0 {
        return array.contiguous();
    }
    let mut shape = array.shape().to_vec();
    shape[0] = missing;
    let padding = ops::zeros_dtype(&shape, array.dtype())?;
    ops::concatenate(&[array, &padding], 0)
}

#[derive(Debug, Clone)]
struct SplitKvProjection {
    embed_q: Array,
    unembed_out: Array,
}

impl SplitKvProjection {
    fn new(linear: &Linear, config: &MlaConfig) -> Result<Self> {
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
        let weight = weight.reshape(&[
            config.num_heads,
            config.qk_nope_head_dim + config.v_head_dim,
            config.kv_lora_rank,
        ])?;
        let embed_q = weight
            .try_index((.., 0..config.qk_nope_head_dim, ..))?
            .swap_axes(-1, -2)?
            .contiguous()?;
        let unembed_out = weight
            .try_index((.., config.qk_nope_head_dim.., ..))?
            .contiguous()?;
        transforms::eval([&embed_q, &unembed_out])?;
        Ok(Self {
            embed_q,
            unembed_out,
        })
    }

    fn forward(&self, latent: &Array, tokens: i32) -> Result<(Array, Array)> {
        let latent = latent.reshape(&[1, 1, tokens, -1])?;
        let k = latent
            .matmul(&self.embed_q)?
            .try_index(0)?
            .swap_axes(0, 1)?;
        let v = latent
            .matmul(&self.unembed_out.swap_axes(-1, -2)?)?
            .try_index(0)?
            .swap_axes(0, 1)?;
        Ok((k, v))
    }

    fn embed_query(&self, q_nope: &Array) -> Result<Array> {
        q_nope
            .expand_dims(1)?
            .matmul(self.embed_q.swap_axes(-1, -2)?)?
            .reshape(&[self.embed_q.shape()[0], self.embed_q.shape()[1]])
    }

    fn unembed_output(&self, attended: &Array) -> Result<Array> {
        attended
            .expand_dims(1)?
            .matmul(self.unembed_out.swap_axes(-1, -2)?)?
            .reshape(&[self.unembed_out.shape()[0], self.unembed_out.shape()[1]])
    }
}

#[derive(Debug, Clone)]
pub struct Mla {
    pub config: MlaConfig,
    pub weights: MlaWeights,
    frequencies: Array,
    attention_backend: AttentionBackend,
    split_kv_prefill: Option<SplitKvProjection>,
    packed_input_projection: Option<Linear>,
}

impl Mla {
    pub fn new(config: MlaConfig, mut weights: MlaWeights) -> Result<Self> {
        weights.validate(&config)?;
        let packed_input_projection = if mla_input_proj_enabled() {
            let projections = [
                &weights.q_a_proj,
                &weights.kv_a_proj_with_mqa,
                &weights.indexer.wk,
                &weights.gate_proj,
            ];
            if let Some((packed, [q_a_proj, kv_a_proj_with_mqa, wk, gate_proj])) =
                crate::ops::pack_dense_qmv_affine(projections)?
            {
                weights.q_a_proj = q_a_proj;
                weights.kv_a_proj_with_mqa = kv_a_proj_with_mqa;
                weights.indexer.wk = wk;
                weights.gate_proj = gate_proj;
                Some(packed)
            } else {
                None
            }
        } else {
            None
        };
        let split_kv_prefill = if applerum_prefill_enabled()
            || std::env::var("GIGA_MLA_KV_B").as_deref() == Ok("bf16")
        {
            Some(SplitKvProjection::new(&weights.kv_b_proj, &config)?)
        } else {
            None
        };
        Ok(Self {
            config,
            weights,
            frequencies: yarn_frequencies()?,
            attention_backend: AttentionBackend::from_env(),
            split_kv_prefill,
            packed_input_projection,
        })
    }

    pub(crate) fn rotary_cache(&self, position: i32) -> Result<RotaryCache> {
        RotaryCache::new(position, &self.frequencies)
    }

    fn project_decode_inputs(&self, x: &Array) -> Result<(Array, Array, Array, Array)> {
        if let Some(packed) = &self.packed_input_projection {
            let combined = packed.forward(x)?;
            let q_a_outputs = self.config.q_lora_rank;
            let kv_a_outputs = self.config.kv_lora_rank + self.config.qk_rope_head_dim;
            let cuts = [
                q_a_outputs,
                q_a_outputs + kv_a_outputs,
                q_a_outputs + kv_a_outputs + self.config.index_head_dim,
            ];
            let parts: [Array; 4] =
                combined
                    .split_at_indices(&cuts, -1)?
                    .try_into()
                    .map_err(|_| {
                        Exception::custom("packed MLA projection split must return four outputs")
                    })?;
            let [q_a, kv_a, index_key, gate_logits] = parts;
            return Ok((q_a, kv_a, index_key, gate_logits));
        }
        Ok((
            self.weights.q_a_proj.forward(x)?,
            self.weights.kv_a_proj_with_mqa.forward(x)?,
            self.weights.indexer.wk.forward(x)?,
            self.weights.gate_proj.forward(x)?,
        ))
    }

    /// Decodes one already-normalized token hidden state and advances `state`.
    pub fn decode_token(&self, x: &Array, state: &mut MlaState) -> Result<Array> {
        self.decode_token_with_rotary(x, state, None)
    }

    pub(crate) fn decode_token_with_rotary(
        &self,
        x: &Array,
        state: &mut MlaState,
        rotary_cache: Option<&RotaryCache>,
    ) -> Result<Array> {
        validate_array("x", x, &[self.config.hidden_size])?;
        state.validate(&self.config)?;
        let profile_call = std::env::var_os("GIGA_PROFILE_MLA")
            .map(|_| MLA_PROFILE_CALL.fetch_add(1, Ordering::Relaxed))
            .filter(|call| {
                static SKIP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let skip = *SKIP.get_or_init(|| {
                    std::env::var("GIGA_PROFILE_MLA_SKIP")
                        .ok()
                        .and_then(|value| value.parse().ok())
                        .unwrap_or(0)
                });
                *call >= skip
            });
        let position = state.next_position();

        let (q_a, kv_a, index_key_projection, gate_logits) = self.project_decode_inputs(x)?;
        let latent = self.weights.q_a_layernorm.forward(&q_a)?.multiply(
            array!(rank_scale(self.config.hidden_size, self.config.q_lora_rank,))
                .as_dtype(Dtype::Bfloat16)?,
        )?;
        let q = self
            .weights
            .q_b_proj
            .forward(&latent)?
            .reshape(&[self.config.num_heads, self.config.qk_head_dim()])?;
        let q_nope = q.try_index((.., 0..self.config.qk_nope_head_dim))?;
        let q_rope = q.try_index((.., self.config.qk_nope_head_dim..))?;
        let q_rope = match rotary_cache {
            Some(cache) => rotary_with_cache(&q_rope, cache, true)?,
            None => self.rotary(&q_rope, position, true)?,
        };
        let q = ops::concatenate(&[&q_nope, &q_rope], -1)?;

        let kv = kv_a;
        let kv_latent = kv.try_index(0..self.config.kv_lora_rank)?;
        let k_rope = kv.try_index(self.config.kv_lora_rank..)?;
        let kv_latent = self.weights.kv_a_layernorm.forward(&kv_latent)?.multiply(
            array!(rank_scale(
                self.config.hidden_size,
                self.config.kv_lora_rank,
            ))
            .as_dtype(Dtype::Bfloat16)?,
        )?;
        let kv = self.weights.kv_b_proj.forward(&kv_latent)?.reshape(&[
            self.config.num_heads,
            self.config.qk_nope_head_dim + self.config.v_head_dim,
        ])?;
        let k_nope = kv.try_index((.., 0..self.config.qk_nope_head_dim))?;
        let v = kv.try_index((.., self.config.qk_nope_head_dim..))?;
        let k_rope_shared = match rotary_cache {
            Some(cache) => rotary_with_cache(&k_rope, cache, true)?,
            None => self.rotary(&k_rope, position, true)?,
        };
        let k_rope = k_rope_shared.reshape(&[1, self.config.qk_rope_head_dim])?;
        let k_rope = ops::broadcast_to(
            k_rope,
            &[self.config.num_heads, self.config.qk_rope_head_dim],
        )?;
        let k = ops::concatenate(&[&k_nope, &k_rope], -1)?;

        let index_key = fast::rms_norm(
            index_key_projection,
            Some(&self.weights.indexer.k_norm),
            RMS_EPSILON,
        )?;
        let index_key = match rotary_cache {
            Some(cache) => self.rotary_prefix_cached(&index_key, position, cache)?,
            None => self.rotary_prefix(&index_key, position)?,
        };

        state.append_history(
            k.expand_dims(0)?,
            v.expand_dims(0)?,
            index_key.expand_dims(0)?,
        )?;
        if applerum_prefill_enabled() {
            state
                .append_latent_history(kv_latent.expand_dims(0)?, k_rope_shared.expand_dims(0)?)?;
        }
        let history_len = state.len();
        let (keys, values, index_keys) = state.history()?;

        let (attended, mode, selected_indices) = if applerum_prefill_enabled() {
            let selection_start = Instant::now();
            let selected_indices = if history_len > self.config.index_topk {
                Some(self.sparse_indices(
                    x,
                    &latent,
                    &index_keys,
                    position,
                    profile_call,
                    rotary_cache,
                )?)
            } else {
                None
            };
            if let Some(selected) = &selected_indices {
                profile_mla_phase(profile_call, "dsa", selected, selection_start)?;
            }
            let attention_start = Instant::now();
            let attended =
                self.absorbed_decode_attention(&q_nope, &q_rope, state, selected_indices.as_ref())?;
            profile_mla_phase(profile_call, "absorbed", &attended, attention_start)?;
            let mode = if selected_indices.is_some() {
                AttentionMode::Sparse
            } else {
                AttentionMode::Dense
            };
            (attended, mode, selected_indices)
        } else {
            let (selected_keys, selected_values, mode, selected_indices) =
                if history_len > self.config.index_topk {
                    let (selected_keys, selected_values, selected_indices) =
                        self.sparse_history(x, &latent, &keys, &values, &index_keys, position)?;
                    (
                        selected_keys,
                        selected_values,
                        AttentionMode::Sparse,
                        Some(selected_indices),
                    )
                } else {
                    (keys.clone(), values.clone(), AttentionMode::Dense, None)
                };
            let attended = attention_with_backend(
                &selected_keys,
                &selected_values,
                &q,
                attention_scale(self.config.num_heads, self.config.qk_head_dim()),
                self.attention_backend,
            )?;
            (attended, mode, selected_indices)
        };
        let output_start = Instant::now();
        let output = self.gated_output_from_logits(&gate_logits, &attended)?;
        profile_mla_phase(profile_call, "gated_output", &output, output_start)?;

        state.last_attention_mode = Some(mode);
        state.last_selected_indices = selected_indices;
        Ok(output)
    }

    fn absorbed_decode_attention(
        &self,
        q_nope: &Array,
        q_rope: &Array,
        state: &MlaState,
        selected_indices: Option<&Array>,
    ) -> Result<Array> {
        let split = self
            .split_kv_prefill
            .as_ref()
            .ok_or_else(|| Exception::custom("absorbed MLA requires split KV projections"))?;
        let (latent, rope) = state.latent_history()?;
        let (latent, rope) = if let Some(indices) = selected_indices {
            (latent.take_axis(indices, 0)?, rope.take_axis(indices, 0)?)
        } else {
            (latent, rope)
        };
        let query = split.embed_query(q_nope)?;
        let scale = attention_scale(self.config.num_heads, self.config.qk_head_dim());
        let attended = absorbed_attention(&query, q_rope, &latent, &rope, scale)?;
        split.unembed_output(&attended)?.reshape(&[-1])
    }

    /// Prefills a contiguous token chunk and returns one output per input row.
    pub fn prefill_chunk(&self, x: &Array, state: &mut MlaState) -> Result<Array> {
        if x.ndim() != 2 || x.shape()[1] != self.config.hidden_size {
            return Err(Exception::custom(format!(
                "x must have shape [tokens, {}], got {:?}",
                self.config.hidden_size,
                x.shape()
            )));
        }
        state.validate(&self.config)?;
        let tokens = x.shape()[0];
        if tokens == 0 {
            return ops::zeros_dtype(&[0, self.config.hidden_size], Dtype::Bfloat16);
        }
        let position = state.next_position();
        let heads = self.config.num_heads;
        let nope = self.config.qk_nope_head_dim;
        let rope = self.config.qk_rope_head_dim;

        let latent = self
            .weights
            .q_a_layernorm
            .forward(&self.weights.q_a_proj.forward(x)?)?
            .multiply(
                array!(rank_scale(self.config.hidden_size, self.config.q_lora_rank,))
                    .as_dtype(Dtype::Bfloat16)?,
            )?;
        let q = self.weights.q_b_proj.forward(&latent)?.reshape(&[
            tokens,
            heads,
            self.config.qk_head_dim(),
        ])?;
        let q_nope = q.try_index((.., .., 0..nope))?;
        let q_rope = q.try_index((.., .., nope..))?;
        let q_rope = self.rotary_chunk(&q_rope, position, true)?;
        let q = ops::concatenate(&[&q_nope, &q_rope], -1)?;

        let kv = self.weights.kv_a_proj_with_mqa.forward(x)?;
        let kv_latent = kv.try_index((.., 0..self.config.kv_lora_rank))?;
        let k_rope = kv.try_index((.., self.config.kv_lora_rank..))?;
        let kv_latent = self.weights.kv_a_layernorm.forward(&kv_latent)?.multiply(
            array!(rank_scale(
                self.config.hidden_size,
                self.config.kv_lora_rank,
            ))
            .as_dtype(Dtype::Bfloat16)?,
        )?;
        let (k_nope, v) = if let Some(split) = &self.split_kv_prefill {
            split.forward(&kv_latent, tokens)?
        } else {
            let kv = self.weights.kv_b_proj.forward(&kv_latent)?.reshape(&[
                tokens,
                heads,
                nope + self.config.v_head_dim,
            ])?;
            (
                kv.try_index((.., .., 0..nope))?,
                kv.try_index((.., .., nope..))?,
            )
        };
        let k_rope_shared = self.rotary_chunk(&k_rope, position, true)?;
        let k_rope = k_rope_shared.reshape(&[tokens, 1, rope])?;
        let k_rope = ops::broadcast_to(k_rope, &[tokens, heads, rope])?;
        let k = ops::concatenate(&[&k_nope, &k_rope], -1)?;

        let index_key = fast::rms_norm(
            self.weights.indexer.wk.forward(x)?,
            Some(&self.weights.indexer.k_norm),
            RMS_EPSILON,
        )?;
        let index_key = self.rotary_prefix_chunk(&index_key, position)?;

        state.append_history(k, v, index_key)?;
        if applerum_prefill_enabled() {
            state.append_latent_history(kv_latent, k_rope_shared)?;
        }
        let history_len = state.len();
        let (keys, values, index_keys) = state.history()?;

        let dense_tokens = tokens.min((self.config.index_topk - position).max(0));
        let sparse_index = if dense_tokens < tokens {
            let sparse_tokens = tokens - dense_tokens;
            let query = self
                .weights
                .indexer
                .wq_b
                .forward(&latent.try_index(dense_tokens..)?)?;
            let query = query.reshape(&[
                sparse_tokens,
                self.config.index_num_heads,
                self.config.index_head_dim,
            ])?;
            let query = self.rotary_prefix_chunk(&query, position + dense_tokens)?;
            let weights = self
                .weights
                .indexer
                .weights_proj
                .forward(&x.try_index(dense_tokens..)?)?;
            let weights = if applerum_prefill_enabled() {
                weights
                    .multiply(array!(0.125).as_dtype(Dtype::Bfloat16)?)?
                    .as_dtype(Dtype::Float32)?
            } else {
                weights.as_dtype(Dtype::Float32)?
            };
            Some((query, weights))
        } else {
            None
        };
        let scale = attention_scale(heads, self.config.qk_head_dim());
        let dense = if dense_tokens > 0 {
            let output = if applerum_prefill_enabled() {
                let mask = ops::tril(
                    ops::ones_dtype(&[dense_tokens, history_len], Dtype::Bool)?,
                    position,
                )?;
                applerum_attention(&keys, &values, &q.try_index(0..dense_tokens)?, &mask, scale)?
            } else {
                causal_attention_with_backend(
                    &keys,
                    &values,
                    &q.try_index(0..dense_tokens)?,
                    position,
                    scale,
                    self.attention_backend,
                )?
            };
            Some(output.reshape(&[dense_tokens, self.config.attention_size()])?)
        } else {
            None
        };
        let (attended, last_mode, last_selected) = if dense_tokens == tokens {
            (
                dense.expect("dense attention output for fully dense tokens"),
                AttentionMode::Dense,
                None,
            )
        } else if dense_tokens < tokens && applerum_prefill_enabled() {
            let sparse_tokens = tokens - dense_tokens;
            let mut blocks = Vec::new();
            if let Some(dense) = dense {
                blocks.push(dense);
            }
            let mut last_selected = None;
            for block_start in (0..sparse_tokens).step_by(256) {
                let block_stop = (block_start + 256).min(sparse_tokens);
                let (index_query, index_weights) = sparse_index.as_ref().unwrap();
                if batched_dsa_topk_enabled() {
                    let (mask, last) = batched_sparse_mask(
                        &index_keys,
                        index_query,
                        index_weights,
                        dense_tokens,
                        block_start,
                        block_stop,
                        position,
                        history_len,
                        self.config.index_topk,
                        1.0 / (self.config.index_head_dim as f32).sqrt(),
                    )?;
                    let queries =
                        q.try_index((dense_tokens + block_start)..(dense_tokens + block_stop))?;
                    blocks.push(applerum_attention(&keys, &values, &queries, &mask, scale)?);
                    last_selected = Some(last);
                    continue;
                }
                let mut masks = Vec::with_capacity((block_stop - block_start) as usize);
                for sparse_token in block_start..block_stop {
                    let token = dense_tokens + sparse_token;
                    let inclusive_history = position + token + 1;
                    let prefix_index_keys = index_keys.try_index(0..inclusive_history)?;
                    let selected = sparse_indices_from_index_scaled(
                        &prefix_index_keys,
                        &index_query.try_index(sparse_token)?,
                        &index_weights.try_index(sparse_token)?,
                        self.config.index_topk,
                        1.0 / (self.config.index_head_dim as f32).sqrt(),
                    )?;
                    let mask = ops::zeros_dtype(&[history_len], Dtype::Bool)?;
                    masks.push(mask.put_along_axis(&selected, array!(true), 0)?);
                    last_selected = Some(selected);
                }
                let mask = ops::stack(&masks, 0)?;
                let queries =
                    q.try_index((dense_tokens + block_start)..(dense_tokens + block_stop))?;
                blocks.push(applerum_attention(&keys, &values, &queries, &mask, scale)?);
            }
            (
                ops::concatenate(&blocks, 0)?,
                AttentionMode::Sparse,
                last_selected,
            )
        } else {
            let mut attended = Vec::with_capacity(tokens as usize);
            let mut last_mode = AttentionMode::Dense;
            let mut last_selected = None;
            for token in 0..tokens {
                let inclusive_history = position + token + 1;
                if inclusive_history > self.config.index_topk {
                    let prefix_keys = keys.try_index(0..inclusive_history)?;
                    let prefix_values = values.try_index(0..inclusive_history)?;
                    let prefix_index_keys = index_keys.try_index(0..inclusive_history)?;
                    let sparse_token = token - dense_tokens;
                    let (index_query, index_weights) = sparse_index.as_ref().unwrap();
                    let (selected_keys, selected_values, selected_indices) =
                        sparse_history_from_index(
                            &prefix_keys,
                            &prefix_values,
                            &prefix_index_keys,
                            &index_query.try_index(sparse_token)?,
                            &index_weights.try_index(sparse_token)?,
                            self.config.index_topk,
                        )?;
                    attended.push(prefill_attention_with_backend(
                        &selected_keys,
                        &selected_values,
                        &q.try_index(token)?,
                        scale,
                        self.attention_backend,
                    )?);
                    last_mode = AttentionMode::Sparse;
                    last_selected = Some(selected_indices);
                } else {
                    attended.push(dense.as_ref().unwrap().try_index(token)?);
                    last_mode = AttentionMode::Dense;
                    last_selected = None;
                }
            }
            (ops::stack(&attended, 0)?, last_mode, last_selected)
        };
        let output = self.gated_output(x, &attended)?;

        debug_assert_eq!(history_len, position + tokens);
        state.last_attention_mode = Some(last_mode);
        state.last_selected_indices = last_selected;
        Ok(output)
    }

    fn rotary(&self, x: &Array, position: i32, interleaved: bool) -> Result<Array> {
        rotary(x, &self.frequencies, position, interleaved)
    }

    fn rotary_prefix(&self, x: &Array, position: i32) -> Result<Array> {
        let shape = x.shape().to_vec();
        let width = *shape
            .last()
            .ok_or_else(|| Exception::custom("rotary input must have a feature axis"))?;
        let matrix = x.reshape(&[-1, width])?;
        let prefix = matrix.try_index((.., 0..self.config.index_rope_head_dim))?;
        let rotated = self.rotary(&prefix, position, false)?;
        let suffix = matrix.try_index((.., self.config.index_rope_head_dim..))?;
        ops::concatenate(&[&rotated, &suffix], -1)?.reshape(&shape)
    }

    fn rotary_prefix_cached(
        &self,
        x: &Array,
        _position: i32,
        cache: &RotaryCache,
    ) -> Result<Array> {
        let shape = x.shape().to_vec();
        let matrix = x.reshape(&[-1, self.config.index_head_dim])?;
        let prefix = matrix.try_index((.., 0..self.config.index_rope_head_dim))?;
        let rotated = rotary_with_cache(&prefix, cache, false)?;
        let suffix = matrix.try_index((.., self.config.index_rope_head_dim..))?;
        ops::concatenate(&[&rotated, &suffix], -1)?.reshape(&shape)
    }

    fn rotary_chunk(&self, x: &Array, position: i32, interleaved: bool) -> Result<Array> {
        let shape = x.shape().to_vec();
        let width = *shape
            .last()
            .ok_or_else(|| Exception::custom("rotary input must have a feature axis"))?;
        if width == 0 || width % 2 != 0 {
            return Err(Exception::custom(
                "rotary feature width must be positive and even",
            ));
        }
        if self.frequencies.shape() != [32] {
            return Err(Exception::custom("expected the 32 legacy YaRN frequencies"));
        }
        let tokens = shape[0];
        let half = width / 2;
        let matrix = x.reshape(&[-1, width])?;
        let rows = matrix.shape()[0];
        let rows_per_token = rows / tokens;
        let positions = ops::arange::<_, f32>(None, tokens, None)?
            .add(array!(position as f32))?
            .reshape(&[tokens, 1])?;
        let positions =
            ops::broadcast_to(positions, &[tokens, rows_per_token])?.reshape(&[rows, 1])?;
        let (first, second) = if interleaved {
            (
                matrix.try_index((.., (0..width).stride_by(2)))?,
                matrix.try_index((.., (1..width).stride_by(2)))?,
            )
        } else {
            (
                matrix.try_index((.., 0..half))?,
                matrix.try_index((.., half..))?,
            )
        };
        let frequencies = self.frequencies.try_index(0..half)?.reshape(&[1, half])?;
        let angle = positions.multiply(frequencies)?;
        let cosine = ops::cos(&angle)?.as_dtype(Dtype::Bfloat16)?;
        let sine = ops::sin(angle)?.as_dtype(Dtype::Bfloat16)?;
        let rotated_first = first.multiply(&cosine)?.subtract(second.multiply(&sine)?)?;
        let rotated_second = second.multiply(cosine)?.add(first.multiply(sine)?)?;
        ops::concatenate(&[&rotated_first, &rotated_second], -1)?.reshape(&shape)
    }

    fn rotary_prefix_chunk(&self, x: &Array, position: i32) -> Result<Array> {
        let shape = x.shape().to_vec();
        let width = *shape
            .last()
            .ok_or_else(|| Exception::custom("rotary input must have a feature axis"))?;
        if width == 0 {
            return Err(Exception::custom("rotary input must have a feature axis"));
        }
        let (prefix, suffix) = match x.ndim() {
            2 => (
                x.try_index((.., 0..self.config.index_rope_head_dim))?,
                x.try_index((.., self.config.index_rope_head_dim..))?,
            ),
            3 => (
                x.try_index((.., .., 0..self.config.index_rope_head_dim))?,
                x.try_index((.., .., self.config.index_rope_head_dim..))?,
            ),
            _ => {
                return Err(Exception::custom(
                    "rotary input must have two or three axes",
                ));
            }
        };
        let rotated = self.rotary_chunk(&prefix, position, false)?;
        ops::concatenate(&[&rotated, &suffix], -1)?.reshape(&shape)
    }

    fn sparse_indices(
        &self,
        x: &Array,
        latent: &Array,
        index_keys: &Array,
        position: i32,
        profile_call: Option<u64>,
        rotary_cache: Option<&RotaryCache>,
    ) -> Result<Array> {
        let query_start = Instant::now();
        let index_query = self
            .weights
            .indexer
            .wq_b
            .forward(latent)?
            .reshape(&[self.config.index_num_heads, self.config.index_head_dim])?;
        let index_query = match rotary_cache {
            Some(cache) => self.rotary_prefix_cached(&index_query, position, cache)?,
            None => self.rotary_prefix(&index_query, position)?,
        };
        profile_mla_phase(profile_call, "dsa_query", &index_query, query_start)?;

        let weights_start = Instant::now();
        let index_weights = self.weights.indexer.weights_proj.forward(x)?;
        let index_weights = if applerum_prefill_enabled() {
            index_weights
                .multiply(array!(0.125).as_dtype(Dtype::Bfloat16)?)?
                .as_dtype(Dtype::Float32)?
        } else {
            index_weights.as_dtype(Dtype::Float32)?
        };
        profile_mla_phase(profile_call, "dsa_weights", &index_weights, weights_start)?;

        let qk_start = Instant::now();
        let relevance = index_keys.matmul(index_query.t())?;
        profile_mla_phase(profile_call, "dsa_qk", &relevance, qk_start)?;

        let relu_start = Instant::now();
        let relevance = ops::maximum(relevance, array!(0.0).as_dtype(Dtype::Bfloat16)?)?
            .as_dtype(Dtype::Float32)?;
        profile_mla_phase(profile_call, "dsa_relu", &relevance, relu_start)?;

        let reduce_start = Instant::now();
        let relevance = relevance
            .matmul(&index_weights)?
            .multiply(array!(1.0 / (self.config.index_head_dim as f32).sqrt()))?;
        profile_mla_phase(profile_call, "dsa_head_reduce", &relevance, reduce_start)?;

        let selection_start = Instant::now();
        let selected = select_dsa_indices(&relevance, self.config.index_topk)?;
        profile_mla_phase(profile_call, "dsa_top_k", &selected, selection_start)?;
        Ok(selected)
    }

    fn sparse_history(
        &self,
        x: &Array,
        latent: &Array,
        keys: &Array,
        values: &Array,
        index_keys: &Array,
        position: i32,
    ) -> Result<(Array, Array, Array)> {
        let index_query = self
            .weights
            .indexer
            .wq_b
            .forward(latent)?
            .reshape(&[self.config.index_num_heads, self.config.index_head_dim])?;
        let index_query = self.rotary_prefix(&index_query, position)?;
        let index_weights = self
            .weights
            .indexer
            .weights_proj
            .forward(x)?
            .as_dtype(Dtype::Float32)?;
        sparse_history_from_index(
            keys,
            values,
            index_keys,
            &index_query,
            &index_weights,
            self.config.index_topk,
        )
    }

    fn gated_output(&self, x: &Array, attended: &Array) -> Result<Array> {
        self.gated_output_from_logits(&self.weights.gate_proj.forward(x)?, attended)
    }

    fn gated_output_from_logits(&self, gate_logits: &Array, attended: &Array) -> Result<Array> {
        let gate = nn::sigmoid(gate_logits.as_dtype(Dtype::Float32)?)?;
        let gated = attended.multiply(gate)?.as_dtype(Dtype::Bfloat16)?;
        self.weights.o_proj.forward(&gated)
    }
}

fn sparse_history_from_index(
    keys: &Array,
    values: &Array,
    index_keys: &Array,
    index_query: &Array,
    index_weights: &Array,
    top_k: i32,
) -> Result<(Array, Array, Array)> {
    let selected = sparse_indices_from_index(index_keys, index_query, index_weights, top_k)?;
    Ok((
        keys.take_axis(&selected, 0)?,
        values.take_axis(&selected, 0)?,
        selected,
    ))
}

fn sparse_indices_from_index(
    index_keys: &Array,
    index_query: &Array,
    index_weights: &Array,
    top_k: i32,
) -> Result<Array> {
    sparse_indices_from_index_scaled(index_keys, index_query, index_weights, top_k, 1.0)
}

fn sparse_relevance_from_index_scaled(
    index_keys: &Array,
    index_query: &Array,
    index_weights: &Array,
    scale: f32,
) -> Result<Array> {
    let relevance = index_keys.matmul(index_query.t())?;
    let relevance = ops::maximum(relevance, array!(0.0).as_dtype(Dtype::Bfloat16)?)?
        .as_dtype(Dtype::Float32)?;
    relevance.matmul(index_weights)?.multiply(array!(scale))
}

fn sparse_indices_from_index_scaled(
    index_keys: &Array,
    index_query: &Array,
    index_weights: &Array,
    top_k: i32,
    scale: f32,
) -> Result<Array> {
    let relevance =
        sparse_relevance_from_index_scaled(index_keys, index_query, index_weights, scale)?;
    select_dsa_indices(&relevance, top_k)
}

#[allow(clippy::too_many_arguments)]
fn batched_sparse_mask(
    index_keys: &Array,
    index_query: &Array,
    index_weights: &Array,
    dense_tokens: i32,
    block_start: i32,
    block_stop: i32,
    position: i32,
    history_len: i32,
    top_k: i32,
    score_scale: f32,
) -> Result<(Array, Array)> {
    let rows = block_stop - block_start;
    let mut scores = Vec::with_capacity(rows as usize);
    for sparse_token in block_start..block_stop {
        let token = dense_tokens + sparse_token;
        let inclusive_history = position + token + 1;
        let prefix = index_keys.try_index(0..inclusive_history)?;
        let score = sparse_relevance_from_index_scaled(
            &prefix,
            &index_query.try_index(sparse_token)?,
            &index_weights.try_index(sparse_token)?,
            score_scale,
        )?;
        let missing = history_len - inclusive_history;
        let score = if missing > 0 {
            let padding = ops::broadcast_to(array!(f32::NEG_INFINITY), &[missing])?;
            ops::concatenate(&[&score, &padding], 0)?
        } else {
            score
        };
        scores.push(score);
    }
    let scores = ops::stack(&scores, 0)?;
    let selected = ops::argpartition_axis(-scores, top_k - 1, 1)?.try_index((.., ..top_k))?;
    let mask = ops::zeros_dtype(&[rows, history_len], Dtype::Bool)?.put_along_axis(
        &selected,
        array!(true),
        1,
    )?;
    let last = selected.try_index(rows - 1)?.reshape(&[top_k])?;
    Ok((mask, last))
}

#[derive(Debug, Clone)]
pub(crate) struct RotaryCache {
    cosine: Array,
    sine: Array,
}

impl RotaryCache {
    pub(crate) fn new(position: i32, frequencies: &Array) -> Result<Self> {
        let angle = frequencies.multiply(array!(position as f32))?;
        Ok(Self {
            cosine: ops::cos(&angle)?.as_dtype(Dtype::Bfloat16)?,
            sine: ops::sin(&angle)?.as_dtype(Dtype::Bfloat16)?,
        })
    }
}

fn rotary_with_cache(x: &Array, cache: &RotaryCache, interleaved: bool) -> Result<Array> {
    let shape = x.shape().to_vec();
    let width = *shape
        .last()
        .ok_or_else(|| Exception::custom("rotary input must have a feature axis"))?;
    if width == 0 || width % 2 != 0 || cache.cosine.shape() != [width / 2] {
        return Err(Exception::custom(
            "cached rotary dimensions do not match input",
        ));
    }
    let half = width / 2;
    let matrix = x.reshape(&[-1, width])?;
    let (first, second) = if interleaved {
        (
            matrix.try_index((.., (0..width).stride_by(2)))?,
            matrix.try_index((.., (1..width).stride_by(2)))?,
        )
    } else {
        (
            matrix.try_index((.., 0..half))?,
            matrix.try_index((.., half..))?,
        )
    };
    let rotated_first = first
        .multiply(&cache.cosine)?
        .subtract(second.multiply(&cache.sine)?)?;
    let rotated_second = second
        .multiply(&cache.cosine)?
        .add(first.multiply(&cache.sine)?)?;
    ops::concatenate(&[&rotated_first, &rotated_second], -1)?.reshape(&shape)
}

/// Applies legacy YaRN RoPE. Interleaved inputs are reordered to split-half
/// layout before rotation; non-interleaved inputs are already split-half.
pub fn rotary(x: &Array, frequencies: &Array, position: i32, interleaved: bool) -> Result<Array> {
    let shape = x.shape().to_vec();
    let width = *shape
        .last()
        .ok_or_else(|| Exception::custom("rotary input must have a feature axis"))?;
    if width == 0 || width % 2 != 0 {
        return Err(Exception::custom(
            "rotary feature width must be positive and even",
        ));
    }
    if frequencies.shape() != [32] {
        return Err(Exception::custom("expected the 32 legacy YaRN frequencies"));
    }
    let half = width / 2;
    let matrix = x.reshape(&[-1, width])?;
    let (first, second) = if interleaved {
        (
            matrix.try_index((.., (0..width).stride_by(2)))?,
            matrix.try_index((.., (1..width).stride_by(2)))?,
        )
    } else {
        (
            matrix.try_index((.., 0..half))?,
            matrix.try_index((.., half..))?,
        )
    };
    let frequencies = frequencies.try_index(0..half)?;
    let angle = frequencies.multiply(array!(position as f32))?;
    let cosine = ops::cos(&angle)?.as_dtype(Dtype::Bfloat16)?;
    let sine = ops::sin(angle)?.as_dtype(Dtype::Bfloat16)?;
    let rotated_first = first.multiply(&cosine)?.subtract(second.multiply(&sine)?)?;
    let rotated_second = second.multiply(cosine)?.add(first.multiply(sine)?)?;
    ops::concatenate(&[&rotated_first, &rotated_second], -1)?.reshape(&shape)
}

/// Preserves `argpartition(-relevance, top_k - 1)[:top_k]`, including its
/// unspecified order and tie behavior.
pub fn select_dsa_indices(relevance: &Array, top_k: i32) -> Result<Array> {
    if relevance.ndim() != 1 {
        return Err(Exception::custom("DSA relevance must be one-dimensional"));
    }
    let history_len = relevance.shape()[0];
    if top_k <= 0 || history_len <= top_k {
        return Err(Exception::custom(
            "DSA selection requires 0 < top_k < history length",
        ));
    }
    let partitioned = ops::argpartition_axis(-relevance, top_k - 1, 0)?;
    partitioned.try_index(0..top_k)
}

fn absorbed_attention(
    query: &Array,
    query_rope: &Array,
    latent: &Array,
    rope: &Array,
    scale: f32,
) -> Result<Array> {
    let heads = query.shape()[0];
    let history_len = latent.shape()[0];
    let query = query.reshape(&[1, heads, 1, latent.shape()[1]])?;
    let query_rope = query_rope.reshape(&[1, heads, 1, rope.shape()[1]])?;
    let latent = latent.reshape(&[1, 1, history_len, latent.shape()[1]])?;
    let rope = rope.reshape(&[1, 1, history_len, rope.shape()[1]])?;
    let pe_scores = query_rope
        .multiply(array!(scale).as_dtype(Dtype::Bfloat16)?)?
        .matmul(rope.transpose_axes(&[0, 1, 3, 2])?)?;
    fast::scaled_dot_product_attention(&query, &latent, &latent, scale, &pe_scores, None)?
        .reshape(&[heads, latent.shape()[3]])
}

fn applerum_attention(
    keys: &Array,
    values: &Array,
    queries: &Array,
    mask: &Array,
    scale: f32,
) -> Result<Array> {
    let tokens = queries.shape()[0];
    let heads = queries.shape()[1];
    let value_width = values.shape()[2];
    let rope = queries.shape()[2] - value_width;
    let nope = queries.shape()[2] - rope;
    let q_nope = queries
        .try_index((.., .., 0..nope))?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let q_rope = queries
        .try_index((.., .., nope..))?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let k_nope = keys
        .try_index((.., .., 0..nope))?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let k_rope_all = keys.try_index((.., .., nope..))?;
    let k_rope = k_rope_all.try_index((.., 0, ..))?;
    let k_rope = k_rope.reshape(&[1, 1, keys.shape()[0], rope])?;
    let pe_scores = q_rope
        .multiply(array!(scale).as_dtype(Dtype::Bfloat16)?)?
        .matmul(k_rope.transpose_axes(&[0, 1, 3, 2])?)?;
    let mask = mask.reshape(&[1, 1, tokens, keys.shape()[0]])?;
    let pe_scores = ops::select(mask, pe_scores, array!(f32::MIN).as_dtype(Dtype::Bfloat16)?)?;
    let values = values.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
    fast::scaled_dot_product_attention(q_nope, k_nope, values, scale, &pe_scores, None)?
        .try_index(0)?
        .transpose_axes(&[1, 0, 2])?
        .reshape(&[tokens, heads * value_width])
}

fn prefill_attention_with_backend(
    keys: &Array,
    values: &Array,
    query: &Array,
    scale: f32,
    backend: AttentionBackend,
) -> Result<Array> {
    match backend {
        AttentionBackend::Legacy if compiled_attention_enabled(keys.shape()[0]) => {
            compiled_attention(keys, values, query, scale)
        }
        _ => attention_with_backend(keys, values, query, scale, backend),
    }
}

fn metal_attention_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("GIGA_MLA_ATTENTION").as_deref(),
            Ok("0" | "off" | "legacy")
        )
    })
}

fn eligible_for_metal_attention(keys: &Array, values: &Array, query: &Array) -> bool {
    if !metal_attention_enabled() || keys.ndim() != 3 || values.ndim() != 3 || query.ndim() != 2 {
        return false;
    }
    let history = keys.shape()[0];
    keys.shape() == [history, 32, 192]
        && values.shape() == [history, 32, 128]
        && query.shape() == [32, 192]
        && (1..=2048).contains(&history)
        && keys.dtype() == Dtype::Bfloat16
        && values.dtype() == Dtype::Bfloat16
        && query.dtype() == Dtype::Bfloat16
}

fn attention_with_backend(
    keys: &Array,
    values: &Array,
    query: &Array,
    scale: f32,
    backend: AttentionBackend,
) -> Result<Array> {
    match backend {
        AttentionBackend::Legacy if eligible_for_metal_attention(keys, values, query) => {
            kernels::decode_attention(keys, values, query, scale)
        }
        AttentionBackend::Legacy => attention(keys, values, query, scale),
        AttentionBackend::FastSdpa => fast_attention(keys, values, query, scale),
    }
}

fn compiled_attention_enabled(history_len: i32) -> bool {
    static ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENABLED
        .get_or_init(|| match std::env::var("GIGA_MLA_COMPILE").as_deref() {
            Ok("0" | "off" | "legacy") => Some(false),
            Ok("1" | "on" | "compiled") => Some(true),
            _ => None,
        })
        .unwrap_or(history_len >= GIGACHAT4_INDEX_TOPK)
}

fn compiled_attention(keys: &Array, values: &Array, query: &Array, scale: f32) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayGraph>> = const { RefCell::new(None) };
    }
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                move |args: &[Array]| Ok(vec![attention(&args[0], &args[1], &args[2], scale)?]),
                true,
            ))
        });
        Ok(compiled(&[keys.clone(), values.clone(), query.clone()])?.remove(0))
    })
}

fn attention(keys: &Array, values: &Array, query: &Array, scale: f32) -> Result<Array> {
    let scores = keys
        .as_dtype(Dtype::Float32)?
        .multiply(query)?
        .sum_axis(-1, false)?
        .multiply(array!(scale))?;
    let probabilities = ops::softmax_axis(scores, 0, None)?;
    probabilities
        .expand_dims(-1)?
        .multiply(values)?
        .sum_axis(0, false)?
        .reshape(&[-1])
}

fn fast_attention(keys: &Array, values: &Array, query: &Array, scale: f32) -> Result<Array> {
    let heads = query.shape()[0];
    let query = query
        .as_dtype(Dtype::Float32)?
        .reshape(&[1, heads, 1, query.shape()[1]])?;
    let keys = keys
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let values = values
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    fast::scaled_dot_product_attention(
        query,
        keys,
        values,
        scale,
        None::<fast::ScaledDotProductAttentionMask<'_>>,
        None,
    )?
    .reshape(&[-1])
}

fn causal_attention_with_backend(
    keys: &Array,
    values: &Array,
    queries: &Array,
    position: i32,
    scale: f32,
    backend: AttentionBackend,
) -> Result<Array> {
    match backend {
        AttentionBackend::Legacy => causal_attention(keys, values, queries, position, scale),
        AttentionBackend::FastSdpa => fast_causal_attention(keys, values, queries, position, scale),
    }
}

fn causal_attention(
    keys: &Array,
    values: &Array,
    queries: &Array,
    position: i32,
    scale: f32,
) -> Result<Array> {
    if kernels::dense_metal_enabled() && kernels::dense_attention_eligible(keys, values, queries) {
        let scores = kernels::dense_qk(queries, keys, scale, position)?;
        let probabilities = kernels::dense_softmax(&scores, position)?;
        return kernels::dense_pv(&probabilities, values, position);
    }
    causal_attention_legacy(keys, values, queries, position, scale)
}

fn causal_attention_legacy(
    keys: &Array,
    values: &Array,
    queries: &Array,
    position: i32,
    scale: f32,
) -> Result<Array> {
    let tokens = queries.shape()[0];
    let history_len = keys.shape()[0];
    let queries = queries
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?;
    let keys = keys.as_dtype(Dtype::Float32)?.transpose_axes(&[1, 2, 0])?;
    let scores = queries.matmul(keys)?.multiply(array!(scale))?;
    let mask = ops::tril(
        ops::ones_dtype(&[tokens, history_len], Dtype::Float32)?,
        position,
    )?;
    let scores = ops::select(mask.expand_dims(0)?, scores, array!(f32::NEG_INFINITY))?;
    let probabilities = ops::softmax_axis(scores, -1, None)?;
    let values = values
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?;
    probabilities.matmul(values)?.transpose_axes(&[1, 0, 2])
}

fn fast_causal_attention(
    keys: &Array,
    values: &Array,
    queries: &Array,
    position: i32,
    scale: f32,
) -> Result<Array> {
    let tokens = queries.shape()[0];
    let heads = queries.shape()[1];
    let value_width = values.shape()[2];
    let history_len = position + tokens;
    let keys = keys.try_index(0..history_len)?;
    let values = values.try_index(0..history_len)?;
    let queries = queries
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let keys = keys
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    let values = values
        .as_dtype(Dtype::Float32)?
        .transpose_axes(&[1, 0, 2])?
        .expand_dims(0)?;
    fast::scaled_dot_product_attention(
        queries,
        keys,
        values,
        scale,
        Some(fast::ScaledDotProductAttentionMask::Causal),
        None,
    )?
    .transpose_axes(&[0, 2, 1, 3])?
    .reshape(&[tokens, heads, value_width])
}

fn rank_scale(hidden_size: i32, rank: i32) -> f32 {
    (f64::from(hidden_size) / f64::from(rank)).sqrt() as f32
}

fn attention_scale(num_heads: i32, qk_head_dim: i32) -> f32 {
    ((1.0 + 0.1 * f64::from(num_heads).ln()).powi(2) / f64::from(qk_head_dim).sqrt()) as f32
}

fn linear_shape(linear: &Linear) -> Result<(i32, i32)> {
    match linear {
        Linear::Dense { weight } => {
            let [output, input] = weight.shape() else {
                return Err(Exception::custom("linear weight must be two-dimensional"));
            };
            Ok((*output, *input))
        }
        Linear::Affine {
            weight,
            scales: _,
            biases: _,
            bits,
        } => {
            let [output, packed_input] = weight.shape() else {
                return Err(Exception::custom("linear weight must be two-dimensional"));
            };
            Ok((*output, packed_input * 32 / i32::from(*bits)))
        }
    }
}

fn validate_linear(name: &str, linear: &Linear, output: i32, input: i32) -> Result<()> {
    let actual = linear_shape(linear)?;
    if actual != (output, input) {
        return Err(Exception::custom(format!(
            "{name} weight must have logical shape [{output}, {input}], got [{}, {}]",
            actual.0, actual.1
        )));
    }
    Ok(())
}

fn validate_gated_norm(name: &str, norm: &GatedNorm, width: i32) -> Result<()> {
    validate_array(&format!("{name}.weight"), &norm.weight, &[width])?;
    let up = linear_shape(&norm.gate_up_projection)?;
    let down = linear_shape(&norm.gate_down_projection)?;
    if up.1 != width || down.0 != width || up.0 != down.1 {
        return Err(Exception::custom(format!(
            "{name} gate projections must have shapes [rank, {width}] and [{width}, rank], got [{}, {}] and [{}, {}]",
            up.0, up.1, down.0, down.1
        )));
    }
    Ok(())
}

fn validate_array(name: &str, array: &Array, expected: &[i32]) -> Result<()> {
    if array.shape() != expected {
        return Err(Exception::custom(format!(
            "{name} must have shape {expected:?}, got {:?}",
            array.shape()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
