use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype, array,
    error::{Exception, Result},
    fast, nn, ops,
    ops::indexing::{IntoStrideBy, TryIndexOp, TryIndexUpdateOp, UpdateMode},
    transforms,
};

use crate::ops::{GatedNorm, Linear, RMS_EPSILON, yarn_frequencies};

pub const GIGACHAT4_INDEX_TOPK: i32 = 2048;
const HISTORY_CAPACITY_STEP: i32 = 256;
const HISTORY_CAPACITY_THRESHOLD: i32 = 2048;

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
        if !self.capacity_enabled && new_len >= HISTORY_CAPACITY_THRESHOLD {
            self.capacity_enabled = true;
            let capacity = (new_len + HISTORY_CAPACITY_STEP - 1) / HISTORY_CAPACITY_STEP
                * HISTORY_CAPACITY_STEP;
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
        )
    }
}

fn pad_history(array: &Array, capacity: i32) -> Result<Array> {
    let missing = capacity - array.shape()[0];
    if missing == 0 {
        return Ok(array.clone());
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
            Linear::AffineQ8 {
                weight,
                scales,
                biases,
            } => ops::dequantize(
                weight,
                scales,
                Some(biases),
                ops::DequantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(8),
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
}

#[derive(Debug, Clone)]
pub struct Mla {
    pub config: MlaConfig,
    pub weights: MlaWeights,
    frequencies: Array,
    attention_backend: AttentionBackend,
    split_kv_prefill: Option<SplitKvProjection>,
}

impl Mla {
    pub fn new(config: MlaConfig, weights: MlaWeights) -> Result<Self> {
        weights.validate(&config)?;
        let split_kv_prefill = if std::env::var("GIGA_MLA_KV_B").as_deref() == Ok("bf16") {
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
        })
    }

    /// Decodes one already-normalized token hidden state and advances `state`.
    pub fn decode_token(&self, x: &Array, state: &mut MlaState) -> Result<Array> {
        validate_array("x", x, &[self.config.hidden_size])?;
        state.validate(&self.config)?;
        let position = state.next_position();

        let latent = self
            .weights
            .q_a_layernorm
            .forward(&self.weights.q_a_proj.forward(x)?)?
            .multiply(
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
        let q_rope = self.rotary(&q_rope, position, true)?;
        let q = ops::concatenate(&[&q_nope, &q_rope], -1)?;

        let kv = self.weights.kv_a_proj_with_mqa.forward(x)?;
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
        let k_rope = self
            .rotary(&k_rope, position, true)?
            .reshape(&[1, self.config.qk_rope_head_dim])?;
        let k_rope = ops::broadcast_to(
            k_rope,
            &[self.config.num_heads, self.config.qk_rope_head_dim],
        )?;
        let k = ops::concatenate(&[&k_nope, &k_rope], -1)?;

        let index_key = fast::rms_norm(
            self.weights.indexer.wk.forward(x)?,
            Some(&self.weights.indexer.k_norm),
            RMS_EPSILON,
        )?;
        let index_key = self.rotary_prefix(&index_key, position)?;

        state.append_history(
            k.expand_dims(0)?,
            v.expand_dims(0)?,
            index_key.expand_dims(0)?,
        )?;
        let history_len = state.len();
        let (keys, values, index_keys) = state.history()?;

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
        let output = self.gated_output(x, &attended)?;

        state.last_attention_mode = Some(mode);
        state.last_selected_indices = selected_indices;
        Ok(output)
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
        let k_rope = self
            .rotary_chunk(&k_rope, position, true)?
            .reshape(&[tokens, 1, rope])?;
        let k_rope = ops::broadcast_to(k_rope, &[tokens, heads, rope])?;
        let k = ops::concatenate(&[&k_nope, &k_rope], -1)?;

        let index_key = fast::rms_norm(
            self.weights.indexer.wk.forward(x)?,
            Some(&self.weights.indexer.k_norm),
            RMS_EPSILON,
        )?;
        let index_key = self.rotary_prefix_chunk(&index_key, position)?;

        state.append_history(k, v, index_key)?;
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
                .forward(&x.try_index(dense_tokens..)?)?
                .as_dtype(Dtype::Float32)?;
            Some((query, weights))
        } else {
            None
        };
        let scale = attention_scale(heads, self.config.qk_head_dim());
        let dense = if dense_tokens > 0 {
            Some(
                causal_attention_with_backend(
                    &keys,
                    &values,
                    &q.try_index(0..dense_tokens)?,
                    position,
                    scale,
                    self.attention_backend,
                )?
                .reshape(&[dense_tokens, self.config.attention_size()])?,
            )
        } else {
            None
        };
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
                let (selected_keys, selected_values, selected_indices) = sparse_history_from_index(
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
        let attended = ops::stack(&attended, 0)?;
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
        let gate = nn::sigmoid(
            self.weights
                .gate_proj
                .forward(x)?
                .as_dtype(Dtype::Float32)?,
        )?;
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
    let relevance = index_keys.matmul(index_query.t())?;
    let relevance = ops::maximum(relevance, array!(0.0).as_dtype(Dtype::Bfloat16)?)?
        .as_dtype(Dtype::Float32)?;
    let relevance = relevance.matmul(index_weights)?;
    let selected = select_dsa_indices(&relevance, top_k)?;
    Ok((
        keys.take_axis(&selected, 0)?,
        values.take_axis(&selected, 0)?,
        selected,
    ))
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

fn attention_with_backend(
    keys: &Array,
    values: &Array,
    query: &Array,
    scale: f32,
    backend: AttentionBackend,
) -> Result<Array> {
    match backend {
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
        static COMPILED: RefCell<Option<Box<dyn FnMut(&[Array]) -> Result<Vec<Array>>>>> =
            const { RefCell::new(None) };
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
        Linear::AffineQ8 {
            weight,
            scales: _,
            biases: _,
        } => {
            let [output, packed_input] = weight.shape() else {
                return Err(Exception::custom("linear weight must be two-dimensional"));
            };
            Ok((*output, packed_input * 4))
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
mod tests {
    use std::collections::BTreeSet;

    use half::bf16;

    use super::*;

    fn round_bf16(value: f32) -> f32 {
        bf16::from_f32(value).to_f32()
    }

    fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
        let values = values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    fn pattern(length: usize, stride: usize, offset: usize) -> Vec<f32> {
        (0..length)
            .map(|index| ((index * stride + offset) % 19) as f32 * 0.0625 - 0.5)
            .map(round_bf16)
            .collect()
    }

    fn dense(values: Vec<f32>, rows: i32, columns: i32) -> Linear {
        assert_eq!(values.len(), (rows * columns) as usize);
        Linear::Dense {
            weight: bf16_array(&values, &[rows, columns]),
        }
    }

    fn patterned_dense(rows: i32, columns: i32, offset: usize) -> Linear {
        dense(pattern((rows * columns) as usize, 7, offset), rows, columns)
    }

    fn zero_dense(rows: i32, columns: i32) -> Linear {
        Linear::Dense {
            weight: ops::zeros_dtype(&[rows, columns], Dtype::Bfloat16).unwrap(),
        }
    }

    fn gated_norm(width: i32, rank: i32, offset: usize) -> GatedNorm {
        GatedNorm {
            weight: bf16_array(
                &(0..width)
                    .map(|index| 0.75 + (index % 3) as f32 * 0.25)
                    .collect::<Vec<_>>(),
                &[width],
            ),
            gate_up_projection: patterned_dense(rank, width, offset),
            gate_down_projection: patterned_dense(width, rank, offset + 3),
        }
    }

    fn zero_gated_norm(width: i32) -> GatedNorm {
        GatedNorm {
            weight: ops::zeros_dtype(&[width], Dtype::Bfloat16).unwrap(),
            gate_up_projection: zero_dense(16, width),
            gate_down_projection: zero_dense(width, 16),
        }
    }

    fn mini_config() -> MlaConfig {
        MlaConfig {
            hidden_size: 4,
            q_lora_rank: 3,
            kv_lora_rank: 2,
            num_heads: 2,
            qk_nope_head_dim: 2,
            qk_rope_head_dim: 4,
            v_head_dim: 2,
            index_num_heads: 2,
            index_head_dim: 6,
            index_rope_head_dim: 4,
            index_topk: 2,
        }
    }

    fn mini_weights(config: &MlaConfig, patterned: bool) -> MlaWeights {
        let projection = |rows, columns, offset| {
            if patterned {
                patterned_dense(rows, columns, offset)
            } else {
                zero_dense(rows, columns)
            }
        };
        let norm = |width, offset| {
            if patterned {
                gated_norm(width, 4, offset)
            } else {
                zero_gated_norm(width)
            }
        };
        MlaWeights {
            q_a_proj: projection(config.q_lora_rank, config.hidden_size, 1),
            q_a_layernorm: norm(config.q_lora_rank, 2),
            q_b_proj: projection(
                config.num_heads * config.qk_head_dim(),
                config.q_lora_rank,
                3,
            ),
            kv_a_proj_with_mqa: projection(
                config.kv_lora_rank + config.qk_rope_head_dim,
                config.hidden_size,
                4,
            ),
            kv_a_layernorm: norm(config.kv_lora_rank, 5),
            kv_b_proj: projection(
                config.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
                config.kv_lora_rank,
                6,
            ),
            indexer: IndexerWeights {
                wk: projection(config.index_head_dim, config.hidden_size, 7),
                k_norm: if patterned {
                    bf16_array(&[0.75, 1.0, 1.25, 0.5, 1.5, 0.875], &[6])
                } else {
                    ops::zeros_dtype(&[config.index_head_dim], Dtype::Bfloat16).unwrap()
                },
                wq_b: projection(
                    config.index_num_heads * config.index_head_dim,
                    config.q_lora_rank,
                    8,
                ),
                weights_proj: projection(config.index_num_heads, config.hidden_size, 9),
            },
            gate_proj: projection(config.attention_size(), config.hidden_size, 10),
            o_proj: projection(config.hidden_size, config.attention_size(), 11),
        }
    }

    fn mini_mla(patterned: bool) -> Mla {
        let config = mini_config();
        Mla::new(config, mini_weights(&config, patterned)).unwrap()
    }

    fn values(array: &Array) -> Vec<f32> {
        array.contiguous().unwrap().to_vec_cast::<f32>().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "element {index}: got {actual}, expected {expected}, tolerance {tolerance}"
            );
        }
    }

    fn assert_finite(values: &[f32]) {
        assert!(values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn split_kv_projection_matches_composed_rows_and_shape() {
        let config = mini_config();
        let mla = mini_mla(true);
        let split = SplitKvProjection::new(&mla.weights.kv_b_proj, &config).unwrap();
        let latent = bf16_array(
            &pattern(5 * config.kv_lora_rank as usize, 3, 1),
            &[5, config.kv_lora_rank],
        );
        let (k, v) = split.forward(&latent, 5).unwrap();
        let expected = mla
            .weights
            .kv_b_proj
            .forward(&latent)
            .unwrap()
            .reshape(&[
                5,
                config.num_heads,
                config.qk_nope_head_dim + config.v_head_dim,
            ])
            .unwrap();
        let expected_k = expected
            .try_index((.., .., 0..config.qk_nope_head_dim))
            .unwrap();
        let expected_v = expected
            .try_index((.., .., config.qk_nope_head_dim..))
            .unwrap();
        assert_eq!(k.shape(), [5, config.num_heads, config.qk_nope_head_dim]);
        assert_eq!(v.shape(), [5, config.num_heads, config.v_head_dim]);
        assert_close(&values(&k), &values(&expected_k), 0.03125);
        assert_close(&values(&v), &values(&expected_v), 0.03125);
    }

    #[test]
    fn rotary_matches_cpu_reference_at_zero_and_nonzero_positions() {
        let frequencies = yarn_frequencies().unwrap();
        let input = bf16_array(&[1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75], &[2, 4]);
        let input_values = values(&input);
        let frequency_values = values(&frequencies);

        for position in [0, 1, 31, 32_768] {
            for interleaved in [false, true] {
                let actual = rotary(&input, &frequencies, position, interleaved).unwrap();
                let mut expected = Vec::new();
                for row in input_values.chunks_exact(4) {
                    let (first, second) = if interleaved {
                        (vec![row[0], row[2]], vec![row[1], row[3]])
                    } else {
                        (row[..2].to_vec(), row[2..].to_vec())
                    };
                    for index in 0..2 {
                        let angle = frequency_values[index] * position as f32;
                        let cosine = round_bf16(angle.cos());
                        let sine = round_bf16(angle.sin());
                        expected.push(round_bf16(
                            round_bf16(first[index] * cosine) - round_bf16(second[index] * sine),
                        ));
                    }
                    for index in 0..2 {
                        let angle = frequency_values[index] * position as f32;
                        let cosine = round_bf16(angle.cos());
                        let sine = round_bf16(angle.sin());
                        expected.push(round_bf16(
                            round_bf16(second[index] * cosine) + round_bf16(first[index] * sine),
                        ));
                    }
                }
                assert_eq!(actual.dtype(), Dtype::Bfloat16);
                assert_eq!(actual.shape(), [2, 4]);
                // Host and Metal trigonometry can round to adjacent BF16 values.
                assert_close(&values(&actual), &expected, 0.03125);
            }
        }

        let at_zero = values(&rotary(&input, &frequencies, 0, true).unwrap());
        assert_eq!(at_zero, [1.0, 0.5, -2.0, 3.0, -1.5, 2.0, 0.25, -0.75]);
    }

    #[test]
    fn indexer_rotates_only_non_interleaved_prefix() {
        let mla = mini_mla(false);
        let input = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);

        let actual = mla.rotary_prefix(&input, 1).unwrap();

        let actual = values(&actual);
        assert_eq!(&actual[4..], &[5.0, 6.0]);
        let frequencies = yarn_frequencies().unwrap();
        let expected_prefix = rotary(
            &bf16_array(&[1.0, 2.0, 3.0, 4.0], &[4]),
            &frequencies,
            1,
            false,
        )
        .unwrap();
        assert_eq!(&actual[..4], values(&expected_prefix));
    }

    #[test]
    fn attention_matches_independent_fp32_cpu_reference() {
        let keys = bf16_array(&pattern(3 * 2 * 4, 5, 2), &[3, 2, 4]);
        let values_history = bf16_array(&pattern(3 * 2 * 2, 3, 7), &[3, 2, 2]);
        let query = bf16_array(&pattern(2 * 4, 7, 1), &[2, 4]);
        let key_values = values(&keys);
        let value_values = values(&values_history);
        let query_values = values(&query);
        let scale = 0.375;

        let actual = attention(&keys, &values_history, &query, scale).unwrap();

        let mut expected = vec![0.0; 4];
        for head in 0..2 {
            let scores = (0..3)
                .map(|token| {
                    (0..4)
                        .map(|dimension| {
                            key_values[(token * 2 + head) * 4 + dimension]
                                * query_values[head * 4 + dimension]
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exponentials = scores
                .iter()
                .map(|score| (score - maximum).exp())
                .collect::<Vec<_>>();
            let denominator = exponentials.iter().sum::<f32>();
            for dimension in 0..2 {
                expected[head * 2 + dimension] = (0..3)
                    .map(|token| {
                        exponentials[token] / denominator
                            * value_values[(token * 2 + head) * 2 + dimension]
                    })
                    .sum();
            }
        }
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_eq!(actual.shape(), [4]);
        assert_close(&values(&actual), &expected, 2e-6);
    }

    #[test]
    fn compiled_attention_matches_legacy_bitwise_across_history_lengths() {
        let config = MlaConfig::gigachat4();
        let heads = config.num_heads;
        let key_width = config.qk_head_dim();
        let value_width = config.v_head_dim;
        let query = bf16_array(
            &pattern((heads * key_width) as usize, 7, 3),
            &[heads, key_width],
        );
        let scale = attention_scale(heads, key_width);
        for history_len in [1, 7, 129, 2048] {
            let keys = bf16_array(
                &pattern((history_len * heads * key_width) as usize, 5, 2),
                &[history_len, heads, key_width],
            );
            let history_values = bf16_array(
                &pattern((history_len * heads * value_width) as usize, 3, 7),
                &[history_len, heads, value_width],
            );
            let expected = attention(&keys, &history_values, &query, scale).unwrap();
            let actual = compiled_attention(&keys, &history_values, &query, scale).unwrap();
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(values(&actual), values(&expected), "history={history_len}");
        }
    }

    #[test]
    fn fast_sdpa_matches_dense_decode_at_gigachat_head_widths() {
        let config = MlaConfig::gigachat4();
        let heads = config.num_heads;
        let key_width = config.qk_head_dim();
        let value_width = config.v_head_dim;
        let query = bf16_array(
            &pattern((heads * key_width) as usize, 7, 3),
            &[heads, key_width],
        );
        let scale = attention_scale(heads, key_width);

        for history_len in [1, 2, 7, 33, 129, 2048] {
            let keys = bf16_array(
                &pattern((history_len * heads * key_width) as usize, 5, 2),
                &[history_len, heads, key_width],
            );
            let history_values = bf16_array(
                &pattern((history_len * heads * value_width) as usize, 3, 7),
                &[history_len, heads, value_width],
            );
            let expected = attention(&keys, &history_values, &query, scale).unwrap();
            let actual = fast_attention(&keys, &history_values, &query, scale).unwrap();

            assert_eq!(actual.shape(), [heads * value_width]);
            assert_eq!(actual.dtype(), Dtype::Float32);
            assert_finite(&values(&actual));
            assert_finite(&values(&expected));
            assert_close(&values(&actual), &values(&expected), 2e-6);
        }
    }

    #[test]
    fn fast_sdpa_preserves_selected_sparse_history_at_gigachat_head_widths() {
        let config = MlaConfig::gigachat4();
        let heads = config.num_heads;
        let key_width = config.qk_head_dim();
        let value_width = config.v_head_dim;
        let history_len = 2049;
        let keys = bf16_array(
            &pattern((history_len * heads * key_width) as usize, 5, 2),
            &[history_len, heads, key_width],
        );
        let history_values = bf16_array(
            &pattern((history_len * heads * value_width) as usize, 3, 7),
            &[history_len, heads, value_width],
        );
        let query = bf16_array(
            &pattern((heads * key_width) as usize, 7, 3),
            &[heads, key_width],
        );
        let relevance = Array::from_slice(
            &(0..history_len)
                .map(|index| index as f32)
                .collect::<Vec<_>>(),
            &[history_len],
        );
        let selected = select_dsa_indices(&relevance, config.index_topk).unwrap();
        let expected_indices = selected.to_vec_exact::<u32>().unwrap();
        let selected_keys = keys.take_axis(&selected, 0).unwrap();
        let selected_values = history_values.take_axis(&selected, 0).unwrap();
        let scale = attention_scale(heads, key_width);

        let expected = attention(&selected_keys, &selected_values, &query, scale).unwrap();
        let actual = fast_attention(&selected_keys, &selected_values, &query, scale).unwrap();

        assert_eq!(selected.to_vec_exact::<u32>().unwrap(), expected_indices);
        assert_eq!(expected_indices.len(), config.index_topk as usize);
        assert_eq!(
            expected_indices.iter().copied().collect::<BTreeSet<_>>(),
            (1..history_len as u32).collect()
        );
        assert_finite(&values(&actual));
        assert_close(&values(&actual), &values(&expected), 2e-6);
    }

    #[test]
    fn fast_sdpa_matches_lower_right_causal_prefill_and_chunk_partitions() {
        let config = MlaConfig::gigachat4();
        let heads = config.num_heads;
        let key_width = config.qk_head_dim();
        let value_width = config.v_head_dim;
        let scale = attention_scale(heads, key_width);

        for (prefix, tokens, partitions) in [
            (3, 5, vec![vec![5], vec![1, 2, 2]]),
            (5, 9, vec![vec![9], vec![4, 5], vec![1, 1, 7]]),
        ] {
            let keys = bf16_array(
                &pattern(((prefix + tokens) * heads * key_width) as usize, 5, 2),
                &[prefix + tokens, heads, key_width],
            );
            let history_values = bf16_array(
                &pattern(((prefix + tokens) * heads * value_width) as usize, 3, 7),
                &[prefix + tokens, heads, value_width],
            );
            let queries = bf16_array(
                &pattern((tokens * heads * key_width) as usize, 7, 3),
                &[tokens, heads, key_width],
            );
            let expected =
                causal_attention(&keys, &history_values, &queries, prefix, scale).unwrap();
            let actual =
                fast_causal_attention(&keys, &history_values, &queries, prefix, scale).unwrap();
            assert_eq!(actual.shape(), [tokens, heads, value_width]);
            assert_eq!(actual.dtype(), Dtype::Float32);
            assert_finite(&values(&actual));
            assert_finite(&values(&expected));
            assert_close(&values(&actual), &values(&expected), 2e-6);

            let dense_tokens = tokens - 2;
            let dense_queries = queries.try_index(0..dense_tokens).unwrap();
            let expected_dense =
                causal_attention(&keys, &history_values, &dense_queries, prefix, scale).unwrap();
            let actual_dense =
                fast_causal_attention(&keys, &history_values, &dense_queries, prefix, scale)
                    .unwrap();
            assert_finite(&values(&actual_dense));
            assert_close(&values(&actual_dense), &values(&expected_dense), 2e-6);

            for partition in partitions {
                let mut position = prefix;
                let mut offset = 0;
                let mut legacy_chunks = Vec::new();
                let mut fast_chunks = Vec::new();
                for length in partition {
                    let end = offset + length;
                    let history_end = position + length;
                    let chunk_keys = keys.try_index(0..history_end).unwrap();
                    let chunk_values = history_values.try_index(0..history_end).unwrap();
                    let chunk_queries = queries.try_index(offset..end).unwrap();
                    legacy_chunks.push(
                        causal_attention(
                            &chunk_keys,
                            &chunk_values,
                            &chunk_queries,
                            position,
                            scale,
                        )
                        .unwrap(),
                    );
                    fast_chunks.push(
                        fast_causal_attention(
                            &chunk_keys,
                            &chunk_values,
                            &chunk_queries,
                            position,
                            scale,
                        )
                        .unwrap(),
                    );
                    position = history_end;
                    offset = end;
                }
                let legacy = ops::concatenate(&legacy_chunks, 0).unwrap();
                let fast = ops::concatenate(&fast_chunks, 0).unwrap();
                assert_finite(&values(&fast));
                assert_close(&values(&fast), &values(&expected), 2e-6);
                assert_close(&values(&legacy), &values(&expected), 2e-6);
            }
        }
    }

    fn reference_linear(x: &[f32], weight: &Array, rows: usize, columns: usize) -> Vec<f32> {
        let weight = values(weight);
        weight
            .chunks_exact(columns)
            .take(rows)
            .map(|row| {
                round_bf16(
                    row.iter()
                        .zip(x)
                        .map(|(&weight, &x)| weight * x)
                        .sum::<f32>(),
                )
            })
            .collect()
    }

    #[test]
    fn output_gate_and_projection_match_cpu_reference_and_cast_boundaries() {
        let mla = mini_mla(true);
        let x_values = [0.25, -0.5, 1.0, 2.0].map(round_bf16);
        let x = bf16_array(&x_values, &[4]);
        let attended_values = [0.5, -1.0, 2.0, 0.125];
        let attended = Array::from_slice(&attended_values, &[4]);
        let Linear::Dense {
            weight: gate_weight,
        } = &mla.weights.gate_proj
        else {
            unreachable!()
        };
        let Linear::Dense { weight: o_weight } = &mla.weights.o_proj else {
            unreachable!()
        };

        let actual = mla.gated_output(&x, &attended).unwrap();

        let gate = reference_linear(&x_values, gate_weight, 4, 4)
            .into_iter()
            .map(|value| 1.0 / (1.0 + (-value).exp()))
            .collect::<Vec<_>>();
        let gated = attended_values
            .into_iter()
            .zip(gate)
            .map(|(attended, gate)| round_bf16(attended * gate))
            .collect::<Vec<_>>();
        let expected = reference_linear(&gated, o_weight, 4, 4);
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_close(&values(&actual), &expected, 0.03125);
    }

    fn linear_weight(linear: &Linear) -> &Array {
        let Linear::Dense { weight } = linear else {
            panic!("mini reference uses dense weights")
        };
        weight
    }

    fn reference_rms_norm(x: &[f32], weight: &Array) -> Vec<f32> {
        let weight = values(weight);
        let inverse = (x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32
            + RMS_EPSILON)
            .sqrt()
            .recip();
        x.iter()
            .zip(weight)
            .map(|(&x, weight)| round_bf16(x * inverse * weight))
            .collect()
    }

    fn reference_gated_norm(x: &[f32], norm: &GatedNorm) -> Vec<f32> {
        let normalized = reference_rms_norm(x, &norm.weight);
        let rank = linear_weight(&norm.gate_up_projection).shape()[0] as usize;
        let hidden = reference_linear(
            &normalized,
            linear_weight(&norm.gate_up_projection),
            rank,
            x.len(),
        )
        .into_iter()
        .map(|value| round_bf16(value / (1.0 + (-value).exp())))
        .collect::<Vec<_>>();
        let gate = reference_linear(
            &hidden,
            linear_weight(&norm.gate_down_projection),
            x.len(),
            rank,
        );
        normalized
            .into_iter()
            .zip(gate)
            .map(|(normalized, gate)| {
                let gate = round_bf16(1.0 / (1.0 + (-gate).exp()));
                round_bf16(round_bf16(normalized * 2.0) * gate)
            })
            .collect()
    }

    fn reference_rotary(
        input: &[f32],
        rows: usize,
        width: usize,
        frequencies: &[f32],
        position: i32,
        interleaved: bool,
    ) -> Vec<f32> {
        let half = width / 2;
        let mut output = Vec::with_capacity(input.len());
        for row in input.chunks_exact(width).take(rows) {
            let (first, second) = if interleaved {
                (
                    row.iter().step_by(2).copied().collect::<Vec<_>>(),
                    row.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(),
                )
            } else {
                (row[..half].to_vec(), row[half..].to_vec())
            };
            for index in 0..half {
                let angle = frequencies[index] * position as f32;
                let cosine = round_bf16(angle.cos());
                let sine = round_bf16(angle.sin());
                output.push(round_bf16(
                    round_bf16(first[index] * cosine) - round_bf16(second[index] * sine),
                ));
            }
            for index in 0..half {
                let angle = frequencies[index] * position as f32;
                let cosine = round_bf16(angle.cos());
                let sine = round_bf16(angle.sin());
                output.push(round_bf16(
                    round_bf16(second[index] * cosine) + round_bf16(first[index] * sine),
                ));
            }
        }
        output
    }

    fn reference_index_rotary(
        input: &[f32],
        rows: usize,
        config: &MlaConfig,
        frequencies: &[f32],
        position: i32,
    ) -> Vec<f32> {
        let width = config.index_head_dim as usize;
        let rope = config.index_rope_head_dim as usize;
        let mut output = Vec::with_capacity(input.len());
        for row in input.chunks_exact(width).take(rows) {
            output.extend(reference_rotary(
                &row[..rope],
                1,
                rope,
                frequencies,
                position,
                false,
            ));
            output.extend(&row[rope..]);
        }
        output
    }

    #[derive(Default)]
    struct ReferenceHistory {
        keys: Vec<f32>,
        values: Vec<f32>,
        index_keys: Vec<f32>,
        selected: Option<Vec<usize>>,
    }

    fn reference_attention(
        history: &ReferenceHistory,
        selected: &[usize],
        query: &[f32],
        config: &MlaConfig,
    ) -> Vec<f32> {
        let heads = config.num_heads as usize;
        let key_width = config.qk_head_dim() as usize;
        let value_width = config.v_head_dim as usize;
        let scale = attention_scale(config.num_heads, config.qk_head_dim());
        let mut output = vec![0.0; heads * value_width];
        for head in 0..heads {
            let scores = selected
                .iter()
                .map(|&token| {
                    (0..key_width)
                        .map(|dimension| {
                            history.keys[(token * heads + head) * key_width + dimension]
                                * query[head * key_width + dimension]
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exponentials = scores
                .iter()
                .map(|score| (score - maximum).exp())
                .collect::<Vec<_>>();
            let denominator = exponentials.iter().sum::<f32>();
            for dimension in 0..value_width {
                output[head * value_width + dimension] = selected
                    .iter()
                    .zip(&exponentials)
                    .map(|(&token, exponential)| {
                        exponential / denominator
                            * history.values[(token * heads + head) * value_width + dimension]
                    })
                    .sum();
            }
        }
        output
    }

    fn reference_decode(mla: &Mla, x: &[f32], history: &mut ReferenceHistory) -> Vec<f32> {
        let config = &mla.config;
        let h = config.hidden_size as usize;
        let qr = config.q_lora_rank as usize;
        let kvr = config.kv_lora_rank as usize;
        let heads = config.num_heads as usize;
        let nope = config.qk_nope_head_dim as usize;
        let rope = config.qk_rope_head_dim as usize;
        let key_width = nope + rope;
        let value_width = config.v_head_dim as usize;
        let index_heads = config.index_num_heads as usize;
        let index_width = config.index_head_dim as usize;
        let position = (history.index_keys.len() / index_width) as i32;
        let frequencies = values(&mla.frequencies);

        let projected = reference_linear(x, linear_weight(&mla.weights.q_a_proj), qr, h);
        let mut latent = reference_gated_norm(&projected, &mla.weights.q_a_layernorm);
        let scale = round_bf16(rank_scale(config.hidden_size, config.q_lora_rank));
        latent
            .iter_mut()
            .for_each(|value| *value = round_bf16(*value * scale));
        let projected_query = reference_linear(
            &latent,
            linear_weight(&mla.weights.q_b_proj),
            heads * key_width,
            qr,
        );
        let mut query = vec![0.0; heads * key_width];
        for head in 0..heads {
            let row = &projected_query[head * key_width..(head + 1) * key_width];
            query[head * key_width..head * key_width + nope].copy_from_slice(&row[..nope]);
            let rotated = reference_rotary(&row[nope..], 1, rope, &frequencies, position, true);
            query[head * key_width + nope..(head + 1) * key_width].copy_from_slice(&rotated);
        }

        let projected_kv = reference_linear(
            x,
            linear_weight(&mla.weights.kv_a_proj_with_mqa),
            kvr + rope,
            h,
        );
        let mut kv_latent = reference_gated_norm(&projected_kv[..kvr], &mla.weights.kv_a_layernorm);
        let scale = round_bf16(rank_scale(config.hidden_size, config.kv_lora_rank));
        kv_latent
            .iter_mut()
            .for_each(|value| *value = round_bf16(*value * scale));
        let expanded_kv = reference_linear(
            &kv_latent,
            linear_weight(&mla.weights.kv_b_proj),
            heads * (nope + value_width),
            kvr,
        );
        let rotated_key =
            reference_rotary(&projected_kv[kvr..], 1, rope, &frequencies, position, true);
        for head in 0..heads {
            let row = &expanded_kv[head * (nope + value_width)..(head + 1) * (nope + value_width)];
            history.keys.extend(&row[..nope]);
            history.keys.extend(&rotated_key);
            history.values.extend(&row[nope..]);
        }

        let index_key = reference_linear(x, linear_weight(&mla.weights.indexer.wk), index_width, h);
        let index_key = reference_rms_norm(&index_key, &mla.weights.indexer.k_norm);
        history.index_keys.extend(reference_index_rotary(
            &index_key,
            1,
            config,
            &frequencies,
            position,
        ));

        let history_len = history.index_keys.len() / index_width;
        let selected = if history_len > config.index_topk as usize {
            let index_query = reference_linear(
                &latent,
                linear_weight(&mla.weights.indexer.wq_b),
                index_heads * index_width,
                qr,
            );
            let index_query =
                reference_index_rotary(&index_query, index_heads, config, &frequencies, position);
            let index_weights = reference_linear(
                x,
                linear_weight(&mla.weights.indexer.weights_proj),
                index_heads,
                h,
            );
            let relevance = (0..history_len)
                .map(|token| {
                    (0..index_heads)
                        .map(|head| {
                            let dot = (0..index_width)
                                .map(|dimension| {
                                    history.index_keys[token * index_width + dimension]
                                        * index_query[head * index_width + dimension]
                                })
                                .sum::<f32>();
                            round_bf16(dot).max(0.0) * index_weights[head]
                        })
                        .sum::<f32>()
                })
                .collect::<Vec<_>>();
            let mut indices = (0..history_len).collect::<Vec<_>>();
            indices.sort_by(|&left, &right| {
                relevance[right]
                    .total_cmp(&relevance[left])
                    .then_with(|| left.cmp(&right))
            });
            indices.truncate(config.index_topk as usize);
            history.selected = Some(indices.clone());
            indices
        } else {
            history.selected = None;
            (0..history_len).collect()
        };
        let attended = reference_attention(history, &selected, &query, config);
        let gate = reference_linear(
            x,
            linear_weight(&mla.weights.gate_proj),
            heads * value_width,
            h,
        );
        let gated = attended
            .into_iter()
            .zip(gate)
            .map(|(attended, gate)| round_bf16(attended * (1.0 / (1.0 + (-gate).exp()))))
            .collect::<Vec<_>>();
        reference_linear(
            &gated,
            linear_weight(&mla.weights.o_proj),
            h,
            heads * value_width,
        )
    }

    #[test]
    fn nonzero_token_decodes_match_cpu_reference_through_sparse_transition() {
        let mla = mini_mla(true);
        let mut state = MlaState::new(&mla.config).unwrap();
        let mut reference = ReferenceHistory::default();
        let tokens = [
            [0.25, -0.5, 0.75, 1.0],
            [-1.0, 0.5, 0.125, 2.0],
            [0.75, 1.5, -0.25, -0.75],
            [1.25, -0.125, -1.5, 0.5],
        ];

        for token in tokens {
            let token = token.map(round_bf16);
            let expected = reference_decode(&mla, &token, &mut reference);
            let actual = mla
                .decode_token(&bf16_array(&token, &[4]), &mut state)
                .unwrap();

            assert_close(&values(&actual), &expected, 0.0625);
            assert_close(&values(&state.keys), &reference.keys, 0.03125);
            assert_close(&values(&state.values), &reference.values, 0.0);
            assert_close(&values(&state.index_keys), &reference.index_keys, 0.03125);
            match (&reference.selected, &state.last_selected_indices) {
                (None, None) => {}
                (Some(expected), Some(actual)) => {
                    let actual = actual.to_vec_exact::<u32>().unwrap();
                    assert_eq!(
                        actual
                            .into_iter()
                            .map(|index| index as usize)
                            .collect::<BTreeSet<_>>(),
                        expected.iter().copied().collect::<BTreeSet<_>>()
                    );
                }
                _ => panic!("dense/sparse transition differs from CPU reference"),
            }
        }
    }

    #[test]
    fn dsa_selection_preserves_argpartition_top_k_semantics() {
        let relevance = Array::from_slice(&[0.1_f32, 4.0, -2.0, 3.0, 5.0, 1.0], &[6]);

        let selected = select_dsa_indices(&relevance, 3).unwrap();

        let selected = selected.to_vec_exact::<u32>().unwrap();
        assert_eq!(selected.len(), 3);
        assert_eq!(
            selected.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([1, 3, 4])
        );
        assert!(select_dsa_indices(&relevance, 6).is_err());
        assert!(select_dsa_indices(&relevance, 0).is_err());
    }

    #[test]
    fn capacity_history_matches_concatenation_and_isolates_clones() {
        let config = mini_config();
        let mut state = MlaState::new(&config).unwrap();
        let mut expected_keys = state.keys.clone();
        let mut expected_values = state.values.clone();
        let mut expected_indices = state.index_keys.clone();
        for position in 0..2050_i32 {
            let base = position as f32 * 0.03125;
            let keys = bf16_array(
                &(0..12)
                    .map(|offset| base + offset as f32)
                    .collect::<Vec<_>>(),
                &[1, 2, 6],
            );
            let values = bf16_array(
                &[base - 1.0, base - 2.0, base - 3.0, base - 4.0],
                &[1, 2, 2],
            );
            let indices = bf16_array(
                &[
                    base + 6.0,
                    base + 7.0,
                    base + 8.0,
                    base + 9.0,
                    base + 10.0,
                    base + 11.0,
                ],
                &[1, 6],
            );
            expected_keys = ops::concatenate(&[&expected_keys, &keys], 0).unwrap();
            expected_values = ops::concatenate(&[&expected_values, &values], 0).unwrap();
            expected_indices = ops::concatenate(&[&expected_indices, &indices], 0).unwrap();
            state.append_history(keys, values, indices).unwrap();
            if [255, 256, 2047, 2048, 2049, 2050].contains(&(position + 1)) {
                assert_eq!(state.len(), position + 1);
                let (actual_keys, actual_values, actual_indices) = state.history().unwrap();
                assert_eq!(
                    actual_keys.to_vec_exact::<bf16>().unwrap(),
                    expected_keys.to_vec_exact::<bf16>().unwrap()
                );
                assert_eq!(
                    actual_values.to_vec_exact::<bf16>().unwrap(),
                    expected_values.to_vec_exact::<bf16>().unwrap()
                );
                assert_eq!(
                    actual_indices.to_vec_exact::<bf16>().unwrap(),
                    expected_indices.to_vec_exact::<bf16>().unwrap()
                );
                if position + 1 >= 2048 {
                    assert_eq!(state.keys.shape()[0] % 256, 0);
                    if state.keys.shape()[0] > position + 1 {
                        let spare = state.keys.try_index((position + 1)..).unwrap();
                        assert!(
                            spare
                                .to_vec_exact::<bf16>()
                                .unwrap()
                                .iter()
                                .all(|&value| value == bf16::ZERO)
                        );
                    }
                }
            }
        }
        let original = state.clone();
        let mut branch = state.clone();
        let base = 100.0_f32;
        branch
            .append_history(
                bf16_array(
                    &(0..12)
                        .map(|offset| base + offset as f32)
                        .collect::<Vec<_>>(),
                    &[1, 2, 6],
                ),
                bf16_array(
                    &[base - 1.0, base - 2.0, base - 3.0, base - 4.0],
                    &[1, 2, 2],
                ),
                bf16_array(
                    &[
                        base + 6.0,
                        base + 7.0,
                        base + 8.0,
                        base + 9.0,
                        base + 10.0,
                        base + 11.0,
                    ],
                    &[1, 6],
                ),
            )
            .unwrap();
        let (original_keys, _, _) = original.history().unwrap();
        let (branch_keys, _, _) = branch.history().unwrap();
        assert_eq!(
            original_keys.to_vec_exact::<bf16>().unwrap(),
            expected_keys.to_vec_exact::<bf16>().unwrap()
        );
        assert_ne!(
            branch_keys.to_vec_exact::<bf16>().unwrap(),
            original_keys.to_vec_exact::<bf16>().unwrap()
        );
    }

    #[test]
    fn rotary_chunk_matches_single_position_decode() {
        let mla = mini_mla(true);
        let x = bf16_array(&[0.25, -0.5, 0.75, 1.0], &[1, 4]);
        for position in 0..6 {
            let expected = mla.rotary(&x, position, true).unwrap();
            let actual = mla.rotary_chunk(&x, position, true).unwrap();
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "position={position}"
            );
        }
    }

    #[test]
    fn rotary_prefix_chunk_preserves_token_positions_across_heads() {
        let mla = mini_mla(true);
        let config = &mla.config;
        let x = bf16_array(
            &pattern(3 * 2 * 6, 5, 1),
            &[3, config.index_num_heads, config.index_head_dim],
        );
        let actual = mla.rotary_prefix_chunk(&x, 4).unwrap();
        for token in 0..3 {
            for head in 0..config.index_num_heads {
                let expected = mla
                    .rotary_prefix(&x.try_index((token, head)).unwrap(), 4 + token)
                    .unwrap();
                assert_eq!(
                    actual
                        .try_index((token, head))
                        .unwrap()
                        .to_vec_exact::<bf16>()
                        .unwrap(),
                    expected.to_vec_exact::<bf16>().unwrap(),
                    "token={token} head={head}"
                );
            }
        }
    }

    #[test]
    fn token_decode_grows_all_histories_and_switches_after_dense_limit() {
        let mla = mini_mla(false);
        let mut state = MlaState::new(&mla.config).unwrap();
        assert!(state.is_empty());
        assert_eq!(state.keys.shape(), [0, 2, 6]);
        assert_eq!(state.values.shape(), [0, 2, 2]);
        assert_eq!(state.index_keys.shape(), [0, 6]);

        for step in 1..=4 {
            let x = bf16_array(&[0.25, -0.5, 0.75, 1.0], &[4]);
            let output = mla.decode_token(&x, &mut state).unwrap();
            assert_eq!(output.shape(), [4]);
            assert_eq!(output.dtype(), Dtype::Bfloat16);
            assert_eq!(state.len(), step);
            assert_eq!(state.next_position(), step);
            assert_eq!(state.keys.shape(), [step, 2, 6]);
            assert_eq!(state.values.shape(), [step, 2, 2]);
            assert_eq!(state.index_keys.shape(), [step, 6]);
            if step <= 2 {
                assert_eq!(state.last_attention_mode, Some(AttentionMode::Dense));
                assert!(state.last_selected_indices.is_none());
            } else {
                assert_eq!(state.last_attention_mode, Some(AttentionMode::Sparse));
                let selected = state
                    .last_selected_indices
                    .as_ref()
                    .unwrap()
                    .to_vec_exact::<u32>()
                    .unwrap();
                assert_eq!(selected.len(), 2);
                assert_eq!(selected.iter().copied().collect::<BTreeSet<_>>().len(), 2);
                assert!(selected.into_iter().all(|index| index < step as u32));
            }
        }
    }

    fn test_tokens(count: usize) -> Vec<[f32; 4]> {
        (0..count)
            .map(|token| {
                std::array::from_fn(|dimension| {
                    round_bf16(((token * 5 + dimension * 3 + 2) % 17) as f32 * 0.125 - 0.75)
                })
            })
            .collect()
    }

    fn token_batch(tokens: &[[f32; 4]]) -> Array {
        let values = tokens
            .iter()
            .flat_map(|token| token.iter().copied())
            .collect::<Vec<_>>();
        bf16_array(&values, &[tokens.len() as i32, 4])
    }

    fn repeated_decode(mla: &Mla, tokens: &[[f32; 4]], state: &mut MlaState) -> Vec<Array> {
        tokens
            .iter()
            .map(|token| mla.decode_token(&bf16_array(token, &[4]), state).unwrap())
            .collect()
    }

    fn selected_indices(state: &MlaState) -> Option<BTreeSet<u32>> {
        state
            .last_selected_indices
            .as_ref()
            .map(|indices| indices.to_vec_exact::<u32>().unwrap().into_iter().collect())
    }

    fn assert_history_matches(actual: &MlaState, expected: &MlaState) {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.keys.shape(), expected.keys.shape());
        assert_eq!(actual.values.shape(), expected.values.shape());
        assert_eq!(actual.index_keys.shape(), expected.index_keys.shape());
        assert_close(&values(&actual.keys), &values(&expected.keys), 0.03125);
        assert_close(&values(&actual.values), &values(&expected.values), 0.0);
        assert_close(
            &values(&actual.index_keys),
            &values(&expected.index_keys),
            0.03125,
        );
        assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
        assert_eq!(selected_indices(actual), selected_indices(expected));
    }

    fn assert_history_identical(actual: &MlaState, expected: &MlaState) {
        assert_eq!(values(&actual.keys), values(&expected.keys));
        assert_eq!(values(&actual.values), values(&expected.values));
        assert_eq!(values(&actual.index_keys), values(&expected.index_keys));
        assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
        match (
            &actual.last_selected_indices,
            &expected.last_selected_indices,
        ) {
            (Some(actual), Some(expected)) => assert_eq!(
                actual.to_vec_exact::<u32>().unwrap(),
                expected.to_vec_exact::<u32>().unwrap()
            ),
            (None, None) => {}
            _ => panic!("attention mode and sparse selection differ"),
        }
    }

    fn assert_prefill_partitions_match_decode(
        mla: &Mla,
        prefix: &[[f32; 4]],
        tokens: &[[f32; 4]],
        partitions: &[&[usize]],
    ) {
        let mut initial = MlaState::new(&mla.config).unwrap();
        repeated_decode(mla, prefix, &mut initial);
        let mut expected_state = initial.clone();
        let expected = ops::stack(&repeated_decode(mla, tokens, &mut expected_state), 0).unwrap();

        for &partition in partitions {
            assert_eq!(partition.iter().sum::<usize>(), tokens.len());
            assert!(partition.iter().all(|&length| length > 0));
            let mut actual_state = initial.clone();
            let mut chunks = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let chunk = mla
                    .prefill_chunk(
                        &token_batch(&tokens[offset..offset + length]),
                        &mut actual_state,
                    )
                    .unwrap();
                assert_eq!(chunk.shape(), [length as i32, 4]);
                assert_eq!(chunk.dtype(), Dtype::Bfloat16);
                chunks.push(chunk);
                offset += length;
            }
            let actual = ops::concatenate(&chunks, 0).unwrap();
            assert_close(&values(&actual), &values(&expected), 0.0625);
            assert_history_matches(&actual_state, &expected_state);
        }
    }

    #[test]
    fn dense_prefill_matches_every_decode_row_and_final_history() {
        let mut config = mini_config();
        config.index_topk = 16;
        let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
        let tokens = test_tokens(6);

        assert_prefill_partitions_match_decode(&mla, &[], &tokens, &[&[6]]);

        let mut state = MlaState::new(&mla.config).unwrap();
        mla.prefill_chunk(&token_batch(&tokens), &mut state)
            .unwrap();
        assert_eq!(state.last_attention_mode, Some(AttentionMode::Dense));
        assert!(state.last_selected_indices.is_none());
    }

    #[test]
    fn mixed_dense_sparse_prefill_matches_decode_with_miniature_top_k() {
        let mla = mini_mla(true);
        let tokens = test_tokens(7);

        assert_prefill_partitions_match_decode(&mla, &[], &tokens, &[&[7]]);

        let mut state = MlaState::new(&mla.config).unwrap();
        mla.prefill_chunk(&token_batch(&tokens), &mut state)
            .unwrap();
        assert_eq!(state.last_attention_mode, Some(AttentionMode::Sparse));
        assert_eq!(selected_indices(&state).unwrap().len(), 2);
    }

    #[test]
    fn prefill_from_nonzero_prefix_matches_decode_rope_and_histories() {
        let mut config = mini_config();
        config.index_topk = 3;
        let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
        let tokens = test_tokens(8);

        assert_prefill_partitions_match_decode(&mla, &tokens[..3], &tokens[3..], &[&[5]]);
    }

    #[test]
    fn prefill_chunk_partitions_have_identical_outputs_and_final_state() {
        let mut config = mini_config();
        config.index_topk = 3;
        let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
        let tokens = test_tokens(8);

        assert_prefill_partitions_match_decode(
            &mla,
            &tokens[..1],
            &tokens[1..],
            &[&[7], &[1, 1, 1, 1, 1, 1, 1], &[2, 1, 3, 1]],
        );
    }

    #[test]
    fn fast_sdpa_preserves_mla_histories_and_ordered_dsa_indices() {
        let mut config = mini_config();
        config.num_heads = 32;
        config.qk_nope_head_dim = 128;
        config.qk_rope_head_dim = 64;
        config.v_head_dim = 128;
        config.index_topk = 3;
        let legacy = Mla::new(config, mini_weights(&config, true)).unwrap();
        let mut fast = legacy.clone();
        fast.attention_backend = AttentionBackend::FastSdpa;
        let tokens = test_tokens(8);
        let mut legacy_state = MlaState::new(&legacy.config).unwrap();
        let mut fast_state = MlaState::new(&fast.config).unwrap();

        for token in &tokens[..2] {
            let expected = legacy
                .decode_token(&bf16_array(token, &[4]), &mut legacy_state)
                .unwrap();
            let actual = fast
                .decode_token(&bf16_array(token, &[4]), &mut fast_state)
                .unwrap();
            assert_finite(&values(&actual));
            assert_close(&values(&actual), &values(&expected), 0.0625);
            assert_history_identical(&fast_state, &legacy_state);
        }

        for partition in [&[6][..], &[2, 1, 3][..], &[1, 1, 1, 1, 1, 1][..]] {
            let mut expected_state = legacy_state.clone();
            let mut actual_state = fast_state.clone();
            let mut expected_chunks = Vec::new();
            let mut actual_chunks = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let chunk = token_batch(&tokens[2 + offset..2 + offset + length]);
                expected_chunks.push(legacy.prefill_chunk(&chunk, &mut expected_state).unwrap());
                actual_chunks.push(fast.prefill_chunk(&chunk, &mut actual_state).unwrap());
                offset += length;
            }
            let expected = ops::concatenate(&expected_chunks, 0).unwrap();
            let actual = ops::concatenate(&actual_chunks, 0).unwrap();
            assert_finite(&values(&actual));
            assert_close(&values(&actual), &values(&expected), 0.0625);
            assert_history_identical(&actual_state, &expected_state);
            assert_eq!(
                actual_state.last_attention_mode,
                Some(AttentionMode::Sparse)
            );
        }
    }

    #[test]
    fn prefill_outputs_and_histories_are_invariant_to_chunk_suffixes() {
        let mla = mini_mla(true);
        let shared = test_tokens(4);
        let mut first = shared.clone();
        first.extend(test_tokens(2).into_iter().map(|mut token| {
            token[0] += 1.0;
            token
        }));
        let mut second = shared.clone();
        second.extend([[-2.0, 1.5, -1.25, 0.875], [1.75, -1.5, 0.625, -2.0]]);

        let mut first_state = MlaState::new(&mla.config).unwrap();
        let mut second_state = MlaState::new(&mla.config).unwrap();
        let first_output = mla
            .prefill_chunk(&token_batch(&first), &mut first_state)
            .unwrap();
        let second_output = mla
            .prefill_chunk(&token_batch(&second), &mut second_state)
            .unwrap();

        assert_close(
            &values(&first_output.try_index(0..4).unwrap()),
            &values(&second_output.try_index(0..4).unwrap()),
            0.0,
        );
        for (first, second) in [
            (&first_state.keys, &second_state.keys),
            (&first_state.values, &second_state.values),
            (&first_state.index_keys, &second_state.index_keys),
        ] {
            assert_close(
                &values(&first.try_index(0..4).unwrap()),
                &values(&second.try_index(0..4).unwrap()),
                0.0,
            );
        }
    }

    #[test]
    fn sparse_prefill_reselects_for_each_query() {
        let mla = mini_mla(true);
        let tokens = test_tokens(8);
        let mut prefill_state = MlaState::new(&mla.config).unwrap();
        let mut decode_state = MlaState::new(&mla.config).unwrap();
        let mut prefill_selections = BTreeSet::new();
        let mut decode_selections = BTreeSet::new();

        for token in tokens {
            let actual = mla
                .prefill_chunk(&token_batch(&[token]), &mut prefill_state)
                .unwrap();
            let expected = mla
                .decode_token(&bf16_array(&token, &[4]), &mut decode_state)
                .unwrap();
            assert_close(
                &values(&actual),
                &values(&expected.reshape(&[1, 4]).unwrap()),
                0.0625,
            );
            assert_history_matches(&prefill_state, &decode_state);
            if prefill_state.last_attention_mode == Some(AttentionMode::Sparse) {
                prefill_selections.insert(selected_indices(&prefill_state).unwrap());
                decode_selections.insert(selected_indices(&decode_state).unwrap());
            }
        }

        assert!(prefill_selections.len() > 1);
        assert_eq!(prefill_selections, decode_selections);
    }

    #[test]
    fn gigachat4_integration_shapes_match_config_and_decode_contract() {
        let config = MlaConfig::gigachat4();
        assert_eq!(config.hidden_size, 2560);
        assert_eq!(config.q_lora_rank, 1536);
        assert_eq!(config.kv_lora_rank, 512);
        assert_eq!(config.num_heads, 32);
        assert_eq!(config.qk_nope_head_dim, 128);
        assert_eq!(config.qk_rope_head_dim, 64);
        assert_eq!(config.qk_head_dim(), 192);
        assert_eq!(config.v_head_dim, 128);
        assert_eq!(config.index_num_heads, 64);
        assert_eq!(config.index_head_dim, 128);
        assert_eq!(config.index_rope_head_dim, 64);
        assert_eq!(config.index_topk, 2048);
        assert_eq!(config.attention_size(), 4096);

        let mla = Mla::new(config, mini_weights(&config, false)).unwrap();
        let state = MlaState::new(&mla.config).unwrap();
        assert_eq!(state.keys.shape(), [0, 32, 192]);
        assert_eq!(state.values.shape(), [0, 32, 128]);
        assert_eq!(state.index_keys.shape(), [0, 128]);
        assert_eq!(
            rank_scale(config.hidden_size, config.kv_lora_rank),
            5.0_f32.sqrt()
        );
    }
}
