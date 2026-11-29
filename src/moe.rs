use mlx_rs::{
    Array, Dtype,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn,
    ops::{
        self, GatherQmmOptions, QuantizationMode, QuantizedMatmulOptions,
        indexing::{NewAxis, TryIndexOp},
    },
    transforms,
};

use crate::ops::{Linear, Mlp, clipped_swiglu};

pub const EXPERTS_PER_TOKEN: usize = 8;
pub const ROUTED_SCALING_FACTOR: f32 = 2.5;
pub const OFFICIAL_ROUTER_EPSILON: f32 = 1e-20;

/// Selects between the legacy unguarded normalization and the official `1e-20` guard.
///
/// `Legacy` is the default to preserve `old/generate.py` numerics, including NaN weights
/// when every selected sigmoid score underflows to zero. `Official` follows the published
/// GigaChat4 implementation and produces zero weights for that case.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RouterEpsilon {
    #[default]
    Legacy,
    Official,
}

/// GigaChat4's bias-free router projection and selection-only correction bias.
#[derive(Debug, Clone)]
pub struct Router {
    /// Router weights stored as `[experts, hidden]`.
    pub weight: Array,
    pub e_score_correction_bias: Array,
    pub epsilon: RouterEpsilon,
}

impl Router {
    pub fn new(weight: Array, e_score_correction_bias: Array) -> Self {
        Self {
            weight,
            e_score_correction_bias,
            epsilon: RouterEpsilon::Legacy,
        }
    }

    pub fn with_epsilon(mut self, epsilon: RouterEpsilon) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Routes one token, retaining both device IDs and unmodified sigmoid scores.
    pub fn route(&self, x: &Array) -> Result<Routing> {
        let logits = x
            .as_dtype(Dtype::Float32)?
            .matmul(self.weight.as_dtype(Dtype::Float32)?.t())?;
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice =
            scores.add(self.e_score_correction_bias.as_dtype(Dtype::Float32)?)?;
        let partitioned = ops::argpartition(-scores_for_choice, (EXPERTS_PER_TOKEN - 1) as i32)?;
        let ids = partitioned.try_index(..EXPERTS_PER_TOKEN as i32)?;
        let selected_scores = ops::indexing::take_along_axis(&scores, &ids, 0)?;
        let denominator = selected_scores.sum_axis(-1, true)?;
        let weights = match self.epsilon {
            RouterEpsilon::Legacy => (selected_scores * ROUTED_SCALING_FACTOR) / denominator,
            RouterEpsilon::Official => {
                (selected_scores / (denominator + OFFICIAL_ROUTER_EPSILON)) * ROUTED_SCALING_FACTOR
            }
        };

        Ok(Routing {
            scores,
            ids,
            weights,
        })
    }

    /// Routes a `[tokens, hidden]` chunk without mixing expert axes across tokens.
    pub fn route_chunk(&self, x: &Array) -> Result<Routing> {
        if x.ndim() != 2 {
            return Err(Exception::custom(
                "router chunk input must have shape [tokens, hidden]",
            ));
        }
        let logits = x
            .as_dtype(Dtype::Float32)?
            .matmul(self.weight.as_dtype(Dtype::Float32)?.t())?;
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice =
            scores.add(self.e_score_correction_bias.as_dtype(Dtype::Float32)?)?;
        let partitioned =
            ops::argpartition_axis(-scores_for_choice, (EXPERTS_PER_TOKEN - 1) as i32, -1)?;
        let ids = partitioned.try_index((.., ..EXPERTS_PER_TOKEN as i32))?;
        let selected_scores = ops::indexing::take_along_axis(&scores, &ids, 1)?;
        let denominator = selected_scores.sum_axis(-1, true)?;
        let weights = match self.epsilon {
            RouterEpsilon::Legacy => (selected_scores * ROUTED_SCALING_FACTOR) / denominator,
            RouterEpsilon::Official => {
                (selected_scores / (denominator + OFFICIAL_ROUTER_EPSILON)) * ROUTED_SCALING_FACTOR
            }
        };

        Ok(Routing {
            scores,
            ids,
            weights,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Routing {
    /// Unbiased FP32 sigmoid scores for every routed expert.
    pub scores: Array,
    /// The eight selected device IDs, in legacy `argpartition` order.
    pub ids: Array,
    /// FP32 selected sigmoid scores normalized to a total scale of 2.5.
    pub weights: Array,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MoeBackend {
    Legacy,
    #[default]
    GatherQmm,
}

#[derive(Debug, Clone)]
struct GroupedLinear {
    weight: Array,
    scales: Array,
    biases: Array,
}

impl GroupedLinear {
    fn pack(experts: &[Mlp], projection: fn(&Mlp) -> &Linear) -> Result<Self> {
        let mut weights = Vec::with_capacity(experts.len());
        let mut scales = Vec::with_capacity(experts.len());
        let mut biases = Vec::with_capacity(experts.len());
        for expert in experts {
            match projection(expert) {
                Linear::AffineQ8 {
                    weight,
                    scales: expert_scales,
                    biases: expert_biases,
                } => {
                    weights.push(weight.clone());
                    scales.push(expert_scales.clone());
                    biases.push(expert_biases.clone());
                }
                Linear::Dense { .. } => {
                    return Err(Exception::custom(
                        "gather-qmm requires affine Q8 routed experts",
                    ));
                }
            }
        }
        let grouped = Self {
            weight: ops::stack(&weights, 0)?,
            scales: ops::stack(&scales, 0)?,
            biases: ops::stack(&biases, 0)?,
        };
        transforms::eval([&grouped.weight, &grouped.scales, &grouped.biases])?;
        Ok(grouped)
    }

    fn gather(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        sorted: bool,
    ) -> Result<Array> {
        Ok(ops::gather_qmm(
            x,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            GatherQmmOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
                lhs_indices,
                rhs_indices: Some(ids),
                sorted_indices: sorted,
            },
        )?)
    }

    fn forward_one(&self, x: &Array, id: i32) -> Result<Array> {
        Ok(ops::quantized_matmul(
            x,
            self.weight.try_index(id)?,
            self.scales.try_index(id)?,
            Some(&self.biases.try_index(id)?),
            QuantizedMatmulOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
            },
        )?)
    }
}

#[derive(Debug, Clone)]
struct GroupedExperts {
    gate_proj: GroupedLinear,
    up_proj: GroupedLinear,
    down_proj: GroupedLinear,
    zero_index: Array,
}

impl GroupedExperts {
    fn pack(experts: &[Mlp]) -> Result<Self> {
        Ok(Self {
            gate_proj: GroupedLinear::pack(experts, |expert| &expert.gate_proj)?,
            up_proj: GroupedLinear::pack(experts, |expert| &expert.up_proj)?,
            down_proj: GroupedLinear::pack(experts, |expert| &expert.down_proj)?,
            zero_index: Array::from_slice(&[0_u32], &[1]),
        })
    }

    fn forward_gather(&self, x: &Array, ids: &Array) -> Result<Array> {
        let input = x.reshape(&[1, 1, x.size() as i32])?;
        let gate = self
            .gate_proj
            .gather(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        let up = self
            .up_proj
            .gather(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        let hidden = clipped_swiglu(&gate, &up)?;
        let hidden = hidden.reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1])?;
        self.down_proj
            .gather(&hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn forward_gather_chunk(&self, x: &Array, ids: &Array) -> Result<(Array, Option<Array>)> {
        static SORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sorted =
            *SORTED.get_or_init(|| std::env::var("GIGA_MOE_PREFILL").as_deref() != Ok("unsorted"));
        self.forward_gather_chunk_ordered(x, ids, sorted)
    }

    fn forward_gather_chunk_ordered(
        &self,
        x: &Array,
        ids: &Array,
        sorted: bool,
    ) -> Result<(Array, Option<Array>)> {
        let tokens = x.shape()[0];
        let slots = tokens * EXPERTS_PER_TOKEN as i32;
        let input = x.reshape(&[tokens, 1, -1])?;
        let ids = ids.reshape(&[slots])?;
        let token_indices = Array::arange::<_, u32>(None, tokens, None)?;
        let token_indices = Array::repeat::<u32>(&token_indices, EXPERTS_PER_TOKEN as i32)?;
        let (ids, lhs_indices, restore) = if sorted {
            let order = ops::argsort_axis(&ids, 0)?;
            (
                ids.take_axis(&order, 0)?,
                token_indices.take_axis(&order, 0)?,
                Some(ops::argsort_axis(&order, 0)?),
            )
        } else {
            (ids, token_indices, None)
        };
        let gate = self
            .gate_proj
            .gather(&input, &ids, Some(&lhs_indices), sorted)?
            .reshape(&[slots, -1])?;
        let up = self
            .up_proj
            .gather(&input, &ids, Some(&lhs_indices), sorted)?
            .reshape(&[slots, -1])?;
        let hidden = clipped_swiglu(&gate, &up)?;
        let hidden = hidden.reshape(&[slots, 1, -1])?;
        let output = self.down_proj.gather(&hidden, &ids, None, sorted)?;
        match restore {
            Some(restore) => Ok((output.reshape(&[slots, -1])?, Some(restore))),
            None => Ok((
                output.reshape(&[tokens, EXPERTS_PER_TOKEN as i32, -1])?,
                None,
            )),
        }
    }

    #[cfg(test)]
    fn forward_gather_chunk_impl(&self, x: &Array, ids: &Array, sorted: bool) -> Result<Array> {
        let (output, restore) = self.forward_gather_chunk_ordered(x, ids, sorted)?;
        match restore {
            Some(restore) => output.take_axis(&restore, 0)?.reshape(&[
                x.shape()[0],
                EXPERTS_PER_TOKEN as i32,
                -1,
            ]),
            None => Ok(output),
        }
    }

    fn forward_selected(&self, x: &Array, host_ids: &[i32]) -> Result<Array> {
        let outputs = host_ids
            .iter()
            .map(|&id| {
                let gate = self.gate_proj.forward_one(x, id)?;
                let up = self.up_proj.forward_one(x, id)?;
                self.down_proj.forward_one(&clipped_swiglu(&gate, &up)?, id)
            })
            .collect::<Result<Vec<_>>>()?;
        ops::stack(&outputs, 0)
    }
}

fn reduce_sorted_experts(
    experts: &Array,
    restore: &Array,
    weights: &Array,
    tokens: i32,
) -> Result<Array> {
    let hidden = experts.shape()[1];
    let kernel = MetalKernel::new(
        "giga_moe_sorted_reduce",
        &["experts", "restore", "weights"],
        &["out"],
        r#"
#pragma METAL fp math_mode(safe)
threadgroup uint sources[4 * 8];
threadgroup float route_weights[4 * 8];
int row = thread_position_in_threadgroup.y;
int lane = thread_position_in_threadgroup.x;
int token = thread_position_in_grid.y;
if (lane < 8) {
    int slot = token * 8 + lane;
    sources[row * 8 + lane] = restore[slot];
    route_weights[row * 8 + lane] = weights[slot];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int column = thread_position_in_grid.x;
int slot = row * 8;
int source = sources[slot];
volatile float product = float(experts[source * H + column]) * route_weights[slot];
float total = product;
for (int i = 1; i < 8; ++i) {
    ++slot;
    source = sources[slot];
    volatile float next = float(experts[source * H + column]) * route_weights[slot];
    total = next + total;
}
out[token * H + column] = bfloat(total);
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each thread writes one output and only reads the selected expert rows.
        kernel.apply(
            &[experts, restore, weights],
            &[MetalKernelOutput {
                shape: vec![tokens, hidden],
                dtype: Dtype::Bfloat16,
            }],
            (hidden, tokens, 1),
            (32, 4, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![("H".into(), TemplateArg::Int(hidden))],
                ..Default::default()
            },
        )?
    };
    Ok(outputs.remove(0))
}

#[derive(Debug, Clone)]
enum ExpertStorage {
    Separate(Vec<Mlp>),
    Grouped(GroupedExperts),
}

/// Owns either individual experts or one evaluated expert-major Q8 stack per projection.
#[derive(Debug, Clone)]
pub struct RoutedExperts {
    storage: ExpertStorage,
}

impl RoutedExperts {
    pub fn new(experts: Vec<Mlp>) -> Self {
        Self {
            storage: ExpertStorage::Separate(experts),
        }
    }

    pub fn new_grouped(experts: Vec<Mlp>) -> Result<Self> {
        Ok(Self {
            storage: ExpertStorage::Grouped(GroupedExperts::pack(&experts)?),
        })
    }

    pub fn as_slice(&self) -> Option<&[Mlp]> {
        match &self.storage {
            ExpertStorage::Separate(experts) => Some(experts),
            ExpertStorage::Grouped(_) => None,
        }
    }

    fn forward_selected(&self, x: &Array, host_ids: &[i32]) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(experts) => {
                let outputs = host_ids
                    .iter()
                    .map(|&id| experts[id as usize].forward(x))
                    .collect::<Result<Vec<_>>>()?;
                ops::stack(&outputs, 0)
            }
            ExpertStorage::Grouped(experts) => experts.forward_selected(x, host_ids),
        }
    }

    fn forward_gather(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "gather-qmm dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather(x, ids),
        }
    }

    fn forward_gather_chunk(&self, x: &Array, ids: &Array) -> Result<(Array, Option<Array>)> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "gather-qmm dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_chunk(x, ids),
        }
    }
}

/// Eight selected routed experts plus GigaChat4's always-active shared expert.
#[derive(Debug, Clone)]
pub struct Moe {
    pub router: Router,
    pub experts: RoutedExperts,
    pub shared_expert: Mlp,
    backend: MoeBackend,
}

impl Moe {
    pub fn new(router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Self {
        Self {
            router,
            experts: RoutedExperts::new(experts),
            shared_expert,
            backend: MoeBackend::Legacy,
        }
    }

    pub fn new_grouped(router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Result<Self> {
        Ok(Self {
            router,
            experts: RoutedExperts::new_grouped(experts)?,
            shared_expert,
            backend: MoeBackend::GatherQmm,
        })
    }

    /// Executes one `[hidden]` token with the configured expert dispatch path.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let routing = self.router.route(x)?;
        let experts = match self.backend {
            MoeBackend::Legacy => {
                let host_ids = routing
                    .ids
                    .contiguous()?
                    .to_vec_cast::<i32>()
                    .map_err(|error| Exception::from(error.to_string().as_str()))?;
                self.experts.forward_selected(x, &host_ids)?
            }
            MoeBackend::GatherQmm => self.experts.forward_gather(x, &routing.ids)?,
        }
        .as_dtype(Dtype::Float32)?;
        let routed = experts
            .multiply(routing.weights.try_index((.., NewAxis))?)?
            .sum_axis(0, false)?
            .as_dtype(Dtype::Bfloat16)?;
        routed.add(self.shared_expert.forward(x)?)
    }

    /// Executes a `[tokens, hidden]` chunk and returns `[tokens, hidden]` in input order.
    pub fn forward_chunk(&self, x: &Array) -> Result<Array> {
        let routing = self.router.route_chunk(x)?;
        let tokens = x.shape()[0];
        let (experts, restore) = match self.backend {
            MoeBackend::Legacy => {
                let host_ids = routing
                    .ids
                    .contiguous()?
                    .to_vec_cast::<i32>()
                    .map_err(|error| Exception::from(error.to_string().as_str()))?;
                let outputs = (0..tokens)
                    .map(|token| {
                        let start = token as usize * EXPERTS_PER_TOKEN;
                        self.experts.forward_selected(
                            &x.try_index(token)?,
                            &host_ids[start..start + EXPERTS_PER_TOKEN],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                (ops::stack(&outputs, 0)?, None)
            }
            MoeBackend::GatherQmm => self.experts.forward_gather_chunk(x, &routing.ids)?,
        };
        let routed = match restore {
            Some(restore) => reduce_sorted_experts(&experts, &restore, &routing.weights, tokens)?,
            None => experts
                .as_dtype(Dtype::Float32)?
                .multiply(routing.weights.try_index((.., .., NewAxis))?)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Bfloat16)?,
        };
        routed.add(self.shared_expert.forward(x)?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use half::bf16;

    use super::*;
    use crate::ops::Linear;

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

    fn dense(weights: &[f32], shape: &[i32]) -> Linear {
        Linear::Dense {
            weight: bf16_array(weights, shape),
        }
    }

    fn pack_q8(values: &[u8]) -> Vec<u32> {
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| {
                u32::from(bytes[0])
                    | (u32::from(bytes[1]) << 8)
                    | (u32::from(bytes[2]) << 16)
                    | (u32::from(bytes[3]) << 24)
            })
            .collect()
    }

    fn q8_linear(seed: usize, rows: usize, inputs: usize) -> Linear {
        let quantized = (0..rows * inputs)
            .map(|index| ((index * 37 + seed * 61 + index / inputs * 29) % 256) as u8)
            .collect::<Vec<_>>();
        let groups = inputs / 64;
        let scales = (0..rows * groups)
            .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
            .collect::<Vec<_>>();
        let biases = (0..rows * groups)
            .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
            .collect::<Vec<_>>();
        Linear::AffineQ8 {
            weight: Array::from_slice(&pack_q8(&quantized), &[rows as i32, (inputs / 4) as i32]),
            scales: bf16_array(&scales, &[rows as i32, groups as i32]),
            biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        }
    }

    fn q8_mlp(seed: usize) -> Mlp {
        Mlp {
            gate_proj: q8_linear(seed * 3, 64, 64),
            up_proj: q8_linear(seed * 3 + 1, 64, 64),
            down_proj: q8_linear(seed * 3 + 2, 64, 64),
        }
    }

    fn q8_fixture(router_weight: Array, epsilon: RouterEpsilon) -> (Moe, Moe, Array) {
        let experts = (0..10).map(q8_mlp).collect::<Vec<_>>();
        let shared_expert = q8_mlp(11);
        let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let router = Router::new(router_weight, bias).with_epsilon(epsilon);
        let legacy = Moe::new(router.clone(), experts.clone(), shared_expert.clone());
        let grouped = Moe::new_grouped(router, experts, shared_expert).unwrap();
        let x = (0..64)
            .map(|index| (index % 17) as f32 * 0.125 - 1.0)
            .collect::<Vec<_>>();
        (legacy, grouped, bf16_array(&x, &[64]))
    }

    fn assert_same_bf16(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        assert_eq!(
            actual.to_vec_cast::<bf16>().unwrap(),
            expected.to_vec_cast::<bf16>().unwrap()
        );
    }

    fn assert_same_output(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                actual == expected || (actual.is_nan() && expected.is_nan()),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_same_f32(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_eq!(expected.dtype(), Dtype::Float32);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-6 || (actual.is_nan() && expected.is_nan()),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_chunk_route_matches_single(router: &Router, x: &Array) {
        let tokens = x.shape()[0];
        let actual = router.route_chunk(x).unwrap();
        assert_eq!(actual.scores.shape(), [tokens, 10]);
        assert_eq!(actual.ids.shape(), [tokens, EXPERTS_PER_TOKEN as i32]);
        assert_eq!(actual.weights.shape(), [tokens, EXPERTS_PER_TOKEN as i32]);
        for token in 0..tokens {
            let expected = router.route(&x.try_index(token).unwrap()).unwrap();
            assert_eq!(
                actual
                    .ids
                    .try_index(token)
                    .unwrap()
                    .to_vec_cast::<i32>()
                    .unwrap(),
                expected.ids.to_vec_cast::<i32>().unwrap()
            );
            assert_same_f32(&actual.scores.try_index(token).unwrap(), &expected.scores);
            assert_same_f32(&actual.weights.try_index(token).unwrap(), &expected.weights);
        }
    }

    fn assert_chunk_forward_matches_single(moe: &Moe, x: &Array) {
        let actual = moe.forward_chunk(x).unwrap();
        assert_eq!(actual.shape(), x.shape());
        let expected = (0..x.shape()[0])
            .map(|token| moe.forward(&x.try_index(token).unwrap()))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_same_output(&actual, &ops::stack(&expected, 0).unwrap());
    }

    fn router_with_bias(bias: f32) -> Router {
        let weight = (-4..=5).map(|logit| logit as f32).collect::<Vec<_>>();
        let mut correction_bias = vec![0.0; 10];
        correction_bias[0] = bias;
        Router::new(
            bf16_array(&weight, &[10, 1]),
            Array::from_slice(&correction_bias, &[10]),
        )
    }

    fn host_ids(routing: &Routing) -> Vec<i32> {
        routing
            .ids
            .contiguous()
            .unwrap()
            .to_vec_cast::<i32>()
            .unwrap()
    }

    fn selected_set(routing: &Routing) -> BTreeSet<i32> {
        host_ids(routing).into_iter().collect()
    }

    fn assert_f32_close(actual: &Array, expected: &[f32], tolerance: f32) {
        assert_eq!(actual.dtype(), Dtype::Float32);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_bf16_close(actual: &Array, expected: &[f32], max_ulps: i32) {
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let actual_bits = i32::from(bf16::from_f32(actual).to_bits());
            let expected_bits = i32::from(bf16::from_f32(expected).to_bits());
            assert!(
                (actual_bits - expected_bits).abs() <= max_ulps,
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn correction_bias_changes_top8_without_changing_sigmoid_scores() {
        let x = bf16_array(&[1.0], &[1]);
        let unbiased = router_with_bias(0.0).route(&x).unwrap();
        let corrected = router_with_bias(10.0).route(&x).unwrap();

        let expected_scores = (-4..=5)
            .map(|logit| 1.0 / (1.0 + (-(logit as f32)).exp()))
            .collect::<Vec<_>>();
        assert_f32_close(&unbiased.scores, &expected_scores, 2e-7);
        assert_f32_close(&corrected.scores, &expected_scores, 2e-7);
        assert_eq!(host_ids(&unbiased).len(), EXPERTS_PER_TOKEN);
        assert_eq!(host_ids(&corrected).len(), EXPERTS_PER_TOKEN);
        assert_eq!(selected_set(&unbiased), (2..=9).collect());
        assert_eq!(
            selected_set(&corrected),
            BTreeSet::from([0, 3, 4, 5, 6, 7, 8, 9])
        );
    }

    #[test]
    fn selected_weights_normalize_raw_scores_and_apply_scale_2_5() {
        let routing = router_with_bias(10.0)
            .route(&bf16_array(&[1.0], &[1]))
            .unwrap();
        let ids = host_ids(&routing);
        let raw_scores = (-4..=5)
            .map(|logit| 1.0 / (1.0 + (-(logit as f32)).exp()))
            .collect::<Vec<_>>();
        let selected = ids
            .iter()
            .map(|&id| raw_scores[id as usize])
            .collect::<Vec<_>>();
        let denominator = selected.iter().sum::<f32>();
        let expected = selected
            .iter()
            .map(|score| ROUTED_SCALING_FACTOR * score / denominator)
            .collect::<Vec<_>>();

        assert_f32_close(&routing.weights, &expected, 2e-6);
        let weights = routing.weights.to_vec_cast::<f32>().unwrap();
        assert!((weights.iter().sum::<f32>() - 2.5).abs() < 2e-6);
        let zero_index = ids.iter().position(|&id| id == 0).unwrap();
        assert!(weights[zero_index] < 0.01);
    }

    fn scaled_mlp(scale: f32) -> Mlp {
        Mlp {
            gate_proj: dense(&[1.0, 0.0, 0.0, 1.0], &[2, 2]),
            up_proj: dense(&[1.0, 0.0, 0.0, 1.0], &[2, 2]),
            down_proj: dense(&[scale, 0.0, 0.0, scale], &[2, 2]),
        }
    }

    fn reference_mlp(scale: f32) -> [f32; 2] {
        let hidden = [1.0_f32, 2.0].map(|value| {
            let silu = round_bf16(value / (1.0 + (-value).exp()));
            round_bf16(silu * value)
        });
        hidden.map(|value| round_bf16(round_bf16(scale) * value))
    }

    fn output_fixture() -> Moe {
        let experts = (0..10).map(|id| scaled_mlp(0.25 + id as f32 * 0.125));
        let mut correction_bias = [0.0; 10];
        correction_bias[0] = 10.0;
        let router_weight = (-4..=5)
            .flat_map(|logit| [logit as f32, 0.0])
            .collect::<Vec<_>>();
        let router = Router::new(
            bf16_array(&router_weight, &[10, 2]),
            Array::from_slice(&correction_bias, &[10]),
        );
        Moe::new(router, experts.collect(), scaled_mlp(-0.5))
    }

    #[test]
    fn moe_output_matches_cpu_reference_for_routed_and_shared_combine() {
        let moe = output_fixture();
        let x = bf16_array(&[1.0, 2.0], &[2]);
        let routing = moe.router.route(&x).unwrap();
        let ids = host_ids(&routing);
        let weights = routing.weights.to_vec_cast::<f32>().unwrap();

        let output = moe.forward(&x).unwrap();

        let mut expected_routed = [0.0_f32; 2];
        for (&id, &weight) in ids.iter().zip(&weights) {
            let scale = 0.25 + id as f32 * 0.125;
            let expert = reference_mlp(scale);
            for axis in 0..2 {
                expected_routed[axis] += expert[axis] * weight;
            }
        }
        let shared = reference_mlp(-0.5);
        let expected: [f32; 2] = std::array::from_fn(|axis| {
            round_bf16(round_bf16(expected_routed[axis]) + shared[axis])
        });
        assert_bf16_close(&output, &expected, 3);

        let unselected = reference_mlp(0.25 + 2.0 * 0.125);
        assert!(!ids.contains(&2));
        assert!(unselected[0] > 0.0);
    }

    #[test]
    fn gather_qmm_q8_output_matches_legacy_selected_experts() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (legacy, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);

        let expected = legacy.forward(&x).unwrap();
        let actual = grouped.forward(&x).unwrap();

        assert_same_bf16(&actual, &expected);
        assert_eq!(legacy.experts.as_slice().unwrap().len(), 10);
        assert!(grouped.experts.as_slice().is_none());
    }

    #[test]
    fn gather_qmm_preserves_extreme_legacy_and_official_routing() {
        for (input, epsilon, expect_nan) in [
            (-1000.0, RouterEpsilon::Legacy, true),
            (-1000.0, RouterEpsilon::Official, false),
            (1000.0, RouterEpsilon::Legacy, false),
            (1000.0, RouterEpsilon::Official, false),
        ] {
            let (legacy, grouped, _) =
                q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
            let x = bf16_array(&[input; 64], &[64]);

            let expected = legacy.forward(&x).unwrap();
            let actual = grouped.forward(&x).unwrap();
            let expected = expected.to_vec_cast::<f32>().unwrap();
            let actual = actual.to_vec_cast::<f32>().unwrap();
            if expect_nan {
                assert!(expected.iter().all(|value| value.is_nan()));
                assert!(actual.iter().all(|value| value.is_nan()));
            } else {
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn chunk_routing_matches_single_token_rows_for_t1_and_t3() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (_, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);
        assert_chunk_route_matches_single(&grouped.router, &x.reshape(&[1, 64]).unwrap());

        let values = (0..3 * 64)
            .map(|index| {
                let token = index / 64;
                ((index * 11 + token * 23) % 29) as f32 * 0.0625 - 0.875
            })
            .collect::<Vec<_>>();
        let chunk = bf16_array(&values, &[3, 64]);
        assert_chunk_route_matches_single(&grouped.router, &chunk);
    }

    #[test]
    fn chunk_forward_matches_single_token_rows_for_both_backends() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (legacy, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);
        let other = (0..64)
            .map(|index| ((index * 11 + 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let third = (0..64)
            .map(|index| ((index * 5 + 7) % 31) as f32 * 0.125 - 1.75)
            .collect::<Vec<_>>();
        let rows = [
            x.clone(),
            bf16_array(&other, &[64]),
            x.clone(),
            bf16_array(&third, &[64]),
        ];
        let chunk = ops::stack(&rows, 0).unwrap();
        let routing = grouped.router.route_chunk(&chunk).unwrap();
        assert_eq!(
            routing
                .ids
                .try_index(0)
                .unwrap()
                .to_vec_cast::<i32>()
                .unwrap(),
            routing
                .ids
                .try_index(2)
                .unwrap()
                .to_vec_cast::<i32>()
                .unwrap()
        );

        for moe in [&legacy, &grouped] {
            assert_chunk_forward_matches_single(moe, &x.reshape(&[1, 64]).unwrap());
            assert_chunk_forward_matches_single(moe, &chunk);
        }
        let ExpertStorage::Grouped(experts) = &grouped.experts.storage else {
            unreachable!()
        };
        let ids = grouped.router.route_chunk(&chunk).unwrap().ids;
        let expected = experts
            .forward_gather_chunk_impl(&chunk, &ids, false)
            .unwrap();
        let sorted = experts
            .forward_gather_chunk_impl(&chunk, &ids, true)
            .unwrap();
        assert_same_output(&sorted, &expected);
    }

    #[test]
    fn chunk_forward_preserves_extreme_policies_for_both_backends() {
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let (legacy, grouped, _) =
                q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
            let chunk = bf16_array(
                &[-1000.0, 1000.0, -1000.0]
                    .into_iter()
                    .flat_map(|value| [value; 64])
                    .collect::<Vec<_>>(),
                &[3, 64],
            );
            assert_chunk_route_matches_single(&grouped.router, &chunk);
            for moe in [&legacy, &grouped] {
                assert_chunk_forward_matches_single(moe, &chunk);
            }

            let output = grouped.forward_chunk(&chunk).unwrap();
            let output = output.to_vec_cast::<f32>().unwrap();
            for (row, values) in output.chunks_exact(64).enumerate() {
                if epsilon == RouterEpsilon::Legacy && row != 1 {
                    assert!(values.iter().all(|value| value.is_nan()));
                } else {
                    assert!(values.iter().all(|value| value.is_finite()));
                }
            }
        }
    }

    #[test]
    fn zero_input_produces_zero_moe_output() {
        let output = output_fixture()
            .forward(&bf16_array(&[0.0, 0.0], &[2]))
            .unwrap();

        assert_eq!(output.shape(), [2]);
        assert_eq!(output.to_vec_cast::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn official_epsilon_handles_zero_scores_while_legacy_default_preserves_nan() {
        let weight = bf16_array(&[1000.0; 10], &[10, 1]);
        let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let x = bf16_array(&[-1000.0], &[1]);
        let legacy = Router::new(weight.clone(), bias.clone());
        assert_eq!(legacy.epsilon, RouterEpsilon::Legacy);

        let legacy_routing = legacy.route(&x).unwrap();
        let official_routing = legacy
            .with_epsilon(RouterEpsilon::Official)
            .route(&x)
            .unwrap();

        assert!(
            legacy_routing.scores.to_vec_cast::<f32>().unwrap()[..EXPERTS_PER_TOKEN]
                .iter()
                .all(|&score| score == 0.0)
        );
        assert!(
            legacy_routing
                .weights
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|weight| weight.is_nan())
        );
        assert_eq!(
            official_routing.weights.to_vec_cast::<f32>().unwrap(),
            [0.0; EXPERTS_PER_TOKEN]
        );
    }

    #[test]
    fn saturated_one_scores_remain_finite_with_equal_extreme_weights() {
        let router = Router::new(
            bf16_array(&[1000.0; 10], &[10, 1]),
            Array::from_slice(&[0.0_f32; 10], &[10]),
        );
        let routing = router.route(&bf16_array(&[1000.0], &[1])).unwrap();

        assert!(
            routing.scores.to_vec_cast::<f32>().unwrap()[..EXPERTS_PER_TOKEN]
                .iter()
                .all(|&score| score == 1.0)
        );
        assert_f32_close(
            &routing.weights,
            &[2.5 / EXPERTS_PER_TOKEN as f32; EXPERTS_PER_TOKEN],
            0.0,
        );
    }
}
