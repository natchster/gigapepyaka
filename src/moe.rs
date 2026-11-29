use mlx_rs::{
    Array, Dtype,
    error::Result,
    nn,
    ops::{
        self,
        indexing::{NewAxis, TryIndexOp},
    },
};

use crate::ops::Mlp;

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

/// Isolates expert storage and dispatch so grouped expert-major weights can replace it later.
#[derive(Debug, Clone)]
pub struct RoutedExperts {
    experts: Vec<Mlp>,
}

impl RoutedExperts {
    pub fn new(experts: Vec<Mlp>) -> Self {
        Self { experts }
    }

    pub fn as_slice(&self) -> &[Mlp] {
        &self.experts
    }

    fn forward_selected(&self, x: &Array, host_ids: &[i32]) -> Result<Array> {
        let outputs = host_ids
            .iter()
            .map(|&id| self.experts[id as usize].forward(x))
            .collect::<Result<Vec<_>>>()?;
        ops::stack(&outputs, 0)
    }
}

/// Eight selected routed experts plus GigaChat4's always-active shared expert.
#[derive(Debug, Clone)]
pub struct Moe {
    pub router: Router,
    pub experts: RoutedExperts,
    pub shared_expert: Mlp,
}

impl Moe {
    pub fn new(router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Self {
        Self {
            router,
            experts: RoutedExperts::new(experts),
            shared_expert,
        }
    }

    /// Executes one `[hidden]` token with the legacy host-ID dispatch path.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let routing = self.router.route(x)?;
        let host_ids = routing
            .ids
            .contiguous()?
            .to_vec_cast::<i32>()
            .map_err(|error| mlx_rs::error::Exception::from(error.to_string().as_str()))?;
        let experts = self
            .experts
            .forward_selected(x, &host_ids)?
            .as_dtype(Dtype::Float32)?;
        let routed = experts
            .multiply(routing.weights.try_index((.., NewAxis))?)?
            .sum_axis(0, false)?
            .as_dtype(Dtype::Bfloat16)?;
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
