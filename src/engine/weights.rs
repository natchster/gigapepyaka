use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use mlx_rs::{Array, Dtype};

use super::{
    Attention, AttentionKind, DecoderLayer, FeedForward, NextN, attention_kind,
    has_dense_feedforward,
};
use crate::{
    gdn::{GatedDeltaNet, GatedDeltaNetWeights},
    mla::{IndexerWeights, Mla, MlaConfig, MlaWeights},
    moe::{Moe, MoeBackend, Router},
    ops::{GatedNorm, Linear, Mlp},
    weights::WeightRepository,
};

pub(super) fn nextn_shared_weights_match(repository: &WeightRepository) -> Result<bool> {
    const PAIRS: [(&str, &str); 4] = [
        (
            "model.embed_tokens.weight",
            "model.layers.32.embed_tokens.weight",
        ),
        ("lm_head.weight", "model.layers.32.shared_head.head.weight"),
        ("lm_head.scales", "model.layers.32.shared_head.head.scales"),
        ("lm_head.biases", "model.layers.32.shared_head.head.biases"),
    ];
    for (target, draft) in PAIRS {
        let target = repository
            .tensor(target)
            .ok_or_else(|| anyhow!("missing target tensor '{target}'"))?;
        let draft = repository
            .tensor(draft)
            .ok_or_else(|| anyhow!("missing NextN tensor '{draft}'"))?;
        if target.metadata.dtype != draft.metadata.dtype
            || target.metadata.shape != draft.metadata.shape
            || target.data != draft.data
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn is_aliased_nextn_tensor(name: &str) -> bool {
    matches!(
        name,
        "model.layers.32.embed_tokens.weight"
            | "model.layers.32.shared_head.head.weight"
            | "model.layers.32.shared_head.head.scales"
            | "model.layers.32.shared_head.head.biases"
    )
}

#[derive(Debug)]
pub(super) struct WeightMap {
    pub(super) arrays: BTreeMap<String, Array>,
    pub(super) quantization_bits: u8,
}

impl WeightMap {
    pub(super) fn array(&mut self, name: &str) -> Result<Array> {
        self.arrays
            .remove(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}'"))
    }

    pub(super) fn linear(&mut self, prefix: &str) -> Result<Linear> {
        let weight = self.array(&format!("{prefix}.weight"))?;
        match weight.dtype() {
            Dtype::Bfloat16 => Ok(Linear::Dense { weight }),
            Dtype::Uint32 => Ok(Linear::Affine {
                weight,
                scales: self.array(&format!("{prefix}.scales"))?,
                biases: self.array(&format!("{prefix}.biases"))?,
                bits: self.quantization_bits,
            }),
            dtype => bail!("tensor '{prefix}.weight' has unsupported dtype {dtype:?}"),
        }
    }

    pub(super) fn gated_norm(&mut self, prefix: &str) -> Result<GatedNorm> {
        Ok(GatedNorm {
            weight: self.array(&format!("{prefix}.weight"))?,
            gate_up_projection: self.linear(&format!("{prefix}.gate_up_projection"))?,
            gate_down_projection: self.linear(&format!("{prefix}.gate_down_projection"))?,
        })
    }

    pub(super) fn mlp(&mut self, prefix: &str) -> Result<Mlp> {
        Ok(Mlp {
            gate_proj: self.linear(&format!("{prefix}.gate_proj"))?,
            up_proj: self.linear(&format!("{prefix}.up_proj"))?,
            down_proj: self.linear(&format!("{prefix}.down_proj"))?,
        })
    }

    pub(super) fn mla(&mut self, prefix: &str) -> Result<Mla> {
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

    pub(super) fn nextn(
        &mut self,
        target_embeddings: &Array,
        target_head: &Linear,
        alias_shared_weights: bool,
    ) -> Result<NextN> {
        let prefix = "model.layers.32";
        let attention = self.mla(&format!("{prefix}.self_attn"))?;
        let embeddings = if alias_shared_weights {
            target_embeddings.clone()
        } else {
            self.array(&format!("{prefix}.embed_tokens.weight"))?
        };
        let output_head = if alias_shared_weights {
            target_head.clone()
        } else {
            self.linear(&format!("{prefix}.shared_head.head"))?
        };
        Ok(NextN {
            embeddings,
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
            output_head,
        })
    }

    pub(super) fn decoder_layer(
        &mut self,
        index: usize,
        moe_backend: MoeBackend,
    ) -> Result<DecoderLayer> {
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
