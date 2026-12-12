use std::{
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::weights::{WeightRepository, WeightRepositoryError};

const EXPECTED_MODEL_TYPE: &str = "gigachat4";
const EXPECTED_ARCHITECTURE: &str = "GigaChat4ForCausalLM";
const EXPECTED_HIDDEN_SIZE: usize = 2560;
const EXPECTED_VOCAB_SIZE: usize = 128_256;
const EXPECTED_LAYERS: usize = 32;
const EXPECTED_EXPERTS: usize = 192;
const EXPECTED_EXPERTS_PER_TOKEN: usize = 8;
const EXPECTED_SHARED_EXPERTS: usize = 1;
const EXPECTED_NEXTN_LAYERS: usize = 1;
const SUPPORTED_QUANT_BITS: [u8; 3] = [4, 6, 8];
const EXPECTED_QUANT_GROUP_SIZE: usize = 64;
const EXPECTED_QUANT_MODE: &str = "affine";
const TOKENIZER_FILES: [&str; 3] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

#[derive(Debug)]
pub struct ModelPackage {
    root: PathBuf,
    summary: ModelSummary,
    weights: WeightRepository,
}

impl ModelPackage {
    pub fn load(path: &Path) -> Result<Self, ModelPackageError> {
        if !path.exists() {
            return Err(ModelPackageError::MissingModelDirectory(path.to_owned()));
        }
        if !path.is_dir() {
            return Err(ModelPackageError::NotModelDirectory(path.to_owned()));
        }

        let root = fs::canonicalize(path).map_err(|source| ModelPackageError::Access {
            path: path.to_owned(),
            source,
        })?;
        let config: ModelConfig = read_json(&root.join("config.json"))?;
        config.validate()?;

        let weights = WeightRepository::load(&root)?;
        if let Some(mismatch) = weights
            .q8_triplets()
            .find(|triplet| triplet.bits != config.quantization.bits)
        {
            return Err(ModelPackageError::QuantizationTensorMismatch {
                tensor: mismatch.weight.clone(),
                expected: config.quantization.bits,
                actual: mismatch.bits,
            });
        }
        let shards = weights
            .shards()
            .map(|shard| ShardSummary {
                path: shard.path.clone(),
                size_bytes: shard.size_bytes,
            })
            .collect::<Vec<_>>();

        for file in TOKENIZER_FILES {
            require_regular_file(&root.join(file))?;
        }

        let total_shard_bytes = weights.mapped_bytes();
        let q8_weight_count = weights.q8_triplets().len();

        Ok(Self {
            root: root.clone(),
            summary: ModelSummary {
                model_path: root.display().to_string(),
                model_type: config.model_type,
                architecture: config.architectures[0].clone(),
                hidden_size: config.hidden_size,
                vocab_size: config.vocab_size,
                num_hidden_layers: config.num_hidden_layers,
                num_nextn_predict_layers: config.num_nextn_predict_layers,
                num_experts: config.num_experts,
                num_experts_per_tok: config.num_experts_per_tok,
                num_shared_experts: config.num_shared_experts,
                quantization: QuantizationSummary {
                    bits: config.quantization.bits,
                    group_size: config.quantization.group_size,
                    mode: config.quantization.mode,
                },
                shard_count: shards.len(),
                total_shard_bytes,
                tensor_count: weights.tensor_count(),
                mapped_bytes: weights.mapped_bytes(),
                q8_weight_count,
                shards,
                tokenizer_files: TOKENIZER_FILES.map(str::to_owned).to_vec(),
            },
            weights,
        })
    }

    pub fn summary(&self) -> &ModelSummary {
        &self.summary
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn weights(&self) -> &WeightRepository {
        &self.weights
    }
}

#[derive(Debug, Serialize)]
pub struct ModelSummary {
    pub model_path: String,
    pub model_type: String,
    pub architecture: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_shared_experts: usize,
    pub quantization: QuantizationSummary,
    pub shard_count: usize,
    pub total_shard_bytes: u64,
    pub tensor_count: usize,
    pub mapped_bytes: u64,
    pub q8_weight_count: usize,
    pub shards: Vec<ShardSummary>,
    pub tokenizer_files: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct QuantizationSummary {
    pub bits: u8,
    pub group_size: usize,
    pub mode: String,
}

#[derive(Debug, Serialize)]
pub struct ShardSummary {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct ModelConfig {
    model_type: String,
    architectures: Vec<String>,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_nextn_predict_layers: usize,
    #[serde(rename = "n_routed_experts")]
    num_experts: usize,
    num_experts_per_tok: usize,
    #[serde(rename = "n_shared_experts")]
    num_shared_experts: usize,
    quantization: QuantizationConfig,
}

impl ModelConfig {
    fn validate(&self) -> Result<(), ModelPackageError> {
        if self.model_type != EXPECTED_MODEL_TYPE {
            return Err(ModelPackageError::UnsupportedModelType {
                actual: self.model_type.clone(),
            });
        }
        if self.architectures.as_slice() != [EXPECTED_ARCHITECTURE] {
            return Err(ModelPackageError::UnsupportedArchitecture {
                actual: self.architectures.clone(),
            });
        }

        validate_dimension("hidden_size", self.hidden_size, EXPECTED_HIDDEN_SIZE)?;
        validate_dimension("vocab_size", self.vocab_size, EXPECTED_VOCAB_SIZE)?;
        validate_dimension("num_hidden_layers", self.num_hidden_layers, EXPECTED_LAYERS)?;
        validate_dimension("num_experts", self.num_experts, EXPECTED_EXPERTS)?;
        validate_dimension(
            "num_experts_per_tok",
            self.num_experts_per_tok,
            EXPECTED_EXPERTS_PER_TOKEN,
        )?;
        validate_dimension(
            "num_shared_experts",
            self.num_shared_experts,
            EXPECTED_SHARED_EXPERTS,
        )?;
        validate_dimension(
            "num_nextn_predict_layers",
            self.num_nextn_predict_layers,
            EXPECTED_NEXTN_LAYERS,
        )?;

        if !SUPPORTED_QUANT_BITS.contains(&self.quantization.bits)
            || self.quantization.group_size != EXPECTED_QUANT_GROUP_SIZE
            || self.quantization.mode != EXPECTED_QUANT_MODE
        {
            return Err(ModelPackageError::UnsupportedQuantization {
                bits: self.quantization.bits,
                group_size: self.quantization.group_size,
                mode: self.quantization.mode.clone(),
            });
        }

        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct QuantizationConfig {
    bits: u8,
    group_size: usize,
    mode: String,
}

fn validate_dimension(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), ModelPackageError> {
    if actual != expected {
        return Err(ModelPackageError::InvalidDimension {
            field,
            actual,
            expected,
        });
    }
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, ModelPackageError> {
    let data = fs::read(path).map_err(|source| ModelPackageError::ReadFile {
        path: path.to_owned(),
        source,
    })?;
    serde_json::from_slice(&data).map_err(|source| ModelPackageError::ParseJson {
        path: path.to_owned(),
        source,
    })
}

fn require_regular_file(path: &Path) -> Result<(), ModelPackageError> {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => Err(ModelPackageError::NotRegularFile(path.to_owned())),
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            Err(ModelPackageError::MissingRequiredFile(path.to_owned()))
        }
        Err(source) => Err(ModelPackageError::Access {
            path: path.to_owned(),
            source,
        }),
    }
}

#[derive(Debug, Error)]
pub enum ModelPackageError {
    #[error("model directory does not exist: {0}")]
    MissingModelDirectory(PathBuf),
    #[error("model path is not a directory: {0}")]
    NotModelDirectory(PathBuf),
    #[error("could not access {path}: {source}")]
    Access {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("could not read {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("could not parse {path}: {source}")]
    ParseJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported model_type '{actual}'; expected '{EXPECTED_MODEL_TYPE}'")]
    UnsupportedModelType { actual: String },
    #[error("unsupported architectures {actual:?}; expected ['{EXPECTED_ARCHITECTURE}']")]
    UnsupportedArchitecture { actual: Vec<String> },
    #[error("invalid {field}: expected {expected}, got {actual}")]
    InvalidDimension {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error(
        "unsupported quantization: expected bits=4, 6, or 8, group_size=64, mode=affine; got bits={bits}, group_size={group_size}, mode='{mode}'"
    )]
    UnsupportedQuantization {
        bits: u8,
        group_size: usize,
        mode: String,
    },
    #[error(
        "tensor '{tensor}' uses {actual}-bit packing but config.json declares {expected}-bit quantization"
    )]
    QuantizationTensorMismatch {
        tensor: String,
        expected: u8,
        actual: u8,
    },
    #[error("required model path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    #[error("required model file does not exist: {0}")]
    MissingRequiredFile(PathBuf),
    #[error(transparent)]
    Weights(#[from] WeightRepositoryError),
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn valid_config() -> Value {
        json!({
            "model_type": "gigachat4",
            "architectures": ["GigaChat4ForCausalLM"],
            "hidden_size": 2560,
            "vocab_size": 128256,
            "num_hidden_layers": 32,
            "num_nextn_predict_layers": 1,
            "n_routed_experts": 192,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "quantization": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            }
        })
    }

    fn write_model(root: &Path, config: &Value, shard_paths: &[&str]) {
        fs::create_dir_all(root).unwrap();
        fs::write(
            root.join("config.json"),
            serde_json::to_vec(config).unwrap(),
        )
        .unwrap();

        let weight_map = shard_paths
            .iter()
            .enumerate()
            .map(|(index, path)| (format!("weight.{index}"), json!(path)))
            .collect::<serde_json::Map<_, _>>();
        fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap(),
        )
        .unwrap();

        for file in TOKENIZER_FILES {
            fs::write(root.join(file), b"fixture").unwrap();
        }
    }

    fn write_bf16_shard(path: &Path, tensor_names: &[String]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for name in tensor_names {
            let start = data.len();
            data.extend_from_slice(&[0, 0]);
            header.insert(
                name.clone(),
                json!({
                    "dtype": "BF16",
                    "shape": [1],
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header);
        shard.extend_from_slice(&data);
        fs::write(path, shard).unwrap();
    }

    fn write_q8_shard(path: &Path) {
        let header = serde_json::to_vec(&json!({
            "layer.weight": {"dtype": "U32", "shape": [1, 16], "data_offsets": [0, 64]},
            "layer.scales": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [64, 66]},
            "layer.biases": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [66, 68]}
        }))
        .unwrap();
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header);
        shard.extend_from_slice(&vec![0; 68]);
        fs::write(path, shard).unwrap();
    }

    fn valid_model() -> TempDir {
        let temp = tempfile::tempdir().unwrap();
        let shard_paths = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ];
        write_model(temp.path(), &valid_config(), &shard_paths);
        for (index, shard) in shard_paths.iter().enumerate() {
            write_bf16_shard(&temp.path().join(shard), &[format!("weight.{index}")]);
        }
        temp
    }

    #[test]
    fn loads_valid_local_model() {
        let model = valid_model();

        let package = ModelPackage::load(model.path()).unwrap();
        let summary = package.summary();

        assert_eq!(summary.model_type, "gigachat4");
        assert_eq!(summary.architecture, "GigaChat4ForCausalLM");
        assert_eq!(summary.hidden_size, 2560);
        assert_eq!(summary.vocab_size, 128_256);
        assert_eq!(summary.num_hidden_layers, 32);
        assert_eq!(summary.num_experts, 192);
        assert_eq!(summary.num_experts_per_tok, 8);
        assert_eq!(summary.num_shared_experts, 1);
        assert_eq!(summary.shard_count, 2);
        let expected_bytes: u64 = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
        .iter()
        .map(|path| fs::metadata(model.path().join(path)).unwrap().len())
        .sum();
        assert_eq!(summary.total_shard_bytes, expected_bytes);
        assert_eq!(summary.mapped_bytes, expected_bytes);
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.q8_weight_count, 0);
        assert_eq!(package.weights().tensor("weight.0").unwrap().data, [0, 0]);
    }

    #[test]
    fn rejects_missing_model_directory() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing");

        let error = ModelPackage::load(&missing).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::MissingModelDirectory(path) if path == missing
        ));
    }

    #[test]
    fn rejects_unsupported_quantization() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = valid_config();
        config["quantization"]["bits"] = json!(3);
        write_model(temp.path(), &config, &["model.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::UnsupportedQuantization { bits: 3, .. }
        ));
    }

    #[test]
    fn rejects_quantization_config_tensor_mismatch() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = valid_config();
        config["quantization"]["bits"] = json!(4);
        write_model(temp.path(), &config, &["model.safetensors"]);
        fs::write(
            temp.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map": {
                    "layer.weight": "model.safetensors",
                    "layer.scales": "model.safetensors",
                    "layer.biases": "model.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        write_q8_shard(&temp.path().join("model.safetensors"));

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(
            matches!(
                error,
                ModelPackageError::QuantizationTensorMismatch {
                    expected: 4,
                    actual: 8,
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn rejects_traversing_shard_path() {
        let temp = tempfile::tempdir().unwrap();
        write_model(temp.path(), &valid_config(), &["../outside.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::Weights(WeightRepositoryError::InvalidShardPath { path })
                if path == "../outside.safetensors"
        ));
    }

    #[test]
    fn rejects_missing_shard() {
        let temp = tempfile::tempdir().unwrap();
        write_model(temp.path(), &valid_config(), &["missing.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::Weights(WeightRepositoryError::MissingShard(_))
        ));
    }
}
