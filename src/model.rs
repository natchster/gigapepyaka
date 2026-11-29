use std::{
    collections::BTreeSet,
    fs, io,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const EXPECTED_MODEL_TYPE: &str = "gigachat4";
const EXPECTED_ARCHITECTURE: &str = "GigaChat4ForCausalLM";
const EXPECTED_HIDDEN_SIZE: usize = 2560;
const EXPECTED_VOCAB_SIZE: usize = 128_256;
const EXPECTED_LAYERS: usize = 32;
const EXPECTED_EXPERTS: usize = 192;
const EXPECTED_EXPERTS_PER_TOKEN: usize = 8;
const EXPECTED_SHARED_EXPERTS: usize = 1;
const EXPECTED_NEXTN_LAYERS: usize = 1;
const EXPECTED_QUANT_BITS: u8 = 8;
const EXPECTED_QUANT_GROUP_SIZE: usize = 64;
const EXPECTED_QUANT_MODE: &str = "affine";
const TOKENIZER_FILES: [&str; 3] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

#[derive(Debug)]
pub struct ModelPackage {
    summary: ModelSummary,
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

        let index: ShardIndex = read_json(&root.join("model.safetensors.index.json"))?;
        let shards = validate_shards(&root, &index)?;

        for file in TOKENIZER_FILES {
            require_regular_file(&root.join(file))?;
        }

        let total_shard_bytes = shards.iter().try_fold(0_u64, |total, shard| {
            total
                .checked_add(shard.size_bytes)
                .ok_or(ModelPackageError::ShardSizeOverflow)
        })?;

        Ok(Self {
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
                shards,
                tokenizer_files: TOKENIZER_FILES.map(str::to_owned).to_vec(),
            },
        })
    }

    pub fn summary(&self) -> &ModelSummary {
        &self.summary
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

        if self.quantization.bits != EXPECTED_QUANT_BITS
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

#[derive(Debug, Deserialize)]
struct ShardIndex {
    weight_map: serde_json::Map<String, serde_json::Value>,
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

fn validate_shards(
    root: &Path,
    index: &ShardIndex,
) -> Result<Vec<ShardSummary>, ModelPackageError> {
    if index.weight_map.is_empty() {
        return Err(ModelPackageError::EmptyWeightMap);
    }

    let mut paths = BTreeSet::new();
    for value in index.weight_map.values() {
        let shard = value.as_str().ok_or(ModelPackageError::InvalidShardPath {
            path: value.to_string(),
        })?;
        if !is_safe_relative_path(shard) {
            return Err(ModelPackageError::InvalidShardPath {
                path: shard.to_owned(),
            });
        }
        paths.insert(shard.to_owned());
    }

    paths
        .into_iter()
        .map(|relative| {
            let path = root.join(&relative);
            if !path.exists() {
                return Err(ModelPackageError::MissingShard(path));
            }
            let canonical =
                fs::canonicalize(&path).map_err(|source| ModelPackageError::Access {
                    path: path.clone(),
                    source,
                })?;
            if !canonical.starts_with(root) {
                return Err(ModelPackageError::EscapingShard { path: relative });
            }
            let metadata =
                fs::metadata(&canonical).map_err(|source| ModelPackageError::Access {
                    path: canonical.clone(),
                    source,
                })?;
            if !metadata.is_file() {
                return Err(ModelPackageError::NotRegularFile(canonical));
            }
            Ok(ShardSummary {
                path: relative,
                size_bytes: metadata.len(),
            })
        })
        .collect()
}

fn is_safe_relative_path(path: &str) -> bool {
    let path = Path::new(path);
    !path.as_os_str().is_empty()
        && path.is_relative()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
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
        "unsupported quantization: expected bits=8, group_size=64, mode=affine; got bits={bits}, group_size={group_size}, mode='{mode}'"
    )]
    UnsupportedQuantization {
        bits: u8,
        group_size: usize,
        mode: String,
    },
    #[error("model.safetensors.index.json has an empty weight_map")]
    EmptyWeightMap,
    #[error("invalid shard path '{path}': expected a non-traversing relative path")]
    InvalidShardPath { path: String },
    #[error("shard escapes the model directory: {path}")]
    EscapingShard { path: String },
    #[error("model shard does not exist: {0}")]
    MissingShard(PathBuf),
    #[error("required model path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    #[error("required model file does not exist: {0}")]
    MissingRequiredFile(PathBuf),
    #[error("total shard size exceeds u64")]
    ShardSizeOverflow,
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

    fn valid_model() -> TempDir {
        let temp = tempfile::tempdir().unwrap();
        write_model(
            temp.path(),
            &valid_config(),
            &[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        );
        fs::write(temp.path().join("model-00001-of-00002.safetensors"), b"abc").unwrap();
        fs::write(
            temp.path().join("model-00002-of-00002.safetensors"),
            b"defgh",
        )
        .unwrap();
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
        assert_eq!(summary.total_shard_bytes, 8);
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
        config["quantization"]["bits"] = json!(4);
        write_model(temp.path(), &config, &["model.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::UnsupportedQuantization { bits: 4, .. }
        ));
    }

    #[test]
    fn rejects_traversing_shard_path() {
        let temp = tempfile::tempdir().unwrap();
        write_model(temp.path(), &valid_config(), &["../outside.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            ModelPackageError::InvalidShardPath { path } if path == "../outside.safetensors"
        ));
    }

    #[test]
    fn rejects_missing_shard() {
        let temp = tempfile::tempdir().unwrap();
        write_model(temp.path(), &valid_config(), &["missing.safetensors"]);

        let error = ModelPackage::load(temp.path()).unwrap_err();

        assert!(matches!(error, ModelPackageError::MissingShard(_)));
    }
}
