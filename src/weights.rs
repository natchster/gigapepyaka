use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    marker::PhantomData,
    ops::Range,
    path::{Component, Path, PathBuf},
};

use memmap2::Mmap;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, Visitor},
};
use thiserror::Error;

const AFFINE_GROUP_SIZE: usize = 64;
const SUPPORTED_AFFINE_BITS: [usize; 3] = [4, 6, 8];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    #[serde(rename = "BOOL")]
    Bool,
    #[serde(rename = "I8")]
    I8,
    #[serde(rename = "U8")]
    U8,
    #[serde(rename = "I16")]
    I16,
    #[serde(rename = "U16")]
    U16,
    #[serde(rename = "I32")]
    I32,
    #[serde(rename = "U32")]
    U32,
    #[serde(rename = "I64")]
    I64,
    #[serde(rename = "U64")]
    U64,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
    #[serde(rename = "F8_E8M0")]
    F8E8M0,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "F64")]
    F64,
}

impl DType {
    pub const fn byte_width(self) -> u64 {
        match self {
            Self::Bool | Self::I8 | Self::U8 | Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMetadata {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard: String,
    pub data_offsets: [u64; 2],
    shard_index: usize,
    mapped_range: Range<usize>,
}

impl TensorMetadata {
    pub fn byte_len(&self) -> u64 {
        self.data_offsets[1] - self.data_offsets[0]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub metadata: &'a TensorMetadata,
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct Q8TripletMetadata {
    pub weight: String,
    pub scales: String,
    pub biases: String,
    pub output_features: usize,
    pub input_features: usize,
    pub groups_per_row: usize,
    pub bits: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct Q8WeightView<'a> {
    pub metadata: &'a Q8TripletMetadata,
    pub weight: TensorView<'a>,
    pub scales: TensorView<'a>,
    pub biases: TensorView<'a>,
}

#[derive(Debug)]
struct MappedShard {
    metadata: ShardMetadata,
    mapping: Mmap,
}

#[derive(Debug, Clone)]
pub struct ShardMetadata {
    pub path: String,
    pub size_bytes: u64,
    pub tensor_count: usize,
}

#[derive(Debug)]
pub struct WeightRepository {
    shards: Vec<MappedShard>,
    tensors: BTreeMap<String, TensorMetadata>,
    q8_triplets: BTreeMap<String, Q8TripletMetadata>,
    mapped_bytes: u64,
}

impl WeightRepository {
    pub fn load_single_file(path: &Path) -> Result<Self, WeightRepositoryError> {
        let root = path
            .parent()
            .ok_or_else(|| WeightRepositoryError::InvalidShardPath {
                path: path.display().to_string(),
            })?;
        let root = fs::canonicalize(root).map_err(|source| WeightRepositoryError::Access {
            path: root.to_owned(),
            source,
        })?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| WeightRepositoryError::InvalidShardPath {
                path: path.display().to_string(),
            })?;
        if !is_safe_relative_path(name) || Path::new(name).components().count() != 1 {
            return Err(WeightRepositoryError::InvalidShardPath {
                path: path.display().to_string(),
            });
        }
        let (shard, shard_tensors) = map_shard(&root, name, 0)?;
        let mut tensors = BTreeMap::new();
        for tensor in shard_tensors {
            tensors.insert(tensor.name.clone(), tensor);
        }
        let q8_triplets = validate_q8_triplets(&tensors)?;
        Ok(Self {
            mapped_bytes: shard.metadata.size_bytes,
            shards: vec![shard],
            tensors,
            q8_triplets,
        })
    }

    pub fn load(model_root: &Path) -> Result<Self, WeightRepositoryError> {
        let root =
            fs::canonicalize(model_root).map_err(|source| WeightRepositoryError::Access {
                path: model_root.to_owned(),
                source,
            })?;
        let index_path = root.join("model.safetensors.index.json");
        let index: ShardIndex = read_json(&index_path)?;
        if index.weight_map.is_empty() {
            return Err(WeightRepositoryError::EmptyWeightMap);
        }

        let mut shard_paths = BTreeSet::new();
        for value in index.weight_map.values() {
            let shard = value
                .as_str()
                .ok_or_else(|| WeightRepositoryError::InvalidShardPath {
                    path: value.to_string(),
                })?;
            if !is_safe_relative_path(shard) {
                return Err(WeightRepositoryError::InvalidShardPath {
                    path: shard.to_owned(),
                });
            }
            shard_paths.insert(shard.to_owned());
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors: BTreeMap<String, TensorMetadata> = BTreeMap::new();
        let mut mapped_bytes = 0_u64;

        for relative in shard_paths {
            let shard_index = shards.len();
            let (shard, shard_tensors) = map_shard(&root, &relative, shard_index)?;
            mapped_bytes = mapped_bytes
                .checked_add(shard.metadata.size_bytes)
                .ok_or(WeightRepositoryError::MappedSizeOverflow)?;

            for tensor in shard_tensors {
                if let Some(previous) = tensors.get(&tensor.name) {
                    return Err(WeightRepositoryError::DuplicateTensor {
                        tensor: tensor.name,
                        first_shard: previous.shard.clone(),
                        second_shard: relative,
                    });
                }
                tensors.insert(tensor.name.clone(), tensor);
            }
            shards.push(shard);
        }

        validate_index_relationships(&index, &tensors)?;
        let q8_triplets = validate_q8_triplets(&tensors)?;

        Ok(Self {
            shards,
            tensors,
            q8_triplets,
            mapped_bytes,
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.mapped_bytes
    }

    pub fn shards(&self) -> impl ExactSizeIterator<Item = &ShardMetadata> {
        self.shards.iter().map(|shard| &shard.metadata)
    }

    pub fn tensor_metadata(&self, name: &str) -> Option<&TensorMetadata> {
        self.tensors.get(name)
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let metadata = self.tensors.get(name)?;
        let mapping = &self.shards[metadata.shard_index].mapping;
        Some(TensorView {
            metadata,
            data: &mapping[metadata.mapped_range.clone()],
        })
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = TensorView<'_>> {
        self.tensors.keys().map(|name| {
            self.tensor(name)
                .expect("repository tensor must remain mapped")
        })
    }

    pub fn q8_triplet(&self, weight_name: &str) -> Option<&Q8TripletMetadata> {
        self.q8_triplets.get(weight_name)
    }

    pub fn q8_triplets(&self) -> impl ExactSizeIterator<Item = &Q8TripletMetadata> {
        self.q8_triplets.values()
    }

    pub fn q8_weight(&self, weight_name: &str) -> Option<Q8WeightView<'_>> {
        let metadata = self.q8_triplets.get(weight_name)?;
        Some(Q8WeightView {
            metadata,
            weight: self.tensor(&metadata.weight)?,
            scales: self.tensor(&metadata.scales)?,
            biases: self.tensor(&metadata.biases)?,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardIndex {
    #[serde(deserialize_with = "deserialize_unique_map")]
    weight_map: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    metadata: Option<IndexMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct IndexMetadata {
    total_size: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensor {
    dtype: DType,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug)]
struct SafeTensorsHeader {
    tensors: BTreeMap<String, RawTensor>,
}

impl<'de> Deserialize<'de> for SafeTensorsHeader {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = SafeTensorsHeader;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a SafeTensors header object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut tensors = BTreeMap::new();
                let mut has_metadata = false;
                while let Some(name) = map.next_key::<String>()? {
                    if name == "__metadata__" {
                        if has_metadata {
                            return Err(de::Error::custom("duplicate __metadata__ entry"));
                        }
                        has_metadata = true;
                        map.next_value::<Option<BTreeMap<String, String>>>()?;
                    } else {
                        if tensors.contains_key(&name) {
                            return Err(de::Error::custom(format!(
                                "duplicate tensor entry '{name}'"
                            )));
                        }
                        let tensor = map.next_value::<RawTensor>()?;
                        tensors.insert(name, tensor);
                    }
                }
                Ok(SafeTensorsHeader { tensors })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn deserialize_unique_map<'de, D, T>(deserializer: D) -> Result<BTreeMap<String, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct UniqueMapVisitor<T>(PhantomData<T>);

    impl<'de, T> Visitor<'de> for UniqueMapVisitor<T>
    where
        T: Deserialize<'de>,
    {
        type Value = BTreeMap<String, T>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("an object with unique string keys")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut values = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, T>()? {
                if values.insert(key.clone(), value).is_some() {
                    return Err(de::Error::custom(format!(
                        "duplicate weight_map entry '{key}'"
                    )));
                }
            }
            Ok(values)
        }
    }

    deserializer.deserialize_map(UniqueMapVisitor(PhantomData))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, WeightRepositoryError> {
    let data = fs::read(path).map_err(|source| WeightRepositoryError::ReadFile {
        path: path.to_owned(),
        source,
    })?;
    serde_json::from_slice(&data).map_err(|source| WeightRepositoryError::ParseJson {
        path: path.to_owned(),
        source,
    })
}

fn map_shard(
    root: &Path,
    relative: &str,
    shard_index: usize,
) -> Result<(MappedShard, Vec<TensorMetadata>), WeightRepositoryError> {
    let path = root.join(relative);
    let canonical = fs::canonicalize(&path).map_err(|source| {
        if source.kind() == io::ErrorKind::NotFound {
            WeightRepositoryError::MissingShard(path.clone())
        } else {
            WeightRepositoryError::Access {
                path: path.clone(),
                source,
            }
        }
    })?;
    if !canonical.starts_with(root) {
        return Err(WeightRepositoryError::EscapingShard {
            path: relative.to_owned(),
        });
    }

    let file = File::open(&canonical).map_err(|source| WeightRepositoryError::Access {
        path: canonical.clone(),
        source,
    })?;
    let file_metadata = file
        .metadata()
        .map_err(|source| WeightRepositoryError::Access {
            path: canonical.clone(),
            source,
        })?;
    if !file_metadata.is_file() {
        return Err(WeightRepositoryError::NotRegularFile(canonical));
    }
    let file_len = file_metadata.len();
    if file_len < 8 {
        return Err(WeightRepositoryError::FileTooShort {
            path: canonical,
            size: file_len,
        });
    }
    let mapped_len =
        usize::try_from(file_len).map_err(|_| WeightRepositoryError::FileTooLarge {
            path: canonical.clone(),
            size: file_len,
        })?;

    // SAFETY: the file is opened read-only and the mapping is retained for all tensor views.
    let mapping = unsafe { Mmap::map(&file) }.map_err(|source| WeightRepositoryError::MapFile {
        path: canonical.clone(),
        source,
    })?;
    let header_len = u64::from_le_bytes(mapping[0..8].try_into().expect("eight-byte prefix"));
    let data_start = 8_u64.checked_add(header_len).ok_or_else(|| {
        WeightRepositoryError::HeaderOffsetOverflow {
            path: canonical.clone(),
            header_len,
        }
    })?;
    if data_start > file_len {
        return Err(WeightRepositoryError::HeaderOutOfBounds {
            path: canonical,
            header_len,
            file_len,
        });
    }
    let data_start_usize =
        usize::try_from(data_start).map_err(|_| WeightRepositoryError::HeaderOffsetOverflow {
            path: canonical.clone(),
            header_len,
        })?;
    let header: SafeTensorsHeader =
        serde_json::from_slice(&mapping[8..data_start_usize]).map_err(|source| {
            WeightRepositoryError::ParseHeader {
                path: canonical.clone(),
                source,
            }
        })?;
    if header.tensors.is_empty() {
        return Err(WeightRepositoryError::EmptyShard { path: canonical });
    }

    let data_len = file_len - data_start;
    let mut tensors = Vec::with_capacity(header.tensors.len());
    let mut ranges = Vec::with_capacity(header.tensors.len());
    for (name, raw) in header.tensors {
        let shape = raw
            .shape
            .iter()
            .map(|&dimension| {
                usize::try_from(dimension).map_err(|_| WeightRepositoryError::TensorSizeOverflow {
                    tensor: name.clone(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let elements = raw
            .shape
            .iter()
            .try_fold(1_u64, |product, &dimension| product.checked_mul(dimension));
        let expected_len = elements
            .and_then(|count| count.checked_mul(raw.dtype.byte_width()))
            .ok_or_else(|| WeightRepositoryError::TensorSizeOverflow {
                tensor: name.clone(),
            })?;
        let [start, end] = raw.data_offsets;
        let actual_len =
            end.checked_sub(start)
                .ok_or_else(|| WeightRepositoryError::InvalidDataOffsets {
                    tensor: name.clone(),
                    start,
                    end,
                })?;
        if actual_len != expected_len {
            return Err(WeightRepositoryError::TensorDataLengthMismatch {
                tensor: name,
                expected: expected_len,
                actual: actual_len,
            });
        }
        if end > data_len {
            return Err(WeightRepositoryError::TensorOutOfBounds {
                tensor: name,
                end,
                data_len,
            });
        }
        let absolute_start = data_start
            .checked_add(start)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| WeightRepositoryError::TensorOffsetOverflow {
                tensor: name.clone(),
            })?;
        let absolute_end = data_start
            .checked_add(end)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| WeightRepositoryError::TensorOffsetOverflow {
                tensor: name.clone(),
            })?;
        debug_assert!(absolute_end <= mapped_len);
        ranges.push((start, end, name.clone()));
        tensors.push(TensorMetadata {
            name,
            dtype: raw.dtype,
            shape,
            shard: relative.to_owned(),
            data_offsets: [start, end],
            shard_index,
            mapped_range: absolute_start..absolute_end,
        });
    }

    ranges.sort_by_key(|&(start, end, _)| (start, end));
    let mut expected_start = 0_u64;
    for (start, end, name) in ranges {
        if start != expected_start {
            return Err(WeightRepositoryError::NonContiguousTensorData {
                path: canonical,
                tensor: name,
                expected_start,
                actual_start: start,
            });
        }
        expected_start = end;
    }
    if expected_start != data_len {
        return Err(WeightRepositoryError::UnreferencedTensorData {
            path: canonical,
            expected_end: data_len,
            actual_end: expected_start,
        });
    }

    let metadata = ShardMetadata {
        path: relative.to_owned(),
        size_bytes: file_len,
        tensor_count: tensors.len(),
    };
    Ok((MappedShard { metadata, mapping }, tensors))
}

fn validate_index_relationships(
    index: &ShardIndex,
    tensors: &BTreeMap<String, TensorMetadata>,
) -> Result<(), WeightRepositoryError> {
    for (name, tensor) in tensors {
        let expected_shard = index
            .weight_map
            .get(name)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| WeightRepositoryError::UnexpectedTensor {
                tensor: name.clone(),
                shard: tensor.shard.clone(),
            })?;
        if expected_shard != tensor.shard {
            return Err(WeightRepositoryError::IndexShardMismatch {
                tensor: name.clone(),
                expected: expected_shard.to_owned(),
                actual: tensor.shard.clone(),
            });
        }
    }
    for (name, value) in &index.weight_map {
        if !tensors.contains_key(name) {
            return Err(WeightRepositoryError::MissingIndexedTensor {
                tensor: name.clone(),
                shard: value.as_str().unwrap_or("<invalid>").to_owned(),
            });
        }
    }

    if let Some(metadata) = &index.metadata {
        let actual = tensors
            .values()
            .try_fold(0_u64, |total, tensor| total.checked_add(tensor.byte_len()));
        let actual = actual.ok_or(WeightRepositoryError::TensorTotalSizeOverflow)?;
        if actual != metadata.total_size {
            return Err(WeightRepositoryError::IndexTotalSizeMismatch {
                expected: metadata.total_size,
                actual,
            });
        }
    }
    Ok(())
}

fn validate_q8_triplets(
    tensors: &BTreeMap<String, TensorMetadata>,
) -> Result<BTreeMap<String, Q8TripletMetadata>, WeightRepositoryError> {
    let mut triplets = BTreeMap::new();
    for (name, weight) in tensors {
        if weight.dtype != DType::U32 || !name.ends_with(".weight") {
            continue;
        }
        let [output_features, packed_input_features] = weight.shape.as_slice() else {
            return Err(WeightRepositoryError::InvalidQ8WeightShape {
                tensor: name.clone(),
                shape: weight.shape.clone(),
            });
        };
        let base = name.strip_suffix(".weight").expect("affine weight suffix");
        let scales = format!("{base}.scales");
        let biases = format!("{base}.biases");
        for companion in [&scales, &biases] {
            let tensor = tensors.get(companion).ok_or_else(|| {
                WeightRepositoryError::MissingQ8Companion {
                    weight: name.clone(),
                    companion: companion.clone(),
                }
            })?;
            if tensor.dtype != DType::Bf16 {
                return Err(WeightRepositoryError::Q8CompanionDType {
                    tensor: companion.clone(),
                    expected: DType::Bf16,
                    actual: tensor.dtype,
                });
            }
        }
        let mut validated = None;
        for bits in SUPPORTED_AFFINE_BITS {
            let numerator = packed_input_features.checked_mul(32).ok_or_else(|| {
                WeightRepositoryError::InvalidQ8WeightShape {
                    tensor: name.clone(),
                    shape: weight.shape.clone(),
                }
            })?;
            if numerator % bits != 0 {
                continue;
            }
            let input_features = numerator / bits;
            if input_features == 0 || input_features % AFFINE_GROUP_SIZE != 0 {
                continue;
            }
            let groups_per_row = input_features / AFFINE_GROUP_SIZE;
            let expected_shape = [*output_features, groups_per_row];
            if validate_q8_companion(tensors, name, &scales, &expected_shape).is_ok()
                && validate_q8_companion(tensors, name, &biases, &expected_shape).is_ok()
            {
                validated = Some((bits, input_features, groups_per_row));
                break;
            }
        }
        let Some((bits, input_features, groups_per_row)) = validated else {
            let input_features = packed_input_features * 4;
            if input_features % AFFINE_GROUP_SIZE == 0 {
                let expected_shape = [*output_features, input_features / AFFINE_GROUP_SIZE];
                validate_q8_companion(tensors, name, &scales, &expected_shape)?;
                validate_q8_companion(tensors, name, &biases, &expected_shape)?;
            }
            return Err(WeightRepositoryError::InvalidQ8WeightShape {
                tensor: name.clone(),
                shape: weight.shape.clone(),
            });
        };
        triplets.insert(
            name.clone(),
            Q8TripletMetadata {
                weight: name.clone(),
                scales,
                biases,
                output_features: *output_features,
                input_features,
                groups_per_row,
                bits: bits as u8,
            },
        );
    }

    for name in tensors.keys() {
        let base = name
            .strip_suffix(".scales")
            .or_else(|| name.strip_suffix(".biases"));
        if let Some(base) = base {
            let weight = format!("{base}.weight");
            if !triplets.contains_key(&weight) {
                return Err(WeightRepositoryError::OrphanQ8Companion {
                    tensor: name.clone(),
                    weight,
                });
            }
        }
    }
    Ok(triplets)
}

fn validate_q8_companion(
    tensors: &BTreeMap<String, TensorMetadata>,
    weight: &str,
    companion: &str,
    expected_shape: &[usize],
) -> Result<(), WeightRepositoryError> {
    let tensor =
        tensors
            .get(companion)
            .ok_or_else(|| WeightRepositoryError::MissingQ8Companion {
                weight: weight.to_owned(),
                companion: companion.to_owned(),
            })?;
    if tensor.dtype != DType::Bf16 {
        return Err(WeightRepositoryError::Q8CompanionDType {
            tensor: companion.to_owned(),
            expected: DType::Bf16,
            actual: tensor.dtype,
        });
    }
    if tensor.shape != expected_shape {
        return Err(WeightRepositoryError::Q8CompanionShape {
            tensor: companion.to_owned(),
            expected: expected_shape.to_vec(),
            actual: tensor.shape.clone(),
        });
    }
    Ok(())
}

fn is_safe_relative_path(path: &str) -> bool {
    let path = Path::new(path);
    !path.as_os_str().is_empty()
        && path.is_relative()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
}

#[derive(Debug, Error)]
pub enum WeightRepositoryError {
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
    #[error("could not parse SafeTensors header in {path}: {source}")]
    ParseHeader {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("model.safetensors.index.json has an empty weight_map")]
    EmptyWeightMap,
    #[error("invalid shard path '{path}': expected a non-traversing relative path")]
    InvalidShardPath { path: String },
    #[error("model shard does not exist: {0}")]
    MissingShard(PathBuf),
    #[error("shard escapes the model directory: {path}")]
    EscapingShard { path: String },
    #[error("required model path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    #[error("SafeTensors file is too short: {path} ({size} bytes)")]
    FileTooShort { path: PathBuf, size: u64 },
    #[error("SafeTensors file cannot be mapped on this platform: {path} ({size} bytes)")]
    FileTooLarge { path: PathBuf, size: u64 },
    #[error("could not memory-map {path}: {source}")]
    MapFile {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("SafeTensors header offset overflows: {path} (header length {header_len})")]
    HeaderOffsetOverflow { path: PathBuf, header_len: u64 },
    #[error(
        "SafeTensors header exceeds file size: {path} (header length {header_len}, file size {file_len})"
    )]
    HeaderOutOfBounds {
        path: PathBuf,
        header_len: u64,
        file_len: u64,
    },
    #[error("SafeTensors shard has no tensors: {path}")]
    EmptyShard { path: PathBuf },
    #[error("tensor '{tensor}' has invalid data offsets [{start}, {end})")]
    InvalidDataOffsets {
        tensor: String,
        start: u64,
        end: u64,
    },
    #[error("tensor '{tensor}' shape and dtype size overflow")]
    TensorSizeOverflow { tensor: String },
    #[error("tensor '{tensor}' has {actual} data bytes; shape and dtype require {expected}")]
    TensorDataLengthMismatch {
        tensor: String,
        expected: u64,
        actual: u64,
    },
    #[error("tensor '{tensor}' ends at data offset {end}, beyond shard data size {data_len}")]
    TensorOutOfBounds {
        tensor: String,
        end: u64,
        data_len: u64,
    },
    #[error("tensor '{tensor}' absolute data offset overflows")]
    TensorOffsetOverflow { tensor: String },
    #[error(
        "tensor data is not contiguous in {path}: '{tensor}' starts at {actual_start}, expected {expected_start}"
    )]
    NonContiguousTensorData {
        path: PathBuf,
        tensor: String,
        expected_start: u64,
        actual_start: u64,
    },
    #[error(
        "unreferenced tensor data in {path}: referenced data ends at {actual_end}, expected {expected_end}"
    )]
    UnreferencedTensorData {
        path: PathBuf,
        expected_end: u64,
        actual_end: u64,
    },
    #[error("tensor '{tensor}' occurs in both '{first_shard}' and '{second_shard}'")]
    DuplicateTensor {
        tensor: String,
        first_shard: String,
        second_shard: String,
    },
    #[error("indexed tensor '{tensor}' is missing from shard '{shard}'")]
    MissingIndexedTensor { tensor: String, shard: String },
    #[error("tensor '{tensor}' in shard '{shard}' is absent from the index")]
    UnexpectedTensor { tensor: String, shard: String },
    #[error("tensor '{tensor}' is in shard '{actual}', but the index names '{expected}'")]
    IndexShardMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },
    #[error("total mapped shard size exceeds u64")]
    MappedSizeOverflow,
    #[error("total tensor size exceeds u64")]
    TensorTotalSizeOverflow,
    #[error("index total_size is {expected}, but tensor sizes sum to {actual}")]
    IndexTotalSizeMismatch { expected: u64, actual: u64 },
    #[error("Q8 weight '{tensor}' must have shape [N, K/4] with K divisible by 64; got {shape:?}")]
    InvalidQ8WeightShape { tensor: String, shape: Vec<usize> },
    #[error("Q8 weight '{weight}' is missing companion tensor '{companion}'")]
    MissingQ8Companion { weight: String, companion: String },
    #[error("Q8 companion '{tensor}' must be {expected:?}; got {actual:?}")]
    Q8CompanionDType {
        tensor: String,
        expected: DType,
        actual: DType,
    },
    #[error("Q8 companion '{tensor}' must have shape {expected:?}; got {actual:?}")]
    Q8CompanionShape {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("Q8 companion '{tensor}' has no validated packed weight '{weight}'")]
    OrphanQ8Companion { tensor: String, weight: String },
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    #[derive(Clone)]
    struct SyntheticTensor {
        name: String,
        dtype: DType,
        shape: Vec<u64>,
        data: Vec<u8>,
        data_offsets: Option<[u64; 2]>,
    }

    fn tensor(name: &str, dtype: DType, shape: &[u64], data: &[u8]) -> SyntheticTensor {
        SyntheticTensor {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
            data: data.to_vec(),
            data_offsets: None,
        }
    }

    fn with_offsets(mut tensor: SyntheticTensor, offsets: [u64; 2]) -> SyntheticTensor {
        tensor.data_offsets = Some(offsets);
        tensor
    }

    fn plain_tensor(name: &str) -> SyntheticTensor {
        tensor(name, DType::Bf16, &[2], &[1, 0, 2, 0])
    }

    fn q8_tensors() -> Vec<SyntheticTensor> {
        let packed = (0_u8..=255).collect::<Vec<_>>();
        vec![
            tensor("layer.proj.weight", DType::U32, &[2, 32], &packed),
            tensor(
                "layer.proj.scales",
                DType::Bf16,
                &[2, 2],
                &[0, 60, 0, 63, 0, 64, 0, 65],
            ),
            tensor(
                "layer.proj.biases",
                DType::Bf16,
                &[2, 2],
                &[0, 0, 0, 128, 0, 63, 0, 191],
            ),
        ]
    }

    fn encode_shard(tensors: &[SyntheticTensor]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for tensor in tensors {
            let offsets = tensor.data_offsets.unwrap_or_else(|| {
                let start = data.len() as u64;
                [start, start + tensor.data.len() as u64]
            });
            data.extend_from_slice(&tensor.data);
            header.insert(
                tensor.name.clone(),
                json!({
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "data_offsets": offsets,
                }),
            );
        }
        encode_raw_shard(serde_json::to_string(&header).unwrap(), &data)
    }

    fn encode_raw_shard(header: String, data: &[u8]) -> Vec<u8> {
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(header.as_bytes());
        shard.extend_from_slice(data);
        shard
    }

    fn write_index(root: &Path, entries: &[(&str, &str)], total_size: Option<u64>) {
        let weight_map = entries
            .iter()
            .map(|&(name, shard)| (name.to_owned(), Value::String(shard.to_owned())))
            .collect::<serde_json::Map<_, _>>();
        let mut index = json!({ "weight_map": weight_map });
        if let Some(total_size) = total_size {
            index["metadata"] = json!({ "total_size": total_size });
        }
        fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
    }

    fn repository_with(tensors: Vec<SyntheticTensor>) -> TempDir {
        let temp = tempfile::tempdir().unwrap();
        let entries = tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), "model.safetensors"))
            .collect::<Vec<_>>();
        write_index(temp.path(), &entries, None);
        fs::write(
            temp.path().join("model.safetensors"),
            encode_shard(&tensors),
        )
        .unwrap();
        temp
    }

    #[test]
    fn loads_hand_authored_q8_triplet_and_raw_bytes() {
        let mut tensors = q8_tensors();
        tensors.push(plain_tensor("plain.weight"));
        let packed = tensors[0].data.clone();
        let scales = tensors[1].data.clone();
        let biases = tensors[2].data.clone();
        let temp = repository_with(tensors);
        let shard_len = fs::metadata(temp.path().join("model.safetensors"))
            .unwrap()
            .len();

        let repository = WeightRepository::load(temp.path()).unwrap();

        assert_eq!(repository.tensor_count(), 4);
        assert_eq!(repository.mapped_bytes(), shard_len);
        assert_eq!(repository.shards().len(), 1);
        assert_eq!(repository.shards().next().unwrap().tensor_count, 4);
        assert_eq!(repository.q8_triplets().len(), 1);
        assert_eq!(repository.q8_weight("plain.weight").is_none(), true);

        let q8 = repository.q8_weight("layer.proj.weight").unwrap();
        assert_eq!(q8.metadata.output_features, 2);
        assert_eq!(q8.metadata.input_features, 128);
        assert_eq!(q8.metadata.groups_per_row, 2);
        assert_eq!(q8.weight.metadata.dtype, DType::U32);
        assert_eq!(q8.weight.metadata.shape, [2, 32]);
        assert_eq!(q8.scales.metadata.dtype, DType::Bf16);
        assert_eq!(q8.scales.metadata.shape, [2, 2]);
        assert_eq!(q8.biases.metadata.shape, [2, 2]);
        assert_eq!(q8.weight.data, packed);
        assert_eq!(q8.scales.data, scales);
        assert_eq!(q8.biases.data, biases);
        assert_eq!(repository.tensors().len(), 4);
    }

    #[test]
    fn does_not_classify_unrelated_matrices_as_q8() {
        let temp = repository_with(vec![
            plain_tensor("plain.weight"),
            tensor("integer_lookup", DType::U32, &[2, 32], &[0; 256]),
        ]);

        let repository = WeightRepository::load(temp.path()).unwrap();

        assert_eq!(repository.tensor_count(), 2);
        assert_eq!(repository.q8_triplets().len(), 0);
        assert_eq!(
            repository.tensor("plain.weight").unwrap().data,
            [1, 0, 2, 0]
        );
    }

    #[test]
    fn loads_one_strict_safetensors_file_without_an_index() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        fs::write(&path, encode_shard(&[plain_tensor("plain.weight")])).unwrap();

        let repository = WeightRepository::load_single_file(&path).unwrap();

        assert_eq!(repository.tensor_count(), 1);
        assert_eq!(
            repository.tensor("plain.weight").unwrap().data,
            [1, 0, 2, 0]
        );
        assert_eq!(repository.shards().len(), 1);
        fs::remove_file(&path).unwrap();
        assert!(matches!(
            WeightRepository::load_single_file(&path),
            Err(WeightRepositoryError::MissingShard(_))
        ));
    }

    #[test]
    fn rejects_header_offset_overflow() {
        let temp = repository_with(vec![plain_tensor("plain.weight")]);
        let path = temp.path().join("model.safetensors");
        let mut bytes = fs::read(&path).unwrap();
        bytes[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(path, bytes).unwrap();

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::HeaderOffsetOverflow {
                header_len: u64::MAX,
                ..
            }
        ));
    }

    #[test]
    fn rejects_reversed_offsets() {
        let temp = repository_with(vec![with_offsets(plain_tensor("plain.weight"), [4, 2])]);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::InvalidDataOffsets {
                start: 4,
                end: 2,
                ..
            }
        ));
    }

    #[test]
    fn rejects_offsets_outside_data_section() {
        let temp = repository_with(vec![with_offsets(plain_tensor("plain.weight"), [2, 6])]);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::TensorOutOfBounds {
                end: 6,
                data_len: 4,
                ..
            }
        ));
    }

    #[test]
    fn rejects_shape_dtype_length_mismatch() {
        let temp = repository_with(vec![with_offsets(plain_tensor("plain.weight"), [0, 2])]);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::TensorDataLengthMismatch {
                expected: 4,
                actual: 2,
                ..
            }
        ));
    }

    #[test]
    fn rejects_shape_size_overflow() {
        let temp = repository_with(vec![tensor("huge", DType::U64, &[u64::MAX, 2], &[])]);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::TensorSizeOverflow { tensor } if tensor == "huge"
        ));
    }

    #[test]
    fn rejects_gaps_overlaps_and_unreferenced_data() {
        let cases = [
            (
                vec![
                    with_offsets(plain_tensor("a"), [2, 6]),
                    with_offsets(plain_tensor("b"), [6, 10]),
                ],
                "gap",
            ),
            (
                vec![
                    with_offsets(plain_tensor("a"), [0, 4]),
                    with_offsets(plain_tensor("b"), [2, 6]),
                ],
                "overlap",
            ),
        ];
        for (mut tensors, case) in cases {
            if case == "gap" {
                tensors[1].data.extend_from_slice(&[9, 9]);
            }
            let temp = repository_with(tensors);
            let error = WeightRepository::load(temp.path()).unwrap_err();
            assert!(
                matches!(error, WeightRepositoryError::NonContiguousTensorData { .. }),
                "{case}: {error}"
            );
        }

        let mut trailing = plain_tensor("plain.weight");
        trailing.data_offsets = Some([0, 4]);
        trailing.data.extend_from_slice(&[9, 9]);
        let temp = repository_with(vec![trailing]);
        let error = WeightRepository::load(temp.path()).unwrap_err();
        assert!(matches!(
            error,
            WeightRepositoryError::UnreferencedTensorData { .. }
        ));
    }

    #[test]
    fn rejects_missing_q8_scale_or_bias() {
        for missing in ["layer.proj.scales", "layer.proj.biases"] {
            let tensors = q8_tensors()
                .into_iter()
                .filter(|tensor| tensor.name != missing)
                .collect();
            let temp = repository_with(tensors);

            let error = WeightRepository::load(temp.path()).unwrap_err();

            assert!(matches!(
                error,
                WeightRepositoryError::MissingQ8Companion { companion, .. }
                    if companion == missing
            ));
        }
    }

    #[test]
    fn rejects_q8_companion_shape_mismatch() {
        let mut tensors = q8_tensors();
        tensors[1].shape = vec![1, 4];
        let temp = repository_with(tensors);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::Q8CompanionShape {
                tensor,
                expected,
                actual,
            } if tensor == "layer.proj.scales" && expected == [2, 2] && actual == [1, 4]
        ));
    }

    #[test]
    fn rejects_q8_companion_dtype_mismatch() {
        let mut tensors = q8_tensors();
        tensors[1].dtype = DType::F32;
        tensors[1].data = vec![0; 16];
        let temp = repository_with(tensors);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::Q8CompanionDType {
                expected: DType::Bf16,
                actual: DType::F32,
                ..
            }
        ));
    }

    #[test]
    fn rejects_invalid_q8_weight_shapes() {
        for shape in [vec![32], vec![2, 30], vec![2, 32, 1]] {
            let mut tensors = q8_tensors();
            let elements = shape.iter().product::<u64>() as usize;
            tensors[0].shape = shape;
            tensors[0].data = vec![0; elements * 4];
            let temp = repository_with(tensors);

            let error = WeightRepository::load(temp.path()).unwrap_err();

            assert!(matches!(
                error,
                WeightRepositoryError::InvalidQ8WeightShape { .. }
            ));
        }
    }

    #[test]
    fn rejects_orphan_q8_companion() {
        let temp = repository_with(vec![tensor("plain.scales", DType::Bf16, &[1], &[0, 63])]);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::OrphanQ8Companion { weight, .. } if weight == "plain.weight"
        ));
    }

    #[test]
    fn rejects_missing_shard() {
        let temp = tempfile::tempdir().unwrap();
        write_index(
            temp.path(),
            &[("plain.weight", "missing.safetensors")],
            None,
        );

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(error, WeightRepositoryError::MissingShard(_)));
    }

    #[test]
    fn rejects_missing_indexed_tensor() {
        let temp = repository_with(vec![plain_tensor("plain.weight")]);
        write_index(
            temp.path(),
            &[
                ("plain.weight", "model.safetensors"),
                ("missing.weight", "model.safetensors"),
            ],
            None,
        );

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::MissingIndexedTensor { tensor, .. } if tensor == "missing.weight"
        ));
    }

    #[test]
    fn rejects_tensor_absent_from_index() {
        let temp = repository_with(vec![
            plain_tensor("plain.weight"),
            plain_tensor("unexpected.weight"),
        ]);
        write_index(temp.path(), &[("plain.weight", "model.safetensors")], None);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::UnexpectedTensor { tensor, .. } if tensor == "unexpected.weight"
        ));
    }

    #[test]
    fn rejects_index_shard_mismatch() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("one.safetensors"),
            encode_shard(&[plain_tensor("target.weight"), plain_tensor("anchor.weight")]),
        )
        .unwrap();
        fs::write(
            temp.path().join("two.safetensors"),
            encode_shard(&[plain_tensor("other.weight")]),
        )
        .unwrap();
        write_index(
            temp.path(),
            &[
                ("target.weight", "two.safetensors"),
                ("other.weight", "two.safetensors"),
                ("anchor.weight", "one.safetensors"),
            ],
            None,
        );

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(
            matches!(
                &error,
                WeightRepositoryError::IndexShardMismatch { tensor, expected, actual }
                    if tensor == "target.weight" && expected == "two.safetensors" && actual == "one.safetensors"
            ),
            "{error}"
        );
    }

    #[test]
    fn rejects_duplicate_tensor_across_shards() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("one.safetensors"),
            encode_shard(&[plain_tensor("plain.weight")]),
        )
        .unwrap();
        fs::write(
            temp.path().join("two.safetensors"),
            encode_shard(&[plain_tensor("plain.weight"), plain_tensor("other.weight")]),
        )
        .unwrap();
        write_index(
            temp.path(),
            &[
                ("plain.weight", "one.safetensors"),
                ("other.weight", "two.safetensors"),
            ],
            None,
        );

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::DuplicateTensor { tensor, .. } if tensor == "plain.weight"
        ));
    }

    #[test]
    fn rejects_duplicate_json_index_entries() {
        let temp = repository_with(vec![plain_tensor("plain.weight")]);
        fs::write(
            temp.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"plain.weight":"model.safetensors","plain.weight":"other.safetensors"}}"#,
        )
        .unwrap();

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(error, WeightRepositoryError::ParseJson { .. }));
        assert!(error.to_string().contains("duplicate weight_map entry"));
    }

    #[test]
    fn accepts_null_shard_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let header = r#"{"__metadata__":null,"plain.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        fs::write(
            temp.path().join("model.safetensors"),
            encode_raw_shard(header.to_owned(), &[1, 0, 2, 0]),
        )
        .unwrap();
        write_index(temp.path(), &[("plain.weight", "model.safetensors")], None);

        let repository = WeightRepository::load(temp.path()).unwrap();

        assert_eq!(repository.tensor_count(), 1);
    }

    #[test]
    fn rejects_duplicate_json_header_entries() {
        let temp = tempfile::tempdir().unwrap();
        let entry = r#""plain.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}"#;
        let header = format!("{{{entry},{entry}}}");
        fs::write(
            temp.path().join("model.safetensors"),
            encode_raw_shard(header, &[1, 0, 2, 0]),
        )
        .unwrap();
        write_index(temp.path(), &[("plain.weight", "model.safetensors")], None);

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(error, WeightRepositoryError::ParseHeader { .. }));
        assert!(error.to_string().contains("duplicate tensor entry"));
    }

    #[test]
    fn rejects_inconsistent_index_total_size() {
        let temp = repository_with(vec![plain_tensor("plain.weight")]);
        write_index(
            temp.path(),
            &[("plain.weight", "model.safetensors")],
            Some(8),
        );

        let error = WeightRepository::load(temp.path()).unwrap_err();

        assert!(matches!(
            error,
            WeightRepositoryError::IndexTotalSizeMismatch {
                expected: 8,
                actual: 4,
            }
        ));
    }
}
