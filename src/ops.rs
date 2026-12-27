mod metal;

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype, array,
    error::{Exception, Result},
    fast, nn,
    ops::{self, QuantizationMode, QuantizedMatmulOptions},
    transforms,
};

pub const RMS_EPSILON: f32 = 1e-6;
pub const LOGIT_SOFT_CAP: f32 = 30.0;
pub const MLP_CLIP: f32 = 10.0;
pub const YARN_FREQUENCY_COUNT: i32 = 32;

pub(crate) type CompiledArrayGraph = Box<dyn FnMut(&[Array]) -> Result<Vec<Array>>>;
type CompiledArrayUnary = Box<dyn FnMut(&Array) -> Result<Array>>;

pub(crate) fn with_cached_metal_kernel<T>(
    slot: &'static std::thread::LocalKey<RefCell<Option<fast::MetalKernel>>>,
    create: impl FnOnce() -> Result<fast::MetalKernel>,
    apply: impl FnOnce(&fast::MetalKernel) -> Result<T>,
) -> Result<T> {
    slot.with(|cell| {
        if cell.borrow().is_none() {
            let kernel = create()?;
            *cell.borrow_mut() = Some(kernel);
        }
        let cached = cell.borrow();
        apply(cached.as_ref().expect("initialized Metal kernel"))
    })
}

fn default_on_policy(value: Option<&str>, disabled: &[&str]) -> bool {
    !matches!(value, Some(value) if disabled.contains(&value))
}

pub fn clipped_swiglu(gate: &Array, up: &Array) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayGraph>> =
            const { RefCell::new(None) };
    }
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                |args: &[Array]| Ok(vec![clipped_swiglu_graph(&args[0], &args[1])?]),
                true,
            ))
        });
        let args = [gate.clone(), up.clone()];
        Ok(compiled(&args)?.remove(0))
    })
}

pub(crate) fn clipped_swiglu_graph(gate: &Array, up: &Array) -> Result<Array> {
    let gate = ops::minimum(gate, array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?)?;
    let up = ops::clip(
        up,
        (
            array!(-MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
            array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
        ),
    )?;
    gate.multiply(nn::sigmoid(&gate)?)?.multiply(up)
}

pub fn silu(x: &Array) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayUnary>> =
            const { RefCell::new(None) };
    }
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                |x: &Array| x.multiply(nn::sigmoid(x)?),
                true,
            ))
        });
        compiled(x)
    })
}

/// A bias-free projection with weights stored as `[output, input]`.
#[derive(Debug, Clone)]
pub enum Linear {
    /// A BF16 matrix multiplied as `x @ weight.T`.
    Dense { weight: Array },
    /// An MLX affine 4/6/8-bit matrix with 64 inputs per scale/bias group.
    Affine {
        weight: Array,
        scales: Array,
        biases: Array,
        bits: u8,
    },
}

impl Linear {
    pub fn bits(&self) -> u8 {
        match self {
            Self::Dense { .. } => 16,
            Self::Affine { bits, .. } => *bits,
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_mlx(x)
    }

    pub fn forward_mlx(&self, x: &Array) -> Result<Array> {
        if let Self::Affine {
            weight,
            scales,
            biases,
            bits,
        } = self
            && let Some(output) = dense_mpp_affine_forward(x, weight, scales, biases, *bits)?
        {
            return Ok(output);
        }
        if dense_qmv_enabled() && dense_qmv_eligible(self, x) {
            return dense_qmv_forward(self, x);
        }
        self.forward_stock(x)
    }

    /// Stock MLX affine projection, usable inside compiled graphs.
    pub fn forward_stock(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => x.matmul(weight.t()),
            Self::Affine {
                weight,
                scales,
                biases,
                bits,
            } => Ok(ops::quantized_matmul(
                x,
                weight,
                scales,
                Some(biases),
                QuantizedMatmulOptions {
                    mode: QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(i32::from(*bits)),
                    transpose: true,
                },
            )?),
        }
    }
}

type DenseMppMatmul = fn(&Array, &Array, &Array, &Array, i32, i32) -> Result<Array>;
type SharedDenseMppMatmul = fn(&Array, &Array, &Array, &Array) -> Result<Array>;

struct DenseMppAffineConfig {
    shared_enabled: bool,
    tile_rows: i32,
    sgs: i32,
    eligible: fn(i32, i32, i32, i32) -> bool,
    dense_matmul: DenseMppMatmul,
    shared_matmul: SharedDenseMppMatmul,
}

fn dense_mpp_affine_config(bits: u8) -> Option<DenseMppAffineConfig> {
    match bits {
        8 if mpp_q8_dense_enabled() => Some(DenseMppAffineConfig {
            shared_enabled: mpp_q8_shared_dense_enabled(),
            tile_rows: mpp_q8_dense_tile_rows(),
            sgs: mpp_q8_dense_sgs(),
            eligible: dense_mpp_q8_eligible,
            dense_matmul: mpp_q8_dense_matmul,
            shared_matmul: mpp_q8_shared_dense_matmul,
        }),
        6 if mpp_q6_dense_enabled() => Some(DenseMppAffineConfig {
            shared_enabled: mpp_q6_shared_dense_enabled(),
            tile_rows: mpp_q6_dense_tile_rows(),
            sgs: mpp_q6_dense_sgs(),
            eligible: dense_mpp_q6_eligible,
            dense_matmul: mpp_q6_dense_matmul,
            shared_matmul: mpp_q6_shared_dense_matmul,
        }),
        4 if mpp_q4_dense_enabled() => Some(DenseMppAffineConfig {
            shared_enabled: mpp_q4_shared_dense_enabled(),
            tile_rows: mpp_q4_dense_tile_rows(),
            sgs: mpp_q4_dense_sgs(),
            eligible: dense_mpp_q4_eligible,
            dense_matmul: mpp_q4_dense_matmul,
            shared_matmul: mpp_q4_shared_dense_matmul,
        }),
        _ => None,
    }
}

fn dense_mpp_affine_forward(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    bits: u8,
) -> Result<Option<Array>> {
    let Some(config) = dense_mpp_affine_config(bits) else {
        return Ok(None);
    };
    let inputs = x.shape().last().copied().unwrap_or(0);
    let rows = (x.size() / inputs.max(1) as usize) as i32;
    let outputs = weight.shape()[0];
    if x.ndim() != 2 || !(config.eligible)(rows, inputs, outputs, config.tile_rows) {
        return Ok(None);
    }
    if config.tile_rows == 32 && config.shared_enabled && inputs % 64 == 0 && outputs % 32 == 0 {
        return (config.shared_matmul)(x, weight, scales, biases).map(Some);
    }
    (config.dense_matmul)(x, weight, scales, biases, config.tile_rows, config.sgs).map(Some)
}

fn dense_qmv_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn dense_qmv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| dense_qmv_policy(std::env::var("GIGA_DENSE_QMV").ok().as_deref()))
}

#[derive(Clone, Copy)]
struct DenseQmvShape {
    bits: i32,
    inputs: i32,
    outputs: i32,
}

fn dense_qmv_static_shape(linear: &Linear) -> Option<DenseQmvShape> {
    let Linear::Affine {
        weight,
        scales,
        biases,
        bits,
    } = linear
    else {
        return None;
    };
    if !matches!(*bits, 4 | 6 | 8) || weight.ndim() != 2 {
        return None;
    }
    let bits = i32::from(*bits);
    let outputs = weight.shape()[0];
    let packed_inputs = weight.shape()[1];
    let inputs = packed_inputs.checked_mul(32)? / bits;
    let align = if bits == 4 { 512 } else { 256 };
    if packed_inputs <= 0
        || inputs <= 0
        || packed_inputs.checked_mul(32)? != inputs.checked_mul(bits)?
        || inputs < align
        || inputs % align != 0
        || weight.dtype() != Dtype::Uint32
        || outputs <= 0
        || scales.shape() != [outputs, inputs / 64]
        || biases.shape() != [outputs, inputs / 64]
        || scales.dtype() != Dtype::Bfloat16
        || biases.dtype() != Dtype::Bfloat16
    {
        return None;
    }
    Some(DenseQmvShape {
        bits,
        inputs,
        outputs,
    })
}

fn dense_qmv_shape(linear: &Linear, x: &Array) -> Option<DenseQmvShape> {
    let shape = dense_qmv_static_shape(linear)?;
    if x.dtype() != Dtype::Bfloat16 {
        return None;
    }
    let x_shape = x.shape();
    let &inputs = x_shape.last()?;
    if inputs != shape.inputs || x.size() != inputs as usize || shape.outputs % 2 != 0 {
        return None;
    }
    Some(shape)
}

fn dense_qmv_eligible(linear: &Linear, x: &Array) -> bool {
    dense_qmv_shape(linear, x).is_some()
}

fn dense_qmv_forward(linear: &Linear, x: &Array) -> Result<Array> {
    let shape = dense_qmv_shape(linear, x).ok_or_else(|| {
        Exception::custom("dense QMV requires an eligible affine Q4/Q6/Q8 single-row projection")
    })?;
    let Linear::Affine {
        weight,
        scales,
        biases,
        ..
    } = linear
    else {
        unreachable!();
    };
    let DenseQmvShape {
        bits,
        inputs,
        outputs,
    } = shape;
    let mut out_shape = x.shape().to_vec();
    *out_shape.last_mut().unwrap() = outputs;
    let threadgroups = outputs / 2;
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_dense_qmv",
                &["w", "scales", "biases", "x"],
                &["y"],
                metal::DENSE_QMV,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: every threadgroup writes two disjoint output rows; each lane
                // reads only its fixed input window and weight/scale/bias rows.
                kernel.apply(
                    &[weight, scales, biases, x],
                    &[fast::MetalKernelOutput {
                        shape: out_shape,
                        dtype: Dtype::Bfloat16,
                    }],
                    (threadgroups * 64, 1, 1),
                    (64, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("BITS".into(), fast::TemplateArg::Int(bits)),
                            ("K".into(), fast::TemplateArg::Int(inputs)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

#[derive(Clone, Copy)]
struct DenseQmvAffineBaShape {
    inputs: i32,
    outputs: i32,
    ba_outputs: i32,
}

fn dense_qmv_affine_ba_shape(
    affine: &Linear,
    ba: &Linear,
    x: &Array,
) -> Option<DenseQmvAffineBaShape> {
    let DenseQmvShape {
        bits,
        inputs,
        outputs,
    } = dense_qmv_shape(affine, x)?;
    if bits != 4 || inputs != 2560 {
        return None;
    }
    let Linear::Dense { weight } = ba else {
        return None;
    };
    let ba_outputs = 64;
    if weight.dtype() != Dtype::Bfloat16 || weight.shape() != [ba_outputs, inputs] {
        return None;
    }
    Some(DenseQmvAffineBaShape {
        inputs,
        outputs,
        ba_outputs,
    })
}

fn dense_qmv_affine_ba_forward(affine: &Linear, ba: &Linear, x: &Array) -> Result<(Array, Array)> {
    let shape = dense_qmv_affine_ba_shape(affine, ba, x).ok_or_else(|| {
        Exception::custom("fused dense QMV requires GIGACHAT4 affine and BF16 projections")
    })?;
    let Linear::Affine {
        weight,
        scales,
        biases,
        ..
    } = affine
    else {
        unreachable!();
    };
    let Linear::Dense { weight: ba_weight } = ba else {
        unreachable!();
    };
    let DenseQmvAffineBaShape {
        inputs,
        outputs,
        ba_outputs,
    } = shape;
    let mut qkvz_shape = x.shape().to_vec();
    *qkvz_shape.last_mut().unwrap() = outputs;
    let mut ba_shape = x.shape().to_vec();
    *ba_shape.last_mut().unwrap() = ba_outputs;
    let threadgroups = (outputs + ba_outputs) / 2;
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_dense_qmv_ba",
                &["w", "scales", "biases", "x", "ba_weight"],
                &["y", "ba"],
                metal::DENSE_QMV_BA,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let results = unsafe {
                // SAFETY: affine and BA simdgroups write disjoint output rows; each lane
                // reads only its fixed input window, affine rows, and dense BA row.
                kernel.apply(
                    &[weight, scales, biases, x, ba_weight],
                    &[
                        fast::MetalKernelOutput {
                            shape: qkvz_shape,
                            dtype: Dtype::Bfloat16,
                        },
                        fast::MetalKernelOutput {
                            shape: ba_shape,
                            dtype: Dtype::Bfloat16,
                        },
                    ],
                    (threadgroups * 64, 1, 1),
                    (64, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("K".into(), fast::TemplateArg::Int(inputs)),
                            ("NA".into(), fast::TemplateArg::Int(outputs)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            let mut results = results.into_iter();
            Ok((
                results.next().expect("fused qkvz output"),
                results.next().expect("fused ba output"),
            ))
        },
    )
}

pub(crate) fn dense_qmv_affine_ba(
    affine: &Linear,
    ba: &Linear,
    x: &Array,
) -> Result<Option<(Array, Array)>> {
    if !dense_qmv_enabled() || dense_qmv_affine_ba_shape(affine, ba, x).is_none() {
        return Ok(None);
    }
    dense_qmv_affine_ba_forward(affine, ba, x).map(Some)
}

#[derive(Clone, Copy)]
struct DenseQmvPackedLayout {
    bits: i32,
    outputs: [i32; 4],
}

fn dense_qmv_packed_layout(projections: [&Linear; 4]) -> Option<DenseQmvPackedLayout> {
    let mut bits = 0;
    let mut inputs = 0;
    let mut outputs = [0; 4];
    for (index, projection) in projections.into_iter().enumerate() {
        let shape = dense_qmv_static_shape(projection)?;
        if index == 0 {
            bits = shape.bits;
            inputs = shape.inputs;
        } else if shape.bits != bits || shape.inputs != inputs {
            return None;
        }
        outputs[index] = shape.outputs;
    }
    if outputs.iter().sum::<i32>() % 2 != 0 {
        return None;
    }
    Some(DenseQmvPackedLayout { bits, outputs })
}

pub(crate) fn pack_dense_qmv_affine(
    projections: [&Linear; 4],
) -> Result<Option<(Linear, [Linear; 4])>> {
    if !dense_qmv_enabled() {
        return Ok(None);
    }
    let Some(layout) = dense_qmv_packed_layout(projections) else {
        return Ok(None);
    };
    let Linear::Affine {
        weight: w0,
        scales: s0,
        biases: b0,
        ..
    } = projections[0]
    else {
        unreachable!();
    };
    let Linear::Affine {
        weight: w1,
        scales: s1,
        biases: b1,
        ..
    } = projections[1]
    else {
        unreachable!();
    };
    let Linear::Affine {
        weight: w2,
        scales: s2,
        biases: b2,
        ..
    } = projections[2]
    else {
        unreachable!();
    };
    let Linear::Affine {
        weight: w3,
        scales: s3,
        biases: b3,
        ..
    } = projections[3]
    else {
        unreachable!();
    };
    let weight = ops::concatenate(&[w0, w1, w2, w3], 0)?;
    let scales = ops::concatenate(&[s0, s1, s2, s3], 0)?;
    let biases = ops::concatenate(&[b0, b1, b2, b3], 0)?;
    transforms::eval([&weight, &scales, &biases])?;
    let cuts = [
        layout.outputs[0],
        layout.outputs[0] + layout.outputs[1],
        layout.outputs[0] + layout.outputs[1] + layout.outputs[2],
    ];
    let split = |packed: &Array| -> Result<[Array; 4]> {
        packed
            .split_at_indices(&cuts, 0)?
            .try_into()
            .map_err(|_| Exception::custom("packed affine split must return four views"))
    };
    let [w0, w1, w2, w3] = split(&weight)?;
    let [s0, s1, s2, s3] = split(&scales)?;
    let [b0, b1, b2, b3] = split(&biases)?;
    let bits = layout.bits as u8;
    let splits = [
        Linear::Affine {
            weight: w0,
            scales: s0,
            biases: b0,
            bits,
        },
        Linear::Affine {
            weight: w1,
            scales: s1,
            biases: b1,
            bits,
        },
        Linear::Affine {
            weight: w2,
            scales: s2,
            biases: b2,
            bits,
        },
        Linear::Affine {
            weight: w3,
            scales: s3,
            biases: b3,
            bits,
        },
    ];
    let mut views = Vec::with_capacity(12);
    for linear in &splits {
        let Linear::Affine {
            weight,
            scales,
            biases,
            ..
        } = linear
        else {
            unreachable!();
        };
        views.extend([weight, scales, biases]);
    }
    transforms::eval(views)?;
    let packed = Linear::Affine {
        weight,
        scales,
        biases,
        bits,
    };
    Ok(Some((packed, splits)))
}

fn mpp_q8_dense_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn mpp_q8_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| mpp_q8_dense_policy(std::env::var("GIGA_MPP_Q8").ok().as_deref()))
}

fn dense_mpp_q8_eligible(rows: i32, inputs: i32, outputs: i32, tile_rows: i32) -> bool {
    rows >= tile_rows
        && rows >= 512
        && ((inputs >= 1024 && outputs >= 1024) || (inputs >= 512 && outputs >= 8192))
}

fn mpp_q8_dense_tile_rows() -> i32 {
    static ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q8_BM")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|rows| matches!(rows, 8 | 16 | 24 | 32 | 48))
            .unwrap_or(32)
    })
}

fn mpp_q8_dense_sgs() -> i32 {
    static SGS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SGS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q8_SGS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|sgs| matches!(sgs, 1 | 2 | 4))
            .unwrap_or(2)
    })
}

pub(crate) fn mpp_q8_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    tile_rows: i32,
    sgs: i32,
) -> Result<Array> {
    if !matches!(tile_rows, 8 | 16 | 24 | 32 | 48) || !matches!(sgs, 1 | 2 | 4) {
        return Err(Exception::custom("unsupported dense MPP Q8 tile"));
    }
    let inputs = x.shape().last().copied().unwrap_or(0);
    let outputs = weight.shape()[0];
    let rows = x.shape()[0];
    if x.ndim() != 2
        || x.dtype() != Dtype::Bfloat16
        || weight.ndim() != 2
        || weight.dtype() != Dtype::Uint32
        || weight.shape()[1] != inputs / 4
        || scales.ndim() != 2
        || scales.dtype() != Dtype::Bfloat16
        || biases.ndim() != 2
        || biases.dtype() != Dtype::Bfloat16
        || scales.shape() != [outputs, inputs / 64]
        || biases.shape() != [outputs, inputs / 64]
        || inputs % 64 != 0
        || outputs % 32 != 0
        || rows < tile_rows
    {
        return Err(Exception::custom(
            "dense MPP Q8 matmul requires aligned affine Q8 shapes and 2D BF16 rows",
        ));
    }
    let tiles = (rows + tile_rows - 1) / tile_rows;
    let column_groups = ((outputs / 32) + sgs - 1) / sgs;
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_qmm_mpp_q8",
                &["x", "w", "scales", "biases"],
                &["out"],
                metal::MPP_Q8_DENSE,
                fast::MetalKernelOptions {
                    header: metal::MPP_Q8_DENSE_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs_array = unsafe {
                // SAFETY: dense tiles cover [0, rows) and [0, outputs) exactly;
                // tail tiles clamp to rows - tile_rows and store only their live rows.
                kernel.apply(
                    &[x, weight, scales, biases],
                    &[fast::MetalKernelOutput {
                        shape: vec![rows, outputs],
                        dtype: Dtype::Bfloat16,
                    }],
                    (column_groups * 32 * sgs, tiles, 1),
                    (32 * sgs, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("RowTile".into(), fast::TemplateArg::Int(tile_rows)),
                            ("SGS".into(), fast::TemplateArg::Int(sgs)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs_array.remove(0))
        },
    )
}

fn mpp_shared_dense_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn mpp_q8_shared_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mpp_shared_dense_policy(std::env::var("GIGA_MPP_Q8_SHARED").ok().as_deref())
    })
}

fn mpp_shared_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    bits: u8,
) -> Result<Array> {
    let (weight_divisor, kernel_name, source, header, error) = match bits {
        8 => (
            4,
            "giga_qmm_mpp_q8_shared",
            metal::MPP_Q8_SHARED,
            metal::MPP_Q8_DENSE_HEADER,
            "shared dense MPP Q8 matmul requires aligned affine Q8 shapes and 2D BF16 rows",
        ),
        6 => (
            0,
            "giga_qmm_mpp_q6_shared",
            metal::MPP_Q6_SHARED,
            metal::MPP_Q6_DENSE_HEADER,
            "shared dense MPP Q6 matmul requires aligned affine Q6 shapes and 2D BF16 rows",
        ),
        4 => (
            8,
            "giga_qmm_mpp_q4_shared",
            metal::MPP_Q4_SHARED,
            metal::MPP_Q4_DENSE_HEADER,
            "shared dense MPP Q4 matmul requires aligned affine Q4 shapes and 2D BF16 rows",
        ),
        _ => return Err(Exception::custom("unsupported shared dense MPP bit width")),
    };
    let inputs = x.shape().last().copied().unwrap_or(0);
    let outputs = weight.shape()[0];
    let rows = x.shape()[0];
    if x.ndim() != 2
        || x.dtype() != Dtype::Bfloat16
        || weight.ndim() != 2
        || weight.dtype() != Dtype::Uint32
        || weight.shape()[1]
            != if bits == 6 {
                inputs * 3 / 16
            } else {
                inputs / weight_divisor
            }
        || scales.ndim() != 2
        || scales.dtype() != Dtype::Bfloat16
        || biases.ndim() != 2
        || biases.dtype() != Dtype::Bfloat16
        || scales.shape() != [outputs, inputs / 64]
        || biases.shape() != [outputs, inputs / 64]
        || inputs % 64 != 0
        || outputs % 32 != 0
        || rows < 32
    {
        return Err(Exception::custom(error));
    }
    let tiles = (rows + 127) / 128;
    thread_local! {
        static Q8_KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
        static Q6_KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
        static Q4_KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    let cache = match bits {
        8 => &Q8_KERNEL,
        6 => &Q6_KERNEL,
        4 => &Q4_KERNEL,
        _ => unreachable!(),
    };
    with_cached_metal_kernel(
        cache,
        || {
            fast::MetalKernel::new(
                kernel_name,
                &["x", "w", "scales", "biases"],
                &["out"],
                source,
                fast::MetalKernelOptions {
                    header: header.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs_array = unsafe {
                // SAFETY: each threadgroup covers one 32-column tile for up to four
                // 32-row tiles; only live rows are written and the stage is protected
                // by threadgroup barriers.
                kernel.apply(
                    &[x, weight, scales, biases],
                    &[fast::MetalKernelOutput {
                        shape: vec![rows, outputs],
                        dtype: Dtype::Bfloat16,
                    }],
                    ((outputs / 32) * 128, tiles, 1),
                    (128, 1, 1),
                    Default::default(),
                )?
            };
            Ok(outputs_array.remove(0))
        },
    )
}

pub(crate) fn mpp_q8_shared_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
) -> Result<Array> {
    mpp_shared_dense_matmul(x, weight, scales, biases, 8)
}

pub(crate) fn mpp_q6_shared_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
) -> Result<Array> {
    mpp_shared_dense_matmul(x, weight, scales, biases, 6)
}

pub(crate) fn mpp_q4_shared_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
) -> Result<Array> {
    mpp_shared_dense_matmul(x, weight, scales, biases, 4)
}

fn mpp_q6_dense_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn mpp_q6_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| mpp_q6_dense_policy(std::env::var("GIGA_MPP_Q6").ok().as_deref()))
}

fn dense_mpp_q6_eligible(rows: i32, inputs: i32, outputs: i32, tile_rows: i32) -> bool {
    rows >= tile_rows
        && rows >= 512
        && ((inputs >= 1024 && outputs >= 1024) || (inputs >= 512 && outputs >= 2048))
}

fn mpp_q6_dense_tile_rows() -> i32 {
    static ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q6_BM")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|rows| matches!(rows, 8 | 16 | 24 | 32 | 48))
            .unwrap_or(32)
    })
}

fn mpp_q6_dense_sgs() -> i32 {
    static SGS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SGS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q6_SGS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|sgs| matches!(sgs, 1 | 2 | 4))
            .unwrap_or(2)
    })
}

fn mpp_q6_shared_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mpp_shared_dense_policy(std::env::var("GIGA_MPP_Q6_SHARED").ok().as_deref())
    })
}

pub(crate) fn mpp_q6_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    tile_rows: i32,
    sgs: i32,
) -> Result<Array> {
    if !matches!(tile_rows, 8 | 16 | 24 | 32 | 48) || !matches!(sgs, 1 | 2 | 4) {
        return Err(Exception::custom("unsupported dense MPP Q6 tile"));
    }
    if x.ndim() != 2 {
        return Err(Exception::custom(
            "dense MPP Q6 matmul requires a 2D BF16 input",
        ));
    }
    let inputs = x.shape()[1];
    let outputs = weight.shape()[0];
    let rows = x.shape()[0];
    if x.dtype() != Dtype::Bfloat16
        || weight.ndim() != 2
        || weight.dtype() != Dtype::Uint32
        || weight.shape()[1] != inputs * 3 / 16
        || scales.ndim() != 2
        || scales.dtype() != Dtype::Bfloat16
        || biases.ndim() != 2
        || biases.dtype() != Dtype::Bfloat16
        || scales.shape() != [outputs, inputs / 64]
        || biases.shape() != [outputs, inputs / 64]
        || inputs % 64 != 0
        || outputs % 32 != 0
        || rows < tile_rows
    {
        return Err(Exception::custom(
            "dense MPP Q6 matmul requires aligned affine Q6 shapes and BF16 rows",
        ));
    }
    let shape = vec![rows, outputs];
    let tiles = (rows + tile_rows - 1) / tile_rows;
    let column_groups = ((outputs / 32) + sgs - 1) / sgs;
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_qmm_mpp_q6",
                &["x", "w", "scales", "biases"],
                &["out"],
                metal::MPP_Q6_DENSE,
                fast::MetalKernelOptions {
                    header: metal::MPP_Q6_DENSE_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs_array = unsafe {
                // SAFETY: dense tiles cover [0, rows) and [0, outputs) exactly;
                // tail tiles clamp to rows - tile_rows and store only their live rows.
                kernel.apply(
                    &[x, weight, scales, biases],
                    &[fast::MetalKernelOutput {
                        shape,
                        dtype: Dtype::Bfloat16,
                    }],
                    (column_groups * 32 * sgs, tiles, 1),
                    (32 * sgs, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("RowTile".into(), fast::TemplateArg::Int(tile_rows)),
                            ("SGS".into(), fast::TemplateArg::Int(sgs)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs_array.remove(0))
        },
    )
}

fn mpp_q4_dense_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn mpp_q4_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| mpp_q4_dense_policy(std::env::var("GIGA_MPP_Q4").ok().as_deref()))
}

fn dense_mpp_q4_eligible(rows: i32, inputs: i32, outputs: i32, tile_rows: i32) -> bool {
    rows >= tile_rows
        && rows >= 512
        && ((inputs >= 1024 && outputs >= 1024) || (inputs >= 512 && outputs >= 2048))
}

fn mpp_q4_dense_tile_rows() -> i32 {
    static ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q4_BM")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|rows| matches!(rows, 8 | 16 | 24 | 32 | 48))
            .unwrap_or(32)
    })
}

fn mpp_q4_dense_sgs() -> i32 {
    static SGS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SGS.get_or_init(|| {
        std::env::var("GIGA_MPP_Q4_SGS")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|sgs| matches!(sgs, 1 | 2 | 4))
            .unwrap_or(2)
    })
}

fn mpp_q4_shared_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mpp_shared_dense_policy(std::env::var("GIGA_MPP_Q4_SHARED").ok().as_deref())
    })
}

pub(crate) fn mpp_q4_dense_matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    tile_rows: i32,
    sgs: i32,
) -> Result<Array> {
    if !matches!(tile_rows, 8 | 16 | 24 | 32 | 48) || !matches!(sgs, 1 | 2 | 4) {
        return Err(Exception::custom("unsupported dense MPP Q4 tile"));
    }
    if x.ndim() != 2 {
        return Err(Exception::custom(
            "dense MPP Q4 matmul requires a 2D BF16 input",
        ));
    }
    let inputs = x.shape()[1];
    let outputs = weight.shape()[0];
    let rows = x.shape()[0];
    if x.dtype() != Dtype::Bfloat16
        || weight.ndim() != 2
        || weight.dtype() != Dtype::Uint32
        || weight.shape()[1] != inputs / 8
        || scales.ndim() != 2
        || scales.dtype() != Dtype::Bfloat16
        || biases.ndim() != 2
        || biases.dtype() != Dtype::Bfloat16
        || scales.shape() != [outputs, inputs / 64]
        || biases.shape() != [outputs, inputs / 64]
        || inputs % 64 != 0
        || outputs % 32 != 0
        || rows < tile_rows
    {
        return Err(Exception::custom(
            "dense MPP Q4 matmul requires aligned affine Q4 shapes and BF16 rows",
        ));
    }
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = outputs;
    let tiles = (rows + tile_rows - 1) / tile_rows;
    let column_groups = ((outputs / 32) + sgs - 1) / sgs;
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_qmm_mpp_q4",
                &["x", "w", "scales", "biases"],
                &["out"],
                metal::MPP_Q4_DENSE,
                fast::MetalKernelOptions {
                    header: metal::MPP_Q4_DENSE_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs_array = unsafe {
                // SAFETY: dense tiles cover [0, rows) and [0, outputs) exactly;
                // tail tiles clamp to rows - tile_rows and store only their live rows.
                kernel.apply(
                    &[x, weight, scales, biases],
                    &[fast::MetalKernelOutput {
                        shape,
                        dtype: Dtype::Bfloat16,
                    }],
                    (column_groups * 32 * sgs, tiles, 1),
                    (32 * sgs, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("RowTile".into(), fast::TemplateArg::Int(tile_rows)),
                            ("SGS".into(), fast::TemplateArg::Int(sgs)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs_array.remove(0))
        },
    )
}

fn prewarm_mpp_shared_dense(bits: u8) {
    let (Ok(x), Ok(scales), Ok(biases)) = (
        ops::zeros_dtype(&[128, 64], Dtype::Bfloat16),
        ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
        ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
    ) else {
        return;
    };
    let weight = match bits {
        8 => Array::from_slice(&[0u32; 32 * 16], &[32, 16]),
        6 => Array::from_slice(&[0u32; 32 * 12], &[32, 12]),
        4 => Array::from_slice(&[0u32; 32 * 8], &[32, 8]),
        _ => return,
    };
    if let Ok(out) = mpp_shared_dense_matmul(&x, &weight, &scales, &biases, bits) {
        let _ = transforms::eval([&out]);
    }
}

pub(crate) fn prewarm_mpp_q6_dense() {
    if !mpp_q6_dense_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let tile_rows = mpp_q6_dense_tile_rows();
        let sgs = mpp_q6_dense_sgs();
        let (Ok(x), Ok(scales), Ok(biases)) = (
            ops::zeros_dtype(&[tile_rows, 64], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
        ) else {
            return;
        };
        let weight = Array::from_slice(&[0u32; 32 * 12], &[32, 12]);
        if let Ok(out) = mpp_q6_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs) {
            let _ = transforms::eval([&out]);
        }
        if tile_rows == 32 && mpp_q6_shared_dense_enabled() {
            prewarm_mpp_shared_dense(6);
        }
    });
}

pub(crate) fn prewarm_mpp_q4_dense() {
    if !mpp_q4_dense_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let tile_rows = mpp_q4_dense_tile_rows();
        let sgs = mpp_q4_dense_sgs();
        let (Ok(x), Ok(scales), Ok(biases)) = (
            ops::zeros_dtype(&[tile_rows, 64], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
        ) else {
            return;
        };
        let weight = Array::from_slice(&[0u32; 32 * 8], &[32, 8]);
        if let Ok(out) = mpp_q4_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs) {
            let _ = transforms::eval([&out]);
        }
        if tile_rows == 32 && mpp_q4_shared_dense_enabled() {
            prewarm_mpp_shared_dense(4);
        }
    });
}

pub(crate) fn prewarm_mpp_q8_dense() {
    if !mpp_q8_dense_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let tile_rows = mpp_q8_dense_tile_rows();
        let sgs = mpp_q8_dense_sgs();
        let (Ok(x), Ok(scales), Ok(biases)) = (
            ops::zeros_dtype(&[tile_rows, 64], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
            ops::zeros_dtype(&[32, 1], Dtype::Bfloat16),
        ) else {
            return;
        };
        let weight = Array::from_slice(&[0u32; 32 * 16], &[32, 16]);
        if let Ok(out) = mpp_q8_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs) {
            let _ = transforms::eval([&out]);
        }
        if tile_rows == 32 && mpp_q8_shared_dense_enabled() {
            prewarm_mpp_shared_dense(8);
        }
    });
}

pub(crate) fn prewarm_gated_norm() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let (Ok(norm), Ok(up), Ok(down)) = (
            ops::zeros_dtype(&[GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
            ops::zeros_dtype(&[16, GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
            ops::zeros_dtype(&[GATED_NORM_MULTIROW_WIDTH, 16], Dtype::Bfloat16),
        ) else {
            return;
        };
        for tokens in [128, 2048] {
            let (Ok(x), Ok(residual)) = (
                ops::zeros_dtype(&[tokens, GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
                ops::zeros_dtype(&[tokens, GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
            ) else {
                continue;
            };
            if let Ok(out) = compiled_gated_norm(&x, &norm, &up, &down) {
                let _ = transforms::eval([&out]);
            }
            if let Ok(out) = compiled_gated_norm_residual(&x, &norm, &up, &down, &residual) {
                let _ = transforms::eval([&out]);
            }
        }
        if !gated_norm_metal_enabled() || !gated_norm_multirow_enabled() {
            return;
        }
        for tokens in [512, 1024, 2048] {
            let (Ok(x), Ok(residual)) = (
                ops::zeros_dtype(&[tokens, GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
                ops::zeros_dtype(&[tokens, GATED_NORM_MULTIROW_WIDTH], Dtype::Bfloat16),
            ) else {
                continue;
            };
            for residual_input in [None, Some(&residual)] {
                if let Ok(out) = gated_norm_multirow_mlp(&x, &norm, &up, &down, residual_input) {
                    let _ = transforms::eval([&out]);
                }
            }
        }
    });
}

/// RMS normalization followed by GigaChat's low-rank multiplicative gate.
#[derive(Debug, Clone)]
pub struct GatedNorm {
    pub weight: Array,
    pub gate_up_projection: Linear,
    pub gate_down_projection: Linear,
}

impl GatedNorm {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if let (
            Linear::Dense { weight: up_weight },
            Linear::Dense {
                weight: down_weight,
            },
        ) = (&self.gate_up_projection, &self.gate_down_projection)
        {
            if gated_norm_metal_enabled()
                && gated_norm_metal_eligible(x, &self.weight, up_weight, down_weight)
            {
                return gated_norm_metal(x, &self.weight, up_weight, down_weight, None);
            }
            if gated_norm_metal_enabled()
                && gated_norm_multirow_enabled()
                && gated_norm_multirow_eligible(x, &self.weight, up_weight, down_weight)
            {
                return gated_norm_multirow_mlp(x, &self.weight, up_weight, down_weight, None);
            }
            return compiled_gated_norm(x, &self.weight, up_weight, down_weight);
        }
        self.forward_uncompiled(x)
    }

    pub fn forward_residual(&self, x: &Array, residual: &Array) -> Result<Array> {
        static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let forced = *FORCED.get_or_init(|| match std::env::var("GIGA_RESIDUAL_NORM").as_deref() {
            Ok("fused") => Some(true),
            Ok("separate") => Some(false),
            _ => None,
        });
        if let (
            Linear::Dense { weight: up_weight },
            Linear::Dense {
                weight: down_weight,
            },
        ) = (&self.gate_up_projection, &self.gate_down_projection)
            && gated_norm_metal_enabled()
            && gated_norm_metal_eligible(x, &self.weight, up_weight, down_weight)
        {
            if forced != Some(false)
                && residual.dtype() == Dtype::Bfloat16
                && residual.shape() == x.shape()
            {
                return gated_norm_metal(x, &self.weight, up_weight, down_weight, Some(residual));
            }
            return residual.add(gated_norm_metal(
                x,
                &self.weight,
                up_weight,
                down_weight,
                None,
            )?);
        }
        if let (
            Linear::Dense { weight: up_weight },
            Linear::Dense {
                weight: down_weight,
            },
        ) = (&self.gate_up_projection, &self.gate_down_projection)
            && forced != Some(false)
            && gated_norm_metal_enabled()
            && gated_norm_multirow_enabled()
            && gated_norm_multirow_eligible(x, &self.weight, up_weight, down_weight)
            && residual.dtype() == Dtype::Bfloat16
            && residual.shape() == x.shape()
        {
            return gated_norm_multirow_mlp(
                x,
                &self.weight,
                up_weight,
                down_weight,
                Some(residual),
            );
        }
        if !forced.unwrap_or_else(|| residual_norm_default(x.ndim(), x.shape()[0])) {
            return residual.add(self.forward(x)?);
        }
        if let (
            Linear::Dense { weight: up_weight },
            Linear::Dense {
                weight: down_weight,
            },
        ) = (&self.gate_up_projection, &self.gate_down_projection)
        {
            return compiled_gated_norm_residual(x, &self.weight, up_weight, down_weight, residual);
        }
        residual.add(self.forward_uncompiled(x)?)
    }

    fn forward_uncompiled(&self, x: &Array) -> Result<Array> {
        let normalized = fast::rms_norm(x, Some(&self.weight), RMS_EPSILON)?;
        let hidden = self.gate_up_projection.forward(&normalized)?;
        let gate = self
            .gate_down_projection
            .forward(&silu(&hidden)?)?
            .as_dtype(Dtype::Float32)?;
        let gate = nn::sigmoid(gate)?.as_dtype(Dtype::Bfloat16)?;
        (&normalized * array!(2.0).as_dtype(Dtype::Bfloat16)?).multiply(gate)
    }
}

fn gated_norm_metal_policy(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some("metal" | "on" | "fused") => true,
        Some(_) => false,
    }
}

fn gated_norm_metal_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| gated_norm_metal_policy(std::env::var("GIGA_GATED_NORM").ok().as_deref()))
}

fn gated_norm_metal_width(shape: &[i32]) -> Option<i32> {
    let width = match shape {
        [width] => *width,
        [1, width] => *width,
        _ => return None,
    };
    if matches!(width, 512 | 1536 | 2560) {
        Some(width)
    } else {
        None
    }
}

fn gated_norm_metal_eligible(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
) -> bool {
    let Some(width) = gated_norm_metal_width(x.shape()) else {
        return false;
    };
    x.dtype() == Dtype::Bfloat16
        && norm_weight.dtype() == Dtype::Bfloat16
        && norm_weight.shape() == [width]
        && up_weight.dtype() == Dtype::Bfloat16
        && up_weight.shape() == [16, width]
        && down_weight.dtype() == Dtype::Bfloat16
        && down_weight.shape() == [width, 16]
}

fn gated_norm_norm_up_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &[
            "off", "0", "false", "none", "split", "legacy", "compiled", "stock",
        ],
    )
}

fn gated_norm_norm_up_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        gated_norm_norm_up_policy(std::env::var("GIGA_GATED_NORM_NORM_UP").ok().as_deref())
    })
}

fn gated_norm_norm_up_fused_metal(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    width: i32,
    normalized_shape: &[i32],
) -> Result<(Array, Array)> {
    let group_threads = ((width / 4 + 31) / 32).max(8) * 32;
    thread_local! {
        static FUSED_KERNEL: RefCell<Option<fast::MetalKernel>> =
            const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &FUSED_KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_gated_norm_norm_up_silu",
                &["x", "norm_weight", "up_weight"],
                &["normalized", "hidden"],
                metal::GATED_NORM_NORM_UP_SILU,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let outputs = unsafe {
                // SAFETY: sixteen threadgroups each compute the exact norm and one
                // hidden row; threadgroup 0 writes the shared normalized vector.
                kernel.apply(
                    &[x, norm_weight, up_weight],
                    &[
                        fast::MetalKernelOutput {
                            shape: normalized_shape.to_vec(),
                            dtype: Dtype::Bfloat16,
                        },
                        fast::MetalKernelOutput {
                            shape: vec![16],
                            dtype: Dtype::Bfloat16,
                        },
                    ],
                    (16 * group_threads, 1, 1),
                    (group_threads, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("K".into(), fast::TemplateArg::Int(width)),
                            ("THREADS".into(), fast::TemplateArg::Int(group_threads)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            let mut outputs = outputs.into_iter();
            Ok((
                outputs.next().expect("fused normalized output"),
                outputs.next().expect("fused hidden output"),
            ))
        },
    )
}

fn gated_norm_metal_up(normalized: &Array, up_weight: &Array, width: i32) -> Result<Array> {
    thread_local! {
        static UP_KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &UP_KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_gated_norm_up_silu",
                &["normalized", "up_weight"],
                &["hidden"],
                metal::GATED_NORM_UP_SILU,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: sixteen threadgroups each write one disjoint BF16 hidden value;
                // reads stay within the width-element normalized vector and [16, width] weight.
                kernel.apply(
                    &[normalized, up_weight],
                    &[fast::MetalKernelOutput {
                        shape: vec![16],
                        dtype: Dtype::Bfloat16,
                    }],
                    (16 * 256, 1, 1),
                    (256, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![("K".into(), fast::TemplateArg::Int(width))],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn gated_norm_metal_down(
    normalized: &Array,
    hidden: &Array,
    down_weight: &Array,
    residual: &Array,
    width: i32,
    add_residual: bool,
    output_shape: &[i32],
) -> Result<Array> {
    thread_local! {
        static DOWN_KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &DOWN_KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_gated_norm_down_epilogue",
                &["normalized", "hidden", "down_weight", "residual"],
                &["out"],
                metal::GATED_NORM_DOWN_EPILOGUE,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: width / 32 threadgroups each cover 32 disjoint output rows; each
                // row reads 16 hidden values and its matching normalized/residual entries.
                kernel.apply(
                    &[normalized, hidden, down_weight, residual],
                    &[fast::MetalKernelOutput {
                        shape: output_shape.to_vec(),
                        dtype: Dtype::Bfloat16,
                    }],
                    (width, 1, 1),
                    (32, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![(
                            "ADD_RESIDUAL".into(),
                            fast::TemplateArg::Bool(add_residual),
                        )],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn gated_norm_metal(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
    residual: Option<&Array>,
) -> Result<Array> {
    let width = gated_norm_metal_width(x.shape())
        .ok_or_else(|| Exception::custom("unsupported GatedNorm Metal width"))?;
    let (normalized, hidden) = if gated_norm_norm_up_enabled() {
        gated_norm_norm_up_fused_metal(x, norm_weight, up_weight, width, x.shape())?
    } else {
        let normalized = fast::rms_norm(x, Some(norm_weight), RMS_EPSILON)?;
        let hidden = gated_norm_metal_up(&normalized, up_weight, width)?;
        (normalized, hidden)
    };
    let residual_input = residual.unwrap_or(x);
    let output_shape = x.shape().to_vec();
    gated_norm_metal_down(
        &normalized,
        &hidden,
        down_weight,
        residual_input,
        width,
        residual.is_some(),
        &output_shape,
    )
}

const GATED_NORM_MULTIROW_WIDTH: i32 = 2560;

fn gated_norm_multirow_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &[
            "off", "0", "false", "none", "stock", "legacy", "compiled", "mlx",
        ],
    )
}

fn gated_norm_multirow_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        gated_norm_multirow_policy(std::env::var("GIGA_GATED_NORM_MULTIROW").ok().as_deref())
    })
}

fn gated_norm_multirow_partitions(tokens: i32) -> Option<i32> {
    if !(16..=GATED_NORM_MULTIROW_WIDTH).contains(&tokens) {
        return None;
    }
    // MLX splits K by next_power_of_2((K / 16) / ceil(M / 32)), clamped to 2..=32.
    let tile_m = (tokens + 31) / 32;
    let k_tiles = GATED_NORM_MULTIROW_WIDTH / 16;
    let raw = k_tiles / tile_m;
    if raw == 0 {
        return None;
    }
    let partitions = (raw as u32).next_power_of_two().clamp(2, 32) as i32;
    if k_tiles % partitions != 0 {
        return None;
    }
    Some(partitions)
}

fn gated_norm_multirow_eligible(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
) -> bool {
    let [tokens, width] = x.shape() else {
        return false;
    };
    *width == GATED_NORM_MULTIROW_WIDTH
        && (512..=2048).contains(tokens)
        && gated_norm_multirow_partitions(*tokens).is_some()
        && x.dtype() == Dtype::Bfloat16
        && norm_weight.dtype() == Dtype::Bfloat16
        && norm_weight.shape() == [GATED_NORM_MULTIROW_WIDTH]
        && up_weight.dtype() == Dtype::Bfloat16
        && up_weight.shape() == [16, GATED_NORM_MULTIROW_WIDTH]
        && down_weight.dtype() == Dtype::Bfloat16
        && down_weight.shape() == [GATED_NORM_MULTIROW_WIDTH, 16]
}

fn gated_norm_multirow_mlp(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
    residual: Option<&Array>,
) -> Result<Array> {
    let shape = x.shape();
    let tokens = shape[0];
    let partitions = gated_norm_multirow_partitions(tokens)
        .ok_or_else(|| Exception::custom("unsupported multi-row GatedNorm shape"))?;
    let add_residual = residual.is_some();
    let residual_input = residual.unwrap_or(x);
    let warps = partitions.clamp(8, 32);
    thread_local! {
        static KERNEL: RefCell<Option<fast::MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_gated_norm_multirow",
                &["x", "norm_weight", "up_weight", "down_weight", "residual"],
                &["out"],
                metal::GATED_NORM_MULTIROW,
                fast::MetalKernelOptions {
                    header: metal::GATED_NORM_MULTIROW_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: each threadgroup owns disjoint 8-row output blocks;
                // the up projection and down projection both use disjoint
                // column tiles and the shared RMS/hidden tiles are synchronized
                // by threadgroup barriers between phases.
                kernel.apply(
                    &[x, norm_weight, up_weight, down_weight, residual_input],
                    &[fast::MetalKernelOutput {
                        shape: shape.to_vec(),
                        dtype: Dtype::Bfloat16,
                    }],
                    (((tokens + 7) / 8) * warps * 32, 1, 1),
                    (warps * 32, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            (
                                "GN_WIDTH".into(),
                                fast::TemplateArg::Int(GATED_NORM_MULTIROW_WIDTH),
                            ),
                            ("GN_PARTITIONS".into(), fast::TemplateArg::Int(partitions)),
                            ("GN_WARPS".into(), fast::TemplateArg::Int(warps)),
                            (
                                "GN_ADD_RESIDUAL".into(),
                                fast::TemplateArg::Bool(add_residual),
                            ),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn residual_norm_default(ndim: usize, tokens: i32) -> bool {
    ndim == 2 && tokens == 512
}

fn compiled_gated_norm(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayGraph>> =
            const { RefCell::new(None) };
    }
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                |args: &[Array]| Ok(vec![gated_norm_graph(args)?]),
                true,
            ))
        });
        let args = [
            x.clone(),
            norm_weight.clone(),
            up_weight.clone(),
            down_weight.clone(),
        ];
        Ok(compiled(&args)?.remove(0))
    })
}

fn compiled_gated_norm_residual(
    x: &Array,
    norm_weight: &Array,
    up_weight: &Array,
    down_weight: &Array,
    residual: &Array,
) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayGraph>> =
            const { RefCell::new(None) };
    }
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                |args: &[Array]| {
                    let normalized = gated_norm_graph(args)?;
                    Ok(vec![args[4].add(normalized)?])
                },
                true,
            ))
        });
        let args = [
            x.clone(),
            norm_weight.clone(),
            up_weight.clone(),
            down_weight.clone(),
            residual.clone(),
        ];
        Ok(compiled(&args)?.remove(0))
    })
}

fn gated_norm_graph(args: &[Array]) -> Result<Array> {
    let normalized = fast::rms_norm(&args[0], Some(&args[1]), RMS_EPSILON)?;
    let hidden = normalized.matmul(args[2].t())?;
    let hidden = hidden.multiply(nn::sigmoid(&hidden)?)?;
    let gate = hidden.matmul(args[3].t())?.as_dtype(Dtype::Float32)?;
    let gate = nn::sigmoid(gate)?.as_dtype(Dtype::Bfloat16)?;
    (&normalized * array!(2.0).as_dtype(Dtype::Bfloat16)?).multiply(gate)
}

/// GigaChat's clipped SwiGLU feed-forward network.
#[derive(Debug, Clone)]
pub struct Mlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl Mlp {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if matches!(
            (&self.gate_proj, &self.up_proj, &self.down_proj),
            (
                Linear::Affine { .. },
                Linear::Affine { .. },
                Linear::Affine { .. }
            )
        ) {
            if [&self.gate_proj, &self.up_proj, &self.down_proj]
                .into_iter()
                .any(|projection| projection.bits() != 8)
            {
                return self.forward_non_q8_affine(x);
            }
            return compiled_mlp_q8(x, &self.gate_proj, &self.up_proj, &self.down_proj);
        }
        self.forward_uncompiled(x)
    }

    #[inline(never)]
    fn forward_non_q8_affine(&self, x: &Array) -> Result<Array> {
        if mlp_compile_affine_enabled()
            && compiled_affine_eligible_shape(x)
            && let Some(bits) = self.uniform_affine_bits()
            && matches!(bits, 4 | 6)
        {
            return compiled_mlp_affine(x, &self.gate_proj, &self.up_proj, &self.down_proj, bits);
        }
        self.forward_uncompiled(x)
    }

    fn uniform_affine_bits(&self) -> Option<u8> {
        match (&self.gate_proj, &self.up_proj, &self.down_proj) {
            (
                Linear::Affine {
                    bits: gate_bits, ..
                },
                Linear::Affine { bits: up_bits, .. },
                Linear::Affine {
                    bits: down_bits, ..
                },
            ) if gate_bits == up_bits && up_bits == down_bits => Some(*gate_bits),
            _ => None,
        }
    }

    #[cfg(test)]
    fn forward_with_compile_policy(&self, x: &Array, compile_affine: bool) -> Result<Array> {
        match self.uniform_affine_bits() {
            Some(8) => compiled_mlp_q8(x, &self.gate_proj, &self.up_proj, &self.down_proj),
            Some(bits @ (4 | 6)) if compile_affine => {
                compiled_mlp_affine(x, &self.gate_proj, &self.up_proj, &self.down_proj, bits)
            }
            _ => self.forward_uncompiled(x),
        }
    }

    fn forward_uncompiled(&self, x: &Array) -> Result<Array> {
        let gate = self.gate_proj.forward(x)?;
        let gate = ops::minimum(gate, array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?)?;
        let up = ops::clip(
            self.up_proj.forward(x)?,
            (
                array!(-MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
                array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
            ),
        )?;
        self.down_proj.forward(&silu(&gate)?.multiply(up)?)
    }
}

fn compiled_affine_eligible_shape(x: &Array) -> bool {
    let shape = x.shape();
    !shape.is_empty() && x.size() == shape[shape.len() - 1] as usize
}

fn mlp_compile_affine_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "uncompiled", "legacy"],
    )
}

fn mlp_compile_affine_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mlp_compile_affine_policy(std::env::var("GIGA_MLP_COMPILE").ok().as_deref())
    })
}

thread_local! {
    static COMPILED_MLP_Q4: RefCell<Option<CompiledArrayGraph>> = const { RefCell::new(None) };
    static COMPILED_MLP_Q6: RefCell<Option<CompiledArrayGraph>> = const { RefCell::new(None) };
}

fn compiled_mlp_affine(
    x: &Array,
    gate: &Linear,
    up: &Linear,
    down: &Linear,
    bits: u8,
) -> Result<Array> {
    match bits {
        4 => COMPILED_MLP_Q4.with(|slot| compiled_mlp(slot, x, gate, up, down, bits)),
        6 => COMPILED_MLP_Q6.with(|slot| compiled_mlp(slot, x, gate, up, down, bits)),
        _ => unreachable!(),
    }
}

fn compiled_mlp_q8(x: &Array, gate: &Linear, up: &Linear, down: &Linear) -> Result<Array> {
    thread_local! {
        static COMPILED: RefCell<Option<CompiledArrayGraph>> =
            const { RefCell::new(None) };
    }
    COMPILED.with(|slot| compiled_mlp(slot, x, gate, up, down, 8))
}

fn compiled_mlp(
    slot: &RefCell<Option<CompiledArrayGraph>>,
    x: &Array,
    gate: &Linear,
    up: &Linear,
    down: &Linear,
    bits: u8,
) -> Result<Array> {
    let mut compiled = slot.borrow_mut();
    let compiled = compiled.get_or_insert_with(|| {
        Box::new(transforms::compile::compile(
            move |args: &[Array]| {
                let linear = |offset: usize| Linear::Affine {
                    weight: args[offset].clone(),
                    scales: args[offset + 1].clone(),
                    biases: args[offset + 2].clone(),
                    bits,
                };
                Ok(vec![q8_mlp_graph(
                    &args[0],
                    &linear(1),
                    &linear(4),
                    &linear(7),
                )?])
            },
            true,
        ))
    });
    let mut args = vec![x.clone()];
    for linear in [gate, up, down] {
        let Linear::Affine {
            weight,
            scales,
            biases,
            bits: linear_bits,
        } = linear
        else {
            unreachable!()
        };
        debug_assert_eq!(*linear_bits, bits);
        args.extend([weight.clone(), scales.clone(), biases.clone()]);
    }
    Ok(compiled(&args)?.remove(0))
}

pub(crate) fn q8_mlp_graph(
    x: &Array,
    gate_proj: &Linear,
    up_proj: &Linear,
    down_proj: &Linear,
) -> Result<Array> {
    let gate = gate_proj.forward_stock(x)?;
    let gate = ops::minimum(gate, array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?)?;
    let up = ops::clip(
        up_proj.forward_stock(x)?,
        (
            array!(-MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
            array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
        ),
    )?;
    let hidden = gate.multiply(nn::sigmoid(&gate)?)?.multiply(up)?;
    down_proj.forward_stock(&hidden)
}

fn greedy_argmax_policy(value: Option<&str>) -> bool {
    default_on_policy(
        value,
        &["off", "0", "false", "none", "stock", "legacy", "mlx"],
    )
}

fn greedy_argmax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| greedy_argmax_policy(std::env::var("GIGA_GREEDY_ARGMAX").ok().as_deref()))
}

// Largest length whose 32-block chunk rounding and final block end stay in int32.
const GREEDY_ARGMAX_MAX_LEN: usize = 0x7fff_ff80;

fn greedy_argmax_shape_supported(ndim: usize, dtype: Dtype, len: usize) -> bool {
    ndim == 1 && dtype == Dtype::Bfloat16 && (1..=GREEDY_ARGMAX_MAX_LEN).contains(&len)
}

fn greedy_argmax_eligible(logits: &Array) -> bool {
    greedy_argmax_shape_supported(logits.ndim(), logits.dtype(), logits.size())
}

fn greedy_argmax_uncapped_metal_impl(logits: &Array) -> Result<Array> {
    thread_local! {
        static BLOCKS_KERNEL: RefCell<Option<fast::MetalKernel>> =
            const { RefCell::new(None) };
        static FINAL_KERNEL: RefCell<Option<fast::MetalKernel>> =
            const { RefCell::new(None) };
    }
    let partials = with_cached_metal_kernel(
        &BLOCKS_KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_greedy_argmax_blocks",
                &["logits"],
                &["keys", "info"],
                metal::GREEDY_ARGMAX_BLOCKS,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let outputs = unsafe {
                // SAFETY: each of 32 threadgroups writes one disjoint key/info pair;
                // all reads stay inside the contiguous 1D BF16 logits array.
                kernel.apply(
                    &[logits],
                    &[
                        fast::MetalKernelOutput {
                            shape: vec![32],
                            dtype: Dtype::Uint32,
                        },
                        fast::MetalKernelOutput {
                            shape: vec![32],
                            dtype: Dtype::Uint32,
                        },
                    ],
                    (32 * 256, 1, 1),
                    (256, 1, 1),
                    fast::MetalKernelApplyOptions::default(),
                )?
            };
            Ok(outputs)
        },
    )?;
    with_cached_metal_kernel(
        &FINAL_KERNEL,
        || {
            fast::MetalKernel::new(
                "giga_greedy_argmax_final",
                &["keys", "infos"],
                &["token"],
                metal::GREEDY_ARGMAX_FINAL,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: one simdgroup reads the 32 partial keys/info pairs and
                // writes the single token index (or the non-finite sentinel).
                kernel.apply(
                    &[&partials[0], &partials[1]],
                    &[fast::MetalKernelOutput {
                        shape: vec![1],
                        dtype: Dtype::Uint32,
                    }],
                    (32, 1, 1),
                    (32, 1, 1),
                    fast::MetalKernelApplyOptions::default(),
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

pub(crate) fn greedy_argmax_uncapped_metal(logits: &Array) -> Result<Option<Array>> {
    if !greedy_argmax_enabled() || !greedy_argmax_eligible(logits) {
        return Ok(None);
    }
    greedy_argmax_uncapped_metal_impl(logits).map(Some)
}

/// Applies the final `30 * tanh(logits / 30)` cap with an FP32 tanh and BF16 output.
pub fn soft_cap_logits(logits: &Array) -> Result<Array> {
    let logits = logits.as_dtype(Dtype::Float32)?;
    (ops::tanh(logits / LOGIT_SOFT_CAP)? * LOGIT_SOFT_CAP).as_dtype(Dtype::Bfloat16)
}

/// Generates the 32 FP32 inverse frequencies used by the legacy YaRN RoPE path.
pub fn yarn_frequencies() -> Result<Array> {
    const BASE: f64 = 100_000.0;
    const ORIGINAL_ROTATIONS: f64 = 32.0;
    const EXTENDED_ROTATIONS: f64 = 1.0;
    const ORIGINAL_CONTEXT: f64 = 32_768.0;
    const SCALE: f64 = 32.0;

    fn correction(rotations: f64) -> f64 {
        32.0 * (ORIGINAL_CONTEXT / (rotations * 2.0 * std::f64::consts::PI)).ln() / BASE.ln()
    }

    let low = correction(ORIGINAL_ROTATIONS).floor() as f32;
    let high = correction(EXTENDED_ROTATIONS).ceil() as f32;
    let indices = ops::arange::<_, f32>(None, YARN_FREQUENCY_COUNT, None)?;
    let ramp = ops::clip((&indices - low) / (high - low), (0.0, 1.0))?;
    let inverse = ops::power(
        Array::from_f32(BASE as f32),
        (-indices) / YARN_FREQUENCY_COUNT,
    )?;
    inverse.multiply(array!(1.0) - &ramp + ramp / SCALE as f32)
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::test_support::{
        assert_bf16_close, assert_default_on_metal_policy, bf16_array, dense, round_bf16,
    };

    fn reference_linear(x: &[f32], weights: &[f32], rows: usize, inputs: usize) -> Vec<f32> {
        weights
            .chunks_exact(inputs)
            .map(|weight| {
                let sum = weight
                    .iter()
                    .zip(x)
                    .fold(0.0, |sum, (&weight, &x)| sum + x * weight);
                round_bf16(sum)
            })
            .take(rows)
            .collect()
    }

    fn reference_silu(value: f32) -> f32 {
        round_bf16(value / (1.0 + (-value).exp()))
    }

    #[test]
    fn dense_linear_matches_cpu_reference_for_bf16_batches() {
        let x_values = [
            1.0, -2.0, 0.5, 0.25, 3.0, -1.5, -0.75, 2.0, 4.0, 1.25, -0.5, 0.125,
        ];
        let weights = [
            0.5, -1.0, 2.0, -1.5, 0.25, 0.75, 2.0, 1.0, -0.5, 0.125, -0.25, 1.5,
        ];
        let x = bf16_array(&x_values, &[2, 2, 3]);

        let output = dense(&weights, &[4, 3]).forward(&x).unwrap();

        let expected = x_values
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|row| reference_linear(row, &weights, 4, 3))
            .collect::<Vec<_>>();
        assert_eq!(output.shape(), [2, 2, 4]);
        assert_bf16_close(&output, &expected, 1);
    }

    #[test]
    fn greedy_argmax_metal_matches_stock_bf16_and_detects_nan() {
        use mlx_rs::ops::indexing::argmax;

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / 16_777_216.0) * 8.0 - 4.0
        };
        for len in [1usize, 3, 31, 32, 33, 100, 2004 * 32, 128_256] {
            let values: Vec<f32> = (0..len).map(|_| next()).collect();
            let logits = bf16_array(&values, &[len as i32]);
            let expected = argmax(&logits, None).unwrap().item_exact::<u32>();
            let actual = greedy_argmax_uncapped_metal_impl(&logits)
                .unwrap()
                .item_exact::<u32>();
            assert_eq!(actual, expected, "length {len}");
        }
        let valid_cases: &[&[f32]] = &[
            &[1.0, 3.0, 3.0, 2.0],
            &[3.0, 3.0, 3.0],
            &[-0.0, 0.0, -0.0],
            &[f32::NEG_INFINITY, -1000.0, -1000.0],
            &[-1.0, f32::INFINITY, 30.0, f32::INFINITY],
            &[f32::NEG_INFINITY, f32::INFINITY],
        ];
        for values in valid_cases {
            let logits = bf16_array(values, &[values.len() as i32]);
            let expected = argmax(&logits, None).unwrap().item_exact::<u32>();
            let actual = greedy_argmax_uncapped_metal_impl(&logits)
                .unwrap()
                .item_exact::<u32>();
            assert_eq!(actual, expected, "values {values:?}");
        }
        for values in [
            vec![0.0_f32, f32::NAN, 1.0],
            vec![f32::INFINITY, f32::NAN],
            vec![f32::NAN],
        ] {
            let logits = bf16_array(&values, &[values.len() as i32]);
            let actual = greedy_argmax_uncapped_metal_impl(&logits)
                .unwrap()
                .item_exact::<u32>();
            assert_eq!(actual, u32::MAX, "values {values:?}");
        }
    }

    #[test]
    fn greedy_argmax_policy_defaults_on_with_explicit_fallbacks() {
        assert_default_on_metal_policy(greedy_argmax_policy);
        assert!(greedy_argmax_policy(Some("force")));
        assert!(!greedy_argmax_policy(Some("none")));
    }

    #[test]
    fn greedy_argmax_eligibility_requires_nonempty_1d_bf16() {
        let vector = bf16_array(&[1.0, 2.0], &[2]);
        assert!(greedy_argmax_eligible(&vector));
        let row = bf16_array(&[1.0, 2.0], &[1, 2]);
        assert!(!greedy_argmax_eligible(&row));
        let float = ops::zeros_dtype(&[2], Dtype::Float32).unwrap();
        assert!(!greedy_argmax_eligible(&float));
        let empty = ops::zeros_dtype(&[0], Dtype::Bfloat16).unwrap();
        assert!(!greedy_argmax_eligible(&empty));
        assert!(greedy_argmax_shape_supported(
            1,
            Dtype::Bfloat16,
            GREEDY_ARGMAX_MAX_LEN
        ));
        assert!(!greedy_argmax_shape_supported(
            1,
            Dtype::Bfloat16,
            GREEDY_ARGMAX_MAX_LEN + 1
        ));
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

    fn q8_linear(packed: Vec<u32>, scales: &[f32], biases: &[f32], rows: i32) -> Linear {
        let groups = scales.len() as i32 / rows;
        Linear::Affine {
            weight: Array::from_slice(&packed, &[rows, packed.len() as i32 / rows]),
            scales: bf16_array(scales, &[rows, groups]),
            biases: bf16_array(biases, &[rows, groups]),
            bits: 8,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_q8(
        x: &[f32],
        quantized: &[u8],
        scales: &[f32],
        biases: &[f32],
        rows: usize,
        inputs: usize,
    ) -> Vec<f32> {
        let groups = inputs / 64;
        (0..rows)
            .map(|row| {
                let sum = (0..inputs).fold(0.0, |sum, input| {
                    let group = input / 64;
                    let scale = scales[row * groups + group];
                    let bias = biases[row * groups + group];
                    let weight = f32::from(quantized[row * inputs + input]) * scale + bias;
                    sum + x[input] * weight
                });
                round_bf16(sum)
            })
            .collect()
    }

    #[test]
    fn q8_packed_words_use_little_endian_bytes_and_affine_bias() {
        let mut quantized = vec![0_u8; 64];
        quantized[..8].copy_from_slice(&[0, 1, 2, 3, 255, 254, 253, 252]);
        assert_eq!(pack_q8(&quantized)[..2], [0x0302_0100, 0xfcfd_feff]);
        let linear = q8_linear(pack_q8(&quantized), &[0.5], &[-1.0], 1);
        let x = bf16_array(&vec![1.0; 64], &[64]);

        let output = linear.forward(&x).unwrap();

        let expected = reference_q8(&vec![1.0; 64], &quantized, &[0.5], &[-1.0], 1, 64);
        assert_eq!(output.shape(), [1]);
        assert_bf16_close(&output, &expected, 1);
    }

    #[test]
    fn affine_linear_supports_q4_q6_and_q8_stock_execution() {
        let weights = bf16_array(
            &(0..128)
                .map(|index| (index % 23) as f32 * 0.03125 - 0.375)
                .collect::<Vec<_>>(),
            &[2, 64],
        );
        let x = bf16_array(
            &(0..192)
                .map(|index| (index % 19) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[3, 64],
        );
        for bits in [4, 6, 8] {
            let (weight, scales, biases) = ops::quantize(
                &weights,
                ops::QuantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(bits),
                },
            )
            .unwrap();
            let biases = biases.expect("affine quantization returns biases");
            let linear = Linear::Affine {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                bits: bits as u8,
            };
            let actual = linear.forward(&x).unwrap();
            let dequantized = ops::dequantize(
                &weight,
                &scales,
                Some(&biases),
                ops::DequantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(bits),
                },
            )
            .unwrap();
            let expected = x.matmul(dequantized.t()).unwrap();
            assert_eq!(linear.bits(), bits as u8);
            assert_eq!(actual.shape(), [3, 2]);
            let actual = actual.to_vec_cast::<f32>().unwrap();
            let expected = expected.to_vec_cast::<f32>().unwrap();
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 0.0625,
                    "bits={bits} element={index}: got {actual}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn q8_covers_every_byte_multiple_groups_and_decode_batch_sizes() {
        const INPUTS: usize = 256;
        const ROWS: usize = 2;
        let quantized = (0..ROWS * INPUTS)
            .map(|index| ((index + index / INPUTS * 67) % 256) as u8)
            .collect::<Vec<_>>();
        assert_eq!(quantized[..INPUTS], (0_u8..=255).collect::<Vec<_>>());
        let scales = [0.03125, 0.0625, 0.125, 0.25, 0.25, 0.125, 0.0625, 0.03125];
        let biases = [-0.5, 0.25, -0.125, 0.75, 0.5, -0.25, 0.125, -0.75];
        let linear = q8_linear(pack_q8(&quantized), &scales, &biases, ROWS as i32);

        for batch in [1_usize, 2, 4, 8] {
            let x_values = (0..batch * INPUTS)
                .map(|index| 0.125 + (index % 13) as f32 * 0.0625)
                .map(round_bf16)
                .collect::<Vec<_>>();
            let x = bf16_array(&x_values, &[batch as i32, INPUTS as i32]);
            let output = linear.forward(&x).unwrap();

            let expected = x_values
                .as_chunks::<INPUTS>()
                .0
                .iter()
                .flat_map(|row| reference_q8(row, &quantized, &scales, &biases, ROWS, INPUTS))
                .collect::<Vec<_>>();
            assert_eq!(output.shape(), [batch as i32, ROWS as i32]);
            assert_bf16_close(&output, &expected, 4);
        }
    }

    #[test]
    fn compiled_q8_mlp_matches_uncompiled_for_decode_and_prefill() {
        let projection = |rows: usize, inputs: usize, offset: usize| {
            let quantized = (0..rows * inputs)
                .map(|index| ((index + offset) % 256) as u8)
                .collect::<Vec<_>>();
            let groups = inputs / 64;
            let scales = (0..rows * groups)
                .map(|index| 0.015625 * (1 + index % 4) as f32)
                .collect::<Vec<_>>();
            let biases = (0..rows * groups)
                .map(|index| (index % 5) as f32 * 0.0625 - 0.125)
                .collect::<Vec<_>>();
            q8_linear(pack_q8(&quantized), &scales, &biases, rows as i32)
        };
        let mlp = Mlp {
            gate_proj: projection(128, 64, 3),
            up_proj: projection(128, 64, 67),
            down_proj: projection(64, 128, 131),
        };
        let x_values = (0..128)
            .map(|index| (index % 17) as f32 * 0.0625 - 0.5)
            .collect::<Vec<_>>();
        for shape in [vec![64], vec![2, 64]] {
            let size = shape.iter().product::<i32>() as usize;
            let x = bf16_array(&x_values[..size], &shape);

            let output = mlp.forward(&x).unwrap();
            let expected = mlp.forward_uncompiled(&x).unwrap();

            assert_eq!(output.shape(), expected.shape());
            assert_bf16_close(&output, &expected.to_vec_cast::<f32>().unwrap(), 4);
            assert!(
                output
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    #[test]
    fn compiled_affine_mlp_matches_uncompiled_across_bits_and_shapes() {
        let affine = |rows: usize, inputs: usize, bits: u8, seed: u64| {
            let weights = bf16_array(
                &synthetic_bf16(seed, rows * inputs, 0.5),
                &[rows as i32, inputs as i32],
            );
            let (weight, scales, biases) = ops::quantize(
                &weights,
                ops::QuantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(bits as i32),
                },
            )
            .unwrap();
            Linear::Affine {
                weight,
                scales,
                biases: biases.expect("affine quantization returns biases"),
                bits,
            }
        };
        for bits in [4, 6, 8] {
            let mlp = Mlp {
                gate_proj: affine(128, 64, bits, 11 + bits as u64),
                up_proj: affine(128, 64, bits, 23 + bits as u64),
                down_proj: affine(64, 128, bits, 37 + bits as u64),
            };
            let x_values = synthetic_bf16(41 + bits as u64, 2 * 64, 9.0);
            for shape in [vec![64], vec![2, 64]] {
                let size = shape.iter().product::<i32>() as usize;
                let x = bf16_array(&x_values[..size], &shape);
                let compiled = mlp.forward_with_compile_policy(&x, true).unwrap();
                let fallback = mlp.forward_with_compile_policy(&x, false).unwrap();
                let uncompiled = mlp.forward_uncompiled(&x).unwrap();
                assert_eq!(
                    compiled.to_vec_exact::<bf16>().unwrap(),
                    uncompiled.to_vec_exact::<bf16>().unwrap(),
                    "bits={bits} shape={shape:?}"
                );
                assert_eq!(
                    fallback.to_vec_exact::<bf16>().unwrap(),
                    uncompiled.to_vec_exact::<bf16>().unwrap(),
                    "fallback bits={bits} shape={shape:?}"
                );
            }
        }
    }

    #[test]
    fn compiled_affine_mlp_shape_gate_is_single_row() {
        assert!(compiled_affine_eligible_shape(&bf16_array(
            &[0.0; 64],
            &[64]
        )));
        assert!(compiled_affine_eligible_shape(&bf16_array(
            &[0.0; 64],
            &[1, 64]
        )));
        assert!(!compiled_affine_eligible_shape(&bf16_array(
            &[0.0; 128],
            &[2, 64]
        )));
    }

    #[test]
    fn mlp_compile_affine_policy_defaults_on_with_explicit_off() {
        assert!(mlp_compile_affine_policy(None));
        for enabled in ["on", "1", "all", "affine"] {
            assert!(mlp_compile_affine_policy(Some(enabled)));
        }
        for disabled in ["off", "0", "false", "none", "uncompiled", "legacy"] {
            assert!(!mlp_compile_affine_policy(Some(disabled)));
        }
    }

    #[test]
    fn compiled_clipped_swiglu_matches_reference_for_extremes_and_multiple_shapes() {
        let gate = (0..16)
            .map(|index| (index as f32 - 8.0) * 2.0)
            .collect::<Vec<_>>();
        let up = (0..16)
            .map(|index| (8 - index) as f32 * 1.5)
            .collect::<Vec<_>>();
        for shape in [vec![16], vec![2, 8]] {
            let output =
                clipped_swiglu(&bf16_array(&gate, &shape), &bf16_array(&up, &shape)).unwrap();
            let expected = gate
                .iter()
                .zip(&up)
                .map(|(&gate, &up)| {
                    let gate = round_bf16(gate).min(MLP_CLIP);
                    let up = round_bf16(up).clamp(-MLP_CLIP, MLP_CLIP);
                    round_bf16(reference_silu(gate) * up)
                })
                .collect::<Vec<_>>();
            assert_bf16_close(&output, &expected, 2);
            assert!(
                output
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    #[test]
    fn cached_silu_matches_reference_across_decode_and_prefill_shapes() {
        let values = (0..64)
            .map(|index| (index as f32 - 32.0) * 0.125)
            .collect::<Vec<_>>();
        for shape in [vec![16], vec![2, 16], vec![4, 8], vec![64]] {
            let size = shape.iter().product::<i32>() as usize;
            let input = bf16_array(&values[..size], &shape);

            let output = silu(&input).unwrap();

            let expected = input
                .to_vec_cast::<f32>()
                .unwrap()
                .into_iter()
                .map(reference_silu)
                .collect::<Vec<_>>();
            assert_bf16_close(&output, &expected, 2);
            assert!(expected.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn gated_norm_matches_cpu_reference_including_gate_rank_and_casts() {
        const HIDDEN: usize = 4;
        const GATE_RANK: usize = 16;
        let x_values = [0.0001, -0.0002, 0.0003, -0.0004, 1.0, -2.0, 0.5, 0.25].map(round_bf16);
        let norm_weights = [1.0, 0.5, -1.5, 2.0];
        let up_weights = (0..GATE_RANK * HIDDEN)
            .map(|index| ((index % 7) as f32 - 3.0) * 0.25)
            .collect::<Vec<_>>();
        let down_weights = (0..HIDDEN * GATE_RANK)
            .map(|index| ((index % 9) as f32 - 4.0) * 0.125)
            .collect::<Vec<_>>();
        let norm = GatedNorm {
            weight: bf16_array(&norm_weights, &[HIDDEN as i32]),
            gate_up_projection: dense(&up_weights, &[GATE_RANK as i32, HIDDEN as i32]),
            gate_down_projection: dense(&down_weights, &[HIDDEN as i32, GATE_RANK as i32]),
        };

        let input = bf16_array(&x_values, &[2, HIDDEN as i32]);
        let output = norm.forward(&input).unwrap();
        let fallback = norm.forward_uncompiled(&input).unwrap();
        assert_eq!(
            output.to_vec_cast::<f32>().unwrap(),
            fallback.to_vec_cast::<f32>().unwrap()
        );

        let mut expected = Vec::new();
        for x in x_values.as_chunks::<HIDDEN>().0 {
            let mean_square = x.iter().map(|value| value * value).sum::<f32>() / HIDDEN as f32;
            let normalized = x
                .iter()
                .zip(norm_weights)
                .map(|(&x, weight)| {
                    round_bf16(x * (mean_square + RMS_EPSILON).sqrt().recip() * weight)
                })
                .collect::<Vec<_>>();
            let gate_hidden = reference_linear(&normalized, &up_weights, GATE_RANK, HIDDEN)
                .into_iter()
                .map(reference_silu)
                .collect::<Vec<_>>();
            let gate = reference_linear(&gate_hidden, &down_weights, HIDDEN, GATE_RANK);
            expected.extend(normalized.into_iter().zip(gate).map(|(normalized, gate)| {
                let gate = round_bf16(1.0 / (1.0 + (-gate).exp()));
                round_bf16(round_bf16(normalized * 2.0) * gate)
            }));
        }
        assert_bf16_close(&output, &expected, 3);
    }

    #[test]
    fn gated_norm_zero_input_uses_epsilon_and_stays_zero() {
        let norm = GatedNorm {
            weight: bf16_array(&[2.0, -3.0], &[2]),
            gate_up_projection: dense(&[0.5; 32], &[16, 2]),
            gate_down_projection: dense(&[-0.25; 32], &[2, 16]),
        };

        let output = norm.forward(&bf16_array(&[0.0, 0.0], &[2])).unwrap();

        assert_bf16_close(&output, &[0.0, 0.0], 0);
    }

    #[test]
    fn gated_norm_metal_matches_compiled_graph_bitwise() {
        const RANK: usize = 16;
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        for hidden in [512usize, 1536, 2560] {
            let norm_weight: Vec<f32> = (0..hidden).map(|_| 0.5 + next()).collect();
            let up: Vec<f32> = (0..RANK * hidden).map(|_| next() * 0.05).collect();
            let down: Vec<f32> = (0..hidden * RANK).map(|_| next() * 0.25).collect();
            let nw = bf16_array(&norm_weight, &[hidden as i32]);
            let up_w = bf16_array(&up, &[RANK as i32, hidden as i32]);
            let down_w = bf16_array(&down, &[hidden as i32, RANK as i32]);
            let x_values: Vec<f32> = (0..hidden).map(|_| next() * 3.0).collect();
            let residual_values: Vec<f32> = (0..hidden).map(|_| next() * 2.0).collect();
            for shape in [vec![hidden as i32], vec![1, hidden as i32]] {
                let x = bf16_array(&x_values, &shape);
                let residual = bf16_array(&residual_values, &shape);
                let expected = compiled_gated_norm(&x, &nw, &up_w, &down_w).unwrap();
                let actual = gated_norm_metal(&x, &nw, &up_w, &down_w, None).unwrap();
                assert_eq!(
                    actual.to_vec_exact::<bf16>().unwrap(),
                    expected.to_vec_exact::<bf16>().unwrap()
                );
                assert_eq!(actual.shape(), expected.shape());
                let expected_res = residual.add(&expected).unwrap();
                let actual_res =
                    gated_norm_metal(&x, &nw, &up_w, &down_w, Some(&residual)).unwrap();
                assert_eq!(
                    actual_res.to_vec_exact::<bf16>().unwrap(),
                    expected_res.to_vec_exact::<bf16>().unwrap()
                );
                let compiled_res =
                    compiled_gated_norm_residual(&x, &nw, &up_w, &down_w, &residual).unwrap();
                assert_eq!(
                    actual_res.to_vec_exact::<bf16>().unwrap(),
                    compiled_res.to_vec_exact::<bf16>().unwrap()
                );
            }
        }
    }

    #[test]
    fn gated_norm_norm_up_fused_matches_compiled_bitwise() {
        const RANK: usize = 16;
        let mut seed = 0x2468_ace1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        for hidden in [512usize, 1536, 2560] {
            let norm_weight: Vec<f32> = (0..hidden).map(|_| 0.5 + next()).collect();
            let up: Vec<f32> = (0..RANK * hidden).map(|_| next() * 0.05).collect();
            let down: Vec<f32> = (0..hidden * RANK).map(|_| next() * 0.25).collect();
            let nw = bf16_array(&norm_weight, &[hidden as i32]);
            let up_w = bf16_array(&up, &[RANK as i32, hidden as i32]);
            let down_w = bf16_array(&down, &[hidden as i32, RANK as i32]);
            let x_values: Vec<f32> = (0..hidden).map(|_| next() * 3.0).collect();
            let residual_values: Vec<f32> = (0..hidden).map(|_| next() * 2.0).collect();
            for shape in [vec![hidden as i32], vec![1, hidden as i32]] {
                let x = bf16_array(&x_values, &shape);
                let residual = bf16_array(&residual_values, &shape);
                let (normalized, hidden_values) =
                    gated_norm_norm_up_fused_metal(&x, &nw, &up_w, hidden as i32, x.shape())
                        .unwrap();
                let expected_normalized = fast::rms_norm(&x, Some(&nw), RMS_EPSILON).unwrap();
                assert_eq!(
                    normalized.to_vec_exact::<bf16>().unwrap(),
                    expected_normalized.to_vec_exact::<bf16>().unwrap()
                );
                let expected = compiled_gated_norm(&x, &nw, &up_w, &down_w).unwrap();
                let actual = gated_norm_metal_down(
                    &normalized,
                    &hidden_values,
                    &down_w,
                    &x,
                    hidden as i32,
                    false,
                    x.shape(),
                )
                .unwrap();
                assert_eq!(
                    actual.to_vec_exact::<bf16>().unwrap(),
                    expected.to_vec_exact::<bf16>().unwrap()
                );
                let expected_res =
                    compiled_gated_norm_residual(&x, &nw, &up_w, &down_w, &residual).unwrap();
                let actual_res = gated_norm_metal_down(
                    &normalized,
                    &hidden_values,
                    &down_w,
                    &residual,
                    hidden as i32,
                    true,
                    x.shape(),
                )
                .unwrap();
                assert_eq!(
                    actual_res.to_vec_exact::<bf16>().unwrap(),
                    expected_res.to_vec_exact::<bf16>().unwrap()
                );
            }
        }
    }

    #[test]
    fn gated_norm_multirow_matches_compiled_graph_bitwise() {
        const HIDDEN: usize = 2560;
        const RANK: usize = 16;
        let mut seed = 0x1357_9bdfu32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let norm_weight: Vec<f32> = (0..HIDDEN).map(|_| 0.5 + next()).collect();
        let up: Vec<f32> = (0..RANK * HIDDEN).map(|_| next() * 0.05).collect();
        let down: Vec<f32> = (0..HIDDEN * RANK).map(|_| next() * 0.25).collect();
        let nw = bf16_array(&norm_weight, &[HIDDEN as i32]);
        let up_w = bf16_array(&up, &[RANK as i32, HIDDEN as i32]);
        let down_w = bf16_array(&down, &[HIDDEN as i32, RANK as i32]);
        for tokens in [16usize, 65, 128, 512, 1024, 2048] {
            let x_values: Vec<f32> = (0..tokens * HIDDEN).map(|_| next() * 3.0).collect();
            let residual_values: Vec<f32> = (0..tokens * HIDDEN).map(|_| next() * 2.0).collect();
            let shape = [tokens as i32, HIDDEN as i32];
            let x = bf16_array(&x_values, &shape);
            let residual = bf16_array(&residual_values, &shape);
            let expected = compiled_gated_norm(&x, &nw, &up_w, &down_w).unwrap();
            let actual = gated_norm_multirow_mlp(&x, &nw, &up_w, &down_w, None).unwrap();
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "tokens={tokens}"
            );
            let expected_res =
                compiled_gated_norm_residual(&x, &nw, &up_w, &down_w, &residual).unwrap();
            let actual_res =
                gated_norm_multirow_mlp(&x, &nw, &up_w, &down_w, Some(&residual)).unwrap();
            assert_eq!(
                actual_res.to_vec_exact::<bf16>().unwrap(),
                expected_res.to_vec_exact::<bf16>().unwrap(),
                "residual tokens={tokens}"
            );
        }
    }

    #[test]
    fn gated_norm_multirow_policy_defaults_on_with_explicit_fallbacks() {
        assert!(gated_norm_multirow_policy(None));
        for value in [
            "off", "0", "false", "none", "stock", "legacy", "compiled", "mlx",
        ] {
            assert!(!gated_norm_multirow_policy(Some(value)), "value={value}");
        }
        for value in ["on", "1", "true", "metal", "fused", "force"] {
            assert!(gated_norm_multirow_policy(Some(value)), "value={value}");
        }
    }

    #[test]
    fn gated_norm_multirow_eligibility_is_512_to_2048_bf16_rank16() {
        const W: usize = 2560;
        let nw = bf16_array(&vec![1.0; W], &[W as i32]);
        let up = bf16_array(&vec![0.1; 16 * W], &[16, W as i32]);
        let down = bf16_array(&vec![0.1; W * 16], &[W as i32, 16]);
        for tokens in [512usize, 1024, 2048] {
            let x = bf16_array(&vec![0.5; tokens * W], &[tokens as i32, W as i32]);
            assert!(
                gated_norm_multirow_eligible(&x, &nw, &up, &down),
                "tokens={tokens}"
            );
        }
        for tokens in [16usize, 128, 511, 2049] {
            let x = bf16_array(&vec![0.5; tokens * W], &[tokens as i32, W as i32]);
            assert!(
                !gated_norm_multirow_eligible(&x, &nw, &up, &down),
                "tokens={tokens}"
            );
        }
        let x = bf16_array(&vec![0.5; 512 * W], &[512, W as i32]);
        let fp32_x = x.as_dtype(Dtype::Float32).unwrap();
        let wrong_up = bf16_array(&vec![0.1; 8 * W], &[8, W as i32]);
        assert!(!gated_norm_multirow_eligible(&fp32_x, &nw, &up, &down));
        assert!(!gated_norm_multirow_eligible(&x, &nw, &wrong_up, &down));
        let narrow = bf16_array(&vec![0.5; 512 * 512], &[512, 512]);
        let narrow_nw = bf16_array(&vec![1.0; 512], &[512]);
        let narrow_up = bf16_array(&vec![0.1; 16 * 512], &[16, 512]);
        let narrow_down = bf16_array(&vec![0.1; 512 * 16], &[512, 16]);
        assert!(!gated_norm_multirow_eligible(
            &narrow,
            &narrow_nw,
            &narrow_up,
            &narrow_down
        ));
    }

    #[test]
    fn gated_norm_norm_up_policy_defaults_on_with_explicit_fallbacks() {
        assert!(gated_norm_norm_up_policy(None));
        for enabled in ["on", "1", "true", "fused", "metal", "force", ""] {
            assert!(gated_norm_norm_up_policy(Some(enabled)));
        }
        for disabled in [
            "off", "0", "false", "none", "split", "legacy", "compiled", "stock",
        ] {
            assert!(!gated_norm_norm_up_policy(Some(disabled)));
        }
    }

    #[test]
    fn gated_norm_metal_policy_is_default_on_with_explicit_fallbacks() {
        assert!(gated_norm_metal_policy(None));
        for enabled in ["metal", "on", "fused"] {
            assert!(gated_norm_metal_policy(Some(enabled)));
        }
        for disabled in ["off", "compiled", "legacy", ""] {
            assert!(!gated_norm_metal_policy(Some(disabled)));
        }
    }

    #[test]
    fn gated_norm_metal_eligibility_is_single_token_bf16_rank16() {
        for width in [512usize, 1536, 2560] {
            let width_i32 = width as i32;
            let x = bf16_array(&vec![0.5; width], &[width_i32]);
            let x2 = bf16_array(&vec![0.5; width], &[1, width_i32]);
            let prefill = bf16_array(&vec![0.5; 2 * width], &[2, width_i32]);
            let fp32_x = x.as_dtype(Dtype::Float32).unwrap();
            let nw = bf16_array(&vec![1.0; width], &[width_i32]);
            let wrong_nw = bf16_array(&vec![1.0; width], &[1, width_i32]);
            let up = bf16_array(&vec![0.1; 16 * width], &[16, width_i32]);
            let down = bf16_array(&vec![0.1; width * 16], &[width_i32, 16]);
            let wrong_up = bf16_array(&vec![0.1; 16 * width], &[width_i32, 16]);
            let wrong_down = bf16_array(&vec![0.1; width * 16], &[16, width_i32]);
            let wrong_rank_up = bf16_array(&vec![0.1; 8 * width], &[8, width_i32]);
            let wrong_rank_down = bf16_array(&vec![0.1; width * 8], &[width_i32, 8]);
            assert!(gated_norm_metal_eligible(&x, &nw, &up, &down));
            assert!(gated_norm_metal_eligible(&x2, &nw, &up, &down));
            assert!(!gated_norm_metal_eligible(&prefill, &nw, &up, &down));
            assert!(!gated_norm_metal_eligible(&fp32_x, &nw, &up, &down));
            assert!(!gated_norm_metal_eligible(&x, &wrong_nw, &up, &down));
            assert!(!gated_norm_metal_eligible(&x, &nw, &wrong_up, &down));
            assert!(!gated_norm_metal_eligible(&x, &nw, &up, &wrong_down));
            assert!(!gated_norm_metal_eligible(&x, &nw, &wrong_rank_up, &down));
            assert!(!gated_norm_metal_eligible(&x, &nw, &up, &wrong_rank_down));
        }
        let x = bf16_array(&vec![0.5; 1024], &[1024]);
        let nw = bf16_array(&vec![1.0; 1024], &[1024]);
        let up = bf16_array(&vec![0.1; 16 * 1024], &[16, 1024]);
        let down = bf16_array(&vec![0.1; 1024 * 16], &[1024, 16]);
        assert!(!gated_norm_metal_eligible(&x, &nw, &up, &down));
    }

    #[test]
    fn residual_norm_default_is_exactly_512_row_prefill() {
        assert!(residual_norm_default(2, 512));
        for (ndim, tokens) in [(1, 512), (2, 19), (2, 511), (2, 1024), (2, 2048)] {
            assert!(!residual_norm_default(ndim, tokens));
        }
    }

    #[test]
    fn compiled_residual_gated_norm_matches_separate_operations_exactly() {
        let norm = GatedNorm {
            weight: bf16_array(&[2.0, -3.0], &[2]),
            gate_up_projection: dense(&[0.5; 32], &[16, 2]),
            gate_down_projection: dense(&[-0.25; 32], &[2, 16]),
        };
        let input = bf16_array(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
        let residual = bf16_array(&[1.0, -0.5, -2.0, 0.75], &[2, 2]);
        let expected = residual.add(norm.forward(&input).unwrap()).unwrap();
        let actual = compiled_gated_norm_residual(
            &input,
            &norm.weight,
            match &norm.gate_up_projection {
                Linear::Dense { weight } => weight,
                _ => unreachable!(),
            },
            match &norm.gate_down_projection {
                Linear::Dense { weight } => weight,
                _ => unreachable!(),
            },
            &residual,
        )
        .unwrap();
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap()
        );
    }

    #[test]
    fn mlp_matches_cpu_reference_at_asymmetric_clipping_edges() {
        let x_values = [20.0, -20.0, -20.0, 20.0];
        let gate_weights = [1.0, 0.0, -1.0, 0.0, 0.05, 0.0, 0.0, 0.0];
        let up_weights = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let down_weights = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let mlp = Mlp {
            gate_proj: dense(&gate_weights, &[4, 2]),
            up_proj: dense(&up_weights, &[4, 2]),
            down_proj: dense(&down_weights, &[4, 4]),
        };

        let output = mlp.forward(&bf16_array(&x_values, &[2, 2])).unwrap();

        let mut expected = Vec::new();
        for x in x_values.as_chunks::<2>().0 {
            let gate = reference_linear(x, &gate_weights, 4, 2)
                .into_iter()
                .map(|value| value.min(10.0));
            let up = reference_linear(x, &up_weights, 4, 2)
                .into_iter()
                .map(|value| value.clamp(-10.0, 10.0));
            let hidden = gate
                .zip(up)
                .map(|(gate, up)| round_bf16(reference_silu(gate) * up))
                .collect::<Vec<_>>();
            expected.extend(reference_linear(&hidden, &down_weights, 4, 4));
        }
        assert!(expected[0] > 90.0);
        assert!(expected[1].abs() < 1e-5);
        assert!(expected[2] < -7.0);
        assert_bf16_close(&output, &expected, 2);
    }

    fn synthetic_bf16(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1_u64 << 24) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn assert_bitwise_q8_dense(rows: i32, inputs: i32, outputs: i32, tiles: &[i32], sgs: &[i32]) {
        let weights = bf16_array(
            &synthetic_bf16(
                (rows as u64) << 32 | (inputs as u64) << 16 | outputs as u64,
                (outputs * inputs) as usize,
                0.25,
            ),
            &[outputs, inputs],
        );
        let (weight, scales, biases) = ops::quantize(
            &weights,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
            },
        )
        .unwrap();
        let biases = biases.expect("affine quantization returns biases");
        let x = bf16_array(
            &synthetic_bf16(rows as u64 ^ 0x9e37, (rows * inputs) as usize, 1.25),
            &[rows, inputs],
        );
        let expected = ops::quantized_matmul(
            &x,
            &weight,
            &scales,
            Some(&biases),
            QuantizedMatmulOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
            },
        )
        .unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for &tile_rows in tiles {
            if rows < tile_rows {
                continue;
            }
            for &sgs in sgs {
                let actual =
                    mpp_q8_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs).unwrap();
                assert_eq!(actual.shape(), expected_shape(&x, outputs));
                let actual = actual.to_vec_cast::<f32>().unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(actual.is_finite() && expected.is_finite());
                    assert_eq!(
                        bf16::from_f32(actual).to_bits(),
                        bf16::from_f32(expected).to_bits(),
                        "bitwise Q8 KS64 mismatch rows={rows} inputs={inputs} outputs={outputs} tile={tile_rows} sgs={sgs} element={index}: got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    fn assert_bitwise_q4_dense(rows: i32, inputs: i32, outputs: i32, tiles: &[i32], sgs: &[i32]) {
        let weights = bf16_array(
            &synthetic_bf16(
                (rows as u64) << 32 | (inputs as u64) << 16 | outputs as u64,
                (outputs * inputs) as usize,
                0.25,
            ),
            &[outputs, inputs],
        );
        let (weight, scales, biases) = ops::quantize(
            &weights,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(4),
            },
        )
        .unwrap();
        let biases = biases.expect("affine quantization returns biases");
        assert_eq!(weight.shape(), [outputs, inputs / 8]);
        let x = bf16_array(
            &synthetic_bf16(rows as u64 ^ 0x9e37, (rows * inputs) as usize, 1.25),
            &[rows, inputs],
        );
        let expected = ops::quantized_matmul(
            &x,
            &weight,
            &scales,
            Some(&biases),
            QuantizedMatmulOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(4),
                transpose: true,
            },
        )
        .unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for &tile_rows in tiles {
            if rows < tile_rows {
                continue;
            }
            for &sgs in sgs {
                let actual =
                    mpp_q4_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs).unwrap();
                assert_eq!(actual.shape(), expected_shape(&x, outputs));
                let actual = actual.to_vec_cast::<f32>().unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(actual.is_finite() && expected.is_finite());
                    assert_eq!(
                        bf16::from_f32(actual).to_bits(),
                        bf16::from_f32(expected).to_bits(),
                        "bitwise Q4 mismatch rows={rows} inputs={inputs} outputs={outputs} tile={tile_rows} sgs={sgs} element={index}: got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    fn assert_bitwise_q6_dense(rows: i32, inputs: i32, outputs: i32, tiles: &[i32], sgs: &[i32]) {
        let weights = bf16_array(
            &synthetic_bf16(
                (rows as u64) << 32 | (inputs as u64) << 16 | outputs as u64,
                (outputs * inputs) as usize,
                0.25,
            ),
            &[outputs, inputs],
        );
        let (weight, scales, biases) = ops::quantize(
            &weights,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(6),
            },
        )
        .unwrap();
        let biases = biases.expect("affine quantization returns biases");
        assert_eq!(weight.shape(), [outputs, inputs * 3 / 16]);
        let x = bf16_array(
            &synthetic_bf16(rows as u64 ^ 0x9e37, (rows * inputs) as usize, 1.25),
            &[rows, inputs],
        );
        let expected = ops::quantized_matmul(
            &x,
            &weight,
            &scales,
            Some(&biases),
            QuantizedMatmulOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(6),
                transpose: true,
            },
        )
        .unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for &tile_rows in tiles {
            if rows < tile_rows {
                continue;
            }
            for &sgs in sgs {
                let actual =
                    mpp_q6_dense_matmul(&x, &weight, &scales, &biases, tile_rows, sgs).unwrap();
                assert_eq!(actual.shape(), expected_shape(&x, outputs));
                let actual = actual.to_vec_cast::<f32>().unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(actual.is_finite() && expected.is_finite());
                    assert_eq!(
                        bf16::from_f32(actual).to_bits(),
                        bf16::from_f32(expected).to_bits(),
                        "bitwise Q6 mismatch rows={rows} inputs={inputs} outputs={outputs} tile={tile_rows} sgs={sgs} element={index}: got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    fn expected_shape(x: &Array, outputs: i32) -> Vec<i32> {
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = outputs;
        shape
    }

    #[test]
    fn dense_mpp_q4_policy_and_eligibility_cover_large_only_shapes() {
        assert_default_on_metal_policy(mpp_q4_dense_policy);
        assert!(!mpp_q4_dense_policy(Some("none")));
        assert_default_on_metal_policy(mpp_shared_dense_policy);
        assert!(!mpp_shared_dense_policy(Some("none")));
        assert!(dense_mpp_q4_eligible(512, 2560, 12288, 32));
        assert!(dense_mpp_q4_eligible(512, 512, 8192, 32));
        assert!(dense_mpp_q4_eligible(2048, 2560, 8192, 32));
        assert!(dense_mpp_q4_eligible(512, 768, 2560, 32));
        assert!(dense_mpp_q4_eligible(512, 2560, 12288, 48));
        assert!(!dense_mpp_q4_eligible(511, 2560, 12288, 32));
        assert!(!dense_mpp_q4_eligible(512, 2560, 768, 32));
        assert!(!dense_mpp_q4_eligible(512, 2560, 576, 32));
        assert!(!dense_mpp_q4_eligible(512, 2560, 128, 32));
        assert!(!dense_mpp_q4_eligible(512, 256, 2560, 32));
        assert!(!dense_mpp_q4_eligible(512, 768, 768, 32));
        assert!(!dense_mpp_q4_eligible(512, 640, 1024, 32));
    }

    #[test]
    fn dense_mpp_q6_policy_and_eligibility_cover_large_only_shapes() {
        assert_default_on_metal_policy(mpp_q6_dense_policy);
        assert!(!mpp_q6_dense_policy(Some("none")));
        assert!(dense_mpp_q6_eligible(512, 2560, 12288, 32));
        assert!(dense_mpp_q6_eligible(512, 512, 8192, 32));
        assert!(dense_mpp_q6_eligible(512, 768, 2560, 32));
        assert!(!dense_mpp_q6_eligible(511, 2560, 12288, 32));
        assert!(!dense_mpp_q6_eligible(512, 2560, 768, 32));
        assert!(!dense_mpp_q6_eligible(512, 256, 2560, 32));
    }

    #[test]
    fn dense_mpp_q6_matches_stock_quantized_matmul_bitwise() {
        assert_bitwise_q6_dense(32, 64, 32, &[32], &[2]);
        assert_bitwise_q6_dense(65, 128, 5472, &[8, 16, 24, 32, 48], &[4]);
        assert_bitwise_q6_dense(33, 128, 8192, &[32], &[1, 2]);
        assert_bitwise_q6_dense(512, 640, 2560, &[32], &[4]);
        assert_bitwise_q6_dense(600, 256, 2560, &[8, 16, 24, 48], &[4]);
    }

    #[test]
    fn dense_mpp_q4_matches_stock_quantized_matmul_bitwise() {
        assert_bitwise_q4_dense(32, 64, 32, &[32], &[2]);
        assert_bitwise_q4_dense(65, 128, 5472, &[8, 16, 24, 32, 48], &[4]);
        assert_bitwise_q4_dense(33, 128, 8192, &[32], &[1, 2]);
        assert_bitwise_q4_dense(512, 640, 2560, &[32], &[4]);
        assert_bitwise_q4_dense(600, 256, 2560, &[8, 16, 24, 48], &[4]);
        let shaped = bf16_array(&synthetic_bf16(77, 65 * 8 * 128, 1.0), &[65, 8, 128]);
        let weights = bf16_array(&synthetic_bf16(88, 1024 * 128, 0.25), &[1024, 128]);
        let (weight, scales, biases) = ops::quantize(
            &weights,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(4),
            },
        )
        .unwrap();
        let biases = biases.unwrap();
        assert!(
            mpp_q4_dense_matmul(&shaped, &weight, &scales, &biases, 32, 4).is_err(),
            "dense MPP Q4 requires a 2D input"
        );
    }

    #[test]
    #[ignore]
    fn dense_mpp_q4_microbench() {
        use std::time::Instant;
        let shapes = [
            ("gdn_in_qkvz", 12288, 2560),
            ("gdn_out", 2560, 4096),
            ("mla_q_a", 1536, 2560),
            ("mla_q_b", 6144, 1536),
            ("mla_kv_b", 8192, 512),
            ("mla_wqb", 8192, 1536),
            ("shared_gate", 768, 2560),
            ("shared_down", 2560, 768),
        ];
        let variants = [(32, 4), (32, 2), (16, 4), (48, 4)];
        for (name, n, k) in shapes {
            let weights = bf16_array(
                &synthetic_bf16((n as u64) << 16 | k as u64, (n * k) as usize, 0.25),
                &[n, k],
            );
            let (weight, scales, biases) = ops::quantize(
                &weights,
                ops::QuantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(4),
                },
            )
            .unwrap();
            let biases = biases.unwrap();
            for m in [128, 512, 1024, 2048] {
                let x = bf16_array(&synthetic_bf16(99, (m * k) as usize, 1.0), &[m, k]);
                let flops = 2.0 * m as f64 * n as f64 * k as f64;
                let labels = ["stock", "bm32s4", "bm32s2", "bm16s4", "bm48s4"];
                let mut times: Vec<Vec<f64>> = vec![Vec::new(); labels.len()];
                for _ in 0..2 {
                    ops::quantized_matmul(
                        &x,
                        &weight,
                        &scales,
                        Some(&biases),
                        QuantizedMatmulOptions {
                            mode: QuantizationMode::Affine,
                            group_size: Some(64),
                            bits: Some(4),
                            transpose: true,
                        },
                    )
                    .unwrap()
                    .eval()
                    .unwrap();
                    for &(bm, sgs) in &variants {
                        mpp_q4_dense_matmul(&x, &weight, &scales, &biases, bm, sgs)
                            .unwrap()
                            .eval()
                            .unwrap();
                    }
                }
                for _ in 0..5 {
                    let start = Instant::now();
                    ops::quantized_matmul(
                        &x,
                        &weight,
                        &scales,
                        Some(&biases),
                        QuantizedMatmulOptions {
                            mode: QuantizationMode::Affine,
                            group_size: Some(64),
                            bits: Some(4),
                            transpose: true,
                        },
                    )
                    .unwrap()
                    .eval()
                    .unwrap();
                    times[0].push(start.elapsed().as_secs_f64());
                    for (slot, &(bm, sgs)) in variants.iter().enumerate() {
                        let start = Instant::now();
                        mpp_q4_dense_matmul(&x, &weight, &scales, &biases, bm, sgs)
                            .unwrap()
                            .eval()
                            .unwrap();
                        times[slot + 1].push(start.elapsed().as_secs_f64());
                    }
                }
                let mut line = format!("{name} M={m} N={n} K={k}:");
                for (slot, label) in labels.iter().enumerate() {
                    times[slot].sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let t = times[slot][2];
                    line.push_str(&format!(
                        " {label} {:.3}ms/{:.2}TF",
                        t * 1e3,
                        flops / t / 1e12
                    ));
                }
                eprintln!("{line}");
            }
        }
    }

    fn assert_shared_dense_mpp_matches_mpp(bits: u8, seed: u64) {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as u32
        };
        let weight_width = |k: i32| k * i32::from(bits) / 32;
        for (rows, n, k) in [
            (130_i32, 128_i32, 256_i32),
            (512, 256, 512),
            (513, 128, 1024),
        ] {
            let weight_u32: Vec<u32> = (0..(n * weight_width(k)) as usize)
                .map(|_| next())
                .collect();
            let weight = Array::from_slice(&weight_u32, &[n, weight_width(k)]);
            let scales = Array::from_slice(
                &(0..(n * (k / 64)) as usize)
                    .map(|i| bf16::from_f32(0.01 + (i % 7) as f32 * 0.002))
                    .collect::<Vec<_>>(),
                &[n, k / 64],
            );
            let biases = Array::from_slice(
                &(0..(n * (k / 64)) as usize)
                    .map(|i| bf16::from_f32(-0.02 + (i % 5) as f32 * 0.003))
                    .collect::<Vec<_>>(),
                &[n, k / 64],
            );
            let x = bf16_array(&synthetic_bf16(99, (rows * k) as usize, 1.0), &[rows, k]);
            let expected = match bits {
                8 => mpp_q8_dense_matmul(&x, &weight, &scales, &biases, 32, 2),
                6 => mpp_q6_dense_matmul(&x, &weight, &scales, &biases, 32, 2),
                4 => mpp_q4_dense_matmul(&x, &weight, &scales, &biases, 32, 2),
                _ => unreachable!(),
            }
            .unwrap()
            .to_vec_exact::<bf16>()
            .unwrap();
            let actual = mpp_shared_dense_matmul(&x, &weight, &scales, &biases, bits)
                .unwrap()
                .to_vec_exact::<bf16>()
                .unwrap();
            assert!(actual == expected, "bits={bits} rows={rows} n={n} k={k}");
        }
    }

    #[test]
    fn dense_mpp_shared_kernels_match_mpp_bitwise() {
        assert_shared_dense_mpp_matches_mpp(8, 0xfeed_dead_beef_cafe_u64);
        assert_shared_dense_mpp_matches_mpp(6, 0xfeed_cafe_dead_beef_u64);
        assert_shared_dense_mpp_matches_mpp(4, 0xfeed_beef_dead_cafe_u64);
    }

    #[test]
    #[ignore]
    fn dense_mpp_q8_microbench() {
        use std::time::Instant;
        let shapes = [
            ("gdn_in_qkvz", 12288, 2560),
            ("gdn_out", 2560, 4096),
            ("mla_q_a", 1536, 2560),
            ("mla_q_b", 6144, 1536),
            ("mla_kv_b", 8192, 512),
            ("mla_gate", 4096, 2560),
            ("mla_wqb", 8192, 1536),
            ("shared_gate", 768, 2560),
            ("shared_down", 2560, 768),
            ("mlp_gate", 8192, 2560),
            ("mlp_down", 2560, 8192),
        ];
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as u32
        };
        for (name, n, k) in shapes {
            let weight_u32: Vec<u32> = (0..(n * (k / 4)) as usize).map(|_| next()).collect();
            let weight = Array::from_slice(&weight_u32, &[n, k / 4]);
            let scales = Array::from_slice(
                &(0..(n * (k / 64)) as usize)
                    .map(|i| bf16::from_f32(0.01 + (i % 7) as f32 * 0.002))
                    .collect::<Vec<_>>(),
                &[n, k / 64],
            );
            let biases = Array::from_slice(
                &(0..(n * (k / 64)) as usize)
                    .map(|i| bf16::from_f32(-0.02 + (i % 5) as f32 * 0.003))
                    .collect::<Vec<_>>(),
                &[n, k / 64],
            );
            for m in [512, 1024, 2048] {
                let x = bf16_array(&synthetic_bf16(99, (m * k) as usize, 1.0), &[m, k]);
                let flops = 2.0 * m as f64 * n as f64 * k as f64;
                let variants = [(32, 4), (32, 2), (16, 2), (24, 2)];
                let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len() + 1];
                for _ in 0..2 {
                    ops::quantized_matmul(
                        &x,
                        &weight,
                        &scales,
                        Some(&biases),
                        QuantizedMatmulOptions {
                            mode: QuantizationMode::Affine,
                            group_size: Some(64),
                            bits: Some(8),
                            transpose: true,
                        },
                    )
                    .unwrap()
                    .eval()
                    .unwrap();
                    for &(bm, sgs) in &variants {
                        mpp_q8_dense_matmul(&x, &weight, &scales, &biases, bm, sgs)
                            .unwrap()
                            .eval()
                            .unwrap();
                    }
                }
                for _ in 0..5 {
                    let start = Instant::now();
                    ops::quantized_matmul(
                        &x,
                        &weight,
                        &scales,
                        Some(&biases),
                        QuantizedMatmulOptions {
                            mode: QuantizationMode::Affine,
                            group_size: Some(64),
                            bits: Some(8),
                            transpose: true,
                        },
                    )
                    .unwrap()
                    .eval()
                    .unwrap();
                    times[0].push(start.elapsed().as_secs_f64());
                    for (slot, &(bm, sgs)) in variants.iter().enumerate() {
                        let start = Instant::now();
                        mpp_q8_dense_matmul(&x, &weight, &scales, &biases, bm, sgs)
                            .unwrap()
                            .eval()
                            .unwrap();
                        times[slot + 1].push(start.elapsed().as_secs_f64());
                    }
                }
                let mut line = format!("{name} M={m} N={n} K={k}:");
                let mut labels = vec!["stock".to_string()];
                labels.extend(variants.iter().map(|(bm, sgs)| format!("bm{bm}s{sgs}")));
                for (slot, label) in labels.iter().enumerate() {
                    times[slot].sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let t = times[slot][2];
                    line.push_str(&format!(
                        " {label} {:.3}ms/{:.2}TF",
                        t * 1e3,
                        flops / t / 1e12
                    ));
                }
                eprintln!("{line}");
            }
        }
    }

    #[test]
    fn dense_mpp_q8_eligibility_covers_large_only_shapes() {
        assert_default_on_metal_policy(mpp_q8_dense_policy);
        assert!(!mpp_q8_dense_policy(Some("none")));
        assert!(dense_mpp_q8_eligible(512, 2560, 12288, 32));
        assert!(dense_mpp_q8_eligible(512, 512, 8192, 32));
        assert!(dense_mpp_q8_eligible(2048, 2560, 8192, 32));
        assert!(!dense_mpp_q8_eligible(511, 2560, 12288, 32));
        assert!(!dense_mpp_q8_eligible(512, 2560, 768, 32));
        assert!(!dense_mpp_q8_eligible(512, 768, 2560, 32));
        assert!(!dense_mpp_q8_eligible(512, 2560, 576, 32));
        assert!(!dense_mpp_q8_eligible(512, 2560, 128, 32));
        assert!(!dense_mpp_q8_eligible(512, 256, 2560, 32));
    }

    #[test]
    fn dense_mpp_q8_matches_stock_quantized_matmul_bitwise() {
        assert_bitwise_q8_dense(65, 128, 5472, &[8, 16, 24, 32, 48], &[4]);
        assert_bitwise_q8_dense(33, 64, 8192, &[32], &[1, 2]);
        assert_bitwise_q8_dense(512, 128, 1024, &[8], &[4]);
        assert_bitwise_q8_dense(1024, 640, 768, &[32], &[4]);
        assert_bitwise_q8_dense(512, 2560, 768, &[32], &[4]);
        assert_bitwise_q8_dense(512, 768, 2560, &[32], &[4]);
        assert_bitwise_q8_dense(1024, 1024, 2560, &[16, 24, 48], &[4]);
        assert_bitwise_q8_dense(512, 2560, 12288, &[32], &[2]);
        assert_bitwise_q8_dense(32, 64, 32, &[32], &[2]);
        let shaped = bf16_array(&synthetic_bf16(77, 65 * 8 * 128, 1.0), &[65, 8, 128]);
        let weights = bf16_array(&synthetic_bf16(88, 1024 * 128, 0.25), &[1024, 128]);
        let (weight, scales, biases) = ops::quantize(
            &weights,
            ops::QuantizeOptions {
                mode: ops::QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
            },
        )
        .unwrap();
        let biases = biases.unwrap();
        assert!(mpp_q8_dense_matmul(&shaped, &weight, &scales, &biases, 32, 4).is_err());
    }

    #[test]
    fn soft_cap_uses_fp32_tanh_rounds_to_bf16_and_handles_extremes() {
        let logits = bf16_array(&[-1000.0, -30.0, 0.0, 30.0, 1000.0], &[5]);

        let output = soft_cap_logits(&logits).unwrap();

        let expected = [-1000.0_f32, -30.0, 0.0, 30.0, 1000.0]
            .map(|value| round_bf16(30.0 * (value / 30.0).tanh()));
        assert_bf16_close(&output, &expected, 0);
    }

    #[test]
    fn yarn_frequencies_match_legacy_formula_and_ramp_boundaries() {
        let output = yarn_frequencies().unwrap();

        assert_eq!(output.dtype(), Dtype::Float32);
        assert_eq!(output.shape(), [YARN_FREQUENCY_COUNT]);
        let actual = output.to_vec_exact::<f32>().unwrap();
        let correction = |rotations: f64| {
            32.0 * (32_768.0 / (rotations * 2.0 * std::f64::consts::PI)).ln() / 100_000_f64.ln()
        };
        let low = correction(32.0).floor();
        let high = correction(1.0).ceil();
        assert_eq!((low, high), (14.0, 24.0));
        let expected = (0..YARN_FREQUENCY_COUNT)
            .map(|index| {
                let ramp = (((index as f64 - low) / (high - low)).clamp(0.0, 1.0)) as f32;
                100_000_f32.powf(-index as f32 / 32.0) * (1.0 - ramp + ramp / 32.0)
            })
            .collect::<Vec<_>>();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            let tolerance = 2e-6 * expected.abs().max(1e-6);
            assert!(
                (actual - expected).abs() <= tolerance,
                "frequency {index}: got {actual}, expected {expected}"
            );
        }
        assert_eq!(actual[0], 1.0);
        let unscaled_at_ramp_start = 100_000_f32.powf(-14.0 / 32.0);
        assert!((actual[14] - unscaled_at_ramp_start).abs() <= 2e-6 * unscaled_at_ramp_start);
        assert!(actual[15] < 100_000_f32.powf(-15.0 / 32.0));
        let fully_scaled = 100_000_f32.powf(-24.0 / 32.0) / 32.0;
        assert!((actual[24] - fully_scaled).abs() <= 2e-6 * fully_scaled);
    }

    fn splitmix64(mut value: u64) -> u64 {
        value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn dense_qmv_noise(seed: u64, index: usize) -> f32 {
        let bits = splitmix64(seed ^ index as u64);
        let unit = ((bits >> 40) as f32) / ((1_u64 << 24) as f32);
        (unit - 0.5) * 6.0
    }

    fn zero_affine(rows: i32, inputs: i32, bits: u8) -> Linear {
        Linear::Affine {
            weight: ops::zeros_dtype(&[rows, inputs * i32::from(bits) / 32], Dtype::Uint32)
                .unwrap(),
            scales: ops::zeros_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
            biases: ops::zeros_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
            bits,
        }
    }

    #[test]
    fn dense_qmv_matches_stock_bitwise_across_bits_and_k() {
        for inputs in [512_i32, 1536, 2560, 4096, 8192] {
            let outputs = if inputs == 512 { 32 } else { 16 };
            let x_values = (0..inputs as usize)
                .map(|index| dense_qmv_noise(0x7a11_0e5e, index))
                .collect::<Vec<_>>();
            for bits in [4_u8, 6, 8] {
                let values = (0..outputs as usize * inputs as usize)
                    .map(|index| dense_qmv_noise(0x51a7_e11c, index))
                    .collect::<Vec<_>>();
                let weights = bf16_array(&values, &[outputs, inputs]);
                let (weight, scales, biases) = ops::quantize(
                    &weights,
                    ops::QuantizeOptions {
                        mode: ops::QuantizationMode::Affine,
                        group_size: Some(64),
                        bits: Some(i32::from(bits)),
                    },
                )
                .unwrap();
                let biases = biases.expect("affine quantization returns biases");
                let linear = Linear::Affine {
                    weight,
                    scales,
                    biases,
                    bits,
                };
                for shape in [vec![inputs], vec![1, inputs]] {
                    let x = bf16_array(&x_values, &shape);
                    let expected = linear.forward_stock(&x).unwrap();
                    let expected = expected.to_vec_exact::<bf16>().unwrap();
                    let actual = dense_qmv_forward(&linear, &x).unwrap();
                    let mut expected_shape = shape.clone();
                    *expected_shape.last_mut().unwrap() = outputs;
                    assert_eq!(actual.shape(), expected_shape);
                    assert_eq!(
                        actual.to_vec_exact::<bf16>().unwrap(),
                        expected,
                        "bits={bits} inputs={inputs} outputs={outputs} shape={shape:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_qmv_policy_and_eligibility_defaults() {
        assert_default_on_metal_policy(dense_qmv_policy);
        assert!(!dense_qmv_policy(Some("none")));
        let x = ops::zeros_dtype(&[512], Dtype::Bfloat16).unwrap();
        let affine = zero_affine(2, 512, 4);
        assert!(dense_qmv_eligible(&affine, &x));
        let batch = ops::zeros_dtype(&[2, 512], Dtype::Bfloat16).unwrap();
        assert!(!dense_qmv_eligible(&affine, &batch));
        let float32 = ops::zeros_dtype(&[512], Dtype::Float32).unwrap();
        assert!(!dense_qmv_eligible(&affine, &float32));
        assert!(!dense_qmv_eligible(&zero_affine(1, 512, 4), &x));
        assert!(!dense_qmv_eligible(&zero_affine(2, 512, 5), &x));
        let Linear::Affine {
            scales: affine_scales,
            biases: affine_biases,
            ..
        } = &affine
        else {
            unreachable!()
        };
        let bad_weight = Linear::Affine {
            weight: ops::zeros_dtype(&[2, 63], Dtype::Uint32).unwrap(),
            scales: affine_scales.clone(),
            biases: affine_biases.clone(),
            bits: 4,
        };
        assert!(!dense_qmv_eligible(&bad_weight, &x));
        let float_weight = Linear::Affine {
            weight: ops::zeros_dtype(&[2, 64], Dtype::Float32).unwrap(),
            scales: affine_scales.clone(),
            biases: affine_biases.clone(),
            bits: 4,
        };
        assert!(!dense_qmv_eligible(&float_weight, &x));
        let bad_scales = Linear::Affine {
            weight: ops::zeros_dtype(&[2, 64], Dtype::Uint32).unwrap(),
            scales: ops::zeros_dtype(&[2, 7], Dtype::Bfloat16).unwrap(),
            biases: affine_biases.clone(),
            bits: 4,
        };
        assert!(!dense_qmv_eligible(&bad_scales, &x));
        let q4_short = ops::zeros_dtype(&[256], Dtype::Bfloat16).unwrap();
        assert!(!dense_qmv_eligible(&zero_affine(2, 256, 4), &q4_short));
        let q8 = zero_affine(2, 512, 8);
        assert!(dense_qmv_eligible(&q8, &x));
        let q8_short = ops::zeros_dtype(&[128], Dtype::Bfloat16).unwrap();
        assert!(!dense_qmv_eligible(&zero_affine(2, 128, 8), &q8_short));
        let dense = Linear::Dense {
            weight: ops::zeros_dtype(&[2, 512], Dtype::Bfloat16).unwrap(),
        };
        assert!(!dense_qmv_eligible(&dense, &x));
    }

    #[test]
    fn dense_qmv_affine_ba_matches_stock_bitwise() {
        let inputs = 2560_i32;
        let affine_outputs = 32_i32;
        let ba_outputs = 64_i32;
        for bits in [4_u8] {
            let affine_values = (0..affine_outputs as usize * inputs as usize)
                .map(|index| dense_qmv_noise(0x0a11_ce01, index))
                .collect::<Vec<_>>();
            let affine_weights = bf16_array(&affine_values, &[affine_outputs, inputs]);
            let (weight, scales, biases) = ops::quantize(
                &affine_weights,
                ops::QuantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(i32::from(bits)),
                },
            )
            .unwrap();
            let biases = biases.expect("affine quantization returns biases");
            let affine = Linear::Affine {
                weight,
                scales,
                biases,
                bits,
            };
            for case in 0..4 {
                let x_values = (0..inputs as usize)
                    .map(|index| match case {
                        0 => dense_qmv_noise(0x1a2b_3c4d, index),
                        1 => 0.0,
                        2 => {
                            if index % 2 == 0 {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                        _ => dense_qmv_noise(0x33aa_55cc, index) * 16.0,
                    })
                    .collect::<Vec<_>>();
                let ba_values = (0..ba_outputs as usize * inputs as usize)
                    .map(|index| match case {
                        0 => dense_qmv_noise(0x4c5d_6e7f, index),
                        1 => 0.0,
                        2 => match index % 3 {
                            0 => 0.5,
                            1 => -0.5,
                            _ => 1.0,
                        },
                        _ => dense_qmv_noise(0x7788_99aa, index) * 16.0,
                    })
                    .collect::<Vec<_>>();
                let ba = Linear::Dense {
                    weight: bf16_array(&ba_values, &[ba_outputs, inputs]),
                };
                for shape in [vec![inputs], vec![1, inputs]] {
                    let x = bf16_array(&x_values, &shape);
                    let expected_affine = affine.forward_stock(&x).unwrap();
                    let expected_ba = ba.forward_stock(&x).unwrap();
                    let (actual_affine, actual_ba) =
                        dense_qmv_affine_ba_forward(&affine, &ba, &x).unwrap();
                    let mut expected_shape = shape.clone();
                    *expected_shape.last_mut().unwrap() = affine_outputs;
                    assert_eq!(actual_affine.shape(), expected_shape);
                    assert_eq!(
                        actual_affine.to_vec_exact::<bf16>().unwrap(),
                        expected_affine.to_vec_exact::<bf16>().unwrap(),
                        "affine bits={bits} case={case} shape={shape:?}"
                    );
                    let mut expected_ba_shape = shape.clone();
                    *expected_ba_shape.last_mut().unwrap() = ba_outputs;
                    assert_eq!(actual_ba.shape(), expected_ba_shape);
                    assert_eq!(
                        actual_ba.to_vec_exact::<bf16>().unwrap(),
                        expected_ba.to_vec_exact::<bf16>().unwrap(),
                        "ba bits={bits} case={case} shape={shape:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_qmv_affine_ba_eligibility_requires_gigachat_shape_and_dense_bf16_ba() {
        let x = ops::zeros_dtype(&[2560], Dtype::Bfloat16).unwrap();
        let affine = zero_affine(2, 2560, 4);
        let ba = Linear::Dense {
            weight: Array::zeros::<bf16>(&[64, 2560]).unwrap(),
        };
        assert!(dense_qmv_affine_ba_shape(&affine, &ba, &x).is_some());
        assert!(dense_qmv_affine_ba_shape(&zero_affine(2, 2560, 8), &ba, &x).is_none());
        assert!(
            dense_qmv_affine_ba_shape(
                &affine,
                &ba,
                &ops::zeros_dtype(&[1, 2560], Dtype::Bfloat16).unwrap()
            )
            .is_some()
        );
        let x_512 = ops::zeros_dtype(&[512], Dtype::Bfloat16).unwrap();
        let ba_512 = Linear::Dense {
            weight: Array::zeros::<bf16>(&[64, 512]).unwrap(),
        };
        assert!(dense_qmv_affine_ba_shape(&zero_affine(2, 512, 8), &ba_512, &x_512).is_none());
        let ba_rows = Linear::Dense {
            weight: Array::zeros::<bf16>(&[32, 2560]).unwrap(),
        };
        assert!(dense_qmv_affine_ba_shape(&affine, &ba_rows, &x).is_none());
        let ba_float = Linear::Dense {
            weight: ops::zeros_dtype(&[64, 2560], Dtype::Float32).unwrap(),
        };
        assert!(dense_qmv_affine_ba_shape(&affine, &ba_float, &x).is_none());
        assert!(dense_qmv_affine_ba_shape(&affine, &zero_affine(64, 2560, 8), &x).is_none());
        assert!(dense_qmv_affine_ba_shape(&zero_affine(3, 2560, 8), &ba, &x).is_none());
        assert!(dense_qmv_affine_ba_shape(&zero_affine(2, 2560, 6), &ba, &x).is_none());
        let x_batch = ops::zeros_dtype(&[2, 2560], Dtype::Bfloat16).unwrap();
        assert!(dense_qmv_affine_ba_shape(&affine, &ba, &x_batch).is_none());
        let x_float = ops::zeros_dtype(&[2560], Dtype::Float32).unwrap();
        assert!(dense_qmv_affine_ba_shape(&affine, &ba, &x_float).is_none());
    }

    #[test]
    fn packed_dense_qmv_affine_matches_stock_bitwise() {
        for (inputs, outputs) in [(512_i32, [32_i32, 24, 8, 48]), (2560, [64, 36, 16, 80])] {
            let x_values = (0..inputs as usize * 2)
                .map(|index| dense_qmv_noise(0x7a11_0e5e, index))
                .collect::<Vec<_>>();
            for bits in [4_u8, 6, 8] {
                let mut originals = Vec::new();
                for (projection, rows) in outputs.into_iter().enumerate() {
                    let values = (0..rows as usize * inputs as usize)
                        .map(|index| dense_qmv_noise(0x51a7_e11c ^ projection as u64, index))
                        .collect::<Vec<_>>();
                    let weights = bf16_array(&values, &[rows, inputs]);
                    let (weight, scales, biases) = ops::quantize(
                        &weights,
                        ops::QuantizeOptions {
                            mode: ops::QuantizationMode::Affine,
                            group_size: Some(64),
                            bits: Some(i32::from(bits)),
                        },
                    )
                    .unwrap();
                    originals.push(Linear::Affine {
                        weight,
                        scales,
                        biases: biases.expect("affine quantization returns biases"),
                        bits,
                    });
                }
                let original_refs = [&originals[0], &originals[1], &originals[2], &originals[3]];
                let (packed, splits) = pack_dense_qmv_affine(original_refs)
                    .unwrap()
                    .expect("packed affine projections");
                let total_rows = outputs.iter().sum::<i32>();
                let cuts = [
                    outputs[0],
                    outputs[0] + outputs[1],
                    outputs[0] + outputs[1] + outputs[2],
                ];
                let Linear::Affine {
                    weight,
                    scales,
                    biases,
                    bits: packed_bits,
                } = &packed
                else {
                    panic!("packed projection is affine");
                };
                assert_eq!(packed_bits, &bits);
                assert_eq!(weight.shape(), [total_rows, inputs * i32::from(bits) / 32]);
                assert_eq!(scales.shape(), [total_rows, inputs / 64]);
                assert_eq!(biases.shape(), [total_rows, inputs / 64]);
                for (index, split) in splits.iter().enumerate() {
                    let Linear::Affine {
                        weight,
                        scales,
                        biases,
                        bits: split_bits,
                    } = split
                    else {
                        panic!("split projection is affine");
                    };
                    assert_eq!(split_bits, &bits);
                    assert_eq!(weight.shape()[0], outputs[index]);
                    assert_eq!(scales.shape()[0], outputs[index]);
                    assert_eq!(biases.shape()[0], outputs[index]);
                }
                for shape in [vec![inputs], vec![1, inputs], vec![2, inputs]] {
                    let count = if shape.len() == 2 {
                        shape[0] as usize * inputs as usize
                    } else {
                        inputs as usize
                    };
                    let x = bf16_array(&x_values[..count], &shape);
                    let expected = originals
                        .iter()
                        .map(|projection| {
                            projection
                                .forward_stock(&x)
                                .unwrap()
                                .to_vec_exact::<bf16>()
                                .unwrap()
                        })
                        .collect::<Vec<_>>();
                    for index in 0..4 {
                        let actual = splits[index]
                            .forward_stock(&x)
                            .unwrap()
                            .to_vec_exact::<bf16>()
                            .unwrap();
                        assert_eq!(
                            actual, expected[index],
                            "split bits={bits} inputs={inputs} output={index} shape={shape:?}"
                        );
                    }
                    let packed_stock = packed.forward_stock(&x).unwrap();
                    let packed_parts = packed_stock.split_at_indices(&cuts, -1).unwrap();
                    assert_eq!(packed_parts.len(), 4);
                    for index in 0..4 {
                        assert_eq!(
                            packed_parts[index]
                                .contiguous()
                                .unwrap()
                                .to_vec_exact::<bf16>()
                                .unwrap(),
                            expected[index],
                            "packed stock bits={bits} inputs={inputs} output={index} shape={shape:?}"
                        );
                    }
                    if shape.len() == 1 || shape[0] == 1 {
                        let actual = dense_qmv_forward(&packed, &x).unwrap();
                        let parts = actual.split_at_indices(&cuts, -1).unwrap();
                        for index in 0..4 {
                            let mut expected_shape = shape.clone();
                            *expected_shape.last_mut().unwrap() = outputs[index];
                            assert_eq!(parts[index].shape(), expected_shape);
                            assert_eq!(
                                parts[index].to_vec_exact::<bf16>().unwrap(),
                                expected[index],
                                "packed qmv bits={bits} inputs={inputs} output={index} shape={shape:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_dense_qmv_affine_real_shapes_and_eligibility() {
        let inputs = 2560_i32;
        let rows = [1536_i32, 576, 128, 4096];
        let x_values = (0..inputs as usize)
            .map(|index| dense_qmv_noise(0x2b3c_4d5e, index))
            .collect::<Vec<_>>();
        let x = bf16_array(&x_values, &[inputs]);
        for bits in [4_u8, 6, 8] {
            let projections = rows.map(|rows| Linear::Affine {
                weight: ops::ones_dtype(&[rows, inputs * i32::from(bits) / 32], Dtype::Uint32)
                    .unwrap(),
                scales: ops::ones_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
                biases: ops::ones_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
                bits,
            });
            let refs = [
                &projections[0],
                &projections[1],
                &projections[2],
                &projections[3],
            ];
            let (packed, splits) = pack_dense_qmv_affine(refs)
                .unwrap()
                .expect("real-shape packed affine projections");
            let cuts = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]];
            let actual = dense_qmv_forward(&packed, &x).unwrap();
            let parts = actual.split_at_indices(&cuts, -1).unwrap();
            for index in 0..4 {
                let expected = projections[index]
                    .forward_stock(&x)
                    .unwrap()
                    .to_vec_exact::<bf16>()
                    .unwrap();
                assert_eq!(parts[index].shape(), [rows[index]]);
                assert_eq!(
                    parts[index].to_vec_exact::<bf16>().unwrap(),
                    expected,
                    "bits={bits} output={index}"
                );
                assert_eq!(
                    splits[index]
                        .forward_stock(&x)
                        .unwrap()
                        .to_vec_exact::<bf16>()
                        .unwrap(),
                    expected,
                    "split bits={bits} output={index}"
                );
            }
        }
        let a = zero_affine(2, 2560, 4);
        let b = zero_affine(4, 2560, 4);
        let c = zero_affine(6, 2560, 4);
        let d = zero_affine(8, 2560, 4);
        assert!(dense_qmv_packed_layout([&a, &b, &c, &d]).is_some());
        assert!(dense_qmv_packed_layout([&a, &zero_affine(4, 2560, 8), &c, &d]).is_none());
        assert!(dense_qmv_packed_layout([&a, &b, &zero_affine(6, 512, 4), &d]).is_none());
        assert!(dense_qmv_packed_layout([&a, &b, &c, &zero_affine(8, 2560, 6)]).is_none());
        assert!(
            dense_qmv_packed_layout([
                &a,
                &b,
                &c,
                &Linear::Dense {
                    weight: ops::zeros_dtype(&[8, 2560], Dtype::Bfloat16).unwrap(),
                }
            ])
            .is_none()
        );
        assert!(dense_qmv_packed_layout([&a, &b, &c, &zero_affine(7, 2560, 4)]).is_none());
        assert!(dense_qmv_packed_layout([&a, &b, &c, &zero_affine(3, 2560, 4),]).is_none());
        assert!(
            dense_qmv_packed_layout([
                &zero_affine(2, 128, 8),
                &zero_affine(2, 128, 8),
                &zero_affine(2, 128, 8),
                &zero_affine(2, 128, 8),
            ])
            .is_none()
        );
    }

    #[test]
    #[ignore]
    fn gated_norm_multirow_microbench() {
        const HIDDEN: usize = 2560;
        const RANK: usize = 16;
        const TOKENS: usize = 1024;
        let mut seed = 0x2468_1357u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let nw = bf16_array(
            &(0..HIDDEN).map(|_| 0.5 + next()).collect::<Vec<_>>(),
            &[HIDDEN as i32],
        );
        let up_w = bf16_array(
            &(0..RANK * HIDDEN)
                .map(|_| next() * 0.05)
                .collect::<Vec<_>>(),
            &[RANK as i32, HIDDEN as i32],
        );
        let down_w = bf16_array(
            &(0..HIDDEN * RANK)
                .map(|_| next() * 0.25)
                .collect::<Vec<_>>(),
            &[HIDDEN as i32, RANK as i32],
        );
        let x = bf16_array(
            &(0..TOKENS * HIDDEN)
                .map(|_| next() * 3.0)
                .collect::<Vec<_>>(),
            &[TOKENS as i32, HIDDEN as i32],
        );
        let residual = bf16_array(
            &(0..TOKENS * HIDDEN)
                .map(|_| next() * 2.0)
                .collect::<Vec<_>>(),
            &[TOKENS as i32, HIDDEN as i32],
        );
        let warm = gated_norm_multirow_mlp(&x, &nw, &up_w, &down_w, Some(&residual)).unwrap();
        transforms::eval([&warm]).unwrap();
        let warm_res = compiled_gated_norm_residual(&x, &nw, &up_w, &down_w, &residual).unwrap();
        transforms::eval([&warm_res]).unwrap();
        for (name, f) in [("compiled_residual", 0usize), ("multirow_residual", 1)] {
            let start = std::time::Instant::now();
            for _ in 0..10 {
                let mut outputs = Vec::new();
                for _ in 0..20 {
                    outputs.push(match f {
                        0 => compiled_gated_norm_residual(&x, &nw, &up_w, &down_w, &residual)
                            .unwrap(),
                        _ => gated_norm_multirow_mlp(&x, &nw, &up_w, &down_w, Some(&residual))
                            .unwrap(),
                    });
                }
                transforms::eval(outputs.iter()).unwrap();
            }
            println!(
                "{name}: {:.3} ms/call",
                start.elapsed().as_secs_f64() * 1000.0 / 200.0
            );
        }
    }
}
