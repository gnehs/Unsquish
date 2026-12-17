//! W8A8 linear layers on the neural accelerators: int8 weights per output channel, int8
//! activations per token, int32 products. The accelerators multiply int8 at twice the
//! bfloat16 rate.

use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::{ops, Array, Dtype};

use crate::error::{Error, Result};

/// Whether this GPU has neural accelerators (M5 and later), decided as MLX's own
/// `is_nax_available` does: Apple GPU generation 17 or later, from an architecture name such
/// as `applegpu_g17s` (18 for a phone's, ending in `p`). `RELAYVSR_PORTABLE=1` answers no, to
/// test on an M5 the kernels that M1 to M4 run.
pub fn neural_accelerators() -> bool {
    static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ANSWER.get_or_init(|| {
        if std::env::var_os("RELAYVSR_PORTABLE").is_some_and(|v| v == "1") {
            return false;
        }
        let Some(arch) = gpu_architecture() else { return false };
        let digits = arch.as_bytes();
        let generation = match digits.len() {
            n if n >= 3 => {
                let digit = |b: u8| if b.is_ascii_digit() { (b - b'0') as u32 } else { 0 };
                digit(digits[n - 3]) * 10 + digit(digits[n - 2])
            }
            _ => 0,
        };
        generation >= if arch.ends_with('p') { 18 } else { 17 }
    })
}

/// MLX's name for the GPU's architecture, such as `applegpu_g17s`.
fn gpu_architecture() -> Option<String> {
    use mlx_sys::*;
    // SAFETY: each object is created and freed here, and the string is copied before the
    // info that owns it is freed.
    unsafe {
        let device = mlx_device_new_type(mlx_device_type__MLX_GPU, 0);
        let mut info = mlx_device_info_new();
        let mut value: *const std::os::raw::c_char = std::ptr::null();
        let arch = (mlx_device_info_get(&mut info, device) == 0
            && mlx_device_info_get_string(&mut value, info, c"architecture".as_ptr()) == 0
            && !value.is_null())
        .then(|| std::ffi::CStr::from_ptr(value).to_string_lossy().into_owned());
        mlx_device_info_free(info);
        mlx_device_free(device);
        arch
    }
}

/// Whether the models run their heavy matmuls in int8 on the neural accelerators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The checkpoint's weights in the model dtype, as PyTorch runs them.
    Bf16,
    /// Wan's per-token projections as [`Int8Linear`] (about 25% faster blocks, 4 GiB less
    /// memory) and Flash's attention scores from int8 Q and K (see [`attention_qk`]). The
    /// video stays as close to PyTorch's as the bf16 path's, 41.45 against 41.52 dB.
    Int8,
}

impl Precision {
    /// [`Precision::Int8`] where the GPU has neural accelerators, [`Precision::Bf16`] elsewhere.
    pub fn for_this_gpu() -> Self {
        if neural_accelerators() { Self::Int8 } else { Self::Bf16 }
    }

    /// Int8 runs only on the neural accelerators.
    pub(crate) fn check(self) -> Result<()> {
        if self == Self::Int8 && !neural_accelerators() {
            return Err(Error::Gpu("int8 needs an M5 or later".into()));
        }
        Ok(())
    }
}

const QUANTIZE_THREADS: i32 = 256;
const TILE: i32 = 128;
const SIMDGROUPS: i32 = 8;

/// Symmetric int8 of each row of `x`: `q = clamp(rint(x / s), -127, 127)` with
/// `s = max(absmax / 127, 1e-12)`.
const QUANTIZE_ROWS: &str = r#"
    constexpr int PER = K / THREADS;
    const uint row = threadgroup_position_in_grid.x;
    const uint t = thread_index_in_threadgroup;
    threadgroup float partial[THREADS / 32];
    const device T* xr = x + row * K;
    float v[PER];
    float peak = 0.0f;
    for (int i = 0; i < PER; i++) {
        v[i] = float(xr[t + i * THREADS]);
        peak = metal::max(peak, metal::abs(v[i]));
    }
    peak = metal::simd_max(peak);
    if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = peak;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int g = 0; g < THREADS / 32; g++) peak = metal::max(peak, partial[g]);
    const float s = metal::max(peak / 127.0f, 1e-12f);
    for (int i = 0; i < PER; i++) {
        q[row * K + t + i * THREADS] = int8_t(metal::clamp(metal::rint(v[i] / s), -127.0f, 127.0f));
    }
    if (t == 0) scale[row] = s;
"#;

const MATMUL_HEADER: &str = r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"#;

/// `out[m, n] = T(sum_k a[m, k] * w[n, k] * a_scale[m] * w_scale[n] + bias[n])`, one
/// `TILE x TILE` output tile per threadgroup.
const MATMUL: &str = r#"
    using namespace mpp::tensor_ops;
    using extents2 = metal::dextents<int32_t, 2>;
    const int M = rows[0];
    const int tile_n = int(threadgroup_position_in_grid.x) * TILE;
    const int tile_m = int(threadgroup_position_in_grid.y) * TILE;
    metal::tensor<device int8_t, extents2, metal::tensor_inline> A(const_cast<device int8_t*>(a), extents2(K, M));
    metal::tensor<device int8_t, extents2, metal::tensor_inline> B(const_cast<device int8_t*>(w), extents2(K, N));
    constexpr auto desc = matmul2d_descriptor(TILE, TILE, static_cast<int>(metal::dynamic_extent), false, true, false);
    matmul2d<desc, metal::execution_simdgroups<SIMDGROUPS>> op;
    auto tile_a = A.slice(0, tile_m);
    auto tile_b = B.slice(0, tile_n);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tile_a), decltype(tile_b), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(tile_a, tile_b, acc);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const int col = tile_n + idx[0];
        const int row = tile_m + idx[1];
        if (row < M && col < N) {
            out[row * N + col] = T(float(acc[i]) * a_scale[row] * w_scale[col] + float(bias[col]));
        }
    }
"#;

fn kernel(name: &str, inputs: &[&str], outputs: &[&str], source: &str, header: &str) -> Result<MetalKernel> {
    let options = MetalKernelOptions { header: header.into(), ensure_row_contiguous: true, ..Default::default() };
    Ok(MetalKernel::new(name, inputs, outputs, source, options)?)
}

/// Per-row int8 of a `[rows, K]` activation: the int8 values and float32 scales `[rows]`.
fn quantize_rows(x: &Array) -> Result<(Array, Array)> {
    let &[rows, k] = x.shape() else {
        return Err(Error::Shape("int8 quantization takes [rows, K]".into()));
    };
    if k % QUANTIZE_THREADS != 0 {
        return Err(Error::Shape(format!("int8 width {k} must be a multiple of {QUANTIZE_THREADS}")));
    }
    let kernel = kernel("quantize_rows_int8", &["x"], &["q", "scale"], QUANTIZE_ROWS, "")?;
    let args = [("T", TemplateArg::Dtype(x.dtype())), ("K", TemplateArg::Int(k)), ("THREADS", TemplateArg::Int(QUANTIZE_THREADS))];
    let options = MetalKernelApplyOptions {
        template_args: args.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    };
    let outputs = [
        MetalKernelOutput { shape: vec![rows, k], dtype: Dtype::Int8 },
        MetalKernelOutput { shape: vec![rows], dtype: Dtype::Float32 },
    ];
    // SAFETY: one threadgroup per row reads its K inputs and writes its K values and scale.
    let mut out = unsafe { kernel.apply(&[x], &outputs, (rows * QUANTIZE_THREADS, 1, 1), (QUANTIZE_THREADS, 1, 1), options)? };
    let scale = out.pop().unwrap();
    Ok((out.pop().unwrap(), scale))
}

/// An int8 linear layer: weights `[N, K]` quantized per output channel.
pub struct Int8Linear {
    weight: Array,
    scale: Array,
    bias: Array,
}

impl Int8Linear {
    /// Quantize a `[N, K]` weight; `bias` is `[N]` in the model dtype.
    pub fn new(weight: &Array, bias: Array) -> Result<Self> {
        let weight = weight.as_dtype(Dtype::Float32)?;
        let peak = weight.abs()?.max_axes(&[-1], true)?;
        let scale = ops::maximum(&peak.divide(Array::from_f32(127.0))?, Array::from_f32(1e-12))?;
        let q = ops::clip(weight.divide(&scale)?.round(None)?, (-127.0, 127.0))?.as_dtype(Dtype::Int8)?;
        let scale = scale.squeeze_axes(&[-1])?;
        q.eval()?;
        scale.eval()?;
        Ok(Self { weight: q, scale, bias })
    }

    /// `x @ W^T + b` for `x` `[..., K]`, returned in `x`'s dtype.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let &[n, k] = self.weight.shape() else { unreachable!() };
        let shape = x.shape().to_vec();
        if *shape.last().unwrap() != k {
            return Err(Error::Shape(format!("int8 linear expects width {k}, got {shape:?}")));
        }
        let rows = x.size() as i32 / k;
        let (q, a_scale) = quantize_rows(&x.reshape(&[rows, k])?)?;
        let kernel = kernel("int8_linear", &["a", "w", "a_scale", "w_scale", "bias", "rows"], &["out"], MATMUL, MATMUL_HEADER)?;
        let args = [
            ("T", TemplateArg::Dtype(x.dtype())),
            ("N", TemplateArg::Int(n)),
            ("K", TemplateArg::Int(k)),
            ("TILE", TemplateArg::Int(TILE)),
            ("SIMDGROUPS", TemplateArg::Int(SIMDGROUPS)),
        ];
        let options = MetalKernelApplyOptions {
            template_args: args.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
            ..Default::default()
        };
        let rows_arg = Array::from_slice(&[rows], &[1]);
        let output = [MetalKernelOutput { shape: vec![rows, n], dtype: x.dtype() }];
        let grid = ((n + TILE - 1) / TILE * 32 * SIMDGROUPS, (rows + TILE - 1) / TILE, 1);
        let inputs = [&q, &self.weight, &a_scale, &self.scale, &self.bias, &rows_arg];
        // SAFETY: every threadgroup writes the in-bounds elements of its own output tile.
        let mut out = unsafe { kernel.apply(&inputs, &output, grid, (32 * SIMDGROUPS, 1, 1), options)? };
        let mut out_shape = shape;
        *out_shape.last_mut().unwrap() = n;
        Ok(out.remove(0).reshape(&out_shape)?)
    }
}

/// Symmetric int8 of each `D`-row of `x`, one thread per row: the values and float32
/// scales. With `CENTRE`, `mean[group * D + d]` is subtracted first and the given
/// `scale[group]` used, where a row's group is `row / TOKENS`; otherwise each row gets its
/// own scale.
const QUANTIZE_HEADS: &str = r#"
    const uint row = thread_position_in_grid.x;
    if (row >= ROWS) return;
    const uint group = row / TOKENS;
    const device metal::vec<T, 4>* xr = (const device metal::vec<T, 4>*)(x + row * D);
    float s;
    if (CENTRE) {
        s = scale_in[group];
    } else {
        float peak = 0.0f;
        for (int i = 0; i < D / 4; i++) {
            const float4 v = metal::abs(float4(xr[i]));
            peak = metal::max(peak, metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)));
        }
        s = metal::max(peak / 127.0f, 1e-12f);
        scale[row] = s;
    }
    device metal::vec<int8_t, 4>* qr = (device metal::vec<int8_t, 4>*)(q + row * D);
    for (int i = 0; i < D / 4; i++) {
        float4 v = float4(xr[i]);
        if (CENTRE) v -= ((const device float4*)(mean + group * D))[i];
        qr[i] = metal::vec<int8_t, 4>(metal::clamp(metal::rint(v / s), -127.0f, 127.0f));
    }
"#;

/// Size-16 placeholder for the attention kernels' scale inputs when the scores are not
/// int8: MLX passes inputs of a few elements in the constant address space, and the kernels
/// declare their scales as device pointers.
pub fn unused_scales() -> Result<Array> {
    Ok(ops::zeros::<f32>(&[16])?)
}

fn quantize_heads(x: &Array, centre: Option<(&Array, &Array)>) -> Result<(Array, Array)> {
    let &[_, _, tokens, dim] = x.shape() else {
        return Err(Error::Shape("int8 attention inputs must be [B, heads, tokens, D]".into()));
    };
    let rows = x.size() as i32 / dim;
    let (mean, scale_in) = match centre {
        Some((mean, scale)) => (mean.clone(), scale.clone()),
        None => (unused_scales()?, unused_scales()?),
    };
    let kernel = kernel("quantize_heads_int8", &["x", "mean", "scale_in"], &["q", "scale"], QUANTIZE_HEADS, "")?;
    let args = [
        ("T", TemplateArg::Dtype(x.dtype())),
        ("D", TemplateArg::Int(dim)),
        ("ROWS", TemplateArg::Int(rows)),
        ("TOKENS", TemplateArg::Int(tokens)),
        ("CENTRE", TemplateArg::Bool(centre.is_some())),
    ];
    let options = MetalKernelApplyOptions {
        template_args: args.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        ..Default::default()
    };
    let outputs = [
        MetalKernelOutput { shape: x.shape().to_vec(), dtype: Dtype::Int8 },
        MetalKernelOutput { shape: vec![if centre.is_some() { 1 } else { rows }], dtype: Dtype::Float32 },
    ];
    let group = 256;
    let grid = ((rows + group - 1) / group * group, 1, 1);
    // SAFETY: each thread reads and writes only its own row, and its group's mean and scale
    // lie inside the [B, heads, 1, D] and [B, heads] arrays `attention_qk` passes.
    let mut out = unsafe { kernel.apply(&[x, &mean, &scale_in], &outputs, grid, (group, 1, 1), options)? };
    let scale = out.pop().unwrap();
    Ok((out.pop().unwrap(), scale))
}

/// The q, k, q_scale and k_scale inputs of Flash's attention kernel with int8 scores, for
/// `query` `[B, HQ, N, D]` and `key` `[B, HKV, T, D]`, SageAttention-style: Q quantized
/// per token, K centred over its tokens per head (a constant shift of each query's scores,
/// which softmax ignores) and quantized with one scale per head, `k_scale` `[B, HKV]`.
pub fn attention_qk(query: &Array, key: &Array) -> Result<[Array; 4]> {
    let b = key.shape()[0];
    // |k - mean| peaks at max - mean or mean - min, so one pass over K finds the head's scale.
    let mean = key.mean_axes(&[2], true)?.as_dtype(Dtype::Float32)?;
    let high = key.max_axes(&[2], true)?.as_dtype(Dtype::Float32)?.subtract(&mean)?;
    let low = mean.subtract(key.min_axes(&[2], true)?.as_dtype(Dtype::Float32)?)?;
    let peak = ops::maximum(&high, &low)?.max_axes(&[-1], false)?.reshape(&[b, -1])?;
    let k_scale = ops::maximum(&peak.divide(Array::from_f32(127.0))?, Array::from_f32(1e-12))?;
    let (k, _) = quantize_heads(key, Some((&mean, &k_scale)))?;
    let (q, q_scale) = quantize_heads(query, None)?;
    Ok([q, k, q_scale, k_scale])
}
