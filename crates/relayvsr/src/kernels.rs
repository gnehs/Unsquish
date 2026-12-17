//! Metal sources of the fused windowed-attention kernels in `kernels/metal`.

pub const HEADER: &str = include_str!("../../../kernels/metal/local_attention.h");
pub const WAN_SPATIAL_ATTENTION: &str = include_str!("../../../kernels/metal/wan_spatial_attention.metal");
pub const FLASH_LOCAL_ATTENTION: &str = include_str!("../../../kernels/metal/flash_local_attention.metal");

use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::{Array, Dtype};

use crate::error::{Error, Result};

const THREADGROUP: i32 = 256;

/// Rotate channel pairs (2i, 2i+1) of `x` by per-token angles, in float32, as diffusers'
/// `_apply_wan_rotary` does: even' = e*cos - o*sin, odd' = e*sin + o*cos, taking cos from
/// the even and sin from the odd column of the repeated tables.
const ROTARY: &str = r#"
    const uint pair = thread_position_in_grid.x;
    if (pair >= PAIRS) return;
    const uint half_dim = D / 2;
    const uint token = (pair / (HEADS * half_dim)) % TOKENS;
    const uint channel = 2 * (pair % half_dim);
    const float e = float(x[2 * pair]);
    const float o = float(x[2 * pair + 1]);
    const float c = cos[token * D + channel];
    const float s = sin[token * D + channel + 1];
    out[2 * pair] = T(e * c - o * s);
    out[2 * pair + 1] = T(e * s + o * c);
"#;

/// `GELU(approximate="tanh")` evaluated in float32.
const GELU_TANH: &str = r#"
    const uint i = thread_position_in_grid.x;
    if (i >= COUNT) return;
    const float v = float(x[i]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = T(0.5f * v * (1.0f + metal::precise::tanh(inner)));
"#;

/// Run an elementwise-style kernel over `threads` threads in groups of `group`, producing
/// one output shaped and typed like `output`.
fn launch(
    name: &str,
    inputs: &[(&str, &Array)],
    source: &str,
    output: &Array,
    args: Vec<(&str, TemplateArg)>,
    (threads, group): (i32, i32),
) -> Result<Array> {
    let (names, arrays): (Vec<&str>, Vec<&Array>) = inputs.iter().copied().unzip();
    let kernel = MetalKernel::new(
        name,
        &names,
        &["out"],
        source,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    )?;
    let template_args = args.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let options = MetalKernelApplyOptions { template_args, ..Default::default() };
    let spec = MetalKernelOutput { shape: output.shape().to_vec(), dtype: output.dtype() };
    let grid = ((threads + group - 1) / group * group, 1, 1);
    // SAFETY: each caller checks the input shapes against the template arguments, and every
    // kernel bounds-checks its thread index against them, writing each output element once.
    let mut out = unsafe { kernel.apply(&arrays, &[spec], grid, (group, 1, 1), options)? };
    Ok(out.remove(0))
}

/// Rotary embedding of `x` `[B, tokens, heads, D]` with float32 tables `[1, tokens, 1, D]`.
pub fn rotary(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let &[b, tokens, heads, dim] = x.shape() else {
        return Err(Error::Shape("rotary input must be [B, tokens, heads, D]".into()));
    };
    let table = [1, tokens, 1, dim];
    if cos.shape() != table || sin.shape() != table || cos.dtype() != Dtype::Float32 || sin.dtype() != Dtype::Float32 || dim % 2 != 0 {
        return Err(Error::Shape("rotary tables must be float32 [1, tokens, 1, D]".into()));
    }
    let pairs = b * tokens * heads * dim / 2;
    let int = TemplateArg::Int;
    let args = vec![
        ("T", TemplateArg::Dtype(x.dtype())),
        ("PAIRS", int(pairs)),
        ("TOKENS", int(tokens)),
        ("HEADS", int(heads)),
        ("D", int(dim)),
    ];
    launch("wan_rotary", &[("x", x), ("cos", cos), ("sin", sin)], ROTARY, x, args, (pairs, THREADGROUP))
}

/// Tanh-approximated GELU, computed in float32 and returned in `x`'s dtype.
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    let count = x.size() as i32;
    let args = vec![("T", TemplateArg::Dtype(x.dtype())), ("COUNT", TemplateArg::Int(count))];
    launch("gelu_tanh", &[("x", x)], GELU_TANH, x, args, (count, THREADGROUP))
}

/// Threads per row of the row-wise layer norm.
const NORM_THREADS: i32 = 256;

/// Float32 layer norm of each `D`-wide row with optional affine weights, then the optional
/// timestep modulation `y * (1 + scale) + shift`, stored in `T`: diffusers' `FP32LayerNorm`
/// followed by the Wan block's modulation and `type_as`. Modulation vectors are either one
/// row shared by all rows (`MOD_ROWS` false) or one row per row.
const LAYER_NORM: &str = r#"
    constexpr int PER = D / NORM_THREADS;
    const uint row = threadgroup_position_in_grid.x;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    threadgroup float partial[2][NORM_THREADS / 32];
    const device T* xr = x + row * D;
    float v[PER];
    float sum = 0.0f;
    for (int i = 0; i < PER; i++) {
        v[i] = float(xr[t + i * NORM_THREADS]);
        sum += v[i];
    }
    sum = metal::simd_sum(sum);
    if (lane == 0) partial[0][group] = sum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float mean = 0.0f;
    for (int g = 0; g < NORM_THREADS / 32; g++) mean += partial[0][g];
    mean /= float(D);
    float squares = 0.0f;
    for (int i = 0; i < PER; i++) {
        v[i] -= mean;
        squares += v[i] * v[i];
    }
    squares = metal::simd_sum(squares);
    if (lane == 0) partial[1][group] = squares;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float variance = 0.0f;
    for (int g = 0; g < NORM_THREADS / 32; g++) variance += partial[1][g];
    const float inv = metal::precise::rsqrt(variance / float(D) + eps[0]);
    const uint mod_row = MOD_ROWS ? row * D : 0;
    for (int i = 0; i < PER; i++) {
        const uint c = t + i * NORM_THREADS;
        float y = v[i] * inv;
        if (AFFINE) y = y * weight[c] + bias[c];
        if (MODULATE) y = y * (1.0f + scale[mod_row + c]) + shift[mod_row + c];
        out[row * D + c] = T(y);
    }
"#;

/// `T(float(h) + float(y) * gate)`: the Wan block's gated residual. The gate is one row
/// shared by all rows or one row per row.
const GATED_RESIDUAL: &str = r#"
    const uint i = thread_position_in_grid.x;
    if (i >= COUNT) return;
    const uint g = GATE_ROWS ? i : i % D;
    out[i] = T(float(h[i]) + float(y[i]) * gate[g]);
"#;

/// Whether `m` holds one `dim`-vector shared by all `rows`, or one per row.
fn per_row(m: &Array, rows: i32, dim: i32, what: &str) -> Result<bool> {
    match m.size() as i32 {
        n if n == dim => Ok(false),
        n if n == rows * dim => Ok(true),
        _ => Err(Error::Shape(format!("{what} must hold {dim} or {rows}x{dim} values"))),
    }
}

/// Layer norm over the last axis of `x` in float32, then optional `weight`/`bias` and
/// optional `(scale, shift)` modulation; returns `x`'s dtype.
pub fn layer_norm(x: &Array, eps: f32, affine: Option<(&Array, &Array)>, modulation: Option<(&Array, &Array)>) -> Result<Array> {
    let dim = *x.shape().last().unwrap();
    let rows = x.size() as i32 / dim;
    if dim % NORM_THREADS != 0 {
        return Err(Error::Shape(format!("layer norm width {dim} must be a multiple of {NORM_THREADS}")));
    }
    let f32 = |a: &Array| a.as_dtype(Dtype::Float32);
    let unused = Array::from_slice(&[0.0f32], &[1]);
    let (weight, bias) = match affine {
        Some((w, b)) if w.size() as i32 == dim && b.size() as i32 == dim => (f32(w)?, f32(b)?),
        Some(_) => return Err(Error::Shape("layer norm weights must match the width".into())),
        None => (unused.clone(), unused.clone()),
    };
    let (scale, shift, mod_rows) = match modulation {
        Some((scale, shift)) => {
            let rows_scale = per_row(scale, rows, dim, "scale")?;
            if per_row(shift, rows, dim, "shift")? != rows_scale {
                return Err(Error::Shape("scale and shift must have the same shape".into()));
            }
            (f32(scale)?, f32(shift)?, rows_scale)
        }
        None => (unused.clone(), unused.clone(), false),
    };
    let eps = Array::from_slice(&[eps], &[1]);
    let args = vec![
        ("T", TemplateArg::Dtype(x.dtype())),
        ("D", TemplateArg::Int(dim)),
        ("NORM_THREADS", TemplateArg::Int(NORM_THREADS)),
        ("AFFINE", TemplateArg::Bool(affine.is_some())),
        ("MODULATE", TemplateArg::Bool(modulation.is_some())),
        ("MOD_ROWS", TemplateArg::Bool(mod_rows)),
    ];
    let inputs = [("x", x), ("eps", &eps), ("weight", &weight), ("bias", &bias), ("scale", &scale), ("shift", &shift)];
    launch("layer_norm_modulate", &inputs, LAYER_NORM, x, args, (rows * NORM_THREADS, NORM_THREADS))
}

/// `h + y * gate` in float32, returned in `h`'s dtype; `gate` is float32, one `D`-vector or
/// one per row of `h`.
pub fn gated_residual(h: &Array, y: &Array, gate: &Array) -> Result<Array> {
    if h.shape() != y.shape() || gate.dtype() != Dtype::Float32 {
        return Err(Error::Shape("gated residual needs matching h and y and a float32 gate".into()));
    }
    let dim = *h.shape().last().unwrap();
    let count = h.size() as i32;
    let args = vec![
        ("T", TemplateArg::Dtype(h.dtype())),
        ("COUNT", TemplateArg::Int(count)),
        ("D", TemplateArg::Int(dim)),
        ("GATE_ROWS", TemplateArg::Bool(per_row(gate, count / dim, dim, "gate")?)),
    ];
    launch("gated_residual", &[("h", h), ("y", y), ("gate", gate)], GATED_RESIDUAL, h, args, (count, THREADGROUP))
}
