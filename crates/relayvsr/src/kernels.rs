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

fn launch(name: &str, inputs: &[&Array], source: &str, output: &Array, args: Vec<(&str, TemplateArg)>, threads: i32) -> Result<Array> {
    let names: Vec<String> = match inputs.len() {
        1 => vec!["x".into()],
        _ => vec!["x".into(), "cos".into(), "sin".into()],
    };
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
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
    let grid = ((threads + THREADGROUP - 1) / THREADGROUP * THREADGROUP, 1, 1);
    // SAFETY: every thread index is bounds-checked against the element count passed as a
    // template argument, which matches the row-contiguous input and output sizes.
    let mut out = unsafe { kernel.apply(inputs, &[spec], grid, (THREADGROUP, 1, 1), options)? };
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
    launch("wan_rotary", &[x, cos, sin], ROTARY, x, args, pairs)
}

/// Tanh-approximated GELU, computed in float32 and returned in `x`'s dtype.
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    let count = x.size() as i32;
    let args = vec![("T", TemplateArg::Dtype(x.dtype())), ("COUNT", TemplateArg::Int(count))];
    launch("gelu_tanh", &[x], GELU_TANH, x, args, count)
}
