//! Shifted-window spatial attention, as `SpatialAttentionSpec.mask_mod` defines it, run by
//! the fused Metal kernel in `kernels/metal`, on the M5's neural accelerators where it has them.

use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::Array;

use crate::error::{Error, Result};
use crate::int8::unused_scales;
use crate::kernels::{attention_kernel, WAN_SPATIAL_ATTENTION};


/// Queries per simdgroup (rows x columns) and simdgroups per threadgroup, from the
/// kernel's tile sweep at 540p.
const TILE: (usize, usize) = (2, 8);
const SIMDGROUPS: (usize, usize) = (2, 2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialSpec {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub window_height: usize,
    pub window_width: usize,
    pub temporal_window: usize,
    pub key_frames: usize,
    pub query_frame_offset: usize,
    pub key_frame_offset: usize,
}

pub struct WindowPlan {
    spec: SpatialSpec,
    kernel: MetalKernel,
    template_args: Vec<(String, TemplateArg)>,
}

impl WindowPlan {
    pub fn new(spec: SpatialSpec) -> Result<Self> {
        let qk_offset = spec
            .query_frame_offset
            .checked_sub(spec.key_frame_offset)
            .filter(|offset| offset + spec.frames <= spec.key_frames)
            .ok_or_else(|| Error::Shape("every query frame needs its key frame".into()))?;
        let (name, header) = attention_kernel("wan_spatial_attention");
        let kernel = MetalKernel::new(
            &name,
            &["q", "k", "v", "q_scale", "k_scale"],
            &["out"],
            WAN_SPATIAL_ATTENTION,
            MetalKernelOptions { header, ensure_row_contiguous: true, ..Default::default() },
        )?;
        let int = |name: &str, value: usize| (name.to_owned(), TemplateArg::Int(value as i32));
        let template_args = vec![
            int("H", spec.height),
            int("W", spec.width),
            int("FRAMES", spec.frames),
            int("KEY_FRAMES", spec.key_frames),
            int("QK_OFFSET", qk_offset),
            int("WH", spec.window_height.min(spec.height)),
            int("WW", spec.window_width.min(spec.width)),
            int("TWIN", spec.temporal_window),
            int("TQH", TILE.0),
            int("TQW", TILE.1),
            int("SGX", SIMDGROUPS.0),
            int("SGY", SIMDGROUPS.1),
        ];
        Ok(Self { spec, kernel, template_args })
    }

    /// `query` `[B, frames*H*W, heads, D]`, `key`/`value` `[B, key_frames*H*W, heads, D]`.
    pub fn attend(&self, query: &Array, key: &Array, value: &Array) -> Result<Array> {
        let s = self.spec;
        let &[b, n, heads, dim] = query.shape() else {
            return Err(Error::Shape("query must be [B, N, heads, D]".into()));
        };
        let grid = (s.height * s.width) as i32;
        let key_shape = [b, s.key_frames as i32 * grid, heads, dim];
        if n != s.frames as i32 * grid || key.shape() != key_shape || value.shape() != key_shape {
            return Err(Error::Shape("Q/K/V do not match the window plan".into()));
        }
        if dim % 32 != 0 || key.dtype() != query.dtype() || value.dtype() != query.dtype() {
            return Err(Error::Shape("the kernel needs one dtype and D a multiple of 32".into()));
        }
        // The template order is the kernel's: T, H, W, D, HEADS, then the plan's arguments.
        let mut template_args = vec![
            ("T".to_owned(), TemplateArg::Dtype(query.dtype())),
            self.template_args[0].clone(),
            self.template_args[1].clone(),
            ("D".to_owned(), TemplateArg::Int(dim)),
            ("HEADS".to_owned(), TemplateArg::Int(heads)),
        ];
        template_args.extend_from_slice(&self.template_args[2..]);
        // int8 scores would save about 5 ms of the kernel's 25, but quantizing the four
        // frames of keys every block costs as much.
        template_args.push(("QK8".to_owned(), TemplateArg::Bool(false)));
        let ((tqh, tqw), (sgx, sgy)) = (TILE, SIMDGROUPS);
        let launch = (
            (s.width.div_ceil(tqw * sgx) * 32 * sgx * sgy) as i32,
            (s.height.div_ceil(tqh * sgy) * s.frames) as i32,
            b * heads,
        );
        let output = MetalKernelOutput { shape: query.shape().to_vec(), dtype: query.dtype() };
        let options = MetalKernelApplyOptions { template_args, ..Default::default() };
        let unused = unused_scales()?;
        // SAFETY: the shapes and dtypes above match the template arguments, and with them the
        // kernel reads only inside q/k/v and writes every element of `out` exactly once.
        let mut outputs = unsafe {
            self.kernel.apply(&[query, key, value, &unused, &unused], &[output], launch, ((32 * sgx * sgy) as i32, 1, 1), options)?
        };
        Ok(outputs.remove(0))
    }
}
