//! Query-centred, border-truncated local GQA attention with one window per KV plane,
//! run by the fused Metal kernel (`kernels/metal/flash_local_attention.metal`).

use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::Array;

use crate::error::{Error, Result};
use crate::int8::{attention_qk, unused_scales, Precision};
use crate::kernels::{attention_kernel, FLASH_LOCAL_ATTENTION};

/// Queries per simdgroup, rows x columns, from the kernel's tile sweep at 540p.
const TILE: (usize, usize) = (4, 4);

pub struct LocalAttention {
    kernel: MetalKernel,
    qk8: bool,
}

impl LocalAttention {
    /// At [`Precision::Int8`] the scores come from int8 Q and K, see [`attention_qk`].
    pub fn new(precision: Precision) -> Result<Self> {
        precision.check()?;
        let (name, header) = attention_kernel("flash_local_attention");
        let kernel = MetalKernel::new(
            &name,
            &["q", "k", "v", "windows", "plane_mask", "q_scale", "k_scale"],
            &["out"],
            FLASH_LOCAL_ATTENTION,
            MetalKernelOptions { header, ensure_row_contiguous: true, ..Default::default() },
        )?;
        Ok(Self { kernel, qk8: precision == Precision::Int8 })
    }

    /// `query` `[B, HQ, H*W, D]`, `key`/`value` `[B, HKV, planes*H*W, D]` with one
    /// `(height, width)` window per plane. Returns the query's shape and dtype.
    pub fn attend(
        &self,
        query: &Array,
        key: &Array,
        value: &Array,
        (height, width): (usize, usize),
        windows: &[[i32; 2]],
    ) -> Result<Array> {
        let &[b, hq, n, dim] = query.shape() else {
            return Err(Error::Shape("query must be [B, HQ, N, D]".into()));
        };
        let (hkv, planes) = (key.shape()[1], windows.len() as i32);
        let tokens = (height * width) as i32;
        let key_shape = [b, hkv, planes * tokens, dim];
        if n != tokens || key.shape() != key_shape || value.shape() != key_shape {
            return Err(Error::Shape("Q/K/V do not match the grid and planes".into()));
        }
        if hq % hkv != 0 || dim % 32 != 0 || key.dtype() != query.dtype() || value.dtype() != query.dtype() {
            return Err(Error::Shape("the kernel needs grouped heads, one dtype and D a multiple of 32".into()));
        }
        let windows: Vec<i32> = windows.iter().flatten().copied().collect();
        let windows = Array::from_slice(&windows, &[planes, 2]);
        let plane_mask = Array::from_slice(&vec![true; (b * planes) as usize], &[b, planes]);
        let int = |name: &str, value: i32| (name.to_owned(), TemplateArg::Int(value));
        let template_args = vec![
            ("T".to_owned(), TemplateArg::Dtype(query.dtype())),
            int("H", height as i32),
            int("W", width as i32),
            int("D", dim),
            int("HQ", hq),
            int("HKV", hkv),
            int("QF", 1),
            int("P", planes),
            // Counting every plane as a condition plane shows all of them to the single query
            // frame, as CP = -1 would; a negative value breaks MLX's generated kernel name.
            int("CP", planes),
            int("TWIN", 1),
            int("TQH", TILE.0 as i32),
            int("TQW", TILE.1 as i32),
            ("QK8".to_owned(), TemplateArg::Bool(self.qk8)),
        ];
        let groups = hq / hkv;
        let launch = (
            width.div_ceil(TILE.1) as i32 * 32 * groups,
            height.div_ceil(TILE.0) as i32,
            b * hkv,
        );
        let output = MetalKernelOutput { shape: query.shape().to_vec(), dtype: query.dtype() };
        let options = MetalKernelApplyOptions { template_args, ..Default::default() };
        let [q, k, q_scale, k_scale] = if self.qk8 {
            attention_qk(query, key)?
        } else {
            let unused = unused_scales()?;
            [query.clone(), key.clone(), unused.clone(), unused]
        };
        // SAFETY: the shapes and dtypes above match the template arguments, and with them the
        // kernel reads only inside its inputs and writes every element of `out` exactly once.
        let mut outputs = unsafe {
            self.kernel.apply(
                &[&q, &k, value, &windows, &plane_mask, &q_scale, &k_scale],
                &[output],
                launch,
                (32 * groups, 1, 1),
                options,
            )?
        };
        Ok(outputs.remove(0))
    }
}
