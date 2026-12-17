//! 3-D rotary position embedding (temporal, height, width), as diffusers' `WanRotaryPosEmbed`.

use mlx_rs::{ops, Array};
use mlx_rs::ops::indexing::{IndexOp, IntoStrideBy};

use crate::error::{Error, Result};

/// Per-axis cos/sin tables, `[max_seq_len, axis_dim]`, each frequency repeated twice.
pub struct RopeTables {
    axes: [AxisTable; 3],
    max_seq_len: usize,
    head_dim: usize,
}

struct AxisTable {
    dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl AxisTable {
    /// Float32 arithmetic in the same order as `get_1d_rotary_pos_embed` on MPS.
    fn new(dim: usize, max_seq_len: usize, theta: f32) -> Self {
        let freqs: Vec<f32> = (0..dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(max_seq_len * dim);
        let mut sin = Vec::with_capacity(max_seq_len * dim);
        for position in 0..max_seq_len {
            for &freq in &freqs {
                let angle = position as f32 * freq;
                cos.extend([angle.cos(); 2]);
                sin.extend([angle.sin(); 2]);
            }
        }
        Self { dim, cos, sin }
    }

    fn row(&self, position: usize) -> (&[f32], &[f32]) {
        let range = position * self.dim..(position + 1) * self.dim;
        (&self.cos[range.clone()], &self.sin[range])
    }
}

impl RopeTables {
    pub fn new(head_dim: usize, max_seq_len: usize) -> Self {
        let spatial = 2 * (head_dim / 6);
        let temporal = head_dim - 2 * spatial;
        let table = |dim| AxisTable::new(dim, max_seq_len, 10_000.0);
        Self { axes: [table(temporal), table(spatial), table(spatial)], max_seq_len, head_dim }
    }

    /// cos and sin for every (frame, y, x) token, `[1, frames*height*width, 1, head_dim]` float32.
    pub fn for_positions(&self, height: usize, width: usize, frames: &[usize]) -> Result<(Array, Array)> {
        if frames.iter().chain([&height, &width]).any(|&p| p > self.max_seq_len)
            || frames.iter().any(|&f| f >= self.max_seq_len)
        {
            return Err(Error::Shape("rotary positions exceed rope_max_seq_len".into()));
        }
        let tokens = frames.len() * height * width;
        let mut cos = Vec::with_capacity(tokens * self.head_dim);
        let mut sin = Vec::with_capacity(tokens * self.head_dim);
        for &frame in frames {
            for y in 0..height {
                for x in 0..width {
                    for (axis, position) in self.axes.iter().zip([frame, y, x]) {
                        let (c, s) = axis.row(position);
                        cos.extend_from_slice(c);
                        sin.extend_from_slice(s);
                    }
                }
            }
        }
        let shape = [1, tokens as i32, 1, self.head_dim as i32];
        Ok((Array::from_slice(&cos, &shape), Array::from_slice(&sin, &shape)))
    }
}

/// Temporal positions of the query frame and of each cache slot during streaming.
///
/// Slots keep their physical order; each holds the newest frame that maps to it.
/// Positions are relative to an origin that keeps them below `training_frames`.
pub fn streaming_positions(frame: usize, window: usize, training_frames: usize) -> (usize, Vec<usize>) {
    let valid = (frame + 1).min(window);
    let origin = (frame + 1).saturating_sub(training_frames);
    let keys = (0..valid)
        .map(|slot| frame - (frame + window - slot) % window - origin)
        .collect();
    (frame - origin, keys)
}

/// Rotate interleaved channel pairs of `x` `[B, N, heads, D]`; returns `x`'s dtype.
pub fn apply_rotary(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let even = x.index((.., .., .., (0..).stride_by(2)));
    let odd = x.index((.., .., .., (1..).stride_by(2)));
    let cos = cos.index((.., .., .., (0..).stride_by(2)));
    let sin = sin.index((.., .., .., (1..).stride_by(2)));
    let rotated_even = even.multiply(&cos)?.subtract(&odd.multiply(&sin)?)?;
    let rotated_odd = even.multiply(&sin)?.add(&odd.multiply(&cos)?)?;
    let pairs = ops::stack(&[rotated_even, rotated_odd], -1)?;
    Ok(pairs.reshape(x.shape())?.as_dtype(x.dtype())?)
}
