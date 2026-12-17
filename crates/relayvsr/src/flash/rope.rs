//! 3-D rotary embedding (`_RotaryEmbedding3D`): 16 temporal, 24 row and 24 column
//! channels of a 64-wide head. Tables are float32, then cast to the model dtype as
//! PyTorch does; rotation happens in the model dtype.

use mlx_rs::{ops, Array, Dtype};
use mlx_rs::ops::indexing::{IndexOp, IntoStrideBy};

use crate::error::Result;

const AXIS_DIMS: [usize; 3] = [16, 24, 24];
pub const HEAD_DIM: i32 = 64;

/// cos/sin for one plane of `height x width` tokens at one temporal position, halved to
/// one value per channel pair: `[height*width, 32]`.
pub struct PlaneRope {
    pub cos: Array,
    pub sin: Array,
}

/// cos and sin of `p * theta^(-2i/dim)` for each position `p`, float32, `[positions, dim/2]`.
fn axis_table(positions: &[i32], dim: usize, theta: f32) -> [Vec<f32>; 2] {
    let inv_freq: Vec<f32> = (0..dim).step_by(2).map(|i| 1.0 / theta.powf(i as f32 / dim as f32)).collect();
    let angles: Vec<f32> = positions.iter().flat_map(|&p| inv_freq.iter().map(move |f| p as f32 * f)).collect();
    [angles.iter().map(|a| a.cos()).collect(), angles.iter().map(|a| a.sin()).collect()]
}

impl PlaneRope {
    pub fn new(temporal: i32, height: usize, width: usize, theta: f32, dtype: Dtype) -> Result<Self> {
        let (h, w) = (height as i32, width as i32);
        let rows: Vec<i32> = (0..h).collect();
        let columns: Vec<i32> = (0..w).collect();
        let axes = [
            (axis_table(&[temporal], AXIS_DIMS[0], theta), [1, 1]),
            (axis_table(&rows, AXIS_DIMS[1], theta), [h, 1]),
            (axis_table(&columns, AXIS_DIMS[2], theta), [1, w]),
        ];
        let table = |part: usize| -> Result<Array> {
            let parts = axes
                .iter()
                .zip(AXIS_DIMS)
                .map(|((table, [ah, aw]), dim)| {
                    let shape = [*ah, *aw, dim as i32 / 2];
                    Ok(ops::broadcast_to(Array::from_slice(&table[part], &shape), &[h, w, dim as i32 / 2])?)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(ops::concatenate(&parts, 2)?.reshape(&[h * w, HEAD_DIM / 2])?.as_dtype(dtype)?)
        };
        Ok(Self { cos: table(0)?, sin: table(1)? })
    }

    /// Several planes in order, concatenated along tokens.
    pub fn concat(planes: &[&PlaneRope]) -> Result<PlaneRope> {
        let cos: Vec<&Array> = planes.iter().map(|p| &p.cos).collect();
        let sin: Vec<&Array> = planes.iter().map(|p| &p.sin).collect();
        Ok(PlaneRope { cos: ops::concatenate(&cos, 0)?, sin: ops::concatenate(&sin, 0)? })
    }

    /// Rotate `x` `[B, heads, tokens, 64]`, keeping its dtype.
    pub fn apply(&self, x: &Array) -> Result<Array> {
        let even = x.index((.., .., .., (0..).stride_by(2)));
        let odd = x.index((.., .., .., (1..).stride_by(2)));
        let rotated_even = even.multiply(&self.cos)?.subtract(&odd.multiply(&self.sin)?)?;
        let rotated_odd = even.multiply(&self.sin)?.add(&odd.multiply(&self.cos)?)?;
        Ok(ops::stack(&[rotated_even, rotated_odd], -1)?.reshape(x.shape())?)
    }
}
