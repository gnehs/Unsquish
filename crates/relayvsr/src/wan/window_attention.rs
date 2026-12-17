//! Exact shifted-window spatial attention, as `SpatialAttentionSpec.mask_mod` defines it.
//!
//! Each query tile attends to the smallest rectangle covering every window in the tile,
//! with a boolean mask for the exact per-query windows. Masks depend only on geometry,
//! so a [`WindowPlan`] is built once and shared by every block.

use mlx_rs::{fast, ops, Array};
use mlx_rs::ops::indexing::IndexOp;

use crate::error::{Error, Result};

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

struct Tile {
    frame: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    key_frames: std::ops::Range<usize>,
    key_rows: std::ops::Range<i32>,
    key_cols: std::ops::Range<i32>,
    mask: Array,
}

pub struct WindowPlan {
    spec: SpatialSpec,
    tiles: Vec<Tile>,
}

const TILE_HEIGHT: usize = 16;
const TILE_WIDTH: usize = 32;

fn window_starts(size: usize, window: usize) -> Vec<usize> {
    (0..size).map(|i| i.saturating_sub(window / 2).min(size - window)).collect()
}

/// `[queries, keys]` membership of each key position in each query's window, along one axis.
fn axis_mask(starts: &[usize], window: usize, key_start: usize, keys: usize) -> Vec<bool> {
    starts
        .iter()
        .flat_map(|&s| (key_start..key_start + keys).map(move |k| s <= k && k < s + window))
        .collect()
}

impl WindowPlan {
    pub fn new(spec: SpatialSpec) -> Result<Self> {
        let (h, w) = (spec.height, spec.width);
        let wh = spec.window_height.min(h);
        let ww = spec.window_width.min(w);
        let tops = window_starts(h, wh);
        let lefts = window_starts(w, ww);
        let rows = h.min(wh + TILE_HEIGHT - 1);
        let cols = w.min(ww + TILE_WIDTH - 1);
        let mut tiles = vec![];
        for frame in 0..spec.frames {
            let qt = frame + spec.query_frame_offset;
            let first = (qt + 1).saturating_sub(spec.temporal_window).max(spec.key_frame_offset)
                - spec.key_frame_offset;
            let last = (qt + 1).checked_sub(spec.key_frame_offset).filter(|&l| l > first && l <= spec.key_frames);
            let last = last.ok_or_else(|| Error::Shape("query frame without key frames".into()))?;
            for y0 in (0..h).step_by(TILE_HEIGHT) {
                let y1 = (y0 + TILE_HEIGHT).min(h);
                let ry = tops[y0].min(h - rows);
                let row_ok = axis_mask(&tops[y0..y1], wh, ry, rows);
                for x0 in (0..w).step_by(TILE_WIDTH) {
                    let x1 = (x0 + TILE_WIDTH).min(w);
                    let rx = lefts[x0].min(w - cols);
                    let col_ok = axis_mask(&lefts[x0..x1], ww, rx, cols);
                    let (th, tw) = ((y1 - y0) as i32, (x1 - x0) as i32);
                    let row_ok = Array::from_slice(&row_ok, &[th, 1, rows as i32, 1]);
                    let col_ok = Array::from_slice(&col_ok, &[1, tw, 1, cols as i32]);
                    let mask = ops::logical_and(&row_ok, &col_ok)?
                        .reshape(&[th * tw, (rows * cols) as i32])?;
                    let mask = ops::tile(&mask, &[1, (last - first) as i32])?;
                    tiles.push(Tile {
                        frame,
                        rows: y0..y1,
                        cols: x0..x1,
                        key_frames: first..last,
                        key_rows: ry as i32..(ry + rows) as i32,
                        key_cols: rx as i32..(rx + cols) as i32,
                        mask,
                    });
                }
            }
        }
        Ok(Self { spec, tiles })
    }

    /// `query` `[B, frames*H*W, heads, D]`, `key`/`value` `[B, key_frames*H*W, heads, D]`.
    pub fn attend(&self, query: &Array, key: &Array, value: &Array) -> Result<Array> {
        let s = self.spec;
        let (b, heads, dim) = (query.shape()[0], query.shape()[2], query.shape()[3]);
        let grid = |frames: usize| [b, frames as i32, s.height as i32, s.width as i32, heads, dim];
        let query = query.reshape(&grid(s.frames))?;
        let key = key.reshape(&grid(s.key_frames))?;
        let value = value.reshape(&grid(s.key_frames))?;
        let to_heads = |x: Array| -> Result<Array> {
            Ok(x.reshape(&[b, -1, heads, dim])?.transpose_axes(&[0, 2, 1, 3])?)
        };
        let scale = (dim as f32).powf(-0.5);
        let mut frames = vec![];
        let mut rows = vec![];
        let mut row = vec![];
        for (i, tile) in self.tiles.iter().enumerate() {
            let (f, r, c) = (tile.frame as i32, &tile.rows, &tile.cols);
            let q = to_heads(query.index((.., f, r.start as i32..r.end as i32, c.start as i32..c.end as i32)))?;
            let kf = tile.key_frames.start as i32..tile.key_frames.end as i32;
            let k = to_heads(key.index((.., kf.clone(), tile.key_rows.clone(), tile.key_cols.clone())))?;
            let v = to_heads(value.index((.., kf, tile.key_rows.clone(), tile.key_cols.clone())))?;
            let out = fast::scaled_dot_product_attention(
                &q, &k, &v, scale, fast::ScaledDotProductAttentionMask::Array(&tile.mask), None,
            )?;
            let shape = [b, (r.end - r.start) as i32, (c.end - c.start) as i32, heads, dim];
            row.push(out.transpose_axes(&[0, 2, 1, 3])?.reshape(&shape)?);
            let next = self.tiles.get(i + 1);
            if next.is_none_or(|n| n.rows != tile.rows || n.frame != tile.frame) {
                rows.push(ops::concatenate(&std::mem::take(&mut row), 2)?);
            }
            if next.is_none_or(|n| n.frame != tile.frame) {
                frames.push(ops::concatenate(&std::mem::take(&mut rows), 1)?);
            }
        }
        Ok(ops::stack(&frames, 1)?.reshape(&[b, -1, heads, dim])?)
    }
}
