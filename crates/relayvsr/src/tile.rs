//! Tiled upscaling of one image: the models run on a grid of overlapping tiles, one at a time,
//! and the tiles are blended back together, so the GPU peak follows the tile's size rather
//! than the image's.

use crate::error::Result;
use crate::flash::model::FlashModel;
use crate::letterbox::Crop;
use crate::pipeline::Upscaler;
use crate::wan::model::WanModel;

/// Input pixels each tile reaches past its cut line. The models see less around a tile's edge,
/// so only the middle of the overlap is blended: `FADE` pixels each side of the cut, across
/// which one tile fades into the other. The rest is context, and is discarded.
const OVERLAP: usize = 64;
const FADE: usize = 16;
/// Cut lines fall on multiples of this, so every tile starts on the grid the models sample
/// the whole image on (see `letterbox::ALIGN`).
const ALIGN: usize = 16;
/// Largest number of tiles along one side.
pub const MAX_SIDE: usize = 8;

/// A `cols` by `rows` grid of tiles over a `width` by `height` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub cols: usize,
    pub rows: usize,
    width: usize,
    height: usize,
}

/// Where the cuts fall along one side of `n` pixels split in `parts`, or `None` when two cuts
/// would come closer than the fades they need.
fn cuts(n: usize, parts: usize) -> Option<Vec<usize>> {
    let mut cuts: Vec<usize> = (0..=parts).map(|i| ((i * n) as f64 / parts as f64 / ALIGN as f64).round() as usize * ALIGN).collect();
    cuts[parts] = n;
    cuts.windows(2).all(|w| w[1] >= w[0] + 2 * OVERLAP + ALIGN).then_some(cuts)
}

/// The input range of tile `i` along one side, from `cuts`.
fn span(cuts: &[usize], i: usize) -> (usize, usize) {
    let start = if i == 0 { 0 } else { cuts[i] - OVERLAP };
    let end = if i + 2 == cuts.len() { cuts[i + 1] } else { cuts[i + 1] + OVERLAP };
    (start, end)
}

/// The weight of output pixel `o` in a tile spanning input `start..end` of `n`, at `scale`:
/// a linear fade across each cut with a neighbour, which the neighbour's fade makes up to 1.
fn weight(o: usize, (start, end): (usize, usize), n: usize, scale: usize) -> f32 {
    let (fade, context) = ((2 * FADE * scale) as f32, ((OVERLAP - FADE) * scale) as f32);
    let o = o as f32 + 0.5;
    let mut w = 1.0f32;
    if start > 0 {
        w = w.min((o - (scale * start) as f32 - context) / fade);
    }
    if end < n {
        w = w.min(((scale * end) as f32 - context - o) / fade);
    }
    w.clamp(0.0, 1.0)
}

impl Grid {
    /// `cols` by `rows` tiles, or `None` when the tiles would be too narrow for their fades.
    pub fn new(width: usize, height: usize, cols: usize, rows: usize) -> Option<Self> {
        (cols >= 1 && rows >= 1 && cuts(width, cols).is_some() && cuts(height, rows).is_some())
            .then_some(Self { cols, rows, width, height })
    }

    /// The whole image as one tile.
    pub fn whole(width: usize, height: usize) -> Self {
        Self { cols: 1, rows: 1, width, height }
    }

    /// The grid with the fewest tiles whose largest tile `fits`, or `None` when none up to
    /// `MAX_SIDE` by `MAX_SIDE` does. Among grids with as many tiles, the one with the smallest
    /// largest tile.
    pub fn smallest(width: usize, height: usize, fits: impl Fn(usize, usize) -> bool) -> Option<Self> {
        let mut grids: Vec<Self> = (1..=MAX_SIDE)
            .flat_map(|cols| (1..=MAX_SIDE).map(move |rows| (cols, rows)))
            .filter_map(|(cols, rows)| Self::new(width, height, cols, rows))
            .collect();
        grids.sort_by_key(|g| (g.cols * g.rows, g.largest().0 * g.largest().1));
        grids.into_iter().find(|g| {
            let (w, h) = g.largest();
            fits(w, h)
        })
    }

    /// The grid with the smallest largest tile, and the fewest tiles among those.
    pub fn finest(width: usize, height: usize) -> Self {
        (1..=MAX_SIDE)
            .flat_map(|cols| (1..=MAX_SIDE).map(move |rows| (cols, rows)))
            .filter_map(|(cols, rows)| Self::new(width, height, cols, rows))
            .min_by_key(|g| (g.largest().0 * g.largest().1, g.count()))
            .unwrap_or(Self::whole(width, height))
    }

    pub fn count(&self) -> usize {
        self.cols * self.rows
    }

    /// The width and height of the largest tile.
    pub fn largest(&self) -> (usize, usize) {
        let tiles = self.tiles();
        (tiles.iter().map(|t| t.width).max().unwrap(), tiles.iter().map(|t| t.height).max().unwrap())
    }

    /// The tiles in raster order.
    pub fn tiles(&self) -> Vec<Crop> {
        let (xs, ys) = (cuts(self.width, self.cols).unwrap(), cuts(self.height, self.rows).unwrap());
        (0..self.rows)
            .flat_map(|r| (0..self.cols).map(move |c| (c, r)))
            .map(|(c, r)| {
                let ((x0, x1), (y0, y1)) = (span(&xs, c), span(&ys, r));
                Crop { frame: (self.width, self.height), x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
            })
            .collect()
    }
}

/// The upscaled image, built up from upscaled tiles weighted by their fades.
struct Blend {
    scale: usize,
    size: (usize, usize),
    sum: Vec<f32>,
}

impl Blend {
    fn new(width: usize, height: usize, scale: usize) -> Self {
        Self { scale, size: (width, height), sum: vec![0.0; scale * width * scale * height * 3] }
    }

    /// Add `tile`, upscaled to RGB24 `[scale * height, scale * width, 3]`.
    fn add(&mut self, tile: &Crop, rgb: &[u8]) {
        let (s, (w, h)) = (self.scale, self.size);
        let (tw, row) = (s * tile.width, s * w * 3);
        let xspan = (tile.x, tile.x + tile.width);
        let yspan = (tile.y, tile.y + tile.height);
        let wx: Vec<f32> = (0..tw).map(|i| weight(s * tile.x + i, xspan, w, s)).collect();
        for (j, line) in rgb.chunks_exact(tw * 3).enumerate() {
            let oy = s * tile.y + j;
            let wy = weight(oy, yspan, h, s);
            let out = &mut self.sum[oy * row + s * tile.x * 3..][..tw * 3];
            for (i, (o, v)) in out.chunks_exact_mut(3).zip(line.chunks_exact(3)).enumerate() {
                let k = wx[i] * wy;
                for c in 0..3 {
                    o[c] += k * v[c] as f32;
                }
            }
        }
    }

    fn finish(self) -> Vec<u8> {
        self.sum.into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()
    }
}

/// Upscale the RGB24 image `rgb`, `[height, width, 3]`, tile by tile over `grid`, calling
/// `on_tile` with the number of tiles done after each.
pub fn upscale(
    wan: &WanModel,
    flash: &FlashModel,
    grid: Grid,
    seed: u64,
    rgb: &[u8],
    mut on_tile: impl FnMut(usize),
) -> Result<Vec<u8>> {
    let mut blend = Blend::new(grid.width, grid.height, flash.scale());
    for (done, tile) in grid.tiles().iter().enumerate() {
        let upscaler = Upscaler::new(wan, flash, tile.height, tile.width, seed)?.noise_window(tile.x, tile.y, grid.width, grid.height);
        upscaler.run(std::iter::once(Ok(tile.cut(rgb))), |upscaled| {
            blend.add(tile, &upscaled.rgb);
            Ok(())
        })?;
        // Hand the tile's buffers back, so the next tile does not stack on MLX's cache.
        mlx_rs::memory::clear_cache()?;
        on_tile(done + 1);
    }
    Ok(blend.finish())
}

#[cfg(test)]
mod tests {
    use super::{Blend, Grid};
    use crate::letterbox::Crop;

    #[test]
    fn tiles_cover_the_image_with_aligned_overlaps() {
        let grid = Grid::new(1000, 600, 3, 2).unwrap();
        let tiles = grid.tiles();
        assert_eq!(tiles.len(), 6);
        assert_eq!((tiles[0].x, tiles[0].width), (0, 400));
        assert_eq!((tiles[1].x, tiles[1].x + tiles[1].width), (272, 736));
        assert_eq!((tiles[2].x + tiles[2].width, tiles[5].y + tiles[5].height), (1000, 600));
        assert!(tiles.iter().all(|t| t.x % 16 == 0 && t.y % 16 == 0));
    }

    #[test]
    fn refuses_tiles_narrower_than_their_fades() {
        assert!(Grid::new(400, 400, 3, 1).is_none());
        assert!(Grid::new(400, 400, 2, 2).is_some());
    }

    #[test]
    fn blending_identical_tiles_gives_the_image_back() {
        let (w, h, scale) = (600, 400, 2);
        let image: Vec<u8> = (0..scale * w * scale * h * 3).map(|i| (i * 31 % 251) as u8).collect();
        let grid = Grid::new(w, h, 3, 2).unwrap();
        let mut blend = Blend::new(w, h, scale);
        for tile in grid.tiles() {
            let upscaled = Crop { frame: (scale * w, scale * h), x: scale * tile.x, y: scale * tile.y, width: scale * tile.width, height: scale * tile.height };
            blend.add(&tile, &upscaled.cut(&image));
        }
        assert_eq!(blend.finish(), image);
    }

    #[test]
    fn picks_the_fewest_tiles_that_fit() {
        let grid = Grid::smallest(3840, 2160, |w, h| w * h <= 2000 * 1200).unwrap();
        assert_eq!((grid.cols, grid.rows), (2, 2));
        assert_eq!(Grid::smallest(3840, 2160, |_, _| true).unwrap(), Grid::whole(3840, 2160));
        assert!(Grid::smallest(3840, 2160, |_, _| false).is_none());
    }

}
