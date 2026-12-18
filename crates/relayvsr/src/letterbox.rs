//! Black bars around the picture, as letterboxed and pillarboxed videos carry: the models
//! upscale only the picture inside them, and the bars are filled in around the result.

/// A channel at or below this is dark. x264 at CRF 23 to 32 keeps bars within 8 of black from
/// 8 pixels past the picture's edge on, but rings up to 81 within 2 pixels of it.
const DARK: u8 = 24;
/// Rows and columns of bar kept around the picture, past the encoder's ringing.
const MARGIN: usize = 8;
/// The picture starts on a multiple of this, so the models sample it on the same grid as the
/// whole frame: the Wan latent's two pixels, 8 at 4x and 16 at 2x. On a letterboxed 540p clip
/// at 4x, a picture starting 3 rows off that grid came out 33.5 dB from the whole frame's
/// upscale and one on it 37.4 dB, about as far as another seed puts it (37.8 dB).
const ALIGN: usize = 16;
/// Bars smaller than this share of the frame are left in: padding to the token grid eats most
/// of what cropping them would save.
const MIN_SAVING: f64 = 0.05;

/// The rectangle of a `frame`-sized RGB24 frame that the models upscale; the rest is bars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crop {
    pub frame: (usize, usize),
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// One frame upscaled whole: the models' picture with the bars filled in around it.
pub struct Composed {
    pub rgb: Vec<u8>,
    /// The bars held more than black, such as a subtitle, so they were upscaled bilinearly.
    pub bars_lit: bool,
}

fn lit(pixel: &[u8]) -> bool {
    pixel.iter().any(|&c| c > DARK)
}

impl Crop {
    /// The whole frame: nothing is cropped.
    pub fn whole(width: usize, height: usize) -> Self {
        Self { frame: (width, height), x: 0, y: 0, width, height }
    }

    pub fn is_whole(&self) -> bool {
        (self.width, self.height) == self.frame
    }

    /// The smallest grid-aligned rectangle holding every lit pixel of every sample, plus `MARGIN`; the whole
    /// frame when that saves too little or every sample is dark.
    pub fn detect(samples: &[Vec<u8>], width: usize, height: usize) -> Self {
        let whole = Self::whole(width, height);
        let mut bounds: Option<(usize, usize, usize, usize)> = None;
        for sample in samples {
            for (y, row) in sample.chunks_exact(width * 3).enumerate() {
                for (x, _) in row.chunks_exact(3).enumerate().filter(|(_, p)| lit(p)) {
                    let (x0, y0, x1, y1) = bounds.get_or_insert((x, y, x, y));
                    (*x0, *y0, *x1, *y1) = ((*x0).min(x), (*y0).min(y), (*x1).max(x), (*y1).max(y));
                }
            }
        }
        let Some((x0, y0, x1, y1)) = bounds else { return whole };
        let start = |lo: usize| lo.saturating_sub(MARGIN) / ALIGN * ALIGN;
        let (x0, y0) = (start(x0), start(y0));
        let size = |lo: usize, hi: usize, n: usize| (hi + MARGIN + 1 - lo).next_multiple_of(ALIGN).min(n - lo);
        let crop = Self { frame: (width, height), x: x0, y: y0, width: size(x0, x1, width), height: size(y0, y1, height) };
        let kept = (crop.width * crop.height) as f64 / (width * height) as f64;
        if kept > 1.0 - MIN_SAVING { whole } else { crop }
    }

    /// The picture inside the bars, RGB24 `[height, width, 3]`.
    pub fn cut(&self, frame: &[u8]) -> Vec<u8> {
        let stride = self.frame.0 * 3;
        frame
            .chunks_exact(stride)
            .skip(self.y)
            .take(self.height)
            .flat_map(|row| &row[self.x * 3..(self.x + self.width) * 3])
            .copied()
            .collect()
    }

    fn in_picture(&self, x: usize, y: usize) -> bool {
        (self.x..self.x + self.width).contains(&x) && (self.y..self.y + self.height).contains(&y)
    }

    /// The bars' mean colour, or `None` when any of their pixels is lit.
    fn bar_colour(&self, frame: &[u8]) -> Option<[u8; 3]> {
        let (mut sum, mut count) = ([0u64; 3], 0u64);
        for (i, pixel) in frame.chunks_exact(3).enumerate() {
            if self.in_picture(i % self.frame.0, i / self.frame.0) {
                continue;
            }
            if lit(pixel) {
                return None;
            }
            for c in 0..3 {
                sum[c] += pixel[c] as u64;
            }
            count += 1;
        }
        Some(sum.map(|s| (s as f64 / count.max(1) as f64).round() as u8))
    }

    /// `frame` upscaled `scale` times: `picture`, the models' output for [`Crop::cut`], with
    /// the bars filled in their own colour, or upscaled bilinearly when they are lit.
    pub fn compose(&self, frame: &[u8], picture: Vec<u8>, scale: usize) -> Composed {
        if self.is_whole() {
            return Composed { rgb: picture, bars_lit: false };
        }
        let (width, height) = (scale * self.frame.0, scale * self.frame.1);
        let colour = self.bar_colour(frame);
        let mut rgb = match colour {
            Some(colour) => colour.repeat(width * height),
            None => vec![0; width * height * 3],
        };
        if colour.is_none() {
            let (w, h) = self.frame;
            let source = |o: usize, n: usize| {
                let s = ((o as f64 + 0.5) / scale as f64 - 0.5).clamp(0.0, (n - 1) as f64);
                let i = s.floor() as usize;
                (i, (i + 1).min(n - 1), s - i as f64)
            };
            for oy in 0..height {
                let (y0, y1, fy) = source(oy, h);
                for ox in 0..width {
                    if self.in_picture(ox / scale, oy / scale) {
                        continue;
                    }
                    let (x0, x1, fx) = source(ox, w);
                    for c in 0..3 {
                        let at = |x: usize, y: usize| frame[(y * w + x) * 3 + c] as f64;
                        let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                        let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                        rgb[(oy * width + ox) * 3 + c] = (top * (1.0 - fy) + bottom * fy).round() as u8;
                    }
                }
            }
        }
        let row = scale * self.width * 3;
        for (i, line) in picture.chunks_exact(row).enumerate() {
            let start = ((scale * self.y + i) * width + scale * self.x) * 3;
            rgb[start..start + row].copy_from_slice(line);
        }
        Composed { rgb, bars_lit: colour.is_none() }
    }
}

#[cfg(test)]
mod tests {
    use super::Crop;

    /// A 64x96 frame, black except a grey picture in rows 40..56, with `noise` in its bars.
    fn letterboxed(noise: u8) -> Vec<u8> {
        (0..64 * 96)
            .flat_map(|i| {
                let y = i / 64;
                let v = if (40..56).contains(&y) { 100 + (i % 7) as u8 } else { noise * (i % 2) as u8 };
                [v, v, v]
            })
            .collect()
    }

    #[test]
    fn finds_the_picture_between_noisy_bars() {
        let crop = Crop::detect(&[letterboxed(8)], 64, 96);
        assert_eq!((crop.x, crop.y, crop.width, crop.height), (0, 32, 64, 32));
    }

    #[test]
    fn keeps_a_frame_without_bars_whole() {
        let frame = vec![90; 64 * 48 * 3];
        assert!(Crop::detect(&[frame], 64, 48).is_whole());
        assert!(Crop::detect(&[vec![0; 64 * 48 * 3]], 64, 48).is_whole());
    }

    #[test]
    fn fills_dark_bars_and_keeps_the_picture() {
        let frame = letterboxed(0);
        let crop = Crop::detect(&[frame.clone()], 64, 96);
        let picture = vec![200; 2 * crop.width * 2 * crop.height * 3];
        let out = crop.compose(&frame, picture, 2);
        assert!(!out.bars_lit);
        assert_eq!(out.rgb.len(), 128 * 192 * 3);
        assert_eq!(out.rgb[0], 0);
        assert_eq!(out.rgb[(2 * crop.y * 128) * 3], 200);
    }

    #[test]
    fn upscales_a_subtitle_in_the_bars() {
        let mut frame = letterboxed(0);
        let crop = Crop::detect(&[frame.clone()], 64, 96);
        let pixel = (80 * 64 + 30) * 3;
        frame[pixel..pixel + 3].fill(255);
        let out = crop.compose(&frame, vec![200; 2 * crop.width * 2 * crop.height * 3], 2);
        assert!(out.bars_lit);
        assert!(out.rgb[(160 * 128 + 60) * 3] > 100);
    }
}
