//! The streaming upscaler: a Wan keyframe every `window_size - 1` frames, and Flash
//! decoding every frame between two keyframes. Mirrors `CollaborativeFrameStream` in
//! `inference/refvsr_inference/runtime/streaming.py`.

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, random, Array, Dtype};

use crate::error::{Error, Result};
use crate::flash::model::{FlashModel, PreparedCondition};
use crate::wan::model::{euler_step, WanModel, WanStream};

/// The single sampling step: timestep 1000, flowing from sigma 1 to sigma 0.
const TIMESTEP: f32 = 1000.0;
const SIGMAS: (f32, f32) = (1.0, 0.0);

/// Two decoded frames show the same picture when no channel of any pixel moved by more than
/// `MAX_PIXEL_CHANGE` and no channel's mean moved by more than `MAX_MEAN_SHIFT`. A still image
/// re-encoded by x264 (CRF 23 to 30, a keyframe every second) stays within 50 and 0.06 of its
/// first frame; a 2x14 cursor appearing moves 28 pixels by over 160, and a ten-second fade to
/// black moves the mean by 0.56 in its first frame.
const MAX_PIXEL_CHANGE: u32 = 64;
const MAX_MEAN_SHIFT: f64 = 0.5;

fn same_picture(a: &[u8], b: &[u8]) -> bool {
    let mut shift = [0i64; 3];
    for (pa, pb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        for c in 0..3 {
            let d = pa[c] as i32 - pb[c] as i32;
            if d.unsigned_abs() > MAX_PIXEL_CHANGE {
                return false;
            }
            shift[c] += d as i64;
        }
    }
    let pixels = (a.len() / 3).max(1) as f64;
    shift.iter().all(|&s| (s as f64 / pixels).abs() <= MAX_MEAN_SHIFT)
}

pub struct Upscaler<'a> {
    wan: &'a WanModel,
    flash: &'a FlashModel,
    window_size: usize,
    seed: u64,
    height: usize,
    width: usize,
    reuse_still: bool,
    noise_window: Option<NoiseWindow>,
}

/// Where these frames sit in a larger image whose keyframe noise they share.
#[derive(Clone, Copy)]
struct NoiseWindow {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// One input frame as given, and normalized to [-1, 1] and padded: `[1, H', W', 3]`.
struct Frame {
    index: usize,
    rgb: Vec<u8>,
    pixels: Array,
}

/// One upscaled frame, RGB24 `[sH, sW, 3]`, in input order.
pub struct Upscaled {
    pub index: usize,
    pub rgb: Vec<u8>,
    /// A copy of the frame before, inside a still shot, rather than the models' work.
    pub repeated: bool,
}

struct Keyframe {
    prepared: PreparedCondition,
}

/// Seed for one keyframe's noise, so a given frame index always draws the same noise.
fn keyframe_seed(seed: u64, index: usize) -> u64 {
    // SplitMix64 finalizer over the pair.
    let mut z = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Repeat the last row and column until both sizes are multiples of `stride`.
fn pad_replicate(x: &Array, stride: usize) -> Result<Array> {
    let (h, w) = (x.shape()[1], x.shape()[2]);
    let round_up = |n: i32| (n as usize).next_multiple_of(stride) as i32;
    let (ph, pw) = (round_up(h), round_up(w));
    let mut x = x.clone();
    if ph > h {
        let edge = ops::broadcast_to(x.index((.., h - 1..h)), &[1, ph - h, w, 3])?;
        x = ops::concatenate(&[x, edge], 1)?;
    }
    if pw > w {
        let edge = ops::broadcast_to(x.index((.., .., w - 1..w)), &[1, ph, pw - w, 3])?;
        x = ops::concatenate(&[x, edge], 2)?;
    }
    Ok(x)
}

/// `F.interpolate(scale_factor=4, mode="bilinear", align_corners=False)` on
/// `[B, H, W, C]`, in float32: output `4i + k` samples source `i + (2k - 3) / 8`.
fn bilinear_upsample_4x(x: &Array) -> Result<Array> {
    let along_axis1 = |x: &Array| -> Result<Array> {
        let n = x.shape()[1];
        let padded = ops::concatenate(&[&x.index((.., 0..1)), x, &x.index((.., n - 1..n))], 1)?;
        let tap = |d: i32| padded.index((.., d..d + n));
        let (before, here, after) = (tap(0), tap(1), tap(2));
        let mix = |a: &Array, wa: f32, b: &Array, wb: f32| -> Result<Array> {
            Ok(a.multiply(Array::from_f32(wa))?.add(&b.multiply(Array::from_f32(wb))?)?)
        };
        let phases = [
            mix(&before, 0.375, &here, 0.625)?,
            mix(&before, 0.125, &here, 0.875)?,
            mix(&here, 0.875, &after, 0.125)?,
            mix(&here, 0.625, &after, 0.375)?,
        ];
        let mut shape = x.shape().to_vec();
        shape[1] *= 4;
        Ok(ops::stack(&phases, 2)?.reshape(&shape)?)
    };
    let rows = along_axis1(&x.as_dtype(Dtype::Float32)?)?;
    Ok(along_axis1(&rows.transpose_axes(&[0, 2, 1, 3])?)?.transpose_axes(&[0, 2, 1, 3])?)
}

impl<'a> Upscaler<'a> {
    pub fn new(wan: &'a WanModel, flash: &'a FlashModel, height: usize, width: usize, seed: u64) -> Result<Self> {
        if wan.config().upscale_factor() as usize != flash.scale() {
            return Err(Error::Checkpoint("the Wan and Flash checkpoints are for different scales".into()));
        }
        Ok(Self { wan, flash, window_size: 16, seed, height, width, reuse_still: true, noise_window: None })
    }

    /// Whether a still shot repeats its upscaled frame instead of running the models on every
    /// frame of it. On by default.
    pub fn reuse_still(self, reuse_still: bool) -> Self {
        Self { reuse_still, ..self }
    }

    /// Draw each keyframe's noise as the part at (`x`, `y`) of the noise for a `width` by
    /// `height` image, so tiles of that image draw the same noise where they overlap. `x` and
    /// `y` must be multiples of the padding stride, 16 serves both scales.
    pub fn noise_window(self, x: usize, y: usize, width: usize, height: usize) -> Self {
        Self { noise_window: Some(NoiseWindow { x, y, width, height }), ..self }
    }

    /// Output size over input size: 2 or 4, set by the checkpoints.
    pub fn scale(&self) -> usize {
        self.flash.scale()
    }

    /// Input frames are padded to a multiple of this, which the Wan patch grid needs: two
    /// latent pixels, 8 at 4x and 16 at 2x.
    fn pad_stride(&self) -> usize {
        2 * self.flash.token_stride()
    }

    fn frame(&self, index: usize, rgb: Vec<u8>) -> Result<Frame> {
        if rgb.len() != self.height * self.width * 3 {
            return Err(Error::Video("frame size does not match the stream".into()));
        }
        let shape = [1, self.height as i32, self.width as i32, 3];
        // The f32 constants would promote a bf16 frame to f32, so cast after scaling.
        let pixels = Array::from_slice(&rgb, &shape).as_dtype(Dtype::Float32)?;
        let pixels = pixels.divide(Array::from_f32(127.5))?.subtract(Array::from_f32(1.0))?.as_dtype(self.flash.dtype())?;
        Ok(Frame { index, rgb, pixels: pad_replicate(&pixels, self.pad_stride())? })
    }

    fn keyframe(&self, wan: &mut WanStream, frame: &Frame) -> Result<Keyframe> {
        // The 4x model reads a bilinear 4x upsample; the 2x model reads the frame itself.
        let lq = match self.scale() {
            4 => bilinear_upsample_4x(&frame.pixels)?.as_dtype(self.flash.dtype())?,
            _ => frame.pixels.clone(),
        };
        let stride = self.flash.token_stride() as i32;
        let (h, w) = (frame.pixels.shape()[1] / stride, frame.pixels.shape()[2] / stride);
        let channels = self.wan.config().in_channels;
        let key = random::key(keyframe_seed(self.seed, frame.index))?;
        let noise = match self.noise_window {
            None => random::normal::<f32>(&[1, h, w, channels], None, None, &key)?,
            Some(NoiseWindow { x, y, width, height }) => {
                let tokens = |n: usize| (n.next_multiple_of(self.pad_stride()) / stride as usize) as i32;
                let (x, y) = ((x / stride as usize) as i32, (y / stride as usize) as i32);
                let whole = random::normal::<f32>(&[1, tokens(height), tokens(width), channels], None, None, &key)?;
                whole.index((.., y..y + h, x..x + w))
            }
        };
        let flow = self.wan.forward(wan, &noise, &lq)?;
        let latent = euler_step(&noise, &flow, SIGMAS.0, SIGMAS.1)?.as_dtype(self.flash.dtype())?;
        Ok(Keyframe { prepared: self.flash.prepare_condition(&latent)? })
    }

    /// The upscaled frame as RGB24 bytes, `[sH, sW, 3]`, cropped to the input size.
    fn to_rgb(&self, prediction: &Array) -> Result<Vec<u8>> {
        let (h, w) = ((self.scale() * self.height) as i32, (self.scale() * self.width) as i32);
        let cropped = prediction.index((0, 0..h, 0..w));
        // Same rounding as PyTorch: the arithmetic stays in the model dtype, then truncates.
        let rgb = ops::clip(cropped.add(Array::from_f32(1.0))?.multiply(Array::from_f32(127.5))?, (0.0, 255.0))?
            .as_dtype(Dtype::Uint8)?;
        rgb.eval()?;
        Ok(rgb.as_slice::<u8>().to_vec())
    }

    /// Upscale `frames` (RGB24, `[H, W, 3]`), passing each result to `emit` in order. Memory
    /// holds one window of input frames.
    ///
    /// Once a whole window shows one picture, the frames after it that still show that picture
    /// get the window's last upscaled frame, and the next window starts where the picture
    /// changes: the models see the still shot end after one window.
    pub fn run(
        &self,
        frames: impl IntoIterator<Item = Result<Vec<u8>>>,
        mut emit: impl FnMut(Upscaled) -> Result<()>,
    ) -> Result<()> {
        let mut frames = frames.into_iter().enumerate().map(|(i, rgb)| self.frame(i, rgb?)).peekable();
        let Some(first) = frames.next().transpose()? else {
            return Err(Error::Video("the input has no frames".into()));
        };
        let mut wan = self.wan.stream(TIMESTEP)?;
        let mut start_key = self.keyframe(&mut wan, &first)?;
        let mut start = first;
        let mut first_window = true;
        loop {
            let mut window = vec![];
            for frame in frames.by_ref().take(self.window_size - 1) {
                window.push(frame?);
            }
            if window.is_empty() && !first_window {
                return Ok(());
            }
            let full = window.len() == self.window_size - 1;
            let end_key = match window.last() {
                Some(end) => Some(self.keyframe(&mut wan, end)?),
                None => None,
            };
            let still = self.reuse_still && full && window.iter().all(|frame| same_picture(&start.rgb, &frame.rgb));
            let mut stream = self.flash.begin_stream(&start_key.prepared, &end_key.as_ref().unwrap_or(&start_key).prepared)?;
            let mut last = vec![];
            for (offset, frame) in std::iter::once(&start).chain(&window).enumerate() {
                let prediction = self.flash.decode(&mut stream, &frame.pixels)?;
                // The window's first frame was the previous window's last; it only refills history.
                if first_window || offset > 0 {
                    let rgb = self.to_rgb(&prediction)?;
                    if still && offset == window.len() {
                        last = rgb.clone();
                    }
                    emit(Upscaled { index: frame.index, rgb, repeated: false })?;
                }
            }
            first_window = false;
            match (window.pop(), end_key) {
                (Some(end), Some(key)) if full => (start, start_key) = (end, key),
                _ => return Ok(()),
            }
            if still {
                while let Some(frame) = frames.next_if(|f| f.as_ref().is_ok_and(|f| same_picture(&start.rgb, &f.rgb))) {
                    emit(Upscaled { index: frame?.index, rgb: last.clone(), repeated: true })?;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::same_picture;

    fn picture() -> Vec<u8> {
        (0..64 * 48 * 3).map(|i| ((i * 37) % 200 + 20) as u8).collect()
    }

    #[test]
    fn codec_noise_is_the_same_picture() {
        let a = picture();
        let b: Vec<u8> = a.iter().enumerate().map(|(i, &v)| if i % 2 == 0 { v + 3 } else { v - 3 }).collect();
        assert!(same_picture(&a, &b));
    }

    #[test]
    fn a_small_new_object_is_a_new_picture() {
        let a = picture();
        let mut b = a.clone();
        b[3000..3006].fill(255);
        assert!(!same_picture(&a, &b));
    }

    #[test]
    fn the_start_of_a_fade_is_a_new_picture() {
        let a = picture();
        let b: Vec<u8> = a.iter().map(|&v| v - 1).collect();
        assert!(!same_picture(&a, &b));
    }
}
