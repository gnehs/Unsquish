//! The super resolution that comes with macOS, VideoToolbox's, in place of RelayVSR. It has two
//! scalers: a fast one that upscales each frame on its own, and a slower one of higher quality
//! that also reads the frame before.
//!
//! Each takes frames up to a size (the fast one 960x540 at 2x and 480x270 at 4x, the other
//! 1920x1080), so a larger frame is cut in overlapping tiles.

use std::ffi::{c_char, c_int, c_void, CStr};

use crate::error::{Error, Result};

/// Input pixels a tile sees past each of its cuts.
const CONTEXT: usize = 16;
/// The fast scaler's smallest side; a smaller frame is padded to it.
const MIN_SIDE: usize = 96;
/// Most tiles along one side, enough for a 16K input at 4x.
const MAX_TILES: usize = 48;

unsafe extern "C" {
    fn apple_supports(quality: bool, width: c_int, height: c_int, scale: c_int) -> bool;
    fn apple_download(
        width: c_int,
        height: c_int,
        progress: extern "C" fn(*mut c_void, f32),
        context: *mut c_void,
        message: *mut c_char,
        length: usize,
    ) -> bool;
    fn apple_open(quality: bool, width: c_int, height: c_int, scale: c_int, message: *mut c_char, length: usize) -> *mut c_void;
    fn apple_run(session: *mut c_void, input: *const u8, output: *mut u8, message: *mut c_char, length: usize) -> bool;
    fn apple_close(session: *mut c_void);
}

/// One tile along one side: it reads from `start`, and gives the output for `from..to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: usize,
    from: usize,
    to: usize,
}

/// Cut `n` pixels, an even number, in `parts` spans that all read as many pixels, and that
/// number. Every position is even, as the scaler's chroma planes need.
fn spans(n: usize, parts: usize) -> (usize, Vec<Span>) {
    let size = if parts == 1 { n } else { (n.div_ceil(parts) + 2 * CONTEXT + 2).next_multiple_of(2).min(n) };
    let cut = |i: usize| if i == parts { n } else { i * n / parts / 2 * 2 };
    let spans = (0..parts)
        .map(|i| Span { start: cut(i).saturating_sub(CONTEXT).min(n - size), from: cut(i), to: cut(i + 1) })
        .collect();
    (size, spans)
}

/// The fewest tiles over a `width` by `height` frame whose size is `supported`.
fn grid(width: usize, height: usize, supported: impl Fn(usize, usize) -> bool) -> Option<(usize, usize)> {
    let mut grids: Vec<_> = (1..=MAX_TILES).flat_map(|cols| (1..=MAX_TILES).map(move |rows| (cols, rows))).collect();
    grids.sort_by_key(|&(cols, rows)| (cols * rows, cols.abs_diff(rows)));
    grids.into_iter().find(|&(cols, rows)| supported(spans(width, cols).0, spans(height, rows).0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaler {
    /// Low latency: many times real time, softer.
    Fast,
    /// Cleaner edges. macOS downloads its model the first time. It only scales 4x, so 2x is
    /// that shrunk by half.
    Quality,
}

/// A VideoToolbox session, closed when dropped.
struct Session(*mut c_void);

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: opened in `AppleUpscaler::new`, closed once.
        unsafe { apple_close(self.0) }
    }
}

extern "C" fn report<F: FnMut(f32)>(context: *mut c_void, done: f32) {
    // SAFETY: `AppleUpscaler::new` passes its `F`, which outlives the download.
    unsafe { (*context.cast::<F>())(done) }
}

pub struct AppleUpscaler {
    /// One for every tile, or one per tile for the scaler that reads each tile's last frame.
    sessions: Vec<Session>,
    scale: usize,
    frame: (usize, usize),
    padded: (usize, usize),
    tile: (usize, usize),
    cols: Vec<Span>,
    rows: Vec<Span>,
}

impl AppleUpscaler {
    /// For RGB24 frames of `width` by `height`, upscaled `scale` times. When macOS has to
    /// download the scaler's model first, `downloading` hears the share done, 0 to 1.
    pub fn new<F: FnMut(f32)>(scaler: Scaler, width: usize, height: usize, scale: usize, mut downloading: F) -> Result<Self> {
        let quality = scaler == Scaler::Quality;
        let pad = |n: usize| n.max(MIN_SIDE).next_multiple_of(2);
        let padded = (pad(width), pad(height));
        // SAFETY: takes plain numbers.
        let supported = |w: usize, h: usize| unsafe { apple_supports(quality, w as c_int, h as c_int, scale as c_int) };
        let (cols, rows) = grid(padded.0, padded.1, supported)
            .ok_or_else(|| Error::Gpu(format!("macOS's super resolution cannot upscale {width}x{height} {scale}x on this Mac")))?;
        let ((tile_width, cols), (tile_height, rows)) = (spans(padded.0, cols), spans(padded.1, rows));
        let mut message = [0; 256];
        let (w, h) = (tile_width as c_int, tile_height as c_int);
        // SAFETY: `report` gets the `F` it is made for, and `message` is writable for its length.
        if quality && !unsafe { apple_download(w, h, report::<F>, (&raw mut downloading).cast(), message.as_mut_ptr(), message.len()) } {
            return Err(failure(&message));
        }
        let count = if quality { cols.len() * rows.len() } else { 1 };
        let sessions = (0..count)
            .map(|_| {
                // SAFETY: `message` is writable for the length given.
                let session = unsafe { apple_open(quality, w, h, scale as c_int, message.as_mut_ptr(), message.len()) };
                if session.is_null() { Err(failure(&message)) } else { Ok(Session(session)) }
            })
            .collect::<Result<_>>()?;
        Ok(Self { sessions, scale, frame: (width, height), padded, tile: (tile_width, tile_height), cols, rows })
    }

    /// `frame` upscaled, RGB24 `[scale * height, scale * width, 3]`.
    pub fn upscale(&mut self, frame: &[u8]) -> Result<Vec<u8>> {
        let (s, (width, height), (tw, th)) = (self.scale, self.frame, self.tile);
        if frame.len() != width * height * 3 {
            return Err(Error::Video("frame size does not match the stream".into()));
        }
        let padded = (self.padded != self.frame).then(|| pad_replicate(frame, self.frame, self.padded));
        let (source, stride) = (padded.as_deref().unwrap_or(frame), self.padded.0 * 3);
        let mut output = vec![0; s * width * s * height * 3];
        let mut input = Vec::with_capacity(tw * th * 3);
        let mut upscaled = vec![0; s * tw * s * th * 3];
        let mut sessions = self.sessions.iter().cycle();
        for row in &self.rows {
            for col in &self.cols {
                let session = sessions.next().unwrap().0;
                input.clear();
                for line in source.chunks_exact(stride).skip(row.start).take(th) {
                    input.extend_from_slice(&line[col.start * 3..(col.start + tw) * 3]);
                }
                let mut message = [0; 256];
                // SAFETY: the session is open, and both buffers hold a tile of its size.
                if !unsafe { apple_run(session, input.as_ptr(), upscaled.as_mut_ptr(), message.as_mut_ptr(), message.len()) } {
                    return Err(failure(&message));
                }
                // Padding past the frame is left out.
                let (left, right) = (s * col.from, s * col.to.min(width));
                for y in s * row.from..s * row.to.min(height) {
                    let from = ((y - s * row.start) * s * tw + left - s * col.start) * 3;
                    let to = (y * s * width + left) * 3;
                    let length = (right - left) * 3;
                    output[to..to + length].copy_from_slice(&upscaled[from..from + length]);
                }
            }
        }
        Ok(output)
    }
}

fn failure(message: &[c_char]) -> Error {
    // SAFETY: zeroed before the call, which keeps the last byte zero.
    let message = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
    Error::Gpu(format!("macOS's super resolution: {message}"))
}

/// Repeat the last column and row until the frame is `to` in size.
fn pad_replicate(frame: &[u8], (width, height): (usize, usize), to: (usize, usize)) -> Vec<u8> {
    (0..to.1)
        .flat_map(|y| (0..to.0).map(move |x| (y.min(height - 1) * width + x.min(width - 1)) * 3))
        .flat_map(|at| [frame[at], frame[at + 1], frame[at + 2]])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_cover_every_pixel_once_with_context() {
        for n in [96, 540, 962, 1080, 1920, 3840] {
            for parts in 1..=6 {
                let (size, spans) = spans(n, parts);
                assert_eq!((spans[0].from, spans[parts - 1].to), (0, n));
                assert!(spans.windows(2).all(|w| w[0].to == w[1].from));
                for s in spans {
                    assert!(s.start % 2 == 0 && s.start + size <= n);
                    assert!(s.from == 0 || s.from >= s.start + CONTEXT);
                    assert!(s.to == n || s.to + CONTEXT <= s.start + size);
                }
            }
        }
    }

    #[test]
    fn takes_the_fewest_tiles_that_fit() {
        let fits = |w: usize, h: usize| w <= 960 && h <= 540;
        assert_eq!(grid(960, 540, fits), Some((1, 1)));
        assert_eq!(grid(1920, 540, fits), Some((3, 1)));
        assert_eq!(grid(960, 540, |_, _| false), None);
    }

    /// A frame of a smooth gradient, which any upscaler should keep away from the frame's edges:
    /// there the scaler itself is off by up to 100.
    fn gradient(width: usize, height: usize) -> Vec<u8> {
        (0..width * height).flat_map(|i| [(40 + i % width * 160 / width) as u8, (40 + i / width * 160 / height) as u8, 120]).collect()
    }

    #[test]
    #[ignore = "needs macOS's super resolution, which a virtual machine lacks"]
    fn upscales_tiled_padded_and_odd_frames() {
        let fast = [(1280, 720, 2), (960, 540, 4), (51, 97, 4), (540, 961, 2)];
        let quality = [(640, 360, 2), (640, 360, 4), (51, 97, 4), (540, 1201, 2)];
        let cases = fast.map(|case| (Scaler::Fast, case)).into_iter().chain(quality.map(|case| (Scaler::Quality, case)));
        for (scaler, (width, height, scale)) in cases {
            let mut upscaler = AppleUpscaler::new(scaler, width, height, scale, |_| ()).unwrap();
            let input = gradient(width, height);
            upscaler.upscale(&input).unwrap();
            // The second frame also reads the first.
            let output = upscaler.upscale(&input).unwrap();
            let expected = gradient(scale * width, scale * height);
            assert_eq!(output.len(), expected.len());
            let (w, h, edge) = (scale * width, scale * height, 16 * scale);
            let inside = |i: usize| (edge..w - edge).contains(&(i / 3 % w)) && (edge..h - edge).contains(&(i / 3 / w));
            let worst = (0..output.len()).filter(|&i| inside(i)).map(|i| output[i].abs_diff(expected[i])).max().unwrap();
            assert!(worst <= 16, "{scaler:?} {width}x{height} x{scale}: off by {worst}");
        }
    }
}
