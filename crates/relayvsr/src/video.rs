//! Video decoding and encoding through `ffmpeg` and `ffprobe` subprocesses, one raw RGB
//! frame at a time, so memory stays flat for videos of any length.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::JoinHandle;

use serde_json::Value;

use crate::error::{Error, Result};

/// Audio codecs an MP4 can carry as they are; anything else is re-encoded to AAC.
const MP4_AUDIO: [&str; 7] = ["aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"];

/// Frames decoded or encoded ahead of the model.
const QUEUE: usize = 4;

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    /// Average frame rate as ffprobe reports it, for example `30000/1001`.
    pub frame_rate: String,
    pub fps: f64,
    /// From the container, or estimated from the duration; `None` when neither is known.
    pub frames: Option<usize>,
    /// When each frame shows, in seconds from the file's start; `None` when they follow
    /// `frame_rate` from there.
    pub times: Option<Vec<f64>>,
    pub color: Color,
    pub audio_codec: Option<String>,
    /// The size the file shows, turned upright; frames decode at `width` by `height`, shrunk when
    /// it differs.
    pub source_size: (usize, usize),
}

/// How a video's numbers stand for colors, in ffmpeg's names. The models see the numbers as
/// they are, HDR ones too, and the output carries the same tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Color {
    pub matrix: String,
    pub primaries: String,
    pub transfer: String,
}

impl Color {
    /// The tags of a file whose frames are stored at `size`, as ffprobe reports them. A missing one
    /// is what macOS takes it for: BT.601 in a frame under 720 pixels wide and 576 high, BT.709
    /// in any other (measured with AVFoundation on macOS 27).
    fn of(stream: &Value, (width, height): (usize, usize)) -> Self {
        let tag = |name: &str| stream[name].as_str().filter(|tag| !["unknown", "reserved"].contains(tag));
        let guess = if width < 720 && height < 576 { "smpte170m" } else { "bt709" };
        // The others are not matrices ffmpeg's scaler converts.
        let matrix = tag("color_space").filter(|m| ["bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "bt2020nc"].contains(m));
        let family = match matrix.unwrap_or(guess) {
            "bt2020nc" => ["bt2020", "bt2020-10"],
            "bt709" => ["bt709"; 2],
            _ => ["smpte170m"; 2],
        };
        Self {
            matrix: matrix.unwrap_or(guess).to_owned(),
            primaries: tag("color_primaries").unwrap_or(family[0]).to_owned(),
            transfer: tag("color_transfer").unwrap_or(family[1]).to_owned(),
        }
    }

    pub fn is_hdr(&self) -> bool {
        ["smpte2084", "arib-std-b67"].contains(&self.transfer.as_str())
    }

    /// The matrix as ffmpeg's `scale` filter names it.
    fn scale_matrix(&self) -> &str {
        match self.matrix.as_str() {
            "bt2020nc" => "bt2020",
            "bt470bg" => "bt470",
            matrix => matrix,
        }
    }
}

/// `size` shrunk so its shorter side is `short_side` pixels, keeping its aspect ratio with an
/// even longer side, when that side is longer: 720 makes 1920x1080 1280x720 and 1080x1920
/// 720x1280. It never grows.
pub fn shrink_to((width, height): (usize, usize), short_side: usize) -> (usize, usize) {
    let short = width.min(height);
    if short <= short_side {
        return (width, height);
    }
    let long = (width.max(height) as f64 * short_side as f64 / short as f64 / 2.0).round() as usize * 2;
    if width < height { (short_side, long.max(2)) } else { (long.max(2), short_side) }
}

impl VideoInfo {
    /// Decode frames whose shorter side is no more than `short_side`, shrunk with Lanczos.
    pub fn shrink_to(self, short_side: usize) -> Self {
        let (width, height) = shrink_to(self.source_size, short_side);
        Self { width, height, ..self }
    }

    /// A still image: one frame, already decoded.
    pub fn image(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            frame_rate: "1".into(),
            fps: 1.0,
            frames: Some(1),
            times: None,
            color: Color::of(&Value::Null, (width, height)),
            audio_codec: None,
            source_size: (width, height),
        }
    }

    /// When frame `index` shows, in seconds from the file's start.
    pub fn time_of(&self, index: usize) -> f64 {
        let Some(times) = &self.times else { return index as f64 / self.fps };
        let last = times.len() - 1;
        times[index.min(last)] + index.saturating_sub(last) as f64 / self.fps
    }

    /// The ffmpeg filter that turns a decoded frame into RGB of `width` by `height`. ffmpeg has
    /// turned it upright by then.
    fn rgb_filter(&self) -> String {
        let matrix = self.color.scale_matrix();
        if (self.width, self.height) == self.source_size {
            return format!("scale=in_color_matrix={matrix}");
        }
        format!("scale={}:{}:flags=lanczos:in_color_matrix={matrix}", self.width, self.height)
    }
}

fn probe_entries(path: &Path, stream: &str, entries: &str) -> Result<Vec<String>> {
    let output = Command::new("ffprobe")
        .args(["-v", "error"])
        .args(if stream.is_empty() { vec![] } else { vec!["-select_streams", stream] })
        .args(["-show_entries", entries])
        .args(["-of", "default=noprint_wrappers=1:nokey=1"])
        .arg(path)
        .output()
        .map_err(|e| Error::Video(format!("cannot run ffprobe: {e}")))?;
    if !output.status.success() {
        return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).lines().map(str::to_owned).collect())
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    let entries = "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,color_space,color_primaries,color_transfer\
:stream_side_data=rotation:format=duration,start_time";
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", entries, "-of", "json"])
        .arg(path)
        .output()
        .map_err(|e| Error::Video(format!("cannot run ffprobe: {e}")))?;
    if !output.status.success() {
        return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
    }
    let probed: Value = serde_json::from_slice(&output.stdout).map_err(|e| Error::Video(format!("ffprobe's answer is unreadable: {e}")))?;
    let first = |kind: &str| probed["streams"].as_array()?.iter().find(|stream| stream["codec_type"] == kind);
    let video = first("video").ok_or_else(|| Error::Video(format!("{} has no video stream", path.display())))?;
    let frame_rate = video["avg_frame_rate"].as_str().unwrap_or_default();
    let fps = match frame_rate.split_once('/') {
        Some((n, d)) => n.parse::<f64>().ok().zip(d.parse::<f64>().ok()).map(|(n, d)| n / d),
        None => frame_rate.parse().ok(),
    }
    .filter(|fps| fps.is_finite() && *fps > 0.0)
    .ok_or_else(|| Error::Video(format!("frame rate {frame_rate} is unusable")))?;
    let side = |name: &str| video[name].as_u64().map(|n| n as usize).ok_or_else(|| Error::Video(format!("{} has no {name}", path.display())));
    let stored = (side("width")?, side("height")?);
    let rotation = video["side_data_list"].as_array().and_then(|list| list.iter().find_map(|data| data["rotation"].as_f64())).unwrap_or(0.0);
    let (width, height) = if quarter_turned(rotation) { (stored.1, stored.0) } else { stored };
    let number = |value: &Value| value.as_str().and_then(|n| n.parse::<f64>().ok());
    // VP8 stores frames that are never shown as packets of their own.
    let times = if video["codec_name"] == "vp8" { vec![] } else { packet_times(path, number(&probed["format"]["start_time"]).unwrap_or(0.0))? };
    Ok(VideoInfo {
        width,
        height,
        source_size: (width, height),
        frame_rate: frame_rate.to_owned(),
        fps,
        frames: number(&video["nb_frames"])
            .map(|n| n as usize)
            .or(Some(times.len()))
            .filter(|&n| n > 0)
            .or_else(|| Some((number(&probed["format"]["duration"])? * fps).round() as usize)),
        times: varies(&times, fps).then_some(times),
        color: Color::of(video, stored),
        audio_codec: first("audio").and_then(|audio| audio["codec_name"].as_str()).map(str::to_owned),
    })
}

/// Whether a display matrix's `rotation`, in degrees, swaps width and height.
fn quarter_turned(rotation: f64) -> bool {
    (rotation.rem_euclid(180.0) - 90.0).abs() < 1.0
}

/// When each packet of the first video stream shows, in order, in seconds after `start`. Empty
/// when the file does not say for all of them, as an AVI does not.
fn packet_times(path: &Path, start: f64) -> Result<Vec<f64>> {
    let mut times = vec![];
    for packet in probe_entries(path, "v:0", "packet=pts_time,flags")?.chunks_exact(2) {
        // An edit list cuts these: they are decoded, but not shown.
        if packet[1].contains('D') {
            continue;
        }
        match packet[0].parse::<f64>() {
            Ok(time) => times.push(time - start),
            Err(_) => return Ok(vec![]),
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times)
}

/// Whether frames at `times` stray more than half a frame from a constant `fps` that starts with
/// the file: they come unevenly, or the picture starts after the sound.
fn varies(times: &[f64], fps: f64) -> bool {
    times.iter().enumerate().any(|(i, time)| (time - i as f64 / fps).abs() > 0.5 / fps)
}

/// Decoded RGB24 frames of the first video stream, read on a background thread.
pub struct FrameReader {
    child: Child,
    frames: Option<Receiver<std::io::Result<Vec<u8>>>>,
    thread: Option<JoinHandle<()>>,
}

impl FrameReader {
    pub fn open(path: &Path, info: &VideoInfo, decoder: Decoder) -> Result<Self> {
        let hwaccel: &[&str] = match decoder {
            Decoder::Software => &[],
            Decoder::VideoToolbox => &["-hwaccel", "videotoolbox"],
        };
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error"])
            .args(hwaccel)
            .arg("-i")
            .arg(path)
            .args(["-vf", &info.rgb_filter()])
            .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        let mut stdout = child.stdout.take().unwrap();
        let size = info.width * info.height * 3;
        let (sender, frames) = sync_channel(QUEUE);
        let thread = std::thread::spawn(move || loop {
            let mut frame = vec![0; size];
            match stdout.read_exact(&mut frame) {
                Ok(()) if sender.send(Ok(frame)).is_ok() => {}
                Ok(()) => return,
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return,
                Err(e) => {
                    let _ = sender.send(Err(e));
                    return;
                }
            }
        });
        Ok(Self { child, frames: Some(frames), thread: Some(thread) })
    }
}

impl Iterator for FrameReader {
    type Item = Result<Vec<u8>>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.frames.as_ref()?.recv().ok()?.map_err(Error::from))
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        // Stop ffmpeg before its pipe closes, or it reports the broken pipe; then close
        // the channel to unblock a reader thread waiting on a full queue.
        let _ = self.child.kill();
        self.frames.take();
        let _ = self.child.wait();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// `count` RGB24 frames spread evenly over frames `start..start + frames`, each decoded after a
/// seek. A sample past the end, as an estimated frame count can put it, is left out.
pub fn sample_frames(path: &Path, info: &VideoInfo, start: usize, frames: usize, count: usize) -> Result<Vec<Vec<u8>>> {
    let size = info.width * info.height * 3;
    let mut samples = vec![];
    for i in 0..count {
        let frame = start as f64 + (i as f64 + 0.5) * frames as f64 / count as f64;
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-ss", &format!("{:.3}", frame / info.fps), "-i"])
            .arg(path)
            .args(["-vf", &info.rgb_filter()])
            .args(["-map", "0:v:0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        if output.stdout.len() == size {
            samples.push(output.stdout);
        }
    }
    Ok(samples)
}

/// Where the output's audio comes from: the source file's range that the frames cover.
pub struct AudioSource<'a> {
    pub path: &'a Path,
    pub codec: &'a str,
    pub start_seconds: f64,
    /// `None` runs to the end of the source.
    pub duration_seconds: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decoder {
    Software,
    /// Apple's hardware decoder through `-hwaccel videotoolbox`.
    VideoToolbox,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoder {
    /// libx264 at CRF 18, as `inference/` encodes.
    X264,
    /// Apple's hardware H.264 encoder.
    H264VideoToolbox,
    /// Apple's hardware HEVC encoder, tagged `hvc1` so QuickTime plays it.
    HevcVideoToolbox,
}

impl std::str::FromStr for Decoder {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "software" => Ok(Self::Software),
            "videotoolbox" => Ok(Self::VideoToolbox),
            _ => Err(format!("unknown decoder {s}; use software or videotoolbox")),
        }
    }
}

impl std::str::FromStr for Encoder {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "x264" => Ok(Self::X264),
            "h264-videotoolbox" => Ok(Self::H264VideoToolbox),
            "hevc-videotoolbox" => Ok(Self::HevcVideoToolbox),
            _ => Err(format!("unknown encoder {s}; use x264, h264-videotoolbox or hevc-videotoolbox")),
        }
    }
}

impl Encoder {
    /// Encoder arguments, and the pixel format it takes. HDR is always 10-bit HEVC: QuickTime plays
    /// no 10-bit H.264. VideoToolbox runs at constant quality 75 of 100, about 49 dB from the frames on 540p output against 51 dB for x264 at two thirds of the size.
    fn args(self, hdr: bool) -> &'static [&'static str] {
        match self {
            _ if hdr => &["-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-q:v", "75", "-tag:v", "hvc1", "-pix_fmt", "p010le"],
            Self::X264 => &["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p"],
            Self::H264VideoToolbox => &["-c:v", "h264_videotoolbox", "-q:v", "75", "-pix_fmt", "yuv420p"],
            Self::HevcVideoToolbox => &["-c:v", "hevc_videotoolbox", "-q:v", "75", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"],
        }
    }
}

/// Just enough Matroska to hand ffmpeg raw frames that each carry their time, which a bare
/// `rawvideo` pipe cannot.
mod matroska {
    /// Times are in microseconds.
    pub const TICKS_PER_SECOND: f64 = 1e6;
    /// The least between two frames: over a tick of the MP4's 90 kHz clock.
    pub const MIN_STEP: u64 = 12;
    /// ffmpeg refuses a block of 256 MiB or more.
    pub const MAX_FRAME: usize = (1 << 28) - 16;

    /// A size in its eight-byte form.
    fn size(bytes: usize) -> [u8; 8] {
        (1 << 56 | bytes as u64).to_be_bytes()
    }

    fn element(id: &[u8], payload: &[u8]) -> Vec<u8> {
        [id, &size(payload.len()), payload].concat()
    }

    fn number(id: &[u8], value: u64) -> Vec<u8> {
        element(id, &value.to_be_bytes())
    }

    /// Everything before the first frame, for RGB24 frames that come `fps` to the second on average.
    pub fn header(width: usize, height: usize, fps: f64) -> Vec<u8> {
        let doc_type = [element(&[0x42, 0x82], b"matroska"), number(&[0x42, 0x87], 4), number(&[0x42, 0x85], 2)].concat();
        let picture = [number(&[0xb0], width as u64), number(&[0xba], height as u64), element(&[0x2e, 0xb5, 0x24], b"RGB\x18")].concat();
        let track = [
            number(&[0xd7], 1),
            number(&[0x73, 0xc5], 1),
            number(&[0x83], 1),
            element(&[0x86], b"V_UNCOMPRESSED"),
            number(&[0x23, 0xe3, 0x83], (1e9 / fps).round() as u64),
            element(&[0xe0], &picture),
        ]
        .concat();
        [
            element(&[0x1a, 0x45, 0xdf, 0xa3], &doc_type),
            // The segment runs to the end of the stream: its size is unknown.
            vec![0x18, 0x53, 0x80, 0x67, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
            element(&[0x15, 0x49, 0xa9, 0x66], &number(&[0x2a, 0xd7, 0xb1], 1000)),
            element(&[0x16, 0x54, 0xae, 0x6b], &element(&[0xae], &track)),
        ]
        .concat()
    }

    /// What goes before the `bytes` of a frame shown at `time`: a cluster of its own.
    pub fn frame_header(time: u64, bytes: usize) -> Vec<u8> {
        let time = number(&[0xe7], time);
        let block = [&[0xa3][..], &size(4 + bytes), &[0x81, 0, 0, 0x80]].concat();
        [&[0x1f, 0x43, 0xb6, 0x75][..], &size(time.len() + block.len() + bytes), &time, &block].concat()
    }
}

/// MP4 encoder fed with RGB24 frames on a background thread. The file appears at its
/// final path only after [`FrameWriter::finish`] succeeds.
pub struct FrameWriter {
    child: Child,
    frames: Option<SyncSender<Vec<u8>>>,
    thread: Option<JoinHandle<std::io::Result<()>>>,
    partial: PathBuf,
    output: PathBuf,
    frame_size: usize,
}

impl FrameWriter {
    /// Frames of `frame` size (width, height) are written at `size`, resized with Lanczos when the
    /// two differ, with the color and the timing of `source`'s from `start_frame` on.
    pub fn create(
        output: &Path,
        frame: (usize, usize),
        size: (usize, usize),
        source: &VideoInfo,
        start_frame: usize,
        audio: Option<AudioSource>,
        encoder: Encoder,
    ) -> Result<Self> {
        let (width, height) = frame;
        let partial = output.with_extension("partial.mp4");
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y"]);
        let frame_size = width * height * 3;
        let source = source.clone();
        let timed = source.times.is_some() && frame_size < matroska::MAX_FRAME;
        if timed {
            command.args(["-f", "matroska", "-i", "-"]);
        } else {
            command
                .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{width}x{height}")])
                .args(["-framerate", &source.frame_rate, "-i", "-"]);
        }
        if let Some(audio) = &audio {
            command.args(["-ss", &format!("{:.6}", audio.start_seconds)]);
            if let Some(duration) = audio.duration_seconds {
                command.args(["-t", &format!("{duration:.6}")]);
            }
            command
                .arg("-i")
                .arg(audio.path)
                .args(["-map", "0:v", "-map", "1:a:0"])
                .args(["-c:a", if MP4_AUDIO.contains(&audio.codec) { "copy" } else { "aac" }]);
        }
        // 4:2:0 needs even dimensions, which a 2x or 4x upscale always has.
        if !size.0.is_multiple_of(2) || !size.1.is_multiple_of(2) {
            return Err(Error::Video("output size must be even".into()));
        }
        if timed {
            command.args(["-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-video_track_timescale", "90000"]);
        }
        let Color { matrix, primaries, transfer } = &source.color;
        let to_yuv = format!(
            "scale=out_color_matrix={}:out_range=tv,setparams=range=tv:colorspace={matrix}:color_primaries={primaries}:color_trc={transfer}",
            source.color.scale_matrix()
        );
        let filter = if size == frame { to_yuv } else { format!("scale={}:{}:flags=lanczos,{to_yuv}", size.0, size.1) };
        let mut child = command
            .args(["-vf", &filter])
            .args(encoder.args(source.color.is_hdr()))
            .args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(&partial)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        let mut stdin: ChildStdin = child.stdin.take().unwrap();
        let (frames, receiver) = sync_channel::<Vec<u8>>(QUEUE);
        let thread = std::thread::spawn(move || {
            if !timed {
                return receiver.iter().try_for_each(|frame| stdin.write_all(&frame));
            }
            stdin.write_all(&matroska::header(width, height, source.fps))?;
            let start = source.time_of(start_frame);
            let mut next = 0;
            for (i, frame) in receiver.iter().enumerate() {
                // Encoders refuse two frames at one time.
                let time = (((source.time_of(start_frame + i) - start) * matroska::TICKS_PER_SECOND).round() as u64).max(next);
                next = time + matroska::MIN_STEP;
                stdin.write_all(&matroska::frame_header(time, frame.len()))?;
                stdin.write_all(&frame)?;
            }
            Ok(())
        });
        Ok(Self {
            child,
            frames: Some(frames),
            thread: Some(thread),
            partial,
            output: output.to_owned(),
            frame_size,
        })
    }

    pub fn write(&mut self, frame: Vec<u8>) -> Result<()> {
        if frame.len() != self.frame_size {
            return Err(Error::Video("frame size does not match the encoder".into()));
        }
        let sent = self.frames.as_ref().is_some_and(|frames| frames.send(frame).is_ok());
        if !sent {
            return Err(self.stop().err().unwrap_or_else(|| Error::Video("the encoder stopped early".into())));
        }
        Ok(())
    }

    /// Close the stream, wait for the encoder and move the file into place.
    pub fn finish(mut self) -> Result<()> {
        let finished = self.stop().and_then(|()| Ok(std::fs::rename(&self.partial, &self.output)?));
        if finished.is_err() {
            let _ = std::fs::remove_file(&self.partial);
        }
        finished
    }

    fn stop(&mut self) -> Result<()> {
        self.frames.take();
        let written = self.thread.take().map_or(Ok(()), |t| t.join().unwrap_or(Ok(())));
        let status = self.child.wait()?;
        if !status.success() {
            return Err(Error::Video(format!("ffmpeg encoder exited with {status}")));
        }
        Ok(written?)
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.frames.take();
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_file(&self.partial);
        }
    }
}

/// File extensions read as a still image rather than a video.
pub const IMAGE_EXTENSIONS: [&str; 10] = ["png", "jpg", "jpeg", "heic", "heif", "webp", "avif", "bmp", "tif", "tiff"];

pub fn is_image(path: &Path) -> bool {
    has_extension(path, &IMAGE_EXTENSIONS)
}

/// A still image decoded to RGB24, turned upright as its EXIF orientation says.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// Whether the source has an alpha channel, which [`ImageWriter`] carries over.
    pub alpha: bool,
    /// The ICC profile that says what colors `rgb` stands for, such as the Display P3 of an
    /// iPhone's photos, which [`ImageWriter`] carries over too.
    pub profile: Option<Vec<u8>>,
}

impl Image {
    /// The image shrunk with Lanczos so its shorter side is no more than `short_side`, as
    /// [`VideoInfo::shrink_to`] shrinks a video's frames.
    pub fn shrink_to(self, short_side: usize) -> Result<Self> {
        let (width, height) = shrink_to((self.width, self.height), short_side);
        if (width, height) == (self.width, self.height) {
            return Ok(self);
        }
        let Self { width: source_width, height: source_height, rgb, alpha, profile } = self;
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{source_width}x{source_height}"), "-i", "-"])
            .args(["-vf", &format!("scale={width}:{height}:flags=lanczos"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                let mut stdin = child.stdin.take().unwrap();
                let writer = std::thread::spawn(move || stdin.write_all(&rgb));
                let output = child.wait_with_output()?;
                writer.join().expect("the writer does not panic")?;
                Ok(output)
            })
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        if !output.status.success() || output.stdout.len() != width * height * 3 {
            return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
        }
        Ok(Self { width, height, rgb: output.stdout, alpha, profile })
    }
}

/// Decode the first frame of `path` through ffmpeg as a PPM, whose header gives the size
/// after rotation (ffprobe reports it before).
pub fn read_image(path: &Path) -> Result<Image> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"])
        .output()
        .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
    if !output.status.success() {
        return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
    }
    let data = output.stdout;
    // "P6", width, height and maxval, each followed by one whitespace byte.
    let mut fields = vec![];
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b.is_ascii_whitespace() {
            if i > start {
                fields.push(std::str::from_utf8(&data[start..i]).unwrap_or_default().to_owned());
            }
            start = i + 1;
            if fields.len() == 4 {
                break;
            }
        }
    }
    let parse = |s: &str| s.parse::<usize>().map_err(|_| Error::Video(format!("{} is not an image ffmpeg can read", path.display())));
    let [magic, width, height, maxval] = &fields[..] else {
        return Err(Error::Video(format!("{} is not an image ffmpeg can read", path.display())));
    };
    let (width, height) = (parse(width)?, parse(height)?);
    let rgb = data.get(start..start + width * height * 3).map(<[u8]>::to_vec);
    let (Some(rgb), "P6", "255") = (rgb, magic.as_str(), maxval.as_str()) else {
        return Err(Error::Video(format!("{} decoded to an unexpected PPM", path.display())));
    };
    let pix_fmt = probe_entries(path, "v:0", "stream=pix_fmt")?.into_iter().next().unwrap_or_default();
    let alpha = pix_fmt == "pal8" || ["rgba", "bgra", "argb", "abgr", "ya", "yuva", "gbrap"].iter().any(|p| pix_fmt.starts_with(p));
    Ok(Image { width, height, rgb, alpha, profile: color_profile(path) })
}

/// The ICC profile of the image at `path`, through macOS's `sips`, as ffmpeg has no way to save one.
/// A gray or CMYK image's is left out: it does not describe the RGB that ffmpeg decodes it to.
fn color_profile(path: &Path) -> Option<Vec<u8>> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let file = std::env::temp_dir().join(format!("relayvsr-{}-{count}.icc", std::process::id()));
    let ran = Command::new("/usr/bin/sips").arg("-x").arg(&file).arg(path).stdout(Stdio::null()).stderr(Stdio::null()).status();
    let profile = std::fs::read(&file).ok();
    let _ = std::fs::remove_file(&file);
    // Bytes 16 to 20 of a profile name the color space of the pixels it describes.
    profile.filter(|profile| ran.is_ok_and(|status| status.success()) && profile.get(16..20) == Some(b"RGB "))
}

/// Everything in a TIFF before the pixels of an 8-bit image of `channels`: RGB, or RGB and alpha.
/// A TIFF carries a color profile with the pixels, which a bare `rawvideo` pipe cannot.
fn tiff_header((width, height): (usize, usize), channels: usize, profile: Option<&[u8]>) -> Vec<u8> {
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    const UNDEFINED: u16 = 7;
    let profile = profile.unwrap_or_default();
    let count = 11 + usize::from(channels == 4) + usize::from(!profile.is_empty());
    // The header and the directory: a count, entries of 12 bytes, and no next directory.
    let depths = 8 + 2 + count * 12 + 4;
    let profile_at = depths + 2 * channels;
    let pixels = profile_at + profile.len();
    let mut entries = vec![
        (256, LONG, 1, width),
        (257, LONG, 1, height),
        (258, SHORT, channels, depths),            // bits per channel
        (259, SHORT, 1, 1),                        // no compression
        (262, SHORT, 1, 2),                        // RGB
        (273, LONG, 1, pixels),                    // one strip, starting here
        (274, SHORT, 1, 1),                        // upright
        (277, SHORT, 1, channels),
        (278, LONG, 1, height),                    // rows in the strip
        (279, LONG, 1, width * height * channels), // bytes in the strip
        (284, SHORT, 1, 1),                        // channels interleaved
    ];
    if channels == 4 {
        entries.push((338, SHORT, 1, 2)); // alpha that the colors are not multiplied by
    }
    if !profile.is_empty() {
        entries.push((34675, UNDEFINED, profile.len(), profile_at));
    }
    let mut out = b"II*\0\x08\0\0\0".to_vec();
    out.extend((count as u16).to_le_bytes());
    for (tag, kind, count, value) in entries {
        out.extend(u16::to_le_bytes(tag));
        out.extend(kind.to_le_bytes());
        // Little-endian, so a lone SHORT reads the same from a LONG's four bytes.
        out.extend((count as u32).to_le_bytes());
        out.extend((value as u32).to_le_bytes());
    }
    out.extend([0; 4]);
    out.extend([8, 0].repeat(channels));
    out.extend(profile);
    out
}

/// Have ffmpeg read one RGB24 image of `size` and its color profile from stdin; returns what goes
/// there before the pixels.
pub fn image_input(ffmpeg: &mut Command, size: (usize, usize), profile: Option<&[u8]>) -> Vec<u8> {
    let (w, h) = size;
    let header = profile.map_or(vec![], |profile| tiff_header(size, 3, Some(profile)));
    if header.is_empty() {
        ffmpeg.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-i", "-"]);
    } else {
        ffmpeg.args(["-f", "tiff_pipe", "-frame_size", &(header.len() + w * h * 3).to_string(), "-i", "-"]);
    }
    header
}

/// The RGB24 image `rgb` of `size` at one pixel for each block of `by` by `by`, their mean. A last
/// column or row that fills no block is left out.
pub fn shrink_by(rgb: &[u8], (width, height): (usize, usize), by: usize) -> (Vec<u8>, (usize, usize)) {
    let (w, h) = (width / by, height / by);
    let mut out = Vec::with_capacity(w * h * 3);
    for rows in rgb.chunks_exact(width * 3 * by).take(h) {
        let mut sums = vec![0u32; w * 3];
        for row in rows.chunks_exact(width * 3) {
            for (sum, block) in sums.chunks_exact_mut(3).zip(row.chunks_exact(by * 3)) {
                for pixel in block.chunks_exact(3) {
                    for c in 0..3 {
                        sum[c] += pixel[c] as u32;
                    }
                }
            }
        }
        out.extend(sums.iter().map(|sum| (sum / (by * by) as u32) as u8));
    }
    (out, (w, h))
}

/// The most pixels of an RGB24 image handed to ffmpeg, which refuses one whose buffers would pass
/// 2 GiB: it took 246 megapixels and refused 384.
pub const MAX_FFMPEG_PIXELS: usize = 250_000_000;
/// The same for its JPEG encoder, which took 154 megapixels and refused 195.
const MAX_FFMPEG_JPEG_PIXELS: usize = 150_000_000;
/// The longest side a JPEG can have.
const MAX_JPEG_SIDE: usize = 65_535;

/// The alpha channel of the image at `path`, `[height, width]`, or `None` when it is opaque all over.
fn read_alpha(path: &Path) -> Result<Option<Vec<u8>>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", "format=rgba,alphaextract", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .output()
        .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
    if !output.status.success() {
        return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
    }
    Ok(Some(output.stdout).filter(|alpha| alpha.iter().any(|&a| a < 255)))
}

/// Row `y` of `plane`, `width` wide, upscaled `scale` times bilinearly.
fn bilinear_row(plane: &[u8], width: usize, scale: usize, y: usize) -> Vec<u8> {
    let height = plane.len() / width;
    // The two source pixels around an output pixel's center, and how far it is to the second.
    let around = |i: usize, n: usize| {
        let at = ((i as f32 + 0.5) / scale as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        (at as usize, (at as usize + 1).min(n - 1), at.fract())
    };
    let (y0, y1, fy) = around(y, height);
    let (top, bottom) = (&plane[y0 * width..][..width], &plane[y1 * width..][..width]);
    let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
    (0..scale * width)
        .map(|x| {
            let (x0, x1, fx) = around(x, width);
            let across = |row: &[u8]| mix(row[x0] as f32, row[x1] as f32, fx);
            mix(across(top), across(bottom), fy).round() as u8
        })
        .collect()
}

/// Writes one upscaled frame as an image whose format follows the output's extension. As with
/// [`FrameWriter`], the file appears at its final path only once it is complete.
pub struct ImageWriter {
    output: PathBuf,
    /// The size (width, height) of `rgb`, which is saved at `size`.
    frame: (usize, usize),
    size: (usize, usize),
    /// The output's size over the source's.
    scale: usize,
    /// The source image, whose alpha channel is upscaled, with Lanczos where ffmpeg takes the size,
    /// and put back.
    alpha_source: Option<PathBuf>,
    /// The source's ICC profile, put in a PNG or a JPEG.
    profile: Option<Vec<u8>>,
    rgb: Option<Vec<u8>>,
}

impl ImageWriter {
    /// For the image at `source`, read as `image`, upscaled `model_scale` times by the model and
    /// saved at `scale` times its size. Refuses a size that no file could hold, so that is known
    /// before the upscaling.
    pub fn create(output: &Path, source: &Path, image: &Image, model_scale: usize, scale: usize) -> Result<Self> {
        if !is_image(output) {
            return Err(Error::Video(format!("{} needs an image extension such as .png", output.display())));
        }
        let (w, h) = (scale * image.width, scale * image.height);
        let writer = Self {
            output: output.to_owned(),
            frame: (model_scale * image.width, model_scale * image.height),
            size: (w, h),
            scale,
            alpha_source: image.alpha.then(|| source.to_owned()),
            profile: image.profile.clone(),
            rgb: None,
        };
        // Offsets in a TIFF are 32 bits; its header and profile are far under a megabyte.
        let holds = w * h * if image.alpha { 4 } else { 3 } + (1 << 20) < u32::MAX as usize;
        if !holds || writer.is_jpeg() && w.max(h) > MAX_JPEG_SIDE {
            return Err(Error::Video(format!("a {w}x{h} image is too large to save; upscale it less, or shrink it first")));
        }
        Ok(writer)
    }

    pub fn write(&mut self, frame: Vec<u8>) -> Result<()> {
        if frame.len() != self.frame.0 * self.frame.1 * 3 || self.rgb.is_some() {
            return Err(Error::Video("an image takes one frame of the model's size".into()));
        }
        let by = self.frame.0 / self.size.0;
        if by > 1 && self.frame.0 * self.frame.1 > MAX_FFMPEG_PIXELS {
            let (rgb, size) = shrink_by(&frame, self.frame, by);
            (self.rgb, self.frame) = (Some(rgb), size);
        } else {
            self.rgb = Some(frame);
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        let rgb = self.rgb.take().ok_or_else(|| Error::Video("no frame to write".into()))?;
        let extension = self.output.extension().and_then(|e| e.to_str()).unwrap_or("png");
        let partial = self.output.with_extension(format!("partial.{extension}"));
        let written = if self.fits_ffmpeg() { self.write_with_ffmpeg(&partial, &rgb) } else { self.write_with_sips(&partial, rgb) };
        if written.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        written?;
        Ok(std::fs::rename(&partial, &self.output)?)
    }

    fn is_jpeg(&self) -> bool {
        has_extension(&self.output, &["jpg", "jpeg"])
    }

    fn fits_ffmpeg(&self) -> bool {
        self.size.0 * self.size.1 <= if self.is_jpeg() { MAX_FFMPEG_JPEG_PIXELS } else { MAX_FFMPEG_PIXELS }
    }

    fn write_with_ffmpeg(&self, partial: &Path, rgb: &[u8]) -> Result<()> {
        let (w, h) = self.size;
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y"]);
        let header = image_input(&mut command, self.frame, self.profile.as_deref());
        let resize = if self.frame == self.size { "null".to_owned() } else { format!("scale={w}:{h}:flags=lanczos") };
        if let Some(source) = self.alpha_source.as_ref().filter(|_| !self.is_jpeg()) {
            command.arg("-i").arg(source).args([
                "-filter_complex",
                &format!("[0:v]{resize},format=rgba[c];[1:v]format=rgba,alphaextract,scale={w}:{h}:flags=lanczos[a];[c][a]alphamerge"),
            ]);
        } else {
            command.args(["-vf", &resize]);
        }
        if self.is_jpeg() {
            command.args(["-q:v", "2"]);
        }
        let output = command
            .args(["-frames:v", "1", "-update", "1"])
            .arg(partial)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(&header)?;
                stdin.write_all(rgb)?;
                drop(stdin);
                child.wait_with_output()
            })
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        if !output.status.success() {
            return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
        }
        Ok(())
    }

    /// Through macOS's own encoders, for an image larger than ffmpeg takes: they read it from a TIFF.
    /// Both files are made in the temporary folder, as `sips` outlives this process when a task is
    /// cancelled and would leave its own beside the source.
    fn write_with_sips(&self, partial: &Path, rgb: Vec<u8>) -> Result<()> {
        let (w, h) = self.size;
        let alpha = match self.alpha_source.as_ref().filter(|_| !self.is_jpeg()) {
            Some(source) => read_alpha(source)?,
            None => None,
        };
        let format = [("jpeg", &["jpg", "jpeg"][..]), ("tiff", &["tif", "tiff"]), ("heic", &["heic", "heif"]), ("png", &["png"])]
            .into_iter()
            .find(|(_, extensions)| has_extension(&self.output, extensions))
            .map(|(format, _)| format)
            .ok_or_else(|| Error::Video(format!("a {w}x{h} image can only be saved as PNG, JPEG, TIFF or HEIC")))?;
        let [tiff, encoded] = ["tiff", "encoded"].map(|name| std::env::temp_dir().join(format!("relayvsr-{}.{name}", std::process::id())));
        let saved = (|| -> Result<()> {
            let mut file = std::io::BufWriter::new(std::fs::File::create(&tiff)?);
            file.write_all(&tiff_header(self.size, if alpha.is_some() { 4 } else { 3 }, self.profile.as_deref()))?;
            match &alpha {
                None => file.write_all(&rgb)?,
                Some(alpha) => {
                    for (y, row) in rgb.chunks_exact(w * 3).enumerate() {
                        let alpha = bilinear_row(alpha, w / self.scale, self.scale, y);
                        let pixels: Vec<u8> = row.chunks_exact(3).zip(alpha).flat_map(|(rgb, a)| [rgb[0], rgb[1], rgb[2], a]).collect();
                        file.write_all(&pixels)?;
                    }
                }
            }
            file.into_inner().map_err(|e| e.into_error())?;
            // sips holds the image in memory itself.
            drop(rgb);
            let mut command = Command::new("/usr/bin/sips");
            command.args(["-s", "format", format]);
            if format == "jpeg" {
                command.args(["-s", "formatOptions", "95"]);
            }
            let output = command.arg(&tiff).arg("--out").arg(&encoded).output()?;
            // It exits with 0 after some failures.
            if !output.status.success() || !encoded.exists() {
                return Err(Error::Video(format!("sips: {}", String::from_utf8_lossy(&output.stderr).trim())));
            }
            std::fs::copy(&encoded, partial)?;
            Ok(())
        })();
        for file in [tiff, encoded] {
            let _ = std::fs::remove_file(file);
        }
        saved
    }
}

fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| extensions.contains(&e.to_ascii_lowercase().as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes one 64x48 gray frame for each of `times`, in `color`, and returns the file.
    fn write_clip(name: &str, times: &[f64], color: Color) -> PathBuf {
        let path = std::env::temp_dir().join(format!("relayvsr-{}-{name}.mp4", std::process::id()));
        let source = VideoInfo { frame_rate: "20".into(), fps: 20.0, times: Some(times.to_vec()), color, ..VideoInfo::image(64, 48) };
        let mut writer = FrameWriter::create(&path, (64, 48), (64, 48), &source, 0, None, Encoder::X264).unwrap();
        for i in 0..times.len() {
            writer.write(vec![20 * i as u8; 64 * 48 * 3]).unwrap();
        }
        writer.finish().unwrap();
        path
    }

    fn bt709() -> Color {
        Color::of(&Value::Null, (1920, 1080))
    }

    #[test]
    fn frames_keep_their_times() {
        let times = [0.0, 0.033, 0.066, 0.3, 0.5, 0.51];
        let path = write_clip("times", &times, bt709());
        let written = probe(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        for (i, time) in times.iter().enumerate() {
            assert!((written.time_of(i) - time).abs() < 1e-4, "frame {i} at {}, not {time}", written.time_of(i));
        }
        assert_eq!(written.color, bt709());
    }

    #[test]
    fn a_turned_video_decodes_upright() {
        let flat = write_clip("flat", &[0.0, 0.05, 0.1], bt709());
        let turned = flat.with_extension("turned.mp4");
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-display_rotation", "90", "-i"])
            .arg(&flat)
            .args(["-c", "copy"])
            .arg(&turned)
            .status()
            .unwrap();
        assert!(status.success());
        let info = probe(&turned).unwrap();
        let frames = FrameReader::open(&turned, &info, Decoder::Software).unwrap().count();
        for path in [flat, turned] {
            std::fs::remove_file(path).unwrap();
        }
        assert_eq!((info.width, info.height, frames), (48, 64, 3));
    }

    /// Saves a 2x upscale of `image` as `extension` with `write`, and reads it back.
    fn save(image: &Image, name: &str, write: impl Fn(&ImageWriter, &Path, Vec<u8>) -> Result<()>) -> (Image, Option<Vec<u8>>) {
        let dir = std::env::temp_dir().join(format!("relayvsr-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("source.png");
        let (w, h) = (image.width, image.height);
        // Half the source is see-through when it has alpha.
        let alpha = if image.alpha { format!("format=rgba,geq=r=0:g=0:b=0:a='if(lt(X,{w}/2),0,255)'") } else { "null".into() };
        let made = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "lavfi", "-i", &format!("color=s={w}x{h}"), "-vf", &alpha, "-frames:v", "1"]).arg(&source).status();
        assert!(made.unwrap().success());
        let output = dir.join(name);
        write(&ImageWriter::create(&output, &source, image, 2, 2).unwrap(), &output, upscaled(image)).unwrap();
        let saved = (read_image(&output).unwrap(), read_alpha(&output).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
        saved
    }

    fn upscaled(image: &Image) -> Vec<u8> {
        (0..image.width * image.height * 12).map(|i| (i / 3 % 251) as u8).collect()
    }

    #[test]
    fn an_image_keeps_its_profile_and_alpha_through_either_encoder() {
        let p3 = std::fs::read("/System/Library/ColorSync/Profiles/Display P3.icc").unwrap();
        let with_ffmpeg = |writer: &ImageWriter, path: &Path, rgb: Vec<u8>| writer.write_with_ffmpeg(path, &rgb);
        let with_sips = |writer: &ImageWriter, path: &Path, rgb: Vec<u8>| writer.write_with_sips(path, rgb);
        for alpha in [false, true] {
            let image = Image { width: 64, height: 48, rgb: vec![], alpha, profile: Some(p3.clone()) };
            for name in ["p3.png", "p3.jpg"] {
                for (saved, see_through) in [save(&image, name, with_ffmpeg), save(&image, name, with_sips)] {
                    assert_eq!((saved.width, saved.height), (128, 96), "{name}");
                    assert_eq!(saved.profile.as_ref(), Some(&p3), "{name}");
                    let png = name.ends_with("png");
                    assert_eq!(see_through.is_some(), alpha && png, "{name}");
                    if let Some(plane) = see_through {
                        assert_eq!((plane[0], plane[127]), (0, 255));
                    } else if png {
                        assert_eq!(saved.rgb, upscaled(&image));
                    }
                }
            }
        }
    }

    #[test]
    fn halves_a_frame_twice_the_output_size() {
        // Black on the left and white on the right, so a crop or a wrong stride shows.
        let frame: Vec<u8> = (0..256 * 192).flat_map(|i| [if i % 256 < 128 { 0 } else { 255 }; 3]).collect();
        let edges = |image: &Image| (image.width, image.height, image.rgb[0], image.rgb[127 * 3]);
        let dir = std::env::temp_dir().join(format!("relayvsr-{}-halved", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let source = dir.join("source.png");
        let made = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "lavfi", "-i", "color=s=64x48,format=rgba,colorchannelmixer=aa=0.5", "-frames:v", "1"]).arg(&source).status();
        assert!(made.unwrap().success());
        for alpha in [false, true] {
            let image = Image { width: 64, height: 48, rgb: vec![], alpha, profile: None };
            let output = dir.join("halved.png");
            let mut writer = ImageWriter::create(&output, &source, &image, 4, 2).unwrap();
            writer.write(frame.clone()).unwrap();
            writer.finish().unwrap();
            assert_eq!(edges(&read_image(&output).unwrap()), (128, 96, 0, 255));
            assert_eq!(read_alpha(&output).unwrap().map(|plane| plane.len()), alpha.then_some(128 * 96));
        }

        let output = dir.join("halved.mp4");
        let mut writer = FrameWriter::create(&output, (256, 192), (128, 96), &VideoInfo { frame_rate: "20".into(), fps: 20.0, ..VideoInfo::image(64, 48) }, 0, None, Encoder::X264).unwrap();
        writer.write(frame).unwrap();
        writer.finish().unwrap();
        let info = probe(&output).unwrap();
        let rgb = FrameReader::open(&output, &info, Decoder::Software).unwrap().next().unwrap().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!((info.width, info.height), (128, 96));
        assert!(rgb[0] < 8 && rgb[127 * 3] > 247, "{} {}", rgb[0], rgb[127 * 3]);
    }

    #[test]
    fn shrinks_by_the_mean_of_each_block() {
        let rgb: Vec<u8> = (0..5 * 4).flat_map(|i| [(i % 5 * 10) as u8, (i / 5 * 10) as u8, 7]).collect();
        let (small, size) = shrink_by(&rgb, (5, 4), 2);
        assert_eq!((size, small), ((2, 2), vec![5, 5, 7, 25, 5, 7, 5, 25, 7, 25, 25, 7]));
    }

    #[test]
    fn refuses_an_image_no_file_holds_before_upscaling_it() {
        let image = |width, height| Image { width, height, rgb: vec![], alpha: false, profile: None };
        let create = |output: &str, image: &Image| ImageWriter::create(Path::new(output), Path::new("in.png"), image, 4, 4);
        assert!(create("out.png", &image(8064, 6048)).is_ok());
        assert!(create("out.jpg", &image(17_000, 100)).is_err());
        assert!(create("out.png", &image(17_000, 100)).is_ok());
        assert!(create("out.png", &image(12_000, 9000)).is_err());
    }

    #[test]
    fn untagged_video_is_what_macos_takes_it_for() {
        let matrix = |size| Color::of(&Value::Null, size).matrix;
        assert_eq!(matrix((704, 480)), "smpte170m");
        assert_eq!(matrix((720, 480)), "bt709");
        assert_eq!(matrix((360, 640)), "bt709");
        let hlg = serde_json::json!({"color_space": "bt2020nc", "color_transfer": "arib-std-b67", "color_primaries": "bt2020"});
        assert!(Color::of(&hlg, (1920, 1080)).is_hdr());
        assert!(!bt709().is_hdr());
    }

    #[test]
    fn tells_uneven_frames_from_rounded_times() {
        assert!(!varies(&[0.0, 0.033, 0.067, 0.1], 30.0));
        assert!(varies(&[0.0, 0.033, 0.067, 0.2], 30.0));
        assert!(varies(&[0.5, 0.533, 0.567, 0.6], 30.0), "the picture starts after the sound");
        assert!(!varies(&[], 30.0));
    }

    #[test]
    fn shrinks_the_shorter_side_in_either_orientation() {
        assert_eq!(shrink_to((1920, 1080), 720), (1280, 720));
        assert_eq!(shrink_to((1440, 1080), 540), (720, 540));
        assert_eq!(shrink_to((1000, 1001), 720), (720, 720));
        assert_eq!(shrink_to((1080, 1920), 720), (720, 1280));
        assert_eq!(shrink_to((720, 1280), 1080), (720, 1280));
        assert_eq!(shrink_to((1280, 720), 1080), (1280, 720));
    }
}
