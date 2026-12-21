//! Video decoding and encoding through `ffmpeg` and `ffprobe` subprocesses, one raw RGB
//! frame at a time, so memory stays flat for videos of any length.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::JoinHandle;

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
    pub audio_codec: Option<String>,
    /// The size the file holds; frames decode at `width` by `height`, shrunk when it differs.
    pub source_size: (usize, usize),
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

    /// The ffmpeg filter that shrinks a decoded frame to `width` by `height`, if it needs one.
    fn scale_filter(&self) -> Vec<String> {
        if (self.width, self.height) == self.source_size {
            return vec![];
        }
        vec!["-vf".into(), format!("scale={}:{}:flags=lanczos", self.width, self.height)]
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
    let video = probe_entries(path, "v:0", "stream=width,height,avg_frame_rate")?;
    let [width, height, frame_rate] = &video[..] else {
        return Err(Error::Video(format!("{} has no video stream", path.display())));
    };
    let fps = match frame_rate.split_once('/') {
        Some((n, d)) => n.parse::<f64>().ok().zip(d.parse::<f64>().ok()).map(|(n, d)| n / d),
        None => frame_rate.parse().ok(),
    }
    .filter(|fps| fps.is_finite() && *fps > 0.0)
    .ok_or_else(|| Error::Video(format!("frame rate {frame_rate} is unusable")))?;
    let parse = |s: &String| s.parse().map_err(|_| Error::Video(format!("bad dimension {s}")));
    let audio_codec = probe_entries(path, "a:0", "stream=codec_name")?.into_iter().next();
    let counted = probe_entries(path, "v:0", "stream=nb_frames")?.first().and_then(|n| n.parse().ok());
    let estimated = || {
        let duration: f64 = probe_entries(path, "", "format=duration").ok()?.first()?.parse().ok()?;
        Some((duration * fps).round() as usize)
    };
    let (width, height) = (parse(width)?, parse(height)?);
    Ok(VideoInfo {
        width,
        height,
        source_size: (width, height),
        frame_rate: frame_rate.clone(),
        fps,
        frames: counted.filter(|&n| n > 0).or_else(estimated),
        audio_codec,
    })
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
            .args(["-v", "error", "-noautorotate"])
            .args(hwaccel)
            .arg("-i")
            .arg(path)
            .args(info.scale_filter())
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
            .args(["-v", "error", "-noautorotate", "-ss", &format!("{:.3}", frame / info.fps), "-i"])
            .arg(path)
            .args(info.scale_filter())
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
    /// Encoder arguments; VideoToolbox runs at constant quality 75 of 100, about 49 dB from the frames on 540p output against 51 dB for x264 at two thirds of the size.
    fn args(self) -> &'static [&'static str] {
        match self {
            Self::X264 => &["-c:v", "libx264", "-crf", "18", "-preset", "fast"],
            Self::H264VideoToolbox => &["-c:v", "h264_videotoolbox", "-q:v", "75"],
            Self::HevcVideoToolbox => &["-c:v", "hevc_videotoolbox", "-q:v", "75", "-tag:v", "hvc1"],
        }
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
    /// Frames of `size` (width, height).
    pub fn create(
        output: &Path,
        size: (usize, usize),
        frame_rate: &str,
        audio: Option<AudioSource>,
        encoder: Encoder,
    ) -> Result<Self> {
        let (width, height) = size;
        let partial = output.with_extension("partial.mp4");
        let mut command = Command::new("ffmpeg");
        command
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-s", &format!("{width}x{height}"), "-framerate", frame_rate, "-i", "-"]);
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
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(Error::Video("output size must be even".into()));
        }
        let mut child = command
            .args(encoder.args())
            .args(["-pix_fmt", "yuv420p"])
            .args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(&partial)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        let mut stdin: ChildStdin = child.stdin.take().unwrap();
        let (frames, receiver) = sync_channel::<Vec<u8>>(QUEUE);
        let thread = std::thread::spawn(move || receiver.iter().try_for_each(|frame| stdin.write_all(&frame)));
        Ok(Self {
            child,
            frames: Some(frames),
            thread: Some(thread),
            partial,
            output: output.to_owned(),
            frame_size: width * height * 3,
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
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// A still image decoded to RGB24, turned upright as its EXIF orientation says.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// Whether the source has an alpha channel, which [`ImageWriter`] carries over.
    pub alpha: bool,
}

impl Image {
    /// The image shrunk with Lanczos so its shorter side is no more than `short_side`, as
    /// [`VideoInfo::shrink_to`] shrinks a video's frames.
    pub fn shrink_to(self, short_side: usize) -> Result<Self> {
        let (width, height) = shrink_to((self.width, self.height), short_side);
        if (width, height) == (self.width, self.height) {
            return Ok(self);
        }
        let Self { width: source_width, height: source_height, rgb, alpha } = self;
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
        Ok(Self { width, height, rgb: output.stdout, alpha })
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
    Ok(Image { width, height, rgb, alpha })
}

/// Writes one upscaled frame as an image whose format follows the output's extension. As with
/// [`FrameWriter`], the file appears at its final path only once it is complete.
pub struct ImageWriter {
    output: PathBuf,
    size: (usize, usize),
    /// The source image, whose alpha channel is upscaled with Lanczos and put back.
    alpha_source: Option<PathBuf>,
    rgb: Option<Vec<u8>>,
}

impl ImageWriter {
    /// One frame of `size` (width, height).
    pub fn create(output: &Path, size: (usize, usize), alpha_source: Option<&Path>) -> Result<Self> {
        if !is_image(output) {
            return Err(Error::Video(format!("{} needs an image extension such as .png", output.display())));
        }
        Ok(Self { output: output.to_owned(), size, alpha_source: alpha_source.map(Path::to_owned), rgb: None })
    }

    pub fn write(&mut self, frame: Vec<u8>) -> Result<()> {
        if frame.len() != self.size.0 * self.size.1 * 3 || self.rgb.is_some() {
            return Err(Error::Video("an image takes one frame of the output size".into()));
        }
        self.rgb = Some(frame);
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        let rgb = self.rgb.ok_or_else(|| Error::Video("no frame to write".into()))?;
        let extension = self.output.extension().and_then(|e| e.to_str()).unwrap_or("png");
        let partial = self.output.with_extension(format!("partial.{extension}"));
        let (w, h) = self.size;
        let jpeg = matches!(extension.to_ascii_lowercase().as_str(), "jpg" | "jpeg");
        let mut command = Command::new("ffmpeg");
        command
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-s", &format!("{w}x{h}"), "-i", "-"]);
        if let Some(source) = self.alpha_source.as_ref().filter(|_| !jpeg) {
            command.arg("-i").arg(source).args([
                "-filter_complex",
                &format!("[0:v]format=rgba[c];[1:v]format=rgba,alphaextract,scale={w}:{h}:flags=lanczos[a];[c][a]alphamerge"),
            ]);
        }
        if jpeg {
            command.args(["-q:v", "2"]);
        }
        let output = command
            .args(["-frames:v", "1", "-update", "1"])
            .arg(&partial)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                child.stdin.take().unwrap().write_all(&rgb)?;
                child.wait_with_output()
            })
            .map_err(|e| Error::Video(format!("cannot run ffmpeg: {e}")))?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&partial);
            return Err(Error::Video(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
        }
        Ok(std::fs::rename(&partial, &self.output)?)
    }
}

#[cfg(test)]
mod tests {
    use super::shrink_to;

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
