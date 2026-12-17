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
    Ok(VideoInfo {
        width: parse(width)?,
        height: parse(height)?,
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

/// How the upscaled frames are written.
#[derive(Debug, Clone, Copy)]
pub struct Encoding {
    pub encoder: Encoder,
    /// Output size over input size: 4 keeps the model's output, 2 halves it with Lanczos.
    pub scale: usize,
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
    /// `width` and `height` are the frames' size, 4x the input.
    pub fn create(
        output: &Path,
        width: usize,
        height: usize,
        frame_rate: &str,
        audio: Option<AudioSource>,
        encoding: Encoding,
    ) -> Result<Self> {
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
        // 4:2:0 needs even dimensions, which a 4x upscale always has.
        if !width.is_multiple_of(4) || !height.is_multiple_of(4) {
            return Err(Error::Video("output size must be a 4x upscale".into()));
        }
        match encoding.scale {
            4 => {}
            2 => {
                command.args(["-vf", "scale=iw/2:ih/2:flags=lanczos"]);
            }
            scale => return Err(Error::Video(format!("scale must be 2 or 4, not {scale}"))),
        }
        let mut child = command
            .args(encoding.encoder.args())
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
