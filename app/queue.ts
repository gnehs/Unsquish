import { signal, computed } from "nsh";
import { Application } from "nsh/desktop";
import process from "process";
import fs from "fs/promises";
import { t } from "nsh/i18n";
import { weightsDir, models, modelOf } from "./weights";
import { command } from "./tools";

export type Scale = 2 | 4;
/** What upscales: RelayVSR, or one of macOS's own two scalers. macOS downloads the balanced one's
 * model itself, the first time a task runs on it. */
export type ModelKind = "relayvsr" | "balanced" | "fast";
export type Encoder = "hevc-videotoolbox" | "h264-videotoolbox" | "x264";
export type Decoder = "videotoolbox" | "software";

export interface Options {
  model: ModelKind;
  scale: Scale;
  encoder: Encoder;
  decoder: Decoder;
  /** The shorter side a larger input is shrunk to first, as `relayvsr --shrink-to`: 720 for 720p;
   * `null` upscales it as it is. */
  shrinkTo: number | null;
}

export interface Size {
  width: number;
  height: number;
}

/** `size` with its shorter side shrunk to `side` when longer, as `relayvsr --shrink-to` does. */
export function shrink({ width, height }: Size, side: number | null): Size {
  const short = Math.min(width, height);
  if (!side || short <= side) return { width, height };
  const long = Math.max(2, Math.round((Math.max(width, height) * side) / short / 2) * 2);
  return width < height ? { width: side, height: long } : { width: long, height: side };
}

/** The size the models upscale. */
export function inputSize(job: Job): Size {
  return shrink(job.info, job.options.shrinkTo);
}

export const VIDEO_EXTENSIONS = ["mp4", "mov", "m4v", "mkv", "webm", "avi"];
/** As `relayvsr` reads them: an image is upscaled as one keyframe. */
export const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "heic", "heif", "webp", "avif", "bmp", "tif", "tiff"];

function extension(path: string) {
  return path.split(".").pop()?.toLowerCase() ?? "";
}

export function isImage(path: string) {
  return IMAGE_EXTENSIONS.includes(extension(path));
}

export function isVideo(path: string) {
  return VIDEO_EXTENSIONS.includes(extension(path));
}

/** What ffprobe says about an input, read when the task is added. An image has one frame. */
export interface VideoInfo {
  width: number;
  height: number;
  frames: number;
  fps: number;
  image: boolean;
}

export type JobState =
  | { kind: "queued" }
  /** The process started and is loading the models, or upscaling an image: `tiles` counts an
   * image cut in more than one tile, `at` when the last one finished; `downloaded` is the
   * percentage of its model macOS has downloaded so far. */
  | { kind: "loading"; startedAt: number; tiles?: Tiles; downloaded?: number }
  | { kind: "running"; startedAt: number; done: number; total: number; secondsPerFrame: number; eta: number; etaAt: number }
  /** `viewable` unless the input or the output is a larger file than an `Image` shows. */
  | { kind: "done"; elapsed: number; frames: number; viewable: boolean }
  | { kind: "failed"; message: string }
  | { kind: "cancelled" };

export interface Tiles {
  done: number;
  total: number;
  at: number;
}

export interface Preview {
  input: string;
  output: string;
  frame: number;
}

export interface Job {
  id: string;
  input: string;
  output: string;
  info: VideoInfo;
  options: Options;
  state: JobState;
  preview: Preview | null;
  /** A small still from the input, for the queue's rows. */
  thumbnail: string | null;
  /** The same still, tiny and blurred: the colors behind the frame. */
  ambient: string | null;
  /** Set when `relayvsr` warns that an image needs more memory than this Mac holds comfortably. */
  warning: string | null;
}

/** nsh shows nothing for an image file over 64 MiB. */
const LARGEST_IMAGE = 64 * 1024 * 1024;

const previewRoot = `${process.cacheDir}/previews`;

type Rates = Record<ModelKind, Record<Scale, number>>;

/** Seconds per output frame per input megapixel on each model, from the 540p demo: 1.17 s
 * per frame at 960x544 on the 4x model, 0.29 s on the native 2x one, 0.12 s at
 * either scale on the balanced one, 0.03 and 0.008 s on the fast one. */
const defaultRates: Rates = { relayvsr: { 4: 1.1, 2: 0.25 }, balanced: { 4: 0.24, 2: 0.24 }, fast: { 4: 0.06, 2: 0.016 } };
/** Seconds to start the process and load the models. */
const startupSeconds: Record<ModelKind, number> = { relayvsr: 12, balanced: 2, fast: 1 };

export const jobs = signal<Job[]>([]);
/** Seconds per frame per input megapixel on each model, learned from the jobs run so far. */
const rates = signal(defaultRates);
/** Ticks every second, so countdowns move between progress events. */
export const now = signal(Date.now());
setInterval(() => now.set(Date.now()), 1000);

let child: ReturnType<typeof process.spawn> | null = null;

/** Where `relayvsr` writes `output` until it is complete. */
function partialPath(output: string) {
  return output.replace(/\.(\w+)$/, ".partial.$1");
}

// Quitting mid-job stops the upscaler and its ffmpeg, and drops the half-written output.
Application.on("quit", async () => {
  const job = active();
  child?.kill();
  if (job) await fs.unlink(partialPath(job.output)).catch(() => {});
});
let nextId = 1;

function update(id: string, change: (job: Job) => Partial<Job>) {
  jobs.update((list) => list.map((job) => (job.id === id ? { ...job, ...change(job) } : job)));
}

function megapixels(job: Job) {
  const { width, height } = inputSize(job);
  return (width * height) / 1e6;
}

/** Seconds per input megapixel for one image on each model, from 1920x1080 and 2560x1440 runs. */
const imageRates: Rates = { relayvsr: { 4: 8.5, 2: 2 }, balanced: defaultRates.balanced, fast: defaultRates.fast };

/** Seconds a job's frames take on the model it will run on. */
function frameSeconds(job: Job) {
  const { model, scale } = job.options;
  return (job.info.image ? imageRates[model][scale] : job.info.frames * rates()[model][scale]) * megapixels(job);
}

/** Seconds per tile so far, counting the model's loading in the first. */
function tileSeconds(startedAt: number, tiles: Tiles) {
  return (tiles.at - startedAt) / 1000 / tiles.done;
}

/** How far along a job is, 0 to 100. An image reports nothing until it is done, so its
 * progress is the time spent against the estimate; one cut in tiles moves a tile at a time,
 * and through each tile at the rate of the ones before it. */
export function progress(job: Job, at: number) {
  const s = job.state;
  if (s.kind === "done") return 100;
  if (s.kind === "running") return (100 * s.done) / Math.max(1, s.total);
  if (s.kind === "loading" && job.info.image) {
    const tiles = s.tiles ?? { done: 0, total: 1, at: s.startedAt };
    if (tiles.done === 0) {
      const elapsed = (at - s.startedAt) / 1000;
      return Math.min(95 / tiles.total, (100 * elapsed) / (elapsed + remaining(job, at)));
    }
    const through = Math.min(0.95, (at - tiles.at) / 1000 / tileSeconds(s.startedAt, tiles));
    return (100 * (tiles.done + through)) / tiles.total;
  }
  return 0;
}

/** Seconds left for a job: the process's own estimate while it runs, otherwise the learned rate. */
export function remaining(job: Job, at: number): number {
  const s = job.state;
  const startup = startupSeconds[job.options.model];
  switch (s.kind) {
    case "queued":
      return startup + frameSeconds(job);
    case "loading":
      if (!job.info.image) return Math.max(0, startup - (at - s.startedAt) / 1000) + frameSeconds(job);
      if (s.tiles && s.tiles.done > 0) {
        const left = (s.tiles.total - s.tiles.done) * tileSeconds(s.startedAt, s.tiles);
        return Math.max(0, left - (at - s.tiles.at) / 1000);
      }
      return Math.max(0, startup + frameSeconds(job) - (at - s.startedAt) / 1000);
    case "running":
      return Math.max(0, s.eta - (at - s.etaAt) / 1000);
    default:
      return 0;
  }
}

/** Seconds until every queued and running job is done. */
export const queueRemaining = computed(() => {
  const at = now();
  return jobs().reduce((sum, job) => sum + remaining(job, at), 0);
});

export const active = computed(() => jobs().find((job) => job.state.kind === "loading" || job.state.kind === "running") ?? null);

function stem(path: string) {
  const name = path.split("/").pop()!;
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(0, dot) : name;
}

function dirname(path: string) {
  return path.slice(0, path.lastIndexOf("/"));
}

/** Beside the input: an MP4 for a video; for an image a JPEG if it was one, otherwise a PNG,
 * which keeps transparency and is a format ffmpeg can write for HEIC and the rest. */
function outputPath(input: string, options: Options) {
  // Named apart, so another mode's run never replaces RelayVSR's result.
  const type = !isImage(input) ? "mp4" : ["jpg", "jpeg"].includes(extension(input)) ? "jpg" : "png";
  const path = (name: string) => `${dirname(input)}/${name}.x${options.scale}${options.model === "relayvsr" ? "" : `.${options.model}`}.${type}`;
  // photo.heic and photo.png would both write photo.x4.png: keep the source's extension in the name.
  const taken = jobs().some((j) => j.input !== input && j.output === path(stem(input)));
  return path(taken ? `${stem(input)}.${extension(input)}` : stem(input));
}

/** An image's size as decoded, which turns it upright by its EXIF orientation; ffprobe reports
 * the stored size. A complex filter also takes a HEIC stored in tiles, as iPhones write them, which
 * `-vf` refuses. */
async function probeImage(path: string): Promise<VideoInfo> {
  const out = await process.run(await command("ffmpeg"), ["-hide_banner", "-nostats", "-i", path, "-filter_complex", "showinfo", "-frames:v", "1", "-f", "null", "-"]);
  const size = out.stderr.match(/ s:(\d+)x(\d+)/);
  if (out.code !== 0 || !size) throw new Error(out.stderr.trim() || "not an image");
  return { width: Number(size[1]), height: Number(size[2]), frames: 1, fps: 0, image: true };
}

async function probe(path: string): Promise<VideoInfo> {
  if (isImage(path)) return probeImage(path);
  const out = await process.run(await command("ffprobe"), [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=width,height,nb_frames,avg_frame_rate:stream_side_data=rotation:format=duration",
    "-of", "json", path,
  ]);
  if (out.code !== 0) throw new Error(out.stderr.trim() || "ffprobe failed");
  const json = JSON.parse(out.stdout);
  const stream = json.streams?.[0];
  if (!stream) throw new Error("no video stream");
  const [num, den] = String(stream.avg_frame_rate).split("/").map(Number);
  const fps = den ? num / den : num;
  const counted = Number(stream.nb_frames);
  const frames = counted > 0 ? counted : Math.round(Number(json.format?.duration ?? 0) * fps);
  // A phone stores an upright video on its side, with the turn that puts it right.
  const rotation = Number(stream.side_data_list?.find((data: any) => data.rotation !== undefined)?.rotation ?? 0);
  const [width, height] = Math.abs(rotation) % 180 === 90 ? [stream.height, stream.width] : [stream.width, stream.height];
  return { width, height, frames, fps, image: false };
}

/** Add videos and images to the queue; returns the paths that could not be read. */
export type Probed = { input: string; info: VideoInfo };

/** Reads each of `paths`, so a question can be asked about them before they are added. */
export async function probeAll(paths: string[]): Promise<{ probed: Probed[]; failed: string[] }> {
  const probed: Probed[] = [];
  const failed: string[] = [];
  for (const input of paths) {
    try {
      probed.push({ input, info: await probe(input) });
    } catch {
      failed.push(input);
    }
  }
  return { probed, failed };
}

/** A file to queue, and how to upscale it. */
export type Task = Probed & { options: Options };

export function add(tasks: Task[]) {
  for (const { input, info, options } of tasks) {
    const job: Job = { id: String(nextId++), input, output: outputPath(input, options), info, options, state: { kind: "queued" }, preview: null, thumbnail: null, ambient: null, warning: null };
    jobs.update((list) => [...list, job]);
    thumbnail(job);
  }
  pump();
}

/** A still from 30% into a video, or the image itself, so the row shows what it is before it runs. */
async function thumbnail(job: Job) {
  const dir = `${previewRoot}/${job.id}`;
  const path = `${dir}/thumb.jpg`;
  const ambient = `${dir}/ambient.jpg`;
  const seek = job.info.image ? [] : ["-ss", ((job.info.frames / Math.max(1, job.info.fps)) * 0.3).toFixed(2)];
  await fs.mkdir(dir, { recursive: true });
  const result = await process
    .run(await command("ffmpeg"), ["-v", "error", "-y", ...seek, "-i", job.input, "-filter_complex", "scale=480:-2,split[still][soft];[soft]scale=48:-2,gblur=sigma=5,eq=saturation=1.8,scale=480:-2:flags=bicubic[ambient]", "-map", "[still]", "-frames:v", "1", "-q:v", "3", path, "-map", "[ambient]", "-frames:v", "1", "-q:v", "3", ambient])
    .catch(() => null);
  if (result?.code === 0) update(job.id, () => ({ thumbnail: path, ambient }));
}

export async function remove(id: string) {
  const job = jobs().find((j) => j.id === id);
  if (!job) return;
  if (job.state.kind === "loading" || job.state.kind === "running") return cancel(id);
  jobs.update((list) => list.filter((j) => j.id !== id));
  await clearPreviews(id);
}

export function retry(id: string) {
  update(id, () => ({ state: { kind: "queued" }, preview: null, warning: null }));
  pump();
}

export function cancel(id: string) {
  const job = jobs().find((j) => j.id === id);
  if (!job) return;
  if (job.state.kind === "queued") {
    update(id, () => ({ state: { kind: "cancelled" } }));
  } else if (child && active()?.id === id) {
    cancelled.add(id);
    child.kill();
  }
}

export function clearFinished() {
  const gone = jobs().filter((j) => j.state.kind === "done" || j.state.kind === "failed" || j.state.kind === "cancelled");
  jobs.update((list) => list.filter((j) => !gone.includes(j)));
  for (const job of gone) clearPreviews(job.id);
}

const cancelled = new Set<string>();

async function clearPreviews(id: string, keepStills = false) {
  const dir = `${previewRoot}/${id}`;
  if (!(await fs.exists(dir))) return;
  for (const name of await fs.readdir(dir)) {
    if (keepStills && ["thumb.jpg", "ambient.jpg"].includes(name)) continue;
    await fs.unlink(`${dir}/${name}`).catch(() => {});
  }
}

models.forEach((model) => model.onReady(pump));

/** Whether what `options` upscale with is on this Mac. */
export function modelReady({ model, scale }: Options) {
  return model !== "relayvsr" || modelOf(scale).state().kind === "ready";
}

/** Start the next queued job whose model is there, when nothing runs. */
function pump() {
  if (child) return;
  const job = jobs().find((j) => j.state.kind === "queued" && modelReady(j.options));
  if (job) start(job);
}

async function start(job: Job) {
  const previews = `${previewRoot}/${job.id}`;
  await fs.mkdir(previews, { recursive: true });
  await clearPreviews(job.id, true);
  const startedAt = Date.now();
  update(job.id, () => ({ state: { kind: "loading", startedAt } }));
  let failure = "";
  let lastStderr = "";
  const args = [
    job.input, job.output,
    "--scale", String(job.options.scale),
    "--model", job.options.model,
    "--encoder", job.options.encoder,
    "--decoder", job.options.decoder,
    "--progress", "json",
    "--preview-dir", previews,
    "--weights", weightsDir,
    ...(job.options.shrinkTo ? ["--shrink-to", String(job.options.shrinkTo)] : []),
  ];
  try {
    child = process.spawn(await command("relayvsr"), args, { lines: true });
  } catch (error) {
    update(job.id, () => ({ state: { kind: "failed", message: String(error) } }));
    child = null;
    return pump();
  }
  child.on("stdout", (line) => {
    let event: any;
    try {
      event = JSON.parse(line);
    } catch {
      return;
    }
    switch (event.event) {
      case "start":
        if (event.tiles && event.tiles.cols * event.tiles.rows > 1) {
          const tiles = { done: 0, total: event.tiles.cols * event.tiles.rows, at: Date.now() };
          update(job.id, () => ({ state: { kind: "loading", startedAt, tiles } }));
        }
        break;
      case "model_download":
        update(job.id, () => ({ state: { kind: "loading", startedAt, downloaded: event.percent } }));
        break;
      case "tile":
        update(job.id, () => ({ state: { kind: "loading", startedAt, tiles: { done: event.done, total: event.total, at: Date.now() } } }));
        break;
      case "progress": {
        const total = event.total ?? job.info.frames;
        const learned = event.seconds_per_frame / megapixels(job);
        // The first window includes Wan's warm-up; learn once the rate has settled.
        if (event.done >= 32 && !job.info.image) {
          const { model, scale } = job.options;
          rates.update((r) => ({ ...r, [model]: { ...r[model], [scale]: learned } }));
        }
        update(job.id, () => ({
          state: {
            kind: "running", startedAt, done: event.done, total,
            secondsPerFrame: event.seconds_per_frame,
            eta: event.eta ?? (total - event.done) * event.seconds_per_frame, etaAt: Date.now(),
          },
        }));
        break;
      }
      case "preview":
        update(job.id, () => ({ preview: { input: event.input, output: event.output, frame: event.frame } }));
        break;
      case "done":
        update(job.id, () => ({
          state: { kind: "done", elapsed: event.elapsed, frames: event.frames, viewable: Math.max(event.input_bytes, event.output_bytes) <= LARGEST_IMAGE },
        }));
        break;
      case "warning":
        if (event.code === "memory_tight") {
          const warning = t("job.memoryTight", { needed: String(event.needed_gb), installed: String(event.installed_gb) });
          update(job.id, () => ({ warning }));
        }
        break;
      case "error":
        failure =
          event.code === "image_too_large"
            ? t("job.imageTooLarge", { needed: String(event.needed_gb), installed: String(event.installed_gb), fits: String(event.fits_megapixels) })
            : event.message;
        break;
    }
  });
  child.on("stderr", (line) => {
    if (line.trim()) lastStderr = line.trim();
  });
  child.on("exit", async ({ code, signal }) => {
    child = null;
    const current = jobs().find((j) => j.id === job.id);
    if (cancelled.delete(job.id)) {
      update(job.id, () => ({ state: { kind: "cancelled" } }));
      await fs.unlink(partialPath(job.output)).catch(() => {});
    } else if (current && current.state.kind !== "done") {
      const message = failure || lastStderr || (signal ? `stopped by ${signal}` : `exited with code ${code}`);
      update(job.id, () => ({ state: { kind: "failed", message } }));
    }
    pump();
  });
}
