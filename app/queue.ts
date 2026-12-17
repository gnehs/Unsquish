import { signal, computed } from "nsh";
import { Application } from "nsh/desktop";
import process from "process";
import fs from "fs/promises";
import { weightsDir, models, modelFor, x4 } from "./weights";

export type Scale = 2 | 4;
export type Encoder = "hevc-videotoolbox" | "h264-videotoolbox" | "x264";
export type Decoder = "videotoolbox" | "software";

export interface Options {
  scale: Scale;
  encoder: Encoder;
  decoder: Decoder;
}

/** What ffprobe says about an input, read when the task is added. */
export interface VideoInfo {
  width: number;
  height: number;
  frames: number;
  fps: number;
}

export type JobState =
  | { kind: "queued" }
  /** The process started and is loading the models. */
  | { kind: "loading"; startedAt: number }
  | { kind: "running"; startedAt: number; done: number; total: number; secondsPerFrame: number; eta: number; etaAt: number }
  | { kind: "done"; elapsed: number; frames: number }
  | { kind: "failed"; message: string }
  | { kind: "cancelled" };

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
}

/** Found on PATH: `cargo install --path crates/relayvsr` puts it there. */
const binary = "relayvsr";
const previewRoot = `${process.cacheDir}/previews`;

/** Seconds per output frame per input megapixel on each model, from the 540p demo: 1.17 s
 * per frame at 960x544 on the 4x model, 0.29 s on the native 2x one. */
const defaultRates: Record<number, number> = { 4: 2.24, 2: 0.56 };
/** Seconds to start the process and load both models. */
const startupSeconds = 12;

export const jobs = signal<Job[]>([]);
/** Seconds per frame per input megapixel on each model, learned from the jobs run so far. */
const rates = signal(defaultRates);
/** Ticks every second, so countdowns move between progress events. */
export const now = signal(Date.now());
setInterval(() => now.set(Date.now()), 1000);

let child: ReturnType<typeof process.spawn> | null = null;

// Quitting mid-job stops the upscaler and its ffmpeg, and drops the half-written output.
Application.on("quit", async () => {
  const job = active();
  child?.kill();
  if (job) await fs.unlink(job.output.replace(/\.mp4$/, ".partial.mp4")).catch(() => {});
});
let nextId = 1;

function update(id: string, change: (job: Job) => Partial<Job>) {
  jobs.update((list) => list.map((job) => (job.id === id ? { ...job, ...change(job) } : job)));
}

export function setOptions(id: string, options: Partial<Options>) {
  update(id, (job) => ({ options: { ...job.options, ...options }, output: outputPath(job.input, { ...job.options, ...options }) }));
}

function megapixels(info: VideoInfo) {
  return (info.width * info.height) / 1e6;
}

/** Seconds a job's frames take on the model it will run on. */
function frameSeconds(job: Job) {
  return job.info.frames * rates()[(modelFor(job.options.scale) ?? x4).scale] * megapixels(job.info);
}

/** Seconds left for a job: the process's own estimate while it runs, otherwise the learned rate. */
export function remaining(job: Job, at: number): number {
  const s = job.state;
  switch (s.kind) {
    case "queued":
      return startupSeconds + frameSeconds(job);
    case "loading":
      return Math.max(0, startupSeconds - (at - s.startedAt) / 1000) + frameSeconds(job);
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

function outputPath(input: string, options: Options) {
  return `${dirname(input)}/${stem(input)}.x${options.scale}.mp4`;
}

async function probe(path: string): Promise<VideoInfo> {
  const out = await process.run("ffprobe", [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=width,height,nb_frames,r_frame_rate:format=duration",
    "-of", "json", path,
  ]);
  if (out.code !== 0) throw new Error(out.stderr.trim() || "ffprobe failed");
  const json = JSON.parse(out.stdout);
  const stream = json.streams?.[0];
  if (!stream) throw new Error("no video stream");
  const [num, den] = String(stream.r_frame_rate).split("/").map(Number);
  const fps = den ? num / den : num;
  const counted = Number(stream.nb_frames);
  const frames = counted > 0 ? counted : Math.round(Number(json.format?.duration ?? 0) * fps);
  return { width: stream.width, height: stream.height, frames, fps };
}

/** Add videos to the queue; returns the paths that could not be read. */
export async function add(paths: string[], options: Options): Promise<string[]> {
  const failed: string[] = [];
  for (const input of paths) {
    try {
      const info = await probe(input);
      const job: Job = { id: String(nextId++), input, output: outputPath(input, options), info, options, state: { kind: "queued" }, preview: null, thumbnail: null };
      jobs.update((list) => [...list, job]);
      thumbnail(job);
    } catch {
      failed.push(input);
    }
  }
  pump();
  return failed;
}

/** A still from 30% into the input, so the row shows what the video is before it runs. */
async function thumbnail(job: Job) {
  const dir = `${previewRoot}/${job.id}`;
  const path = `${dir}/thumb.jpg`;
  const at = (job.info.frames / Math.max(1, job.info.fps)) * 0.3;
  await fs.mkdir(dir, { recursive: true });
  const result = await process
    .run("ffmpeg", ["-v", "error", "-y", "-ss", at.toFixed(2), "-i", job.input, "-frames:v", "1", "-vf", "scale=240:-2", "-q:v", "3", path])
    .catch(() => null);
  if (result?.code === 0) update(job.id, () => ({ thumbnail: path }));
}

export async function remove(id: string) {
  const job = jobs().find((j) => j.id === id);
  if (!job) return;
  if (job.state.kind === "loading" || job.state.kind === "running") return cancel(id);
  jobs.update((list) => list.filter((j) => j.id !== id));
  await clearPreviews(id);
}

export function retry(id: string) {
  update(id, () => ({ state: { kind: "queued" }, preview: null }));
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

async function clearPreviews(id: string, keepThumbnail = false) {
  const dir = `${previewRoot}/${id}`;
  if (!(await fs.exists(dir))) return;
  for (const name of await fs.readdir(dir)) {
    if (keepThumbnail && name === "thumb.jpg") continue;
    await fs.unlink(`${dir}/${name}`).catch(() => {});
  }
}

models.forEach((model) => model.onReady(pump));

/** Start the next queued job whose model is there, when nothing runs. */
function pump() {
  if (child) return;
  const job = jobs().find((j) => j.state.kind === "queued" && modelFor(j.options.scale));
  if (job) start(job);
}

async function start(job: Job) {
  const previews = `${previewRoot}/${job.id}`;
  await fs.mkdir(previews, { recursive: true });
  await clearPreviews(job.id, true);
  const startedAt = Date.now();
  update(job.id, () => ({ state: { kind: "loading", startedAt } }));
  let failure = "";
  let modelScale: number = modelFor(job.options.scale)?.scale ?? 4;
  const args = [
    job.input, job.output,
    "--scale", String(job.options.scale),
    "--encoder", job.options.encoder,
    "--decoder", job.options.decoder,
    "--progress", "json",
    "--preview-dir", previews,
    "--weights", weightsDir,
  ];
  try {
    child = process.spawn(binary, args, { lines: true });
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
        modelScale = event.model_scale ?? modelScale;
        break;
      case "progress": {
        const total = event.total ?? job.info.frames;
        const learned = event.seconds_per_frame / megapixels(job.info);
        // The first window includes Wan's warm-up; learn once the rate has settled.
        if (event.done >= 32) rates.update((r) => ({ ...r, [modelScale]: learned }));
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
        update(job.id, () => ({ state: { kind: "done", elapsed: event.elapsed, frames: event.frames } }));
        break;
      case "error":
        failure = event.message;
        break;
    }
  });
  child.on("stderr", (line) => {
    if (line.trim()) failure = line.trim();
  });
  child.on("exit", async ({ code, signal }) => {
    child = null;
    const current = jobs().find((j) => j.id === job.id);
    if (cancelled.delete(job.id)) {
      update(job.id, () => ({ state: { kind: "cancelled" } }));
      await fs.unlink(job.output.replace(/\.mp4$/, ".partial.mp4")).catch(() => {});
    } else if (current && current.state.kind !== "done") {
      const message = failure || (signal ? `stopped by ${signal}` : `exited with code ${code}`);
      update(job.id, () => ({ state: { kind: "failed", message } }));
    }
    pump();
  });
}
