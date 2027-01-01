import { t } from "nsh/i18n";
import { inputSize, type Job } from "./queue";

export function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}

export function clock(at: number) {
  const d = new Date(at);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

export function fileName(path: string) {
  return path.split("/").pop() ?? path;
}

export function fps(secondsPerFrame: number) {
  const rate = secondsPerFrame > 0 ? 1 / secondsPerFrame : 0;
  return `${rate < 10 ? rate.toFixed(2) : rate.toFixed(1)} fps`;
}

export function gigabytes(bytes: number) {
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

export function dimensions({ width, height }: { width: number; height: number }) {
  return `${width}×${height}`;
}

/** The size a job's output comes out at. */
export function outputSize(job: Job) {
  const { width, height } = inputSize(job);
  return { width: width * job.options.scale, height: height * job.options.scale };
}

/** What the upscaled side of a comparison is called. */
export function modelName(job: Job) {
  return job.options.model === "relayvsr" ? "RelayVSR" : t(`add.model.${job.options.model}`);
}
