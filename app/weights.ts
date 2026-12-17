import { signal } from "nsh";
import process from "process";
import fs from "fs/promises";
import { homedir } from "os";
import { t } from "nsh/i18n";
import { moveToTrash } from "nsh/desktop";

/** The RelayVSR release the app runs, pinned so a new upload never changes its output. */
const REPOSITORY = "kopper/RelayVSR";
const REVISION = "751954dc8adf34aa1d636a39fc548b9089703c85";
export const REPOSITORY_URL = `https://huggingface.co/${REPOSITORY}`;
export const FILES = [
  { name: "flash.safetensors", size: 127_759_784, sha256: "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714" },
  { name: "wan.safetensors", size: 10_066_399_024, sha256: "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98" },
];
export const totalBytes = FILES.reduce((sum, f) => sum + f.size, 0);

/** In Application Support, as `process.dataDir` is on macOS. `nsh test` has no data directory
 * and a stand-in home, so `scripts/batch-test.sh` names the real one in UNSQUISH_WEIGHTS. */
export const weightsDir =
  process.env.UNSQUISH_WEIGHTS ?? `${process.dataDir ?? `${homedir()}/Library/Application Support/app.unsquish`}/weights`;

export type WeightsState =
  | { kind: "checking" }
  /** Not on disk, or partly: the user decides when to download. */
  | { kind: "missing"; done: number }
  | { kind: "downloading"; done: number; bytesPerSecond: number }
  | { kind: "verifying"; file: string }
  | { kind: "paused"; done: number }
  | { kind: "failed"; message: string; done: number }
  | { kind: "ready" };

export const weights = signal<WeightsState>({ kind: "checking" });

let curl: ReturnType<typeof process.spawn> | null = null;
let running = false;
let pausing = false;
const listeners: (() => void)[] = [];

/** Calls `listener` whenever the weights become ready. */
export function onReady(listener: () => void) {
  listeners.push(listener);
}

async function size(path: string) {
  return (await fs.exists(path)) ? (await fs.stat(path)).size : 0;
}

/** Bytes on disk: finished files and the partial one. */
async function bytesOnDisk() {
  let sum = 0;
  for (const f of FILES) {
    const done = await size(`${weightsDir}/${f.name}`);
    sum += done === f.size ? done : await size(`${weightsDir}/${f.name}.partial`);
  }
  return sum;
}

/** Free bytes on the volume holding the weights, from `df`. */
export async function freeBytes() {
  const out = await process.run("df", ["-k", weightsDir]);
  const fields = out.stdout.trim().split("\n").pop()?.split(/\s+/) ?? [];
  return Number(fields[3]) * 1024;
}

/** Download what is missing, resuming partial files; does nothing once they are all there. */
export async function download() {
  if (running) return;
  running = true;
  pausing = false;
  try {
    await fs.mkdir(weightsDir, { recursive: true });
    const needed = totalBytes - (await bytesOnDisk());
    const free = await freeBytes();
    if (needed > free) {
      const gb = (n: number) => (n / 1e9).toFixed(1);
      throw new Error(t("model.errors.space", { needed: gb(needed), free: gb(free) }));
    }
    for (const file of FILES) {
      const target = `${weightsDir}/${file.name}`;
      if ((await size(target)) === file.size) continue;
      const partial = `${target}.partial`;
      if ((await size(partial)) < file.size) await fetchFile(file.name, partial);
      if (pausing) return;
      weights.set({ kind: "verifying", file: file.name });
      const sum = await process.run("shasum", ["-a", "256", partial], { timeoutMs: 600_000 });
      if (sum.stdout.split(" ")[0] !== file.sha256) {
        await fs.unlink(partial);
        throw new Error(t("model.errors.checksum", { file: file.name }));
      }
      await fs.rename(partial, target);
    }
    weights.set({ kind: "ready" });
    listeners.forEach((listener) => listener());
  } catch (error) {
    weights.set({ kind: "failed", message: error instanceof Error ? error.message : String(error), done: await bytesOnDisk() });
  } finally {
    running = false;
    curl = null;
  }
}

/** Run curl into `partial`, resuming it, and report progress from its size until curl exits. */
function fetchFile(name: string, partial: string) {
  const url = `https://huggingface.co/${REPOSITORY}/resolve/${REVISION}/${name}`;
  return new Promise<void>((resolve, reject) => {
    let error = "";
    curl = process.spawn("curl", ["-fsSL", "--retry", "10", "--retry-delay", "3", "-C", "-", "-o", partial, url], { lines: true });
    let last = { at: Date.now(), bytes: -1 };
    let rate = 0;
    const tick = setInterval(async () => {
      const done = await bytesOnDisk();
      const now = Date.now();
      if (last.bytes >= 0) {
        const sample = ((done - last.bytes) * 1000) / Math.max(1, now - last.at);
        rate = rate ? rate * 0.8 + sample * 0.2 : sample;
      }
      last = { at: now, bytes: done };
      if (!pausing) weights.set({ kind: "downloading", done, bytesPerSecond: rate });
    }, 1000);
    curl.on("stderr", (line) => (error = line.trim() || error));
    curl.on("exit", async ({ code, signal }) => {
      clearInterval(tick);
      if (pausing) {
        weights.set({ kind: "paused", done: await bytesOnDisk() });
        resolve();
      } else if (code === 0) {
        resolve();
      } else {
        reject(new Error(t("model.errors.download", { file: name, reason: error || (signal ? `stopped by ${signal}` : `curl exited with ${code}`) })));
      }
    });
  });
}

export function pause() {
  if (!curl) return;
  pausing = true;
  curl.kill();
}

/** Check what is on disk at launch; downloading waits for the user. */
export async function prepare() {
  try {
    for (const file of FILES) {
      if ((await size(`${weightsDir}/${file.name}`)) !== file.size) {
        weights.set({ kind: "missing", done: await bytesOnDisk() });
        return;
      }
    }
  } catch (error) {
    weights.set({ kind: "failed", message: t("model.errors.folder", { reason: error instanceof Error ? error.message : String(error) }), done: 0 });
    return;
  }
  weights.set({ kind: "ready" });
  listeners.forEach((listener) => listener());
}

/** Check the files on disk against their SHA-256 again; a mismatched file is deleted. */
export async function verify() {
  if (running || weights().kind !== "ready") return;
  running = true;
  try {
    for (const file of FILES) {
      weights.set({ kind: "verifying", file: file.name });
      const path = `${weightsDir}/${file.name}`;
      const sum = await process.run("shasum", ["-a", "256", path], { timeoutMs: 600_000 });
      if (sum.stdout.split(" ")[0] !== file.sha256) {
        await fs.unlink(path);
        throw new Error(t("model.errors.checksum", { file: file.name }));
      }
    }
    weights.set({ kind: "ready" });
  } catch (error) {
    weights.set({ kind: "failed", message: error instanceof Error ? error.message : String(error), done: await bytesOnDisk() });
  } finally {
    running = false;
  }
}

/** Move the model, and any partial download, to the Trash. */
export async function removeModel() {
  if (running) {
    pause();
    while (running) await new Promise((resolve) => setTimeout(resolve, 100));
  }
  for (const file of FILES) {
    for (const path of [`${weightsDir}/${file.name}`, `${weightsDir}/${file.name}.partial`]) {
      if (await fs.exists(path)) await moveToTrash(path).catch(() => fs.unlink(path));
    }
  }
  weights.set({ kind: "missing", done: 0 });
}
