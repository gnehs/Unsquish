import { signal } from "nsh";
import process from "process";
import fs from "fs/promises";
import { homedir } from "os";
import { t } from "nsh/i18n";
import { moveToTrash } from "nsh/desktop";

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

type ModelFile = { name: string; size: number; sha256: string };

export type Model = ReturnType<typeof createModel>;

/** One RelayVSR release, pinned to a revision so a new upload never changes its output. Its
 * files sit side by side in `weightsDir`, where `relayvsr` looks for them by name. */
function createModel(scale: 2 | 4, repository: string, revision: string, files: ModelFile[]) {
  const state = signal<WeightsState>({ kind: "checking" });
  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);
  const listeners: (() => void)[] = [];
  let curl: ReturnType<typeof process.spawn> | null = null;
  let running = false;
  let pausing = false;

  const ready = () => {
    state.set({ kind: "ready" });
    listeners.forEach((listener) => listener());
  };
  const fail = async (error: unknown) =>
    state.set({ kind: "failed", message: error instanceof Error ? error.message : String(error), done: await bytesOnDisk() });

  /** Bytes on disk: finished files and the partial one. */
  async function bytesOnDisk() {
    let sum = 0;
    for (const f of files) {
      const done = await size(`${weightsDir}/${f.name}`);
      sum += done === f.size ? done : await size(`${weightsDir}/${f.name}.partial`);
    }
    return sum;
  }

  /** Run curl into `partial`, resuming it, and report progress from its size until curl exits. */
  function fetchFile(name: string, partial: string) {
    const url = `https://huggingface.co/${repository}/resolve/${revision}/${name}`;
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
        if (!pausing) state.set({ kind: "downloading", done, bytesPerSecond: rate });
      }, 1000);
      curl.on("stderr", (line) => (error = line.trim() || error));
      curl.on("exit", async ({ code, signal }) => {
        clearInterval(tick);
        if (pausing) {
          state.set({ kind: "paused", done: await bytesOnDisk() });
          resolve();
        } else if (code === 0) {
          resolve();
        } else {
          reject(new Error(t("model.errors.download", { file: name, reason: error || (signal ? `stopped by ${signal}` : `curl exited with ${code}`) })));
        }
      });
    });
  }

  async function checksum(path: string, file: ModelFile) {
    state.set({ kind: "verifying", file: file.name });
    const sum = await process.run("shasum", ["-a", "256", path], { timeoutMs: 600_000 });
    if (sum.stdout.split(" ")[0] !== file.sha256) {
      await fs.unlink(path);
      throw new Error(t("model.errors.checksum", { file: file.name }));
    }
  }

  function pause() {
    if (!curl) return;
    pausing = true;
    curl.kill();
  }

  return {
    scale,
    repositoryUrl: `https://huggingface.co/${repository}`,
    files,
    totalBytes,
    state,

    /** Calls `listener` whenever the model becomes ready. */
    onReady(listener: () => void) {
      listeners.push(listener);
    },

    /** Check what is on disk at launch; downloading waits for the user. */
    async prepare() {
      try {
        for (const file of files) {
          if ((await size(`${weightsDir}/${file.name}`)) !== file.size) {
            state.set({ kind: "missing", done: await bytesOnDisk() });
            return;
          }
        }
      } catch (error) {
        state.set({ kind: "failed", message: t("model.errors.folder", { reason: error instanceof Error ? error.message : String(error) }), done: 0 });
        return;
      }
      ready();
    },

    /** Download what is missing, resuming partial files; does nothing once they are all there. */
    async download() {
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
        for (const file of files) {
          const target = `${weightsDir}/${file.name}`;
          if ((await size(target)) === file.size) continue;
          const partial = `${target}.partial`;
          if ((await size(partial)) < file.size) await fetchFile(file.name, partial);
          if (pausing) return;
          await checksum(partial, file);
          await fs.rename(partial, target);
        }
        ready();
      } catch (error) {
        await fail(error);
      } finally {
        running = false;
        curl = null;
      }
    },

    pause,

    /** Check the files on disk against their SHA-256 again; a mismatched file is deleted. */
    async verify() {
      if (running || state().kind !== "ready") return;
      running = true;
      try {
        for (const file of files) await checksum(`${weightsDir}/${file.name}`, file);
        state.set({ kind: "ready" });
      } catch (error) {
        await fail(error);
      } finally {
        running = false;
      }
    },

    /** Move the model, and any partial download, to the Trash. */
    async remove() {
      if (running) {
        pause();
        while (running) await new Promise((resolve) => setTimeout(resolve, 100));
      }
      for (const file of files) {
        for (const path of [`${weightsDir}/${file.name}`, `${weightsDir}/${file.name}.partial`]) {
          if (await fs.exists(path)) await moveToTrash(path).catch(() => fs.unlink(path));
        }
      }
      state.set({ kind: "missing", done: 0 });
    },
  };
}

async function size(path: string) {
  return (await fs.exists(path)) ? (await fs.stat(path)).size : 0;
}

/** Free bytes on the volume holding the weights, from `df`. */
export async function freeBytes() {
  const out = await process.run("df", ["-k", weightsDir]);
  const fields = out.stdout.trim().split("\n").pop()?.split(/\s+/) ?? [];
  return Number(fields[3]) * 1024;
}

/** The 4x model, which every task can use: x2 tasks halve its output. */
export const x4 = createModel(4, "kopper/RelayVSR", "751954dc8adf34aa1d636a39fc548b9089703c85", [
  { name: "flash.safetensors", size: 127_759_784, sha256: "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714" },
  { name: "wan.safetensors", size: 10_066_399_024, sha256: "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98" },
]);

/** The native 2x model, optional: x2 tasks run on it when it is there. */
export const x2 = createModel(2, "lightx2v/RelayVSR_X2", "bdaba6f33b6ec0b7f8a7d0c32c871e2539d1193b", [
  { name: "flash_x2.safetensors", size: 127_759_464, sha256: "b5bb0339acb5b52545911ea29a51b4c5b805776a779222b5a14591571f42e21c" },
  { name: "wan_x2.safetensors", size: 10_127_172_392, sha256: "12c0469ee5cdeb7adc180eb8704d074fa078f73332ee08827fc1ed932132cb4d" },
]);

export const models = [x4, x2];

/** The model a task of `scale` runs on, or null while neither it nor the 4x fallback is ready.
 * Mirrors how `relayvsr --scale 2` picks the native model when its files are there. */
export function modelFor(scale: number): Model | null {
  if (scale === 2 && x2.state().kind === "ready") return x2;
  return x4.state().kind === "ready" ? x4 : null;
}
