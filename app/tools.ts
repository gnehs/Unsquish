import process from "process";

/**
 * Where each command the app runs may be, first match wins. A packaged app started from Finder
 * gets `PATH=/usr/bin:/bin:/usr/sbin:/sbin`, without Homebrew, so the bare name (what `nsh run`
 * finds on the shell's PATH) is followed by Homebrew's folders and, for `relayvsr`, the copy
 * inside the app. `nsh.json` grants each of these paths.
 */
const candidates = {
  ffmpeg: ["ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"],
  ffprobe: ["ffprobe", "/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"],
  relayvsr: ["relayvsr", "/Applications/Unsquish.app/Contents/MacOS/relayvsr"],
};

export type Tool = keyof typeof candidates;

const found = new Map<Tool, Promise<string | null>>();

/** The command to run for `tool`, or null when none of its places has it. `run` rejects only
 * when the program cannot start, so any exit status means it is there. A miss is not kept, so
 * installing the tool takes effect without restarting the app. */
export function tool(name: Tool): Promise<string | null> {
  let path = found.get(name);
  if (!path) {
    path = (async () => {
      for (const command of candidates[name]) {
        const ran = await process.run(command, ["-version"], { timeoutMs: 10_000 }).then(() => true, () => false);
        if (ran) return command;
      }
      found.delete(name);
      return null;
    })();
    found.set(name, path);
  }
  return path;
}

/** The tools that are missing, for a message that says what to install. */
export async function missingTools(): Promise<Tool[]> {
  const names = Object.keys(candidates) as Tool[];
  const paths = await Promise.all(names.map(tool));
  return names.filter((_, i) => paths[i] === null);
}

/** `tool`, for a caller that has checked `missingTools` first. */
export async function command(name: Tool): Promise<string> {
  const path = await tool(name);
  if (!path) throw new Error(`${name} not found`);
  return path;
}
