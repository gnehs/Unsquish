// End to end on the macOS host (`nsh test batch.test.tsx --target macos`): needs the release
// relayvsr binary, the weights, an M5 Mac, and two clips in inference/out/batch-test, which
// `../scripts/batch-test.sh` prepares and checks.
import { test, open, expect } from "nsh/test";

const dir = decodeURIComponent(new URL("../inference/out/batch-test", import.meta.url).pathname);

test("a batch of two videos at x4 and x2 runs in order with previews and estimates", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  const scales = ["×4", "×2"];
  app.onDialog(() => scales.shift() ?? null);
  await app.dropFiles("root", [`file://${dir}/first.mp4`]);
  await app.dropFiles("root", [`file://${dir}/second.mp4`]);
  await app.waitFor("text:first.mp4");
  await app.waitFor("text:second.mp4");

  const seen = { estimate: false, preview: false, queueEstimate: false };
  await app.waitUntil(
    () => {
      const texts = app.texts();
      seen.estimate ||= texts.some((t) => /影格 · [\d.]+ fps · 剩 \d+:\d\d/.test(t));
      seen.preview ||= app.shows("mode-swipe") && texts.includes("RelayVSR");
      seen.queueEstimate ||= texts.some((t) => /^剩 \d+:\d\d · 約 \d+:\d\d 完成$/.test(t));
      return texts.filter((t) => t.startsWith("完成 ·")).length === 2;
    },
    { timeout: 600_000 },
  );
  expect(seen).toEqual({ estimate: true, preview: true, queueEstimate: true });

  await app.press("text:first.mp4");
  await app.waitFor("text:first.x4.mp4");
  expect(app.shows("reveal")).toBe(true);
}, 900_000);
