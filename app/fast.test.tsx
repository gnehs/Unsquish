// End to end on the macOS host, as batch.test.tsx, for the fast mode: it needs no weights.
import { test, open, expect } from "nsh/test";

const dir = decodeURIComponent(new URL("../inference/out/batch-test", import.meta.url).pathname);

test("a video added in fast mode runs without a model and is named apart", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", [`file://${dir}/quick.mp4`]);
  await app.press("model-fast");
  await app.press("ask-x4");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("完成 ·")), { timeout: 60_000 });
  await app.waitFor("text:quick.x4.fast.mp4");
  expect(app.shows("text:快速 ×4")).toBe(true);
}, 90_000);
