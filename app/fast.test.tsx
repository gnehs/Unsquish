// End to end on the macOS host, as batch.test.tsx, for the modes on macOS's own super
// resolution: they need no weights, though macOS downloads the balanced one's model once.
import { test, open, expect } from "nsh/test";

const dir = decodeURIComponent(new URL("../inference/out/batch-test", import.meta.url).pathname);

test("a video added in fast mode runs without a model and is named apart", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", [`file://${dir}/quick.mp4`]);
  await app.waitFor("model");
  await app.press("model");
  await app.press("model-fast");
  await app.press("ask-x4");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("完成 ·")), { timeout: 60_000 });
  await app.waitFor("text:quick.x4.fast.mp4");
  expect(app.shows("text:快速 ×4")).toBe(true);
}, 90_000);

test("files added together are each shrunk to a size of their own", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", ["wide", "tall"].map((name) => `file://${dir}/${name}.mp4`));
  await app.waitFor("model");
  await app.press("model");
  await app.press("model-fast");
  await app.clear("shrink-to-field-0");
  await app.type("shrink-to-field-0", "300");
  await app.press("shrink-to-all");
  await app.waitFor("text:300×534 → ×2 600×1068 · ×4 1200×2136");
  await app.clear("shrink-to-field-0");
  await app.type("shrink-to-field-0", "360");
  await app.clear("shrink-to-field-1");
  await app.type("shrink-to-field-1", "270");
  await app.waitFor("text:640×360 → ×2 1280×720 · ×4 2560×1440");
  await app.waitFor("text:270×480 → ×2 540×960 · ×4 1080×1920");
  await app.press("ask-x2");
  await app.waitUntil(() => app.texts().filter((t) => t.startsWith("完成 ·")).length === 2, { timeout: 60_000 });
}, 90_000);

test("a video stored on its side is added upright", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", [`file://${dir}/turned.mp4`]);
  await app.waitFor("text:1080×1920");
  await app.press("model");
  await app.press("model-fast");
  await app.press("ask-x2");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("完成 ·")), { timeout: 60_000 });
}, 90_000);

test("a photo is saved at a size past ffmpeg's largest JPEG", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", [`file://${dir}/photo.jpg`]);
  await app.waitFor("model");
  await app.press("model");
  await app.press("model-fast");
  await app.press("ask-x4");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("完成，")), { timeout: 60_000 });
  await app.waitFor("text:photo.x4.fast.jpg");
}, 90_000);

test("a video added in balanced mode runs without weights and is named apart", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });
  await app.dropFiles("root", [`file://${dir}/quick.mp4`]);
  await app.waitFor("model");
  await app.press("model");
  await app.press("model-balanced");
  await app.press("ask-x2");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("完成 ·")), { timeout: 60_000 });
  await app.waitFor("text:quick.x2.balanced.mp4");
  expect(app.shows("text:平衡 ×2")).toBe(true);
}, 90_000);
