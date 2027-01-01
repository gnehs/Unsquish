// The Settings panel lies in a layer as large as the window, which can take the presses meant to close it.
// On the macOS host (`nsh test settings.test.tsx --target macos`): a headless run presses no covered view.
import { test, open, expect } from "nsh/test";

const window = { width: 1280, height: 800 };

test("a press beside the panel closes it, one on it does not", async () => {
  const app = await open("./App.tsx", window);
  await app.press("open-settings");
  await app.press("tab-output");
  await app.wait(500);
  // Between the tabs and the close button, then on the page under the last row.
  for (const position of [{ x: 850, y: 130 }, { x: 640, y: 355 }]) {
    await app.press("settings", { position });
    await app.wait(300);
    expect(app.shows("tab-output")).toBe(true);
  }
  for (const position of [{ x: 640, y: 600 }, { x: 150, y: 300 }, { x: 1200, y: 300 }, { x: 640, y: 70 }]) {
    await app.press("settings", { position });
    await app.waitUntil(() => !app.shows("tab-output"), { timeout: 2000 });
    await app.press("open-settings");
    await app.wait(500);
  }
});

test("the tabs stay where they are as the panel changes height", async () => {
  const app = await open("./App.tsx", window);
  await app.press("open-settings");
  await app.wait(500);
  const top = app.layout("tab-general")!.y;
  for (const tab of ["tab-output", "tab-models", "tab-general"]) {
    await app.press(tab);
    await app.wait(500);
    expect(app.layout("tab-general")!.y).toBe(top);
  }
});
