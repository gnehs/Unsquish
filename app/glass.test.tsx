// Glass that looked right is easily lost again: a later change adds a fill for contrast, or drops
// the edge with a shadow. A headless run draws no material, so this holds the styles instead.
import { test, expect } from "nsh/test";
import { glass, surfaces, type Surface } from "./glass";
import config from "./nsh.json";

const all = Object.keys(surfaces) as Surface[];
const alpha = (color: string) => (color.length === 9 ? Number.parseInt(color.slice(7), 16) / 255 : 1);

test("Liquid Glass has no fill over it", () => {
  for (const surface of all) {
    const style = glass(surface, false, "liquid");
    expect(style.backgroundColor).toBe("transparent");
    expect(style.glassEffect).toBe("regular");
  }
});

test("tints stay clear enough to show the glass, in both appearances", () => {
  for (const theme of [config.theme.cssVars.light, config.theme.cssVars.dark] as Record<string, string>[])
    for (const surface of all) expect(alpha(theme[surfaces[surface].tint])).toBeLessThanOrEqual(surface === "primary" ? 0.9 : 0.8);
});

test("without Liquid Glass a surface is filled over a blur", () => {
  for (const surface of all) {
    const style = glass(surface, true, "blur");
    expect(style.glassEffect).toBe("none");
    expect(style.backgroundColor).not.toBe("transparent");
    expect(style.backdropFilter).toContain("blur(");
  }
});

test("menus and panels keep their edge and shadow on either material", () => {
  for (const surface of ["menu", "panel"] as const)
    for (const on of ["liquid", "blur"] as const) expect(glass(surface, false, on).boxShadow).toMatch(/^0 0 0 0\.5px .*inset .*0 6px 20px/);
});
