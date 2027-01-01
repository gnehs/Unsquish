import { platform, token, type Tokens, type ViewStyle } from "nsh";
import { focusedWindow } from "nsh/desktop";

/** What this system draws behind a glass surface: macOS 26 and later Liquid Glass, earlier ones a blur under a fill. */
export type Material = "liquid" | "blur";
const material: Material = platform.os === "macos" && Number.parseInt(platform.version, 10) >= 26 ? "liquid" : "blur";

/**
 * Each glass surface: the theme color Liquid Glass is tinted with, the one that fills it over a
 * blur, and its rim. The material shows no edge on a white page, so a surface there draws a
 * hairline, and one that floats over the page a soft shadow too.
 */
export const surfaces = {
  /** A menu or a help tag: short rows. */
  menu: { tint: "glass-menu", fill: "glass", rim: "float" },
  /** A question over the window: text and controls. */
  panel: { tint: "glass-panel", fill: "glass", rim: "float" },
  /** A quiet button, or a capsule of them. */
  control: { tint: "glass-control", fill: "glass", rim: "line" },
  /** A page's main action, its label white. */
  primary: { tint: "glass-primary", fill: "primary", rim: "none" },
  /** A white label over a picture, in the brand color or dark. */
  accentLabel: { tint: "glass-accent-label", fill: "primary", rim: "none" },
  label: { tint: "glass-label", fill: "glass-label", rim: "none" },
  /** A knob dragged over a picture, light in either appearance. It draws its own shadow, which zooms with the picture. */
  knob: { tint: "glass-knob", fill: "primary-foreground", rim: "none" },
} as const satisfies Record<string, { tint: keyof Tokens; fill: keyof Tokens; rim: "none" | "line" | "float" }>;
export type Surface = keyof typeof surfaces;

/**
 * The style of a glass surface. The color is the glass's tint and never a background, which would
 * be drawn over the glass and flatten it. `interactive` glass reacts to the pointer and takes the
 * presses on it, so it goes on the pressable view itself.
 *
 * macOS drops the tint while another app is in front, which leaves white labels on pale gray, so
 * the window then shows the blur. `on` is for tests, which have neither a system nor a focus.
 */
export function glass(surface: Surface, interactive = false, on: Material = focusedWindow() ? material : "blur"): ViewStyle {
  const { tint, fill, rim } = surfaces[surface];
  // The light line is an inset: outside the edge, the glass refracts it into bright smears.
  const line = `0 0 0 0.5px ${token("glass-line")}, inset 0 0 0 0.5px ${token("glass-shine")}`;
  const boxShadow = { none: "none", line, float: `${line}, 0 6px 20px ${token("glass-shadow")}` }[rim];
  if (on === "blur") return { boxShadow, backgroundColor: token(fill), backdropFilter: "blur(24px) saturate(1.6)", glassEffect: "none" };
  return {
    boxShadow,
    backgroundColor: "transparent",
    glassEffect: interactive ? "regular interactive" : "regular",
    glassTintColor: token(tint),
  };
}
