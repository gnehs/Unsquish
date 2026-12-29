import { signal, Storage, setColorScheme } from "nsh";
import { setLocale } from "nsh/i18n";
import type { Options } from "./queue";

export type Language = "system" | "zh-Hant" | "en";
export type Appearance = "system" | "light" | "dark";

export const language = signal<Language>("system");
export const appearance = signal<Appearance>("system");
/** What a newly added task starts with. */
export const defaults = signal<Options>({ model: "relayvsr", scale: 4, encoder: "hevc-videotoolbox", decoder: "videotoolbox", shrinkTo: null });
export const settingsOpen = signal(false);

function save(key: string, value: unknown) {
  Storage.setItem(key, JSON.stringify(value)).catch(() => {});
}

async function read<T>(key: string): Promise<T | null> {
  const raw = await Storage.getItem(key).catch(() => null);
  if (raw === null) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

export function setLanguage(value: Language) {
  language.set(value);
  setLocale(value === "system" ? null : value);
  save("language", value);
}

export function setAppearance(value: Appearance) {
  appearance.set(value);
  setColorScheme(value);
  save("appearance", value);
}

export function setDefaults(change: Partial<Options>) {
  defaults.update((d) => ({ ...d, ...change }));
  save("defaults", defaults());
}

/** Applies what the last launch saved; the app mounts after it, so it never shows the wrong language. */
export async function loadSettings() {
  const [savedLanguage, savedAppearance, savedDefaults] = await Promise.all([
    read<Language>("language"),
    read<Appearance>("appearance"),
    read<Options>("defaults"),
  ]);
  if (savedLanguage === "zh-Hant" || savedLanguage === "en") setLanguage(savedLanguage);
  if (savedAppearance === "light" || savedAppearance === "dark") setAppearance(savedAppearance);
  if (savedDefaults) defaults.set({ ...defaults(), ...savedDefaults });
}
