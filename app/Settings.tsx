import { signal, effect, untracked, View, Text, Scroll } from "nsh";
import { t } from "nsh/i18n";
import { revealPath } from "nsh/desktop";
import fs from "fs/promises";
import { Icon, Button, ToolbarButton, Segmented, Dropdown, Group, Row, Bar, Panel, ask, type IconName } from "./ui";
import { glide } from "./motion";
import { language, appearance, defaults, setLanguage, setAppearance, setDefaults, settingsOpen, type Appearance, type Language } from "./preferences";
import { models, weightsDir, freeBytes, type Model } from "./weights";
import type { Encoder, Decoder } from "./queue";

type Tab = "general" | "output" | "models";
const tab = signal<Tab>("general");

const tabs: { value: Tab; icon: IconName }[] = [
  { value: "general", icon: "sliders" },
  { value: "output", icon: "film" },
  { value: "models", icon: "model" },
];

function gigabytes(bytes: number) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

/** A miniature window in the colors of one appearance; "system" shows both halves. */
function AppearanceSample(props: { value: Appearance }) {
  const pane = (dark: boolean) => (
    <View class="flex-1 flex-row" style={{ backgroundColor: dark ? "#1e1e1e" : "#ffffff" }}>
      <View class="w-[34%] p-1.5 gap-1" style={{ backgroundColor: dark ? "#2c2c2c" : "#ececec" }}>
        <View class="h-1.5 w-full rounded-full" style={{ backgroundColor: dark ? "#4a4a4a" : "#d2d2d2" }} />
        <View class="h-1.5 w-3/4 rounded-full" style={{ backgroundColor: dark ? "#3a3a3a" : "#dedede" }} />
        <View class="h-1.5 w-2/3 rounded-full" style={{ backgroundColor: dark ? "#3a3a3a" : "#dedede" }} />
      </View>
      <View class="flex-1 pt-3">
        <View class="flex-1" style={{ backgroundColor: dark ? "#141414" : "#f2f2f2" }} />
      </View>
    </View>
  );
  return (
    <View class="w-[104px] h-[66px] flex-row rounded-[7px] overflow-hidden">
      {props.value === "system" ? (
        <>
          {pane(false)}
          {pane(true)}
        </>
      ) : (
        pane(props.value === "dark")
      )}
    </View>
  );
}

function General() {
  const languages = (): { value: Language; label: string }[] => [
    { value: "system", label: t("settings.languageSystem") },
    { value: "zh-Hant", label: "繁體中文" },
    { value: "en", label: "English" },
  ];
  const options: { value: Appearance; label: () => string }[] = [
    { value: "system", label: () => t("settings.auto") },
    { value: "light", label: () => t("settings.light") },
    { value: "dark", label: () => t("settings.dark") },
  ];
  return (
    <>
      <Group title={t("settings.appearance")} footer={t("settings.appearanceFooter")}>
        <View class="flex-row justify-center gap-4 px-4 pt-4 pb-3">
          {options.map((option) => {
            const on = () => appearance() === option.value;
            return (
              <View role="button" testID={`appearance-${option.value}`} onPress={() => setAppearance(option.value)} class="items-center gap-2">
                <View class={`rounded-[11px] p-[2px] border-2 ${on() ? "border-primary" : "border-transparent"}`}>
                  <View class="rounded-[7px] border border-border overflow-hidden">
                    <AppearanceSample value={option.value} />
                  </View>
                </View>
                <Text class={`text-[11px] ${on() ? "font-semibold text-foreground" : "text-foreground"}`}>{option.label()}</Text>
              </View>
            );
          })}
        </View>
      </Group>
      <Group footer={t("settings.languageFooter")}>
        <Row label={t("settings.language")} last>
          <Segmented id="language" options={languages()} value={language} onChange={setLanguage} />
        </Row>
      </Group>
    </>
  );
}

function Output() {
  const encoders = (): { value: Encoder; title: string }[] => [
    { value: "hevc-videotoolbox", title: t("encoder.hevc-videotoolbox") },
    { value: "h264-videotoolbox", title: t("encoder.h264-videotoolbox") },
    { value: "x264", title: t("encoder.x264") },
  ];
  const decoders = (): { value: Decoder; title: string }[] => [
    { value: "videotoolbox", title: t("decoder.videotoolbox") },
    { value: "software", title: t("decoder.software") },
  ];
  return (
    <Group title={t("settings.newTasks")} footer={t("settings.outputFooter")}>
      <Row label={t("settings.encoder")} detail={t("settings.encoderDetail")}>
        <Dropdown id="encoder" items={encoders} value={() => defaults().encoder} onChange={(encoder) => setDefaults({ encoder })} />
      </Row>
      <Row label={t("settings.decoder")} detail={t("settings.decoderDetail")} last>
        <Dropdown id="decoder" items={decoders} value={() => defaults().decoder} onChange={(decoder) => setDefaults({ decoder })} />
      </Row>
    </Group>
  );
}

function StatusPill(props: { model: Model }) {
  const tones = {
    success: ["bg-success"],
    primary: ["bg-primary"],
    destructive: ["bg-destructive"],
    "muted-foreground": ["bg-muted-foreground"],
  };
  const look = (): { tone: keyof typeof tones; text: string } => {
    const state = props.model.state();
    switch (state.kind) {
      case "ready":
        return { tone: "success", text: t("models.installed") };
      case "downloading":
        return { tone: "primary", text: t("models.downloading", { percent: String(Math.floor((100 * state.done) / props.model.totalBytes)) }) };
      case "verifying":
        return { tone: "primary", text: t("models.verifyingPill") };
      case "paused":
        return { tone: "muted-foreground", text: t("models.paused") };
      case "failed":
        return { tone: "destructive", text: t("models.failed") };
      default:
        return { tone: "muted-foreground", text: t("models.notInstalled") };
    }
  };
  return (
    <View class="flex-row items-center gap-1.5">
      <View class={`size-2 rounded-full ${tones[look().tone][0]}`} />
      <Text class="text-[13px] text-muted-foreground">{look().text}</Text>
    </View>
  );
}

/** One model: its state and download, its files, and checking or removing it. */
function ModelSection(props: { model: Model }) {
  const { model } = props;
  const { state, totalBytes } = model;
  const id = `x${model.scale}`;
  const done = () => {
    const s = state();
    return s.kind === "ready" ? totalBytes : "done" in s ? s.done : 0;
  };
  const busy = () => state().kind === "downloading" || state().kind === "verifying" || state().kind === "checking";
  const confirmRemove = async () => {
    const action = await ask({
      title: t("models.confirmTitle", { name: `RelayVSR ×${model.scale}` }),
      description: t(`models.confirmBody${model.scale}`, { size: gigabytes(totalBytes) }),
      cancel: t("models.cancel"),
      actions: [{ id: "remove", label: t("models.remove"), variant: "destructive" }],
    });
    if (action === "remove") model.remove();
  };
  return (
    <Group>
      <View class="px-3">
      <View class="py-3 gap-3 border-b border-border">
        <View class="flex-row items-center gap-3">
          <View class="size-9 items-center justify-center rounded-[9px] bg-primary">
            <Text class="text-[13px] font-bold text-primary-foreground">{`×${model.scale}`}</Text>
          </View>
          <View class="flex-1 gap-px">
            <Text class="text-[13px] font-semibold text-foreground">{`RelayVSR ×${model.scale}`}</Text>
            <Text class="text-[11px] text-muted-foreground">{t(`models.description${model.scale}`)}</Text>
          </View>
          <StatusPill model={model} />
        </View>
        {state().kind === "ready" ? null : (
          <View class="gap-2">
            {state().kind === "missing" && done() === 0 ? null : (
              <Bar value={(100 * done()) / totalBytes} tone={state().kind === "failed" ? "destructive" : "primary"} />
            )}
            <View class="flex-row items-center gap-2">
              <Text class={`flex-1 text-[11px] tabular-nums ${state().kind === "failed" ? "text-destructive" : "text-muted-foreground"}`}>
                {(() => {
                  const s = state();
                  if (s.kind === "failed") return s.message;
                  if (s.kind === "verifying") return t("model.verifying", { file: s.file });
                  if (s.kind === "downloading" && s.bytesPerSecond > 0)
                    return t("model.progress", { done: gigabytes(s.done), total: gigabytes(totalBytes), speed: (s.bytesPerSecond / 1e6).toFixed(0) });
                  if (s.kind === "missing" && s.done === 0) return t(`models.why${model.scale}`);
                  return `${gigabytes(done())} / ${gigabytes(totalBytes)}`;
                })()}
              </Text>
              {state().kind === "downloading" ? (
                <Button label={t("model.pause")} icon="pause" onPress={model.pause} />
              ) : state().kind === "verifying" || state().kind === "checking" ? null : (
                <Button
                  testID={`download-${id}`}
                  label={done() > 0 ? t("model.resume") : t("model.download", { size: gigabytes(totalBytes) })}
                  icon="download"
                  variant="primary"
                  onPress={model.download}
                />
              )}
            </View>
          </View>
        )}
      </View>
      </View>
      <Row label={t("models.source")} detail={model.repositoryUrl.replace("https://", "")} />
      {model.files.map((file) => (
        <Row label={file.name} detail={`SHA-256 ${file.sha256.slice(0, 12)}…`}>
          <Text class="text-xs tabular-nums text-muted-foreground">{gigabytes(file.size)}</Text>
        </Row>
      ))}
      <Row label={t("models.verify")} detail={t("models.verifyDetail")}>
        <Button testID={`verify-${id}`} label={t("models.verifyAction")} disabled={state().kind !== "ready"} onPress={model.verify} />
      </Row>
      <Row label={t("models.remove")} detail={t("models.removeDetail", { size: gigabytes(totalBytes) })} last>
        <Button testID={`remove-${id}`} label={t("models.removeAction")} variant="destructive" disabled={done() === 0 || busy()} onPress={confirmRemove} />
      </Row>
    </Group>
  );
}

function Models() {
  const free = signal<number | null>(null);
  effect(() => {
    models.forEach((model) => model.state());
    freeBytes().then((n) => free.set(n), () => free.set(null));
  });
  const reveal = async () => {
    await fs.mkdir(weightsDir, { recursive: true });
    revealPath(weightsDir);
  };
  return (
    <>
      {models.map((model) => <ModelSection model={model} />)}
      <Group footer={free() === null ? undefined : t("models.free", { size: gigabytes(free()!) })}>
        <Row label={t("models.location")} detail={weightsDir.replace(/^\/Users\/[^/]+/, "~")} last>
          <Button label={t("finished.reveal")} icon="folder" onPress={reveal} />
        </Row>
      </Group>
    </>
  );
}

/** The panel is as tall as each tab needs, as the system's settings windows are. Its top stays where
 * the tallest one's is, so the tabs keep their place under the pointer. */
const heights: Record<Tab, number> = { general: 384, output: 284, models: 620 };

/** A panel over the main window: Escape, a press beside it or its close button closes it. */
export function Settings() {
  const height = signal(heights[untracked(tab)]);
  effect(() => glide(height, heights[tab()], 380));
  return (
    <View class="max-h-full" style={{ height: Math.max(...Object.values(heights)), pointerEvents: "box-none" }}>
      <Panel class="w-[600px] max-h-full overflow-hidden rounded-[26px] corner-squircle border border-border bg-background shadow-lg">
        <View class="shrink" style={{ height: height() }}>
          <View class="h-[68px] items-center justify-end pb-2 border-b border-border">
            <View class="absolute top-2.5 right-2.5">
              <ToolbarButton icon="x" tooltip={t("settings.close")} testID="close-settings" onPress={() => settingsOpen.set(false)} />
            </View>
            <View class="flex-row gap-0.5">
              {tabs.map((item) => {
                const on = () => tab() === item.value;
                return (
                  <View
                    role="button"
                    testID={`tab-${item.value}`}
                    onPress={() => tab.set(item.value)}
                    class={`min-w-[68px] items-center gap-[3px] rounded-[10px] px-3 pt-1.5 pb-1 transition-colors duration-100 ${on() ? "bg-fill" : "active:bg-muted"}`}
                  >
                    <Icon name={item.icon} size={22} color={on() ? "primary" : "muted-foreground"} />
                    <Text class={`text-[11px] ${on() ? "text-primary" : "text-muted-foreground"}`}>{t(`settings.${item.value}`)}</Text>
                  </View>
                );
              })}
            </View>
          </View>
          <Scroll class="flex-1">
            <View class="px-5 py-5 gap-5">
              {() => (tab() === "general" ? <General /> : tab() === "output" ? <Output /> : <Models />)}
            </View>
          </Scroll>
        </View>
      </Panel>
    </View>
  );
}
