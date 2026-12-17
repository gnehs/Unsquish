import { signal, effect, View, Text, Scroll } from "nsh";
import { t } from "nsh/i18n";
import { revealPath } from "nsh/desktop";
import { AlertDialog } from "nsh/base";
import fs from "fs/promises";
import { Icon, Button, Segmented, Dropdown, Group, Row, Bar, type IconName } from "./ui";
import { language, appearance, defaults, setLanguage, setAppearance, setDefaults, type Appearance, type Language } from "./preferences";
import { models, weightsDir, freeBytes, type Model } from "./weights";
import type { Encoder, Decoder, Scale } from "./queue";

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
    <View class="flex-1 flex-row" style={{ backgroundColor: dark ? "#1d1b22" : "#ffffff" }}>
      <View class="w-[34%] p-1.5 gap-1" style={{ backgroundColor: dark ? "#26232d" : "#efedf3" }}>
        <View class="h-1.5 w-full rounded-full" style={{ backgroundColor: "#7c4dff" }} />
        <View class="h-1.5 w-3/4 rounded-full" style={{ backgroundColor: dark ? "#3a3644" : "#dcd9e3" }} />
        <View class="h-1.5 w-2/3 rounded-full" style={{ backgroundColor: dark ? "#3a3644" : "#dcd9e3" }} />
      </View>
      <View class="flex-1 p-1.5">
        <View class="flex-1 rounded" style={{ backgroundColor: dark ? "#0c0c0e" : "#eeeef0" }} />
      </View>
    </View>
  );
  return (
    <View class="w-[112px] h-[72px] flex-row rounded-lg overflow-hidden">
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
        <View class="flex-row justify-center gap-5 px-4 py-4">
          {options.map((option) => {
            const on = () => appearance() === option.value;
            return (
              <View role="button" testID={`appearance-${option.value}`} onPress={() => setAppearance(option.value)} class="items-center gap-2">
                <View class={`rounded-[11px] p-[3px] border-2 transition-colors duration-150 ${on() ? "border-primary" : "border-transparent"}`}>
                  <View class="rounded-lg border border-border overflow-hidden">
                    <AppearanceSample value={option.value} />
                  </View>
                </View>
                <Text class={`text-xs ${on() ? "font-semibold text-foreground" : "text-muted-foreground"}`}>{option.label()}</Text>
              </View>
            );
          })}
        </View>
      </Group>
      <Group footer={t("settings.languageFooter")}>
        <Row label={t("settings.language")} icon="globe" last>
          <Segmented id="language" size="md" options={languages()} value={language} onChange={setLanguage} />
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
  const scales: { value: Scale; label: string }[] = [
    { value: 2, label: "×2" },
    { value: 4, label: "×4" },
  ];
  return (
    <>
      <Group title={t("settings.newTasks")} footer={t("settings.outputFooter")}>
        <Row label={t("settings.scale")} detail={t("settings.scaleDetail")}>
          <Segmented id="settings-scale" size="md" options={scales} value={() => defaults().scale} onChange={(scale) => setDefaults({ scale })} />
        </Row>
        <Row label={t("settings.encoder")} detail={t("settings.encoderDetail")}>
          <Dropdown id="encoder" items={encoders} value={() => defaults().encoder} onChange={(encoder) => setDefaults({ encoder })} />
        </Row>
        <Row label={t("settings.decoder")} detail={t("settings.decoderDetail")} last>
          <Dropdown id="decoder" items={decoders} value={() => defaults().decoder} onChange={(decoder) => setDefaults({ decoder })} />
        </Row>
      </Group>
    </>
  );
}

function StatusPill(props: { model: Model }) {
  const tones = {
    success: ["bg-success", "text-success"],
    primary: ["bg-primary", "text-primary"],
    destructive: ["bg-destructive", "text-destructive"],
    "muted-foreground": ["bg-muted-foreground", "text-muted-foreground"],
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
    <View class="flex-row items-center gap-1.5 rounded-full bg-chip px-2.5 py-1">
      <View class={`size-1.5 rounded-full ${tones[look().tone][0]}`} />
      <Text class={`text-[11px] font-semibold ${tones[look().tone][1]}`}>{look().text}</Text>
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
    const result = await AlertDialog.show({
      title: t("models.confirmTitle", { name: `RelayVSR ×${model.scale}` }),
      description: t(`models.confirmBody${model.scale}`, { size: gigabytes(totalBytes) }),
      actions: [
        { id: "cancel", label: t("models.cancel"), role: "cancel" },
        { id: "remove", label: t("models.remove"), role: "destructive" },
      ],
    });
    if (result.action === "remove") model.remove();
  };
  return (
    <View class="gap-2">
      <View class="rounded-xl border border-border bg-card p-4 gap-3.5">
        <View class="flex-row items-center gap-3">
          <View class={`size-11 items-center justify-center rounded-xl ${model.scale === 4 ? "bg-primary" : "bg-accent"}`}>
            <Text class={`text-[15px] font-bold ${model.scale === 4 ? "text-primary-foreground" : "text-primary"}`}>{`×${model.scale}`}</Text>
          </View>
          <View class="flex-1 gap-0.5">
            <Text class="text-[15px] font-semibold text-foreground">{`RelayVSR ×${model.scale}`}</Text>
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
              <Text class={`flex-1 text-[11px] ${state().kind === "failed" ? "text-destructive" : "text-muted-foreground"}`}>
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
                  variant={model.scale === 4 ? "primary" : "secondary"}
                  onPress={model.download}
                />
              )}
            </View>
          </View>
        )}
      </View>
      <Group>
        <Row label={t("models.source")} detail={model.repositoryUrl.replace("https://", "")} />
        {model.files.map((file) => (
          <Row label={file.name} detail={`SHA-256 ${file.sha256.slice(0, 12)}…`}>
            <Text class="text-xs text-muted-foreground">{gigabytes(file.size)}</Text>
          </Row>
        ))}
        <Row label={t("models.verify")} detail={t("models.verifyDetail")} icon="shield">
          <Button testID={`verify-${id}`} label={t("models.verifyAction")} disabled={state().kind !== "ready"} onPress={model.verify} />
        </Row>
        <Row label={t("models.remove")} detail={t("models.removeDetail", { size: gigabytes(totalBytes) })} icon="trash" danger last>
          <Button testID={`remove-${id}`} label={t("models.removeAction")} variant="destructive" disabled={done() === 0 || busy()} onPress={confirmRemove} />
        </Row>
      </Group>
    </View>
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

export function Settings() {
  return (
    <View class="flex-1 bg-grouped">
      <View class="h-[76px] items-center justify-end pb-2 border-b border-border bg-background" desktop={{ windowDrag: true }}>
        <View class="flex-row gap-1">
          {tabs.map((item) => {
            const on = () => tab() === item.value;
            return (
              <View
                role="button"
                testID={`tab-${item.value}`}
                onPress={() => tab.set(item.value)}
                class={`w-[76px] items-center gap-1 rounded-lg py-1.5 transition-colors duration-150 ${on() ? "bg-accent" : "hover:bg-muted"}`}
              >
                <Icon name={item.icon} size={20} color={on() ? "primary" : "muted-foreground"} />
                <Text class={`text-[11px] ${on() ? "font-semibold text-accent-foreground" : "text-muted-foreground"}`}>{t(`settings.${item.value}`)}</Text>
              </View>
            );
          })}
        </View>
      </View>
      <Scroll class="flex-1">
        <View class="px-7 py-6 gap-6">
          {() => (tab() === "general" ? <General /> : tab() === "output" ? <Output /> : <Models />)}
        </View>
      </Scroll>
    </View>
  );
}
