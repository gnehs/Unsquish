import { mount, signal, computed, untracked, effect, token, windowSize, type Signal, View, Text, Image, Scroll, Video, type JSX } from "nsh";
import { t } from "nsh/i18n";
import { Dialog, NumberInput, Slider } from "nsh/base";
import { Window, Menu, Application, openPath, revealPath, titleBar } from "nsh/desktop";
import process from "process";
import { createCompare, fileUrl } from "./Compare";
import { missingTools } from "./tools";
import { Settings } from "./Settings";
import { Icon, Button, ToolbarButton, ToolbarItem, Glass, Segmented, Dropdown, Bar, Prompt, ask } from "./ui";
import { models, type Model } from "./weights";
import { defaults, setDefaults, settingsOpen, loadSettings } from "./preferences";
import appIcon from "./icon/AppIcon.png";
import {
  jobs, now, active, queueRemaining, remaining, progress, add, probeAll, remove, cancel, retry, clearFinished, isImage, isVideo, inputSize, shrink, modelReady,
  type Job, type ModelKind, type Scale, type Probed, type Task,
} from "./queue";

const selectedId = signal<string | null>(null);
const notice = signal("");
const dragging = signal(false);
/** The main window comes back from the Dock or the Window menu after it is closed. */
const mainOpen = signal(true);
Application.on("reopen", () => mainOpen.set(true));

const selected = computed(() => {
  const list = jobs();
  return list.find((j) => j.id === selectedId()) ?? active() ?? list[list.length - 1] ?? null;
});

export function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}

function clock(at: number) {
  const d = new Date(at);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function fileName(path: string) {
  return path.split("/").pop() ?? path;
}

/** Processing speed, from seconds per frame. */
function fps(secondsPerFrame: number) {
  const rate = 1 / Math.max(secondsPerFrame, 1e-6);
  return `${rate < 10 ? rate.toFixed(2) : rate.toFixed(1)} fps`;
}

/** The smallest shorter side the dialog shrinks to. */
const smallestSide = 180;

/** One added file and the shorter side it is shrunk to before upscaling: its own, `largest`,
 * shrinks nothing. The field is empty (`null`) while it is being typed in. */
interface Shrinkable extends Probed {
  largest: number;
  side: Signal<number | null>;
}

function shrinkable(media: Probed): Shrinkable {
  const largest = Math.min(media.info.width, media.info.height);
  return { ...media, largest, side: signal<number | null>(Math.min(defaults().shrinkTo ?? largest, largest)) };
}

/** The side to shrink `file` to, or `null` for none. The field reports what is typed before
 * holding it to its range. */
function chosenSide(file: Shrinkable) {
  const side = file.side();
  return side !== null && side < file.largest ? Math.max(Math.round(side), smallestSide) : null;
}

/** A file's size to shrink to: a slider for the round sizes and a field for any other, up to its
 * own resolution. `name` heads it when several files are added. */
function ShrinkTo(props: { file: Shrinkable; index: number; name?: string; onChange: (side: number | null) => void; onApplyToAll?: () => void }) {
  const { file } = props;
  const label = props.name ?? t("add.shrinkTo");
  const result = () => {
    const { width, height } = shrink(file.info, chosenSide(file));
    const outputs = [2, 4].map((scale) => `×${scale} ${width * scale}×${height * scale}`).join(" · ");
    return `${chosenSide(file) ? `${width}×${height}` : t("add.shrinkToOff")} → ${outputs}`;
  };
  return (
    <View class="gap-1.5">
      <View class="flex-row items-center gap-1.5">
        <Text class="flex-1 text-[13px] text-popover-foreground line-clamp-1">{label}</Text>
        {file.largest > smallestSide ? (
          <>
            <NumberInput
              testID={`shrink-to-field-${props.index}`}
              accessibilityLabel={`${t("add.shrinkTo")} ${props.name ?? ""}`.trim()}
              value={file.side()}
              min={smallestSide}
              max={file.largest}
              placeholder={String(file.largest)}
              onChange={(e) => props.onChange(e.value)}
              class="h-6 w-16 flex-row items-center rounded-[6px] border border-input px-2 focus-within:border-ring"
              inputClass="flex-1 text-right text-[13px] text-popover-foreground"
              decrementButtonClass="hidden"
              incrementButtonClass="hidden"
            />
            <Text class="text-[13px] text-muted-foreground">p</Text>
          </>
        ) : null}
      </View>
      {file.largest > smallestSide ? (
        <Slider
          testID={`shrink-to-${props.index}`}
          accessibilityLabel={`${t("add.shrinkTo")} ${props.name ?? ""}`.trim()}
          value={file.side() ?? file.largest}
          min={smallestSide}
          max={file.largest}
          step={20}
          onChange={(e) => props.onChange(e.value as number)}
          trackClass="h-6 justify-center px-2"
          indicatorClass="h-1 rounded-full bg-track"
          rangeClass="rounded-full bg-primary"
          thumbClass="size-4 rounded-full border border-border bg-white shadow-sm focus-visible:border-ring"
        />
      ) : null}
      <View class="flex-row items-center gap-2">
        <Text testID={`shrink-to-result-${props.index}`} class="flex-1 text-[11px] text-muted-foreground">{result()}</Text>
        {props.onApplyToAll ? (
          <Text testID="shrink-to-all" class="text-[11px] text-primary" onPress={props.onApplyToAll}>{t("add.shrinkToAll")}</Text>
        ) : null}
      </View>
    </View>
  );
}

/** Each of `files` with its own size to shrink to. The one changed last can hand its size to the rest. */
function ShrinkEach(props: { files: Shrinkable[]; changed: Signal<Shrinkable | null> }) {
  const { files, changed } = props;
  const change = (file: Shrinkable, side: number | null) => {
    file.side.set(side);
    changed.set(file);
  };
  if (files.length === 1) return files[0].largest > smallestSide ? <ShrinkTo file={files[0]} index={0} onChange={(side) => change(files[0], side)} /> : null;
  const applyToAll = (from: Shrinkable) => {
    const side = untracked(() => chosenSide(from));
    for (const file of files) file.side.set(Math.min(side ?? file.largest, file.largest));
  };
  return (
    <View class="gap-2">
      <Text class="text-[13px] text-popover-foreground">{t("add.shrinkTo")}</Text>
      <Scroll class="max-h-[280px] rounded-[10px] bg-muted">
        <View class="px-3">
          {files.map((file, index) => (
            <View class={`py-2.5 ${index < files.length - 1 ? "border-b border-border" : ""}`}>
              <ShrinkTo
                file={file}
                index={index}
                name={fileName(file.input)}
                onChange={(side) => change(file, side)}
                onApplyToAll={changed() === file ? () => applyToAll(file) : undefined}
              />
            </View>
          ))}
        </View>
      </Scroll>
    </View>
  );
}

/** RelayVSR, or macOS's own super resolution: faster, with less detail. */
function ModelChoice(props: { model: () => ModelKind; onChange: (model: ModelKind) => void }) {
  const items = () =>
    (["relayvsr", "balanced", "fast"] as const).map((value) => ({
      value,
      title: t(`add.model.${value}`),
      details: [t(`add.modelDetail.${value}`), t(`add.modelCost.${value}`)],
    }));
  return (
    <View class="gap-1">
      <View class="flex-row items-center">
        <Text class="flex-1 text-[13px] text-popover-foreground">{t("add.model")}</Text>
        <Dropdown id="model" items={items} value={props.model} onChange={props.onChange} />
      </View>
      <Text class="text-[11px] leading-4 text-muted-foreground">{t(`add.modelDetail.${props.model()}`)}</Text>
      <Text class="text-[11px] leading-4 text-muted-foreground">{t(`add.modelCost.${props.model()}`)}</Text>
    </View>
  );
}

/** Asks which model and scale `media` are added at, and what to shrink each file to first; the
 * last choices are preselected and these become the next ones. `null` when cancelled. */
async function chooseOptions(media: Probed[]): Promise<Task[] | null> {
  const files = media.map(shrinkable);
  const changed = signal<Shrinkable | null>(null);
  const model = signal<ModelKind>(defaults().model);
  const id = await ask({
    title: t("add.scaleTitle"),
    description: media.length === 1 ? fileName(media[0].input) : t("add.scaleBodyMany", { count: String(media.length) }),
    body: () => (
      <View class="gap-4">
        <ModelChoice model={model} onChange={(value) => model.set(value)} />
        <ShrinkEach files={files} changed={changed} />
      </View>
    ),
    cancel: t("add.cancel"),
    actions: ([2, 4] as const).map((scale) => ({ id: `x${scale}`, label: `×${scale}`, variant: defaults().scale === scale ? "primary" : "secondary" })),
  });
  const scale: Scale | null = id === "x2" ? 2 : id === "x4" ? 4 : null;
  if (!scale) return null;
  return untracked(() => {
    const last = changed();
    // Left alone, a last choice too large to shrink these files stays the default for larger ones.
    setDefaults({ model: model(), scale, ...(last ? { shrinkTo: chosenSide(last) } : {}) });
    return files.map((file) => ({ input: file.input, info: file.info, options: { ...defaults(), shrinkTo: chosenSide(file) } }));
  });
}

async function addPaths(paths: string[]) {
  notice.set("");
  const missing = await missingTools();
  if (missing.length) {
    notice.set(t(missing.includes("relayvsr") ? "notice.missingRelayvsr" : "notice.missingFfmpeg"));
    return;
  }
  const media = paths.filter((p) => isVideo(p) || isImage(p));
  if (media.length < paths.length) notice.set(t("notice.skipped", { count: String(paths.length - media.length) }));
  if (!media.length) return;
  const { probed, failed } = await probeAll(media);
  if (failed.length) notice.set(t("notice.unreadable", { files: failed.map(fileName).join(", ") }));
  if (!probed.length) return;
  const tasks = await chooseOptions(probed);
  if (!tasks) return;
  add(tasks);
  selectedId.set(null);
}

/** The system's open dialog, through AppleScript: TSX's picker gives bytes, not paths. */
async function chooseFiles() {
  const prompt = t("picker.prompt").replace(/"/g, "'");
  const script = [
    `set picked to choose file with prompt "${prompt}" of type {"public.movie", "public.image"} with multiple selections allowed`,
    'set out to ""',
    "repeat with f in picked",
    "set out to out & POSIX path of f & linefeed",
    "end repeat",
    "return out",
  ];
  const result = await process.run("osascript", script.flatMap((line) => ["-e", line]), { timeoutMs: 3_600_000 });
  if (result.code !== 0) return;
  await addPaths(result.stdout.split("\n").filter(Boolean));
}

function status(job: Job, at: number) {
  const s = job.state;
  switch (s.kind) {
    case "queued":
      return modelReady(job.options)
        ? t("job.queued", { time: duration(remaining(job, at)) })
        : t("job.waitingModel", { scale: String(job.options.scale) });
    case "loading":
      if (s.downloaded !== undefined && s.downloaded < 100) return t("job.downloadingModel", { percent: String(s.downloaded) });
      if (!job.info.image) return t("job.loading");
      return s.tiles
        ? t("job.upscalingTiles", { done: String(s.tiles.done), total: String(s.tiles.total), time: duration(remaining(job, at)) })
        : t("job.upscalingImage", { time: duration(remaining(job, at)) });
    case "running":
      return t("job.running", { done: String(s.done), total: String(s.total), fps: fps(s.secondsPerFrame), time: duration(remaining(job, at)) });
    case "done":
      return job.info.image ? t("job.doneImage", { time: duration(s.elapsed) }) : t("job.done", { frames: String(s.frames), time: duration(s.elapsed) });
    case "failed":
      return t("job.failed", { message: s.message });
    case "cancelled":
      return t("job.cancelled");
  }
}

/** The input's size, through the size it is shrunk to first, to the output's. */
function sizes(job: Job) {
  const { width, height } = inputSize(job);
  const shrunk = width === job.info.width ? "" : ` → ${width}×${height}`;
  return `${job.info.width}×${job.info.height}${shrunk} → ${width * job.options.scale}×${height * job.options.scale}`;
}

function Thumbnail(props: { job: () => Job }) {
  const kind = () => props.job().state.kind;
  return (
    <View class="w-16 h-10 rounded-[5px] bg-fill overflow-hidden border border-border">
      {props.job().thumbnail ? (
        <Image src={fileUrl(props.job().thumbnail!)} class="absolute inset-0 object-cover" />
      ) : (
        <View class="flex-1 items-center justify-center">
          <Icon name={props.job().info.image ? "image" : "film"} size={16} />
        </View>
      )}
      {kind() === "done" || kind() === "failed" ? (
        <View class={`absolute right-1 bottom-1 size-4 items-center justify-center rounded-full ${kind() === "done" ? "bg-success" : "bg-destructive"}`}>
          <Icon name={kind() === "done" ? "check" : "x"} size={10} color="primary-foreground" />
        </View>
      ) : null}
    </View>
  );
}

function JobRow(props: { job: () => Job }) {
  const job = props.job;
  const isSelected = () => selected()?.id === job().id;
  const kind = () => job().state.kind;
  const menu = () =>
    [
      { label: t("finished.reveal"), onSelect: () => revealPath(kind() === "done" ? job().output : job().input) },
      kind() === "done" && { label: t("finished.open"), onSelect: () => openPath(job().output) },
      { type: "separator" as const },
      (kind() === "failed" || kind() === "cancelled") && { label: t("job.retry"), onSelect: () => retry(job().id) },
      (kind() === "queued" || kind() === "loading" || kind() === "running") && { label: t("job.cancel"), onSelect: () => cancel(job().id) },
      kind() !== "loading" && kind() !== "running" && { label: t("job.remove"), onSelect: () => remove(job().id) },
    ];
  return (
    <View
      role="button"
      onPress={() => selectedId.set(job().id)}
      onContextMenu={(e) => Menu.popup(menu(), e.pagePosition)}
      class={`rounded-[10px] p-2 gap-2 ${isSelected() ? "bg-sidebar-active" : ""}`}
    >
      <View class="flex-row items-center gap-2.5">
        <Thumbnail job={job} />
        <View class="flex-1 gap-0.5">
          <View class="flex-row items-center gap-1.5">
            <Text class="flex-1 text-[13px] font-semibold line-clamp-1 text-sidebar-foreground">
              {fileName(job().input)}
            </Text>
            <Text class="text-[11px] font-medium tabular-nums text-muted-foreground">{job().options.model === "relayvsr" ? `×${job().options.scale}` : `${modelName(job())} ×${job().options.scale}`}</Text>
          </View>
          <Text class={`text-[11px] tabular-nums line-clamp-1 ${kind() === "failed" ? "text-destructive" : "text-muted-foreground"}`}>
            {status(job(), now())}
          </Text>
        </View>
      </View>
      {kind() === "running" || kind() === "loading" ? <Bar value={progress(job(), now())} height={3} busy={kind() === "loading" && !job().info.image} /> : null}
    </View>
  );
}

function gigabytes(bytes: number) {
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

/** Shown in the sidebar while a model that new or queued tasks need is not on disk. */
function ModelCard(props: { model: Model }) {
  const { scale, state, totalBytes, download, pause } = props.model;
  const fraction = () => {
    const s = state();
    return "done" in s ? (100 * s.done) / totalBytes : 0;
  };
  const title = () => {
    switch (state().kind) {
      case "failed":
        return t("model.failedTitle");
      case "downloading":
      case "verifying":
        return t("model.downloadingTitle");
      case "paused":
        return t("model.pausedTitle");
      default:
        return t("model.needTitle", { scale: String(scale) });
    }
  };
  const line = () => {
    const s = state();
    switch (s.kind) {
      case "checking":
        return t("model.checking");
      case "missing":
        return s.done > 0
          ? t("model.partial", { done: gigabytes(s.done), total: gigabytes(totalBytes) })
          : t("model.needBody", { scale: String(scale), size: gigabytes(totalBytes) });
      case "downloading": {
        const left = s.bytesPerSecond > 0 ? t("model.left", { time: duration((totalBytes - s.done) / s.bytesPerSecond) }) : "";
        return t("model.progress", { done: gigabytes(s.done), total: gigabytes(totalBytes), speed: (s.bytesPerSecond / 1e6).toFixed(0) }) + left;
      }
      case "verifying":
        return t("model.verifying", { file: s.file });
      case "paused":
        return t("model.partial", { done: gigabytes(s.done), total: gigabytes(totalBytes) });
      case "failed":
        return s.message;
      case "ready":
        return "";
    }
  };
  return (
    <View class="mx-2.5 mb-2 rounded-[10px] bg-sidebar-hover p-3 gap-2.5">
      <View class="flex-row items-center gap-2.5">
        <View class={`size-7 items-center justify-center rounded-[7px] ${state().kind === "failed" ? "bg-destructive" : "bg-primary"}`}>
          <Icon name={state().kind === "failed" ? "alert" : "model"} size={15} color="primary-foreground" />
        </View>
        <Text class="flex-1 text-[13px] font-semibold text-foreground">{title()}</Text>
      </View>
      {state().kind === "missing" && fraction() === 0 ? null : (
        <Bar value={fraction()} tone={state().kind === "failed" ? "destructive" : "primary"} />
      )}
      <Text class={`text-[11px] leading-4 ${state().kind === "failed" ? "text-destructive" : "text-muted-foreground"}`}>{line()}</Text>
      {state().kind === "downloading" ? (
        <Button label={t("model.pause")} icon="pause" onPress={pause} />
      ) : state().kind === "missing" ? (
        <Button testID={`model-download-x${scale}`} label={fraction() > 0 ? t("model.resume") : t("model.download", { size: gigabytes(totalBytes) })} icon="download" variant="primary" onPress={download} />
      ) : state().kind === "paused" || state().kind === "failed" ? (
        <Button label={state().kind === "failed" ? t("model.retry") : t("model.resume")} icon={state().kind === "failed" ? "retry" : "play"} variant="primary" onPress={download} />
      ) : null}
    </View>
  );
}

/** Scales new tasks take or queued tasks wait on. */
const neededScales = computed(() => {
  const options = [defaults(), ...jobs().filter((j) => j.state.kind === "queued").map((j) => j.options)];
  return new Set<number>(options.filter((o) => o.model === "relayvsr").map((o) => o.scale));
});

function Sidebar() {
  const finished = () => jobs().filter((j) => j.state.kind === "done" || j.state.kind === "failed" || j.state.kind === "cancelled").length;
  return (
    <View class="w-[300px]">
      <View class="h-[52px] flex-row items-center justify-end pr-2" desktop={{ windowDrag: true }} style={{ paddingLeft: titleBar().left }}>
        <ToolbarButton icon="settings" tooltip={t("settings.title")} testID="open-settings" onPress={() => settingsOpen.set(true)} />
      </View>
      <View class="flex-row items-center gap-2 px-[18px] pt-1 pb-1.5">
        <Text class="flex-1 text-[11px] font-semibold text-muted-foreground">{t("queue.title")}</Text>
        {finished() ? (
          <View role="button" testID="clear-finished" onPress={clearFinished} class="h-5 justify-center rounded-[5px] px-1.5 -mr-1.5 transition-colors duration-100 hover:bg-fill active:bg-fill-hover">
            <Text class="text-[11px] font-medium text-muted-foreground">{t("queue.clear")}</Text>
          </View>
        ) : null}
      </View>
      <Scroll class="flex-1">
        <View class="px-2.5 pb-2 gap-px">
          {() =>
            jobs().length === 0 ? (
              <View class="items-center py-10 gap-1 px-6">
                <Text class="text-[13px] font-medium text-muted-foreground">{t("queue.empty")}</Text>
                <Text class="text-[11px] text-center text-muted-foreground">{t("queue.emptyBody")}</Text>
              </View>
            ) : (
              jobs().map((job) => <JobRow job={() => jobs().find((j) => j.id === job.id) ?? job} />)
            )
          }
        </View>
      </Scroll>
      {models
        .filter((model) => model.state().kind !== "ready" && neededScales().has(model.scale))
        .map((model) => <ModelCard model={model} />)}
      {() => (notice() ? (
        <View role="button" onPress={() => notice.set("")} class="mx-2.5 mb-2 flex-row items-start gap-2 rounded-[10px] bg-destructive-soft px-3 py-2">
          <Icon name="alert" size={14} color="destructive" />
          <Text class="flex-1 text-[11px] text-destructive">{notice()}</Text>
        </View>
      ) : null)}
      <View class="h-9 justify-center px-[18px]">
        <Text class="text-[11px] tabular-nums text-muted-foreground line-clamp-1">
          {() => {
            const left = queueRemaining();
            return left > 0
              ? `${t("queue.left", { time: duration(left) })} · ${t("live.eta", { clock: clock(now() + left * 1000) })}`
              : t("queue.count", { count: String(jobs().length) });
          }}
        </Text>
      </View>
    </View>
  );
}

/** The window's toolbar: what is shown, the tools of the view under it, then adding files. */
function Toolbar(props: { children?: JSX.Element }) {
  const job = selected;
  return (
    <View class="h-[52px] flex-row items-center gap-2 pl-5 pr-2" desktop={{ windowDrag: true }}>
      <View class="flex-1 gap-px pr-2">
        {job() ? (
          <>
            <Text class="text-[13px] font-bold text-foreground line-clamp-1">{fileName(job()!.state.kind === "done" ? job()!.output : job()!.input)}</Text>
            <Text class="text-[11px] text-muted-foreground line-clamp-1">
              {job()!.info.image
                ? `${sizes(job()!)} · ${t("job.image")}`
                : `${sizes(job()!)} · ${t("job.frames", { count: String(job()!.info.frames) })} · ${Math.round(job()!.info.fps * 100) / 100} fps`}
            </Text>
          </>
        ) : (
          <Text class="text-[13px] font-bold text-foreground">Unsquish</Text>
        )}
      </View>
      {props.children}
      <ToolbarButton icon="plus" tooltip={t("toolbar.add")} testID="add-videos" onPress={chooseFiles} />
    </View>
  );
}

function Empty() {
  return (
    <>
      <Toolbar />
      <DropZone />
    </>
  );
}

function DropZone() {
  const encoder = () => t(`encoder.${defaults().encoder}`);
  return (
    <View class="flex-1 px-3 pb-3">
      <View class={`flex-1 items-center justify-center gap-5 rounded-[14px] border-2 transition-colors duration-200 ${dragging() ? "border-primary bg-fill" : "border-transparent"}`}>
        <View class="items-center justify-center" style={{ width: 300, height: 180 }}>
          <View class="absolute inset-0" style={{ backgroundImage: `radial-gradient(closest-side, ${token("glow")}, transparent)` }} />
          <Image
            src={appIcon}
            style={{ width: 112, height: 112, scale: dragging() ? 1.1 : 1, transitionProperty: "transform", transitionTimingFunction: "spring(300, 18)" }}
          />
        </View>
        <View class="items-center gap-2 max-w-[440px]">
          <Text class="text-[22px] font-bold text-foreground">{dragging() ? t("empty.drop") : t("empty.title")}</Text>
          <Text class="text-[13px] leading-5 text-center text-muted-foreground">{t("empty.body")}</Text>
        </View>
        <Button label={t("empty.choose")} variant="primary" size="lg" glass onPress={chooseFiles} />
        <View class="flex-row items-center gap-2">
          <Text class="text-[11px] text-muted-foreground">{encoder()}</Text>
          <Text class="text-[11px] text-primary" onPress={() => settingsOpen.set(true)}>{t("empty.change")}</Text>
        </View>
      </View>
    </View>
  );
}

const shownView = computed(() => {
  const job = selected();
  return job ? `${job.id}:${job.state.kind === "done" ? "done" : "live"}` : "";
});

function Content() {
  return (
    <View class="flex-1 bg-background">
      {() => {
        // Rebuild only when another job or its finished view is shown: a rebuild resets the zoom.
        const [id, view] = shownView().split(":");
        if (!id) return <Empty />;
        return view === "done" ? <Finished /> : <Live />;
      }}
    </View>
  );
}

/** What the upscaled side of a comparison is called. */
function modelName(job: Job) {
  return job.options.model === "relayvsr" ? "RelayVSR" : t(`add.model.${job.options.model}`);
}

/** The latest before/after preview the CLI wrote. */
function Live() {
  const job = () => selected()!;
  const hasPreview = computed(() => job().preview !== null);
  const compare = createCompare({ input: () => job().preview!.input, output: () => job().preview!.output, aspect: () => job().info.width / job().info.height, label: () => modelName(job()) });
  return (
    <>
      <Toolbar>{hasPreview() ? <compare.Tools /> : null}</Toolbar>
      {job().warning && (job().state.kind === "loading" || job().state.kind === "running") ? (
        <View class="flex-row items-center gap-2 bg-warning-soft px-5 py-2 border-b border-border">
          <Icon name="alert" size={14} color="warning" />
          <Text class="flex-1 text-[11px] text-warning">{job().warning!}</Text>
        </View>
      ) : null}
      {hasPreview() ? (
        <compare.Stage />
      ) : (
        <View class="flex-1 items-center justify-center gap-4 bg-canvas">
          {job().thumbnail ? <Image src={fileUrl(job().thumbnail!)} class="w-64 h-36 rounded-lg object-cover" style={{ boxShadow: "0 0 0 0.5px #00000026, 0 12px 32px #00000026" }} /> : null}
          {() => {
            const kind = job().state.kind;
            const stopped = kind === "failed" || kind === "cancelled";
            return (
              <>
                <Text class={`max-w-[440px] text-center text-[13px] leading-5 ${kind === "failed" ? "text-destructive" : "text-muted-foreground"}`}>
                  {kind === "queued"
                    ? t("live.queued")
                    : kind === "loading" || kind === "running"
                      ? job().info.image ? t("live.image") : t("live.waiting")
                      : status(job(), now())}
                </Text>
                {stopped ? <Button label={t("job.retry")} icon="retry" size="lg" glass onPress={() => retry(job().id)} /> : null}
              </>
            );
          }}
        </View>
      )}
    </>
  );
}

const finishedView = signal<"video" | "compare">("video");

function Finished() {
  const job = untracked(() => selected()!);
  // An image compares with its source at full size; a video with the last preview frame.
  const comparing = () => job.info.image || (finishedView() === "compare" && job.preview !== null);
  const compare = createCompare({
    input: () => (job.info.image ? job.input : job.preview!.input),
    output: () => (job.info.image ? job.output : job.preview!.output),
    aspect: () => job.info.width / job.info.height,
    label: () => modelName(job),
    // The finished view's own controls share the toolbar, so the modes give up their labels sooner.
    narrow: () => windowSize().width < 1400,
  });
  return (
    <>
      <Toolbar>
        {job.preview && !job.info.image ? (
          <Segmented
            id="finished-view"
            size="toolbar"
            options={[
              { value: "video" as const, label: t("finished.video") },
              { value: "compare" as const, label: t("finished.compare") },
            ]}
            value={finishedView}
            onChange={(v) => finishedView.set(v)}
          />
        ) : null}
        {comparing() ? <compare.Tools /> : null}
        <Glass class="px-1">
          <ToolbarItem icon="folder" tooltip={t("finished.reveal")} testID="reveal" onPress={() => revealPath(job.output)} />
          <ToolbarItem icon="external" tooltip={t("finished.open")} testID="open-output" onPress={() => openPath(job.output)} />
        </Glass>
      </Toolbar>
      {comparing() ? (
        <compare.Stage />
      ) : (
        <View class="flex-1 bg-black">
          <Video src={fileUrl(job.output)} controls paused class="flex-1" />
        </View>
      )}
    </>
  );
}

function filePaths(uris: string[]) {
  return uris.filter((u) => u.startsWith("file:")).map((u) => decodeURIComponent(new URL(u).pathname));
}

function Main() {
  return (
    <View
      testID="root"
      class="flex-1 flex-row"
      onFileDragEnter={() => dragging.set(true)}
      onFileDragLeave={() => dragging.set(false)}
      onFileDrop={(e) => {
        dragging.set(false);
        addPaths(filePaths(e.uris));
      }}
    >
      <Sidebar />
      <Content />
      <Dialog
        testID="settings"
        open={settingsOpen()}
        animation="fade"
        accessibilityLabel={t("settings.title")}
        onOpenChange={(e) => settingsOpen.set(e.open)}
        backdropClass="bg-[#00000026]"
        class="flex-1 items-center justify-center p-6"
      >
        <Settings />
      </Dialog>
      <Prompt />
    </View>
  );
}

/** The Dock icon shows the running task's progress. */
const dockProgress = computed(() => {
  const job = active();
  if (!job) return null;
  const value = progress(job, now());
  return value > 0 ? { value: value / 100, state: "normal" as const } : { state: "indeterminate" as const };
});

function App() {
  effect(() => {
    Menu.setApplicationMenu([
      {
        label: "Unsquish",
        submenu: [
          { role: "about" },
          { type: "separator" },
          { label: t("menu.settings"), shortcut: "mod+,", onSelect: () => settingsOpen.set(true) },
          { type: "separator" },
          { role: "hide" },
          { role: "hideOthers" },
          { role: "showAll" },
          { type: "separator" },
          { role: "quit" },
        ],
      },
      {
        label: t("menu.file"),
        submenu: [
          { label: t("menu.add"), shortcut: "mod+o", onSelect: chooseFiles },
          { type: "separator" },
          { role: "close" },
        ],
      },
      {
        label: t("menu.edit"),
        submenu: [{ role: "undo" }, { role: "redo" }, { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }],
      },
      { label: t("menu.view"), submenu: [{ role: "toggleFullScreen" }] },
      {
        label: t("menu.window"),
        submenu: [{ role: "minimize" }, { role: "zoom" }, { type: "separator" }, { label: "Unsquish", shortcut: "mod+0", onSelect: () => mainOpen.set(true) }],
      },
    ]);
  });
  return (
    <>
      <Window
        id="main"
        title="Unsquish"
        open={mainOpen()}
        onOpenChange={(e) => mainOpen.set(e.open)}
        defaultSize={{ width: 1320, height: 840 }}
        minSize={{ width: 980, height: 620 }}
        titleBar={{ style: "hidden", height: 52, controlsOffset: { x: 19, y: 19 } }}
        backdrop="sidebar"
        progress={dockProgress()}
        restoreBounds
      >
        <Main />
      </Window>
    </>
  );
}

loadSettings().then(() => {
  models.forEach((model) => model.prepare());
  mount(App);
});
