import { mount, signal, computed, untracked, effect, token, View, Text, Image, Scroll, Video, type JSX } from "nsh";
import { t } from "nsh/i18n";
import { Window, Menu, Application, openPath, revealPath, titleBar } from "nsh/desktop";
import process from "process";
import { createCompare, fileUrl } from "./Compare";
import { missingTools } from "./tools";
import { Settings } from "./Settings";
import { Icon, Button, ToolbarButton, Segmented, Bar, compact } from "./ui";
import { models, modelOf, type Model } from "./weights";
import { defaults, setDefaults, settingsOpen, loadSettings } from "./preferences";
import appIcon from "./icon/AppIcon.png";
import {
  jobs, now, active, queueRemaining, remaining, progress, add, remove, cancel, retry, clearFinished, setOptions, isImage, isVideo,
  type Job, type Scale, type Preview,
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

const scales: { value: Scale; label: string }[] = [
  { value: 2, label: "×2" },
  { value: 4, label: "×4" },
];

async function addPaths(paths: string[]) {
  notice.set("");
  const missing = await missingTools();
  if (missing.length) {
    notice.set(t(missing.includes("relayvsr") ? "notice.missingRelayvsr" : "notice.missingFfmpeg"));
    return;
  }
  const media = paths.filter((p) => isVideo(p) || isImage(p));
  if (media.length < paths.length) notice.set(t("notice.skipped", { count: String(paths.length - media.length) }));
  const failed = await add(media, defaults());
  if (failed.length) notice.set(t("notice.unreadable", { files: failed.map(fileName).join(", ") }));
  if (media.length > failed.length) selectedId.set(null);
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
      return modelOf(job.options.scale).state().kind === "ready"
        ? t("job.queued", { time: duration(remaining(job, at)) })
        : t("job.waitingModel", { scale: String(job.options.scale) });
    case "loading":
      return job.info.image ? t("job.upscalingImage", { time: duration(remaining(job, at)) }) : t("job.loading");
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

function outputSize(job: Job) {
  return `${job.info.width * job.options.scale}×${job.info.height * job.options.scale}`;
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
          <View class={`flex-row items-center gap-1.5 ${kind() === "queued" ? "min-h-6" : ""}`}>
            <Text class="flex-1 text-[13px] font-semibold line-clamp-1 text-sidebar-foreground">
              {fileName(job().input)}
            </Text>
            {kind() === "queued" && isSelected() ? (
              <Segmented id={`scale-${job().id}`} options={scales} value={() => job().options.scale} onChange={(scale) => setOptions(job().id, { scale })} />
            ) : (
              <Text class="text-[11px] font-medium tabular-nums text-muted-foreground">{`×${job().options.scale}`}</Text>
            )}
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
const neededScales = computed(() => new Set<number>([defaults().scale, ...jobs().filter((j) => j.state.kind === "queued").map((j) => j.options.scale)]));

function Sidebar() {
  const finished = () => jobs().filter((j) => j.state.kind === "done" || j.state.kind === "failed" || j.state.kind === "cancelled").length;
  return (
    <View class="w-[300px]">
      <View class="h-[52px] flex-row items-center justify-end pr-2" desktop={{ windowDrag: true }} style={{ paddingLeft: titleBar().left }}>
        <ToolbarButton icon="settings" tooltip={t("settings.title")} testID="open-settings" onPress={() => settingsOpen.set(true)} />
      </View>
      <View class="flex-row items-center gap-2 px-[18px] pt-1 pb-1.5">
        <Text class="flex-1 text-[11px] font-semibold text-muted-foreground">{t("queue.title")}</Text>
        {jobs().length ? <Text class="text-[11px] font-medium tabular-nums text-muted-foreground">{String(jobs().length)}</Text> : null}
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
      <View class="pl-[18px] pr-2.5 pb-3 pt-2 flex-row items-center gap-2 min-h-[52px]">
        {() => {
          const left = queueRemaining();
          return left > 0 ? (
            <View class="flex-1 gap-px">
              <Text class="text-[11px] text-muted-foreground">{t("queue.finishLabel")}</Text>
              <View class="flex-row items-baseline gap-1.5">
                <Text class="text-[13px] font-semibold tabular-nums text-foreground">{t("queue.finishAt", { clock: clock(now() + left * 1000) })}</Text>
                <Text class="text-[11px] tabular-nums text-muted-foreground">{t("queue.left", { time: duration(left) })}</Text>
              </View>
            </View>
          ) : (
            <Text class="flex-1 text-[11px] text-muted-foreground">{t("queue.count", { count: String(jobs().length) })}</Text>
          );
        }}
        {finished() ? <Button label={t("queue.clear")} variant="ghost" onPress={clearFinished} /> : null}
      </View>
    </View>
  );
}

/** The window's toolbar: what is shown, the tools of the view under it, then what new tasks take. */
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
                ? `${job()!.info.width}×${job()!.info.height} → ${outputSize(job()!)} · ${t("job.image")}`
                : `${job()!.info.width}×${job()!.info.height} → ${outputSize(job()!)} · ${t("job.frames", { count: String(job()!.info.frames) })} · ${Math.round(job()!.info.fps * 100) / 100} fps`}
            </Text>
          </>
        ) : (
          <Text class="text-[13px] font-bold text-foreground">Unsquish</Text>
        )}
      </View>
      {props.children}
      <Segmented id="scale" size="toolbar" options={scales} value={() => defaults().scale} onChange={(scale) => setDefaults({ scale })} tooltip={t("toolbar.scaleTip")} />
      <ToolbarButton icon="plus" tooltip={t("toolbar.add")} testID="add-videos" onPress={chooseFiles} />
    </View>
  );
}

/** The strip under the toolbar: the shown task's state on the left, what to do with it on the right. */
function StatusBar(props: { children: JSX.Element }) {
  return <View class="h-10 flex-row items-center gap-2 pl-5 pr-3 border-b border-border">{props.children}</View>;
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
        <Button label={t("empty.choose")} variant="primary" size="lg" onPress={chooseFiles} />
        <View class="flex-row items-center gap-2">
          <Text class="text-[11px] text-muted-foreground">{`×${defaults().scale} · ${encoder()}`}</Text>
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

function Stat(props: { icon: "gauge" | "clock" | "film"; text: string }) {
  return (
    <View class="flex-row items-center gap-1.5">
      <Icon name={props.icon} size={13} />
      <Text class="text-[11px] tabular-nums text-muted-foreground">{props.text}</Text>
    </View>
  );
}

/** The latest before/after preview the CLI wrote, or one the user held to look at. */
function Live() {
  const job = () => selected()!;
  const held = signal<Preview | null>(null);
  const shown = () => held() ?? job().preview;
  const hasPreview = computed(() => shown() !== null);
  const compare = createCompare({ input: () => shown()!.input, output: () => shown()!.output, aspect: () => job().info.width / job().info.height });
  return (
    <>
      <Toolbar>{hasPreview() ? <compare.Tools /> : null}</Toolbar>
      <StatusBar>
        {() => {
          const s = job().state;
          if (s.kind !== "running") return <Text class="flex-1 text-[11px] text-muted-foreground">{status(job(), now())}</Text>;
          const left = remaining(job(), now());
          return (
            <View class="flex-1 flex-row items-center gap-4">
              <View class="flex-row items-center gap-2.5">
                <Text class="text-[13px] font-semibold tabular-nums text-foreground">{`${Math.floor(progress(job(), now()))}%`}</Text>
                <View class="w-36">
                  <Bar value={progress(job(), now())} />
                </View>
              </View>
              <Stat icon="film" text={`${s.done} / ${s.total}`} />
              <Stat icon="gauge" text={fps(s.secondsPerFrame)} />
              <Stat icon="clock" text={compact() ? t("queue.left", { time: duration(left) }) : `${t("queue.left", { time: duration(left) })} · ${t("live.eta", { clock: clock(now() + left * 1000) })}`} />
            </View>
          );
        }}
        {shown() ? <Text class="text-[11px] tabular-nums text-muted-foreground">{t("live.frame", { frame: String(shown()!.frame) })}</Text> : null}
        {job().preview ? (
          <Button label={held() ? t("live.resume") : t("live.hold")} icon={held() ? "play" : "pause"} onPress={() => held.set(held() ? null : job().preview)} />
        ) : null}
      </StatusBar>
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
          <Text class="text-[13px] text-muted-foreground">
            {job().state.kind === "queued"
              ? t("live.queued")
              : job().state.kind === "loading" || job().state.kind === "running"
                ? job().info.image ? t("live.image") : t("live.waiting")
                : t("live.none")}
          </Text>
        </View>
      )}
    </>
  );
}

const finishedView = signal<"video" | "compare">("video");

function Finished() {
  const job = untracked(() => selected()!);
  const s = job.state.kind === "done" ? job.state : null;
  // An image compares with its source at full size; a video with the last preview frame.
  const comparing = () => job.info.image || (finishedView() === "compare" && job.preview !== null);
  const compare = createCompare({
    input: () => (job.info.image ? job.input : job.preview!.input),
    output: () => (job.info.image ? job.output : job.preview!.output),
    aspect: () => job.info.width / job.info.height,
  });
  return (
    <>
      <Toolbar>{comparing() ? <compare.Tools /> : null}</Toolbar>
      <StatusBar>
        <View class="flex-1 flex-row items-center gap-4">
          <View class="flex-row items-center gap-1.5">
            <Icon name="check" size={13} color="success" />
            <Text class="text-[13px] font-semibold text-foreground">{t("finished.badge")}</Text>
          </View>
          {s ? <Stat icon="clock" text={duration(s.elapsed)} /> : null}
          {s && !job.info.image ? <Stat icon="gauge" text={fps(s.elapsed / Math.max(1, s.frames))} /> : null}
        </View>
        {job.preview && !job.info.image ? (
          <Segmented
            id="finished-view"
            options={[
              { value: "video" as const, label: t("finished.video") },
              { value: "compare" as const, label: t("finished.compare") },
            ]}
            value={finishedView}
            onChange={(v) => finishedView.set(v)}
          />
        ) : null}
        <Button label={t("finished.reveal")} icon="folder" onPress={() => revealPath(job.output)} />
        <Button label={t("finished.open")} icon="external" onPress={() => openPath(job.output)} />
      </StatusBar>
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
      <Window
        id="settings"
        title={t("settings.title")}
        open={settingsOpen()}
        onOpenChange={(e) => settingsOpen.set(e.open)}
        defaultSize={{ width: 640, height: 560 }}
        minSize={{ width: 640, height: 480 }}
        titleBar={{ style: "hidden", height: 52, controlsOffset: { x: 19, y: 19 } }}
        backdrop="window"
        minimizable={false}
        maximizable={false}
        closeOnEscape
        defaultPosition="center"
      >
        <Settings />
      </Window>
    </>
  );
}

loadSettings().then(() => {
  models.forEach((model) => model.prepare());
  mount(App);
});
