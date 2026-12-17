import { mount, signal, computed, untracked, View, Text, Scroll, Video } from "nsh";
import { Compare, fileUrl } from "./Compare";
import { weights, totalBytes, download, pause, prepare } from "./weights";
import { Progress, Select } from "nsh/base";
import { openPath, revealPath } from "nsh/desktop";
import process from "process";
import {
  jobs, now, active, queueRemaining, remaining, add, remove, cancel, retry, clearFinished, setOptions,
  type Job, type Options, type Scale, type Encoder, type Decoder, type Preview,
} from "./queue";

const VIDEO_EXTENSIONS = ["mp4", "mov", "m4v", "mkv", "webm", "avi"];

const encoders: { value: Encoder; title: string }[] = [
  { value: "hevc-videotoolbox", title: "HEVC · VideoToolbox 硬體編碼" },
  { value: "h264-videotoolbox", title: "H.264 · VideoToolbox 硬體編碼" },
  { value: "x264", title: "H.264 · x264 軟體編碼（檔案較大）" },
];
const decoders: { value: Decoder; title: string }[] = [
  { value: "videotoolbox", title: "VideoToolbox 硬體解碼" },
  { value: "software", title: "軟體解碼" },
];

const defaults = signal<Options>({ scale: 4, encoder: "hevc-videotoolbox", decoder: "videotoolbox" });
const selectedId = signal<string | null>(null);
const notice = signal("");

const selected = computed(() => {
  const list = jobs();
  return list.find((j) => j.id === selectedId()) ?? active() ?? list[list.length - 1] ?? null;
});

function duration(seconds: number) {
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

async function addPaths(paths: string[]) {
  const videos = paths.filter((p) => VIDEO_EXTENSIONS.includes(p.split(".").pop()?.toLowerCase() ?? ""));
  if (videos.length < paths.length) notice.set(`略過 ${paths.length - videos.length} 個不是影片的檔案`);
  const failed = await add(videos, defaults());
  if (failed.length) notice.set(`讀不到：${failed.map(fileName).join("、")}`);
}

/** The system's open dialog, through AppleScript: TSX's picker gives bytes, not paths. */
async function chooseFiles() {
  const script = [
    'set picked to choose file with prompt "選擇要放大的影片" of type {"public.movie"} with multiple selections allowed',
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

function Segmented<T extends string | number>(props: {
  id: string;
  options: { value: T; label: string }[];
  value: () => T;
  onChange: (value: T) => void;
  disabled?: () => boolean;
}) {
  return (
    <View class="flex-row rounded-md bg-muted p-0.5 gap-0.5">
      {props.options.map((option) => (
        <View
          role="button"
          testID={`${props.id}-${option.value}`}
          onPress={() => !props.disabled?.() && props.onChange(option.value)}
          class={`rounded-[5px] px-2.5 py-1 ${props.value() === option.value ? "bg-background shadow-sm" : "hover:bg-accent"}`}
        >
          <Text
            class={`text-xs ${props.value() === option.value ? "text-foreground font-medium" : "text-muted-foreground"}`}
          >
            {option.label}
          </Text>
        </View>
      ))}
    </View>
  );
}

function Dropdown<T extends string>(props: {
  id: string;
  items: { value: T; title: string }[];
  value: () => T;
  onChange: (value: T) => void;
}) {
  return (
    <Select
      testID={props.id}
      items={props.items}
      value={props.value()}
      onChange={(e) => e.value && props.onChange(e.value as T)}
      class="flex-1"
      trigger={
        <View class="flex-row items-center rounded-md border border-input bg-background px-2.5 py-1.5 hover:bg-accent">
          <Text class="flex-1 text-xs text-foreground">{props.items.find((i) => i.value === props.value())?.title}</Text>
          <Text class="text-[10px] text-muted-foreground">▼</Text>
        </View>
      }
      popupClass="rounded-md border border-border bg-popover p-1 shadow-md"
      itemClass="rounded-[5px] px-2.5 py-1.5 text-xs text-popover-foreground focus:bg-accent selected:font-medium"
    />
  );
}

function Action(props: { label: string; onPress: () => void; primary?: boolean }) {
  return (
    <View
      role="button"
      onPress={props.onPress}
      class={`rounded-md px-3 py-1.5 ${props.primary ? "bg-primary active:bg-primary/90" : "bg-secondary hover:bg-accent"}`}
    >
      <Text class={`text-xs font-medium ${props.primary ? "text-primary-foreground" : "text-secondary-foreground"}`}>
        {props.label}
      </Text>
    </View>
  );
}

const scales: { value: Scale; label: string }[] = [
  { value: 2, label: "x2" },
  { value: 4, label: "x4" },
];

/** Processing speed, from seconds per frame. */
function fps(secondsPerFrame: number) {
  const rate = 1 / Math.max(secondsPerFrame, 1e-6);
  return `${rate < 10 ? rate.toFixed(2) : rate.toFixed(1)} fps`;
}

function status(job: Job, at: number) {
  const s = job.state;
  switch (s.kind) {
    case "queued":
      return weights().kind === "ready" ? `等待中 · 預估 ${duration(remaining(job, at))}` : "等待模型下載完成";
    case "loading":
      return "載入模型中…";
    case "running":
      return `${s.done} / ${s.total} 幀 · ${fps(s.secondsPerFrame)} · 剩 ${duration(remaining(job, at))}`;
    case "done":
      return `完成 · ${s.frames} 幀，用時 ${duration(s.elapsed)}（平均 ${fps(s.elapsed / Math.max(1, s.frames))}）`;
    case "failed":
      return `失敗：${s.message}`;
    case "cancelled":
      return "已取消";
  }
}

function progress(job: Job) {
  const s = job.state;
  if (s.kind === "running") return (100 * s.done) / Math.max(1, s.total);
  return s.kind === "done" ? 100 : 0;
}

function JobRow(props: { job: () => Job }) {
  const job = props.job;
  const isSelected = () => selected()?.id === job().id;
  const kind = () => job().state.kind;
  return (
    <View
      role="button"
      onPress={() => selectedId.set(job().id)}
      class={`rounded-lg px-3 py-2.5 gap-1.5 ${isSelected() ? "bg-accent" : "hover:bg-muted"}`}
    >
      <View class="flex-row items-center gap-2">
        <Text class="flex-1 text-sm font-medium text-foreground line-clamp-1">
          {() => fileName(job().input)}
        </Text>
        {() =>
          kind() === "queued" ? (
            <Segmented id={`scale-${job().id}`} options={scales} value={() => job().options.scale} onChange={(scale) => setOptions(job().id, { scale })} />
          ) : (
            <Text class="text-xs text-muted-foreground">x{job().options.scale}</Text>
          )
        }
      </View>
      <Text class="text-xs text-muted-foreground">
        {() => `${job().info.width}×${job().info.height} → ${job().info.width * job().options.scale}×${job().info.height * job().options.scale} · ${job().info.frames} 幀`}
      </Text>
      {() => (kind() === "running" || kind() === "loading" ? <Progress value={progress(job())} indeterminate={kind() === "loading"} class="h-1" trackClass="bg-muted rounded-full h-1" indicatorClass="bg-primary rounded-full h-1" /> : null)}
      <View class="flex-row items-center gap-2">
        <Text
          class={`flex-1 text-xs ${kind() === "failed" ? "text-destructive" : "text-muted-foreground"} line-clamp-2`}
        >
          {() => status(job(), now())}
        </Text>
        {() => {
          switch (kind()) {
            case "queued":
            case "loading":
            case "running":
              return <Action label="取消" onPress={() => cancel(job().id)} />;
            case "failed":
            case "cancelled":
              return (
                <View class="flex-row gap-1.5">
                  <Action label="重試" onPress={() => retry(job().id)} />
                  <Action label="移除" onPress={() => remove(job().id)} />
                </View>
              );
            case "done":
              return <Action label="移除" onPress={() => remove(job().id)} />;
          }
        }}
      </View>
    </View>
  );
}

function gigabytes(bytes: number) {
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

/** Shown until the model is on disk: the download's progress, and pause or resume. */
function WeightsCard() {
  const state = weights;
  const progress = () => {
    const s = state();
    return s.kind === "downloading" || s.kind === "paused" || s.kind === "failed" || s.kind === "missing" ? (100 * s.done) / totalBytes : 100;
  };
  const line = () => {
    const s = state();
    switch (s.kind) {
      case "checking":
        return "檢查模型中…";
      case "missing":
        return s.done > 0
          ? `已下載 ${gigabytes(s.done)} / ${gigabytes(totalBytes)}，可以接著下載`
          : `放大影片需要 RelayVSR 模型，共 ${gigabytes(totalBytes)}，從 Hugging Face 下載一次後存在本機。`;
      case "downloading": {
        const left = s.bytesPerSecond > 0 ? ` · 剩 ${duration((totalBytes - s.done) / s.bytesPerSecond)}` : "";
        return `${gigabytes(s.done)} / ${gigabytes(totalBytes)} · ${(s.bytesPerSecond / 1e6).toFixed(0)} MB/s${left}`;
      }
      case "verifying":
        return `驗證 ${s.file}…`;
      case "paused":
        return `已暫停 · ${gigabytes(s.done)} / ${gigabytes(totalBytes)}`;
      case "failed":
        return s.message;
      case "ready":
        return "";
    }
  };
  return (
    <View class="rounded-lg border border-sidebar-border bg-background p-3 gap-2">
      <View class="flex-row items-center gap-2">
        <Text class="flex-1 text-sm font-medium text-foreground">
          {state().kind === "failed" ? "模型下載失敗" : state().kind === "missing" ? "需要下載模型" : "下載 RelayVSR 模型"}
        </Text>
        {state().kind === "downloading" ? (
          <Action label="暫停" onPress={pause} />
        ) : state().kind === "missing" ? (
          <Action label={`下載 ${gigabytes(totalBytes)}`} primary onPress={download} />
        ) : state().kind === "paused" || state().kind === "failed" ? (
          <Action label={state().kind === "failed" ? "重試" : "繼續"} primary onPress={download} />
        ) : null}
      </View>
      {state().kind === "missing" && progress() === 0 ? null : <Progress value={progress()} indeterminate={state().kind === "checking" || state().kind === "verifying"} class="h-1" trackClass="bg-muted rounded-full h-1" indicatorClass="bg-primary rounded-full h-1" />}
      <Text class={`text-xs ${state().kind === "failed" ? "text-destructive" : "text-muted-foreground"}`}>{line()}</Text>
      <Text class="text-[11px] text-muted-foreground">存在「應用程式支援」資料夾。任務可以先加入，模型就緒後會自動開始。</Text>
    </View>
  );
}

function Sidebar() {
  return (
    <View class="w-[420px] border-r border-border bg-sidebar">
      <View class="px-4 pt-4 pb-3 gap-3 border-b border-sidebar-border">
        <View class="flex-row items-center">
          <Text class="flex-1 text-lg font-semibold text-sidebar-foreground">Unsquish</Text>
          <Action label="加入影片…" primary onPress={chooseFiles} />
        </View>
        <View class="gap-2">
          <View class="flex-row items-center gap-3">
            <Text class="w-10 text-xs text-muted-foreground">倍率</Text>
            <Segmented id="scale" options={scales} value={() => defaults().scale} onChange={(scale) => defaults.update((d) => ({ ...d, scale }))} />
          </View>
          <View class="flex-row items-center gap-3">
            <Text class="w-10 text-xs text-muted-foreground">編碼</Text>
            <Dropdown id="encoder" items={encoders} value={() => defaults().encoder} onChange={(encoder) => defaults.update((d) => ({ ...d, encoder }))} />
          </View>
          <View class="flex-row items-center gap-3">
            <Text class="w-10 text-xs text-muted-foreground">解碼</Text>
            <Dropdown id="decoder" items={decoders} value={() => defaults().decoder} onChange={(decoder) => defaults.update((d) => ({ ...d, decoder }))} />
          </View>
        </View>
        {weights().kind !== "ready" ? <WeightsCard /> : null}
        {() => (notice() ? <Text class="text-xs text-destructive" onPress={() => notice.set("")}>{notice()}</Text> : null)}
      </View>
      <Scroll class="flex-1">
        <View class="p-2 gap-1">
          {() =>
            jobs().length === 0 ? (
              <View class="items-center py-16 gap-1">
                <Text class="text-sm text-muted-foreground">把影片拖進視窗，或按「加入影片…」</Text>
                <Text class="text-xs text-muted-foreground">任務依序處理，輸出存在原檔旁</Text>
              </View>
            ) : (
              jobs().map((job) => <JobRow job={() => jobs().find((j) => j.id === job.id) ?? job} />)
            )
          }
        </View>
      </Scroll>
      <View class="px-4 py-3 border-t border-sidebar-border flex-row items-center gap-2">
        <Text class="flex-1 text-xs text-muted-foreground">
          {() => {
            const left = queueRemaining();
            return left > 0 ? `全部完成約 ${clock(now() + left * 1000)} · 剩 ${duration(left)}` : `${jobs().length} 個任務`;
          }}
        </Text>
        <Action label="清除已完成" onPress={clearFinished} />
      </View>
    </View>
  );
}

const shownView = computed(() => {
  const job = selected();
  return job ? `${job.id}:${job.state.kind === "done" ? "done" : "live"}` : "";
});

function PreviewPane() {
  return (
    <View class="flex-1 bg-background">
      {() => {
        // Rebuild only when another job or its finished view is shown: a rebuild resets the zoom.
        const [id, view] = shownView().split(":");
        if (!id) {
          return (
            <View class="flex-1 items-center justify-center">
              <Text class="text-sm text-muted-foreground">選一個任務看預覽</Text>
            </View>
          );
        }
        return view === "done" ? <Finished /> : <Live />;
      }}
    </View>
  );
}

/** The latest before/after preview the CLI wrote, or one the user held to look at. */
function Live() {
  const job = () => selected()!;
  const held = signal<Preview | null>(null);
  const shown = () => held() ?? job().preview;
  const hasPreview = computed(() => shown() !== null);
  return (
    <View class="flex-1 p-4 gap-3">
      <View class="flex-row items-center gap-2">
        <Text class="flex-1 text-sm font-medium text-foreground line-clamp-1">{fileName(job().input)}</Text>
        {shown() ? <Text class="text-xs text-muted-foreground">{`第 ${shown()!.frame} 幀`}</Text> : null}
        {job().preview ? <Action label={held() ? "繼續更新" : "暫停更新"} onPress={() => held.set(held() ? null : job().preview)} /> : null}
      </View>
      {hasPreview() ? (
        <Compare input={() => shown()!.input} output={() => shown()!.output} aspect={() => job().info.width / job().info.height} />
      ) : (
        <View class="flex-1 items-center justify-center rounded-lg bg-muted">
          <Text class="text-sm text-muted-foreground">
            {job().state.kind === "queued" ? "排隊中，開始處理後會顯示即時預覽" : job().state.kind === "loading" || job().state.kind === "running" ? "等待第一幀…" : "沒有預覽"}
          </Text>
        </View>
      )}
    </View>
  );
}

const finishedView = signal<"video" | "compare">("video");

function Finished() {
  const job = untracked(() => selected()!);
  return (
    <View class="flex-1 p-4 gap-3">
      <View class="flex-row items-center gap-2">
        <Text class="flex-1 text-sm font-medium text-foreground line-clamp-1">{fileName(job.output)}</Text>
        {job.preview ? (
          <Segmented
            id="finished-view"
            options={[
              { value: "video", label: "影片" },
              { value: "compare", label: "對照" },
            ]}
            value={finishedView}
            onChange={(v) => finishedView.set(v as "video" | "compare")}
          />
        ) : null}
        <Action label="在 Finder 中顯示" onPress={() => revealPath(job.output)} />
        <Action label="開啟" onPress={() => openPath(job.output)} />
      </View>
      {finishedView() === "compare" && job.preview ? (
        <Compare input={() => job.preview!.input} output={() => job.preview!.output} aspect={() => job.info.width / job.info.height} />
      ) : (
        <Video src={fileUrl(job.output)} controls paused class="flex-1 rounded-lg bg-black" />
      )}
    </View>
  );
}

function App() {
  return (
    <View
      testID="root"
      class="flex-1 flex-row bg-background"
      onFileDrop={(e) => addPaths(e.uris.filter((u) => u.startsWith("file:")).map((u) => decodeURIComponent(new URL(u).pathname)))}
    >
      <Sidebar />
      <PreviewPane />
    </View>
  );
}

prepare();
mount(App);
