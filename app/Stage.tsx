import { signal, computed, createMotion, token, View, Text, Image, type JSX } from "nsh";
import { t } from "nsh/i18n";
import { openPath, revealPath } from "nsh/desktop";
import { fileUrl, fit, frameShadow, RADIUS, type Box } from "./frame";
import { glass } from "./glass";
import { dimensions, duration, fps, outputSize } from "./format";
import { Button, Icon, ToolbarItem, type IconName } from "./ui";
import { cancel, modelReady, now, progress, remaining, retry, type Job } from "./queue";

/** The job's own colors behind its frame, softened under the page's. */
export function Ambient(props: { job: () => Job }) {
  // The job changes at every progress event, and what a condition shows is built anew whenever what
  // it reads changes: read straight from the job, the backdrop would fade in again each time.
  const src = computed(() => props.job().ambient);
  return (
    <View class="absolute inset-0 overflow-hidden bg-canvas" style={{ pointerEvents: "none" }}>
      {src() ? <Backdrop src={fileUrl(src()!)} /> : null}
    </View>
  );
}

function Backdrop(props: { src: string }) {
  const arrival = createMotion({ enter: "fadeIn", duration: 500 });
  return (
    <View class="absolute inset-0" style={arrival.style}>
      <Image src={props.src} class="absolute inset-0 object-cover" />
      <View class="absolute inset-0 bg-stage-wash" />
    </View>
  );
}

/** Where a zoomed frame runs under the toolbar, it blurs away rather than ending at a line. */
export function ScrollEdge(props: { on: () => boolean }) {
  const fade = "linear-gradient(to bottom, black 45%, transparent)";
  return (
    <View class="absolute left-0 right-0 top-0 h-[76px] transition-opacity duration-200" style={{ pointerEvents: "none", opacity: props.on() ? 1 : 0, backdropFilter: "blur(20px)", maskImage: fade }}>
      <View class="flex-1 bg-stage-edge" />
    </View>
  );
}

/** One thing in the place a job's frame keeps from the queue to its result. */
export function Framed(props: { job: () => Job; children: JSX.Element }) {
  const size = signal({ width: 0, height: 0 });
  const box = computed<Box>(() => fit(size(), props.job().info.width / props.job().info.height));
  return (
    <View class="flex-1" onLayout={(e) => size.set({ width: e.bounds.size.width, height: e.bounds.size.height })}>
      <View
        class="absolute overflow-hidden bg-fill"
        style={{ left: box().left, top: box().top, width: box().width, height: box().height, borderRadius: RADIUS, boxShadow: frameShadow() }}
      >
        {props.children}
      </View>
    </View>
  );
}

/** What the dock says of a job: how far it is (`null`: not known yet), and what can be done next. */
interface Report {
  glyph: "ring" | IconName;
  tone: "primary" | "success" | "destructive" | "muted-foreground";
  percent?: number | null;
  title: string;
  detail?: string;
  actions: "cancel" | "open" | "retry";
}

function report(job: Job, at: number): Report {
  const s = job.state;
  const left = () => t("queue.left", { time: duration(remaining(job, at)) });
  switch (s.kind) {
    case "queued":
      return modelReady(job.options)
        ? { glyph: "clock", tone: "muted-foreground", title: t("dock.queued"), detail: t("dock.takes", { time: duration(remaining(job, at)) }), actions: "cancel" }
        : { glyph: "download", tone: "muted-foreground", title: t("job.waitingModel", { scale: String(job.options.scale) }), actions: "cancel" };
    case "loading": {
      const working = { glyph: "ring", tone: "primary", actions: "cancel" } as const;
      if (s.downloaded !== undefined && s.downloaded < 100) return { ...working, percent: s.downloaded, title: t("dock.downloading") };
      if (!job.info.image) return { ...working, percent: null, title: t("job.loading"), detail: left() };
      const detail = s.tiles ? t("dock.tiles", { done: String(s.tiles.done), total: String(s.tiles.total) }) : t("live.image");
      return { ...working, percent: progress(job, at), title: left(), detail };
    }
    case "running":
      return {
        glyph: "ring", tone: "primary", percent: progress(job, at), title: left(), actions: "cancel",
        detail: t("dock.frames", { done: String(s.done), total: String(s.total), fps: fps(s.secondsPerFrame) }),
      };
    case "done":
      return { glyph: "check", tone: "success", title: t("dock.done"), detail: t("dock.result", { size: dimensions(outputSize(job)), time: duration(s.elapsed) }), actions: "open" };
    case "failed":
      return { glyph: "alert", tone: "destructive", title: t("dock.failed"), detail: s.message, actions: "retry" };
    case "cancelled":
      return { glyph: "x", tone: "muted-foreground", title: t("job.cancelled"), actions: "retry" };
  }
}

/** An arc of progress; it breathes while there is none to show. */
function Ring(props: { percent: number | null }) {
  const turn = () => `${props.percent ?? 25}%`;
  return (
    <View
      class={`size-7 rounded-full ${props.percent === null ? "animate-pulse motion-reduce:animate-none" : ""}`}
      style={{
        backgroundImage: `conic-gradient(${token("primary")} 0%, ${token("primary")} ${turn()}, ${token("track")} ${turn()}, ${token("track")} 100%)`,
        maskImage: "radial-gradient(closest-side, transparent 74%, black 78%)",
      }}
    />
  );
}

const discs = { primary: "bg-primary", success: "bg-success", destructive: "bg-destructive", "muted-foreground": "bg-fill-hover" };

/** A state's glyph, popping in as the state changes. */
function Glyph(props: { name: IconName; tone: Report["tone"] }) {
  const arrival = createMotion({ enter: "popIn" });
  return (
    <View class={`size-7 items-center justify-center rounded-full ${discs[props.tone]}`} style={arrival.style}>
      <Icon name={props.name} size={15} color={props.tone === "muted-foreground" ? "foreground" : "primary-foreground"} />
    </View>
  );
}

/** The job's state and what to do next, on one glass capsule that stays put from the queue to the result. */
export function Dock(props: { job: () => Job }) {
  const shown = () => report(props.job(), now());
  const glyph = computed(() => shown().glyph);
  const actions = computed(() => shown().actions);
  const id = props.job().id;
  return (
    <View class="absolute left-5 right-5 bottom-5 items-center" style={{ pointerEvents: "box-none" }}>
      <View testID="dock" class="h-14 max-w-full flex-row items-center gap-3 rounded-full pl-3.5 pr-2.5" style={glass("panel")}>
        {() => (glyph() === "ring" ? <Ring percent={shown().percent ?? null} /> : <Glyph name={glyph() as IconName} tone={shown().tone} />)}
        {typeof shown().percent === "number" ? (
          <Text class="min-w-[50px] text-[20px] font-semibold tracking-tight tabular-nums text-foreground">{`${Math.floor(shown().percent!)}%`}</Text>
        ) : null}
        <View class="shrink min-w-[132px] max-w-[420px] pr-3">
          <Text class="text-[13px] font-semibold tabular-nums text-foreground line-clamp-1">{shown().title}</Text>
          {shown().detail ? <Text class="text-[11px] tabular-nums text-muted-foreground line-clamp-2">{shown().detail}</Text> : null}
        </View>
        {() => {
          switch (actions()) {
            case "cancel":
              return <ToolbarItem icon="x" tooltip={t("job.cancel")} testID="cancel-job" filled onPress={() => cancel(id)} />;
            case "open":
              return (
                <View class="flex-row items-center gap-1.5">
                  <ToolbarItem icon="external" tooltip={t("finished.open")} testID="open-output" filled onPress={() => openPath(props.job().output)} />
                  <Button label={t("finished.reveal")} variant="primary" size="lg" testID="reveal" onPress={() => revealPath(props.job().output)} />
                </View>
              );
            case "retry":
              return <Button label={t("job.retry")} icon="retry" variant="primary" size="lg" testID="retry-job" onPress={() => retry(id)} />;
          }
        }}
      </View>
    </View>
  );
}
