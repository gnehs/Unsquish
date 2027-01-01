import { signal, computed, token, View, Text, Image, Scroll, type JSX, type ImageAsset, type ScrollRef, type ScrollEvent, type Point } from "nsh";
import { t } from "nsh/i18n";
import { fileUrl, fit, frameShadow, middle, RADIUS, type Box } from "./frame";
import { glass } from "./glass";
import { glide, hold } from "./motion";
import { ScrollEdge } from "./Stage";
import { Segmented, compact, icons } from "./ui";

export type CompareMode = "split" | "swipe";

/** Shared by every job, so the view stays as the user left it. */
export const mode = signal<CompareMode>("swipe");
const swipe = signal(0.5);
/** Where the user left the divider, which is where an unveiling ends. */
let swipeRest = 0.5;
/** The jobs whose result has been shown: the divider draws the first look at each across its frame. */
const unveiled = new Set<string>();

const MAX_ZOOM = 12;
/** How much one mouse wheel notch zooms. */
const WHEEL_STEP = 1.15;

/** A label pinned inside a corner of the frame's unzoomed box. It sits over the pane, so it keeps its size as the frame zooms. */
function Badge(props: { text: string; side: "left" | "right"; accent?: boolean; box: () => Box }) {
  const inset = () => {
    const box = props.box();
    return props.side === "left" ? { left: box.left + 10, top: box.top + 10 } : { right: box.left + 10, top: box.top + 10 };
  };
  return (
    <View
      class="absolute rounded-full px-2.5 py-1"
      style={{ ...inset(), ...glass(props.accent ? "accentLabel" : "label") }}
    >
      <Text class="text-[11px] font-semibold text-white">{props.text}</Text>
    </View>
  );
}

/**
 * Before and after of one frame, zoomed by pinching, double-clicking or the mouse wheel and moved
 * by dragging: side by side (the two panes zoom and pan together), or as one image split by a
 * line dragged left and right.
 * `label` names the output's side. `Stage` is the canvas, `Tools` its controls, for the toolbar.
 */
export function createCompare(props: { id: string; input: () => string; output: () => string; aspect: () => number; label: () => string; narrow?: () => boolean }) {
  const size = signal({ width: 0, height: 0 });
  // The job behind `props.aspect` changes at every progress event; its aspect does not.
  const aspect = computed(() => props.aspect());
  const zoom = signal(1);
  const panes: (ScrollRef | undefined)[] = [];
  const offsets: Point[] = [];
  /** The first pane's offset, for what stays put on screen as it zooms and pans (the swipe handle). */
  const offset = signal<Point>({ x: 0, y: 0 });
  // The pane the user moves leads; the others follow it. Their scroll events come back a frame
  // or two later and would pull the leader to where it was, so for a moment after the leader's
  // last event only the leader is followed. -1: every pane is being moved at once.
  let leader = -1;
  let leaderUntil = 0;

  const follow = (from: number, e: ScrollEvent) => {
    zoom.set(e.zoomScale);
    offsets[from] = e.offset;
    if (from === 0) offset.set(e.offset);
    const now = Date.now();
    if (from !== leader && now < leaderUntil) return;
    leader = from;
    leaderUntil = now + 250;
    const x = (e.offset.x + e.size.width / 2) / e.zoomScale;
    const y = (e.offset.y + e.size.height / 2) / e.zoomScale;
    panes.forEach((pane, i) => i !== from && pane?.zoomTo({ scale: e.zoomScale, x, y, animated: false }));
  };

  const zoomAll = (scale: number, x?: number, y?: number, animated = true) => {
    leader = -1;
    leaderUntil = Date.now() + 500;
    panes.forEach((pane) => pane?.zoomTo({ scale, x, y, animated }));
  };

  /** Zooms every pane to `scale`, keeping what is under the viewport point `view` there. */
  const zoomAround = (from: number, view: Point, scale: number) => {
    const next = Math.min(MAX_ZOOM, Math.max(1, scale));
    const offset = offsets[from] ?? { x: 0, y: 0 };
    // The content point (unzoomed) under `view`, then the middle of the viewport that leaves it there at `next`.
    const at = { x: (view.x + offset.x) / zoom(), y: (view.y + offset.y) / zoom() };
    const x = (at.x * next - view.x + size().width / 2) / next;
    const y = (at.y * next - view.y + size().height / 2) / next;
    zoomAll(next, x, y, false);
  };

  const panAll = (offset: Point) => {
    leader = -1;
    leaderUntil = Date.now() + 250;
    panes.forEach((pane, i) => {
      offsets[i] = offset;
      pane?.scrollTo({ ...offset, animated: false });
    });
  };

  /**
   * What a drag does: if `grabs` claims the content point it starts on (the swipe divider), `start`
   * and `move` take it, `move` with how far the pointer went on screen; else it pans.
   */
  type Grab = { grabs: (at: Point) => boolean; start: (at: Point) => void; move: (moved: Point) => void };

  /**
   * A zoomable pane whose content is the viewport's size, holding the frame box `children` draws in.
   * The mouse wheel zooms around the pointer and a drag pans. The wheel is heard around the scroll
   * view, which only observes it: a touchpad's scrolling and pinching stay native, and the scroll
   * view's own wheel lines are made too short to move it.
   */
  const Pane = (pane: { index: number; grab?: Grab; children: (box: Box) => JSX.Element }) => {
    // Followed by the pointer's page position: positions in a view depend on which view hears them.
    let drag: { kind: "pan" | "grab"; page: Point; offset: Point } | null = null;
    const dragging = signal(false);
    return (
      <View
        class="flex-1"
        onWheel={(e) => {
          // A notch zooms one step whatever the wheel's acceleration makes of it; a fast spin sends more notches.
          if (e.deltaMode === "lines" && e.delta.y) zoomAround(pane.index, e.position, zoom() * Math.pow(WHEEL_STEP, -Math.sign(e.delta.y)));
        }}
      >
        <Scroll
          ref={(ref: ScrollRef) => (panes[pane.index] = ref)}
          testID={`pane-${pane.index}`}
          class="flex-1"
          minimumZoomScale={1}
          maximumZoomScale={MAX_ZOOM}
          bouncesZoom={false}
          centerContent
          scrollbar={false}
          wheelLineHeight={0.01}
          onScroll={(e) => follow(pane.index, e)}
          onLayout={(e) => {
            const { width, height } = e.bounds.size;
            if (width !== size().width || height !== size().height) size.set({ width, height });
          }}
        >
          <View
            style={{ width: size().width, height: size().height }}
            onPress={(e) => {
              if (e.clickCount !== 2) return;
              if (zoom() > 1.01) zoomAll(1);
              else zoomAll(3, e.position.x, e.position.y);
            }}
          >
            {/* Drags are heard by a view inside the scroll view's content: the content itself does not hear them. */}
            <View
              class="absolute inset-0"
              style={{ cursor: zoom() > 1.01 ? (dragging() ? "grabbing" : "grab") : "auto" }}
              onPressDown={(e) => {
                if (pane.grab?.grabs(e.position)) {
                  drag = { kind: "grab", page: e.pagePosition, offset: { x: 0, y: 0 } };
                  pane.grab.start(e.position);
                } else if (zoom() > 1.01) {
                  drag = { kind: "pan", page: e.pagePosition, offset: offsets[pane.index] ?? { x: 0, y: 0 } };
                  dragging.set(true);
                } else drag = null;
              }}
              // Not `onPressUp`: a press that starts to drag is cancelled, and it comes then, the button still down.
              onMouseUp={() => {
                drag = null;
                dragging.set(false);
              }}
              onMouseMove={(e) => {
                if (e.pressedButton !== "left") {
                  drag = null;
                  dragging.set(false);
                }
                if (!drag) return;
                const moved = { x: e.pagePosition.x - drag.page.x, y: e.pagePosition.y - drag.page.y };
                if (drag.kind === "grab") pane.grab?.move(moved);
                else panAll({ x: drag.offset.x - moved.x, y: drag.offset.y - moved.y });
              }}
            >
              {pane.children(fit(size(), aspect()))}
            </View>
          </View>
        </Scroll>
      </View>
    );
  };

  // `src` is read inside the attributes, so a new preview swaps the image without rebuilding the pane.
  const frame = (box: Box, src: () => string, shadow = false) => {
    // The one before stays until the new one is decoded; the frame would be blank for a moment otherwise.
    let shown: string | undefined;
    let before: string | undefined;
    const placeholder = computed(() => {
      const next = fileUrl(src());
      if (next !== shown) [before, shown] = [shown, next];
      return before;
    });
    return (
      <Image
        src={fileUrl(src())}
        placeholder={placeholder()}
        class="absolute object-fill"
        style={{ left: box.left, top: box.top, width: box.width, height: box.height, borderRadius: RADIUS / zoom(), ...(shadow ? { boxShadow: frameShadow(1 / zoom()) } : {}) }}
      />
    );
  };
  const box = () => fit(size(), aspect());

  const Split = () => (
    <View class="flex-1 flex-row">
      <View class="flex-1">
        <Pane index={0}>{(box) => frame(box, props.input, true)}</Pane>
        <Badge text={t("compare.original")} side="left" box={box} />
      </View>
      <View class="flex-1">
        <Pane index={1}>{(box) => frame(box, props.output, true)}</Pane>
        <Badge text={props.label()} side="left" accent box={box} />
      </View>
    </View>
  );

  const Swipe = () => {
    if (!unveiled.has(props.id)) {
      unveiled.add(props.id);
      swipe.set(1);
      glide(swipe, swipeRest, 1100, 250);
    }
    let frameBox = { left: 0, top: 0, width: 1, height: 1 };
    let from = 0;
    const clamp = (value: number) => Math.min(1, Math.max(0, value));
    // Unzoomed, the whole frame moves the divider; zoomed, a drag near it does and one elsewhere pans.
    const grab: Grab = {
      grabs: (at) => {
        const b = frameBox;
        if (at.y < b.top || at.y > b.top + b.height) return false;
        if (zoom() <= 1.01) return at.x >= b.left && at.x <= b.left + b.width;
        return Math.abs(at.x - (b.left + b.width * swipe())) * zoom() <= 22;
      },
      start: (at) => {
        hold(swipe);
        // Unzoomed, a press anywhere puts the divider there; zoomed, it was pressed near it and stays.
        if (zoom() <= 1.01) swipe.set(clamp((at.x - frameBox.left) / frameBox.width));
        from = swipeRest = swipe();
      },
      move: (moved) => {
        swipeRest = clamp(from + moved.x / zoom() / frameBox.width);
        swipe.set(swipeRest);
      },
    };
    return (
      <View class="flex-1">
        <Pane index={0} grab={grab}>
          {(box) => {
            frameBox = box;
            const at = () => box.width * swipe();
            // The line and handle sit in the zoomed content: sized by 1 / zoom they keep their size on
            // screen, and the handle stays at the middle of what the pane shows.
            const unit = () => 1 / zoom();
            const center = () => (offset().y + middle(size().height)) / zoom() - box.top;
            return (
              <View
                testID="swipe-frame"
                class="absolute overflow-hidden"
                style={{ left: box.left, top: box.top, width: box.width, height: box.height, borderRadius: RADIUS / zoom(), boxShadow: frameShadow(unit()), ...(zoom() > 1.01 ? {} : { cursor: "ew-resize" }) }}
              >
                {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.output)}
                <View class="absolute left-0 top-0 bottom-0 overflow-hidden" style={{ width: at() }}>
                  {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.input)}
                </View>
                <View class="absolute top-0 bottom-0 bg-white" style={{ left: at() - unit(), width: 2 * unit(), cursor: "ew-resize", boxShadow: "0 0 0 0.5px #00000040, 0 0 8px #00000040" }} />
                <View
                  testID="swipe-handle"
                  class="absolute flex-row items-center justify-center rounded-full"
                  style={{ ...glass("knob"), left: at() - 18 * unit(), top: center() - 18 * unit(), width: 36 * unit(), height: 36 * unit(), cursor: "ew-resize", boxShadow: `0 0 0 ${0.5 * unit()}px #00000026, 0 ${2 * unit()}px ${6 * unit()}px #00000033, 0 ${8 * unit()}px ${20 * unit()}px #00000026` }}
                >
                  <Image src={icons.chevronLeft as ImageAsset} style={{ width: 13 * unit(), height: 13 * unit(), marginRight: -2 * unit(), tintColor: token("knob-ink") }} />
                  <Image src={icons.chevronRight as ImageAsset} style={{ width: 13 * unit(), height: 13 * unit(), marginLeft: -2 * unit(), tintColor: token("knob-ink") }} />
                </View>
              </View>
            );
          }}
        </Pane>
        <Badge text={t("compare.original")} side="left" box={box} />
        <Badge text={props.label()} side="right" accent box={box} />
      </View>
    );
  };

  const setMode = (value: CompareMode) => {
    if (mode() === value) return;
    panes.length = 0;
    offsets.length = 0;
    offset.set({ x: 0, y: 0 });
    zoom.set(1);
    mode.set(value);
  };

  const Stage = () => (
    <View class="absolute inset-0">
      {mode() === "split" ? <Split /> : <Swipe />}
      <ScrollEdge on={() => zoom() > 1.01} />
    </View>
  );

  const Tools = () => (
    <>
      {() => {
        // Narrow, the modes show their glyphs alone and say their names in the tooltips.
        const narrow = props.narrow ? props.narrow() : compact();
        const option = (value: CompareMode, hint: "compare.hint" | "compare.hintSwipe") => ({
          value,
          icon: value,
          label: narrow ? undefined : t(`compare.${value}`),
          tooltip: narrow ? t(`compare.${value}`) : t(hint),
        });
        return (
          <Segmented
            id="mode"
            size="toolbar"
            options={[option("split", "compare.hint"), option("swipe", "compare.hintSwipe")]}
            value={mode}
            onChange={setMode}
          />
        );
      }}
    </>
  );

  return { Stage, Tools };
}
