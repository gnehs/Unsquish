import { signal, computed, View, Text, Image, Scroll, type JSX, type ImageAsset, type ScrollRef, type ScrollEvent } from "nsh";
import { Slider } from "nsh/base";
import { t } from "nsh/i18n";
import { Icon, Segmented, icons } from "./ui";

export type CompareMode = "split" | "swipe" | "onion";

/** Shared by every job, so the view stays as the user left it. */
export const mode = signal<CompareMode>("swipe");
const swipe = signal(0.5);
const onion = signal(0.5);

const MAX_ZOOM = 12;

export function fileUrl(path: string) {
  return "file://" + path.split("/").map(encodeURIComponent).join("/");
}

/** The largest box of `aspect` (width over height) inside `size`, centred. */
function fit(size: { width: number; height: number }, aspect: number) {
  const width = Math.min(size.width, size.height * aspect);
  const height = width / aspect;
  return { width, height, left: (size.width - width) / 2, top: (size.height - height) / 2 };
}

/** The frame's corner radius at no zoom; it shrinks as the frame grows, so the corners look the same. */
const RADIUS = 10;

type Box = ReturnType<typeof fit>;

/** A label pinned inside a corner of the frame's unzoomed box. It sits over the pane, so it keeps its size as the frame zooms. */
function Badge(props: { text: string; side: "left" | "right"; accent?: boolean; box: () => Box }) {
  const inset = () => {
    const box = props.box();
    return props.side === "left" ? { left: box.left + 10, top: box.top + 10 } : { right: box.left + 10, top: box.top + 10 };
  };
  return (
    <View
      class={`absolute rounded-full px-2.5 py-1 ${props.accent ? "bg-primary" : ""}`}
      style={{ ...inset(), ...(props.accent ? {} : { backgroundColor: "#16151ab8", backdropFilter: "blur(12px)" }) }}
    >
      <Text class="text-[11px] font-semibold text-white">{props.text}</Text>
    </View>
  );
}

/**
 * Before and after of one frame, zoomed with the trackpad: side by side (the two panes zoom
 * and pan together), as one image split by a line dragged left and right, or as onion skin.
 */
export function Compare(props: { input: () => string; output: () => string; aspect: () => number }) {
  const size = signal({ width: 0, height: 0 });
  // The job behind `props.aspect` changes at every progress event; its aspect does not.
  const aspect = computed(() => props.aspect());
  const zoom = signal(1);
  const panes: (ScrollRef | undefined)[] = [];
  // The pane the user moves leads; the others follow it. Their scroll events come back a frame
  // or two later and would pull the leader to where it was, so for a moment after the leader's
  // last event only the leader is followed. -1: the buttons are animating every pane at once.
  let leader = -1;
  let leaderUntil = 0;

  const follow = (from: number, e: ScrollEvent) => {
    zoom.set(e.zoomScale);
    const now = Date.now();
    if (from !== leader && now < leaderUntil) return;
    leader = from;
    leaderUntil = now + 250;
    const x = (e.offset.x + e.size.width / 2) / e.zoomScale;
    const y = (e.offset.y + e.size.height / 2) / e.zoomScale;
    panes.forEach((pane, i) => i !== from && pane?.zoomTo({ scale: e.zoomScale, x, y, animated: false }));
  };

  const zoomAll = (scale: number, x?: number, y?: number) => {
    leader = -1;
    leaderUntil = Date.now() + 500;
    panes.forEach((pane) => pane?.zoomTo({ scale, x, y, animated: true }));
  };

  /** A zoomable pane whose content is the viewport's size, holding the frame box `children` draws in. */
  const Pane = (pane: { index: number; children: (box: Box) => JSX.Element }) => (
    // The scroll view stays square: rounded, its corners grow with the zoom. Clipping in a parent
    // instead cuts the zoomed frame back to its unzoomed box, so the rounded backdrop clips nothing.
    <View class="flex-1 rounded-xl bg-canvas">
      <Scroll
        ref={(ref: ScrollRef) => (panes[pane.index] = ref)}
        testID={`pane-${pane.index}`}
        class="flex-1"
        minimumZoomScale={1}
        maximumZoomScale={MAX_ZOOM}
        bouncesZoom={false}
        centerContent
        scrollbar={false}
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
          {pane.children(fit(size(), aspect()))}
        </View>
      </Scroll>
    </View>
  );

  // `src` is read inside the attribute, so a new preview swaps the image without rebuilding the pane.
  const frame = (box: Box, src: () => string, opacity: () => number = () => 1) => (
    <Image
      src={fileUrl(src())}
      class="absolute object-fill"
      style={{ left: box.left, top: box.top, width: box.width, height: box.height, opacity: opacity(), borderRadius: RADIUS / zoom() }}
    />
  );
  const box = () => fit(size(), aspect());

  const Split = () => (
    <View class="flex-1 flex-row gap-2">
      <View class="flex-1">
        <Pane index={0}>{(box) => frame(box, props.input)}</Pane>
        <Badge text={t("compare.original")} side="left" box={box} />
      </View>
      <View class="flex-1">
        <Pane index={1}>{(box) => frame(box, props.output)}</Pane>
        <Badge text="RelayVSR" side="left" accent box={box} />
      </View>
    </View>
  );

  const Swipe = () => {
    let width = 1;
    const place = (x: number) => swipe.set(Math.min(1, Math.max(0, x / width)));
    return (
      <View class="flex-1">
        <Pane index={0}>
          {(box) => {
            width = box.width;
            const at = () => box.width * swipe();
            return (
              <View
                testID="swipe-frame"
                class="absolute overflow-hidden"
                style={{ left: box.left, top: box.top, width: box.width, height: box.height, borderRadius: RADIUS / zoom(), cursor: "ew-resize" }}
                onPressDown={(e) => place(e.position.x)}
                onMouseMove={(e) => e.pressedButton === "left" && place(e.position.x)}
              >
                {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.output)}
                <View class="absolute left-0 top-0 bottom-0 overflow-hidden" style={{ width: at() }}>
                  {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.input)}
                </View>
                <View class="absolute top-0 bottom-0 w-[2px] bg-white" style={{ left: at() - 1, boxShadow: "0 0 0 0.5px #00000040, 0 0 8px #00000040" }} />
                <View
                  class="absolute h-9 w-9 flex-row items-center justify-center rounded-full bg-white"
                  style={{ left: at() - 18, top: box.height / 2 - 18, boxShadow: "0 0 0 0.5px #00000026, 0 2px 6px #00000033, 0 8px 20px #00000026" }}
                >
                  <Image src={icons.chevronLeft as ImageAsset} style={{ width: 13, height: 13, marginRight: -2, tintColor: "#3b3944" }} />
                  <Image src={icons.chevronRight as ImageAsset} style={{ width: 13, height: 13, marginLeft: -2, tintColor: "#3b3944" }} />
                </View>
              </View>
            );
          }}
        </Pane>
        <Badge text={t("compare.original")} side="left" box={box} />
        <Badge text="RelayVSR" side="right" accent box={box} />
      </View>
    );
  };

  const Onion = () => (
    <View class="flex-1">
      <Pane index={0}>
        {(box) => (
          <View class="absolute inset-0">
            {frame(box, props.input)}
            {frame(box, props.output, onion)}
          </View>
        )}
      </Pane>
      <Badge text={`RelayVSR ${Math.round(onion() * 100)}%`} side="left" accent box={box} />
    </View>
  );

  const setMode = (value: CompareMode) => {
    if (mode() === value) return;
    panes.length = 0;
    zoom.set(1);
    mode.set(value);
  };

  return (
    <View class="flex-1 gap-3">
      {mode() === "split" ? <Split /> : mode() === "swipe" ? <Swipe /> : <Onion />}
      <View class="flex-row items-center gap-3 h-8">
        <View class="flex-1 flex-row items-center gap-3">
          {mode() === "onion" ? (
            <Slider
              class="w-44 h-5 justify-center"
              min={0}
              max={100}
              value={onion() * 100}
              onChange={(e) => onion.set((e.value as number) / 100)}
              trackClass="h-1 rounded-full bg-track"
              rangeClass="h-1 rounded-full bg-primary"
              thumbClass="size-4 rounded-full bg-white border border-border shadow-md transition-transform duration-150 active:scale-110"
            />
          ) : (
            <Text class="text-[11px] text-muted-foreground line-clamp-1">
              {mode() === "swipe" ? t("compare.hintSwipe") : t("compare.hint")}
            </Text>
          )}
        </View>
        <Segmented
          id="mode"
          size="md"
          options={[
            { value: "split" as const, label: t("compare.split"), icon: "split" },
            { value: "swipe" as const, label: t("compare.swipe"), icon: "swipe" },
            { value: "onion" as const, label: t("compare.onion"), icon: "onion" },
          ]}
          value={mode}
          onChange={setMode}
        />
        <View class="flex-1 flex-row items-center justify-end gap-1.5">
          <View class="flex-row items-center rounded-lg bg-segment p-[3px]">
            <View role="button" testID="zoom-out" accessibilityLabel={t("compare.zoomOut")} onPress={() => zoomAll(Math.max(1, zoom() / 1.5))} class="size-[26px] items-center justify-center rounded-md transition-all duration-150 hover:bg-segment-hover active:scale-90">
              <Icon name="minus" size={14} color="foreground" />
            </View>
            <Text class="w-12 text-center text-xs font-medium tabular-nums text-foreground">{`${Math.round(zoom() * 100)}%`}</Text>
            <View role="button" testID="zoom-in" accessibilityLabel={t("compare.zoomIn")} onPress={() => zoomAll(Math.min(MAX_ZOOM, zoom() * 1.5))} class="size-[26px] items-center justify-center rounded-md transition-all duration-150 hover:bg-segment-hover active:scale-90">
              <Icon name="plus" size={14} color="foreground" />
            </View>
          </View>
          <View role="button" testID="zoom-fit" accessibilityLabel={t("compare.fit")} onPress={() => zoomAll(1)} class="size-8 items-center justify-center rounded-lg bg-segment transition-all duration-150 hover:bg-segment-hover active:scale-90">
            <Icon name="fit" size={15} color="foreground" />
          </View>
        </View>
      </View>
    </View>
  );
}
