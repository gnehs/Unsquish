import { signal, computed, View, Text, Image, Scroll, type JSX, type ScrollRef, type ScrollEvent } from "nsh";
import { Slider } from "nsh/base";
import { t } from "nsh/i18n";
import { Icon, Segmented } from "./ui";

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

function Badge(props: { text: string; side: "left" | "right"; accent?: boolean }) {
  return (
    <View class={`absolute top-3 ${props.side === "left" ? "left-3" : "right-3"} rounded-full px-2.5 py-1 ${props.accent ? "bg-primary" : "bg-neutral-900"}`}>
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
  const Pane = (pane: { index: number; children: (box: ReturnType<typeof fit>) => JSX.Element }) => (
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
  const frame = (box: ReturnType<typeof fit>, src: () => string, opacity: () => number = () => 1) => (
    <Image
      src={fileUrl(src())}
      class="absolute object-fill"
      style={{ left: box.left, top: box.top, width: box.width, height: box.height, opacity: opacity() }}
    />
  );

  const Split = () => (
    <View class="flex-1 flex-row gap-2">
      <View class="flex-1">
        <Pane index={0}>{(box) => frame(box, props.input)}</Pane>
        <Badge text={t("compare.original")} side="left" />
      </View>
      <View class="flex-1">
        <Pane index={1}>{(box) => frame(box, props.output)}</Pane>
        <Badge text="RelayVSR" side="left" accent />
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
                class="absolute"
                style={{ left: box.left, top: box.top, width: box.width, height: box.height }}
                onPressDown={(e) => place(e.position.x)}
                onMouseMove={(e) => e.pressedButton === "left" && place(e.position.x)}
              >
                {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.output)}
                <View class="absolute left-0 top-0 bottom-0 overflow-hidden" style={{ width: at() }}>
                  {frame({ left: 0, top: 0, width: box.width, height: box.height }, props.input)}
                </View>
                <View class="absolute top-0 bottom-0 w-[2px] bg-white shadow-md" style={{ left: at() - 1 }} />
                <View
                  class="absolute size-10 flex-row items-center justify-center gap-1 rounded-full bg-white shadow-lg border border-neutral-200"
                  style={{ left: at() - 20, top: box.height / 2 - 20 }}
                >
                  <Text class="text-[15px] font-bold text-neutral-600">‹</Text>
                  <Text class="text-[15px] font-bold text-neutral-600">›</Text>
                </View>
              </View>
            );
          }}
        </Pane>
        <Badge text={t("compare.original")} side="left" />
        <Badge text="RelayVSR" side="right" accent />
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
      <Badge text={`RelayVSR ${Math.round(onion() * 100)}%`} side="left" accent />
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
              thumbClass="size-4 rounded-full bg-white border border-border shadow-md"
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
            <View role="button" testID="zoom-out" accessibilityLabel={t("compare.zoomOut")} onPress={() => zoomAll(Math.max(1, zoom() / 1.5))} class="size-[26px] items-center justify-center rounded-md hover:bg-segment-hover">
              <Icon name="minus" size={14} color="foreground" />
            </View>
            <Text class="w-12 text-center text-xs font-medium text-foreground">{`${Math.round(zoom() * 100)}%`}</Text>
            <View role="button" testID="zoom-in" accessibilityLabel={t("compare.zoomIn")} onPress={() => zoomAll(Math.min(MAX_ZOOM, zoom() * 1.5))} class="size-[26px] items-center justify-center rounded-md hover:bg-segment-hover">
              <Icon name="plus" size={14} color="foreground" />
            </View>
          </View>
          <View role="button" testID="zoom-fit" accessibilityLabel={t("compare.fit")} onPress={() => zoomAll(1)} class="size-8 items-center justify-center rounded-lg bg-segment hover:bg-segment-hover">
            <Icon name="fit" size={15} color="foreground" />
          </View>
        </View>
      </View>
    </View>
  );
}
