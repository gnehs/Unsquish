import { signal, untracked, effect, View, Text, Image, token, type MouseEvent } from "nsh";
import { t } from "nsh/i18n";
import { glass } from "./glass";
import { glide, springing } from "./motion";
import { Button, Icon } from "./ui";
import crisp from "./icon/AppIcon.png";
import pixels from "./icon/AppIcon.pixels.png";

/** The icon's canvas, and the margin around its body, which the divider keeps to. */
const CANVAS = 232;
const MARGIN = Math.round((CANVAS * 100) / 1024);
const BODY = CANVAS - 2 * MARGIN;

/**
 * What the app does, shown on its own icon: blocks on the left of the divider, detail on the
 * right. The divider follows the pointer, and `all` upscales the whole icon.
 */
function Upscaling(props: { all: () => boolean }) {
  const divider = signal(1);
  const over = signal(false);
  effect(() => {
    const all = props.all();
    untracked(() => glide(divider, all ? 0 : 0.5, all ? 500 : 1100, divider() === 1 ? 350 : 0));
  });
  const at = () => MARGIN + BODY * divider();
  const follow = (e: MouseEvent) => !props.all() && glide(divider, Math.min(1, Math.max(0, (e.position.x - MARGIN) / BODY)), 160);
  return (
    <View
      accessibilityElementsHidden
      onMouseEnter={() => over.set(true)}
      onMouseMove={follow}
      onMouseLeave={() => {
        over.set(false);
        if (!props.all()) glide(divider, 0.5, 700);
      }}
      style={{
        width: CANVAS,
        height: CANVAS,
        cursor: "ew-resize",
        scale: props.all() ? 1.06 : 1,
        ...springing("transform", 300, 24),
      }}
    >
      <View class="absolute -inset-16" style={{ pointerEvents: "none", backgroundImage: `radial-gradient(closest-side, ${token("glow")}, transparent)` }} />
      <View class="absolute top-0 right-0 overflow-hidden" style={{ left: at(), height: CANVAS }}>
        <Image src={crisp} class="absolute top-0 right-0" style={{ width: CANVAS, height: CANVAS }} />
      </View>
      <View class="absolute left-0 top-0 overflow-hidden" style={{ width: at(), height: CANVAS }}>
        <Image src={pixels} class="absolute left-0 top-0" style={{ width: CANVAS, height: CANVAS }} />
      </View>
      <View
        class="absolute rounded-full bg-white"
        style={{ left: at() - 1, top: MARGIN - 10, width: 2, height: BODY + 20, opacity: props.all() ? 0 : 1, boxShadow: "0 0 0 0.5px #00000033, 0 0 8px #00000033", transitionProperty: "opacity", transitionDuration: 200 }}
      />
      <View
        class="absolute flex-row items-center justify-center rounded-full"
        style={{
          ...glass("knob"),
          left: at() - 17,
          top: CANVAS / 2 - 17,
          width: 34,
          height: 34,
          opacity: props.all() ? 0 : 1,
          scale: over() ? 1.1 : 1,
          boxShadow: "0 0 0 0.5px #00000026, 0 2px 6px #00000033, 0 8px 20px #00000026",
          ...springing("opacity, transform", 400, 26),
        }}
      >
        <Icon name="chevronLeft" size={12} color="knob-ink" />
        <Icon name="chevronRight" size={12} color="knob-ink" />
      </View>
    </View>
  );
}

/** The page before anything is added. */
export function Hero(props: { dragging: () => boolean; onChoose: () => void }) {
  return (
    <View class="flex-1 items-center justify-center gap-7 bg-background pb-10">
      <Upscaling all={props.dragging} />
      <View class="items-center gap-2.5 max-w-[460px]">
        <Text role="header" class="text-[28px] font-bold tracking-tight text-foreground">{props.dragging() ? t("empty.drop") : t("empty.title")}</Text>
        <Text class="text-[14px] leading-[22px] text-center text-muted-foreground">{t("empty.body")}</Text>
      </View>
      <View class="items-center gap-3.5">
        <Button label={t("empty.choose")} variant="primary" size="xl" glass onPress={props.onChoose} />
        <Text class="text-[11px] text-muted-foreground">{t("empty.formats")}</Text>
      </View>
    </View>
  );
}
