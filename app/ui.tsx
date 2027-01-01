import { signal, computed, createMotion, effect, reduceMotion, untracked, windowSize, View, Text, Image, token, type JSX, type ImageAsset, type Tokens, type ViewStyle } from "nsh";
import { Select, Tooltip, Dialog } from "nsh/base";
import { glass } from "./glass";
import { glide } from "./motion";

import plus from "./icons/plus.svg";
import settings from "./icons/settings.svg";
import x from "./icons/x.svg";
import retry from "./icons/retry.svg";
import folder from "./icons/folder.svg";
import external from "./icons/external.svg";
import pause from "./icons/pause.svg";
import play from "./icons/play.svg";
import split from "./icons/split.svg";
import swipe from "./icons/swipe.svg";
import download from "./icons/download.svg";
import check from "./icons/check.svg";
import alert from "./icons/alert.svg";
import sun from "./icons/sun.svg";
import sliders from "./icons/sliders.svg";
import model from "./icons/model.svg";
import film from "./icons/film.svg";
import clock from "./icons/clock.svg";
import gauge from "./icons/gauge.svg";
import sparkles from "./icons/sparkles.svg";
import image from "./icons/image.svg";
import chevronLeft from "./icons/chevron-left.svg";
import chevronRight from "./icons/chevron-right.svg";
import chevrons from "./icons/chevrons.svg";

export const icons = {
  plus, settings, x, retry, folder, external, pause, play, split, swipe,
  download, check, alert, sun, sliders, model, film, clock, gauge, sparkles, image,
  chevronLeft, chevronRight, chevrons,
};
export type IconName = keyof typeof icons;
type Color = { [K in keyof Tokens]: Tokens[K] extends string ? K : never }[keyof Tokens];

/** A template SVG drawn in an opaque theme color: tinting keeps strokes from stacking alpha. */
export function Icon(props: { name: IconName; size?: number; color?: Color }) {
  const size = props.size ?? 16;
  return (
    <Image
      src={icons[props.name] as ImageAsset}
      style={{ width: size, height: size, tintColor: token(props.color ?? "muted-foreground") }}
    />
  );
}

/** A hint shown while the pointer rests on a control, as the system's help tags look. */
export function Tip(props: { text: string }) {
  return (
    <Tooltip placement="bottom" offset={6} class="rounded-full px-2.5 py-[3px]" style={glass("menu")}>
      <Text class="text-[11px] text-popover-foreground">{props.text}</Text>
    </Tooltip>
  );
}

export type Variant = "primary" | "secondary" | "ghost" | "destructive";

const surfaces: Record<Variant, string> = {
  primary: "bg-primary hover:bg-primary-hover active:bg-primary-active",
  secondary: "bg-fill hover:bg-fill-hover active:bg-fill-active",
  ghost: "hover:bg-fill active:bg-fill-hover",
  destructive: "bg-fill hover:bg-fill-hover active:bg-fill-active",
};
const labels: Record<Variant, string> = {
  primary: "text-primary-foreground",
  secondary: "text-secondary-foreground",
  ghost: "text-foreground",
  destructive: "text-destructive",
};
const inks: Record<Variant, Color> = {
  primary: "primary-foreground",
  secondary: "secondary-foreground",
  ghost: "foreground",
  destructive: "destructive",
};
/** AppKit's control sizes: regular and large are rounded rectangles, extra large a capsule. */
const sizes = {
  sm: { box: "h-6 px-2.5 rounded-[6px]", square: "w-6 px-0", text: "text-[13px]", icon: 14 },
  md: { box: "h-7 px-3 rounded-[7px]", square: "w-7 px-0", text: "text-[13px]", icon: 15 },
  lg: { box: "h-9 px-5 rounded-full", square: "w-9 px-0", text: "text-[13px] font-medium", icon: 16 },
  xl: { box: "h-11 px-7 rounded-full", square: "w-11 px-0", text: "text-[15px] font-semibold", icon: 18 },
};

export function Button(props: {
  label?: string;
  icon?: IconName;
  variant?: Variant;
  size?: keyof typeof sizes;
  onPress: () => void;
  testID?: string;
  disabled?: boolean;
  tooltip?: string;
  /** Liquid Glass in place of a fill: for an action on the page itself, never inside a glass panel. */
  glass?: boolean;
}) {
  const variant = () => props.variant ?? "secondary";
  const size = sizes[props.size ?? "sm"];
  return (
    <View
      role="button"
      testID={props.testID}
      accessibilityLabel={props.label ?? props.tooltip}
      tooltip={props.tooltip ? <Tip text={props.tooltip} /> : undefined}
      onPress={() => !props.disabled && props.onPress()}
      class={`flex-row items-center justify-center gap-1.5 transition-all duration-100 active:scale-[0.97] motion-reduce:active:scale-100 ${size.box} ${props.label ? "" : size.square} ${props.glass ? "" : props.disabled ? "bg-muted" : surfaces[variant()]}`}
      style={props.glass ? glass(variant() === "primary" ? "primary" : "control", !props.disabled) : undefined}
    >
      {props.icon ? <Icon name={props.icon} size={size.icon} color={props.disabled ? "tertiary" : inks[variant()]} /> : null}
      {props.label ? (
        <Text class={`${size.text} ${props.disabled ? "text-muted-foreground" : labels[variant()]}`}>
          {props.label}
        </Text>
      ) : null}
    </View>
  );
}

/** The window is too narrow for the toolbar's labels and the status bar's detail. */
export const compact = computed(() => windowSize().width < 1080);

/** A capsule several toolbar items share, 36 points tall as the system's toolbar controls are. */
export function Glass(props: { children: JSX.Element; class?: string }) {
  return (
    <View class={`h-9 flex-row items-center rounded-full ${props.class ?? ""}`} style={glass("control")}>
      {props.children}
    </View>
  );
}

/** A glyph on glass of its own: a button of the toolbar, or a panel's close button. */
export function ToolbarButton(props: { icon: IconName; tooltip: string; testID?: string; onPress: () => void }) {
  return (
    <View
      role="button"
      testID={props.testID}
      accessibilityLabel={props.tooltip}
      tooltip={<Tip text={props.tooltip} />}
      onPress={props.onPress}
      class="size-9 items-center justify-center rounded-full transition-all duration-100 active:scale-[0.95] motion-reduce:active:scale-100"
      style={glass("control", true)}
    >
      <Icon name={props.icon} size={16} color="foreground" />
    </View>
  );
}

/** A glyph that shares a glass surface with others; `filled` sets one apart on the dock. */
export function ToolbarItem(props: { icon: IconName; tooltip: string; testID?: string; filled?: boolean; onPress: () => void }) {
  return (
    <View
      role="button"
      testID={props.testID}
      accessibilityLabel={props.tooltip}
      tooltip={<Tip text={props.tooltip} />}
      onPress={props.onPress}
      class={`items-center justify-center rounded-full transition-all duration-100 active:scale-[0.95] motion-reduce:active:scale-100 ${props.filled ? "size-9 bg-fill hover:bg-fill-hover active:bg-fill-active" : "size-7 hover:bg-fill active:bg-fill-hover"}`}
    >
      <Icon name={props.icon} size={15} color="foreground" />
    </View>
  );
}

const segments = {
  sm: { track: "rounded-full bg-segment p-[2px]", thumb: "top-[2px] bottom-[2px] bg-segment-thumb shadow-sm", item: "h-5 px-2.5", text: "text-xs" },
  md: { track: "rounded-full bg-segment p-[2px]", thumb: "top-[2px] bottom-[2px] bg-segment-thumb shadow-sm", item: "h-6 px-3", text: "text-[13px]" },
  toolbar: { track: "px-1", thumb: "top-1 bottom-1 bg-fill-hover", item: "h-7 px-3", text: "text-[13px]" },
};

/** A segmented control: in content a gray capsule whose chosen segment is raised, in the toolbar a glass capsule whose chosen segment is filled. */
export function Segmented<T extends string | number>(props: {
  id: string;
  options: { value: T; label?: string; icon?: IconName; tooltip?: string }[];
  value: () => T;
  onChange: (value: T) => void;
  size?: keyof typeof segments;
  tooltip?: string;
}) {
  const look = segments[props.size ?? "sm"];
  const toolbar = props.size === "toolbar";
  // Where each option sits, so the thumb slides between them rather than jumping.
  const slots = signal<{ x: number; width: number }[]>([]);
  const thumb = computed(() => slots()[props.options.findIndex((o) => o.value === props.value())]);
  const left = signal(0);
  const width = signal(0);
  let placed = false;
  effect(() => {
    const slot = thumb();
    if (!slot) return;
    glide(left, slot.x, placed ? 320 : 0);
    glide(width, slot.width, placed ? 320 : 0);
    placed = true;
  });
  const items = (
    <>
      <View
        class={`absolute rounded-full ${look.thumb}`}
        style={{ left: left(), width: width(), opacity: thumb() ? 1 : 0 }}
      />
      {props.options.map((option, index) => {
        const on = () => props.value() === option.value;
        return (
          <View
            role="button"
            testID={`${props.id}-${option.value}`}
            accessibilityLabel={option.label ?? option.tooltip}
            tooltip={option.tooltip ? <Tip text={option.tooltip} /> : undefined}
            onPress={() => props.onChange(option.value)}
            onLayout={(e) => {
              const slot = { x: e.bounds.origin.x, width: e.bounds.size.width };
              const old = slots()[index];
              if (old?.x === slot.x && old.width === slot.width) return;
              const next = slots().slice();
              next[index] = slot;
              slots.set(next);
            }}
            class={`flex-row items-center justify-center gap-1.5 rounded-full ${look.item}`}
          >
            {option.icon ? <Icon name={option.icon} size={toolbar ? 15 : 14} color={on() || toolbar ? "foreground" : "muted-foreground"} /> : null}
            {option.label ? (
              <Text class={`${look.text} ${toolbar ? "font-medium" : ""} ${on() || toolbar ? "text-foreground" : "text-muted-foreground"}`}>
                {option.label}
              </Text>
            ) : null}
          </View>
        );
      })}
    </>
  );
  const tip = props.tooltip ? <Tip text={props.tooltip} /> : undefined;
  return toolbar ? (
    <View tooltip={tip}>
      <Glass class={look.track}>{items}</Glass>
    </View>
  ) : (
    <View tooltip={tip} class={`flex-row ${look.track}`}>
      {items}
    </View>
  );
}

/** What a menu grows from and shrinks back to. */
const grown = { opacity: 0, scale: 0.97 };

/** A pop-up button as the system's forms show it: the value and a pair of chevrons, no bezel until
 * the pointer is over it. Items with `details` list them under their titles, a paragraph each. */
export function Dropdown<T extends string>(props: {
  id: string;
  items: () => { value: T; title: string; details?: string[] }[];
  value: () => T;
  onChange: (value: T) => void;
}) {
  const popup = "rounded-[13px] corner-squircle p-[5px]";
  const row = "rounded-[8px] px-2.5 py-1 text-[13px] text-popover-foreground focus:bg-primary focus:text-primary-foreground";
  const look = untracked(props.items).some((i) => i.details)
    ? {
        // The popup is only as wide as the titles unless told, and over the trigger it ignores `align`.
        popupClass: `${popup} w-[320px]`,
        itemClass: `group ${row}`,
        align: "end" as const,
        cover: false,
        renderItem: (item: { value: string; title: string }) => (
          <View testID={`${props.id}-${item.value}`} class="gap-0.5 py-1">
            <Text class="text-[13px] text-popover-foreground group-focus:text-primary-foreground group-selected:font-semibold">{item.title}</Text>
            {props.items().find((i) => i.value === item.value)?.details?.map((detail) => (
              <Text class="text-[11px] leading-4 text-muted-foreground group-focus:text-primary-foreground">{detail}</Text>
            ))}
          </View>
        ),
      }
    : { popupClass: popup, itemClass: `${row} selected:font-semibold` };
  return (
    <Select
      testID={props.id}
      items={props.items()}
      value={props.value()}
      onChange={(e) => e.value && props.onChange(e.value as T)}
      trigger={
        <View class="flex-row items-center gap-1 h-6 rounded-[6px] pl-2 pr-1 -mr-1 transition-colors duration-100 hover:bg-fill">
          <Text class="text-[13px] text-foreground line-clamp-1">{props.items().find((i) => i.value === props.value())?.title}</Text>
          <Icon name="chevrons" size={13} />
        </View>
      }
      {...look}
      popupStyle={glass("menu")}
      popupStartingStyle={reduceMotion() ? undefined : grown}
      popupEndingStyle={reduceMotion() ? undefined : grown}
    />
  );
}

/** System Settings' grouped rows: a filled rounded box, an inset hairline between rows. */
export function Group(props: { title?: string; footer?: string; children: JSX.Element }) {
  return (
    <View class="gap-1.5">
      {props.title ? <Text class="px-3 text-[13px] font-semibold text-foreground">{props.title}</Text> : null}
      <View class="rounded-[10px] bg-grouped">{props.children}</View>
      {props.footer ? <Text class="px-3 text-[11px] leading-4 text-muted-foreground">{props.footer}</Text> : null}
    </View>
  );
}

export function Row(props: { label: string; detail?: string; last?: boolean; children?: JSX.Element }) {
  return (
    <View class="px-3">
      <View class={`flex-row items-center gap-3 py-2 min-h-[40px] ${props.last ? "" : "border-b border-border"}`}>
        <View class="flex-1 gap-0.5">
          <Text class="text-[13px] text-foreground">{props.label}</Text>
          {props.detail ? <Text class="text-[11px] text-muted-foreground">{props.detail}</Text> : null}
        </View>
        {props.children}
      </View>
    </View>
  );
}

const fills = { primary: "bg-primary", success: "bg-success", destructive: "bg-destructive", muted: "bg-muted-foreground" };

/** `busy` pulses the bar while there is no progress to show yet. */
export function Bar(props: { value: number; tone?: "primary" | "success" | "destructive" | "muted"; height?: number; busy?: boolean }) {
  const h = props.height ?? 4;
  return (
    <View class={`w-full rounded-full bg-track overflow-hidden ${props.busy ? "animate-pulse motion-reduce:animate-none" : ""}`} style={{ height: h }}>
      <View
        class={`absolute w-full rounded-full ${fills[props.tone ?? "primary"]}`}
        // Slid in from beside the track: nsh moves a transform over time, but a width at once. A new
        // bar's transform starts from none, so that has to be the empty bar.
        style={{ height: h, left: "-100%", transform: `translateX(${Math.max(0, Math.min(100, props.value))}%)`, transitionProperty: reduceMotion() ? "none" : "transform", transitionDuration: 400, transitionTimingFunction: "ease-out" }}
      />
    </View>
  );
}

/** A dialog's panel, rising into place as the dialog fades in. */
export function Panel(props: { class: string; style?: ViewStyle; children: JSX.Element }) {
  const arrival = createMotion({ initial: { translateY: 10, scale: 0.97 } });
  arrival.play({ keyframes: { translateY: [10, 0], scale: [0.97, 1] }, spring: { stiffness: 420, damping: 36 } });
  return (
    <View class={props.class} style={{ ...props.style, transform: arrival.style.transform }}>
      {props.children}
    </View>
  );
}

/** A question over the main window (`<Prompt />`), where the system's alert opens on whatever display it picks. */
type Question = {
  title: string;
  description?: string;
  /** Choices asked with the question, between its text and its buttons. */
  body?: () => JSX.Element;
  cancel: string;
  /** The answers, right of `cancel` in this order: `ask` resolves with the chosen one's `id`. Those
   * with a `detail`, what choosing it gives (if it is one thing), are tall and share the panel's width. */
  actions: { id: string; label: string; variant?: Variant; detail?: () => string }[];
};

type Action = Question["actions"][number];

/** An answer that says what choosing it gives. */
function Choice(props: Action & { onPress: () => void }) {
  const variant = props.variant ?? "secondary";
  return (
    <View
      role="button"
      testID={`ask-${props.id}`}
      accessibilityLabel={`${props.label} ${props.detail?.() ?? ""}`.trim()}
      onPress={props.onPress}
      class={`${props.detail?.() ? "h-16" : "h-12"} flex-1 items-center justify-center rounded-[16px] corner-squircle transition-all duration-100 active:scale-[0.97] motion-reduce:active:scale-100 ${surfaces[variant]}`}
    >
      <Text class={`text-[20px] font-bold tracking-tight ${labels[variant]}`}>{props.label}</Text>
      {props.detail?.() ? <Text class={`text-[11px] tabular-nums ${variant === "primary" ? "text-primary-foreground" : "text-muted-foreground"}`}>{props.detail()}</Text> : null}
    </View>
  );
}

const question = signal<(Question & { answer: (id: string | null) => void }) | null>(null);

/** Asks `q` over the main window: resolves with the chosen action's `id`, or `null` when cancelled. */
export function ask(q: Question): Promise<string | null> {
  return new Promise((resolve) => question.set({ ...q, answer: resolve }));
}

function answer(id: string | null) {
  const q = untracked(question);
  question.set(null);
  q?.answer(id);
}

/** The questions `ask` puts, centered over the window it is in, above any other dialog. */
export function Prompt() {
  return (
    <Dialog
      testID="prompt"
      open={question() !== null}
      animation="fade"
      role="alertdialog"
      accessibilityLabel={question()?.title}
      accessibilityDescription={question()?.description}
      onOpenChange={(e) => !e.open && answer(null)}
      backdropClass="bg-[#00000026]"
      class="flex-1 items-center justify-center"
    >
      {() => {
        const q = question();
        if (!q) return null;
        return (
          <Panel class="w-[400px] gap-5 rounded-[26px] corner-squircle p-5" style={glass("panel")}>
            <View class="gap-1">
              <Text role="header" class="text-[17px] font-bold tracking-tight text-popover-foreground">{q.title}</Text>
              {q.description ? <Text class="text-[13px] leading-5 text-muted-foreground">{q.description}</Text> : null}
            </View>
            {q.body?.() ?? null}
            {q.actions.some((action) => action.detail) ? (
              <View class="gap-2">
                <View class="flex-row gap-2">
                  {q.actions.map((action) => <Choice {...action} onPress={() => answer(action.id)} />)}
                </View>
                <Button label={q.cancel} size="lg" variant="ghost" testID="ask-cancel" onPress={() => answer(null)} />
              </View>
            ) : (
              <View class="flex-row items-center gap-2">
                <Button label={q.cancel} size="lg" testID="ask-cancel" onPress={() => answer(null)} />
                <View class="flex-1" />
                {q.actions.map((action) => (
                  <Button label={action.label} size="lg" variant={action.variant} testID={`ask-${action.id}`} onPress={() => answer(action.id)} />
                ))}
              </View>
            )}
          </Panel>
        );
      }}
    </Dialog>
  );
}
