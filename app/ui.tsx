import { signal, View, Text, Image, token, type JSX, type ImageAsset, type Tokens } from "nsh";
import { Select } from "nsh/base";

import plus from "./icons/plus.svg";
import minus from "./icons/minus.svg";
import settings from "./icons/settings.svg";
import x from "./icons/x.svg";
import retry from "./icons/retry.svg";
import trash from "./icons/trash.svg";
import folder from "./icons/folder.svg";
import external from "./icons/external.svg";
import pause from "./icons/pause.svg";
import play from "./icons/play.svg";
import fit from "./icons/fit.svg";
import split from "./icons/split.svg";
import swipe from "./icons/swipe.svg";
import onion from "./icons/onion.svg";
import download from "./icons/download.svg";
import check from "./icons/check.svg";
import alert from "./icons/alert.svg";
import globe from "./icons/globe.svg";
import sun from "./icons/sun.svg";
import sliders from "./icons/sliders.svg";
import model from "./icons/model.svg";
import film from "./icons/film.svg";
import shield from "./icons/shield.svg";
import upload from "./icons/upload.svg";
import clock from "./icons/clock.svg";
import gauge from "./icons/gauge.svg";
import sparkles from "./icons/sparkles.svg";
import image from "./icons/image.svg";
import chevronLeft from "./icons/chevron-left.svg";
import chevronRight from "./icons/chevron-right.svg";
import chevrons from "./icons/chevrons.svg";

export const icons = {
  plus, minus, settings, x, retry, trash, folder, external, pause, play, fit, split, swipe, onion,
  download, check, alert, globe, sun, sliders, model, film, shield, upload, clock, gauge, sparkles, image,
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

type Variant = "primary" | "secondary" | "ghost" | "destructive";

const surfaces: Record<Variant, string> = {
  primary: "bg-primary hover:bg-primary-hover active:bg-primary-active",
  secondary: "bg-secondary border border-border hover:bg-accent active:bg-muted",
  ghost: "hover:bg-sidebar-hover active:bg-sidebar-active",
  destructive: "bg-secondary border border-border hover:bg-destructive-soft",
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

export function Button(props: {
  label?: string;
  icon?: IconName;
  variant?: Variant;
  size?: "sm" | "md";
  onPress: () => void;
  testID?: string;
  disabled?: boolean;
  tooltip?: string;
}) {
  const variant = () => props.variant ?? "secondary";
  const md = props.size === "md";
  return (
    <View
      role="button"
      testID={props.testID}
      accessibilityLabel={props.label ?? props.tooltip}
      onPress={() => !props.disabled && props.onPress()}
      class={`flex-row items-center justify-center gap-1.5 rounded-md transition-all duration-150 active:scale-[0.97] ${md ? "h-8 px-3.5" : "h-7 px-2.5"} ${props.label ? "" : md ? "w-8 px-0" : "w-7 px-0"} ${props.disabled ? "bg-muted" : surfaces[variant()]}`}
    >
      {props.icon ? <Icon name={props.icon} size={md ? 16 : 14} color={props.disabled ? "muted-foreground" : inks[variant()]} /> : null}
      {props.label ? (
        <Text class={`${md ? "text-[13px]" : "text-xs"} font-medium ${props.disabled ? "text-muted-foreground" : labels[variant()]}`}>
          {props.label}
        </Text>
      ) : null}
    </View>
  );
}

export function Segmented<T extends string | number>(props: {
  id: string;
  options: { value: T; label?: string; icon?: IconName }[];
  value: () => T;
  onChange: (value: T) => void;
  size?: "sm" | "md";
}) {
  const md = props.size === "md";
  // Where each option sits, so the thumb slides between them rather than jumping.
  const slots = signal<{ x: number; width: number }[]>([]);
  const thumb = () => slots()[props.options.findIndex((o) => o.value === props.value())];
  return (
    <View class="flex-row rounded-lg bg-segment p-[3px] gap-[2px]">
      <View
        class="absolute top-[3px] bottom-[3px] rounded-md bg-segment-thumb shadow-sm"
        style={{
          left: thumb()?.x ?? 0,
          width: thumb()?.width ?? 0,
          opacity: thumb() ? 1 : 0,
          transitionProperty: "all",
          transitionTimingFunction: "spring(520, 38)",
        }}
      />
      {props.options.map((option, index) => {
        const on = () => props.value() === option.value;
        return (
          <View
            role="button"
            testID={`${props.id}-${option.value}`}
            accessibilityLabel={option.label}
            onPress={() => props.onChange(option.value)}
            onLayout={(e) => {
              const slot = { x: e.bounds.origin.x, width: e.bounds.size.width };
              const old = slots()[index];
              if (old?.x === slot.x && old.width === slot.width) return;
              const next = slots().slice();
              next[index] = slot;
              slots.set(next);
            }}
            class={`flex-row items-center justify-center gap-1.5 rounded-md transition-colors duration-150 ${md ? "h-7 px-3" : "h-[22px] px-2"} ${on() ? "" : "hover:bg-segment-hover"}`}
          >
            {option.icon ? <Icon name={option.icon} size={14} color={on() ? "foreground" : "muted-foreground"} /> : null}
            {option.label ? (
              <Text class={`${md ? "text-[13px]" : "text-xs"} font-medium ${on() ? "text-foreground" : "text-muted-foreground"}`}>
                {option.label}
              </Text>
            ) : null}
          </View>
        );
      })}
    </View>
  );
}

export function Dropdown<T extends string>(props: {
  id: string;
  items: () => { value: T; title: string }[];
  value: () => T;
  onChange: (value: T) => void;
}) {
  return (
    <Select
      testID={props.id}
      items={props.items()}
      value={props.value()}
      onChange={(e) => e.value && props.onChange(e.value as T)}
      trigger={
        <View class="flex-row items-center gap-2 h-7 min-w-[220px] rounded-md border border-border bg-secondary pl-2.5 pr-1.5 transition-colors duration-150 hover:bg-muted">
          <Text class="flex-1 text-[13px] text-foreground line-clamp-1">{props.items().find((i) => i.value === props.value())?.title}</Text>
          <Icon name="chevrons" size={13} />
        </View>
      }
      popupClass="rounded-lg border border-border bg-popover p-1 shadow-lg"
      itemClass="rounded-md px-2.5 py-1.5 text-[13px] text-popover-foreground focus:bg-primary focus:text-primary-foreground selected:font-semibold"
    />
  );
}

/** System Settings' grouped rows: a rounded card, a hairline between rows. */
export function Group(props: { title?: string; footer?: string; children: JSX.Element }) {
  return (
    <View class="gap-1.5">
      {props.title ? <Text class="px-1 text-xs font-semibold text-muted-foreground">{props.title}</Text> : null}
      <View class="rounded-xl border border-border bg-card">{props.children}</View>
      {props.footer ? <Text class="px-1 text-[11px] leading-4 text-muted-foreground">{props.footer}</Text> : null}
    </View>
  );
}

export function Row(props: { label: string; detail?: string; icon?: IconName; danger?: boolean; last?: boolean; children?: JSX.Element }) {
  return (
    <View class={`flex-row items-center gap-3 px-3.5 py-2.5 min-h-[44px] ${props.last ? "" : "border-b border-border"}`}>
      {props.icon ? (
        <View class={`size-6 items-center justify-center rounded-md ${props.danger ? "bg-destructive" : "bg-primary"}`}>
          <Icon name={props.icon} size={14} color="primary-foreground" />
        </View>
      ) : null}
      <View class="flex-1 gap-0.5">
        <Text class="text-[13px] text-foreground">{props.label}</Text>
        {props.detail ? <Text class="text-[11px] text-muted-foreground">{props.detail}</Text> : null}
      </View>
      {props.children}
    </View>
  );
}

const fills = { primary: "bg-primary", success: "bg-success", destructive: "bg-destructive", muted: "bg-muted-foreground" };

/** `busy` pulses the bar while there is no progress to show yet. */
export function Bar(props: { value: number; tone?: "primary" | "success" | "destructive" | "muted"; height?: number; busy?: boolean }) {
  const h = props.height ?? 4;
  return (
    <View class={`w-full rounded-full bg-track overflow-hidden ${props.busy ? "animate-pulse" : ""}`} style={{ height: h }}>
      <View
        class={`rounded-full ${fills[props.tone ?? "primary"]}`}
        style={{ height: h, width: `${Math.max(0, Math.min(100, props.value))}%`, transitionProperty: "all", transitionDuration: 400, transitionTimingFunction: "ease-out" }}
      />
    </View>
  );
}
