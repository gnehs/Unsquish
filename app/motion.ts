import { untracked, reduceMotion, type Signal, type ViewStyle } from "nsh";

const running = new WeakMap<Signal<number>, number>();

/** Stops a `glide` where it is, for a hand that takes the value over. */
export function hold(value: Signal<number>) {
  const frame = running.get(value);
  if (frame !== undefined) cancelAnimationFrame(frame);
  running.delete(value);
}

/** Moves `value` to `to` from wherever it is, settling softly; a new glide takes over from the last. */
export function glide(value: Signal<number>, to: number, ms: number, delay = 0) {
  hold(value);
  if (ms === 0 || untracked(reduceMotion)) return value.set(to);
  const from = untracked(value);
  // Timed from the first frame, so a busy moment before it does not use the motion up.
  let start: number | undefined;
  const step = () => {
    start ??= Date.now() + delay;
    const through = Math.min(1, Math.max(0, (Date.now() - start) / ms));
    value.set(from + (to - from) * (1 - Math.pow(1 - through, 4)));
    if (through < 1) running.set(value, requestAnimationFrame(step));
    else running.delete(value);
  };
  running.set(value, requestAnimationFrame(step));
}

let batch = { at: 0, size: 0 };

/** The delay before something enters, in ms, so things added together arrive one after another. */
export function wave() {
  const at = Date.now();
  batch = at - batch.at < 50 ? { at, size: batch.size + 1 } : { at, size: 0 };
  return Math.min(batch.size, 7) * 50;
}

/** The transition of a view that moves to a new place; it jumps there when the user asks for less motion.
 * nsh has none for a view's left, width or height, which `glide` moves instead. */
export function springing(property: "transform" | "opacity, transform", stiffness: number, damping: number): ViewStyle {
  if (reduceMotion()) return { transitionProperty: "none" };
  return { transitionProperty: property, transitionTimingFunction: `spring(${stiffness}, ${damping})` };
}
