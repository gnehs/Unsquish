import { token } from "nsh";

/** The room kept around a frame at no zoom, for the toolbar above it and the dock below; zoomed,
 * the frame runs under both to the pane's edges. */
const INSET = { top: 64, bottom: 92, side: 20 };

/** The frame's corner radius at no zoom; it shrinks as the frame grows, so the corners look the same. */
export const RADIUS = 12;

export type Box = { width: number; height: number; left: number; top: number };

/** The middle of the room a pane of `height` leaves its frame. */
export function middle(height: number) {
  return INSET.top + Math.max(0, height - INSET.top - INSET.bottom) / 2;
}

/** The largest box of `aspect` (width over height) in the room a pane of `size` leaves, centred in it. */
export function fit(size: { width: number; height: number }, aspect: number): Box {
  const room = { width: Math.max(0, size.width - 2 * INSET.side), height: Math.max(0, size.height - INSET.top - INSET.bottom) };
  const width = Math.min(room.width, room.height * aspect);
  const height = width / aspect;
  return { width, height, left: (size.width - width) / 2, top: middle(size.height) - height / 2 };
}

export function fileUrl(path: string) {
  return "file://" + path.split("/").map(encodeURIComponent).join("/");
}

/** A frame's edge and shadow; `unit` is a screen point in a zoomed frame's own points. */
export function frameShadow(unit = 1) {
  return `0 0 0 ${0.5 * unit}px ${token("frame-line")}, 0 ${18 * unit}px ${48 * unit}px ${token("frame-shadow")}`;
}
