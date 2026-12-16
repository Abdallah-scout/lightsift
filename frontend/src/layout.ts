/** Justified rows, like strips on a contact sheet, and the window of rows that is on screen. */

export interface Frame<T> { item: T; index: number; x: number; width: number }
export interface Row<T> { top: number; height: number; heading?: string; frames: Frame<T>[] }
export interface Section<T> { heading?: string; items: T[] }

export const HEADING = 54;

export function layoutRows<T extends { width: number; height: number }>(
  sections: Section<T>[], width: number, target: number, gap: number, caption: number,
): { rows: Row<T>[]; height: number } {
  const rows: Row<T>[] = [];
  let top = 0;
  let index = 0;
  if (width <= 0) return { rows, height: 0 };
  for (const s of sections) {
    if (s.heading !== undefined && s.items.length) {
      rows.push({ top, height: HEADING, heading: s.heading, frames: [] });
      top += HEADING;
    }
    let line: { item: T; ratio: number }[] = [];
    const flush = (full: boolean) => {
      if (!line.length) return;
      const ratios = line.reduce((a, f) => a + f.ratio, 0);
      const room = width - gap * (line.length - 1);
      const h = full ? room / ratios : Math.min(target, room / ratios); // the last strip keeps its natural size
      let x = 0;
      const frames = line.map((f) => {
        const frame = { item: f.item, index: index++, x, width: f.ratio * h };
        x += frame.width + gap;
        return frame;
      });
      rows.push({ top, height: h + caption, frames });
      top += h + caption + gap;
      line = [];
    };
    for (const item of s.items) {
      // very long panoramas and very tall crops would break the strip
      line.push({ item, ratio: Math.min(3, Math.max(0.5, item.width / item.height)) });
      const ratios = line.reduce((a, f) => a + f.ratio, 0);
      if (ratios * target + gap * (line.length - 1) >= width) flush(true);
    }
    flush(false);
  }
  return { rows, height: top };
}

/** Rows that touch [from, to]. Rows are sorted by top, so a binary search finds the first one. */
export function visibleRows<T>(rows: Row<T>[], from: number, to: number): Row<T>[] {
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const r = rows[mid]!;
    if (r.top + r.height < from) lo = mid + 1;
    else hi = mid;
  }
  let end = lo;
  while (end < rows.length && rows[end]!.top <= to) end++;
  return rows.slice(lo, end);
}

/** Index of the frame above or below, closest to the same horizontal position. */
export function verticalNeighbour<T>(rows: Row<T>[], index: number, direction: 1 | -1): number {
  const strips = rows.filter((r) => r.frames.length);
  const at = strips.findIndex((r) => r.frames.some((f) => f.index === index));
  const next = strips[at + direction];
  const me = strips[at]?.frames.find((f) => f.index === index);
  if (!me || !next) return index;
  const centre = me.x + me.width / 2;
  const distance = (f: Frame<T>) => Math.abs(f.x + f.width / 2 - centre);
  return next.frames.reduce((a, b) => (distance(b) < distance(a) ? b : a)).index;
}
