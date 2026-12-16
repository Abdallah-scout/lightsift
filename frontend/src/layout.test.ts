import { describe, expect, it } from 'vitest';
import { layoutRows, verticalNeighbour, visibleRows } from './layout';

const photos = Array.from({ length: 500 }, (_, i) => ({ id: i, width: i % 3 ? 3000 : 2000, height: i % 3 ? 2000 : 3000 }));

describe('layoutRows', () => {
  const { rows, height } = layoutRows([{ heading: 'A', items: photos.slice(0, 200) }, { items: photos.slice(200) }], 1000, 200, 8, 20);
  const strips = rows.filter((r) => r.frames.length);

  it('shows every photo once, in order', () => {
    expect(strips.flatMap((r) => r.frames.map((f) => f.item.id))).toEqual(photos.map((p) => p.id));
    expect(strips.flatMap((r) => r.frames.map((f) => f.index))).toEqual(photos.map((_, i) => i));
  });
  it('fills the width without overflowing it', () => {
    for (const r of strips) {
      const last = r.frames.at(-1)!;
      expect(last.x + last.width).toBeLessThanOrEqual(1000.01);
    }
    expect(strips[0]!.frames.at(-1)!.x + strips[0]!.frames.at(-1)!.width).toBeCloseTo(1000);
  });
  it('never overlaps rows', () => {
    for (let i = 1; i < rows.length; i++) expect(rows[i]!.top).toBeGreaterThanOrEqual(rows[i - 1]!.top + rows[i - 1]!.height - 0.01);
    expect(height).toBeGreaterThan(rows.at(-1)!.top);
  });
  it('finds the same visible rows as a full scan', () => {
    for (const from of [0, 777, 5000, height]) {
      const want = rows.filter((r) => r.top + r.height >= from && r.top <= from + 600);
      expect(visibleRows(rows, from, from + 600)).toEqual(want);
    }
  });
  it('moves up and down by position and stops at the edges', () => {
    const down = verticalNeighbour(rows, 0, 1);
    expect(strips[1]!.frames.some((f) => f.index === down)).toBe(true);
    expect(verticalNeighbour(rows, 0, -1)).toBe(0);
    expect(verticalNeighbour(rows, 499, 1)).toBe(499);
  });
  it('handles an unmeasured container and no photos', () => {
    expect(layoutRows([{ items: photos }], 0, 200, 8, 20).rows).toEqual([]);
    expect(layoutRows([], 1000, 200, 8, 20)).toEqual({ rows: [], height: 0 });
  });
});
