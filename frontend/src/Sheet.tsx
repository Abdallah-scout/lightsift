import { useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type Ref } from 'react';
import { FLAG_TEXT, imageUrl, type Photo } from './api';
import { layoutRows, verticalNeighbour, visibleRows, type Section } from './layout';
import { Pencil } from './Pencil';

const GAP = 14;
const CAPTION = 26;
const SIDE = 24;

export interface SheetHandle {
  reveal: (id: number) => void;
  vertical: (index: number, d: 1 | -1) => number;
}
interface Props {
  ref: Ref<SheetHandle>;
  sections: Section<Photo>[];
  current?: number;
  onSelect: (id: number) => void;
  onOpen: () => void;
}

/** The contact sheet. Only strips near the screen are in the page, so a large library scrolls like a small one. */
export function Sheet({ ref, sections, current, onSelect, onOpen }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ width: 0, height: 0, top: 0 });

  useLayoutEffect(() => {
    const el = box.current!;
    const read = () => setView({ width: el.clientWidth - 2 * SIDE, height: el.clientHeight, top: el.scrollTop });
    const watch = new ResizeObserver(read);
    watch.observe(el);
    el.addEventListener('scroll', read, { passive: true });
    return () => {
      watch.disconnect();
      el.removeEventListener('scroll', read);
    };
  }, []);

  const target = view.width < 600 ? 130 : 190;
  const { rows, height } = useMemo(() => layoutRows(sections, view.width, target, GAP, CAPTION), [sections, view.width, target]);

  useImperativeHandle(
    ref,
    () => ({
      reveal: (id) => {
        const el = box.current!;
        const row = rows.find((r) => r.frames.some((f) => f.item.id === id));
        if (!row) return;
        const bottom = row.top + row.height + 2 * GAP;
        if (row.top < el.scrollTop) el.scrollTop = row.top - GAP;
        else if (bottom > el.scrollTop + el.clientHeight) el.scrollTop = bottom - el.clientHeight;
      },
      vertical: (i, d) => verticalNeighbour(rows, i, d),
    }),
    [rows],
  );

  // Keyboard focus follows the selected photo, but is never taken from another part of the page.
  useEffect(() => {
    if (document.activeElement?.classList.contains('frame')) {
      box.current?.querySelector<HTMLElement>('.frame[aria-current=true]')?.focus({ preventScroll: true });
    }
  }, [current, view.top]);

  return (
    <div className="sheet" ref={box}>
      <div style={{ height, position: 'relative' }}>
        {visibleRows(rows, view.top - 600, view.top + view.height + 600).map((r) => (
          <div key={r.heading ?? r.frames[0]!.item.id} className="strip" style={{ top: r.top, height: r.height }}>
            {r.heading && <h2>{r.heading}</h2>}
            {r.frames.map(({ item: p, index, x, width }) => {
              const warnings = p.flags.map((f) => FLAG_TEXT[f]).join(', ');
              return (
                <button
                  key={p.id}
                  className="frame"
                  data-mark={p.mark}
                  aria-current={p.id === current}
                  aria-label={[p.name, p.mark && `marked ${p.mark}`, warnings].filter(Boolean).join(', ')}
                  style={{ left: x, width }}
                  onClick={() => onSelect(p.id)}
                  onDoubleClick={onOpen}
                >
                  <span className="neg" style={{ height: r.height - CAPTION }}>
                    <img src={imageUrl(p.id, 480)} alt="" decoding="async" draggable={false} />
                    <Pencil mark={p.mark} />
                  </span>
                  <span className="edge">
                    <b>{index + 1}</b>
                    <i>{warnings}</i>
                  </span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
