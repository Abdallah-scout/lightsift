import { useMemo } from 'react';
import { FLAG_TEXT, type Flag, type Photo } from './api';

type Field = 'category' | 'camera' | 'folder';
export type Filter =
  | { kind: 'all' | 'unmarked' | 'pick' | 'reject' | 'similar' }
  | { kind: 'flag'; value: Flag }
  | { kind: Field; value: string };
export const ALL: Filter = { kind: 'all' };

export function matches(p: Photo, f: Filter): boolean {
  switch (f.kind) {
    case 'all':
      return true;
    case 'unmarked':
      return p.mark === null;
    case 'pick':
    case 'reject':
      return p.mark === f.kind;
    case 'similar':
      return p.dup_group !== null;
    case 'flag':
      return p.flags.includes(f.value);
    default:
      return p[f.kind] === f.value;
  }
}

const value = (f: Filter) => ('value' in f ? f.value : '');
const same = (a: Filter, b: Filter) => a.kind === b.kind && value(a) === value(b);

function tally(photos: Photo[], kind: Field, limit: number): { label: string; f: Filter }[] {
  const n = new Map<string, number>();
  for (const p of photos) {
    const v = p[kind];
    if (v) n.set(v, (n.get(v) ?? 0) + 1);
  }
  return [...n]
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([v]) => ({ label: v, f: { kind, value: v } }));
}

export function Rail({ photos, filter, onFilter }: { photos: Photo[]; filter: Filter; onFilter: (f: Filter) => void }) {
  const groups = useMemo(
    () =>
      [
        {
          title: 'Sheet',
          items: [
            { label: 'All photos', f: ALL },
            { label: 'To review', f: { kind: 'unmarked' } as Filter },
            { label: 'Picks', f: { kind: 'pick' } as Filter },
            { label: 'Rejects', f: { kind: 'reject' } as Filter },
          ],
        },
        {
          title: 'Check',
          items: [
            { label: 'Similar shots', f: { kind: 'similar' } as Filter },
            ...(Object.keys(FLAG_TEXT) as Flag[]).map((v) => ({ label: FLAG_TEXT[v], f: { kind: 'flag', value: v } as Filter })),
          ],
        },
        { title: 'Subject, suggested', items: tally(photos, 'category', 12) },
        { title: 'Camera', items: tally(photos, 'camera', 8) },
        { title: 'Folder', items: tally(photos, 'folder', 12) },
      ]
        .filter((g) => g.items.length)
        .map((g) => ({ ...g, items: g.items.map((i) => ({ ...i, n: photos.filter((p) => matches(p, i.f)).length })) })),
    [photos],
  );
  return (
    <nav className="rail" aria-label="Filters">
      {groups.map((g) => (
        <section key={g.title}>
          <h2>{g.title}</h2>
          <ul>
            {g.items.map((i) => (
              <li key={i.label}>
                <button aria-pressed={same(filter, i.f)} disabled={!i.n && !same(filter, i.f)} onClick={() => onFilter(i.f)}>
                  <span>{i.label}</span>
                  <span className="n">{i.n}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </nav>
  );
}
