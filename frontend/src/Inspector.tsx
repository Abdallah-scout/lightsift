import { exposureText, FLAG_TEXT, imageUrl, type Mark, type Photo } from './api';
import { Pencil } from './Pencil';

interface Props {
  photo?: Photo;
  group: Photo[];
  onMark: (p: Photo, m: Mark) => void;
  onSimilar: (p: Photo) => void;
  onSelect: (id: number) => void;
  onOpen: () => void;
}

const KEYS = [
  ['Arrows', 'move'],
  ['P', 'pick'],
  ['X', 'reject'],
  ['Z', 'undo'],
  ['Space', 'loupe'],
];

export function Inspector({ photo: p, group, onMark, onSimilar, onSelect, onOpen }: Props) {
  if (!p) {
    return (
      <aside className="inspector" aria-label="Photo details">
        <p className="hint">Select a photo to see what was measured.</p>
        <dl className="keys">
          {KEYS.map(([k, what]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{what}</dd>
            </div>
          ))}
        </dl>
      </aside>
    );
  }
  const settings = exposureText(p);
  const facts: [string, string | null | false][] = [
    ['Size', `${p.width} × ${p.height}, ${(p.size / 1e6).toFixed(1)} MB`],
    ['Taken', p.taken_at && p.taken_at.replace('T', ' ')],
    ['Camera', p.camera],
    ['Lens', p.lens],
    ['Location', p.has_gps === null && 'The header of this file could not be read. It may contain a GPS position.'],
    ['Location', p.has_gps === 1 && 'This file contains its GPS position. Remove it before you share the photo.'],
  ];
  return (
    <aside className="inspector" aria-label="Photo details">
      <button className="preview" onClick={onOpen} aria-label={`Open ${p.name} in the loupe`}>
        <img src={imageUrl(p.id, 480)} alt="" style={{ aspectRatio: `${p.width} / ${p.height}` }} />
      </button>
      <h2 title={p.path}>{p.name}</h2>
      {settings && <p className="settings">{settings}</p>}
      <div className="row">
        <button aria-pressed={p.mark === 'pick'} onClick={() => onMark(p, p.mark === 'pick' ? null : 'pick')}>
          Pick <kbd>P</kbd>
        </button>
        <button aria-pressed={p.mark === 'reject'} onClick={() => onMark(p, p.mark === 'reject' ? null : 'reject')}>
          Reject <kbd>X</kbd>
        </button>
      </div>

      <h3>Measured</h3>
      <Scale label="Focus" text={p.measures.focus.toFixed(2)} fill={p.measures.focus} limit={p.limits.focus} warn={p.flags.includes('soft')} />
      <Scale
        label="Brightness"
        text={String(Math.round(p.measures.value_p75))}
        fill={p.measures.value_p75 / 255}
        limit={p.limits.value_p75 / 255}
        warn={p.flags.includes('dark')}
      />
      <Scale
        label="Blown highlights"
        text={`${(p.measures.clip_high * 100).toFixed(1)}%`}
        fill={p.measures.clip_high * 10}
        limit={p.limits.clip_high * 10}
        warn={p.flags.includes('bright')}
      />
      {p.flags.length > 0 && <p className="warned">{p.flags.map((f) => FLAG_TEXT[f]).join(', ')}. Look at it yourself: it can be intended.</p>}

      {group.length > 1 && (
        <>
          <h3>{group.length} similar shots</h3>
          <ul className="group">
            {group.map((g) => (
              <li key={g.id}>
                <button aria-current={g.id === p.id} onClick={() => onSelect(g.id)} aria-label={g.name}>
                  <img src={imageUrl(g.id, 480)} alt="" loading="lazy" />
                  <Pencil mark={g.mark} />
                </button>
                <span>{g.suggested ? 'Suggested' : `Focus ${g.measures.focus.toFixed(2)}`}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      <button onClick={() => onSimilar(p)}>Find photos like this</button>

      <h3>File</h3>
      <dl className="facts">
        {facts.map(
          ([k, v]) =>
            v && (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ),
        )}
      </dl>
    </aside>
  );
}

/** A bar with a tick at the warning limit. */
function Scale({ label, text, fill, limit, warn }: { label: string; text: string; fill: number; limit: number; warn: boolean }) {
  return (
    <div className="scale" data-warn={warn}>
      <span>{label}</span>
      <span>{text}</span>
      <div>
        <i style={{ width: `${Math.min(1, fill) * 100}%` }} />
        <b style={{ left: `${limit * 100}%` }} />
      </div>
    </div>
  );
}
