import { useEffect, useRef, type CSSProperties } from 'react';
import { exposureText, FLAG_TEXT, imageUrl, type Mark, type Photo } from './api';
import { Pencil } from './Pencil';

interface Props {
  photo: Photo;
  next?: Photo;
  position: string;
  onClose: () => void;
  onMark: (p: Photo, m: Mark) => void;
  onStep: (d: 1 | -1) => void;
}

export function Loupe({ photo: p, next, position, onClose, onMark, onStep }: Props) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Keep the keyboard in the loupe and give it back afterwards.
    const before = document.activeElement as HTMLElement | null;
    const rest = document.querySelector<HTMLElement>('.work');
    box.current?.focus();
    if (rest) rest.inert = true;
    return () => {
      if (rest) rest.inert = false;
      before?.focus();
    };
  }, []);
  useEffect(() => {
    if (next) new Image().src = imageUrl(next.id, 1600);
  }, [next]);
  return (
    <div className="loupe" role="dialog" aria-modal="true" aria-label={p.name} ref={box} tabIndex={-1}>
      <div className="stage">
        <span className="neg" key={p.id} style={{ '--r': p.width / p.height, backgroundImage: `url(${imageUrl(p.id, 480)})` } as CSSProperties}>
          <img src={imageUrl(p.id, 1600)} alt={p.name} />
          <Pencil mark={p.mark} />
        </span>
      </div>
      <footer>
        <span className="edge">
          <b>{position}</b>
        </span>
        <span>{p.name}</span>
        <span className="settings">{exposureText(p)}</span>
        <span className="edge">{p.flags.map((f) => FLAG_TEXT[f]).join(', ')}</span>
        <div className="actions">
          <button onClick={() => onStep(-1)} aria-label="Previous photo">
            ←
          </button>
          <button onClick={() => onStep(1)} aria-label="Next photo">
            →
          </button>
          <button aria-pressed={p.mark === 'pick'} onClick={() => onMark(p, p.mark === 'pick' ? null : 'pick')}>
            Pick
          </button>
          <button aria-pressed={p.mark === 'reject'} onClick={() => onMark(p, p.mark === 'reject' ? null : 'reject')}>
            Reject
          </button>
          <button onClick={onClose}>Close</button>
        </div>
      </footer>
    </div>
  );
}
