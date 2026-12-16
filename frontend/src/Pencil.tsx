import type { Mark } from './api';

/** Grease pencil, the way editors mark a contact sheet. Shape and colour both carry the meaning. */
export function Pencil({ mark }: { mark: Mark }) {
  if (!mark) return null;
  const strokes =
    mark === 'pick'
      ? ['M7 46C4 17 27 5 55 5c30 0 41 17 39 43-2 30-19 47-48 46C17 93 3 76 8 40c1-8 4-15 10-21']
      : ['M10 12C35 34 63 64 91 89', 'M89 10C66 36 35 65 9 91'];
  return (
    <svg className="pencil" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      {strokes.map((d) => (
        <path key={d} d={d} />
      ))}
    </svg>
  );
}
