import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, type Mark, type Photo, type Status } from './api';
import { Inspector } from './Inspector';
import type { Section } from './layout';
import { Loupe } from './Loupe';
import { ALL, matches, Rail, type Filter } from './Rail';
import { ScanForm } from './ScanForm';
import { Sheet, type SheetHandle } from './Sheet';

const date = new Intl.DateTimeFormat('en-GB', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
type Theme = 'darkroom' | 'table';

export function App() {
  const [status, setStatus] = useState<Status>();
  const [photos, setPhotos] = useState<Photo[]>();
  const [filter, setFilter] = useState<Filter>(ALL);
  const [query, setQuery] = useState('');
  const [ranking, setRanking] = useState<{ label: string; ids: number[] }>();
  const [current, setCurrent] = useState<number>();
  const [loupe, setLoupe] = useState(false);
  const [adding, setAdding] = useState(false);
  const [scans, setScans] = useState(0); // counts started scans, to restart polling
  const [error, setError] = useState('');
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem('theme') as Theme | null) ?? 'darkroom');
  const sheet = useRef<SheetHandle>(null);
  const undo = useRef<{ id: number; mark: Mark }[]>([]);

  const fail = useCallback((e: unknown) => setError(e instanceof Error ? e.message : String(e)), []);
  const reload = useCallback(() => api.photos().then(setPhotos).catch(fail), [fail]);
  const busy = status?.progress.state === 'scanning' || status?.progress.state === 'grouping';

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);
  useEffect(() => void reload(), [reload]);

  // Poll while a scan runs, and only then.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let live = true;
    const tick = async (wasBusy: boolean) => {
      try {
        const s = await api.status();
        if (!live) return;
        setStatus(s);
        const now = s.progress.state === 'scanning' || s.progress.state === 'grouping';
        if (wasBusy && !now) {
          void reload();
          if (s.progress.state === 'failed') setError(`The scan stopped: ${s.progress.message}`);
        }
        if (now) timer = setTimeout(() => void tick(true), 500);
      } catch (e) {
        if (live) fail(e);
      }
    };
    void tick(scans > 0);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [scans, reload, fail]);

  // Search while typing. An answer that arrives after the next key press is dropped.
  useEffect(() => {
    const q = query.trim();
    if (!q) return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      api
        .search(q, abort.signal)
        .then((hits) => setRanking({ label: `“${q}”`, ids: hits.map(([id]) => id) }))
        .catch((e: unknown) => {
          if (!abort.signal.aborted) fail(e);
        });
    }, 250);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [query, fail]);

  const clearRanking = useCallback(() => {
    setQuery('');
    setRanking(undefined);
  }, []);

  const sections = useMemo<Section<Photo>[]>(() => {
    const shown = (photos ?? []).filter((p) => matches(p, filter));
    if (ranking) {
      const byId = new Map(shown.map((p) => [p.id, p]));
      return [{ items: ranking.ids.flatMap((id) => byId.get(id) ?? []) }];
    }
    const key = filter.kind === 'similar' ? 'dup_group' : 'shoot';
    const groups = new Map<number | null, Photo[]>();
    for (const p of shown) groups.set(p[key], [...(groups.get(p[key]) ?? []), p]);
    return [...groups].map(([n, items], i) => ({
      heading:
        key === 'dup_group' ? `Group ${i + 1}, ${items.length} shots` : n === null ? 'No date' : date.format(new Date(items[0]!.taken_at!)),
      items,
    }));
  }, [photos, filter, ranking]);
  const flat = useMemo(() => sections.flatMap((s) => s.items), [sections]);
  const at = flat.findIndex((p) => p.id === current);
  const photo = at >= 0 ? flat[at] : undefined;

  const go = useCallback(
    (i: number) => {
      const p = flat[Math.max(0, Math.min(flat.length - 1, i))];
      if (!p) return;
      setCurrent(p.id);
      sheet.current?.reveal(p.id);
    },
    [flat],
  );

  const mark = useCallback(
    (p: Photo, value: Mark, remember = true) => {
      if (remember) undo.current.push({ id: p.id, mark: p.mark });
      const apply = (m: Mark) => setPhotos((all) => all?.map((x) => (x.id === p.id ? { ...x, mark: m } : x)));
      apply(value);
      api.mark([p.id], value).catch((e: unknown) => {
        apply(p.mark);
        fail(e);
      });
    },
    [fail],
  );

  const similar = useCallback(
    (p: Photo) => {
      setQuery('');
      setFilter(ALL);
      setLoupe(false);
      api
        .similar(p.id)
        .then((hits) => setRanking({ label: p.name, ids: hits.map(([id]) => id) }))
        .catch(fail);
    },
    [fail],
  );

  const select = (id: number) => {
    if (!flat.some((p) => p.id === id)) {
      setFilter(ALL);
      clearRanking();
    }
    setCurrent(id);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || el.closest('input, select, dialog')) return;
      const key = e.key.toLowerCase();
      const across = key === 'arrowright' ? 1 : key === 'arrowleft' ? -1 : 0;
      const down = key === 'arrowdown' ? 1 : key === 'arrowup' ? -1 : 0;
      if (across) go(at < 0 ? 0 : at + across);
      else if (down) go(at < 0 ? 0 : loupe ? at + down : (sheet.current?.vertical(at, down) ?? at));
      else if (key === ' ' && photo) setLoupe(!loupe);
      else if (key === 'escape' && loupe) setLoupe(false);
      else if (photo && (key === 'p' || key === 'x')) {
        const value = key === 'p' ? 'pick' : 'reject';
        const same = photo.mark === value;
        mark(photo, same ? null : value);
        if (!same) {
          // Marking moves on to the next photo. In a filtered view this photo may leave the sheet.
          const next = flat[at + 1] ?? flat[at - 1];
          if (filter.kind === 'unmarked' && next) setCurrent(next.id);
          else go(at + 1);
        }
      } else if (key === 'z') {
        const last = undo.current.pop();
        const p = photos?.find((x) => x.id === last?.id);
        if (last && p) {
          mark(p, last.mark, false);
          setCurrent(p.id);
        }
      } else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [at, filter.kind, flat, go, loupe, mark, photo, photos]);

  if (!photos || !status) {
    return <main className="blank">{error ? <p role="alert">{error}</p> : <p className="edge">Opening library</p>}</main>;
  }
  const { progress } = status;
  const started = () => {
    setAdding(false);
    setScans((n) => n + 1);
  };

  return (
    <div className="app">
      <header className="bar">
        <h1>
          <img src="/mark.svg" alt="" width="26" height="26" />
          LightSift
        </h1>
        <input
          type="search"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            if (!e.target.value.trim()) setRanking(undefined);
          }}
          disabled={!status.text_search || !photos.length}
          placeholder={status.text_search ? 'Describe a photo: boats at sunset' : 'Text search is off. Run: lightsift fetch-model'}
          aria-label="Search photos by description"
          maxLength={300}
        />
        <div className="actions">
          {photos.length > 0 && <Export ids={flat.map((p) => p.id)} onError={fail} />}
          <button onClick={() => setTheme(theme === 'darkroom' ? 'table' : 'darkroom')}>{theme === 'darkroom' ? 'Light mode' : 'Dark mode'}</button>
          {photos.length > 0 && (
            <button onClick={() => setAdding(true)} disabled={busy}>
              Add folder
            </button>
          )}
        </div>
      </header>

      {busy && (
        <div className="scan" role="status">
          <progress max={progress.total || 1} value={progress.state === 'grouping' ? undefined : progress.done} aria-label="Scan progress" />
          <span>
            {progress.state === 'grouping' ? 'Grouping similar shots' : `${progress.done} of ${progress.total} photos analysed`}
            {progress.errors > 0 && `, ${progress.errors} could not be read`}
          </span>
          <button onClick={() => void api.stop().catch(fail)}>Stop</button>
        </div>
      )}
      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button onClick={() => setError('')}>Dismiss</button>
        </div>
      )}

      {photos.length === 0 ? (
        <main className="start">
          <ScanForm busy={busy} onStarted={started} />
        </main>
      ) : (
        <div className="work">
          <Rail
            photos={photos}
            filter={filter}
            onFilter={(f) => {
              setFilter(f);
              clearRanking();
            }}
          />
          <main className="table">
            {ranking && (
              <p className="ranked">
                Closest to {ranking.label}, best match first
                <button onClick={clearRanking}>Clear</button>
              </p>
            )}
            {flat.length ? (
              <Sheet ref={sheet} sections={sections} current={current} onSelect={setCurrent} onOpen={() => setLoupe(true)} />
            ) : (
              <p className="nothing">No photos here. Choose another filter.</p>
            )}
          </main>
          <Inspector
            photo={photo}
            group={photo?.dup_group ? photos.filter((p) => p.dup_group === photo.dup_group) : []}
            onMark={mark}
            onSimilar={similar}
            onSelect={select}
            onOpen={() => setLoupe(true)}
          />
        </div>
      )}
      {loupe && photo && (
        <Loupe
          photo={photo}
          next={flat[at + 1]}
          position={`${at + 1} / ${flat.length}`}
          onClose={() => setLoupe(false)}
          onMark={mark}
          onStep={(d) => go(at + d)}
        />
      )}
      {adding && (
        <dialog
          ref={(d) => {
            if (d && !d.open) d.showModal();
          }}
          onClose={() => setAdding(false)}
        >
          <ScanForm busy={busy} onStarted={started} />
          <button className="quiet" onClick={() => setAdding(false)}>
            Cancel
          </button>
        </dialog>
      )}
    </div>
  );
}

function Export({ ids, onError }: { ids: number[]; onError: (e: unknown) => void }) {
  const [working, setWorking] = useState(false);
  return (
    <select
      value=""
      disabled={working || !ids.length}
      aria-label={`Export the ${ids.length} photos shown`}
      onChange={(e) => {
        setWorking(true);
        api
          .download(ids, e.target.value as 'csv' | 'json' | 'sheet')
          .catch(onError)
          .finally(() => setWorking(false));
      }}
    >
      <option value="" disabled hidden>
        {working ? 'Exporting' : `Export ${ids.length}`}
      </option>
      <option value="sheet">Contact sheet (PDF)</option>
      <option value="csv">Spreadsheet (CSV)</option>
      <option value="json">Data (JSON)</option>
    </select>
  );
}
