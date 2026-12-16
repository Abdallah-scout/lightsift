export type Mark = 'pick' | 'reject' | null;
export type Flag = 'soft' | 'dark' | 'bright';

export interface Photo {
  id: number; name: string; path: string; folder: string; size: number; width: number; height: number;
  camera: string | null; lens: string | null; taken_at: string | null;
  iso: number | null; shutter: number | null; aperture: number | null; focal: number | null; has_gps: number | null;
  measures: { focus: number; value_p75: number; clip_high: number };
  limits: { focus: number; value_p75: number; clip_high: number };
  flags: Flag[]; shoot: number | null; dup_group: number | null; category: string | null; suggested: boolean; mark: Mark;
}

export interface Status {
  version: string; model: string; provider: string | null; text_search: boolean;
  progress: {
    state: 'idle' | 'scanning' | 'grouping' | 'done' | 'stopped' | 'failed';
    total: number; done: number; skipped: number; errors: number; message: string;
  };
}

async function call(path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  let r: Response;
  try {
    r = await fetch(`/api/${path}`, {
      signal,
      ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new Error('LightSift is not running. Start it again with “lightsift serve”.', { cause: e });
  }
  if (!r.ok) {
    const detail: unknown = (await r.json().catch(() => null))?.detail;
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${r.status}).`);
  }
  return r;
}

export const api = {
  status: async (): Promise<Status> => (await call('status')).json(),
  photos: async (): Promise<Photo[]> => (await call('photos')).json(),
  scan: (folder: string) => call('scan', { folder }),
  stop: () => call('scan/stop', {}),
  mark: (ids: number[], mark: Mark) => call('mark', { ids, mark }),
  search: async (q: string, signal: AbortSignal): Promise<[number, number][]> =>
    (await call(`search?q=${encodeURIComponent(q)}`, undefined, signal)).json(),
  similar: async (id: number): Promise<[number, number][]> => (await call(`photos/${id}/similar?limit=40`)).json(),
  download: async (ids: number[], format: 'csv' | 'json' | 'sheet') => {
    const r = await call('export', { ids, format });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await r.blob());
    a.download = /filename="(.+)"/.exec(r.headers.get('Content-Disposition') ?? '')?.[1] ?? 'lightsift';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  },
};

export const imageUrl = (id: number, size: 480 | 1600) => `/api/photos/${id}/image?size=${size}`;

export const exposureText = (p: Photo) =>
  [
    p.focal && `${Math.round(p.focal)} mm`,
    p.aperture && `f/${+p.aperture.toFixed(1)}`,
    p.shutter && (p.shutter >= 0.5 ? `${+p.shutter.toFixed(1)} s` : `1/${Math.round(1 / p.shutter)} s`),
    p.iso && `ISO ${p.iso}`,
  ].filter(Boolean).join('  ');

export const FLAG_TEXT: Record<Flag, string> = { soft: 'Soft', dark: 'Dark', bright: 'Blown highlights' };
