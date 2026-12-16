import { useState } from 'react';
import { api } from './api';

export function ScanForm({ busy, onStarted }: { busy: boolean; onStarted: () => void }) {
  const [folder, setFolder] = useState('');
  const [error, setError] = useState('');
  return (
    <form
      className="scanform"
      onSubmit={(e) => {
        e.preventDefault();
        setError('');
        api
          .scan(folder)
          .then(onStarted)
          .catch((x: unknown) => setError(x instanceof Error ? x.message : String(x)));
      }}
    >
      <h2>Put a folder on the light table</h2>
      <p>LightSift reads your photos and never changes, moves or deletes them. Nothing leaves this computer.</p>
      <label htmlFor="folder">Folder path</label>
      <div className="row">
        <input
          id="folder"
          value={folder}
          onChange={(e) => setFolder(e.target.value)}
          placeholder="C:\Photos\2026 spring camp"
          required
          autoFocus
          spellCheck={false}
          aria-describedby={error ? 'folder-error' : undefined}
        />
        <button className="primary" disabled={busy || !folder.trim()}>
          {busy ? 'Scanning' : 'Scan folder'}
        </button>
      </div>
      {error && (
        <p id="folder-error" className="bad" role="alert">
          {error}
        </p>
      )}
    </form>
  );
}
