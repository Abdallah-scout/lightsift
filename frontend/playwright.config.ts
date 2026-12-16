import { defineConfig } from '@playwright/test';

// The test server makes its own pictures and needs no model weights: see tests/serve_fixture.py.
const python = process.env.PYTHON ?? (process.platform === 'win32' ? '..\\.venv\\Scripts\\python' : '../.venv/bin/python');
export default defineConfig({
  testDir: 'e2e',
  workers: 1,
  use: { baseURL: 'http://127.0.0.1:8431', channel: 'chrome', viewport: { width: 1440, height: 900 } },
  webServer: { command: `${python} ../tests/serve_fixture.py 8431`, url: 'http://127.0.0.1:8431/api/status', reuseExistingServer: false },
});
