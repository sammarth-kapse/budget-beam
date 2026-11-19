import { defineConfig } from "@playwright/test";

// e2e against the built app (npm run build) served by `python -m app.server` with the real
// exports in $BUDGET_BEAM_DATA/demo and the committed records. Uses the installed Google
// Chrome (PW_CHANNEL=chromium for Playwright's own). APP_PORT moves the server (default 8770).
const port = Number(process.env.APP_PORT ?? 8770);
export default defineConfig({
  testDir: "e2e",
  timeout: 120_000,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    viewport: { width: 1440, height: 900 },
    channel: process.env.PW_CHANNEL ?? "chrome",
  },
  webServer: {
    command: `cd ../.. && PYTHONPATH=python python -m app.server --port ${port}`,
    url: `http://127.0.0.1:${port}/api/health`,
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
