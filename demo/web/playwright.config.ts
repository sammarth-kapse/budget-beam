import { defineConfig } from "@playwright/test";

// e2e against the built app (npm run build) served by demo/serve.py with the real exports in
// $BUDGET_BEAM_DATA/demo. Uses the installed Google Chrome (PW_CHANNEL=chromium for Playwright's).
export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:8765",
    viewport: { width: 1920, height: 1080 },
    channel: process.env.PW_CHANNEL ?? "chrome",
  },
  webServer: {
    command: "python ../serve.py --port 8765",
    url: "http://127.0.0.1:8765/data/index.json",
    reuseExistingServer: true,
    timeout: 30_000,
  },
});
