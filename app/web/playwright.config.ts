import { defineConfig } from "@playwright/test";
import { fileURLToPath } from "node:url";

if (process.platform === "darwin" && process.env.CODEX_SANDBOX === "seatbelt" && !process.argv.includes("--list")) {
  throw new Error(
    "The Codex macOS sandbox can abort browsers at _RegisterApplication. " +
    "Run the browser test with command-scoped approval or from regular macOS Terminal. See app/README.md.",
  );
}

// E2E against the built app served by the project's virtual environment with the real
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
    // Playwright disables Chromium's sandbox by default.
    launchOptions: { chromiumSandbox: true },
  },
  projects: [
    {name: "recorded", grep: /(?:Results|Overview):/, use: {baseURL: `http://127.0.0.1:${port + 1}`}},
    {name: "app", grepInvert: /(?:Results|Overview):/},
  ],
  webServer: [false, true].map(noLive => {
    const serverPort = noLive ? port + 1 : port;
    return {
      command: `./.venv/bin/python -m app.server --port ${serverPort}${noLive ? " --no-live" : ""}`,  // live: HNSW and NSG load at start
      cwd: fileURLToPath(new URL("../..", import.meta.url)),
      url: `http://127.0.0.1:${serverPort}/api/health`,
      reuseExistingServer: true,
      timeout: 60_000,
    };
  }),
});
