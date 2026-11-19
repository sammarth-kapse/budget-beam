// End-to-end checks of the demo screen against the real exports in $BUDGET_BEAM_DATA/demo and
// the live server (demo/serve.py), which holds one experiment at a time: a test that needs the
// live search waits for its experiment to load.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const FOOTER = "Left: one query searched live on this laptop. Right: recorded results on a quiet machine. " +
  "Nothing on the right is measured live.";
const SHOTS = join(process.env.BUDGET_BEAM_DATA ?? "data", "demo", "shots");
const LOAD = 240_000;  // loading GIST1M's live engine takes about a minute

test.describe.configure({ timeout: 420_000 });

async function open(page: Page, exp = "msmarco1m") {
  await page.goto("/");
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "msmarco1m");
  if (exp !== "msmarco1m") {
    await page.getByTestId(`graph-${exp}`).click();
    await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", exp);
  }
}

async function liveReady(page: Page) {
  try {
    await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", "ready", { timeout: LOAD });
  } catch (err) {
    throw new Error(`the live search did not get ready: ${await page.getByTestId("live-state").textContent()}`);
  }
  await expect(page.getByTestId("screen")).not.toHaveAttribute("data-live", /pending|none/, { timeout: 60_000 });
  const error = page.getByTestId("live-error");
  if (await error.count()) throw new Error(`live search answered with an error: ${await error.textContent()}`);
}

async function doc(page: Page, exp: string) {
  return (await page.request.get(`/data/${exp}.json`)).json();
}

test("opens on MS MARCO HNSW at 0.95, typical query, with the footer and every control", async ({ page }) => {
  await open(page);
  const screen = page.getByTestId("screen");
  await expect(screen).toHaveAttribute("data-target", "0.95");
  await expect(screen).toHaveAttribute("data-sel", "typical");
  await expect(page.getByTestId("footer")).toHaveText(FOOTER);
  for (const key of ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"]) await expect(page.getByTestId(`target-${key}`)).toBeVisible();
  for (const sel of ["all", "typical", "hard", "loss", "easy", "random"]) await expect(page.getByTestId(`pick-${sel}`)).toBeVisible();
  for (const id of ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m"]) await expect(page.getByTestId(`graph-${id}`)).toBeEnabled();
  // the default stop markers: matched fixed ef, Budget Beam, the best tuned one-shot, the oracle
  const d = await doc(page, "msmarco1m");
  await expect(page.getByTestId("marker-fixed_matched")).toBeVisible();
  await expect(page.getByTestId("marker-budget_beam")).toBeVisible();
  await expect(page.getByTestId(`marker-${d.targets["0.95"].best_tuned}`)).toBeVisible();
  await expect(page.getByTestId("marker-oracle")).toBeAttached();
  await expect(page.getByTestId("marker-patience")).toHaveCount(0);
});

test("query buttons and keys show the stored picks; All overlays them", async ({ page }) => {
  await open(page);
  const d = await doc(page, "msmarco1m");
  const picks = d.targets["0.95"].picks;
  const screen = page.getByTestId("screen");
  for (const [key, name] of [["t", "typical"], ["h", "hard"], ["l", "loss"], ["e", "easy"]]) {
    await page.keyboard.press(key);
    await expect(screen).toHaveAttribute("data-sel", name);
    await expect(screen).toHaveAttribute("data-query", String(picks[name].test_index));
    await expect(page.getByTestId("query-line")).toContainText(`#${picks[name].test_index}`);
    await expect(page.getByTestId("decision-strip")).toBeVisible();
  }
  await page.getByTestId("pick-random").click();
  await expect(screen).toHaveAttribute("data-query", String(d.meta.random.test_indices[0]));
  await page.getByTestId("pick-random").click();
  await expect(screen).toHaveAttribute("data-query", String(d.meta.random.test_indices[1]));
  await page.getByTestId("pick-all").click();
  await expect(screen).toHaveAttribute("data-sel", "all");
  const n = ["typical", "hard", "loss", "easy"].filter((p) => picks[p]).length;
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-lines", String(n));
  for (const p of ["typical", "hard", "loss", "easy"]) if (picks[p]) await expect(page.getByTestId(`label-${p}`)).toBeVisible();
  await expect(page.getByTestId("decision-strip")).toHaveCount(0);
  await expect(page.getByTestId("band")).toHaveCount(0);  // hatching in the single view only
});

test("targets move the markers on the same query in 150 ms, without reloading data", async ({ page }) => {
  const fetched: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/data/")) fetched.push(r.url()); });
  await open(page);
  await page.keyboard.press("h");
  const query = await page.getByTestId("screen").getAttribute("data-query");
  const before = fetched.length;
  const xs = new Set<string>();
  for (const [i, key] of ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"].entries()) {
    await page.keyboard.press(String(i + 1));
    await expect(page.getByTestId("screen")).toHaveAttribute("data-target", key);
    await expect(page.getByTestId("screen")).toHaveAttribute("data-query", query!);
    const bb = page.getByTestId("marker-budget_beam");
    if (await bb.count()) {
      xs.add((await bb.getAttribute("data-x"))!);
      expect(await bb.evaluate((el) => getComputedStyle(el).transitionDuration)).toBe("0.15s");
    }
  }
  await page.getByTestId("target-0.95").click();
  await expect(page.getByTestId("speedup")).toContainText("exactly 0.95 recall");
  expect(xs.size).toBeGreaterThan(1);
  expect(fetched.length).toBe(before);
});

test("the Time | Distances switch flips both halves", async ({ page }) => {
  await open(page);
  await liveReady(page);
  const d = await doc(page, "msmarco1m");
  const bb = d.targets["0.95"].recorded.rows.find((r: { method: string }) => r.method === "budget_beam");
  const row = page.getByTestId("speedup-row-budget_beam");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("method-table")).toHaveAttribute("data-mode", "time");
  await expect(row).toHaveAttribute("data-value", bb.time.ratio[0].toFixed(4));
  await expect(page.getByTestId("live-label")).toContainText("live on this laptop · 100 runs");
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(/^\d/);
  await expect(page.getByTestId("note-oracle")).toContainText("distances only");
  await page.getByTestId("mode-dist").click();
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "dist");
  await expect(page.getByTestId("method-table")).toHaveAttribute("data-mode", "dist");
  await expect(row).toHaveAttribute("data-value", bb.dist.ratio[0].toFixed(4));
  const typical = d.queries.find((q: { test_index: number }) => q.test_index === d.targets["0.95"].picks.typical.test_index);
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(typical.rules["0.95"].budget_beam.dist.toLocaleString("en-US"));
  await page.keyboard.press("m");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
});

test("the method legend toggles stop markers", async ({ page }) => {
  await open(page);
  await expect(page.getByTestId("marker-patience")).toHaveCount(0);
  await page.getByTestId("legend-patience").click();
  await expect(page.getByTestId("marker-patience")).toBeVisible();
  await page.getByTestId("legend-budget_beam").click();
  await expect(page.getByTestId("marker-budget_beam")).toHaveCount(0);
  await page.getByTestId("legend-patience").click();
  await page.getByTestId("legend-budget_beam").click();
  await expect(page.getByTestId("marker-patience")).toHaveCount(0);
  await expect(page.getByTestId("marker-budget_beam")).toBeVisible();
});

test("a loss is drawn as a loss", async ({ page }) => {
  await open(page);
  await page.keyboard.press("l");
  await expect(page.getByTestId("band")).toHaveAttribute("data-style", "loss");
  await expect(page.getByTestId("band")).toContainText("Loss");
  await expect(page.getByTestId("loss-budget_beam")).toBeVisible();
  await page.keyboard.press("t");
  await expect(page.getByTestId("band")).toHaveAttribute("data-style", "saved");
});

test("graph switch: loading state, then the live search; the authors' block is hidden on NSG", async ({ page }) => {
  await open(page);
  await liveReady(page);  // the server holds msmarco1m, so NSG must load
  await page.getByTestId("graph-msmarco1m_nsg").click();
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", "loading");
  await expect(page.getByTestId("authors")).toHaveAttribute("data-present", "0");
  await expect(page.getByTestId("authors-none")).toContainText("not run on this graph");
  await liveReady(page);
  await expect(page.getByTestId("screen")).toHaveAttribute("data-live", /:ok$/);
  await page.getByTestId("graph-msmarco1m").click();
  await expect(page.getByTestId("authors")).toHaveAttribute("data-present", "1");
  await expect(page.getByTestId("author-row-darth")).toBeVisible();
});

test("GIST1M at 0.98: out-of-range rows are written, never dropped", async ({ page }) => {
  await open(page, "gist1m");
  await page.getByTestId("target-0.98").click();
  const d = await doc(page, "gist1m");
  const rows = d.targets["0.98"].recorded.rows;
  await expect(page.locator("[data-testid^=speedup-row-]")).toHaveCount(rows.length);
  await expect(page.getByTestId("speedup-row-one_shot_cap256")).toHaveAttribute("data-note", /out of range/);
  await expect(page.getByTestId("row-budget_beam")).toHaveAttribute("data-out", "1");
  await expect(page.getByTestId("row-budget_beam")).toContainText("out of range");
  await expect(page.getByTestId("author-row-darth_ef1024")).toContainText("refused");
});

test("screenshots: All, Typical, Hard, Loss at 0.95 on msmarco1m and GIST1M at 0.97", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await open(page);
  for (const [key, name] of [["a", "all"], ["t", "typical"], ["h", "hard"], ["l", "loss"]]) {
    await page.keyboard.press(key);
    await liveReady(page);
    await page.waitForTimeout(250);  // let the 150 ms marker move finish
    await page.screenshot({ path: join(SHOTS, `msmarco1m_0.95_${name}.png`) });
  }
  await page.getByTestId("graph-gist1m").click();
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "gist1m");
  await page.getByTestId("target-0.97").click();
  await page.keyboard.press("t");  // GIST1M's typical pick at 0.97
  await liveReady(page);
  await page.waitForTimeout(250);
  await page.screenshot({ path: join(SHOTS, "gist1m_0.97_typical.png") });
});
