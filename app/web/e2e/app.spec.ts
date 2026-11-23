import { fileURLToPath } from "node:url";

// End-to-end checks of the app against the real exports, the committed records and the
// live server, which holds one experiment at a time: a test that needs the live search
// waits for its experiment to load.
import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { screenText } from "../src/lib/wording";

const SHOTS = process.env.APP_SHOTS_DIR ?? join(process.env.BUDGET_BEAM_DATA ?? "data", "app", "shots");
const LOAD = 240_000;  // loading an MS MARCO live engine takes 15 to 25 s, GIST1M about a minute
const SIZES = [{ width: 1280, height: 720 }, { width: 1440, height: 900 }, { width: 1920, height: 1080 }];
const PAGES = [
  ["/", "page-overview", "Overview"],
  ["/results", "page-results", "Results"],
  ["/live", "page-live", "Live search"],
  ["/load-test", "page-load-test", "Load test"],
] as const;

test.describe.configure({ timeout: 420_000 });

async function doc(page: Page, exp: string) {
  return (await page.request.get(`/data/${exp}.json`)).json();
}

async function ready(page: Page, path: string) {
  if (path === "/") await expect(page.getByTestId("headline")).toBeVisible({ timeout: 30_000 });
  if (path === "/results") await expect(page.getByTestId("speedup")).toBeVisible({ timeout: 30_000 });
  if (path === "/live") await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", "ready", {timeout: LOAD});
}

async function submitIndex(page: Page, id: number) {
  await ready(page, "/live");
  await page.getByTestId("query-index").fill(String(id));
  await page.getByTestId("query-index").press("Enter");
  await liveOk(page);
}

async function liveOk(page: Page) {
  const live = page.getByTestId("page-live");
  try {
    await expect(live).toHaveAttribute("data-live", /ok|error/, { timeout: LOAD });
  } catch {
    throw new Error(`the live search did not answer: ${await page.getByTestId("live-state").textContent()}`);
  }
  const error = page.getByTestId("live-error");
  if (await error.count()) throw new Error(`live search refused: ${await page.locator("[data-testid=error]").textContent()}`);
  await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
}

/** Boxes that must not overlap: layout boxes, top-bar controls, card headers' parts. Two
 * boxes overlap when they share more than a pixel and neither holds the other. */
async function overlaps(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const sel = "[data-box], header h1, header [role=group], header [role=combobox], header button, section > header > div, section > header h2";
    const els = [...document.querySelectorAll<HTMLElement>(sel)].filter((e) => e.offsetParent !== null || getComputedStyle(e).position === "fixed");
    const name = (e: Element) => `${e.tagName.toLowerCase()}${e.getAttribute("data-testid") ? `#${e.getAttribute("data-testid")}` : ""}${e.getAttribute("data-box") ? `[${e.getAttribute("data-box")}]` : ""}:${(e.textContent ?? "").trim().slice(0, 24)}`;
    const out: string[] = [];
    for (let i = 0; i < els.length; i++) for (let j = i + 1; j < els.length; j++) {
      const a = els[i], b = els[j];
      if (a.contains(b) || b.contains(a)) continue;
      const r = a.getBoundingClientRect(), s = b.getBoundingClientRect();
      const w = Math.min(r.right, s.right) - Math.max(r.left, s.left);
      const h = Math.min(r.bottom, s.bottom) - Math.max(r.top, s.top);
      if (w > 1 && h > 1) out.push(`${name(a)} × ${name(b)}`);
    }
    if (document.documentElement.scrollWidth > document.documentElement.clientWidth + 1) out.push(`page scrolls sideways: ${document.documentElement.scrollWidth} > ${document.documentElement.clientWidth}`);
    return out;
  });
}

async function expectDrawer(page: Page, open: boolean) {
  await expect(page.getByTestId("nav-toggle")).toHaveAttribute("aria-expanded", String(open));
  await expect(page.getByTestId("nav")).toHaveCSS("width", open ? "232px" : "64px");
}

test("navigation: the diamond toggles the rail and desktop routes preserve its state", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("page-overview")).toBeVisible();
  await expectDrawer(page, false);

  const toggle = page.getByRole("button", { name: "Expand navigation" });
  const nav = page.getByRole("navigation", { name: "Pages" });
  await expect(toggle).toHaveAttribute("aria-controls", "page-navigation");
  await expect(nav).toHaveAttribute("id", "page-navigation");
  await expect(toggle.locator("svg")).toBeVisible();
  await toggle.hover();
  await expect(page.getByRole("tooltip")).toHaveText("Expand navigation");
  await page.mouse.move(500, 400);
  await page.keyboard.press("Tab");
  await expect(toggle).toBeFocused();
  await expect(toggle).toHaveCSS("outline-style", "solid");

  for (const open of [false, true]) {
    if (open) {
      await toggle.press("Enter");
      await expect(page.getByRole("button", { name: "Collapse navigation" })).toBeFocused();
    }
    for (const [path, id, label] of PAGES) {
      const link = nav.getByRole("link", { name: label, exact: true });
      await link.click();
      await expect(page.getByTestId(id)).toBeVisible();
      await expect(page).toHaveURL(new RegExp(`${path}$`));
      await expect(link).toHaveAttribute("aria-current", "page");
      await expectDrawer(page, open);
    }
  }
  await page.goBack();
  await expect(page.getByTestId("page-live")).toBeVisible();
  await expectDrawer(page, true);
  const collapse = page.getByRole("button", { name: "Collapse navigation" });
  await collapse.hover();
  await expect(page.getByRole("tooltip")).toHaveText("Collapse navigation");
  await collapse.press("Space");
  await expectDrawer(page, false);
  await expect(toggle).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(nav.getByRole("link", { name: "Overview", exact: true })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("page-overview")).toBeVisible();
});

test("navigation: direct routes and reloads ignore the legacy open preference", async ({ page }) => {
  await page.goto("/lab");
  await expect(page.getByTestId("page-overview")).toBeVisible();
  await expect(page.getByTestId("nav-lab")).toHaveCount(0);
  await page.addInitScript(() => localStorage.setItem("bb.nav.open", "1"));
  for (const [path, id] of PAGES) {
    await page.goto(path);
    await expect(page.getByTestId(id)).toBeVisible();
    await expectDrawer(page, false);
    await expect(page.getByTestId("nav-scrim")).toHaveCount(0);
  }
  await page.getByRole("button", { name: "Expand navigation" }).click();
  await expectDrawer(page, true);
  await page.reload();
  await expectDrawer(page, false);
});

test("navigation: on narrow screens the drawer overlays the page and restores focus when dismissed", async ({ page }) => {
  await page.setViewportSize({ width: 1000, height: 720 });
  await page.goto("/");
  const nav = page.getByTestId("nav");
  const toggle = page.getByTestId("nav-toggle");
  const scrim = page.getByTestId("nav-scrim");
  await expectDrawer(page, false);
  await toggle.press("Space");
  await expectDrawer(page, true);
  await expect(nav).toHaveAttribute("data-overlay", "1");
  await expect(scrim).toBeVisible();
  await expect.poll(async () => (await page.getByTestId("topbar").boundingBox())?.x).toBe(64);
  await expect(page.locator("[inert]").getByTestId("page-overview")).toHaveCount(1);
  await page.keyboard.press("Tab");
  await expect(nav.getByRole("link", { name: "Overview", exact: true })).toBeFocused();
  await page.keyboard.press("Escape");
  await expectDrawer(page, false);
  await expect(scrim).toHaveCount(0);
  await expect(page.locator("[inert]").getByTestId("page-overview")).toHaveCount(0);
  await expect(toggle).toBeFocused();

  await toggle.click();
  await scrim.click({ position: { x: 900, y: 400 } });
  await expectDrawer(page, false);
  await expect(toggle).toBeFocused();

  await toggle.press("Enter");
  const results = nav.getByRole("link", { name: "Results", exact: true });
  await results.press("Enter");
  await expect(page.getByTestId("page-results")).toBeVisible();
  await expect(page).toHaveURL(/\/results$/);
  await expect(results).toHaveAttribute("aria-current", "page");
  await expectDrawer(page, false);
  await expect(toggle).toBeFocused();
});

for (const size of SIZES) {
  test(`every page at ${size.width} x ${size.height}: no overlapping boxes, drawer open and closed`, async ({ page }) => {
    await page.setViewportSize(size);
    for (const [path, id] of PAGES) {
      await page.goto(path);
      await expect(page.getByTestId(id)).toBeVisible();
      await ready(page, path);
      if (path === "/results") {
        await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
        const bounds = await Promise.all(["path-chart", "decision-strip"].map(name => page.getByTestId(name).locator("svg").boundingBox()));
        expect(bounds[0]!.x).toBe(bounds[1]!.x);
        expect(bounds[0]!.width).toBe(bounds[1]!.width);
        const rows = page.getByTestId("group-ratios").locator(".group-record");
        expect(await rows.evaluateAll(elements => elements.every(el => el.scrollWidth <= el.clientWidth + 1))).toBe(true);
      }
      await expectDrawer(page, false);
      expect(await overlaps(page), `${path} at ${size.width}, drawer closed`).toEqual([]);
      await page.getByTestId("nav-toggle").click();
      await expectDrawer(page, true);
      expect(await overlaps(page), `${path} at ${size.width}, drawer open`).toEqual([]);
    }
  });
}

test("Results: the switch uses saved query timings and the corresponding recorded speedups", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await page.goto("/results");
  const d = await doc(page, "msmarco1m");
  const bb = d.targets["0.95"].recorded.rows.find((r: { method: string }) => r.method === "budget_beam");
  const row = page.getByTestId("speedup-row-budget_beam");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(row).toHaveAttribute("data-value", bb.time.ratio[0].toFixed(4));
  await expect(page.getByTestId("note-oracle")).toHaveText("Distances only");
  await page.getByTestId("mode-dist").click();
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "dist");
  await expect(row).toHaveAttribute("data-value", bb.dist.ratio[0].toFixed(4));
  const typical = d.queries.find((q: { test_index: number }) => q.test_index === d.targets["0.95"].picks.typical.test_index);
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(typical.rules["0.95"].budget_beam.dist.toLocaleString("en-US"));
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  await page.keyboard.press("m");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "time");
  const saved = typical.probe.targets["0.95"].budget_beam.total_us;
  await expect(page.getByTestId("row-budget_beam").getByTestId("time-median")).toHaveText(saved.toFixed(1));
  await page.getByLabel("Saved replay", { exact: true }).selectOption("overlay");
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "time");
  await expect(page.getByTestId("method-table")).toContainText("Time µs");
});

test("Results: exports without checkpoint times fall back to counted work", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await page.route("**/data/msmarco1m.json", async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    data.meta.n = 500; // Older sampled replay export with a separate full-benchmark record.
    delete data.meta.probe;
    for (const q of data.queries) delete q.probe;
    await route.fulfill({ json: data });
  });
  await page.goto("/results");
  await expect(page.getByTestId("group-count")).toHaveText("500 test queries");
  const original = await doc(page, "msmarco1m");
  const source = original.targets["0.95"].recorded.rows
    .find((row: { method: string }) => row.method === "budget_beam").sources
    .find((s: { kind: string }) => s.kind === "pareto");
  await expect(page.getByTestId("recorded-card")).toContainText(`${source.n_queries.toLocaleString("en-US")} test queries`);
  await expect(page.getByTestId("no-times")).toBeVisible();
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
});

test("Results: group counts, population means and individual replays have separate scopes", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await page.goto("/results");
  const d = await doc(page, "msmarco1m");
  const t = d.targets["0.95"];
  const results = page.getByTestId("page-results");
  const count = page.getByTestId("group-count");
  const example = page.getByTestId("query-card");
  const benchmark = page.getByTestId("recorded-card");
  await expect(results).toHaveAttribute("data-group", "all");
  await expect(count).toHaveText(`${d.meta.n.toLocaleString("en-US")} test queries`);
  await expect(example).toContainText(`Example query #${t.picks.typical.test_index}`);
  await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
  await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
  await expect(page.getByTestId("group-mean-budget_beam")).toBeHidden();
  await page.getByText("Whole-population averages", { exact: true }).click();
  for (const name of ["budget_beam", "fixed_matched"]) {
    const row = page.getByTestId(`group-mean-${name}`);
    await expect(row).toContainText(t.aggregates[name].recall_mean.toFixed(4));
    await expect(row).toContainText(t.aggregates[name].dist_mean.toLocaleString("en-US", { maximumFractionDigits: 1 }));
  }
  for (const [key, name] of [["h", "hard"], ["l", "loss"], ["e", "easy"], ["t", "typical"]]) {
    await page.keyboard.press(key);
    await expect(results).toHaveAttribute("data-group", name);
    if (["hard", "loss"].includes(name)) {
      await expect(count).toHaveText(`${t.picks[name].pool} of ${d.meta.n.toLocaleString("en-US")} queries`);
    } else {
      await expect(page.getByRole("heading", { name: name === "easy" ? "Easy example" : "Typical example" })).toBeVisible();
      await expect(count).toHaveCount(0);
    }
    await expect(example).toContainText(`Example query #${t.picks[name].test_index}`);
    await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
    await expect(page.getByTestId("group-mean-budget_beam")).toHaveCount(0);
    await expect(benchmark).toContainText("Published whole-benchmark comparison");
  }
  await page.getByTestId("group-loss").click();
  await expect(page.getByTestId("decision-strip")).toBeVisible();
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-band", "loss");
  await expect(page.getByTestId("loss-budget_beam")).toBeVisible();
  await page.keyboard.press("r");
  await expect(example).toHaveAttribute("data-query", String(t.picks.loss.test_index));
  await page.keyboard.press("a");
  await page.keyboard.press("r");
  await expect(example).toHaveAttribute("data-query", String(d.meta.random.test_indices[0]));
  await page.getByTestId("next-draw").click();
  await expect(example).toHaveAttribute("data-query", String(d.meta.random.test_indices[1]));
  await page.getByLabel("Saved replay", { exact: true }).selectOption("overlay");
  const n = ["typical", "hard", "loss", "easy"].filter(p => t.picks[p]).length;
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-lines", String(n));
  await expect(page.getByTestId("decision-strip")).toHaveCount(0);
  await page.getByTestId("group-typical").click();
  const chart = page.getByTestId("path-chart");
  await expect(chart).toHaveAttribute("data-markers", /budget_beam/);
  await expect(chart).not.toHaveAttribute("data-markers", /patience/);
  await page.getByTestId("legend-patience").click();
  await expect(chart).toHaveAttribute("data-markers", /patience/);
  await page.getByTestId("legend-budget_beam").click();
  await expect(chart).not.toHaveAttribute("data-markers", /budget_beam/);
});

test("Results: Hard follows the selected graph and target, including an unavailable comparison", async ({ page }) => {
  await page.goto("/results");
  await page.getByTestId("group-hard").click();
  await page.getByTestId("target-0.97").click();
  for (const exp of ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m"]) {
    if (exp !== "msmarco1m") {
      await page.getByTestId("graph").click();
      await page.getByTestId(`graph-${exp}`).click();
    }
    const d = await doc(page, exp);
    const p = d.targets["0.97"].picks.hard;
    await expect(page.getByTestId("group-count")).toHaveText(`${p.pool} of ${d.meta.n.toLocaleString("en-US")} queries`);
    await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
    await expect(page.getByTestId("group-row-budget_beam").locator(".plot svg")).toBeVisible();
  }
  await page.getByTestId("target-0.98").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText(/calibrated range/i);
  await expect(page.getByTestId("toggle-replay")).toHaveCount(0);
  await expect(page.getByTestId("recorded-card")).toContainText("0.98 mean recall");
});

test("Results: stored pool without replay, missing count and empty pool", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await page.route("**/data/msmarco1m.json", async route => {
    const data = await (await route.fetch()).json();
    const t = data.targets["0.95"];
    data.queries = data.queries.filter((q: { test_index: number }) => q.test_index !== t.picks.hard.test_index);
    t.picks.hard.pool = 17;
    t.picks.loss = null;
    t.fixed_matched.losses = 0;
    delete data.targets["0.97"].picks.hard.pool;
    data.targets["0.97"].picks.loss.pool = 19;
    data.targets["0.97"].fixed_matched.losses = 22;
    data.targets["0.92"].picks.hard = null;
    data.targets["0.9"].fixed_matched.list_size = null;
    await route.fulfill({ json: data });
  });
  await page.goto("/results");
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-count")).toContainText("17 of ");
  await expect(page.getByTestId("toggle-replay")).toHaveCount(0);
  await page.getByTestId("group-loss").click();
  await expect(page.getByTestId("group-count")).toContainText("0 of ");
  await expect(page.getByTestId("group-availability")).toContainText("No queries in this group.");
  await page.getByTestId("target-0.97").click();
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText("doesn't include a group count");
  await expect(page.getByTestId("path-chart")).toBeVisible();
  await page.getByTestId("group-loss").click();
  await expect(page.getByTestId("group-count")).toContainText("19 of ");
  await page.getByTestId("target-0.9").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText("No fixed-ef list size matched");
  await page.getByTestId("target-0.92").click();
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-availability")).toContainText("No queries in this group.");
  await expect(page.getByTestId("query-card")).toContainText("No saved replay");
});

test("Results: GIST1M at 0.98 keeps out-of-range rows; NSG has no authors' block", async ({ page }) => {
  await page.goto("/results");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-gist1m").click();
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", "gist1m");
  await page.getByTestId("target-0.98").click();
  const rows = (await doc(page, "gist1m")).targets["0.98"].recorded.rows;
  await expect(page.locator("[data-testid^=speedup-row-]")).toHaveCount(rows.length);
  await expect(page.getByTestId("speedup-row-one_shot_cap256")).toContainText(/out of range/i);
  await expect(page.getByTestId("group-ratios")).toContainText(/out of range/i);
  await expect(page.getByTestId("author-row-darth_ef1024")).toContainText(/refused/i);
  for (const exp of ["msmarco1m_nsg", "msmarco1m_vamana"]) {
    await page.getByTestId("graph").click();
    await page.getByTestId(`graph-${exp}`).click();
    await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    await expect(page.getByTestId("speedup")).toBeVisible();
    await expect(page.getByTestId("authors")).toHaveCount(0);
  }
});

test("Live search: the switch moves the path chart between live time and counted distances", async ({ page }) => {
  await page.goto("/live");
  await ready(page, "/live");
  await submitIndex(page, 711);
  const chart = page.getByTestId("path-chart");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-mode", "time");
  await expect(chart).toHaveAttribute("data-markers", "fixed_matched,budget_beam");
  await page.getByTestId("path-card").getByTestId("legend-patience").click();
  await expect(chart).toHaveAttribute("data-markers", /patience/);
  await expect(chart).toHaveAttribute("data-axis", "time");
  await expect(chart).toContainText("live, this laptop");
  await expect(page.getByTestId("path-card")).toContainText("Checkpoint times measured on this laptop");
  await expect(page.getByTestId("method-table")).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("row-budget_beam").getByTestId("time-median")).toHaveText(/^\d/);
  await page.getByTestId("mode-dist").click();
  await expect(chart).toHaveAttribute("data-axis", "dist");
  await expect(chart).toContainText("distances computed");
  const d = await doc(page, "msmarco1m");
  const typical = d.queries.find((q: { test_index: number }) => q.test_index === d.targets["0.95"].picks.typical.test_index);
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(typical.rules["0.95"].budget_beam.dist.toLocaleString("en-US"));
  await page.keyboard.press("m");
  await expect(chart).toHaveAttribute("data-axis", "time");
});

test("Live search: Hard ranked lists, any test query by index, others refused, target keeps the query", async ({ page }) => {
  await page.goto("/live");
  await ready(page, "/live");
  const d = await doc(page, "msmarco1m");
  const live = page.getByTestId("page-live");
  await page.getByLabel("Difficulty").selectOption("hard");
  await page.getByLabel("Sample", {exact: true}).selectOption(String(d.targets["0.95"].picks.hard.test_index));
  await page.getByTestId("query-go").click();
  await liveOk(page);
  const ranked = page.getByTestId("ranked-results");
  await expect(ranked).toContainText("define seasickness");
  const disclosure = ranked.getByRole("button", {name: "Ranked results", exact: true});
  await expect(disclosure).toHaveAttribute("aria-expanded", "false");
  await expect(ranked.getByRole("row")).toHaveCount(0);
  await disclosure.press("Enter");
  await expect(disclosure).toHaveAttribute("aria-expanded", "true");
  await expect(ranked).toContainText("10 of 10 tie-aware hits");
  await expect(ranked.getByRole("row").nth(1)).toContainText("480322");
  await expect(ranked.getByLabel("Method").locator('option[value="one_shot_best"]')).toHaveText("One-shot, best tuned variant");
  const liveFixture = fixture("live_msmarco1m_0.95_2193");
  const tuned = page.getByTestId("table-card").getByTestId("row-one_shot_best");
  const tuningNote = tuned.getByRole("button", {name: "Tuning note for One-shot, best tuned variant"});
  const tuningText = /^Settings chosen per target on calibration queries\. Timed on the same night as Budget Beam, the two are level: 1\.00× \(0\.97–1\.03\)\. All 2,500 test queries at exactly 0\.95 mean recall, quiet-machine records\.$/;
  await expect(tuned.getByTestId("legend-one_shot_best")).toContainText("tuned");
  await tuningNote.hover();
  await expect(page.getByRole("tooltip")).toHaveText(tuningText);
  await page.mouse.move(0, 0);
  await tuned.getByTestId("legend-one_shot_best").focus();
  await page.keyboard.press("Tab");
  await expect(tuningNote).toBeFocused();
  await expect(page.getByRole("tooltip")).toHaveText(tuningText);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("tooltip")).toHaveCount(0);
  // The same note follows the Time / Distances switch, from the groups file's pair record.
  await page.getByTestId("mode-dist").click();
  await tuningNote.hover();
  await expect(page.getByRole("tooltip")).toContainText("Budget Beam needs 1.05× fewer distances (1.01–1.08) on the same night.");
  await page.mouse.move(0, 0);
  await page.getByTestId("mode-time").click();
  const passage = ranked.getByRole("row").nth(1).locator("td").last();
  const {title, text} = liveFixture.results.budget_beam.list[0].passage;
  await expect(passage.locator(".line-clamp-2")).toContainText(text);
  await passage.getByRole("button").press("Enter");
  await expect(passage.getByRole("button")).toHaveAttribute("aria-expanded", "true");
  await expect(passage).toHaveText([title, text].filter(Boolean).join(" "));
  await ranked.getByLabel("Method").selectOption("fixed_matched");
  await expect(ranked).toContainText("5 of 10 tie-aware hits");
  const matchedInfo = ranked.getByRole("button", {name: "How fixed ef is matched"});
  await matchedInfo.press("Enter");
  await expect(page.getByRole("dialog")).toHaveText(matching);
  await dismissNote(page, matchedInfo);
  await ranked.getByText("Exact nearest by vector").click();
  await expect(ranked.locator("details").filter({has: page.getByText("Exact nearest by vector", {exact: true})})).toContainText("480322");
  const exactRow = ranked.locator("details tbody tr").first();
  await exactRow.getByRole("button").click();
  await expect(exactRow.locator("button span")).toHaveText([liveFixture.exact.list[0].passage.title, liveFixture.exact.list[0].passage.text].filter(Boolean).join(" "));
  await disclosure.press("Space");
  await expect(disclosure).toHaveAttribute("aria-expanded", "false");
  await expect(ranked.getByRole("row")).toHaveCount(0);
  const sample = page.getByLabel("Sample", {exact: true});
  await disclosure.press("Enter");
  await expect(ranked.getByLabel("Method")).toHaveValue("fixed_matched");
  await expect(sample.locator("option:checked")).toHaveText(liveFixture.query_text.text);
  await expect(page.getByTestId("query-index")).toHaveValue(liveFixture.query_text.text);
  await page.getByTestId("query-index").fill("draft text");
  await expect(page.getByTestId("query-line")).not.toContainText("Test query #");
  await expect(ranked).toHaveCount(0);
  await sample.selectOption("2193");
  await page.getByTestId("query-go").click();
  await expect(page.getByTestId("query-index")).toHaveValue(liveFixture.query_text.text);
  await expect(disclosure).toHaveAttribute("aria-expanded", "false");
  await sample.selectOption("1624", {timeout: 5_000});
  await expect(sample).toHaveValue("1624");
  await page.getByTestId("query-go").click();
  await expect(live).toHaveAttribute("data-query", "1624");
  await liveOk(page);
  await expect(ranked).not.toContainText("define seasickness");
  const state = await (await page.request.get("/api/experiments")).json();
  const halfB: number[] = state.info.half_b_indices;
  const stored = new Set(d.queries.map((q: { test_index: number }) => q.test_index));
  const other = halfB.find((i) => !stored.has(i))!;
  await page.getByTestId("query-index").fill(String(other));
  await page.getByTestId("query-go").click();
  await expect(live).toHaveAttribute("data-query", String(other));
  await liveOk(page);
  const notHalfB = [...Array(5000).keys()].find((i) => !halfB.includes(i))!;
  await page.getByTestId("query-index").fill(String(notHalfB));
  await expect(page.getByTestId("query-go")).toBeDisabled();
  await page.getByTestId("query-index").fill(String(other));
  await page.getByTestId("target-0.97").click();
  await expect(live).toHaveAttribute("data-target", "0.97");
  await expect(ranked).toHaveCount(0);
  await page.getByTestId("query-go").click();
  await liveOk(page);
});

test("Live search: a graph switch shows the loading state, then answers", async ({ page }) => {
  await page.goto("/live");
  await ready(page, "/live");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_nsg").click();
  await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", /loading|idle/);
  await expect(page.getByTestId("search-walk")).toHaveCount(0);
  await expect(page.getByTestId("loading")).toBeVisible();
  await submitIndex(page, 2193);
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m").click();
  await ready(page, "/live");
});

test("Results: capture All and Hard with both group charts, then check the stacked layout", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/results");
  await expectDrawer(page, false);
  for (const group of ["all", "hard"]) {
    if (group === "hard") await page.getByTestId("group-hard").click();
    await expect(page.getByTestId(`group-${group}`)).toHaveAttribute("aria-pressed", "true");
    const groups = await (await page.request.get("/data/groups/msmarco1m.json")).json();
    const expected = groups.targets["0.95"].groups[group];
    await expect(page.getByTestId("group-count")).toContainText(expected.count.toLocaleString("en-US"));
    const leftChart = page.getByTestId("query-card");
    const rightChart = page.getByTestId("group-ratios");
    await expect(leftChart.getByTestId("path-chart").locator("svg")).toBeVisible();
    await expect(leftChart.getByTestId("decision-strip").locator("svg")).toBeVisible();
    await expect(rightChart.getByTestId("group-row-budget_beam").locator(".plot svg")).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    const left = (await leftChart.boundingBox())!;
    const right = (await rightChart.boundingBox())!;
    expect(left.x + left.width).toBeLessThan(right.x);
    expect(left.y).toBe(right.y);
    await page.screenshot({ path: join(SHOTS, group === "all" ? "results.png" : "results_hard.png") });
    if (group === "all") await page.screenshot({ path: join(SHOTS, "results_full.png"), fullPage: true });
  }
  await page.setViewportSize({ width: 1000, height: 720 });
  const left = (await page.getByTestId("query-card").boundingBox())!;
  const right = (await page.getByTestId("group-ratios").boundingBox())!;
  expect(right.y).toBeGreaterThanOrEqual(left.y + left.height);
  expect(await overlaps(page)).toEqual([]);
});

test("screenshots of every page at 1440 x 900", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const [path, id] of PAGES) {
    if (path === "/results") continue; // Captured by the Results layout test.
    await page.goto(path);
    await expect(page.getByTestId(id)).toBeVisible();
    await ready(page, path);
    await expectDrawer(page, false);
    const name = path === "/" ? "overview" : path.slice(1);
    await page.screenshot({ path: join(SHOTS, `${name}.png`) });
    if (path === "/live") await page.screenshot({ path: join(SHOTS, `${name}_full.png`), fullPage: true });
  }
});

test("Live search: typed results require the submitted text identity", async ({page}) => {
  await page.goto("/live");
  await ready(page, "/live");
  const words = "what is the capital of wisconsin";
  const searches: unknown[] = [];
  page.on("request", req => {if (new URL(req.url()).pathname === "/api/search") searches.push(req.postDataJSON());});
  const walkRequests: unknown[] = [];
  await page.route("**/api/walk**", route => {
    expect(route.request().method()).toBe("POST");
    walkRequests.push(route.request().postDataJSON());
    return route.fulfill({status: 422, json: {error: "walk refused: the top-k differs"}});
  });
  await page.getByTestId("query-index").fill(words);
  await page.getByTestId("query-go").click();
  const results = page.getByTestId("ranked-results");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-query", words);
  await liveOk(page);
  expect(searches).toEqual([{experiment: "msmarco1m", target: "0.95", text: words}]);
  await results.getByRole("button", {name: "Ranked results", exact: true}).click();
  await expect(results).toContainText("Madison");
  await expect(page.getByTestId("query-line")).toContainText("outside the benchmark");
  expect(walkRequests).toEqual([]);
  await page.getByRole("button", {name: "Search walk"}).click();
  await expect(page.getByTestId("search-walk")).toContainText("walk refused: the top-k differs");
  expect(walkRequests).toEqual([{experiment: "msmarco1m", target: "0.95", text: words, methods: ["budget_beam", "fixed_matched"]}]);
  await expect(results).toContainText("Madison");
  await expect(page.getByTestId("path-chart")).toBeVisible();
  const fixture = new URL("../../../demo/fixtures/live_msmarco1m_0.95_custom.json", import.meta.url);
  await page.route("**/api/search", route => route.fulfill({path: fileURLToPath(fixture), contentType: "application/json"}));
  await page.getByTestId("query-index").fill("a different question");
  await page.getByTestId("query-go").click();
  await expect(page.getByTestId("error")).toContainText("different query or target");
  await expect(results).toHaveCount(0);
});

const fixture = (name: string) => JSON.parse(readFileSync(new URL(`../../../demo/fixtures/${name}.json`, import.meta.url), "utf8"));
const population = "test queries";
const matching = "Fixed ef is matched to Budget Beam's recall on these same test queries.";

async function dismissNote(page: Page, trigger: Locator) {
  await page.keyboard.press("Escape");
  await expect(trigger).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(trigger).toBeFocused();
  await expect(trigger).toHaveCSS("outline-style", "solid");
}

async function pickMember(page: Page, id: number) {
  const picker = page.getByTestId("member-picker");
  await picker.press("Enter");
  const search = page.getByRole("searchbox", {name: "Search group members"});
  await expect(search).toBeFocused();
  await search.fill(`#${id}`);
  await page.getByLabel("Matching test queries").selectOption(String(id));
  await page.getByLabel("Matching test queries").press("Enter");
  await expect(picker).toBeFocused();
  await expect(page.getByTestId("query-card")).toHaveAttribute("data-query", String(id));
}

test("Results: source fields, path stops, marker defaults and group members", async ({page}) => {
  expect((await (await page.request.get("/api/health")).json()).live).toBe(false);
  const records = fixture("groups_at_target_msmarco1m_0.95");
  const membership = fixture("groups_msmarco1m_0.95").targets["0.95"];
  const replay = fixture("replay_msmarco1m_2193");
  await page.route("**/data/replays/msmarco1m/2193.json", route => route.fulfill({json: replay}));
  await page.goto("/results");
  const exportDoc = await doc(page, "msmarco1m");
  const card = page.getByTestId("query-card");
  const path = page.getByTestId("path-chart");
  const group = page.getByTestId("group-ratios");
  await expect(page.getByTestId("group-count")).toHaveText("2,500 test queries");
  await expect(card).toHaveAttribute("data-query", "711");
  for (const mode of ["time", "dist"]) {
    await page.getByTestId(`mode-${mode}`).press("Space");
    await expect(path).toHaveAttribute("data-axis", mode);
    for (const method of membership.methods) {
      const metric = records.groups.all.at_target[method][mode];
      const row = group.locator(`[data-method="${method}"]`);
      await expect(row).toBeVisible();
      if (metric?.ratio == null) continue;
      await expect(row).toContainText(`${metric.ratio.toFixed(metric.ratio < 1 ? 3 : 2)}×`);
      if (metric.low != null && metric.high != null) await expect(row).toContainText(`${metric.low.toFixed(2)}–${metric.high.toFixed(2)}`);
      const published = exportDoc.targets["0.95"].recorded.rows.find((r: {method: string}) => r.method === method)?.[mode]?.ratio;
      if (published) {
        for (const [i, key] of ["ratio", "low", "high"].entries()) {
          if (published[i] == null) expect(metric[key]).toBeNull();
          else expect(metric[key]).toBeCloseTo(published[i], 9);
        }
        await expect(page.getByTestId(`speedup-row-${method}`)).toHaveAttribute("data-value", published[0].toFixed(4));
      }
    }
    if (mode === "time") await expect(group.getByTestId("group-row-budget_beam")).toContainText("1.33×");
  }
  await page.getByTestId("group-hard").click();
  await expect(card).toHaveAttribute("data-query", "2193");
  await expect(page.getByTestId("member-picker")).toContainText("define seasickness");
  await expect(page.getByTestId("group-count")).toContainText("101 of");
  await expect(path).toHaveAttribute("data-markers", "fixed_matched,budget_beam");
  for (const m of ["budget_beam", "fixed_matched"]) {
    const stop = replay.rules["0.95"][m];
    await expect(path.locator("title").filter({hasText: `${stop.dist.toLocaleString("en-US")}, recall ${stop.recall.toFixed(1)}`})).toHaveCount(1);
  }
  await expect(page.getByTestId("decision-strip")).toHaveAttribute("data-stop", String(replay.decisions["0.95"].indexOf("0")));
  await expect(page.getByTestId("band-note")).toContainText(/% more time on this laptop · 61% more distances · recall 1\.0 vs 0\.5 \(0\.5 higher\)/);
  await page.getByTestId("mode-time").press("Enter");
  for (const mode of ["dist", "time"]) {
    await page.getByTestId(`mode-${mode}`).click();
    for (const size of SIZES) {
      await page.setViewportSize(size);
      const strip = page.getByTestId("decision-strip").locator("svg");
      const bars = strip.locator('line[aria-label="Evaluated checkpoint"]');
      await expect(bars).toHaveCount(12);
      await expect(strip.locator('line[aria-label="Checkpoint after stop"]')).toHaveCount(0);
      await expect(strip.locator('rect[aria-label="After stop · not evaluated"]')).toHaveCount(3);
      await expect(page.getByTestId("decision-strip")).toHaveAttribute("data-after", "12,13,14");
      await expect(strip.locator("text")).toHaveText([/^λ /, "stop", "After stop · not evaluated"]);
      // Read the stop bar and its label from one render (a resize redraws the SVG).
      await expect.poll(() => strip.evaluate(svg => {
        const bars = svg.querySelectorAll('line[aria-label="Evaluated checkpoint"]');
        const label = [...svg.querySelectorAll("text")].find(t => t.textContent === "stop");
        return label?.getAttribute("transform")?.startsWith(`translate(${bars[bars.length - 1]?.getAttribute("x1")},`);
      })).toBe(true);
      expect(Number(await bars.last().getAttribute("y2"))).toBeLessThan(Number(await bars.last().getAttribute("y1")));
      const positions = await bars.evaluateAll(lines => lines.map(line => Number(line.getAttribute("x1"))));
      const interval = positions[1] - positions[0];
      expect(interval).toBeGreaterThan(0);
      positions.slice(1).forEach((position, i) => expect(position - positions[i]).toBeCloseTo(interval, 5));
    }
  }
  const hard = records.groups.hard.at_target.budget_beam.time;
  const row = group.getByTestId("group-row-budget_beam");
  await expect(row).toContainText(`${hard.ratio.toFixed(3)}×`);
  await expect(row).toContainText(`${hard.recall_mean.toFixed(3)} / ${hard.denominator_recall_mean.toFixed(3)}`);
  await expect(row.getByRole("button", {name: "Details for Budget Beam"})).toHaveCount(0);
  const before = await group.innerText();
  await page.getByTestId("legend-patience").press("Space");
  await expect(path).toHaveAttribute("data-markers", /patience/);
  const unsaved = membership.groups.hard.members.find((id: number) => !exportDoc.queries.some((q: {test_index: number}) => q.test_index === id));
  await pickMember(page, unsaved);
  await expect(path.locator("svg")).toBeVisible();
  await card.getByRole("button", {name: "Random", exact: true}).press("Space");
  expect(membership.groups.hard.members).toContain(Number(await card.getAttribute("data-query")));
  await expect(path.locator("svg")).toBeVisible();
  expect(await group.innerText()).toBe(before);
  await expect(page.getByTestId("speedup-row-budget_beam")).toContainText("1.33×");
  await page.reload();
  await page.getByTestId("group-hard").click();
  await expect(path).toHaveAttribute("data-markers", "fixed_matched,budget_beam");
});

test("Results: the terminal checkpoint marks the stop without a decision bar", async ({page}) => {
  const replay = fixture("replay_msmarco1m_2193");
  const target = "0.95";
  const evaluated = replay.checkpoints.best.length - 1;
  replay.decisions[target] = "1".repeat(evaluated) + "-";
  const exportDoc = await doc(page, "msmarco1m");
  replay.rules[target].budget_beam.stop = exportDoc.meta.grid.at(-1);
  await page.route("**/data/replays/msmarco1m/2193.json", route => route.fulfill({json: replay}));
  await page.goto("/results");
  await page.getByTestId("group-hard").click();
  const strip = page.getByTestId("decision-strip");
  await expect(strip).toHaveAttribute("data-stop", String(evaluated));
  const bars = strip.locator('line[aria-label="Evaluated checkpoint"]');
  await expect(bars).toHaveCount(evaluated);
  const stop = strip.locator("svg").getByText("stop", {exact: true});
  await expect(stop).toBeVisible();
  const lastBarX = Number(await bars.last().getAttribute("x1"));
  const stopX = await stop.evaluate(node => {
    const transform = node.getAttribute("transform");
    return Number(transform?.match(/translate\(([^, ]+)/)?.[1] ?? node.getAttribute("x"));
  });
  expect(stopX).toBeGreaterThan(lastBarX);
});

test("Results: after-stop bars skip missing scores and the final checkpoint", async ({page}) => {
  const replay = fixture("replay_msmarco1m_2193");
  const target = "0.95";
  expect(replay.decisions[target]).toBe("111111111110000000-");
  await page.route("**/data/replays/msmarco1m/2193.json", route => route.fulfill({json: replay}));
  await page.goto("/results");
  await page.getByTestId("group-hard").click();
  const strip = page.getByTestId("decision-strip");
  await expect(strip).toHaveAttribute("data-stop", "11");
  await expect(strip).toHaveAttribute("data-after", "12,13,14");
  const after = strip.locator('svg rect[aria-label="After stop · not evaluated"]');
  await expect(after).toHaveCount(3);
  expect(await after.first().evaluate(el => getComputedStyle(el).fill)).toBe("none");
  const stopBar = strip.locator('line[aria-label="Evaluated checkpoint"]').last();
  expect(Number(await stopBar.getAttribute("y1")) - Number(await stopBar.getAttribute("y2"))).toBeGreaterThan(4);

  const edited = fixture("replay_msmarco1m_2193");
  const grid = edited.checkpoints.best.length;
  edited.decisions[target] = "1".repeat(grid - 3) + "00-";
  edited.rules[target].budget_beam.stop = (await doc(page, "msmarco1m")).meta.grid[grid - 3];
  edited.checkpoints.best[2] = null;
  await page.unroute("**/data/replays/msmarco1m/2193.json");
  await page.route("**/data/replays/msmarco1m/2193.json", route => route.fulfill({json: edited}));
  await page.reload();
  await page.getByTestId("group-hard").click();
  await expect(strip).toHaveAttribute("data-stop", String(grid - 3));
  await expect(strip).toHaveAttribute("data-after", String(grid - 2));
  await expect(after).toHaveCount(1);
  await expect(strip.locator('line[aria-label="Evaluated checkpoint"]')).toHaveCount(grid - 3);
  expect(await strip.locator("svg text").filter({hasText: "After stop · not evaluated"})
    .evaluate(el => getComputedStyle(el).textAnchor)).toBe("end");
});

test("Results: GIST saved examples and missing replays leave the group intact", async ({page}) => {
  const data = await doc(page, "gist1m");
  const groupFile = await (await page.request.get("/data/groups/gist1m.json")).json();
  const groups = groupFile.targets["0.95"].groups.all;
  const saved = new Set<number>(data.queries.map((q: {test_index: number}) => q.test_index));
  const outside = groups.members.find((id: number) => !saved.has(id));
  const stored = groups.members.find((id: number) => saved.has(id));
  // Model a group export served with an incomplete replay store. Use a real
  // absent filename and let the unmodified backend answer the replay request.
  const missing = Math.max(...groups.members) + 1;
  groups.members.push(missing);
  await page.route("**/data/groups/gist1m.json", route => route.fulfill({json: groupFile}));
  await page.goto("/results");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-gist1m").click();
  await pickMember(page, outside);
  await expect(page.getByTestId("member-picker")).toContainText(`image descriptor #${outside}`);
  await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
  const before = await page.getByTestId("group-ratios").innerText();
  await page.route(`**/data/replays/gist1m/${stored}.json`, route => route.fulfill({status: 404, json: {error: "Missing saved example file."}}));
  await pickMember(page, stored);
  await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
  expect((await page.request.get(`/data/replays/gist1m/${missing}.json`)).status()).toBe(404);
  await pickMember(page, missing);
  await expect(page.getByTestId("query-card")).toContainText(/Replay unavailable.*no saved replay/i);
  await expect(page.getByTestId("decision-strip")).toHaveCount(0);
  expect(await page.getByTestId("group-ratios").innerText()).toBe(before);
});

test("Results: group eligibility, missing interval, oracle and absent records", async ({page}) => {
  const data = fixture("groups_msmarco1m_0.95");
  const group = data.targets["0.95"].groups.all;
  group.representative = {test_index: 711, in_group: true};
  const metric = group.at_target.budget_beam.time;
  metric.low = metric.high = null;
  metric.interval_note = "Too few resampled queries for an interval.";
  group.at_target.one_shot_chosen.time.ratio = group.at_target.one_shot_best.time.ratio;
  delete group.at_target.patience;
  data.targets["0.95"].groups.hard = fixture("groups_edge_cases").eligible_empty.groups.hard;
  await page.route("**/data/groups/msmarco1m.json", route => route.fulfill({json: data}));
  await page.goto("/results");
  await expect(page.getByTestId("query-card")).toHaveAttribute("data-query", "711");
  const row = page.getByTestId("group-row-budget_beam");
  await expect(row).toContainText(metric.interval_note);
  await expect(row.locator('[aria-label="dot"]')).toHaveCount(1);
  expect((await methodIds(page.getByTestId("group-plot").locator('[data-method="one_shot_best"], [data-method="one_shot_chosen"]'))).slice(0, 2))
    .toEqual(["one_shot_best", "one_shot_chosen"]);
  await expect(page.getByTestId("group-row-patience").getByTestId("status-reason"))
    .toHaveText("Unavailable · This group record has no estimate for this measure");
  const oracle = page.getByTestId("group-row-oracle");
  await expect(oracle.getByTestId("status-reason")).toContainText(group.at_target.oracle.time.reason);
  await expect(oracle.getByRole("button", {name: /^Details for /})).toHaveCount(0);
  await page.getByTestId("mode-dist").click();
  await expect(page.getByTestId("group-row-oracle")).toHaveAttribute("data-status", "available");
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("member-picker")).toBeDisabled();
  await expect(page.getByTestId("query-card")).toContainText("Empty group");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_vamana").click();
  await page.getByTestId("target-0.9").click();
  await expect(page.getByTestId("query-card")).toContainText(/Unavailable.*calibrated range/);
  await expect(page.getByTestId("member-picker")).toBeDisabled();
  await page.getByTestId("group-easy").click();
  await expect(page.getByTestId("legend-fixed")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("legend-fixed_matched")).toHaveCount(0);
  await expect(page.getByTestId("query-card")).toContainText("fixed ef at its calibrated setting");
  await expect(page.getByTestId("speedup-row-one_shot_best")).toContainText("rival_choice reached nothing on calibration queries");
  await expect(page.getByTestId("legend-one_shot_chosen")).toContainText("no cap reaches the target on calibration queries");
});

for (const generation of ["legacy", "current"]) {
  test(`Results: ${generation} wording in rules, match notes and provenance`, async ({page}) => {
    const groups = fixture("groups_msmarco1m_0.95");
    const hardPickPool = "(the export's hard pick pool)";
    groups.targets["0.95"].groups.hard.representative.rule += ` ${hardPickPool}`;
    if (generation === "legacy") {
      groups.meta.groups.all.rule = "every test query (never used to train or tune) of this experiment";
      groups.meta.note = "Counted replays at half-A knobs on all test queries (never used to train or tune). Matched fixed ef is matched on the whole population.";
      delete groups.meta.method_notes;
      delete groups.targets["0.95"].matched.note;
      await page.route("**/data/msmarco1m.json", async route => {
        const d = await (await route.fetch()).json();
        d.meta.random.rule = "uniform draws without replacement over all half-B queries, in draw order";
        d.targets["0.95"].picks.typical.rule = "median distance saving (matched fixed ef's distances minus Budget Beam's) over all held-out queries; lower median, ties by test index";
        d.targets["0.95"].picks.hard.rule += ` ${hardPickPool}`;
        delete d.targets["0.95"].fixed_matched.note;
        delete d.meta.method_notes;
        await route.fulfill({json: d});
      });
    }
    await page.route("**/data/groups/msmarco1m.json", route => route.fulfill({json: groups}));
    await page.goto("/results");
    const summary = page.getByLabel("Query group results");
    await expect(summary).toContainText(population);
    await expect(summary).not.toContainText(/used to train/);
    const info = page.getByTestId("info-button");
    await info.press("Enter");
    const lines = page.getByTestId("info");
    await expect(lines.getByText("Query groups", {exact: true})).toBeVisible();
    await expect(lines).toContainText("Examples and draws");
    await expect(lines).not.toContainText(/made at|committed in/);
    await expect(lines).not.toContainText(/half[ -][ab]\b|held-out|never used to train or tune/i);
    await expect(lines).not.toContainText("hard pick pool");
    await dismissNote(page, info);
    await page.getByTestId("group-hard").click();
    await expect(summary).toContainText("found more true neighbours");
    await expect(summary).not.toContainText("hard pick pool");
    await page.getByText("How the representative was chosen").click();
    const pickRule = page.getByTestId("query-card").locator("details").filter({hasText: "How the representative was chosen"});
    await expect(pickRule).toContainText("the median by extra distances");
    await expect(pickRule).toContainText(matching);
    await expect(pickRule).not.toContainText("hard pick pool");
    const legend = page.getByRole("group", {name: "Method stops"});
    const matchInfo = legend.getByRole("button", {name: "How fixed ef is matched"});
    await matchInfo.press("Enter");
    await expect(page.getByRole("dialog")).toHaveText(matching);
    await dismissNote(page, matchInfo);
  });
}

test("Results: delayed replay responses cannot replace a newer selection", async ({page}) => {
  const data = fixture("groups_msmarco1m_0.95");
  const all = data.targets["0.95"].groups.all;
  all.representative = {test_index: 711, in_group: true};
  await page.route("**/data/groups/msmarco1m.json", async route => {
    const groups = await (await route.fetch()).json();
    groups.targets["0.95"] = data.targets["0.95"];
    await route.fulfill({json: groups});
  });
  let release!: () => void;
  const gate = new Promise<void>(resolve => {release = resolve;});
  let started!: () => void;
  const pending = new Promise<void>(resolve => {started = resolve;});
  let finished!: () => void;
  const delivered = new Promise<void>(resolve => {finished = resolve;});
  await page.route("**/data/replays/msmarco1m/711.json", async route => {
    started();
    await gate;
    try { await route.fulfill({status: 500, json: {error: "obsolete replay error"}}); } finally { finished(); }
  });
  await page.goto("/results");
  await pending;
  await page.getByTestId("group-hard").click();
  await pickMember(page, 1624);
  await page.getByTestId("target-0.97").click();
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_nsg").click();
  const expected = (await (await page.request.get("/data/groups/msmarco1m_nsg.json")).json()).targets["0.97"].groups.hard.representative.test_index;
  const card = page.getByTestId("query-card");
  await expect(card).toHaveAttribute("data-query", String(expected));
  await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
  const before = await card.innerText();
  const stops = await page.getByTestId("path-chart").locator("title").allTextContents();
  const decision = await page.getByTestId("decision-strip").getAttribute("data-stop");
  release();
  await delivered;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  expect(await card.innerText()).toBe(before);
  expect(await page.getByTestId("path-chart").locator("title").allTextContents()).toEqual(stops);
  await expect(page.getByTestId("decision-strip")).toHaveAttribute("data-stop", decision!);
});

test("Results: identical text, wrong identity and absent probe retain the selected ID", async ({page}) => {
  const data = fixture("groups_msmarco1m_0.95");
  const replay = fixture("replay_msmarco1m_2193");
  data.query_text["711"] = data.query_text["2193"];
  data.targets["0.95"].groups.all.representative = {test_index: -1, in_group: false};
  await page.route("**/data/groups/msmarco1m.json", route => route.fulfill({json: data}));
  await page.route("**/data/replays/msmarco1m/711.json", route => route.fulfill({json: replay}));
  delete replay.probe;
  await page.route("**/data/replays/msmarco1m/2193.json", route => route.fulfill({json: replay}));
  await page.goto("/results");
  // An invalid representative falls back to the group's first member by test index.
  const first = Math.min(...data.targets["0.95"].groups.all.members);
  await expect(page.getByTestId("query-card")).toHaveAttribute("data-query", String(first));
  await expect(page.getByTestId("default-member")).toBeVisible();
  await pickMember(page, 711);
  await expect(page.getByTestId("query-card")).toContainText("different experiment or test query");
  await pickMember(page, 2193);
  await expect(page.getByTestId("query-card")).toContainText("Time unavailable");
  await expect(page.getByTestId("path-chart")).toHaveCount(0);
  await expect(page.getByTestId("group-ratios")).toHaveAttribute("data-mode", "time");
  await page.getByTestId("mode-dist").press("Space");
  await expect(page.getByTestId("decision-strip").locator("svg")).toBeVisible();
});

test("Results: missing groups preserve the legacy count contract", async ({page}) => {
  const source = await doc(page, "msmarco1m");
  for (const example of fixture("groups_legacy_cases")) {
    const d = structuredClone(source);
    delete d.meta.picks;
    Object.assign(d.meta, example.meta);
    Object.assign(d.targets["0.95"], example.target);
    await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {}}));
    await page.route("**/data/msmarco1m.json", route => route.fulfill({json: d}));
    await page.goto("/results");
    await page.getByTestId(`group-${example.group === "more_work_or_lower_recall" ? "loss" : example.group}`).click();
    if (example.expected.count != null) await expect(page.getByTestId("group-count")).toContainText(`${example.expected.count} of`);
    else await expect(page.getByTestId("group-count")).toHaveCount(0);
    await expect(page.getByTestId("recorded-card")).toBeVisible();
    await page.unrouteAll();
  }
});

test("Overview: no record popovers and full-width copy at presentation sizes", async ({page}) => {
  const overview = await (await page.request.get("/api/overview")).json();
  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.goto("/");
    const headline = page.getByTestId("headline");
    await expect(headline.getByRole("columnheader", {name: "vs. best other rule", exact: true})).toBeVisible();
    await expect(headline.getByRole("columnheader", {name: /Record/})).toHaveCount(0);
    await expect(headline).toContainText("How much faster Budget Beam is than the fastest other untuned stopping rule at the same recall, on the same queries (1.21× = 21% faster).");
    await expect(headline.locator(":scope > p").nth(1)).toHaveText("Against a one-shot rule tuned per target on calibration queries, Budget Beam is level in time (2–3% slower at 0.90–0.92) and still needs 5–9% fewer distances at 0.95 on MS MARCO HNSW and NSG; see Results.");
    await expect(headline.locator("header p")).toContainText("Search time compared with plain search at the same mean recall.");
    await expect(page.getByTestId("overview-intro")).toContainText("gradient-boosted decision tree (GBDT)");
    await expect(headline).not.toContainText(/small losses|interval holding 1|cheapest/i);
    const [intro, table, footnote] = await Promise.all([
      headline.locator("header p").boundingBox(), headline.locator("table").boundingBox(),
      headline.locator(":scope > p").first().boundingBox(),
    ]);
    expect(intro!.y + intro!.height).toBeLessThan(table!.y);
    expect(footnote!.y).toBeGreaterThanOrEqual(table!.y + table!.height - 1);
    expect(Math.abs(intro!.width - (footnote!.width - 2 * (intro!.x - footnote!.x)))).toBeLessThan(2);
    const row = page.getByTestId("headline-msmarco1m-0.95");
    await expect(row).toHaveAttribute("data-value", overview.experiments.find((e: {id: string}) => e.id === "msmarco1m").rows
      .find((r: {target: number}) => r.target === 0.95).time_speedup[0].toFixed(4));
    await expect(headline.getByRole("button")).toHaveCount(0);
    await expect(headline).not.toContainText(/results\/|\.json/);
    expect(await overlaps(page)).toEqual([]);
  }
});

async function methodIds(rows: Locator) {
  return rows.evaluateAll(nodes => nodes.map(node => node.getAttribute("data-method")));
}

test("Results: one ranked list per group with tuned notes at presentation sizes", async ({page}) => {
  const records = fixture("groups_at_target_msmarco1m_0.95").groups;
  const methods: string[] = fixture("groups_msmarco1m_0.95").targets["0.95"].methods;
  const tuned = ["one_shot_best", "one_shot_chosen", "one_shot_cap256"];
  // The same-night pairs come from the groups file (copied from tuned/caps_timed's records).
  const pairs = fixture("groups_msmarco1m_0.95").targets["0.95"].groups.all.at_target;
  const pair = pairs.one_shot_best.pair_vs_budget_beam;
  expect(pair.time.record).toBe("results/msmarco1m/tuned/caps_timed/v1_vs_one_shot_best_0.95_seconds.json");
  expect([pair.time.ratio, pair.time.verdict, pair.dist.verdict]).toEqual([0.9996810689651038, "tie", "win"]);
  // Budget Beam's side, the record's verdict and the active mode (values from the records).
  const pairText: Record<string, Record<string, string>> = {
    one_shot_best: {time: "Timed on the same night as Budget Beam, the two are level: 1.00× (0.97–1.03).",
      dist: "Budget Beam needs 1.05× fewer distances (1.01–1.08) on the same night."},
    one_shot_chosen: {time: "Timed on the same night as Budget Beam, the two are level: 1.01× (0.98–1.05).",
      dist: "Budget Beam needs 1.06× fewer distances (1.03–1.10) on the same night."},
  };
  await page.emulateMedia({reducedMotion: "reduce"});
  await page.goto("/results");
  const card = page.getByTestId("group-ratios");
  const plot = card.getByTestId("group-plot");
  await expect(page.getByTestId("legend-one_shot_best")).toHaveAccessibleName(/One-shot, best tuned variant/);
  await expect(page.getByTestId("speedup-row-one_shot_best")).toContainText("One-shot, best tuned variant");

  for (const size of SIZES) {
    await page.setViewportSize(size);
    for (const id of ["all", "hard"]) {
      await page.getByTestId(`group-${id}`).press("Enter");
      const recordsByMethod = records[id].at_target;
      for (const mode of ["time", "dist"]) {
        await page.getByTestId(`mode-${mode}`).press("Space");
        await expect(card).toHaveAttribute("data-mode", mode);
        // Decreasing raw ratio; Array.prototype.sort is stable, so exact ties keep source order.
        const available = methods.filter(m => typeof recordsByMethod[m][mode]?.ratio === "number")
          .sort((a, b) => recordsByMethod[b][mode].ratio - recordsByMethod[a][mode].ratio);
        expect(await methodIds(plot.locator("[data-method]"))).toEqual(available);
        await expect(card.getByTestId("group-plot-tuned")).toHaveCount(0);
        await expect(card).not.toContainText("Tuned per target");
        await expect(card.getByRole("button", {name: /^(Details|Record) for /})).toHaveCount(0);
        for (const m of available) {
          const row = plot.getByTestId(`group-row-${m}`);
          await expect(row.getByRole("button", {name: /^Tuning note for /})).toHaveCount(tuned.includes(m) ? 1 : 0);
        }
        if (mode === "time" && id === "all") {
          // Two records display the same rounded ratio; the raw values order them.
          expect(available.slice(0, 2)).toEqual(["one_shot_best", "budget_beam"]);
          for (const m of ["budget_beam", "one_shot_best"]) await expect(plot.getByTestId(`group-row-${m}`)).toContainText("1.33×");
        }
        const best = plot.getByTestId("group-row-one_shot_best");
        const note = best.getByRole("button", {name: "Tuning note for One-shot, best tuned variant"});
        await note.focus();
        const scope = " All 2,500 test queries at exactly 0.95 mean recall, quiet-machine records.";
        await expect(page.getByRole("tooltip")).toHaveText(`Settings chosen per target on calibration queries. ${pairText.one_shot_best[mode]}${scope}`);
        await note.press("Escape");
        await expect(page.getByRole("tooltip")).toHaveCount(0);
        await expect(best).toContainText(" · tuned");
        const chosen = plot.getByTestId("group-row-one_shot_chosen").getByRole("button", {name: /^Tuning note for /});
        await chosen.focus();
        await expect(page.getByRole("tooltip")).toHaveText(`Settings chosen per target on calibration queries. ${pairText.one_shot_chosen[mode]}${scope}`);
        await page.mouse.move(0, 0);
        const cap256 = plot.getByTestId("group-row-one_shot_cap256").getByRole("button", {name: /^Tuning note for /});
        await cap256.focus();
        await expect(page.getByRole("tooltip")).toHaveText("Settings chosen per target on calibration queries.");
        await cap256.press("Escape");
        await expect(page.getByRole("tooltip")).toHaveCount(0);
        await expect(card.getByTestId("group-statuses").locator("[data-method]")).toHaveCount(methods.length - available.length - 1);
        expect((await methodIds(card.locator("[data-method]"))).sort()).toEqual([...methods].sort());
        await expect(plot.getByTestId("group-row-fixed")).toContainText("fixed ef (plain search)");
        await expect(card.getByTestId("group-reference")).toHaveText("Replay reference · fixed ef (matched)");
        for (const m of available) {
          const row = plot.getByTestId(`group-row-${m}`);
          await expect(row.locator("[aria-label=dot]")).toHaveCount(1);
          const metric = recordsByMethod[m][mode];
          if (metric.low != null && metric.high != null) await expect(row).toContainText(`${metric.low.toFixed(2)}–${metric.high.toFixed(2)}`);
          if (id === "all") await expect(row).toContainText(metric.verdict);
          else await expect(row).not.toContainText(/\b(win|tie|loss)\b/);
        }
        if (id === "hard") {
          const beam = plot.getByTestId("group-row-budget_beam");
          const fixed = plot.getByTestId("group-row-fixed");
          await expect(beam).toContainText(mode === "time" ? "slower · higher recall" : "more distances · higher recall");
          await expect(fixed).toContainText(mode === "time" ? "same time · same recall" : "same distances · same recall");
          if (mode === "time") {
            await expect(beam).toContainText("0.565×");
            await expect(beam).toContainText("0.785 / 0.626");
          }
        }
        expect(await plot.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
        expect(await plot.locator("[data-method] > div").evaluateAll(cells =>
          cells.every(cell => cell.scrollWidth <= cell.clientWidth + 1))).toBe(true);
        expect(await card.evaluate(el => el.getAnimations({subtree: true}).length)).toBe(0);
      }
    }
  }
  for (const [target, mode, text] of [
    ["0.98", "time", "No same-night pair with Budget Beam at this target: not timed (the tuned rules were timed at 0.90 to 0.97 only)."],
    ["0.97", "time", "No same-night pair with Budget Beam at this target: not timed (rule on the at32 grid)."],
    ["0.90", "time", "Budget Beam is slower on the same night: 0.98× (0.96–0.99), the one-shot’s time over Budget Beam’s."],
    ["0.90", "dist", "Counted on the same night as Budget Beam, the two are level in distances: 1.01× (0.99–1.02)."]]) {
    await page.getByTestId(`mode-${mode}`).click();
    await page.getByTestId(`target-${target === "0.90" ? "0.9" : target}`).click();
    await page.getByTestId("group-all").press("Enter");
    const tip = card.getByRole("button", {name: "Tuning note for One-shot, best tuned variant"});
    await tip.focus();
    await expect(page.getByRole("tooltip")).toContainText(text);
    await expect(page.getByRole("tooltip")).not.toContainText(/1\.00×|not in the app/);
    await tip.press("Escape");
  }
  await page.getByTestId("mode-time").click();
  await page.getByTestId("target-0.95").click();
  const reference = card.getByTestId("group-reference").getByRole("button");
  await reference.press("Enter");
  const matchDetails = page.getByRole("dialog");
  await expect(matchDetails.getByText(matching, {exact: true})).toHaveCount(1);
  await expect(matchDetails).toContainText("one matched list size");
  await expect(matchDetails).toContainText("fixed-ef reference from each method’s record");
  await dismissNote(page, reference);
});

test("Results: unavailable methods keep their reasons and out-of-range methods come last", async ({page}) => {
  await page.goto("/results");
  const card = page.getByTestId("group-ratios");
  for (const [exp, target] of [["msmarco1m", "0.98"], ["gist1m", "0.99"]]) {
    if (exp === "gist1m") {
      await page.getByTestId("graph").click();
      await page.getByTestId("graph-gist1m").click();
      await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    }
    await page.getByTestId(`target-${target}`).click();
    await expect(card).toContainText(`at exactly ${target} mean recall`);
    const data = (await (await page.request.get(`/data/groups/${exp}.json`)).json()).targets[target];
    const methods: string[] = data.methods;
    const records = data.groups.all.at_target;
    const list = card.getByTestId("group-statuses");
    const rows = list.locator("[data-method]");
    const outOfRange = methods.filter(m => records[m].status === "out_of_range");
    await expect(list.getByRole("heading", {name: "Out of range", exact: true})).toHaveCount(1);
    expect((await methodIds(rows)).slice(-outOfRange.length)).toEqual(outOfRange);
    expect((await methodIds(card.locator("[data-method]"))).sort()).toEqual([...methods].sort());
    await expect(card).not.toContainText(/vs_fixed_matched|not a curve/i);
    if (exp === "msmarco1m") {
      expect(await methodIds(rows)).toEqual(["one_shot_best", "one_shot_chosen", "oracle", ...outOfRange]);
      await expect(list.getByTestId("group-row-one_shot_best")).toContainText("One-shot, best tuned variant · tuned");
      await expect(list.getByTestId("group-row-one_shot_cap256")).toContainText(" · tuned");
      await expect(list.getByTestId("group-row-one_shot_best").getByTestId("status-reason"))
        .toHaveText("Not timed (the tuned rules were timed at 0.90 to 0.97 only)");
      await expect(list.getByTestId("group-row-one_shot_chosen").getByTestId("status-reason")).toHaveText("Not timed (cap 512)");
      await expect(list.getByTestId("group-row-oracle").getByTestId("status-reason")).toContainText("never timed");
    } else {
      await expect(card.getByTestId("group-plot")).toHaveCount(0);
      await expect(list.getByTestId("group-row-fixed")).toContainText("fixed ef (plain search)");
      await expect(card.getByTestId("group-reference")).toHaveCount(0);
    }
    for (const method of await methodIds(rows)) {
      const record = records[method!];
      const reason: string = record.reason ?? record.time.reason;
      const row = list.getByTestId(`group-row-${method}`);
      await expect(row.locator(".plot")).toHaveCount(0);
      await expect(row.getByRole("button", {name: /^Details for /})).toHaveCount(0);
      await expect(row.getByTestId("status-reason")).toContainText(method === "fixed_matched"
        ? "does not reach this target inside its calibrated range"
        : reason.replace(/^not timed/i, "Not timed"));
    }
  }
  // Every method stays listed where a tuned rule has no timed row or no rule at all.
  for (const [exp, target, method, status, text] of [
    ["gist1m", "0.95", "one_shot_best", "not_timed", "Not timed (rule on the at48 grid)"],
    ["gist1m", "0.99", "one_shot_chosen", "unavailable", "Unavailable · no cap chosen at this target (none reaches it on the calibration queries)"],
    ["gist1m", "0.99", "fixed_matched", "unavailable", /^Unavailable · Budget Beam.s knob chosen on calibration queries does not reach this target/],
    ["msmarco1m_vamana", "0.9", "one_shot_best", "unavailable", "Unavailable · no rule chosen at this target"],
    ["msmarco1m_nsg", "0.99", "one_shot_best", "unavailable", "Unavailable · no rule chosen at this target"],
    ["msmarco1m", "0.97", "one_shot_best", "not_timed", "Not timed (rule on the at32 grid)"]] as const) {
    if (await page.getByTestId("page-results").getAttribute("data-exp") !== exp) {
      await page.getByTestId("graph").click();
      await page.getByTestId(`graph-${exp}`).click();
      await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    }
    await page.getByTestId(`target-${target}`).click();
    await page.getByTestId("group-all").press("Enter");
    await expect(card).toContainText(`at exactly ${target === "0.9" ? "0.90" : target} mean recall`);
    const row = card.getByTestId("group-statuses").getByTestId(`group-row-${method}`);
    await expect(row).toHaveAttribute("data-status", status);
    await expect(row.getByTestId("status-reason")).toHaveText(text);
    const data = (await (await page.request.get(`/data/groups/${exp}.json`)).json()).targets[target];
    expect((await methodIds(card.locator("[data-method]"))).sort()).toEqual([...data.methods].sort());
  }
  mkdirSync(SHOTS, {recursive: true});
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({path: join(SHOTS, "results_out_of_range.png"), fullPage: true});
  await page.getByTestId("target-0.95").click();
  await expect(card.getByTestId("group-row-budget_beam").locator("[aria-label=dot]")).toBeVisible();
});

test("Live search: Hard walk uses one lazy projection, independent controls and recorded steps", async ({page}) => {
  const walk = fixture("walk_msmarco1m_0.95_2193");
  const bb = walk.methods.budget_beam, fixed = walk.methods.fixed_matched;
  type Hit = {id: number; within_kth: boolean};
  const idsText = (hits: Hit[]) => "Returned IDs: " + hits.map(hit =>
    `${hit.id} (${hit.within_kth ? "true neighbour" : "miss"})`).join(", ");
  const requests: string[] = [];
  await page.route("**/data/groups/msmarco1m.json", async route => {
    const data = await (await route.fetch()).json();
    data.query_text["1624"] = data.query_text["2193"];
    await route.fulfill({json: data});
  });
  // Observe the actual ring coordinates passed to Canvas for a shared expansion.
  await page.addInitScript(() => {
    const proto = CanvasRenderingContext2D.prototype;
    const clear = proto.clearRect, fill = proto.fill;
    proto.clearRect = function(...args) {
      this.canvas.dataset.finalShapes = "";
      this.canvas.dataset.provisional = "[]";
      return clear.apply(this, args);
    };
    proto.fill = new Proxy(fill, {
      apply(target, ctx: CanvasRenderingContext2D, args) {
        if (ctx.fillStyle === "#a8edc0") ctx.canvas.dataset.finalShapes += "T";
        return Reflect.apply(target, ctx, args);
      },
    });
    const arc = proto.arc;
    CanvasRenderingContext2D.prototype.arc = function(...args) {
      if (args[2] === 7) this.canvas.dataset.ring = JSON.stringify(args.slice(0, 2));
      if (args[2] === 4.5) {
        const points = JSON.parse(this.canvas.dataset.provisional ?? "[]");
        this.canvas.dataset.provisional = JSON.stringify([...points, args.slice(0, 2)]);
      }
      return arc.apply(this, args);
    };
  });
  let release!: () => void;
  const delay = new Promise<void>(resolve => {release = resolve;});
  let alternateWalk: typeof walk | undefined;
  await page.route("**/api/walk**", async route => {
    expect(route.request().method()).toBe("GET");
    const params = new URL(route.request().url()).searchParams;
    expect([params.get("exp"), params.get("target"), params.get("query")]).toEqual(["msmarco1m", "0.95", "2193"]);
    const methods = params.get("methods")!;
    requests.push(methods);
    if (methods === "budget_beam,patience") {
      await delay;
      await route.fulfill({status: 422, json: {error: "Obsolete walk refusal"}}).catch(() => {});
    } else if (methods === "budget_beam,one_shot") {
      await route.continue();
    } else if (methods === "budget_beam,fixed") {
      await route.fulfill({json: walk}); // Wrong method pair.
    } else if (alternateWalk) {
      await route.fulfill({json: alternateWalk});
    } else {
      const reply = await route.fetch();
      expect(reply.ok()).toBeTruthy();
      const actual = await reply.json();
      expect(actual.schema).toBe("bb.walk/1");
      for (const method of ["budget_beam", "fixed_matched"]) {
        expect(actual.methods[method].snapshots).toEqual(walk.methods[method].snapshots);
      }
      await route.fulfill({response: reply});
    }
  });
  await page.emulateMedia({reducedMotion: "reduce"});
  await page.goto("/live");
  await page.getByLabel("Difficulty").selectOption("hard");
  await ready(page, "/live");
  const sample = page.getByLabel("Sample", {exact: true});
  for (const id of ["1624", "2193"]) {
    await sample.selectOption(id);
    await expect(sample.locator("option:checked")).toHaveText("define seasickness");
    await expect(page.getByTestId("query-line")).toContainText(`Test query #${id}`);
  }
  await page.getByTestId("query-go").click();
  await liveOk(page);
  const card = page.getByTestId("search-walk");
  const open = card.getByRole("button", {name: "Search walk"});
  await expect(open).toHaveAttribute("aria-expanded", "false");
  expect(requests).toEqual([]);
  await open.press("Enter");
  const slider = card.getByRole("slider"), left = card.getByTestId("walk-budget_beam"), right = card.getByTestId("walk-fixed_matched");
  const rankedIds = (figure: Locator) => figure.getByTestId("walk-ranked-ids");
  const setStep = async (step: number) => {
    const current = Number(await slider.inputValue());
    for (let i = 0; i < Math.abs(step - current); i++) await slider.press(step > current ? "ArrowRight" : "ArrowLeft");
    await expect(slider).toHaveValue(String(step));
  };
  const summary = (method: typeof bb, step: number) => {
    const expansion = method.expansions[Math.min(step, method.expansions.length) - 1];
    return `step ${expansion?.step ?? 0} · ${(expansion?.dist_so_far ?? method.start.dist).toLocaleString("en-US")} distances · ${expansion?.hits_so_far ?? method.start.hits}/${walk.k} hits`;
  };
  expect(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches)).toBe(true);
  await expect(slider).toHaveValue(String(bb.n_expanded));
  for (const [figure, run] of [[left, bb], [right, fixed]] as const) {
    const shapes = run.topk.list.filter((hit: Hit) => hit.within_kth).map(() => "T").join("");
    await expect(figure.locator("canvas")).toHaveAttribute("data-final-shapes", shapes);
    await expect(figure.locator("canvas")).toHaveAttribute("data-provisional", "[]");
    const final = run.snapshots.at(-1);
    expect(final.ranked).toEqual(run.topk.list);
    await expect(rankedIds(figure)).toHaveText(idsText(final.ranked));
  }
  await expect(left).toContainText(summary(bb, bb.n_expanded));
  await expect(right).toContainText(summary(fixed, fixed.n_expanded));
  await expect(left).toContainText("Final top 10 · L 192 · 10/10 true neighbours");
  await expect(right).toContainText("Final top 10 · L 100 · 5/10 true neighbours");
  expect(await card.evaluate(el => el.getAnimations({subtree: true}).length)).toBe(0);
  expect(requests).toEqual(["budget_beam,fixed_matched"]);
  await slider.press("Home");
  await expect(left).toContainText(summary(bb, 0));
  await expect(left.locator("canvas")).toHaveAttribute("data-final-shapes", "");
  await expect(rankedIds(left)).toHaveCount(0);
  await expect(rankedIds(right)).toHaveCount(0);
  await slider.press("ArrowRight");
  await expect(left).toContainText(summary(bb, 1));
  await expect(right.locator("canvas")).toHaveAttribute("data-ring", /\[/);
  expect(await left.locator("canvas").getAttribute("data-ring")).toBe(await right.locator("canvas").getAttribute("data-ring"));
  expect(await left.locator("canvas").evaluate(el => el.clientWidth)).toBe(await right.locator("canvas").evaluate(el => el.clientWidth));
  const [first, second] = bb.snapshots;
  await setStep(first.after_step - 1);
  await expect(rankedIds(left)).toHaveCount(0);
  await slider.press("ArrowRight");
  await expect(rankedIds(left)).toHaveText(idsText(first.ranked));
  const before = await left.locator("canvas").getAttribute("data-provisional");
  const projected = [walk.query, ...walk.nodes] as {x: number; y: number; id?: number}[];
  const xs = projected.map(p => p.x), ys = projected.map(p => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const scale = Math.min(604 / (maxX - minX), 264 / (maxY - minY));
  const points: number[][] = JSON.parse(before!);
  expect(points).toHaveLength(first.ranked.length);
  first.ranked.forEach((hit: Hit, i: number) => {
    const node = projected.find(p => p.id === hit.id)!;
    expect(points[i][0]).toBeCloseTo(320 + (node.x - (minX + maxX) / 2) * scale);
    expect(points[i][1]).toBeCloseTo(150 - (node.y - (minY + maxY) / 2) * scale);
  });
  await setStep(second.after_step);
  expect(idsText(second.ranked)).not.toBe(idsText(first.ranked));
  await expect(rankedIds(left)).toHaveText(idsText(second.ranked));
  await expect(left.locator("canvas")).not.toHaveAttribute("data-provisional", before!);
  await slider.press("ArrowLeft");
  await expect(rankedIds(left)).toHaveText(idsText(first.ranked));
  await expect(left.locator("canvas")).toHaveAttribute("data-provisional", before!);
  await setStep(106);
  await expect(rankedIds(right)).toHaveCount(0);
  await expect(right.locator("canvas")).toHaveAttribute("data-final-shapes", "");
  await expect(right.locator("canvas")).toHaveAttribute("data-provisional", "[]");
  await slider.press("ArrowRight");
  await expect(right).toContainText("Stopped · step 107");
  await expect(right).toContainText("Final top 10 · L 100 · 5/10 true neighbours");
  await expect(right.locator("canvas")).toHaveAttribute("data-final-shapes", "TTTTT");
  const fixedAtStop = await right.locator("canvas").evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  await card.getByRole("button", {name: "Next"}).click();
  await expect(left).toContainText(summary(bb, fixed.n_expanded + 1));
  await expect(right).toContainText("Stopped · " + summary(fixed, fixed.n_expanded));
  await expect(right).toContainText(`Final top ${walk.k}`);
  await expect(card.getByText("Other returned result")).toHaveCount(0);
  await expect(left).toContainText("Provisional top 10");
  expect(await right.locator("canvas").evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL())).toBe(fixedAtStop);
  mkdirSync(SHOTS, {recursive: true});
  await card.screenshot({path: join(SHOTS, "live_walk_searching.png")});
  await card.getByRole("button", {name: "Previous"}).click();
  await expect(left).toContainText(summary(bb, fixed.n_expanded));
  await slider.press("End");
  await expect(left).toContainText("Stopped · step 194");
  await expect(left.locator("canvas")).toHaveAttribute("data-final-shapes", "TTTTTTTTTT");
  await expect(slider).toBeFocused();
  await expect(slider).toHaveCSS("outline-style", "solid");
  for (const size of SIZES) {
    await page.setViewportSize(size);
    // Slider focus and screenshot capture can scroll the card behind the sticky bar.
    await page.evaluate(async () => {
      window.scrollTo({top: 0, behavior: "instant"});
      await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    });
    expect(await overlaps(page), `${size.width}×${size.height}`).toEqual([]);
    for (const plot of [left, right]) {
      const box = await plot.locator("canvas").boundingBox();
      expect(box!.width).toBeGreaterThan(300);
      expect(box!.height).toBeGreaterThan(140);
    }
  }
  mkdirSync(SHOTS, {recursive: true});
  await card.evaluate(el => el.scrollIntoView({block: "center"}));
  await page.screenshot({path: join(SHOTS, "live_walk_2193.png"), animations: "disabled"});
  const picker = card.getByRole("combobox");
  await picker.selectOption("one_shot");
  await expect(card.getByTestId("walk-one_shot")).toContainText("Stopped", {timeout: LOAD});
  await picker.selectOption("patience");
  await expect.poll(() => requests.at(-1)).toBe("budget_beam,patience");
  await picker.selectOption("fixed");
  await expect(card).toContainText("does not contain the requested method pair");
  release();
  await picker.selectOption("fixed_matched");
  await expect(right).toContainText("Stopped");
  await expect(card).not.toContainText("Obsolete");
  const ranked = page.getByTestId("ranked-results");
  await ranked.getByRole("button", {name: "Ranked results"}).click();
  for (const run of [bb, fixed]) {
    await ranked.getByLabel("Method").selectOption(run.method);
    const rows = ranked.getByRole("row").locator("td:nth-child(2)");
    await expect(rows).toHaveText(run.snapshots.at(-1).ranked.map((hit: Hit) => String(hit.id)));
  }
  await ranked.getByLabel("Method").selectOption("one_shot");
  await page.getByTestId("path-card").getByTestId("legend-patience").click();
  await expect(picker).toHaveValue("fixed_matched");
  await expect(page.getByTestId("ranked-results").getByLabel("Method")).toHaveValue("one_shot");
  alternateWalk = structuredClone(walk);
  const snapshots = alternateWalk.methods.budget_beam.snapshots;
  snapshots[1].after_step = snapshots[0].after_step;
  delete alternateWalk.methods.fixed_matched.snapshots;
  await open.click();
  await open.click();
  await expect(right).toContainText("Final top 10 · L 100 · 5/10 true neighbours");
  await expect(rankedIds(right)).toHaveText(idsText(fixed.topk.list));
  await slider.press("Home");
  await setStep(first.after_step);
  await expect(rankedIds(left)).toHaveText(idsText(second.ranked));
  await expect(rankedIds(right)).toHaveCount(0);
  await page.reload();
  await expect(page.getByTestId("query-index")).toHaveValue("");
  await submitIndex(page, 2193);
  await expect(open).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-markers", "fixed_matched,budget_beam");
  await page.getByTestId("ranked-results").getByRole("button", {name: "Ranked results"}).click();
  await expect(page.getByTestId("ranked-results").getByLabel("Method")).toHaveValue("budget_beam");
});

test("Live search: missing match requests calibrated fixed ef and isolates a wrong query", async ({page}) => {
  const live = fixture("live_msmarco1m_vamana_0.9_2193");
  const exp = live.identity.experiment;
  await page.route("**/data/index.json", route => route.fulfill({json: {exports: [exp]}}));
  await page.route("**/api/experiments", route => route.fulfill({json: {loaded: exp,
    info: {experiment: exp, k: 10, half_b_indices: [2193], capabilities: {walk: true}}}}));
  await page.route("**/api/query?**", route => route.fulfill({json: live}));
  await page.route("**/api/walk?**", route => {
    const query = new URL(route.request().url()).searchParams;
    expect(Object.fromEntries(query)).toEqual({exp, query: "2193", target: "0.9", methods: "budget_beam,fixed"});
    return route.fulfill({json: fixture("walk_msmarco1m_0.95_2193")});
  });
  await page.goto("/live");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-exp", exp);
  await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", "ready");
  await page.getByTestId("target-0.9").click();
  await page.getByTestId("query-index").fill("2193");
  await page.getByTestId("query-go").click();
  await liveOk(page);
  const card = page.getByTestId("search-walk");
  await card.getByRole("button", {name: "Search walk"}).click();
  await expect(card.locator("option:checked")).toHaveText("fixed ef at its calibrated setting");
  await expect(card).toContainText(live.methods.fixed_matched.status);
  await expect(card).toContainText("different query or target");
  await expect(card.locator("canvas")).toHaveCount(0);
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-markers", /budget_beam/);
});

test("Live search: draft changes make no query requests and late answers stay hidden", async ({page}) => {
  await page.route("**/data/curated/msmarco1m.json", route => route.fulfill({status: 404, json: {error: "no curated lists"}}));
  await page.route("**/data/groups/msmarco1m.json", async route => {
    const data = await (await route.fetch()).json();
    data.targets["0.95"].groups.easy = {...data.targets["0.95"].groups.easy, status: "empty", count: 0, members: [], reason: "No eligible samples."};
    data.targets["0.95"].groups.typical_savings = {
      ...data.targets["0.95"].groups.typical_savings, status: "unavailable", count: null, members: null, reason: "Membership was not exported.",
    };
    await route.fulfill({json: data});
  });
  const requests: {path: string; id: string | null; method: string}[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (["/api/query", "/api/search", "/api/walk"].includes(url.pathname))
      requests.push({path: url.pathname, id: url.searchParams.get("query"), method: request.method()});
  });
  let release!: () => void;
  const pending = new Promise<void>(resolve => {release = resolve;});
  await page.route("**/api/query?**", async route => {
    await pending;
    await route.fulfill({json: fixture("live_msmarco1m_0.95_2193")});
  });
  await page.goto("/live");
  await ready(page, "/live");
  const input = page.getByTestId("query-index"), sample = page.getByLabel("Sample", {exact: true});
  await expect(input).toHaveValue("");
  await expect(sample).toHaveValue("");
  await expect(page.getByTestId("query-go")).toBeDisabled();
  await page.getByLabel("Difficulty").selectOption("easy");
  await expect(sample).toBeDisabled();
  await expect(page.getByRole("button", {name: "Random sample"})).toBeDisabled();
  await expect(page.getByTestId("query-picker")).toContainText("Curated samples unavailable");
  await expect(page.getByTestId("query-picker")).toContainText("No eligible samples.");
  await page.getByLabel("Difficulty").selectOption("typical");
  await expect(page.getByRole("button", {name: "Random sample"})).toBeDisabled();
  await expect(page.getByTestId("query-picker")).toContainText("Membership was not exported.");
  await page.getByLabel("Difficulty").selectOption("hard");
  const hard = fixture("groups_msmarco1m_0.95").targets["0.95"].groups.hard.members;
  await expect.poll(() => sample.locator('option[value]:not([value=""])').evaluateAll(options =>
    options.map(option => Number((option as HTMLOptionElement).value)))).toEqual(hard);
  await input.fill("custom draft");
  await sample.selectOption("2193");
  await sample.press("Enter");
  await expect(page.getByTestId("ranked-results")).toHaveCount(0);
  expect(requests).toEqual([]);
  await input.press("Enter");
  await expect.poll(() => requests).toEqual([{path: "/api/query", id: "2193", method: "GET"}]);
  await sample.selectOption("1624");
  await page.getByTestId("target-0.97").click();
  const completed = page.waitForResponse(r => new URL(r.url()).pathname === "/api/query");
  release();
  await completed;
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-live", "none");
  await expect(page.getByTestId("ranked-results")).toHaveCount(0);
  await page.reload();
  await ready(page, "/live");
  await expect(input).toHaveValue("");
  expect(requests).toHaveLength(1);
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-gist1m").click();
  await ready(page, "/live");
  await page.getByRole("button", {name: "Random sample"}).click();
  await expect(input).toHaveValue(/^Image descriptor #\d+$/);
  expect(requests).toHaveLength(1);
});

test("Live search: curated order and draws from the selected category by test ID", async ({page}) => {
  const curatedResponse = await page.request.get("/data/curated/msmarco1m.json");
  expect(curatedResponse.ok()).toBeTruthy();
  const served = await curatedResponse.json();
  expect(served.schema).toBe("bb.curated/1");
  const curated = fixture("curated_msmarco1m_0.95").targets["0.95"];
  const groupFile = fixture("groups_msmarco1m_0.95");
  const population: number[] = groupFile.targets["0.95"].groups.all.members;
  expect(population).toHaveLength(2500);
  const sample = page.getByLabel("Sample", {exact: true});
  const difficulty = page.getByLabel("Difficulty");
  const options = sample.locator('option[value]:not([value=""])');
  const values = () => options.evaluateAll(nodes => nodes.map(option => Number((option as HTMLOptionElement).value)));
  await page.goto("/live");
  for (const [filter, key] of [["all", "all"], ["later_stop", "later_stop"], ["loss", "more_work_or_lower_recall"],
    ["easy", "easy"], ["typical", "typical_savings"], ["hard", "hard"]]) {
    const list = key === "all" ? curated.all : curated.groups[key];
    const actual = key === "all" ? served.targets["0.95"].all : served.targets["0.95"].groups[key];
    expect(actual.ids).toEqual(list.ids);
    await difficulty.selectOption(filter);
    await expect.poll(values).toEqual(list.ids);
    expect(new Set(await values()).size).toBe(list.ids.length);
    await expect(options).toHaveText(list.ids.map((id: number) => groupFile.query_text[id]));
  }
  expect((await values())[0]).toBe(2193);
  await expect(options.first()).toHaveText("define seasickness");

  const hard: number[] = groupFile.targets["0.95"].groups.hard.members;
  const queryRequests: string[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.pathname === "/api/query") queryRequests.push(url.searchParams.get("query")!);
  });
  await ready(page, "/live");
  const random = page.getByRole("button", {name: "Random sample"});
  for (const [filter, members, curatedIds] of [
    ["all", population, curated.all.ids],
    ["hard", hard, curated.groups.hard.ids],
  ] as const) {
    await difficulty.selectOption(filter);
    const drawIndex = members.findIndex(id => id > 2500 && !curatedIds.includes(id) && (filter === "hard" || !hard.includes(id)));
    expect(drawIndex).toBeGreaterThanOrEqual(0);
    const draw = members[drawIndex];
    await page.evaluate(value => { Math.random = () => value; }, (drawIndex + 0.5) / members.length);
    await random.click({timeout: 5_000});
    await expect(sample).toHaveValue(String(draw));
    await expect.poll(values).toEqual([...curatedIds, draw]);
    await expect(difficulty).toHaveValue(filter);
    await expect(page.getByTestId("query-index")).toHaveValue(groupFile.query_text[draw]);
    expect(queryRequests).toHaveLength(0);
  }
  const draw = await sample.inputValue();
  await page.getByTestId("query-go").click();
  await liveOk(page);
  await expect(difficulty).toHaveValue("hard");
  await expect(sample).toHaveValue(draw);
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-query", draw);
  expect(queryRequests).toEqual([draw]);
});

test("Live search: delayed curated lists follow the active target and graph", async ({page}) => {
  const ms = await (await page.request.get("/data/curated/msmarco1m.json")).json();
  const gist = await (await page.request.get("/data/curated/gist1m.json")).json();
  ms.targets["0.97"].groups.hard = {...ms.targets["0.97"].groups.hard, status: "empty", reason: "No eligible curated samples.", ids: []};
  await page.route("**/api/experiments", route => route.fulfill({json: {loading: "msmarco1m"}}));
  let deliverMs!: () => void, deliverGist!: () => void;
  const msDelay = new Promise<void>(resolve => {deliverMs = resolve;});
  const gistDelay = new Promise<void>(resolve => {deliverGist = resolve;});
  let msCalls = 0;
  await page.route("**/data/curated/msmarco1m.json", async route => {
    if (++msCalls === 1) await msDelay;
    await route.fulfill({json: ms});
  });
  await page.route("**/data/curated/gist1m.json", async route => {
    await gistDelay;
    await route.fulfill({json: gist}).catch(() => {});
  });
  await page.goto("/live");
  const sample = page.getByLabel("Sample", {exact: true});
  const difficulty = page.getByLabel("Difficulty");
  await difficulty.selectOption("hard");
  await page.getByTestId("target-0.97").click();
  deliverMs();
  await expect(page.getByTestId("query-picker")).toContainText("No eligible curated samples.");
  await expect(sample).toBeDisabled();
  await expect(page.getByText("Curated samples unavailable")).toHaveCount(0);

  const chooseGraph = async (exp: string) => {
    await page.getByTestId("graph").click();
    await page.getByTestId(`graph-${exp}`).click();
  };
  const gistRequest = page.waitForRequest("**/data/curated/gist1m.json");
  await chooseGraph("gist1m");
  await gistRequest;
  await chooseGraph("msmarco1m");
  deliverGist();
  await page.getByTestId("target-0.95").click();
  await difficulty.selectOption("hard");
  await expect(sample.locator('option[value="2193"]')).toHaveText("define seasickness");

  await chooseGraph("gist1m");
  await page.getByTestId("target-0.98").click();
  await difficulty.selectOption("hard");
  await expect(sample).toBeDisabled();
  expect(gist.targets["0.98"].groups.hard.reason).toContain("half-A knob");
  await expect(page.getByTestId("query-picker")).toContainText(
    "Budget Beam's knob chosen on calibration queries does not reach this target inside its calibrated range, so there is nothing to match");
  await expect(page.getByTestId("query-picker")).not.toContainText("half-A");
  await difficulty.selectOption("easy");
  const easy = gist.targets["0.98"].groups.easy.ids;
  await expect(sample.locator('option[value]:not([value=""])')).toHaveText(easy.map((id: number) => `Image descriptor #${id}`));
});

test("Results: category tooltip delay, dismissal and published subtitle at presentation sizes", async ({page}) => {
  await page.goto("/results");
  const hard = page.getByTestId("group-hard"), tip = page.getByRole("tooltip");
  await hard.hover();
  await expect(tip).toHaveCount(0);
  await expect(tip).toContainText("searched longer", {timeout: 3500});
  await page.mouse.move(0, 0);
  await expect(tip).toHaveCount(0);
  await hard.focus();
  await expect(tip).toContainText("searched longer", {timeout: 500});
  await hard.press("Escape");
  await expect(tip).toHaveCount(0);
  for (const size of SIZES) {
    await page.setViewportSize(size);
    const subtitle = page.getByTestId("recorded-card").locator("header p");
    await expect(subtitle).toContainText("quiet-machine records");
    expect(await subtitle.evaluate(el => el.getBoundingClientRect().height <= parseFloat(getComputedStyle(el).lineHeight) + 1)).toBe(true);
  }
});

test("Live search: a target change reruns the submitted query in place and ignores a stale answer", async ({page}) => {
  const requests: string[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.pathname === "/api/query") requests.push(`${url.searchParams.get("target")}/${url.searchParams.get("query")}`);
  });
  const gates = new Map<string, () => void>();
  const held = new Map<string, Promise<void>>();
  for (const t of ["0.97", "0.98"]) held.set(t, new Promise<void>(resolve => gates.set(t, resolve)));
  await page.route("**/api/query?**", async route => {
    const t = new URL(route.request().url()).searchParams.get("target")!;
    await held.get(t);
    await route.continue();
  });
  await page.goto("/live");
  await ready(page, "/live");
  const live = page.getByTestId("page-live");
  // An empty page never searches.
  await page.getByTestId("target-0.97").click();
  await page.getByTestId("target-0.95").click();
  expect(requests).toEqual([]);
  await page.getByLabel("Difficulty").selectOption("hard");
  await page.getByLabel("Sample", {exact: true}).selectOption("2193");
  await page.getByTestId("query-go").click();
  await liveOk(page);
  expect(requests).toEqual(["0.95/2193"]);
  await expect(live).toHaveAttribute("data-shown-target", "0.95");

  const ranked = page.getByTestId("ranked-results");
  await ranked.getByRole("button", {name: "Ranked results", exact: true}).press("Enter");
  await ranked.getByLabel("Method").selectOption("one_shot");
  const walk = page.getByTestId("search-walk");
  await walk.getByRole("button", {name: "Search walk"}).click();
  await expect(walk.getByLabel(/Expansion step/)).toBeVisible({timeout: LOAD});
  for (const name of ["ranked-results", "search-walk", "path-card", "table-card"]) {
    await page.getByTestId(name).evaluate(node => { (node as HTMLElement).dataset.mounted = "first"; });
  }
  await page.evaluate(() => window.scrollTo(0, 420));
  const scrolled = await page.evaluate(() => window.scrollY);
  expect(scrolled).toBeGreaterThan(0);

  await page.getByTestId("target-0.97").click();
  await expect.poll(() => requests).toEqual(["0.95/2193", "0.97/2193"]);
  await expect(live).toHaveAttribute("data-updating", "true");
  await expect(live).toHaveAttribute("data-shown-target", "0.95");
  await expect(page.getByTestId("live-updating")).toHaveText(/Updating for target 0.97\. The results below are for target 0.95/);
  await expect(ranked.getByTestId("updating")).toHaveText("Updating · showing 0.95");
  await expect(ranked.getByRole("button", {name: "Ranked results", exact: true})).toHaveAttribute("aria-expanded", "true");
  await expect(ranked.getByLabel("Method")).toHaveValue("one_shot");
  mkdirSync(SHOTS, {recursive: true});
  await page.screenshot({path: join(SHOTS, "live_updating.png")});

  // A quick second change: the 0.97 answer then arrives but belongs to no shown target.
  await page.getByTestId("target-0.98").click();
  const stale = page.waitForResponse(r => r.url().includes("/api/query") && r.url().includes("target=0.97"));
  gates.get("0.97")!();
  await stale;
  await expect.poll(() => requests).toEqual(["0.95/2193", "0.97/2193", "0.98/2193"]);
  await expect(live).toHaveAttribute("data-shown-target", "0.95");
  await expect(live).toHaveAttribute("data-updating", "true");
  await expect(page.getByTestId("live-updating")).toContainText("Updating for target 0.98");
  gates.get("0.98")!();
  await expect(live).toHaveAttribute("data-live", "ok", {timeout: LOAD});
  await expect(live).toHaveAttribute("data-shown-target", "0.98");
  await expect(live).toHaveAttribute("data-updating", "false");
  await expect(page.getByTestId("live-updating")).toHaveCount(0);
  await expect(page.getByTestId("updating")).toHaveCount(0);
  for (const name of ["ranked-results", "search-walk", "path-card", "table-card"]) {
    await expect(page.getByTestId(name)).toHaveAttribute("data-mounted", "first");
  }
  await expect(ranked.getByRole("button", {name: "Ranked results", exact: true})).toHaveAttribute("aria-expanded", "true");
  await expect(ranked.getByLabel("Method")).toHaveValue("one_shot");
  await expect(walk.getByRole("button", {name: "Search walk"})).toHaveAttribute("aria-expanded", "true");
  await expect(walk.getByLabel(/Expansion step/)).toBeVisible({timeout: LOAD});
  expect(Math.abs(await page.evaluate(() => window.scrollY) - scrolled)).toBeLessThan(2);
  await expect(live).toHaveAttribute("data-query", "2193");
  await expect(page.getByTestId("query-index")).toHaveValue("define seasickness");

  // Back to a target already answered: shown from the cache, no new request.
  await page.getByTestId("target-0.95").click();
  await expect(live).toHaveAttribute("data-shown-target", "0.95");
  expect(requests).toHaveLength(3);
  // An edited draft is never searched by a target change.
  await page.getByTestId("query-index").fill("define seasickness symptoms");
  await page.getByTestId("target-0.97").click();
  await expect(ranked).toHaveCount(0);
  await expect(live).toHaveAttribute("data-live", "none");
  expect(requests).toHaveLength(3);
});

test("Live search: Difficulty follows the searched query's membership at the active target", async ({page}) => {
  const groups = await (await page.request.get("/data/groups/msmarco1m.json")).json();
  const curated = await (await page.request.get("/data/curated/msmarco1m.json")).json();
  const order = [["hard", "hard"], ["later_stop", "later_stop"], ["loss", "more_work_or_lower_recall"], ["easy", "easy"], ["typical", "typical_savings"]];
  const home = (t: string, id: number, current = "all") => {
    const holds = (filter: string) => {
      const key = order.find(([f]) => f === filter)?.[1];
      const g = key && groups.targets[t].groups[key];
      return !!g && g.status === "available" && g.members.includes(id);
    };
    return holds(current) ? current : order.map(([f]) => f).find(holds) ?? "all";
  };
  const requests: string[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (["/api/query", "/api/search"].includes(url.pathname)) requests.push(url.pathname);
  });
  await page.goto("/live");
  await ready(page, "/live");
  const live = page.getByTestId("page-live");
  const difficulty = page.getByLabel("Difficulty");
  const sample = page.getByLabel("Sample", {exact: true});
  await expect(difficulty).toHaveValue("all");
  await page.getByTestId("query-index").fill("2193");
  await page.getByTestId("query-go").click();
  await liveOk(page);
  await expect(difficulty).toHaveValue(home("0.95", 2193));
  await expect(difficulty).toHaveValue("hard");
  await expect(sample).toHaveValue("2193");
  await expect(live).toHaveAttribute("data-query", "2193");
  expect(requests).toEqual(["/api/query"]);

  await page.getByTestId("target-0.97").click();
  await expect(live).toHaveAttribute("data-shown-target", "0.97", {timeout: LOAD});
  await expect(difficulty).toHaveValue(home("0.97", 2193, "hard"));
  expect(requests).toEqual(["/api/query", "/api/query"]);

  // A member of the current category keeps it, even when an earlier category also holds it.
  const later = curated.targets["0.97"].groups.later_stop.ids[0];
  await difficulty.selectOption("later_stop");
  await sample.selectOption(String(later));
  await page.getByTestId("query-go").click();
  await liveOk(page);
  await expect(difficulty).toHaveValue("later_stop");
  await expect(sample).toHaveValue(String(later));
  expect(requests).toHaveLength(3);

  const info = (await (await page.request.get("/api/experiments")).json()).info;
  if (info.capabilities?.custom_text?.status === "available") {
    await page.getByTestId("query-index").fill("how long does seasickness last");
    await page.getByTestId("query-go").click();
    await liveOk(page);
    await expect(difficulty).toHaveValue("all");
    await expect(page.getByTestId("query-index")).toHaveValue("how long does seasickness last");
    expect(requests).toEqual(["/api/query", "/api/query", "/api/query", "/api/search"]);
  }
});

test("Live search: ranked and exact passages start at one position with one visible copy", async ({page}) => {
  await page.goto("/live");
  await ready(page, "/live");
  await page.getByLabel("Difficulty").selectOption("hard");
  await page.getByLabel("Sample", {exact: true}).selectOption("2193");
  await page.getByTestId("query-go").click();
  await liveOk(page);
  const ranked = page.getByTestId("ranked-results");
  await ranked.getByRole("button", {name: "Ranked results", exact: true}).press("Enter");
  await ranked.getByText("Exact nearest by vector").click();
  for (const size of SIZES) {
    await page.setViewportSize(size);
    for (const rows of [ranked.locator("table").first().locator("tbody tr"), ranked.locator("details tbody tr")]) {
      await expect(rows).toHaveCount(10);
      const cells = await rows.evaluateAll(nodes => nodes.map(row => {
        const cell = row.querySelector("td:last-child")!;
        const texts = cell.querySelectorAll('[data-testid="passage-text"]');
        return {copies: texts.length, left: texts[0].getBoundingClientRect().left - cell.getBoundingClientRect().left,
          button: !!cell.querySelector("button"), text: (texts[0].textContent ?? "").length};
      }));
      expect(cells.every(c => c.copies === 1)).toBe(true);
      expect(cells.some(c => c.button) && cells.some(c => !c.button)).toBe(true);
      cells.forEach(c => expect(c.left).toBeCloseTo(cells[0].left, 0));
    }
  }
  for (const mode of ["time", "dist"]) {
    await page.getByTestId(`mode-${mode}`).click();
    const band = page.getByTestId("band-note");
    // The live value is kept, labelled as live; its note says why it can differ from Results.
    await expect(band).toContainText(/\d+% (less|more) time \(live, this laptop\) · \d+% (fewer|more) distances · recall 1\.0 vs 0\.5 \(0\.5 higher\)/);
    await expect(band).not.toContainText("on this laptop");
    const about = band.getByRole("button", {name: "About the live time"});
    await about.press("Enter");
    const note = page.getByRole("dialog");
    await expect(note).toContainText("Live timings vary with machine load.");
    await expect(note).toContainText("The saved timing on Results is measured the same way");
    await dismissNote(page, about);
  }
  const long = ranked.locator("table").first().locator("tbody tr td:last-child button").first();
  await long.focus();
  await long.press("Space");
  await expect(long).toHaveAttribute("aria-expanded", "true");
  await expect(long.locator('[data-testid="passage-text"]')).not.toHaveClass(/line-clamp-2/);
  await long.press("Enter");
  await expect(long).toHaveAttribute("aria-expanded", "false");
});

test("Results: every available group opens on its representative, or its first member when it has none", async ({page}) => {
  await page.goto("/results");
  const card = page.getByTestId("query-card");
  // Representatives are always members now: Easy at MS MARCO HNSW 0.99 opens on its own.
  const hnsw = await (await page.request.get("/data/groups/msmarco1m.json")).json();
  const easy = hnsw.targets["0.99"].groups.easy;
  expect(easy.representative.test_index).toBe(3853);
  expect(easy.members).toContain(3853);
  await page.getByTestId("target-0.99").click();
  await page.getByTestId("group-easy").click();
  await expect(card).toHaveAttribute("data-query", "3853");
  await expect(card.getByTestId("default-member")).toHaveCount(0);
  await expect(card).toContainText("How the representative was chosen");
  await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
  for (const [exp, target, group, key] of [["msmarco1m_nsg", "0.99", "all", "all"], ["gist1m", "0.98", "all", "all"]]) {
    const groups = await (await page.request.get(`/data/groups/${exp}.json`)).json();
    const members: number[] = groups.targets[target].groups[key].members;
    if (exp !== "msmarco1m") {
      await page.getByTestId("graph").click();
      await page.getByTestId(`graph-${exp}`).click();
      await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    }
    await page.getByTestId(`target-${target}`).click();
    await page.getByTestId(`group-${group}`).click();
    await expect(card).toHaveAttribute("data-query", String(Math.min(...members)));
    await expect(card.getByTestId("default-member")).toContainText("first member by test index");
    await expect(page.getByTestId("path-chart").locator("svg")).toBeVisible();
  }
  await page.getByTestId("target-0.97").click();
  await page.getByTestId("group-easy").click();
  await expect(card).toHaveAttribute("data-query", /\d+/);
  await expect(card.getByTestId("default-member")).toHaveCount(0);
});

async function loadTestSources(page: Page) {
  const ms = fixture("loadtest_run_msmarco1m");
  const gist = fixture("loadtest_run_gist1m");
  const template = fixture("loadtest_runs_synthetic").runs[0];
  const partial = {...template, exp: ms.experiment, default: false, status: "incomplete"};
  const defaults = [ms, gist].map(run => ({...template, exp: run.experiment, run_id: run.run_id, default: true}));
  await page.route("**/api/loadtest/runs", r => r.fulfill({json: {runs: [partial, ...defaults]}}));
  for (const run of [ms, gist]) {
    await page.route(`**/api/loadtest/runs/${run.experiment}/${run.run_id}`, r => r.fulfill({json: run}));
  }
  const recorded = fixture("loadtest_recorded");
  await page.route("**/api/loadtest/recorded", r => r.fulfill({json: recorded}));
  // Prevent a regression from starting a real job.
  await page.route("**/api/loadtest/live**", r => r.abort());
  return {ms, gist, recorded, partial, defaults};
}
const storedRun = (page: Page) => page.getByRole("region", {name: "Stored run", exact: true});
const datasetOption = (page: Page, name: string) => page.getByRole("group", {name: "Dataset", exact: true})
  .getByRole("radio", {name, exact: true});
test("Load test: default capacities, shared timetable load, independent N users and recorded timetable", async ({page}) => {
  const {ms, gist, recorded} = await loadTestSources(page);
  await page.goto("/load-test");
  const stored = storedRun(page);
  await expect(page.getByText("engine only, no web server", {exact:true})).toBeVisible();
  await expect(stored.getByText("this laptop, real load", {exact:true})).toBeVisible();
  await expect(stored.getByLabel("Run", {exact:true})).toHaveCount(0);
  await stored.getByText("Settings", {exact:true}).click();
  await expect(stored.getByText(/test queries.*7 search threads/)).toBeVisible();
  await expect(stored).not.toContainText("not used to train the model or choose its settings");
  await expect(stored).toContainText("Requests arrive on a fixed schedule. Latency includes time spent waiting in the queue.");
  await expect(stored).toContainText("tuned one-shot p99 is 0.71 ms, Budget Beam 1.05 ms and fixed ef 0.69 ms");

  const capacity = stored.getByRole("table", {name:"Capacity", exact:true});
  const load = stored.locator("header").getByLabel("Load", {exact:true});
  const timetable = stored.getByRole("table", {name:"Timetable measurements"});
  for (const [run, name, count, ratio] of [[ms, "MS MARCO", "22,510", "1.588×"], [gist, "GIST1M", "2,100", "1.156×"]]) {
    await datasetOption(page, name).click({timeout: 5_000});
    await expect(capacity).toContainText(count);
    await expect(capacity).toContainText(ratio);
    const control = capacity.getByRole("row").filter({hasText: "Budget Beam + load control"});
    const merged = control.getByRole("cell").first();
    await expect(merged).toHaveAttribute("colspan", "2");
    await expect(merged).toHaveCSS("text-align", "center");
    await expect(merged).toHaveText("Shorter searches when the queue grows can lower recall. Equal-recall capacity unavailable.");
    const raw = run.capacity["budget_beam+load_control"].median_per_s;
    await expect(stored).not.toContainText(Math.round(raw).toLocaleString("en-US"));
    await expect(stored).not.toContainText(String(raw));
    await expect(capacity.getByRole("rowheader", {name:"One-shot (tuned)", exact:true})).toHaveCount(run === gist ? 0 : 1);
    await expect(stored.getByLabel("Load", {exact:true})).toHaveCount(1);
    await load.selectOption("1.2");
    await expect(capacity.getByRole("columnheader", {name:"Timetable recall@10 at load 1.2"})).toBeVisible();
    const controlPoint = run.open_loop.series["budget_beam+load_control"].find((p: {load:number}) => p.load === 1.2);
    await expect(control.getByRole("cell").last()).toHaveText(controlPoint.recall_mean.toFixed(5));
    for (const pct of ["p50","p95","p99"]) {
      await stored.getByLabel("Percentile").selectOption(pct);
      for (const [i, m] of run.methods.entries()) {
        const point = run.open_loop.series[m.id].find((p: {load:number}) => p.load === 1.2);
        const row = timetable.locator("tbody tr").nth(i);
        if (m.reason) { await expect(row).toContainText(m.reason); continue; }
        await expect(row).toContainText(point["latency_ms_"+pct].toFixed(2));
        await expect(row).toContainText(point.recall_mean.toFixed(5));
        await expect(row).toContainText(point.recall_gap_vs_fixed.toFixed(5));
        if (point.overloaded) await expect(row).toContainText(`Overloaded · ${point.overloaded_repeats}/${point.repeats}`);
      }
    }
    await stored.getByRole("tab",{name:"Timetable"}).press("ArrowRight");
    await expect(stored.getByRole("tab",{name:"N users"})).toBeFocused();
    await expect(stored.getByRole("figure")).toContainText(run.closed_loop.note);
    await expect(timetable).toHaveCount(0);
    const users = stored.getByLabel("Users",{exact:true});
    await users.selectOption("7");
    const point = run.closed_loop.series.budget_beam.find((p: {clients:number}) => p.clients === 7);
    const table = stored.getByRole("table",{name:"N users measurements"});
    await expect(table).toContainText(point.latency_ms_p99.toFixed(2));
    await expect(table).toContainText(point.recall_mean.toFixed(5));
    await expect(load).toHaveValue("1.2");
    await load.selectOption("0.95");
    await expect(users).toHaveValue("7");
    await expect(table).toContainText(point.latency_ms_p99.toFixed(2));
    await stored.getByRole("tab",{name:"Timetable"}).click();
    const updated = run.open_loop.series.budget_beam.find((p: {load:number}) => p.load === 0.95);
    await expect(timetable.locator("tbody tr").first()).toContainText(updated.latency_ms_p99.toFixed(2));
  }

  const archive = page.getByRole("region",{name:"Recorded timetable"});
  const recordedTable = archive.getByRole("table",{name:"Recorded measurements"});
  const block = recorded.experiments.find((e: {experiment: string}) => e.experiment === gist.experiment);
  await archive.getByLabel("Recorded load", {exact:true}).selectOption("1.2");
  const saved = block.open_loop.series.budget_beam.find((p: {load: number}) => p.load === 1.2);
  const savedRow = recordedTable.locator("tbody tr").first();
  await expect(archive).toContainText(gist.graph);
  await expect(archive).not.toContainText("quiet run 2");
  await expect(archive.getByText("p95 and overload were not recorded. The recorded runs had no one-shot rows.")).toHaveCount(1);
  await expect(recordedTable.getByRole("columnheader", {name: /p95|overload/i})).toHaveCount(0);
  await expect(recordedTable.getByRole("rowheader", {name: /one-shot/i})).toHaveCount(0);
  await expect(savedRow).toContainText(saved.spread.latency_ms_p99.join("–"));
  await expect(savedRow).toContainText(saved.recall_mean.toFixed(5));
  await expect(load).toHaveValue("0.95");
});

test("Load test: opening and switching datasets sends no live-job requests", async ({page}) => {
  await loadTestSources(page);
  const liveRequests: string[] = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname.startsWith("/api/loadtest/live")) liveRequests.push(request.url());
  });
  await page.goto("/load-test");
  const capacity = storedRun(page).getByRole("table", {name:"Capacity", exact:true});
  for (const [dataset, count] of [["MS MARCO", "22,510"], ["GIST1M", "2,100"], ["MS MARCO", "22,510"]]) {
    await datasetOption(page, dataset).click({timeout: 5_000});
    await expect(capacity).toContainText(count);
  }
  await expect(page.getByRole("heading", {name: "Small live run"})).toHaveCount(0);
  expect(liveRequests).toEqual([]);
});

test("Load test: dataset switch discards late stored replies", async ({page}) => {
  const {ms} = await loadTestSources(page);
  let release!: () => void;
  const delayed = new Promise<void>(resolve => { release = resolve; });
  await page.route("**/api/loadtest/runs/msmarco1m/"+ms.run_id, async r => {await delayed; await r.fulfill({json:ms});});
  const pending = page.waitForRequest("**/msmarco1m/"+ms.run_id);
  await page.goto("/load-test");
  await pending;
  try {
    await datasetOption(page, "GIST1M").click({timeout: 5_000});
    await expect(storedRun(page)).toContainText("1.156×");
  } finally {
    release();
  }
  await expect(storedRun(page)).not.toContainText("1.588×");
  await datasetOption(page, "MS MARCO").click({timeout: 5_000});
  await expect(storedRun(page)).toContainText("1.588×");
});
test("Load test: controls, legends and tables at presentation sizes", async ({page}) => {
  await loadTestSources(page);
  await page.emulateMedia({reducedMotion:"reduce"});
  await page.goto("/load-test");
  const stored = storedRun(page);
  const capacity = stored.getByRole("table", {name: "Capacity", exact: true});
  await expect(stored.getByRole("figure")).toContainText("One-shot (tuned)");
  for (const [dataset, count] of [["MS MARCO", "22,510"], ["GIST1M", "2,100"]]) {
    const option = datasetOption(page, dataset);
    await expect(option).toBeVisible({timeout: 5_000});
    await option.click({timeout: 5_000});
    await expect(option).toHaveAttribute("aria-checked", "true", {timeout: 5_000});
    await expect(capacity).toContainText(count, {timeout: 5_000});
    for (const tab of ["Timetable", "N users"]) {
      const tabControl = stored.getByRole("tab", {name: tab, exact: true});
      await tabControl.click({timeout: 5_000});
      const figure = stored.getByRole("figure", {name: tab + " latency", exact: true});
      const chart = figure.locator(".plot svg");
      const labels = figure.locator('[aria-label="y-axis tick label"] text');
      for (const size of SIZES) {
        await page.setViewportSize(size);
        await tabControl.press(tab === "Timetable" ? "Home" : "End");
        await expect(tabControl).toBeFocused();
        await expect(tabControl).toHaveCSS("outline-style", "solid");
        await expect(tabControl).toHaveCSS("transition-duration", "0s");
        expect(await page.locator(".load-table").evaluateAll(tables => tables.every(t => {
          const rect = t.getBoundingClientRect();
          return rect.left >= 0 && rect.right <= window.innerWidth && t.scrollWidth <= t.clientWidth + 1;
        }))).toBe(true);
        await expect(chart).toBeVisible();
        await expect.poll(() => chart.evaluate(svg => Math.abs(
          svg.getBoundingClientRect().width - svg.parentElement!.getBoundingClientRect().width,
        ))).toBeLessThan(1);
        await expect.poll(() => labels.count()).toBeGreaterThan(1);
        const intersections = await labels.evaluateAll(elements => elements.flatMap((label, index) => {
          const a = label.getBoundingClientRect();
          return elements.slice(index + 1).filter(other => {
            const b = other.getBoundingClientRect();
            return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
          }).map(other => [label.textContent, other.textContent]);
        }));
        expect(intersections, `${dataset} · ${tab} · ${size.width}×${size.height}`).toEqual([]);
        if (dataset === "MS MARCO" && tab === "Timetable" && size.width === 1440) {
          mkdirSync(SHOTS, {recursive: true});
          await figure.screenshot({path: join(SHOTS, "load-test-timetable-axis.png")});
        }
      }
    }
  }
});
test("Load test: no default and unavailable default files preserve the recorded timetable", async ({page}) => {
  const {partial, defaults} = await loadTestSources(page);
  const requestedRuns: string[] = [];
  await page.route("**/api/loadtest/runs/*/*", route => {
    requestedRuns.push(new URL(route.request().url()).pathname);
    return route.fulfill({status: 404, json: {error:"no such load-test run"}});
  });
  await page.route("**/api/loadtest/runs", route => route.fulfill({json:{runs:[partial, defaults[1]]}}));
  await page.goto("/load-test");
  const stored = storedRun(page);
  const recorded = page.getByRole("table", {name:"Recorded measurements"});
  await expect(stored).toContainText("No default run yet");
  await expect(stored.getByLabel("Run", {exact:true})).toHaveCount(0);
  await expect(recorded).toBeVisible();
  expect(requestedRuns).toEqual([]);
  await datasetOption(page, "GIST1M").click({timeout: 5_000});
  await expect(stored).toContainText("no such load-test run");
  await expect(stored.getByRole("table")).toHaveCount(0);
  await expect(recorded).toBeVisible();
  expect(requestedRuns).toEqual([`/api/loadtest/runs/gist1m/${defaults[1].run_id}`]);
});

const SSD = "msmarco1m_vamana_ssd";
const SSD_LABEL = "MS MARCO 1M · Vamana · SSD, real reads";
const SSD_RAM = "msmarco1m_vamana";
const SSD_QUERY = 2193;

async function ssdSources(page: Page) {
  const saved = fixture(`export_${SSD}_0.95`);
  const groups = fixture(`groups_${SSD}_0.95`);
  const replay = fixture(`replay_${SSD}_${SSD_QUERY}`);
  const live = fixture(`live_${SSD}_0.95_${SSD_QUERY}`);
  const disk = fixture(`disk_check_${SSD}`);
  await page.route("**/data/index.json", r => r.fulfill({json: {exports: ["msmarco1m", "msmarco1m_nsg", SSD_RAM, "gist1m", SSD]}}));
  await page.route(`**/data/${SSD}.json`, r => r.fulfill({json: saved}));
  await page.route(`**/data/groups/${SSD}.json`, r => r.fulfill({json: groups}));
  await page.route(`**/data/replays/${SSD}/*.json`, r => new URL(r.request().url()).pathname.endsWith(`/${SSD_QUERY}.json`)
    ? r.fulfill({json: replay}) : r.fulfill({status: 404, json: {error: "No replay for this test query in the fixture."}}));
  return {saved, groups, replay, live, disk};
}

async function chooseGraph(page: Page, id: string) {
  await page.getByTestId("graph").click();
  await page.getByTestId(`graph-${id}`).click();
}

async function assertNoteWrap(scope: Locator, note: string) {
  const text = scope.getByTestId("storage-note");
  await expect(text).toBeVisible();
  await expect(text).toHaveText(note);
  expect(await text.evaluate(el => {
    const range = document.createRange();
    range.selectNodeContents(el);
    return range.getClientRects().length > 1 && el.scrollWidth <= el.clientWidth + 1;
  })).toBe(true);
}

test("Results: K1-c SSD records, sections, and measured vs modelled measurements", async ({page}) => {
  const {saved, groups, disk} = await ssdSources(page);
  // An absent counted record for a tuned method must leave its own Time result visible.
  const chosen = saved.targets["0.95"].recorded.rows.find((r: {method: string}) => r.method === "one_shot_chosen");
  chosen.dist = null;
  chosen.counted = saved.targets["0.95"].recorded.rows.find((r: {method: string}) => r.method === "one_shot_best").counted;
  await page.goto("/results");
  await chooseGraph(page, SSD);
  const benchmark = page.getByTestId("recorded-card");
  const fixed = benchmark.getByTestId("speedup-row-budget_beam");
  await expect(fixed).toContainText("1.28×");
  await expect(fixed).toContainText("1.21–1.36");
  const best = benchmark.getByTestId("ssd-best-rule");
  await expect(best).toContainText("One-shot, staged");
  await expect(best).toContainText("1.03× [1.003–1.17] · win");
  const cap = benchmark.getByTestId("ssd-tuned-cap");
  await expect(cap).toContainText("cap 48");
  await expect(cap).toContainText("1.006× [0.98–1.03] · tie");
  const absent = page.getByTestId("group-row-one_shot_best");
  await expect(absent).toHaveAttribute("data-status", "not_run_for_this_graph");
  await expect(absent).toContainText(groups.targets["0.95"].groups.all.at_target.one_shot_best.reason);
  const capRow = benchmark.getByTestId("speedup-row-one_shot_chosen");
  await expect(capRow).toHaveAttribute("data-value", chosen.time.ratio[0].toFixed(4));
  for (const [name, status] of Object.entries<{status: string; reason: string}>(saved.meta.sections)) {
    const entry = benchmark.getByTestId(`recorded-section-${name}`);
    await expect(entry).toBeVisible();
    await expect(entry).toContainText(status.status);
    await expect(entry).toContainText(screenText(status.reason));
  }
  const check = page.getByTestId("disk-check");
  await expect(check.getByText(disk.what, {exact: true})).toBeVisible();
  await expect(check.getByText(disk.summary.text, {exact: true})).toBeVisible();
  await expect(check.getByRole("table")).toHaveCount(0);
  await expect(check.locator("svg")).toHaveCount(0);
  await page.getByTestId("mode-dist").click();
  await expect(capRow.getByTestId("note-one_shot_chosen")).toContainText(screenText(chosen.counted.reason));
  await page.getByTestId("mode-time").click();
  await expect(capRow).toHaveAttribute("data-value", chosen.time.ratio[0].toFixed(4));
});

test("Results: K1-c SSD replay uses the separate endpoint and ignores a late response after switching graphs", async ({page}) => {
  const {saved, replay, groups} = await ssdSources(page);
  const ramGroups = await (await page.request.get(`/data/groups/${SSD_RAM}.json`)).json();
  await page.emulateMedia({reducedMotion: "reduce"});
  expect(saved).not.toHaveProperty("queries");
  let release!: () => void;
  const delayed = new Promise<void>(resolve => {release = resolve;});
  let replaySettled!: () => void;
  const lateReplaySettled = new Promise<void>(resolve => {replaySettled = resolve;});
  let requests = 0;
  const url = `**/data/replays/${SSD}/${SSD_QUERY}.json`;
  await page.route(url, async r => {
    if (++requests === 1) {
      await delayed;
      await r.fulfill({json: replay}).catch(() => {}); // The previous selection may abort.
      replaySettled();
    } else {
      await r.fulfill({json: replay});
    }
  });
  await page.goto("/results");
  await chooseGraph(page, SSD);
  const groupComparison = page.getByTestId("group-ratios");
  await expect(groupComparison.getByTestId("storage-note")).toHaveText(groups.meta.note);
  const requested = page.waitForRequest(url);
  await pickMember(page, SSD_QUERY);
  await requested;
  await chooseGraph(page, SSD_RAM);
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", SSD_RAM);
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "time");
  release();
  await lateReplaySettled;
  await expect(page.getByTestId("storage-note")).toHaveCount(0);
  await expect(page.getByText(saved.meta.note, {exact: true})).toHaveCount(0);
  await expect(groupComparison.getByTestId("group-note")).toBeVisible();
  await expect(groupComparison.getByTestId("group-note")).toHaveText(screenText(ramGroups.meta.note));
  await expect(page.getByTestId("disk-check")).toHaveCount(0);
  await chooseGraph(page, SSD);
  await expect(page.getByTestId("group-count")).toContainText(String(groups.targets["0.95"].groups.all.count.toLocaleString("en-US")));
  await pickMember(page, SSD_QUERY);
  const card = page.getByTestId("query-card");
  await expect(card.getByTestId("storage-note")).toHaveText(replay.meta.note);
  await expect(card.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  const timing = card.getByTestId("whole-query-timing");
  await expect(timing).toContainText(replay.probe.path_reason);
  await expect(timing).toContainText(replay.meta.label);
  const total = replay.probe.targets["0.95"].budget_beam.total_us;
  await expect(card.getByTestId("legend-budget_beam")).toContainText(`${total.toLocaleString("en-US")} µs`);
  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.evaluate(() => window.scrollTo(0, 0));
    for (const scope of [card, page.getByTestId("group-ratios"), page.getByTestId("recorded-card"), page.getByTestId("disk-check")]) {
      await assertNoteWrap(scope, saved.meta.note);
    }
    const scroll = page.getByTestId("recorded-card").locator("[data-box=table-scroll]");
    expect(await scroll.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    expect(await overlaps(page)).toEqual([]);
    expect(await card.evaluate(el => el.getAnimations({subtree: true}).length)).toBe(0);
  }
  await page.getByTestId("mode-dist").click();
  await expect(card.getByTestId("legend-budget_beam")).toContainText(`${replay.rules["0.95"].budget_beam.dist.toLocaleString("en-US")} distances`);
  await expect(timing).toHaveCount(0);
  expect(requests).toBe(2);
});

test("Results: K1-c SSD edge targets preserve out of range, missing interval and the supplied tie", async ({page}) => {
  const data = await doc(page, SSD);
  const overview = await (await page.request.get("/api/overview")).json();
  const separate = overview.separate.find((item: {id: string}) => item.id === SSD);
  // K1.4 supplies the tie. The current Overview endpoint limits its rows to 0.95 and 0.97.
  separate.rows.push({target: 0.99, status: "recorded", sources: [],
    vs_rule: {rival: "one_shot", ratio: [0.97, 0.80, 1.16], verdict: "tie"}});
  await ssdSources(page);
  await page.route(`**/data/${SSD}.json`, r => r.fulfill({json: data}));
  await page.route("**/api/overview", r => r.fulfill({json: overview}));
  await page.goto("/results");
  await chooseGraph(page, SSD);
  const published = page.getByTestId("recorded-card");
  const row = published.getByTestId("speedup-row-budget_beam");
  await page.getByTestId("target-0.9").click();
  await expect(row).toContainText("Out of range");
  await expect(row).toHaveAttribute("data-value", "");
  await page.getByTestId("target-0.92").click();
  await expect(row).toContainText("1.02×");
  await expect(row).toContainText("no interval");
  await expect(row).toContainText("unknown");
  await page.getByTestId("target-0.99").click();
  await expect(published.getByTestId("ssd-best-rule")).toContainText("0.97× [0.80–1.16] · tie");
});

test("Overview: K1-c SSD stays separate with keyboard selection and fitted tables at presentation sizes", async ({page}) => {
  const overview = await (await page.request.get("/api/overview")).json();
  const ssd = overview.separate.find((item: {id: string}) => item.id === SSD);
  expect(overview.experiments).toHaveLength(4);
  expect(ssd.in_headline).toBe(false);
  await page.route("**/api/overview", route => route.fulfill({json: {...overview, experiments: [...overview.experiments, ssd]}}));
  await ssdSources(page);
  await page.emulateMedia({reducedMotion: "reduce"});
  await page.goto("/");
  const graph = page.getByRole("combobox", {name: "Dataset and graph"});
  const headline = page.getByTestId("headline");
  const separate = page.getByTestId(`overview-separate-${SSD}`);
  const row = separate.getByTestId(`separate-${SSD}-0.95`);
  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.evaluate(() => window.scrollTo(0, 0));
    await graph.press("Enter");
    await expect(page.getByRole("option")).toHaveCount(5);
    await page.keyboard.press("End");
    await expect(page.getByRole("option", {name: SSD_LABEL, exact: true})).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(graph).toBeFocused();
    await expect(graph).toHaveCSS("outline-style", "solid");
    await expect(graph).toHaveText(SSD_LABEL);
    await expect(row).toHaveAttribute("data-selected", "true");
    await expect(separate).toContainText(overview.separate_note);
    await assertNoteWrap(separate, ssd.note);
    await expect(row).toContainText("1.28×");
    await expect(row).toContainText("1.003–1.17");
    await expect(row).toContainText("win");
    await expect(headline).not.toContainText(SSD_LABEL);
    await expect(headline.locator("tbody tr")).toHaveCount(overview.experiments.flatMap((e: {rows: unknown[]}) => e.rows).length);
    expect(await page.locator("[data-box=table-scroll]").evaluateAll(els => els.every(el => el.scrollWidth <= el.clientWidth + 1))).toBe(true);
    expect(await overlaps(page)).toEqual([]);
    await chooseGraph(page, SSD_RAM);
    await expect(row).toHaveAttribute("data-selected", "false");
    await expect(separate.getByTestId("storage-note")).toBeVisible();
  }
  await page.getByTestId("nav-load-test").click();
  const load = page.getByTestId("page-load-test");
  await expect(load.getByRole("group", {name: "Dataset"}).getByRole("radio")).toHaveCount(2);
  await expect(load.getByRole("option", {name: SSD_LABEL})).toHaveCount(0);
});

test("Live search: K1-c SSD uses the active cache check, whole-query timings and untimed walk", async ({page}) => {
  const {saved, groups, live} = await ssdSources(page);
  const experiments = [SSD_RAM, SSD].map(id => ({id, label: id === SSD ? SSD_LABEL : "MS MARCO 1M · Vamana"}));
  const storage = groups.meta.storage; // A distinct probe for the simulated active load.
  const cache = storage.cache_probe;
  const failure = "RuntimeError: SSD re-reads came back at page-cache speed";
  let loaded = SSD_RAM;
  let error: string | null = null;
  let ssdLoads = 0;
  await page.route("**/api/experiments", r => r.fulfill({json: {
    loaded: error ? null : loaded, error, experiments,
    // Preserve stale info on failure to check that the UI relies on the active load state.
    info: {experiment: loaded, k: 10, half_b_indices: [SSD_QUERY], capabilities: {
      walk: true, custom_text: {status: "available"},
      ...(loaded === SSD ? {storage} : {}),
    }},
  }}));
  await page.route("**/api/load", r => {
    loaded = r.request().postDataJSON().experiment;
    error = loaded === SSD && ++ssdLoads === 2 ? failure : null;
    return r.fulfill({status: 202, json: {}});
  });
  await page.route(`**/data/curated/${SSD}.json`, r => r.fulfill({status: 404, json: {}}));
  await page.route("**/api/query?**", r => {
    const params = new URL(r.request().url()).searchParams;
    expect([params.get("exp"), params.get("target"), params.get("query")]).toEqual([SSD, "0.95", String(SSD_QUERY)]);
    return r.fulfill({json: live});
  });
  const customText = `${live.query_text.text} symptoms`;
  await page.route("**/api/search", r => {
    expect(r.request().postDataJSON()).toEqual({experiment: SSD, target: "0.95", text: customText});
    return r.fulfill({json: {...live, query_text: {...live.query_text, text: customText},
      identity: {experiment: SSD, target: 0.95, kind: "custom",
        text_sha256: createHash("sha256").update(customText).digest("hex")}}});
  });
  await page.route("**/api/walk?**", r => {
    const params = new URL(r.request().url()).searchParams;
    const methods = ["budget_beam", "fixed_matched"];
    expect([params.get("exp"), params.get("target"), params.get("query"), params.get("methods")])
      .toEqual([SSD, "0.95", String(SSD_QUERY), methods.join(",")]);
    return r.fulfill({json: {
      schema: "bb.walk/1", experiment: SSD, target: 0.95, identity: live.identity, k: 10,
      storage_note: live.storage_note, methods_requested: methods, projection: {label: "Shared test projection"},
      nodes: [{id: 1, x: 1, y: 1}], query: {x: 0, y: 0},
      methods: Object.fromEntries(methods.map(method => [method, {
        method, status: "run", start: {entry: 1, dist: 0, hits: 0}, topk: {hits: 0, list: []},
        expansions: [{step: 1, node: 1, discovered_by: null, dist_so_far: 1, hits_so_far: 0}],
      }])),
    }});
  });

  await page.emulateMedia({reducedMotion: "reduce"});
  await page.goto("/live");
  await chooseGraph(page, SSD);
  const cacheCheck = page.getByTestId("ssd-cache-check");
  await expect(cacheCheck).toContainText("cache bypassed");
  await expect(cacheCheck).toContainText(`median read ${cache.read_ms_p50.toFixed(4)} ms`);
  await expect(cacheCheck).toContainText(`mean read ${cache.read_ms_mean.toFixed(4)} ms`);
  await expect(cacheCheck).toContainText(`median re-read ${cache.repeat_ms_p50.toFixed(4)} ms`);
  await expect(cacheCheck).not.toContainText(saved.meta.storage.cache_probe.read_ms_p50.toFixed(4));
  await page.getByLabel("Sample", {exact: true}).selectOption(String(SSD_QUERY));
  await page.getByTestId("query-go").click();
  await liveOk(page);
  const table = page.getByTestId("table-card");
  const path = page.getByTestId("path-card");
  const walk = page.getByTestId("search-walk");
  const ranked = page.getByTestId("ranked-results");
  await expect(path.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  await expect(path.getByTestId("whole-query-timing")).toContainText(live.probe.path_reason);
  await expect(path.getByTestId("whole-query-timing")).toContainText(live.probe.note);
  await expect(path.getByTestId("legend-budget_beam")).toContainText(`${live.probe.methods.budget_beam.total_us.toLocaleString("en-US")} µs`);
  await expect(table).toContainText(live.timing_note);
  await expect(walk.getByTestId("storage-note")).toHaveText(live.storage_note);
  await walk.getByRole("button", {name: "Search walk"}).press("Enter");
  await expect(walk).toContainText("Untimed search walk in RAM.");
  await expect(walk.locator("canvas")).toHaveCount(2);
  await page.getByLabel(/Expansion step/).press("Home");
  await expect(page.getByLabel("Expansion step 0 of 1")).toBeFocused();

  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.evaluate(() => window.scrollTo(0, 0));
    for (const card of [path, table, walk, ranked]) await assertNoteWrap(card, live.storage_note);
    const scroll = table.locator("[data-box=table-scroll]");
    expect(await scroll.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    expect(await overlaps(page)).toEqual([]);
    expect(await walk.evaluate(el => el.getAnimations({subtree: true}).length)).toBe(0);
  }
  await page.getByTestId("query-index").fill(customText);
  await page.getByTestId("query-go").click();
  await liveOk(page);
  await expect(page.getByTestId("query-line")).toContainText("Custom query");
  await expect(path.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");

  await chooseGraph(page, SSD_RAM);
  await ready(page, "/live");
  await expect(cacheCheck).toHaveCount(0);
  await expect(page.getByTestId("storage-note")).toHaveCount(0);
  await expect(path).toHaveCount(0);
  await chooseGraph(page, SSD);
  await expect(page.getByTestId("error")).toContainText(failure);
  await expect(cacheCheck).toHaveCount(0);
  await expect(path).toHaveCount(0);
  expect(ssdLoads).toBe(2);
});
