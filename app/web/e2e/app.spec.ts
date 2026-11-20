import { fileURLToPath } from "node:url";

// End-to-end checks of the app against the real exports, the committed records and the
// live server, which holds one experiment at a time: a test that needs the live search
// waits for its experiment to load.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const SHOTS = process.env.APP_SHOTS_DIR ?? join(process.env.BUDGET_BEAM_DATA ?? "data", "app", "shots");
const LOAD = 240_000;  // loading an MS MARCO live engine takes 15 to 25 s, GIST1M about a minute
const SIZES = [{ width: 1280, height: 720 }, { width: 1440, height: 900 }, { width: 1920, height: 1080 }];
const PAGES = [
  ["/", "page-overview", "Overview"],
  ["/results", "page-results", "Results"],
  ["/live", "page-live", "Live search"],
  ["/load-test", "page-load-test", "Load test"],
  ["/lab", "page-lab", "Lab"],
] as const;

test.describe.configure({ timeout: 420_000 });

async function doc(page: Page, exp: string) {
  return (await page.request.get(`/data/${exp}.json`)).json();
}

async function ready(page: Page, path: string) {
  if (path === "/") await expect(page.getByTestId("headline")).toBeVisible({ timeout: 30_000 });
  if (path === "/results") await expect(page.getByTestId("speedup")).toBeVisible({ timeout: 30_000 });
  if (path === "/live") await liveOk(page);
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
  await expect(page.getByTestId("page-load-test")).toContainText("Coming soon");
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
  await expect(page.getByTestId("group-count")).toHaveText("500 held-out queries");
  const original = await doc(page, "msmarco1m");
  const source = original.targets["0.95"].recorded.rows
    .find((row: { method: string }) => row.method === "budget_beam").sources
    .find((s: { kind: string }) => s.kind === "pareto");
  await expect(page.getByTestId("recorded-card")).toContainText(`${source.n_queries.toLocaleString("en-US")} held-out queries`);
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
  await expect(count).toHaveText(`${d.meta.n.toLocaleString("en-US")} held-out queries`);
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
    await expect(page.getByTestId("group-means").locator(".plot svg")).toBeVisible();
    await expect(page.getByTestId("group-ratios").locator("svg")).toBeVisible();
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
  await expect(page.getByTestId("group-ratios")).toContainText(/calibrated range/i);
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
  await liveOk(page);
  const chart = page.getByTestId("path-chart");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-mode", "time");
  await expect(chart).toHaveAttribute("data-axis", "time");
  await expect(chart).toContainText("live, this laptop");
  await expect(page.getByTestId("path-card")).toContainText("instrumented pass");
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

test("Live search: Hard ranked lists, any half-B query by index, others refused, target keeps the query", async ({ page }) => {
  await page.goto("/live");
  await liveOk(page);
  const d = await doc(page, "msmarco1m");
  const live = page.getByTestId("page-live");
  await page.getByLabel("Difficulty").selectOption("hard");
  await expect(live).toHaveAttribute("data-query", String(d.targets["0.95"].picks.hard.test_index));
  await liveOk(page);
  const ranked = page.getByTestId("ranked-results");
  await expect(ranked).toContainText("define seasickness");
  await expect(ranked).toContainText("10 of 10 tie-aware hits");
  await expect(ranked.getByRole("row").nth(1)).toContainText("480322");
  await ranked.getByLabel("Method").selectOption("fixed_matched");
  await expect(ranked).toContainText("5 of 10 tie-aware hits");
  await ranked.getByText("Exact nearest by vector").click();
  await expect(ranked.locator("details")).toContainText("480322");
  await page.getByLabel("Sample", {exact: true}).selectOption("1624");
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
  await page.getByTestId("query-go").click();
  await expect(page.getByTestId("notice")).toContainText("not a half-B");
  await expect(live).toHaveAttribute("data-query", String(other));
  await page.getByTestId("target-0.97").click();
  await expect(live).toHaveAttribute("data-target", "0.97");
  await expect(live).toHaveAttribute("data-query", String(other));
  await liveOk(page);
});

test("Live search: a graph switch shows the loading state, then answers", async ({ page }) => {
  await page.goto("/live");
  await liveOk(page);
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_nsg").click();
  await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", /loading|idle/);
  await expect(page.getByTestId("loading")).toBeVisible();
  await liveOk(page);
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m").click();
  await liveOk(page);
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
    const leftChart = page.getByTestId("group-means");
    const rightChart = page.getByTestId("group-ratios");
    await expect(leftChart.locator(".plot svg")).toBeVisible();
    await expect(rightChart.locator("svg")).toBeVisible();
    await rightChart.locator("summary").click();
    await expect(rightChart.getByRole("row", {name: /Budget Beam/})).toContainText(expected.vs_fixed_matched.budget_beam.estimate.toFixed(3));
    await rightChart.locator("summary").click();
    await page.evaluate(() => document.fonts.ready);
    const left = (await leftChart.boundingBox())!;
    const right = (await rightChart.boundingBox())!;
    expect(left.x + left.width).toBeLessThan(right.x);
    expect(left.y).toBe(right.y);
    await page.screenshot({ path: join(SHOTS, group === "all" ? "results.png" : "results_hard.png") });
    if (group === "all") await page.screenshot({ path: join(SHOTS, "results_full.png"), fullPage: true });
  }
  await page.setViewportSize({ width: 1000, height: 720 });
  const left = (await page.getByTestId("group-means").boundingBox())!;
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
  await liveOk(page);
  const words = "what is the capital of wisconsin";
  await page.getByTestId("query-index").fill(words);
  await page.getByTestId("query-go").click();
  const results = page.getByTestId("ranked-results");
  await expect(results).toContainText("Madison", {timeout: LOAD});
  await expect(page.getByTestId("query-line")).toContainText("outside the benchmark");
  const fixture = new URL("../../../demo/fixtures/live_msmarco1m_0.95_custom.json", import.meta.url);
  await page.route("**/api/search", route => route.fulfill({path: fileURLToPath(fixture), contentType: "application/json"}));
  await page.getByTestId("query-index").fill("a different question");
  await page.getByTestId("query-go").click();
  await expect(page.getByTestId("error")).toContainText("different query or target");
  await expect(results).toHaveCount(0);
});
