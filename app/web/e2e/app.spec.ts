// End-to-end checks of the app against the real exports, the committed records and the
// live server, which holds one experiment at a time: a test that needs the live search
// waits for its experiment to load.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const SHOTS = join(process.env.BUDGET_BEAM_DATA ?? "data", "app", "shots");
const LOAD = 240_000;  // loading an MS MARCO live engine takes 15 to 25 s, GIST1M about a minute
const SIZES = [{ width: 1280, height: 720 }, { width: 1440, height: 900 }, { width: 1920, height: 1080 }];
const PAGES: [string, string][] = [["/", "page-overview"], ["/results", "page-results"], ["/live", "page-live"],
  ["/load-test", "page-load-test"], ["/lab", "page-lab"]];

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

test("navigation: every page from the drawer, the rail, and the drawer over the page on narrow windows", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("page-overview")).toBeVisible();
  for (const [path, id] of PAGES) {
    const nav = `nav-${path === "/" ? "overview" : path.slice(1)}`;
    await page.getByTestId(nav).click();
    await expect(page.getByTestId(id)).toBeVisible();
    await expect(page).toHaveURL(new RegExp(`${path === "/" ? "/$" : path}$`));
    await expect(page.getByTestId(nav)).toHaveAttribute("aria-current", "page");
  }
  await expect(page.getByTestId("page-lab")).toContainText("Coming soon");
  await page.goBack();
  await expect(page.getByTestId("page-load-test")).toContainText("Coming soon");
  // closed: an icon rail, labels gone; open again
  const nav = page.getByTestId("nav");
  await expect(nav).toHaveAttribute("data-open", "1");
  await page.getByTestId("nav-toggle").click();
  await expect(nav).toHaveAttribute("data-open", "0");
  await expect.poll(async () => (await nav.boundingBox())!.width).toBeLessThan(80);
  await expect(page.getByTestId("nav-results")).not.toContainText("Results");
  await page.getByTestId("nav-results").click();
  await expect(page.getByTestId("page-results")).toBeVisible();
  await page.getByTestId("nav-toggle").click();
  await expect(nav).toHaveAttribute("data-open", "1");
  // narrow: the open drawer lies over the page, and the page keeps the rail's width
  await page.setViewportSize({ width: 1000, height: 720 });
  await expect(nav).toHaveAttribute("data-overlay", "1");
  await expect.poll(async () => (await page.getByTestId("topbar").boundingBox())!.x).toBeLessThan(80);
  await page.getByTestId("nav-scrim").click({ position: { x: 900, y: 400 } });
  await expect(nav).toHaveAttribute("data-open", "0");
  // a client route loads directly
  await page.goto("/live");
  await expect(page.getByTestId("page-live")).toBeVisible();
});

for (const size of SIZES) {
  test(`every page at ${size.width} x ${size.height}: no overlapping boxes, drawer open and closed`, async ({ page }) => {
    await page.setViewportSize(size);
    for (const [path, id] of PAGES) {
      await page.goto(path);
      await expect(page.getByTestId(id)).toBeVisible();
      await ready(page, path);
      expect(await overlaps(page), `${path} at ${size.width}, drawer open`).toEqual([]);
    }
    await page.getByTestId("nav-toggle").click();
    for (const [path, id] of PAGES) {
      await page.goto(path);
      await expect(page.getByTestId(id)).toBeVisible();
      await ready(page, path);
      expect(await overlaps(page), `${path} at ${size.width}, drawer closed`).toEqual([]);
    }
    await page.getByTestId("nav-toggle").click();
  });
}

test("Results: the Time | Distances switch flips the recorded chart; the query view stays counted", async ({ page }) => {
  await page.goto("/results");
  const d = await doc(page, "msmarco1m");
  const bb = d.targets["0.95"].recorded.rows.find((r: { method: string }) => r.method === "budget_beam");
  const row = page.getByTestId("speedup-row-budget_beam");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(row).toHaveAttribute("data-value", bb.time.ratio[0].toFixed(4));
  await expect(page.getByTestId("note-oracle")).toContainText("distances only");
  await page.getByTestId("mode-dist").click();
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "dist");
  await expect(row).toHaveAttribute("data-value", bb.dist.ratio[0].toFixed(4));
  const typical = d.queries.find((q: { test_index: number }) => q.test_index === d.targets["0.95"].picks.typical.test_index);
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(typical.rules["0.95"].budget_beam.dist.toLocaleString("en-US"));
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  await page.keyboard.press("m");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");  // fixed results: always counted
  await expect(page.getByTestId("footer")).toContainText("Nothing here is measured live");
});

test("Results: picks and keys, All overlays them, losses drawn as losses, markers toggle", async ({ page }) => {
  await page.goto("/results");
  const d = await doc(page, "msmarco1m");
  const picks = d.targets["0.95"].picks;
  const results = page.getByTestId("page-results");
  await expect(results).toHaveAttribute("data-sel", "typical");
  for (const [key, name] of [["t", "typical"], ["h", "hard"], ["l", "loss"], ["e", "easy"]]) {
    await page.keyboard.press(key);
    await expect(results).toHaveAttribute("data-sel", name);
    await expect(results).toHaveAttribute("data-query", String(picks[name].test_index));
    await expect(page.getByTestId("decision-strip")).toBeVisible();
  }
  await page.keyboard.press("l");
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-band", "loss");
  await expect(page.getByTestId("band-note")).toContainText("Loss");
  await expect(page.getByTestId("loss-budget_beam")).toBeVisible();
  await page.getByTestId("pick-random").click();
  await expect(results).toHaveAttribute("data-query", String(d.meta.random.test_indices[0]));
  await page.getByTestId("pick-all").click();
  const n = ["typical", "hard", "loss", "easy"].filter((p) => picks[p]).length;
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-lines", String(n));
  await expect(page.getByTestId("decision-strip")).toHaveCount(0);
  await page.keyboard.press("t");
  const chart = page.getByTestId("path-chart");
  await expect(chart).toHaveAttribute("data-markers", /budget_beam/);
  await expect(chart).not.toHaveAttribute("data-markers", /patience/);
  await page.getByTestId("legend-patience").click();
  await expect(chart).toHaveAttribute("data-markers", /patience/);
  await page.getByTestId("legend-budget_beam").click();
  await expect(chart).not.toHaveAttribute("data-markers", /budget_beam/);
});

test("Results: GIST1M at 0.98 keeps out-of-range rows; NSG has no authors' block", async ({ page }) => {
  await page.goto("/results");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-gist1m").click();
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", "gist1m");
  await page.getByTestId("target-0.98").click();
  const rows = (await doc(page, "gist1m")).targets["0.98"].recorded.rows;
  await expect(page.locator("[data-testid^=speedup-row-]")).toHaveCount(rows.length);
  await expect(page.getByTestId("speedup-row-one_shot_cap256")).toHaveAttribute("data-note", /out of range/);
  await expect(page.getByTestId("row-budget_beam")).toHaveAttribute("data-out", "1");
  await expect(page.getByTestId("author-row-darth_ef1024")).toContainText("refused");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_nsg").click();
  await expect(page.getByTestId("authors")).toHaveAttribute("data-present", "0");
  await expect(page.getByTestId("authors-none")).toContainText("Not run on this graph");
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

test("Live search: picks, any half-B query by index, others refused, target keeps the query", async ({ page }) => {
  await page.goto("/live");
  await liveOk(page);
  const d = await doc(page, "msmarco1m");
  const live = page.getByTestId("page-live");
  await page.keyboard.press("h");
  await expect(live).toHaveAttribute("data-query", String(d.targets["0.95"].picks.hard.test_index));
  await liveOk(page);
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

test("screenshots of every page at 1440 x 900", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const [path, id] of PAGES) {
    await page.goto(path);
    await expect(page.getByTestId(id)).toBeVisible();
    await ready(page, path);
    const name = path === "/" ? "overview" : path.slice(1);
    await page.screenshot({ path: join(SHOTS, `${name}.png`) });
    if (path === "/results" || path === "/live") await page.screenshot({ path: join(SHOTS, `${name}_full.png`), fullPage: true });
  }
});
