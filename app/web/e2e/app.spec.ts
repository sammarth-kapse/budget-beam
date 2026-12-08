import { fileURLToPath } from "node:url";

// End-to-end checks of the app against the real exports, the committed records and the
// live server, which holds one experiment at a time: a test that needs the live search
// waits for its experiment to load.
import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { screenText } from "../src/lib/wording";
import { BEAM, LOGOS, LOGO_NAME, beamD, partMarkup } from "../src/lib/logo";
import { GUARD_ABOVE, GUARD_BELOW, agrees, pathClock } from "../src/lib/guard";
import { LIVE_FIRST_SAMPLE, PAGE_DEFAULTS, TARGET_KEYS } from "../src/lib/data";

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

/** Live path markers (UI-3c): every method drawn, exactly these, and no disagreement line. */
async function expectMarkers(page: Page, markers: string | RegExp) {
  await expect(page.getByTestId("path-chart")).toHaveAttribute("data-markers", markers);
  await expect(page.getByTestId("path-disagree")).toHaveCount(0);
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

/** Check rendered text fragments, including wrapped lines, throughout the card. */
async function expectNoTextOverlap(locator: Locator) {
  const collisions = await locator.evaluate(async root => {
    await document.fonts.ready;
    await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    type Box = { left: number; right: number; top: number; bottom: number };
    const unclipped = { left: -Infinity, right: Infinity, top: -Infinity, bottom: Infinity };
    const clipping = new Map<Element, Box | null>();
    const styles = new Map<Element, CSSStyleDeclaration>();
    const styleOf = (el: Element) => {
      if (!styles.has(el)) styles.set(el, getComputedStyle(el));
      return styles.get(el)!;
    };
    const clipOf = (el: Element): Box | null => {
      if (clipping.has(el)) return clipping.get(el)!;
      const style = styleOf(el);
      let box = el.parentElement && el !== root ? clipOf(el.parentElement) : unclipped;
      if (style.display === "none" || style.opacity === "0" || style.contentVisibility === "hidden") box = null;
      // Ignore the viewport but respect clipping inside the card.
      if (box && el instanceof HTMLElement && (style.overflowX !== "visible" || style.overflowY !== "visible")) {
        const rect = el.getBoundingClientRect();
        const left = rect.left + el.clientLeft, top = rect.top + el.clientTop;
        box = {
          left: style.overflowX === "visible" ? box.left : Math.max(box.left, left),
          right: style.overflowX === "visible" ? box.right : Math.min(box.right, left + el.clientWidth),
          top: style.overflowY === "visible" ? box.top : Math.max(box.top, top),
          bottom: style.overflowY === "visible" ? box.bottom : Math.min(box.bottom, top + el.clientHeight),
        };
      }
      clipping.set(el, box);
      return box;
    };
    const boxes: (Box & { text: string; node: Node })[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const el = node.parentElement!;
      const text = (node.textContent ?? "").trim();
      if (!text || el.closest("script, style, title, desc, defs, template") || styleOf(el).visibility !== "visible") continue;
      const closed = el.closest("details:not([open])");
      if (closed && !closed.querySelector(":scope > summary")?.contains(el)) continue;
      const clip = clipOf(el);
      if (!clip) continue;
      range.selectNodeContents(node);
      const rects = [...range.getClientRects()];
      // Plain SVG text and individual tspans have their own rendered box.
      if (el instanceof SVGTextContentElement && (!el.childElementCount || !rects.length)) {
        rects.splice(0, rects.length, el.getBoundingClientRect());
      }
      for (const rect of rects) {
        const left = Math.max(rect.left, clip.left), right = Math.min(rect.right, clip.right);
        const top = Math.max(rect.top, clip.top), bottom = Math.min(rect.bottom, clip.bottom);
        if (right - left > 1 && bottom - top > 1) boxes.push({left, right, top, bottom, text, node});
      }
    }
    const failures: string[] = [];
    boxes.sort((a, b) => a.left - b.left);
    for (let i = 0; i < boxes.length; i++) {
      const a = boxes[i];
      for (let j = i + 1; j < boxes.length && boxes[j].left < a.right - 1; j++) {
        const b = boxes[j];
        const width = Math.min(a.right, b.right) - b.left;
        const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (a.node !== b.node && width > 1 && height > 1)
          failures.push(`"${a.text}" overlaps "${b.text}" by ${width.toFixed(1)} × ${height.toFixed(1)} px`);
      }
    }
    return failures;
  });
  expect(collisions, collisions.join("\n")).toEqual([]);
}

/** How many times `text` occurs in the page's visible text. */
async function occurrences(page: Page, text: string): Promise<number> {
  return page.evaluate(t => document.body.innerText.split(t).length - 1, text);
}

const GRAPH_ORDER = ["MS MARCO 1M · HNSW", "MS MARCO 1M · NSG", "MS MARCO 1M · Vamana", "GIST1M · HNSW", "MS MARCO 1M · Vamana · SSD, real reads"];

async function expectDrawer(page: Page, open: boolean) {
  await expect(page.getByTestId("nav-toggle")).toHaveAttribute("aria-expanded", String(open));
  await expect(page.getByTestId("nav")).toHaveCSS("width", open ? "232px" : "64px");
}

test("navigation: the logo toggles the rail and desktop routes preserve its state", async ({ page }) => {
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
        await expect(page.getByTestId("method-chart").locator("svg")).toBeVisible();
        await expect(page.getByTestId("query-card")).toHaveCount(0);
        await expect(page.getByTestId("path-chart")).toHaveCount(0);
      }
      if (path === "/") await expect(page.getByTestId("graph-curves").locator("svg")).toBeVisible();
      await expectDrawer(page, false);
      expect(await overlaps(page), `${path} at ${size.width}, drawer closed`).toEqual([]);
      await page.getByTestId("nav-toggle").click();
      await expectDrawer(page, true);
      expect(await overlaps(page), `${path} at ${size.width}, drawer open`).toEqual([]);
      expect(await page.locator("[data-box=table-scroll]").evaluateAll(els => els.every(el => el.scrollWidth <= el.clientWidth + 1)),
        `${path} at ${size.width}: a table scrolls sideways`).toBe(true);
      await page.getByTestId("nav-toggle").click();
    }
  });
}

test("Results: the switch moves the comparison and the methods chart's measure, never its targets", async ({ page }) => {
  await gotoResults(page);
  const d = await doc(page, "msmarco1m");
  const bb = d.targets["0.95"].recorded.rows.find((r: { method: string }) => r.method === "budget_beam");
  const row = page.getByTestId("speedup-row-budget_beam");
  const curve = page.getByTestId("method-chart");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await expect(row).toHaveAttribute("data-value", bb.time.ratio[0].toFixed(4));
  await expect(page.getByTestId("note-oracle")).toHaveText("Distances only");
  const selectedMark = 'line[aria-label="selected recall target"]';
  const selectedLine = curve.locator(selectedMark);
  const expectLineAt = async (target: string) => {
    await expect(selectedLine).toHaveCount(1);
    await expect.poll(() => curve.evaluate((chart, {selectedMark, target}) => {
      const line = chart.querySelector(selectedMark);
      const ticks = chart.querySelectorAll('[aria-label="x-axis tick label"] text');
      const tick = [...ticks].find(t => t.textContent === target);
      if (!line || !tick) return Infinity;
      const {left, right} = tick.getBoundingClientRect();
      return Math.abs(line.getBoundingClientRect().left - (left + right) / 2);
    }, {selectedMark, target})).toBeLessThan(2);
  };
  await expectLineAt("0.95");
  const initialX = await selectedLine.getAttribute("x1");
  const points = await curve.getAttribute("data-points");
  expect(points).toMatch(/^budget_beam@0\.90=/);
  await page.getByTestId("mode-dist").click();
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "dist");
  await expect(row).toHaveAttribute("data-value", bb.dist.ratio[0].toFixed(4));
  await expect.poll(() => curve.getAttribute("data-points")).toContain(`budget_beam@0.95=${bb.dist.ratio[0].toFixed(4)}`);
  await expectLineAt("0.95");
  await page.keyboard.press("m");
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
  await page.keyboard.press("4");
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-target", "0.97");
  await expect(curve).toHaveAttribute("data-points", points!);
  await expectLineAt("0.97");
  await expect(selectedLine).not.toHaveAttribute("x1", initialX!);
  await expect(page.getByTestId("speedup").getByText("Above 1× means faster than the fastest plain search · log scale")).toBeVisible();
});

test("Results: an export with a smaller saved population keeps the published population", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await page.route("**/data/msmarco1m.json", async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    data.meta.n = 500; // Older sampled replay export with a separate full-benchmark record.
    delete data.meta.probe;
    for (const q of data.queries) delete q.probe;
    await route.fulfill({ json: data });
  });
  await gotoResults(page);
  await expect(page.getByTestId("group-count")).toHaveText("500 test queries");
  const original = await doc(page, "msmarco1m");
  const source = original.targets["0.95"].recorded.rows
    .find((row: { method: string }) => row.method === "budget_beam").sources
    .find((s: { kind: string }) => s.kind === "pareto");
  await expect(page.getByTestId("recorded-card").locator("header p")).toHaveText(
    `at exactly 0.95 mean recall · all ${source.n_queries.toLocaleString("en-US")} test queries`);
  await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", "time");
});

test("Results: without a groups file, counts and population means keep their scopes", async ({ page }) => {
  await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {error: "no groups file"}}));
  await gotoResults(page);
  const d = await doc(page, "msmarco1m");
  const t = d.targets["0.95"];
  const results = page.getByTestId("page-results");
  const count = page.getByTestId("group-count");
  const benchmark = page.getByTestId("recorded-card");
  await expect(results).toHaveAttribute("data-group", "all");
  await expect(count).toHaveText(`${d.meta.n.toLocaleString("en-US")} test queries`);
  await expect(benchmark).toContainText("Published whole-benchmark comparison");
  await expect(page.getByTestId("query-card")).toHaveCount(0);
  await expect(page.getByTestId("group-mean-budget_beam")).toBeHidden();
  await page.getByText("Whole-population averages", { exact: true }).click();
  for (const name of ["budget_beam", "fixed_matched"]) {
    const row = page.getByTestId(`group-mean-${name}`);
    await expect(row).toContainText(t.aggregates[name].recall_mean.toFixed(4));
    await expect(row).toContainText(t.aggregates[name].dist_mean.toLocaleString("en-US", { maximumFractionDigits: 1 }));
  }
  for (const [key, name, label] of [["h", "hard", "Hard"], ["l", "loss", "More work or lower recall"], ["e", "easy", "Easy"], ["t", "typical", "Typical savings"]]) {
    await page.keyboard.press(key);
    await expect(results).toHaveAttribute("data-group", name);
    if (["hard", "loss"].includes(name)) {
      await expect(count).toHaveText(`${t.picks[name].pool} of ${d.meta.n.toLocaleString("en-US")} queries`);
    } else {
      await expect(page.getByLabel("Query group results").getByRole("heading", { name: label, exact: true })).toBeVisible();
      await expect(count).toHaveCount(0);
    }
    await expect(page.getByTestId("group-mean-budget_beam")).toHaveCount(0);
    await expect(benchmark).toContainText("Group measurements unavailable. no groups file");
    await expect(page.getByTestId("speedup")).toHaveCount(0);
  }
  await page.keyboard.press("a");
  await expect(page.getByTestId("speedup")).toBeVisible();
});

test("Results: Hard follows the selected graph and target, including an unavailable comparison", async ({ page }) => {
  await gotoResults(page);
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
    const card = page.getByTestId("recorded-card");
    await expect(card.locator("header h2")).toHaveText(`Hard · ${p.pool.toLocaleString("en-US")} test queries`);
    await expect(card.getByTestId("group-row-budget_beam").locator(".plot svg")).toBeVisible();
  }
  await page.getByTestId("target-0.98").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText(/calibrated range/i);
  await expect(page.getByTestId("recorded-card")).toContainText("0.98 mean recall");
  await expect(page.getByTestId("recorded-card")).toContainText(/Unavailable\. .*calibrated range/i);
});

test("Results: legacy pools, missing count and empty pool", async ({ page }) => {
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
  await gotoResults(page);
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-count")).toContainText("17 of ");
  await page.getByTestId("group-loss").click();
  await expect(page.getByTestId("group-count")).toContainText("0 of ");
  await expect(page.getByTestId("group-availability")).toContainText("No queries in this group.");
  await page.getByTestId("target-0.97").click();
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText("doesn't include a group count");
  await page.getByTestId("group-loss").click();
  await expect(page.getByTestId("group-count")).toContainText("19 of ");
  await page.getByTestId("target-0.9").click();
  await expect(page.getByTestId("group-count")).toHaveCount(0);
  await expect(page.getByTestId("group-availability")).toContainText("No fixed-ef list size matched");
  await page.getByTestId("target-0.92").click();
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-availability")).toContainText("No queries in this group.");
  await expect(page.getByTestId("query-card")).toHaveCount(0);
});

test("Results: GIST1M at 0.98 keeps out-of-range rows; NSG has no authors' block", async ({ page }) => {
  await gotoResults(page);
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-gist1m").click();
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", "gist1m");
  await page.getByTestId("target-0.98").click();
  const rows = (await doc(page, "gist1m")).targets["0.98"].recorded.rows;
  await expect(page.locator("[data-testid^=speedup-row-]")).toHaveCount(rows.length);
  await expect(page.getByTestId("speedup-row-one_shot_cap256")).toContainText(/out of range/i);
  await page.getByTestId("group-easy").click();
  await expect(page.getByTestId("group-ratios").getByRole("heading", {name: "Out of range", exact: true})).toBeVisible();
  await page.getByTestId("group-all").click();
  await expect(page.getByTestId("author-row-darth_ef1024")).toContainText(/refused/i);
  for (const exp of ["msmarco1m_nsg", "msmarco1m_vamana"]) {
    await page.getByTestId("graph").click();
    await page.getByTestId(`graph-${exp}`).click();
    await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    await expect(page.getByTestId("speedup")).toBeVisible();
    await expect(page.getByTestId("authors")).toHaveCount(0);
  }
});

test("Results: methods across recall targets copy each method's recorded row at every target", async ({page}) => {
  await gotoResults(page);
  const d = await doc(page, "msmarco1m");
  const card = page.getByTestId("methods-across-targets");
  const curves = card.getByTestId("method-curves");
  const chart = card.getByTestId("method-chart");
  await expect(card.locator("header h2")).toHaveText("Methods across recall targets");
  await expect(card).toHaveCount(1);
  await expect(page.getByRole("heading", {name: /^How the saving/})).toHaveCount(0);
  // One divider separates the comparison and methods cards.
  const order = await page.getByTestId("page-results").evaluate(el => [...el.querySelectorAll('[data-testid="recorded-card"], [role="separator"], [data-testid="methods-across-targets"]')]
    .map(n => n.getAttribute("data-testid") ?? n.getAttribute("role")));
  expect(order).toEqual(["recorded-card", "separator", "methods-across-targets"]);
  // Defaults: Budget Beam (always), one-shot best tuned variant and the fixed-ef 1× line.
  await expect(chart).toHaveAttribute("data-shown", "budget_beam,one_shot_best");
  await expect(chart).toHaveAttribute("data-fixed-line", "1");
  const fixedLabel = () => chart.locator("svg text").evaluateAll(t => t.filter(x => /^Fixed ef \(plain\s*search\) · 1×$/.test(x.textContent ?? "")).length);
  expect(await fixedLabel()).toBe(1);
  await expect(card.getByTestId("pick-budget_beam")).toBeDisabled();
  await expect(card.getByTestId("pick-budget_beam")).toHaveAttribute("aria-pressed", "true");
  await expect(card.getByTestId("pick-one_shot_best")).toContainText("tuned");
  await expect(card.getByTestId("method-curves-note")).toHaveCount(0);
  type Row = {method: string; status: string; time: {ratio: (number | null)[]; in_range: boolean} | null; dist: {ratio: (number | null)[]; in_range: boolean} | null};
  const rowOf = (t: string, m: string) => (d.targets[t].recorded.rows as Row[]).find(r => r.method === m);
  const expected = (methods: string[], mode: "time" | "dist") => methods.flatMap(m => Object.keys(d.targets).flatMap(t => {
    const x = rowOf(t, m)?.[mode];
    return x && x.in_range && x.ratio ? [`${m}@${Number(t).toFixed(2)}=${x.ratio[0]!.toFixed(4)}${x.ratio[1] === null ? ":hollow" : ""}`] : [];
  }));
  expect((await chart.getAttribute("data-points"))!.split(",")).toEqual(expected(["budget_beam", "one_shot_best"], "time"));
  // One-shot best on MS MARCO HNSW: rows at 0.90 to 0.95; 0.97 not timed (at32 grid); 0.98 and
  // 0.99 not timed either (its rule there is counted only; T2b timed 0.90 to 0.97).
  await expect(chart).toHaveAttribute("data-gaps",
    "one_shot_best@0.97:not timed (grid at32),one_shot_best@0.98:not timed (T2b times 0.90 to 0.97 only),one_shot_best@0.99:not timed (T2b times 0.90 to 0.97 only)");
  for (const [t, status] of [["0.97", "not timed (grid at32)"], ["0.98", "not timed (T2b times 0.90 to 0.97 only)"], ["0.99", "not timed (T2b times 0.90 to 0.97 only)"]])
    expect(rowOf(t, "one_shot_best")!.status).toBe(status);
  const lane = card.getByTestId("method-gaps").locator('[data-method="one_shot_best"]');
  await expect(lane.locator("[data-gap]")).toHaveText(["not timed", "not timed", "not timed"]);
  await expect(card.getByTestId("method-gap-notes")).toHaveCount(0);
  await expect(card).not.toContainText(/One-shot, best tuned variant: 0\.9\d|Each point is that method|A hollow marker with no bar/);
  expect(await lane.locator("[data-gap]").evaluateAll(nodes => nodes.map(node => node.getAttribute("data-gap")))).toEqual([
    "0.97:not timed (grid at32)", "0.98:not timed (T2b times 0.90 to 0.97 only)", "0.99:not timed (T2b times 0.90 to 0.97 only)"]);
  // Toggling: a method joins in its own colour and marker, the fixed-ef line goes and comes back.
  await card.getByTestId("pick-one_shot").click();
  await expect(chart).toHaveAttribute("data-shown", "budget_beam,one_shot,one_shot_best");
  expect((await chart.getAttribute("data-points"))!.split(",")).toEqual(expected(["budget_beam", "one_shot", "one_shot_best"], "time"));
  await card.getByTestId("pick-one_shot_best").click();
  await expect(chart).toHaveAttribute("data-shown", "budget_beam,one_shot");
  await card.getByTestId("pick-fixed").click();
  await expect(chart).toHaveAttribute("data-fixed-line", "0");
  expect(await fixedLabel()).toBe(0);
  await card.getByTestId("pick-fixed").click();
  // Every method, both measures: each value is its own row's at every target.
  const all = (await card.getByTestId("method-picker").locator("button").evaluateAll(b => b.map(x => x.getAttribute("data-testid")!.replace("pick-", ""))));
  for (const m of all) if (m !== "budget_beam" && (await card.getByTestId(`pick-${m}`).getAttribute("aria-pressed")) === "false") await card.getByTestId(`pick-${m}`).click();
  const drawn = all.filter(m => m !== "fixed");
  for (const mode of ["time", "dist"] as const) {
    await page.getByTestId(`mode-${mode}`).click();
    await expect(curves).toHaveAttribute("data-mode", mode);
    expect((await chart.getAttribute("data-points"))!.split(",")).toEqual(expected(drawn, mode));
  }
  // Defaults return on reload: nothing is stored.
  await page.reload();
  await expect(page.getByTestId("method-chart")).toHaveAttribute("data-shown", "budget_beam,one_shot_best");
});

test("Results: NSG bge-small Time keeps the 0.98 not timed and 0.99 no rule labels apart", async ({page}) => {
  await page.setViewportSize({width: 1280, height: 720});
  await gotoResults(page);
  await chooseGraph(page, "msmarco1m_nsg");
  const results = page.getByTestId("page-results");
  await expect(results).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await expect(results).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("embedding")).toHaveText("Embedding · bge-small");
  const lane = results.getByTestId("method-gaps").locator('[data-method="one_shot_best"]');
  const labels = lane.locator("[data-gap]");
  await expect(labels).toHaveText(["not timed", "no rule"]);
  expect(await labels.evaluateAll(nodes => nodes.map(node => node.getAttribute("data-gap")))).toEqual([
    "0.98:not timed (T2b times 0.90 to 0.97 only)", "0.99:no rule (rival_choice reached nothing on calibration queries)"]);
  await expect(results.getByTestId("method-gap-notes")).toHaveCount(0);
  await expectNoTextOverlap(lane);
  const [first, second] = await labels.evaluateAll(nodes => nodes.map(node => {
    const {left, right} = node.getBoundingClientRect();
    return {left, right};
  }));
  expect(second.left - first.right).toBeGreaterThanOrEqual(4);

  await page.setViewportSize({width: 480, height: 720});
  await expect(labels).toHaveText(["0.98 not timed / 0.99 no rule"]);
  await expectNoTextOverlap(lane);
  const {label, bounds} = await lane.evaluate(node => {
    const {left, right} = node.querySelector("[data-gap]")!.getBoundingClientRect();
    const bounds = node.getBoundingClientRect();
    return {label: {left, right}, bounds: {left: bounds.left, right: bounds.right}};
  });
  expect(label.left).toBeGreaterThanOrEqual(bounds.left);
  expect(label.right).toBeLessThanOrEqual(bounds.right);

  // Constrain just this lane to exercise the fallback when the merged label is too wide.
  await lane.evaluate(node => { (node as HTMLElement).style.width = "130px"; });
  await expect(labels).toHaveText(["not timed", "no rule"]);
  const [firstRow, secondRow] = await labels.evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().top));
  expect(secondRow - firstRow).toBeGreaterThanOrEqual(16);
  await expectNoTextOverlap(lane);
});

test("Results: comparison and methods text fit every graph, embedding, measure and target", async ({page}) => {
  await page.setViewportSize(SIZES[0]);
  await gotoResults(page);
  const results = page.getByTestId("page-results");
  const comparison = results.getByTestId("recorded-card");
  const methods = results.getByTestId("methods-across-targets");
  const chart = methods.getByTestId("method-chart");
  await expect(chart.locator("svg")).toBeVisible();
  await page.getByTestId("graph").click();
  const options = page.getByRole("option");
  await expect(options).toHaveText(GRAPH_ORDER);
  const graphIds = await options.evaluateAll(nodes => nodes.map(node => node.getAttribute("data-testid")!.slice("graph-".length)));
  await page.keyboard.press("Escape");
  for (const graph of graphIds) {
    await chooseGraph(page, graph);
    const embedding = page.getByTestId("embedding");
    const embeddings = await embedding.isEnabled() ? ["small", "base"] : ["small"];
    for (const variant of embeddings) {
      if (embeddings.length > 1) {
        await embedding.click();
        await page.getByTestId(`embedding-${variant}`).click();
      }
      const exp = variant === "small" ? graph : graph.replace("msmarco1m", "msmarco1m_bgebase");
      await expect(results).toHaveAttribute("data-exp", exp);
      await expect(chart.locator("svg")).toBeVisible();
      const moreMethods = methods.getByTestId("method-picker").locator('button[aria-pressed="false"]');
      while (await moreMethods.count()) await moreMethods.first().click();
      await expect(chart).toHaveAttribute("data-fixed-line", "1");
      for (const size of [SIZES[0], SIZES[2]]) {
        await page.setViewportSize(size);
        // Measure the chart drawn at this width, never the one React is replacing: a detached
        // or not yet redrawn SVG gives stale or all-zero boxes.
        await expect.poll(() => chart.evaluate(el => {
          const svg = el.querySelector("svg");
          return !!svg && svg.isConnected && Math.abs(svg.getBoundingClientRect().width - Math.floor(el.getBoundingClientRect().width)) < 1;
        })).toBe(true);
        await expect.poll(() => chart.locator("svg").evaluate(svg => {
          const label = [...svg.querySelectorAll("text")].find(text => /^Fixed ef \(plain\s*search\) · 1×$/.test(text.textContent ?? ""))!;
          const markers = [...svg.querySelectorAll('[aria-label="dot"] > path, [aria-label="dot"] > circle')];
          return label.getBoundingClientRect().left - Math.max(...markers.map(marker => marker.getBoundingClientRect().right));
        })).toBeGreaterThanOrEqual(4);
        for (const mode of ["time", "dist"]) {
          await page.getByTestId(`mode-${mode}`).click();
          for (const target of TARGET_KEYS) {
            await test.step(`${exp} · ${size.width}×${size.height} · ${mode} · ${target}`, async () => {
              await page.getByTestId(`target-${target}`).click();
              await expect(results).toHaveAttribute("data-target", target);
              await expect(results).toHaveAttribute("data-mode", mode);
              await Promise.all([expectNoTextOverlap(comparison), expectNoTextOverlap(methods)]);
            });
          }
        }
      }
    }
  }
});

test("Results: Budget Beam leads every comparison; other rows by value; every mark stays inside its track", async ({page}) => {
  await gotoResults(page);
  const card = page.getByTestId("recorded-card");
  // All, distances: the oracle (2.13×) and others above Budget Beam's 1.39× still follow it.
  await page.getByTestId("mode-dist").click();
  const rows = card.getByTestId("speedup-rows").locator("[data-method]");
  const values = await rows.evaluateAll(n => n.map(x => [x.getAttribute("data-method"), Number(x.getAttribute("data-value") || "NaN")] as const));
  expect(values[0][0]).toBe("budget_beam");
  expect(values[1][0]).toBe("oracle");
  const rest = values.slice(1).filter(([, v]) => !Number.isNaN(v)).map(([, v]) => v);
  expect(rest).toEqual([...rest].sort((a, b) => b - a));
  // Hard at 0.95, time: the recall target row (0.18×) is drawn inside its track, clear of its name.
  await page.getByTestId("mode-time").click();
  await page.getByTestId("group-hard").click();
  const plot = card.getByTestId("group-plot");
  await expect(plot.locator("[data-method]").first()).toHaveAttribute("data-method", "budget_beam");
  const rt = plot.getByTestId("group-row-recall_target");
  await expect(rt).toContainText("0.18×");
  for (const size of SIZES) {
    await page.setViewportSize(size);
    await expect(rt.locator(".plot svg")).toBeVisible();
    const boxes = await plot.locator("[data-method]").evaluateAll(list => list.map(row => {
      const cells = row.querySelector(":scope > div")!.children;
      const name = cells[0].getBoundingClientRect(), track = cells[1].getBoundingClientRect();
      const marks = [...cells[1].querySelectorAll("svg g[aria-label] > *")].map(m => m.getBoundingClientRect()).filter(b => b.width > 0 || b.height > 0);
      return {method: row.getAttribute("data-method"), name: [name.left, name.right], track: [track.left, track.right],
        marks: marks.map(b => [b.left, b.right])};
    }));
    for (const b of boxes) for (const [l, r] of b.marks) {
      expect(l, `${b.method} at ${size.width}`).toBeGreaterThanOrEqual(b.track[0] - 0.5);
      expect(r, `${b.method} at ${size.width}`).toBeLessThanOrEqual(b.track[1] + 0.5);
      expect(l, `${b.method} clear of its name`).toBeGreaterThan(b.name[1]);
    }
    expect(boxes.find(b => b.method === "recall_target")!.marks.length).toBeGreaterThan(0);
  }
});

test("Results: the graph label always names the experiment drawn (2d)", async ({page}) => {
  await gotoResults(page);
  const results = page.getByTestId("page-results");
  const graph = page.getByTestId("graph");
  const row = page.getByTestId("speedup-row-budget_beam");
  const shown = page.getByTestId("comparison-graph");
  const check = async (exp: string, name: string, embedding: string, value: string, interval: string) => {
    await expect(results).toHaveAttribute("data-exp", exp);
    await expect(graph).toHaveText(name);
    await expect(page.getByTestId("embedding")).toHaveText(`Embedding · ${embedding}`);
    await expect(shown).toHaveText(exp === "gist1m" || exp === SSD ? name : `${name} · ${embedding}`);
    await expect(row).toContainText(value);
    await expect(row).toContainText(interval);
  };
  const choose = async (embedding: string) => {
    await page.getByTestId("embedding").click();
    await page.getByTestId(`embedding-${embedding}`).click();
  };
  const hnsw = ["msmarco1m", "MS MARCO 1M · HNSW", "bge-small", "1.33×", "1.25–1.40"] as const;
  const nsg = ["msmarco1m_nsg", "MS MARCO 1M · NSG", "bge-small", "1.41×", "1.36–1.50"] as const;
  // The records: HNSW time_speedup [1.331, 1.255, 1.397], NSG [1.414, 1.356, 1.500] at 0.95.
  for (const [exp, ratio] of [["msmarco1m", [1.331, 1.255, 1.397]], ["msmarco1m_nsg", [1.414, 1.356, 1.5]]] as const) {
    const bb = (await doc(page, exp)).targets["0.95"].recorded.rows.find((r: {method: string}) => r.method === "budget_beam");
    expect(bb.time.ratio.map((v: number) => Number(v.toFixed(3)))).toEqual(ratio);
  }
  await check(...hnsw);
  await chooseGraph(page, "msmarco1m_nsg");
  await check(...nsg);
  await choose("base");
  await expect(results).toHaveAttribute("data-exp", "msmarco1m_bgebase_nsg");
  await expect(shown).toHaveText("MS MARCO 1M · NSG · bge-base");
  await chooseGraph(page, "msmarco1m");
  await expect(results).toHaveAttribute("data-exp", "msmarco1m_bgebase");
  await expect(shown).toHaveText("MS MARCO 1M · HNSW · bge-base");
  await chooseGraph(page, "gist1m");
  await expect(results).toHaveAttribute("data-exp", "gist1m");
  await expect(page.getByTestId("embedding")).toHaveText("Embedding · bge-small");
  await expect(shown).toHaveText("GIST1M · HNSW");
  await chooseGraph(page, "msmarco1m_nsg");
  await expect(results).toHaveAttribute("data-exp", "msmarco1m_bgebase_nsg");
  await choose("small");
  await check(...nsg);
  await chooseGraph(page, "msmarco1m");
  await check(...hnsw);
  // A shortcut typed while the graph select keeps focus after a mouse choice (the Nov 30 case):
  // M switches Time / Distances and never moves the graph.
  await expect(graph).toBeFocused();
  await page.keyboard.press("m");
  await expect(results).toHaveAttribute("data-mode", "dist");
  await expect(results).toHaveAttribute("data-exp", "msmarco1m");
  await expect(graph).toHaveText(hnsw[1]);
  await page.keyboard.press("m");
  await page.keyboard.press("3");
  await check(...hnsw);
  await page.keyboard.press("g");
  await check(...nsg);
});

test("Results: the embedding control keeps its place on every graph, disabled where bge-base was not run", async ({page}) => {
  await gotoResults(page);
  const slot = page.getByTestId("embedding-slot");
  const trigger = page.getByTestId("embedding");
  const bar = page.getByTestId("topbar");
  await expect(trigger).toHaveText("Embedding · bge-small");
  await expect(bar.getByText("Embedding", {exact: true})).toHaveCount(0);
  await page.getByTestId("graph").click();
  await expect(page.getByRole("option")).toHaveText(GRAPH_ORDER);
  await page.keyboard.press("Escape");
  for (const size of SIZES) {
    await page.setViewportSize(size);
    let first: {x: number; y: number; width: number; height: number} | null = null;
    for (const exp of ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m", SSD]) {
      await chooseGraph(page, exp);
      await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
      const box = (await slot.boundingBox())!;
      if (first) expect(box).toEqual(first); else first = box;
      const enabled = !["gist1m", SSD].includes(exp);
      if (enabled) await expect(trigger).toBeEnabled(); else await expect(trigger).toBeDisabled();
      await expect(trigger).toHaveText("Embedding · bge-small");
      // Every control in the bar is h-9 (36 px) with the same border and radius.
      const controls = bar.locator("[role=combobox], [role=group], [data-testid=info-button]");
      const styles = await controls.evaluateAll(els => els.map(el => {
        const s = getComputedStyle(el);
        return [el.getBoundingClientRect().height, s.borderTopWidth, s.borderTopColor, s.borderTopLeftRadius].join(" ");
      }));
      expect(new Set(styles).size, styles.join(" | ")).toBe(1);
      expect(styles[0].startsWith("36 ")).toBe(true);
      // The bar wraps only between whole controls: no control is taller than one line.
      expect(await bar.locator("[role=group]").evaluateAll(groups => groups.every(g => {
        const items = [...g.children].map(c => c.getBoundingClientRect().top);
        return Math.max(...items) - Math.min(...items) < 1;
      }))).toBe(true);
    }
  }
  await chooseGraph(page, "gist1m");
  await expect(page.getByTestId("graph")).toBeFocused();  // the closed list hands focus back first
  await page.getByTestId("embedding-disabled").focus();
  await expect(page.getByRole("tooltip")).toHaveText("bge-base was run on MS MARCO HNSW, NSG and Vamana only.");
  await page.keyboard.press("Escape");
  await chooseGraph(page, "msmarco1m");
  await trigger.click();
  await expect(page.getByRole("option")).toHaveText(["bge-small (384-d)", "bge-base (768-d)"]);
  await page.keyboard.press("Escape");
});

test("Live search: the switch moves the path chart between live time and counted distances", async ({ page }) => {
  await gotoLive(page);
  await ready(page, "/live");
  await submitIndex(page, 711);
  const chart = page.getByTestId("path-chart");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-mode", "time");
  await expectMarkers(page, "fixed_matched,budget_beam");
  await page.getByTestId("path-card").getByTestId("legend-patience").click();
  await expectMarkers(page, /^(?=.*patience)(?=.*budget_beam)(?=.*fixed_matched)/);
  await expect(chart).toHaveAttribute("data-axis", "time");
  await expect(chart).toContainText("live, this laptop");
  await expect(page.getByTestId("path-card")).toContainText("Checkpoint times measured on this laptop");
  await expect(page.getByTestId("method-table")).toHaveAttribute("data-mode", "time");
  await expect(page.getByTestId("row-budget_beam").getByTestId("time-median")).toHaveText(/^\d/);
  await page.getByTestId("mode-dist").click();
  await expect(chart).toHaveAttribute("data-axis", "dist");
  await expect(chart).toContainText("distances computed");
  await expectNoTextOverlap(page.getByTestId("path-card"));
  const d = await doc(page, "msmarco1m");
  const typical = d.queries.find((q: { test_index: number }) => q.test_index === d.targets["0.95"].picks.typical.test_index);
  await expect(page.getByTestId("cost-budget_beam")).toHaveText(typical.rules["0.95"].budget_beam.dist.toLocaleString("en-US"));
  await page.keyboard.press("m");
  await expect(chart).toHaveAttribute("data-axis", "time");
});

test("Live search: Hard ranked lists, any test query by index, others refused, target keeps the query", async ({ page }) => {
  await gotoLive(page);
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

test("Live search: HNSW and NSG are ready after start, so switching between them loads nothing", async ({ page }) => {
  await expect.poll(async () => (await (await page.request.get("/api/experiments")).json()).ready ?? [], {timeout: LOAD})
    .toEqual(expect.arrayContaining(["msmarco1m", "msmarco1m_nsg"]));
  const state = await (await page.request.get("/api/experiments")).json();
  expect(state.resident).toEqual(["msmarco1m", "msmarco1m_nsg"]);
  expect(Object.keys(state.infos)).toEqual(expect.arrayContaining(["msmarco1m", "msmarco1m_nsg"]));
  const loads: string[] = [];
  page.on("request", r => { if (r.url().endsWith("/api/load")) loads.push(r.postData() ?? ""); });
  await gotoLive(page);
  await ready(page, "/live");
  await page.getByTestId("graph").click();
  await expect(page.getByRole("option")).toHaveText(GRAPH_ORDER);
  for (const id of ["msmarco1m", "msmarco1m_nsg"]) await expect(page.getByTestId(`graph-${id}`)).toHaveAttribute("data-engine", "ready");
  await page.getByTestId("graph-msmarco1m_nsg").click();
  await expect(page.getByTestId("live-state")).toHaveAttribute("data-state", "ready");
  await submitIndex(page, 2193);
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await chooseGraph(page, "msmarco1m");
  await ready(page, "/live");
  expect(loads).toEqual([]);
  await expect(page.getByTestId("nav-engine")).toBeAttached();
});

test("Live search: the live run only; the band note and method stops quote the timed pass; a probe that disagrees with its path draws no marker", async ({page}) => {
  const replays: string[] = [];
  page.on("request", r => { if (r.url().includes("/data/replays/")) replays.push(r.url()); });
  // A real live search: one path, no saved run, and every time in words is the table's timed median.
  await gotoLive(page);
  const answered = page.waitForResponse(r => r.url().includes("/api/query?") && r.url().includes("query=2193"), {timeout: LOAD});
  await submitIndex(page, 2193);
  const live = await (await answered).json();
  const path = page.getByTestId("path-card");
  const chart = path.getByTestId("path-chart");
  await expect(chart).toHaveAttribute("data-axis", "time");
  await expect(chart).toHaveAttribute("data-lines", "1");
  await expect(page.getByTestId("run-legend")).toHaveCount(0);
  await expect(page.getByTestId("saved-run-note")).toHaveCount(0);
  const ref = live.methods.fixed_matched.stop ? "fixed_matched" : "fixed";
  const [fx, bb] = [live.methods[ref].time.median_ms * 1000, live.methods.budget_beam.time.median_ms * 1000];
  const change = bb === fx ? "same time" : bb < fx ? `${Math.round((100 * (fx - bb)) / fx)}% less time` : `${Math.round((100 * (bb - fx)) / fx)}% more time`;
  await expect(path.getByTestId("band-note")).toContainText(`${change} (timed, ${live.methods.budget_beam.time.runs} runs, this laptop)`);
  for (const m of [ref, "budget_beam"]) {
    const timed = (live.methods[m].time.median_ms * 1000).toFixed(1);
    await expect(path.getByTestId(`legend-${m}`)).toContainText(`${timed} µs (timed, ${live.methods[m].time.runs} runs)`);
    await expect(page.getByTestId(`row-${m}`).getByTestId("time-median")).toHaveText(timed);
  }
  await page.getByTestId("mode-dist").click();
  await expect(chart).toHaveAttribute("data-axis", "dist");
  await expect(chart).toHaveAttribute("data-lines", "1");
  await expect(path.getByTestId("legend-budget_beam")).toContainText(`${live.methods.budget_beam.stop.dist.toLocaleString("en-US")} distances`);
  await expect(page.getByTestId("path-disagree")).toHaveCount(0);
  expect(replays).toEqual([]);

  // The guard, on a fixed answer: Budget Beam's probe total (304.667 µs) is 1.52 times the path's
  // own clock at its stop (L 192, 200.771 µs), so no Budget Beam marker; fixed ef's (125.375 µs at
  // L 100, between the path's 96 and 128) agrees and stays. No number changes.
  const fixed = fixture("live_msmarco1m_0.95_2193");
  let answer = fixed;
  await page.route("**/api/query?*", r => r.fulfill({json: answer}));
  await page.getByTestId("mode-time").click();
  await submitIndex(page, 2193);
  await expect(chart).toHaveAttribute("data-markers", "fixed_matched");
  await expect(page.getByTestId("path-disagree")).toHaveText("This query's path and totals were timed separately and disagree; this laptop is not a quiet machine.");
  await expect(page.getByTestId("path-disagree")).toHaveAttribute("data-methods", "budget_beam");
  await expect(path.getByTestId("band-note")).toContainText(`73% more time (timed, 100 runs, this laptop)`);
  await expect(path.getByTestId("legend-budget_beam")).toContainText("212.7 µs (timed, 100 runs)");
  await expect(path.getByTestId("legend-fixed_matched")).toContainText("123.2 µs (timed, 100 runs)");
  // A probe total under 0.95 x the path's clock at the stop (137 against 145.48 µs) is refused.
  await path.getByTestId("legend-one_shot_chosen").click();
  await expect(chart).toHaveAttribute("data-markers", "one_shot_chosen,fixed_matched");
  answer = {...fixed, probe: {...fixed.probe, methods: {...fixed.probe.methods, one_shot_chosen: {...fixed.probe.methods.one_shot_chosen, total_us: 137}}}};
  await submitIndex(page, 2193);
  await expect(page.getByTestId("path-disagree")).toHaveAttribute("data-methods", "budget_beam,one_shot_chosen");
  await expect(chart).toHaveAttribute("data-markers", "fixed_matched");
  // An agreeing total (1.25 times the path's clock at most) is drawn.
  answer = {...fixed, probe: {...fixed.probe, methods: {...fixed.probe.methods, budget_beam: {...fixed.probe.methods.budget_beam, total_us: 250}}}};
  await submitIndex(page, 2193);
  await expect(page.getByTestId("path-disagree")).toHaveCount(0);
  await expect(chart).toHaveAttribute("data-markers", "one_shot_chosen,fixed_matched,budget_beam");
  await expect(chart).toHaveAttribute("data-band", /saved|loss/);
  expect(replays).toEqual([]);
});

test("guard: a probe total is drawn from 0.95 x the clock below its stop to 1.25 x the clock above", () => {
  expect([GUARD_BELOW, GUARD_ABOVE]).toEqual([0.95, 1.25]);
  const path = {list: [96, 128], stage_us: [100, 200]};
  const below = pathClock(path, 100)!, above = pathClock(path, 128)!;
  expect(below).toEqual([100, 200]);
  expect(agrees(94.9, below)).toBe(false);   // 0.949 x the clock below
  expect(agrees(95, below)).toBe(true);      // 0.95
  expect(agrees(99.7, below)).toBe(true);    // 0.997
  expect(agrees(250, above)).toBe(true);     // 1.25 x the clock above
  expect(agrees(250.2, above)).toBe(false);  // 1.251
  expect(agrees(100, pathClock(path, 1024))).toBe(false);  // no checkpoint above the stop
});

test("logo: three candidates and the chart marker at 12 to 128 px on dark and light themes", async ({page}) => {
  mkdirSync(SHOTS, {recursive: true});
  const sizes = [12, 14, 16, 24, 48, 128];
  const accent = "#F59E6E";
  const r = 8.16;
  const hex = Array.from({length: 6}, (_, i) => {
    const a = (Math.PI / 3) * i + Math.PI / 6;
    return `${(12 + Math.cos(a) * r * 1.05).toFixed(2)},${(12 + Math.sin(a) * r * 1.05).toFixed(2)}`;
  }).join(" ");
  const rows: [string, string][] = [
    ...Object.entries(LOGOS).map(([name, parts]) => [`${name}${name === LOGO_NAME ? " (chosen: logo)" : ""}`,
      parts.map(p => partMarkup(p, accent)).join("")] as [string, string]),
    ["chart and table marker (chosen)", `<path d="${beamD(9)}" transform="translate(12 12)" fill="${accent}"/>`],
    ["circle · fixed ef", `<circle cx="12" cy="12" r="${r}" fill="#72A8FF"/>`],
    ["triangle · one-shot", `<path d="M12,${12 - r * 1.1} L${12 + r * 1.05},${12 + r * 0.75} L${12 - r * 1.05},${12 + r * 0.75} Z" fill="#5BD5A0"/>`],
    ["hexagon · tuned one-shot", `<polygon points="${hex}" fill="none" stroke="#5BD5A0" stroke-width="2.2"/>`],
    ["square · recall target", `<rect x="${12 - r * 0.85}" y="${12 - r * 0.85}" width="${r * 1.7}" height="${r * 1.7}" rx="1.5" fill="#ED91C6"/>`],
  ];
  const theme = (bg: string, ink: string, title: string) => `<section style="background:${bg};color:${ink};padding:20px 28px">
    <h2 style="margin:0 0 8px;font-size:16px">${title}</h2><table><tr><th></th>${sizes.map(s => `<th>${s} px</th>`).join("")}</tr>
    ${rows.map(([name, body]) => `<tr><th>${name}</th>${sizes.map(s => `<td><svg width="${s}" height="${s}" viewBox="0 0 24 24">${body}</svg></td>`).join("")}</tr>`).join("")}
    </table></section>`;
  await page.setViewportSize({width: 1500, height: 900});
  await page.setContent(`<!doctype html><meta charset=utf-8><style>body{margin:0;font:14px system-ui}
    td,th{padding:6px 12px;text-align:center;vertical-align:middle;font-weight:500}th:first-child{text-align:left;white-space:nowrap}</style>
    ${theme("#17191C", "#E8EAED", "Dark theme (card surface)")}${theme("#FFFFFF", "#1B1D21", "Light theme")}`);
  await page.screenshot({path: join(SHOTS, "logo-sheet.png"), fullPage: true});
  expect(LOGO_NAME).toBe("beamStop");
  expect(BEAM.bar).toBeGreaterThan(0);  // the marker's stop bar is centred on the value
});

test("Results: capture All and Hard; one comparison card, the methods card below a divider, no replay", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  await gotoResults(page);
  await expectDrawer(page, false);
  const groups = await (await page.request.get("/data/groups/msmarco1m.json")).json();
  for (const group of ["all", "hard"]) {
    if (group === "hard") await page.getByTestId("group-hard").click();
    await expect(page.getByTestId(`group-${group}`)).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("group-count")).toContainText(groups.targets["0.95"].groups[group].count.toLocaleString("en-US"));
    // One method comparison; the replay panel, its member picker, path and strip are gone.
    await expect(page.getByTestId("recorded-card")).toHaveCount(1);
    await expect(page.locator("[data-testid=group-plot], [data-testid=speedup]")).toHaveCount(1);
    for (const gone of ["query-card", "member-picker", "path-chart", "decision-strip", "group-plot-ranked"]) {
      await expect(page.getByTestId(gone)).toHaveCount(0);
    }
    const row = page.getByTestId(group === "all" ? "speedup-row-budget_beam" : "group-row-budget_beam");
    await expect(row.locator(".plot svg")).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    const card = (await page.getByTestId("recorded-card").boundingBox())!;
    const rule = (await page.getByRole("separator").boundingBox())!;
    const curve = (await page.getByTestId("methods-across-targets").boundingBox())!;
    expect(rule.y).toBeGreaterThanOrEqual(card.y + card.height);
    expect(curve.y).toBeGreaterThan(rule.y);
    expect(Math.abs(card.width - curve.width)).toBeLessThan(2);
    await page.screenshot({ path: join(SHOTS, group === "all" ? "results.png" : "results_hard.png") });
    if (group === "all") await page.screenshot({ path: join(SHOTS, "results_full.png"), fullPage: true });
  }
  await page.setViewportSize({ width: 1000, height: 720 });
  expect(await overlaps(page)).toEqual([]);
});

test("screenshots of every page at 1280 x 720, 1440 x 900 and 1920 x 1080", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  for (const size of SIZES) {
    await page.setViewportSize(size);
    for (const [path, id] of PAGES) {
      await page.goto(path);
      await expect(page.getByTestId(id)).toBeVisible();
      await ready(page, path);
      const name = path === "/" ? "overview" : path.slice(1);
      if (path === "/live") {
        await submitIndex(page, 2193);
        await expectNoTextOverlap(page.getByTestId("path-card"));
      }
      if (path === "/") {
        await expect(page.getByTestId("graph-curves").locator("svg")).toBeVisible();
        await expectNoTextOverlap(page.getByTestId("overview-curves"));
        await expectNoTextOverlap(page.getByTestId("headline"));
      }
      if (path === "/results") await expect(page.getByTestId("method-chart").locator("svg")).toBeVisible();
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({ path: join(SHOTS, `${name}_${size.width}x${size.height}.png`), fullPage: true });
      if (size.width === 1440 && path !== "/results") await page.screenshot({ path: join(SHOTS, `${name}.png`) });
      if (size.width === 1440 && path === "/live") await page.screenshot({ path: join(SHOTS, "live_full.png"), fullPage: true });
    }
  }
});

test("Live search: typed results require the submitted text identity", async ({page}) => {
  await gotoLive(page);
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

/** A group row's cost and recall in words (the pre-UI-3 wording; groups give no verdict). */
function reading(metric: {ratio: number; recall_mean: number | null; denominator_recall_mean: number | null}, mode: string) {
  const r = metric.ratio;
  const cost = mode === "time" ? (r > 1 ? "faster" : r < 1 ? "slower" : "same time") : (r > 1 ? "fewer distances" : r < 1 ? "more distances" : "same distances");
  if (metric.recall_mean == null || metric.denominator_recall_mean == null) return `${cost} · recall unavailable`;
  const d = metric.recall_mean - metric.denominator_recall_mean;
  return `${cost} · ${Math.abs(d) <= 0.001 + Number.EPSILON ? "same recall" : d > 0 ? "higher recall" : "lower recall"}`;
}
const VERDICT = /\b(win|wins|loss|losses|tie|ties)\b/i;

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

test("Results: All reads the published rows, Hard its group records with both mean recalls", async ({page}) => {
  expect((await (await page.request.get("/api/health")).json()).live).toBe(false);
  const records = fixture("groups_at_target_msmarco1m_0.95");
  const membership = fixture("groups_msmarco1m_0.95").targets["0.95"];
  await gotoResults(page);
  const exportDoc = await doc(page, "msmarco1m");
  const card = page.getByTestId("recorded-card");
  await expect(page.getByTestId("group-count")).toHaveText("2,500 test queries");
  for (const mode of ["time", "dist"]) {
    await page.getByTestId(`mode-${mode}`).press("Space");
    await expect(page.getByTestId("speedup")).toHaveAttribute("data-mode", mode);
    for (const method of membership.methods) {
      const metric = records.groups.all.at_target[method][mode];
      const published = exportDoc.targets["0.95"].recorded.rows.find((r: {method: string}) => r.method === method)?.[mode];
      if (metric?.ratio == null || !published?.ratio) continue;
      // The group record over all test queries and the published record hold the same numbers.
      for (const [i, key] of ["ratio", "low", "high"].entries()) {
        if (published.ratio[i] == null) expect(metric[key]).toBeNull();
        else expect(metric[key]).toBeCloseTo(published.ratio[i], 9);
      }
      await expect(card.getByTestId(`speedup-row-${method}`)).toHaveAttribute("data-value", published.ratio[0].toFixed(4));
    }
    await expect(card.getByTestId("group-plot")).toHaveCount(0);
    if (mode === "time") await expect(card.getByTestId("speedup-row-budget_beam")).toContainText("1.33×");
  }
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("group-count")).toContainText("101 of");
  await expect(card.locator("header h2")).toHaveText("Hard · 101 test queries");
  await expect(card.getByTestId("speedup")).toHaveCount(0);
  const group = card.getByTestId("group-ratios");
  await expect(group).toContainText("Mean recall");
  for (const mode of ["dist", "time"]) {
    await page.getByTestId(`mode-${mode}`).click();
    for (const method of membership.methods) {
      const metric = records.groups.hard.at_target[method]?.[mode];
      if (metric?.ratio == null) continue;
      const row = group.getByTestId(`group-row-${method}`);
      await expect(row).toHaveAttribute("data-value", metric.ratio.toFixed(4));
      await expect(row).toContainText(`${metric.ratio.toFixed(2)}×`);
      await expect(row).toContainText(`${metric.recall_mean.toFixed(3)} / ${metric.denominator_recall_mean.toFixed(3)}`);
      await expect(row.getByTestId("reading")).toHaveText(reading(metric, mode));
      await expect(row).not.toContainText(VERDICT);
    }
    await expect(group.getByTestId("ratio-header")).toHaveText(mode === "time" ? "Time ratio" : "Distance ratio");
    await expect(group).not.toContainText(VERDICT);
  }
});

test("Live search: the decision strip marks the stop, including a stop at the last checkpoint", async ({page}) => {
  const live = fixture("live_msmarco1m_0.95_2193");
  const grid = (await doc(page, "msmarco1m")).meta.grid;
  const terminal = structuredClone(live);
  const last = terminal.checkpoints.dist.length - 1;
  terminal.decisions = "1".repeat(last) + "-";
  terminal.methods.budget_beam.stop = {...terminal.methods.budget_beam.stop, stop: grid[last], dist: terminal.checkpoints.dist[last]};
  let answer = live;
  await page.route("**/api/query?**", r => r.fulfill({json: answer}));
  await gotoLive(page);
  await page.getByTestId("mode-dist").click();
  await submitIndex(page, 2193);
  const strip = page.getByTestId("decision-strip");
  const svg = strip.locator("svg");
  await expect(strip).toHaveAttribute("data-stop", String(live.decisions.indexOf("0")));
  await expect(svg.getByText("stop", {exact: true})).toHaveCount(1);
  expect(await svg.locator('line[aria-label="Evaluated checkpoint"]').count()).toBeGreaterThan(0);
  answer = terminal;
  await gotoLive(page);
  await page.getByTestId("mode-dist").click();
  await submitIndex(page, 2193);
  await expect(strip).toHaveAttribute("data-stop", String(last));
  await expect(svg.getByText("stop", {exact: true})).toHaveCount(1);
  await expect(svg.locator('line[aria-label="Checkpoint after stop"]')).toHaveCount(0);
});

test("Results: group eligibility, missing interval, oracle and absent records", async ({page}) => {
  const data = fixture("groups_msmarco1m_0.95");
  const group = data.targets["0.95"].groups.typical_savings;
  const metric = group.at_target.budget_beam.time;
  metric.low = metric.high = null;
  metric.interval_note = "Too few resampled queries for an interval.";
  group.at_target.one_shot_chosen.time.ratio = group.at_target.one_shot_best.time.ratio;
  delete group.at_target.patience;
  data.targets["0.95"].groups.hard = fixture("groups_edge_cases").eligible_empty.groups.hard;
  await page.route("**/data/groups/msmarco1m.json", route => route.fulfill({json: data}));
  await gotoResults(page);
  await page.getByTestId("group-typical").click();
  const card = page.getByTestId("group-ratios");
  const row = card.getByTestId("group-row-budget_beam");
  await expect(row).toContainText(metric.interval_note);
  await expect(row).toContainText("no interval");
  await expect(row.locator('[aria-label="dot"]')).toHaveCount(1);
  expect((await methodIds(card.getByTestId("group-plot").locator('[data-method="one_shot_best"], [data-method="one_shot_chosen"]'))).slice(0, 2))
    .toEqual(["one_shot_best", "one_shot_chosen"]);
  await expect(card.getByTestId("group-row-patience").getByTestId("status-reason"))
    .toHaveText("Unavailable · This group record has no estimate for this measure");
  const oracle = card.getByTestId("group-row-oracle");
  await expect(oracle.getByTestId("status-reason")).toContainText(group.at_target.oracle.time.reason);
  await expect(oracle.getByRole("button", {name: /^Details for /})).toHaveCount(0);
  await page.getByTestId("mode-dist").click();
  await expect(card.getByTestId("group-row-oracle")).toHaveAttribute("data-status", "available");
  await page.getByTestId("group-hard").click();
  await expect(page.getByTestId("recorded-card")).toContainText("Empty group");
  await page.getByTestId("graph").click();
  await page.getByTestId("graph-msmarco1m_vamana").click();
  await page.getByTestId("target-0.9").click();
  await expect(page.getByTestId("recorded-card")).toContainText(/Unavailable.*calibrated range/);
  await page.getByTestId("group-all").click();
  await expect(page.getByTestId("speedup-row-one_shot_best")).toContainText("rival_choice reached nothing on calibration queries");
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
    await gotoResults(page);
    const comparison = page.getByTestId("recorded-card");
    await expect(comparison).not.toContainText("Counted replays");
    const summary = page.getByLabel("Query group results");
    await expect(summary).toContainText(population);
    await expect(summary).not.toContainText(/used to train/);
    const info = page.getByTestId("info-button");
    await info.press("Enter");
    const lines = page.getByTestId("info");
    await expect(lines.getByText("Query groups", {exact: true})).toBeVisible();
    await expect(lines).not.toContainText("Examples and draws");
    await expect(lines).toContainText("Methods across recall targets");
    await expect(lines).not.toContainText(/made at|committed in/);
    await expect(lines).not.toContainText(/half[ -][ab]\b|held-out|never used to train or tune/i);
    await expect(lines).not.toContainText("hard pick pool");
    await dismissNote(page, info);
    await page.getByTestId("group-hard").click();
    await expect(summary).toContainText("Hard: Budget Beam stops after fixed ef (matched) and gains recall.");
    await expect(summary).not.toContainText("hard pick pool");
    await expect(page.getByTestId("group-note")).toHaveText("Groups are chosen by outcome; ratios describe these queries, not a kind of query.");
    await expect(comparison).not.toContainText(/Counted replays|hard pick pool/);
    const matchInfo = page.getByTestId("group-reference").getByRole("button", {name: "How fixed ef is matched"});
    await matchInfo.press("Enter");
    await expect(page.getByRole("dialog")).toContainText(matching);
    await dismissNote(page, matchInfo);
  });
}

test("Results: missing groups preserve the legacy count contract", async ({page}) => {
  const source = await doc(page, "msmarco1m");
  for (const example of fixture("groups_legacy_cases")) {
    const d = structuredClone(source);
    delete d.meta.picks;
    Object.assign(d.meta, example.meta);
    Object.assign(d.targets["0.95"], example.target);
    await page.route("**/data/groups/*.json", route => route.fulfill({status: 404, json: {}}));
    await page.route("**/data/msmarco1m.json", route => route.fulfill({json: d}));
    await gotoResults(page);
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
    // UI-4 copy: one caption under the table, the description without its source line, and the
    // four-line description of the method.
    await expect(headline.locator(":scope > p")).toHaveText(["Speedup over the fastest other untuned rule at equal recall (1.21× = 21% faster)."]);
    await expect(headline.locator("header p")).toHaveText("Search time compared with plain search at the same mean recall.");
    await expect(headline).not.toContainText(/quiet-machine|Source|level in time|relative to fixed ef/);
    await expect(page.getByTestId("overview-description").locator("p")).toHaveText([
      "Graph search that pauses at checkpoints.",
      "A gradient-boosted tree (GBDT) predicts the recall more search would add.",
      "The search continues while that gain per unit of work beats a threshold.",
      "One threshold for every query: search stops wherever more work adds too little recall.",
    ]);
    const lineTops = await page.getByTestId("overview-description").locator("p").evaluateAll(ps => ps.map(p => p.getBoundingClientRect().top));
    expect(new Set(lineTops).size).toBe(4);
    await expect(page.getByTestId("overview-intro")).not.toContainText(/price|decision tree/);
    // Uniform column spacing: each column's text (header and values) spans from its leftmost to
    // its rightmost text; the space between neighbouring columns' text is the same everywhere.
    const gaps = await headline.locator("table").evaluate(table => {
      const heads = [...table.querySelectorAll("thead th")];
      const cols = heads.map(th => ({box: th.getBoundingClientRect(), left: Infinity, right: -Infinity}));
      const range = document.createRange();
      for (const cell of table.querySelectorAll<HTMLTableCellElement>("th, td")) {
        if (cell.colSpan > 1) continue;
        range.selectNodeContents(cell);
        const text = range.getBoundingClientRect();
        if (!text.width) continue;
        const box = cell.getBoundingClientRect(), mid = (box.left + box.right) / 2;
        const col = cols.find(c => mid >= c.box.left && mid <= c.box.right);
        if (!col) continue;
        col.left = Math.min(col.left, text.left);
        col.right = Math.max(col.right, text.right);
      }
      return cols.slice(1).map((c, i) => c.left - cols[i].right);
    });
    expect(gaps).toHaveLength(8);
    expect(Math.max(...gaps) - Math.min(...gaps), `column gaps ${gaps.map(g => g.toFixed(1))}`).toBeLessThanOrEqual(4);
    expect(Math.min(...gaps)).toBeGreaterThanOrEqual(19);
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
  await gotoResults(page);
  const card = page.getByTestId("group-ratios");
  const plot = card.getByTestId("group-plot");
  // One name per row: the cap each tuned record chose, from the record.
  const rows = (await doc(page, "msmarco1m")).targets["0.95"].recorded.rows;
  const cap = (m: string, key: string) => rows.find((r: {method: string}) => r.method === m)[key];
  await expect(page.getByTestId("speedup-row-one_shot_best").getByTestId("method-name"))
    .toHaveText(`One-shot, best tuned variant (cap ${cap("one_shot_best", "best_cap")})`);
  await expect(page.getByTestId("speedup-row-one_shot_chosen").getByTestId("method-name"))
    .toHaveText(`One-shot, cap per target (${cap("one_shot_chosen", "chosen_cap")} here)`);

  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.getByTestId("group-hard").press("Enter");
    const recordsByMethod = records.hard.at_target;
    for (const mode of ["time", "dist"]) {
      await page.getByTestId(`mode-${mode}`).press("Space");
      await expect(card).toHaveAttribute("data-mode", mode);
      // Budget Beam first, then decreasing raw ratio; Array.prototype.sort is stable, so exact ties keep source order.
      const numeric = methods.filter(m => typeof recordsByMethod[m][mode]?.ratio === "number");
      const available = [...numeric.filter(m => m === "budget_beam"), ...numeric.filter(m => m !== "budget_beam")
        .sort((a, b) => recordsByMethod[b][mode].ratio - recordsByMethod[a][mode].ratio)];
      expect(await methodIds(plot.locator("[data-method]"))).toEqual(available);
      await expect(card.getByRole("button", {name: /^(Details|Record) for /})).toHaveCount(0);
      for (const m of available) {
        const row = plot.getByTestId(`group-row-${m}`);
        await expect(row.getByRole("button", {name: /^Tuning note for /})).toHaveCount(tuned.includes(m) ? 1 : 0);
        await expect(row.locator("[aria-label=dot]")).toHaveCount(1);
        const metric = recordsByMethod[m][mode];
        if (metric.low != null && metric.high != null) await expect(row).toContainText(`${metric.low.toFixed(2)}–${metric.high.toFixed(2)}`);
        await expect(row.getByTestId("reading")).toHaveText(reading(metric, mode));
        await expect(row.getByTestId("verdict")).toHaveCount(0);
      }
      const best = plot.getByTestId("group-row-one_shot_best");
      const note = best.getByRole("button", {name: "Tuning note for One-shot, best tuned variant"});
      await note.focus();
      const scope = " All 2,500 test queries at exactly 0.95 mean recall.";
      await expect(page.getByRole("tooltip")).toHaveText(`Settings chosen per target on calibration queries. ${pairText.one_shot_best[mode]}${scope}`);
      await note.press("Escape");
      await expect(page.getByRole("tooltip")).toHaveCount(0);
      await expect(best.getByText("tuned", {exact: true})).toBeVisible();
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
      await expect(plot.getByTestId("group-row-fixed")).toContainText("Fixed ef (plain search)");
      await expect(card.getByTestId("group-reference")).toHaveText("Group reference · fixed ef (matched)");
      if (mode === "time") {
        const beam = plot.getByTestId("group-row-budget_beam");
        const hard = recordsByMethod.budget_beam.time;
        await expect(beam).toContainText(`${hard.ratio.toFixed(2)}×`);
        await expect(beam).toContainText("0.785 / 0.626");
        // Item 2 of UI-3b: no verdict on an outcome group, the cost and recall in words instead.
        await expect(beam).toHaveAttribute("data-reading", "0.56× · slower · higher recall (0.785 / 0.626)");
        await expect(card).not.toContainText("loss");
      }
      expect(await card.locator("[data-box=table-scroll]").evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
      expect(await plot.locator("[data-method] > div > span").evaluateAll(cells =>
        cells.every(cell => cell.scrollWidth <= cell.clientWidth + 1))).toBe(true);
      expect(await card.evaluate(el => el.getAnimations({subtree: true}).length)).toBe(0);
    }
  }
  for (const [target, mode, text] of [
    ["0.98", "time", "No same-night pair with Budget Beam at this target: not timed (the tuned rules were timed at 0.90 to 0.97 only)."],
    ["0.97", "time", "No same-night pair with Budget Beam at this target: not timed (rule on the at32 grid)."],
    ["0.90", "time", "Budget Beam is slower on the same night: 0.98× (0.96–0.99), the one-shot’s time over Budget Beam’s."],
    ["0.90", "dist", "Counted on the same night as Budget Beam, the two are level in distances: 1.01× (0.99–1.02)."]]) {
    await page.getByTestId(`mode-${mode}`).click();
    await page.getByTestId(`target-${target === "0.90" ? "0.9" : target}`).click();
    await page.getByTestId("group-easy").press("Enter");
    const tip = card.getByRole("button", {name: "Tuning note for One-shot, best tuned variant"});
    await tip.focus();
    await expect(page.getByRole("tooltip")).toContainText(text);
    await expect(page.getByRole("tooltip")).not.toContainText(/1\.00×|not in the app/);
    await tip.press("Escape");
  }
  await page.getByTestId("mode-time").click();
  await page.getByTestId("target-0.95").click();
  await page.getByTestId("group-hard").press("Enter");
  const reference = card.getByTestId("group-reference").getByRole("button");
  await reference.press("Enter");
  const matchDetails = page.getByRole("dialog");
  await expect(matchDetails.getByText(matching, {exact: true})).toHaveCount(1);
  await expect(matchDetails).toContainText("one matched list size");
  await expect(matchDetails).toContainText("fixed-ef reference from each method’s record");
  await dismissNote(page, reference);
});

test("Results: unavailable methods keep their reasons and out-of-range methods come last", async ({page}) => {
  await gotoResults(page);
  // Group All shows the published rows; Easy keeps the same statuses with its own records.
  await page.getByTestId("group-easy").click();
  const card = page.getByTestId("group-ratios");
  const published = page.getByTestId("recorded-card");
  for (const [exp, target] of [["msmarco1m", "0.98"], ["gist1m", "0.99"]]) {
    if (exp === "gist1m") {
      await page.getByTestId("graph").click();
      await page.getByTestId("graph-gist1m").click();
      await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", exp);
    }
    await page.getByTestId(`target-${target}`).click();
    await expect(published).toContainText(`at exactly ${target} mean recall`);
    const data = (await (await page.request.get(`/data/groups/${exp}.json`)).json()).targets[target];
    const methods: string[] = data.methods;
    const records = data.groups.easy.at_target;
    const list = card.getByTestId("group-statuses");
    const rows = list.locator("[data-method]");
    const outOfRange = methods.filter(m => records[m].status === "out_of_range");
    await expect(list.getByRole("heading", {name: "Out of range", exact: true})).toHaveCount(1);
    expect((await methodIds(rows)).slice(-outOfRange.length)).toEqual(outOfRange);
    expect((await methodIds(card.locator("[data-method]"))).sort()).toEqual([...methods].sort());
    await expect(card).not.toContainText(/vs_fixed_matched|not a curve/i);
    if (exp === "msmarco1m") {
      expect(await methodIds(rows)).toEqual(["one_shot_best", "one_shot_chosen", "oracle", ...outOfRange]);
      await expect(list.getByTestId("group-row-one_shot_best")).toContainText(/One-shot, best tuned variant.* · tuned/);
      await expect(list.getByTestId("group-row-one_shot_cap256")).toContainText(" · tuned");
      await expect(list.getByTestId("group-row-one_shot_best").getByTestId("status-reason"))
        .toHaveText("Not timed (the tuned rules were timed at 0.90 to 0.97 only)");
      await expect(list.getByTestId("group-row-one_shot_chosen").getByTestId("status-reason")).toHaveText("Not timed (cap 512)");
      await expect(list.getByTestId("group-row-oracle").getByTestId("status-reason")).toContainText("never timed");
    } else {
      await expect(card.getByTestId("group-plot")).toHaveCount(0);
      await expect(list.getByTestId("group-row-fixed")).toContainText("Fixed ef (plain search)");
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
    await page.getByTestId("group-easy").press("Enter");
    await expect(published).toContainText(`at exactly ${target === "0.9" ? "0.90" : target} mean recall`);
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
  await gotoLive(page);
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
  // UI-4: the walk opens at step 0, the entry point only: no visited nodes, no results, counters
  // at 0, and the current L drawn in the corner (the first checkpoint's list size).
  await expect(slider).toHaveValue("0");
  await expect(card.getByLabel(`Expansion step 0 of ${Math.max(bb.n_expanded, fixed.n_expanded)}`)).toBeVisible();
  for (const [figure, run] of [[left, bb], [right, fixed]] as const) {
    const canvas = figure.locator("canvas");
    await expect(canvas).toHaveAttribute("data-step", "0");
    await expect(canvas).toHaveAttribute("data-list-size", String(run.snapshots[0].list_size));
    await expect(canvas).toHaveAttribute("aria-label", new RegExp(`, L ${run.snapshots[0].list_size}$`));
    await expect(canvas).toHaveAttribute("data-final-shapes", "");
    await expect(canvas).toHaveAttribute("data-provisional", "[]");
    await expect(figure).toContainText("Not started");
    await expect(figure).toContainText(summary(run, 0));
    await expect(figure).toContainText("No results yet.");
    await expect(rankedIds(figure)).toHaveCount(0);
  }
  expect(summary(bb, 0)).toMatch(/^step 0 · /);
  // L follows the step: at each snapshot's step the label is that snapshot's list size.
  for (const snap of bb.snapshots.slice(0, 3)) {
    await setStep(snap.after_step);
    await expect(left.locator("canvas")).toHaveAttribute("data-list-size", String(snap.list_size));
    await expect(left.locator("canvas")).toHaveAttribute("aria-label", new RegExp(`, L ${snap.list_size}$`));
  }
  await slider.press("End");
  await expect(slider).toHaveValue(String(bb.n_expanded));
  await expect(left.locator("canvas")).toHaveAttribute("data-list-size", String(bb.snapshots.at(-1).list_size));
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
  // A new method pair is a new walk: it opens at step 0 too (UI-4).
  await expect(card.getByTestId("walk-one_shot")).toContainText("Not started · step 0", {timeout: LOAD});
  await expect(slider).toHaveValue("0");
  await slider.press("End");
  await expect(card.getByTestId("walk-one_shot")).toContainText("Stopped");
  await picker.selectOption("patience");
  await expect.poll(() => requests.at(-1)).toBe("budget_beam,patience");
  await picker.selectOption("fixed");
  await expect(card).toContainText("does not contain the requested method pair");
  release();
  await picker.selectOption("fixed_matched");
  await expect(right).toContainText("Not started · step 0");
  await slider.press("End");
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
  await expect(right).toContainText("Not started · step 0");
  await slider.press("End");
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
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-mode", "time");
  await expectMarkers(page, "fixed_matched,budget_beam");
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
  await gotoLive(page);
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
  // live_msmarco1m_vamana_0.9_2193.json was made before UI-3c's run order: the guard refuses
  // Budget Beam's total in time; in distances its marker is drawn.
  await expect(page.getByTestId("path-disagree")).toHaveAttribute("data-methods", "budget_beam");
  await page.getByTestId("mode-dist").click();
  await expectMarkers(page, /budget_beam/);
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
  await gotoLive(page);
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
  const groupFile = fixture("groups_msmarco1m_0.95");
  const hard = groupFile.targets["0.95"].groups.hard.members;
  const nether = firstSampleId(groupFile, "hard")!;
  expect(hard).toContain(nether);
  await expect.poll(() => sample.locator('option[value]:not([value=""])').evaluateAll(options =>
    options.map(option => Number((option as HTMLOptionElement).value)))).toEqual(firstOf(hard, nether));
  await expect(sample).toHaveValue(String(nether));
  expect(requests).toEqual([]);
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
  await gotoLive(page);
  for (const [filter, key] of [["all", "all"], ["later_stop", "later_stop"], ["loss", "more_work_or_lower_recall"],
    ["easy", "easy"], ["typical", "typical_savings"], ["hard", "hard"]]) {
    const list = key === "all" ? curated.all : curated.groups[key];
    const actual = key === "all" ? served.targets["0.95"].all : served.targets["0.95"].groups[key];
    expect(actual.ids).toEqual(list.ids);
    await difficulty.selectOption(filter);
    // Hard and Easy list their first sample at the top and select it; others keep their order.
    const first = firstSampleId(groupFile, filter);
    const order = firstOf(list.ids, first);
    await expect.poll(values).toEqual(order);
    expect(new Set(await values()).size).toBe(list.ids.length);
    await expect(options).toHaveText(order.map((id: number) => groupFile.query_text[id]));
    if (first !== undefined && list.ids.includes(first)) await expect(sample).toHaveValue(String(first));
    else await expect(sample).toHaveValue("");
  }
  expect((await values())[0]).toBe(firstSampleId(groupFile, "hard"));
  await expect(options.first()).toHaveText(LIVE_FIRST_SAMPLE.hard!);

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
    await expect.poll(values).toEqual(firstOf([...curatedIds, draw], firstSampleId(groupFile, filter)));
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
  await gotoLive(page);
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
  await gotoResults(page);
  const hard = page.getByTestId("group-hard"), tip = page.getByRole("tooltip");
  await hard.hover();
  await expect(tip).toHaveCount(0);
  await expect(tip).toContainText("Hard: Budget Beam stops after fixed ef (matched) and gains recall.", {timeout: 3500});
  await page.mouse.move(0, 0);
  await expect(tip).toHaveCount(0);
  await hard.focus();
  await expect(tip).toContainText("Hard: Budget Beam stops after fixed ef (matched) and gains recall.", {timeout: 500});
  await hard.press("Escape");
  await expect(tip).toHaveCount(0);
  for (const size of SIZES) {
    await page.setViewportSize(size);
    const subtitle = page.getByTestId("recorded-card").locator("header p");
    await expect(subtitle).toHaveText("at exactly 0.95 mean recall · all 2,500 test queries");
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
  await gotoLive(page);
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
  await gotoLive(page);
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
  await gotoLive(page);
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
    // The live value is the timed pass's, labelled with its runs and this laptop; its note says
    // the path is placed by a separate instrumented pass.
    await expect(band).toContainText(/\d+% (less|more) time \(timed, 100 runs, this laptop\) · \d+% (fewer|more) distances · recall 1\.0 vs 0\.5 \(0\.5 higher\)/);
    await expect(band).not.toContainText("on this laptop");
    const about = band.getByRole("button", {name: "About the live time"});
    await about.press("Enter");
    const note = page.getByRole("dialog");
    await expect(note).toContainText("Live timings vary with machine load.");
    await expect(note).toContainText("the numbers in the table below");
    await expect(note).toContainText("separate instrumented pass with a clock at every checkpoint");
    await expect(note).not.toContainText("Results");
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
        await expect.poll(() => chart.evaluate(svg => {
          const parent = svg.parentElement;
          if (!svg.isConnected || !parent) return Infinity;
          return Math.abs(svg.getBoundingClientRect().width - parent.getBoundingClientRect().width);
        })).toBeLessThan(1);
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

/** Results on a graph and target (default MS MARCO HNSW at 0.95, as these tests were written);
 * the page itself opens on PAGE_DEFAULTS.results. */
async function gotoResults(page: Page, exp = "msmarco1m", target = "0.95") {
  await page.goto("/results");
  const results = page.getByTestId("page-results");
  await expect(results).toHaveAttribute("data-data-id", /./);
  if (await results.getAttribute("data-data-id") !== exp) await chooseGraph(page, exp);
  await expect(results).toHaveAttribute("data-data-id", exp);
  if (await results.getAttribute("data-target") !== target) await page.getByTestId(`target-${target}`).click();
  await expect(results).toHaveAttribute("data-target", target);
}

/** The test query whose text is Live search's first sample for `difficulty`. */
function firstSampleId(groupFile: {query_text: Record<string, string>}, difficulty: string): number | undefined {
  const text = LIVE_FIRST_SAMPLE[difficulty];
  const hit = Object.entries(groupFile.query_text).find(([, t]) => t.trim().toLowerCase() === text);
  return hit ? Number(hit[0]) : undefined;
}

/** `ids` with `first` pinned at the top (Live search's first sample, a group member), others in
 * order without a duplicate. */
function firstOf(ids: number[], first: number | undefined) {
  return first === undefined ? ids : [first, ...ids.filter(id => id !== first)];
}

/** Live search at a target (default 0.95, as these tests were written); the page itself opens
 * on PAGE_DEFAULTS.live. */
async function gotoLive(page: Page, target = "0.95") {
  await page.goto("/live");
  const live = page.getByTestId("page-live");
  await expect(live).toHaveAttribute("data-target", /./);
  if (await live.getAttribute("data-target") !== target) await page.getByTestId(`target-${target}`).click();
  await expect(live).toHaveAttribute("data-target", target);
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
  await gotoResults(page);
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
  await page.getByTestId("group-easy").click();
  const absent = page.getByTestId("group-row-one_shot_best");
  await expect(absent).toHaveAttribute("data-status", "not_run_for_this_graph");
  await expect(absent).toContainText(groups.targets["0.95"].groups.easy.at_target.one_shot_best.reason);
});

test("Live search: K1-c SSD note once per page, a late live answer is ignored after switching graphs, whole-query timed-pass times, no replay fetched", async ({page}) => {
  const {saved, groups, live} = await ssdSources(page);
  const note = saved.meta.note;
  await page.emulateMedia({reducedMotion: "reduce"});
  expect(saved).not.toHaveProperty("queries");
  // The SSD note: visible once on each SSD page, wherever it is placed.
  await gotoResults(page);
  await chooseGraph(page, SSD);
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", SSD);
  await expect(page.getByText(note, {exact: true})).toBeVisible();
  expect(await occurrences(page, note)).toBe(1);
  await page.getByTestId("group-hard").click();
  expect(await occurrences(page, note)).toBe(1);
  await page.goto("/");
  const overviewNote = (await (await page.request.get("/api/overview")).json()).separate.find((e: {id: string}) => e.id === SSD).note;
  await expect(page.getByTestId("headline")).toBeVisible();
  expect(await occurrences(page, overviewNote)).toBe(0);

  // Live, with the engine state served by the test: SSD and its RAM sibling, one at a time.
  const experiments = [SSD_RAM, SSD].map(id => ({id, label: id === SSD ? SSD_LABEL : "MS MARCO 1M · Vamana"}));
  let loaded = SSD;
  await page.route("**/api/experiments", r => r.fulfill({json: {
    loaded, ready: [loaded], loading: null, queued: [], error: null, experiments,
    info: {experiment: loaded, k: 10, half_b_indices: [SSD_QUERY], capabilities: {
      walk: true, ...(loaded === SSD ? {storage: groups.meta.storage} : {})}},
  }}));
  await page.route("**/api/load", r => {
    loaded = r.request().postDataJSON().experiment;
    return r.fulfill({status: 202, json: {ready: [loaded], loading: null, queued: []}});
  });
  await page.route(`**/data/curated/${SSD}.json`, r => r.fulfill({status: 404, json: {}}));
  // The first live answer is held back until the page has switched to the RAM graph.
  let release!: () => void;
  const delayed = new Promise<void>(resolve => {release = resolve;});
  let lateSettled!: () => void;
  const lateAnswerSettled = new Promise<void>(resolve => {lateSettled = resolve;});
  let requests = 0;
  await page.route("**/api/query?**", async r => {
    if (++requests === 1) {
      await delayed;
      await r.fulfill({json: live}).catch(() => {});
      lateSettled();
    } else {
      await r.fulfill({json: live});
    }
  });
  const replays: string[] = [];
  page.on("request", r => { if (r.url().includes("/data/replays/")) replays.push(new URL(r.url()).pathname); });
  await gotoLive(page);
  await chooseGraph(page, SSD);
  await ready(page, "/live");
  await expect(page.getByText(note, {exact: true})).toBeVisible();
  expect(await occurrences(page, note)).toBe(1);
  await page.getByTestId("query-index").fill(String(SSD_QUERY));
  await page.getByTestId("query-index").press("Enter");
  await expect.poll(() => requests).toBe(1);
  await chooseGraph(page, SSD_RAM);
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-exp", SSD_RAM);
  release();
  await lateAnswerSettled;
  // The late SSD answer reaches nothing on the RAM graph's page.
  await expect(page.getByTestId("path-card")).toHaveCount(0);
  await expect(page.getByTestId("page-live")).not.toHaveAttribute("data-live", "ok");
  expect(await occurrences(page, note)).toBe(0);
  await chooseGraph(page, SSD);
  await ready(page, "/live");
  await submitIndex(page, SSD_QUERY);
  const path = page.getByTestId("path-card");
  await expect(path.getByTestId("path-chart")).toHaveAttribute("data-axis", "dist");
  await expect(path.getByTestId("path-chart")).toHaveAttribute("data-lines", "1");
  // Whole-query times: the chart counts distances; each method stop quotes the timed pass.
  await expect(path.getByTestId("whole-query-timing")).toBeVisible();
  const timed = live.methods.budget_beam.time;
  await expect(path.getByTestId("legend-budget_beam")).toContainText(`${(timed.median_ms * 1000).toFixed(1)} µs (timed, ${timed.runs} runs)`);
  await expect(path.getByTestId("path-disagree")).toHaveCount(0);
  expect(await occurrences(page, note)).toBe(1);
  await page.getByTestId("mode-dist").click();
  await expect(path.getByTestId("legend-budget_beam")).toContainText(`${live.methods.budget_beam.stop.dist.toLocaleString("en-US")} distances`);
  expect(requests).toBe(2);
  expect(replays).toEqual([]);
});

test("Results: K1-c SSD edge targets preserve out of range, missing interval and the supplied tie", async ({page}) => {
  const data = await doc(page, SSD);
  await gotoResults(page);
  await chooseGraph(page, SSD);
  const published = page.getByTestId("recorded-card");
  const row = published.getByTestId("speedup-row-budget_beam");
  const best = published.getByTestId("ssd-best-rule");
  await page.getByTestId("target-0.9").click();
  await expect(row).toContainText("Out of range");
  await expect(row).toHaveAttribute("data-value", "");
  const reason = data.targets["0.9"].recorded.vs_rule.reason;
  await expect(best).toContainText(`out of range · ${screenText(reason)}`);
  await page.getByTestId("target-0.92").click();
  await expect(row).toContainText("1.02×");
  await expect(row).toContainText("no interval");
  await expect(row).toContainText("unknown");
  await page.getByTestId("target-0.99").click();
  await expect(best.getByText("Best other rule · One-shot (LAET-style)", {exact: true})).toBeVisible();
  await expect(best).toContainText("0.97× [0.80–1.16] · tie");
});

test("Overview: no SSD card (UI-4); the gap it left is closed and the SSD stays on Results and Live", async ({page}) => {
  const overview = await (await page.request.get("/api/overview")).json();
  const ssd = overview.separate.find((item: {id: string}) => item.id === SSD);
  expect(overview.experiments).toHaveLength(4);
  expect(ssd.in_headline).toBe(false);  // the server's data is unchanged; the page does not show it
  await page.emulateMedia({reducedMotion: "reduce"});
  await page.goto("/");
  await expect(page.getByRole("combobox", {name: "Dataset and graph"})).toHaveCount(0);
  const headline = page.getByTestId("headline");
  await expect(headline.locator("tbody tr")).toHaveCount(overview.experiments.flatMap((e: {rows: unknown[]}) => e.rows).length);
  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.evaluate(() => window.scrollTo(0, 0));
    await expect(page.getByTestId(`overview-separate-${SSD}`)).toHaveCount(0);
    await expect(page.getByTestId("page-overview")).not.toContainText(SSD_LABEL);
    await expect(page.getByTestId("page-overview")).not.toContainText("SSD");
    expect(await occurrences(page, ssd.note)).toBe(0);
    // No hole: the chart card is the last card, its bottom the page body's last box.
    const cards = await page.getByTestId("page-overview").locator("section[data-box=card]").evaluateAll(nodes =>
      nodes.map(node => node.getAttribute("data-testid")));
    expect(cards).toEqual(["overview-intro", "headline", "overview-curves"]);
    const [head, curves] = await Promise.all([headline.boundingBox(), page.getByTestId("overview-curves").boundingBox()]);
    expect(curves!.y - (head!.y + head!.height)).toBeLessThan(40);
    expect(await page.locator("[data-box=table-scroll]").evaluateAll(els => els.every(el => el.scrollWidth <= el.clientWidth + 1))).toBe(true);
    expect(await overlaps(page)).toEqual([]);
  }
  // Elsewhere the SSD experiment is untouched: Results and Live still offer it.
  await page.getByTestId("nav-results").click();
  await page.getByTestId("graph").click();
  await expect(page.getByTestId(`graph-${SSD}`)).toContainText(SSD_LABEL);
  await page.keyboard.press("Escape");
  await page.getByTestId("nav-load-test").click();
  const load = page.getByTestId("page-load-test");
  await expect(load.getByRole("group", {name: "Dataset"}).getByRole("radio")).toHaveCount(2);
  await expect(load.getByRole("option", {name: SSD_LABEL})).toHaveCount(0);
});

test("Overview: the MS MARCO chart draws the three in-RAM graphs, with its sentence", async ({page}) => {
  const overview = await (await page.request.get("/api/overview")).json();
  await page.goto("/");
  const card = page.getByTestId("overview-curves");
  await expect(card.locator("header h2")).toHaveText("MS MARCO 1M (bge-small): time speedup at each recall target, by graph");
  const chart = card.getByTestId("graph-curves");
  await expect(chart.locator("svg")).toBeVisible();
  const legend = card.getByTestId("graph-curves-legend");
  await expect(legend.locator("[data-series]")).toHaveText(["HNSW", "NSG", "Vamana"]);
  await expect(legend).not.toContainText("SSD");
  expect(await legend.locator('[data-series="msmarco1m_vamana"] line').getAttribute("stroke-dasharray")).toBeNull();
  // Every point and interval is the server's copy of the pareto record; gaps and hollow points follow it.
  type Point = {target: number; status: string; time_speedup: [number, number | null, number | null]};
  const graphIds = ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"];
  const expected = overview.curves.filter((c: {id: string}) => graphIds.includes(c.id))
    .flatMap((c: {id: string; points: Point[]}) => c.points.filter(p => p.status === "recorded")
      .map(p => `${c.id}@${p.target.toFixed(2)}=${p.time_speedup[0].toFixed(4)}${p.time_speedup[1] === null ? ":hollow" : ""}`));
  expect((await chart.getAttribute("data-points"))!.split(",")).toEqual(expected);
  const point = (id: string, t: number) => overview.curves.find((c: {id: string}) => c.id === id).points.find((p: Point) => p.target === t);
  const r3 = (r: (number | null)[]) => r.map(v => v === null ? null : Number(v.toFixed(3)));
  expect(point("msmarco1m_vamana", 0.9).status).toBe("out of range");
  expect(r3(point("msmarco1m_vamana", 0.92).time_speedup)).toEqual([1.004, null, null]);
  expect(r3(point("msmarco1m_nsg", 0.99).time_speedup)).toEqual([0.987, null, null]);
  await expect(chart).toHaveAttribute("data-gaps", "0.90:Vamana: out of range");
  await expect(chart).toHaveAttribute("data-points", /msmarco1m_nsg@0\.99=0\.9869:hollow/);
  // The annotation has its own lane, directly aligned to the corresponding tick.
  const gap = card.getByTestId("graph-curves-annotations").locator('[data-gap="0.90:Vamana: out of range"]');
  await expect(gap).toHaveText("Vamana: out of range");
  const geometry = await card.evaluate(card => {
    const text = card.querySelector('[data-gap="0.90:Vamana: out of range"]')!.getBoundingClientRect();
    const tick = [...card.querySelectorAll('[aria-label="x-axis tick label"] text')].find(t => t.textContent === "0.90")!.getBoundingClientRect();
    const plot = card.querySelector('[data-testid="graph-curves"]')!.getBoundingClientRect();
    return {textMid: (text.left + text.right) / 2, tickMid: (tick.left + tick.right) / 2, textTop: text.top, plotBottom: plot.bottom};
  });
  expect(Math.abs(geometry.textMid - geometry.tickMid)).toBeLessThan(2);
  expect(geometry.textTop - geometry.plotBottom).toBeGreaterThanOrEqual(0);
  expect(geometry.textTop - geometry.plotBottom).toBeLessThan(14);
  await expect(card.getByTestId("graph-curves-sentence")).toHaveText(
    "On all three in-RAM graphs the speedup grows from 0.90 to 0.97 (from 0.92 on Vamana, out of range at 0.90) and peaks at 0.97 or 0.98; at 0.99 it falls.");
  // Graph colours are never a method's.
  const tokens = await page.evaluate(() => {
    const s = getComputedStyle(document.documentElement);
    return ["--graph-hnsw", "--graph-nsg", "--graph-vamana", "--accent", "--fixed", "--one-shot", "--recall-target", "--patience", "--authors", "--trace"]
      .map(v => s.getPropertyValue(v).trim());
  });
  expect(new Set(tokens).size).toBe(tokens.length);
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
  await gotoLive(page);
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
  // The stop quotes the timed pass (the table's median), not the instrumented whole-query probe.
  const bbTime = live.methods.budget_beam.time;
  await expect(path.getByTestId("legend-budget_beam")).toContainText(`${(bbTime.median_ms * 1000).toFixed(1)} µs (timed, ${bbTime.runs} runs)`);
  await expect(table.getByTestId("row-budget_beam").getByTestId("time-median")).toHaveText((bbTime.median_ms * 1000).toFixed(1));
  await expect(table).toContainText(live.timing_note);
  await expect(page.getByText(live.storage_note, {exact: true})).toBeVisible();
  expect(await occurrences(page, live.storage_note)).toBe(1);
  await walk.getByRole("button", {name: "Search walk"}).press("Enter");
  await expect(walk).toContainText("Untimed search walk in RAM.");
  await expect(walk.locator("canvas")).toHaveCount(2);
  await page.getByLabel(/Expansion step/).press("Home");
  await expect(page.getByLabel("Expansion step 0 of 1")).toBeFocused();

  for (const size of SIZES) {
    await page.setViewportSize(size);
    await page.evaluate(() => window.scrollTo(0, 0));
    await assertNoteWrap(page.getByTestId("query-picker"), live.storage_note);
    expect(await occurrences(page, live.storage_note)).toBe(1);
    for (const card of [path, table, walk, ranked]) await expect(card.getByTestId("storage-note")).toHaveCount(0);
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

// UI-4 -----------------------------------------------------------------------------------------

test("UI-4d Results: opens on NSG at 0.95, on load and on reload; one short line per group; no quiet-machine wording", async ({page}) => {
  expect(PAGE_DEFAULTS.results).toEqual({exp: "msmarco1m_nsg", target: "0.95"});
  const results = page.getByTestId("page-results");
  const expectDefault = async () => {
    await expect(results).toHaveAttribute("data-exp", "msmarco1m_nsg");
    await expect(results).toHaveAttribute("data-target", "0.95");
    await expect(page.getByTestId("graph")).toContainText("MS MARCO 1M · NSG");
    await expect(page.getByTestId("target-0.95")).toHaveAttribute("data-state", "on");
  };
  await page.goto("/results");
  await ready(page, "/results");
  await expectDefault();
  // Another choice lasts for the visit only: a reload opens on the default again.
  await chooseGraph(page, "msmarco1m");
  await page.getByTestId("target-0.97").click();
  await expect(results).toHaveAttribute("data-exp", "msmarco1m");
  await expect(results).toHaveAttribute("data-target", "0.97");
  await page.reload();
  await ready(page, "/results");
  await expectDefault();

  const groups = ["all", "hard", "later_stop", "loss", "easy", "typical"];
  const outcome = ["hard", "later_stop", "loss", "typical"];
  for (const group of groups) {
    const button = page.getByTestId(`group-${group}`);
    if (await button.count() === 0) continue;
    await button.click();
    await expect(results).toHaveAttribute("data-group", group);
    const line = (await page.getByTestId("group-line").innerText()).trim();
    expect(line.split(/\s+/).length, line).toBeLessThanOrEqual(16);
    // The shared outcome line, once and only under outcome groups; no other note.
    if (outcome.includes(group)) {
      await expect(page.getByTestId("group-note")).toHaveText("Groups are chosen by outcome; ratios describe these queries, not a kind of query.");
    } else {
      await expect(page.getByTestId("group-note")).toHaveCount(0);
    }
    const text = await results.innerText();
    expect(text).not.toMatch(/quiet-machine|DECISIONS 72|separate run from bge-small|Ratios are against each record|Counted replays/i);
    expect(text).not.toMatch(/Each point is that method|A hollow marker with no bar|One-shot, best tuned variant: 0\.9\d/);
  }
  const titles = await results.locator("[title], [aria-label]").evaluateAll(nodes =>
    nodes.map(n => `${n.getAttribute("title") ?? ""} ${n.getAttribute("aria-label") ?? ""}`));
  expect(titles.filter(t => /quiet-machine/i.test(t))).toEqual([]);
});

test("UI-4c Live: opens on HNSW at 0.97 on load and reload, apart from Results; Hard and Easy pin #2754 and #4919 from their groups", async ({page}) => {
  expect(PAGE_DEFAULTS.live).toEqual({exp: "msmarco1m", target: "0.97"});
  expect(PAGE_DEFAULTS.results).toEqual({exp: "msmarco1m_nsg", target: "0.95"});
  const live = page.getByTestId("page-live");
  const expectDefault = async () => {
    await expect(live).toHaveAttribute("data-exp", "msmarco1m");
    await expect(live).toHaveAttribute("data-target", "0.97");
    await expect(page.getByTestId("graph")).toContainText("MS MARCO 1M · HNSW");
    await expect(page.getByTestId("target-0.97")).toHaveAttribute("data-state", "on");
  };
  await page.goto("/live");
  await ready(page, "/live");
  await expectDefault();
  await expect(page.getByTestId("footer")).toHaveCount(0);
  await expect(live).not.toContainText("Live on this laptop: warm caches");
  // Each page keeps its own choice for the visit; a reload opens on the page's default.
  await page.getByTestId("target-0.95").click();
  await expect(live).toHaveAttribute("data-target", "0.95");
  await page.getByTestId("nav-results").click();
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-target", "0.95");
  await page.getByTestId("target-0.92").click();
  await page.getByTestId("nav-live").click();
  await expect(live).toHaveAttribute("data-target", "0.95");
  await page.reload();
  await ready(page, "/live");
  await expectDefault();
  // UI-4d: after the reload Results opens on its own default (NSG 0.95), Live stays HNSW 0.97.
  await page.getByTestId("nav-results").click();
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-exp", "msmarco1m_nsg");
  await expect(page.getByTestId("page-results")).toHaveAttribute("data-target", "0.95");
  await page.getByTestId("nav-live").click();
  await expectDefault();

  const groups = await (await page.request.get("/data/groups/msmarco1m.json")).json();
  const curated = (await (await page.request.get("/data/curated/msmarco1m.json")).json()).targets["0.97"];
  const sample = page.getByLabel("Sample", {exact: true}), difficulty = page.getByLabel("Difficulty");
  const options = sample.locator('option[value]:not([value=""])');
  const values = () => options.evaluateAll(nodes => nodes.map(o => Number((o as HTMLOptionElement).value)));
  // #2754 is a Hard member at 0.97 but not one of the 25 curated Hard samples: it is pinned
  // before them (26 entries, none removed, their order kept). #4919 is a curated Easy sample:
  // it moves to the top without a duplicate.
  expect(groups.targets["0.97"].groups.hard.members).toContain(2754);
  expect(curated.groups.hard.ids).toHaveLength(25);
  expect(curated.groups.hard.ids).not.toContain(2754);
  expect(groups.targets["0.97"].groups.easy.members).toContain(4919);
  for (const [filter, key, id] of [["hard", "hard", 2754], ["easy", "easy", 4919]] as const) {
    expect(groups.query_text[id].trim().toLowerCase()).toBe(LIVE_FIRST_SAMPLE[filter]);
    await difficulty.selectOption(filter);
    await expect(sample).toHaveValue(String(id));
    await expect(options.first()).toHaveText(LIVE_FIRST_SAMPLE[filter]!);
    await expect.poll(values).toEqual(firstOf(curated.groups[key].ids, id));
    await expect(page.getByTestId("query-index")).toHaveValue(groups.query_text[id]);
  }
  await expect.poll(async () => (await values()).length).toBe(curated.groups.easy.ids.length);
  await difficulty.selectOption("hard");
  await expect.poll(async () => (await values()).length).toBe(26);
  // Other categories keep their order and select nothing.
  await difficulty.selectOption("typical");
  await expect(sample).toHaveValue("");
  await expect.poll(values).toEqual(curated.groups.typical_savings.ids);

  // No pin where the query is not a member: #2754 is not Hard at 0.98 on HNSW, nor at 0.97 on NSG.
  for (const [exp, target] of [["msmarco1m", "0.98"], ["msmarco1m_nsg", "0.97"]]) {
    const g = await (await page.request.get(`/data/groups/${exp}.json`)).json();
    expect(g.targets[target].groups.hard.members, `${exp} ${target}`).not.toContain(2754);
    const c = (await (await page.request.get(`/data/curated/${exp}.json`)).json()).targets[target];
    if (exp !== "msmarco1m") await chooseGraph(page, exp);
    await page.getByTestId(`target-${target}`).click();
    await expect(live).toHaveAttribute("data-target", target);
    await difficulty.selectOption("all");
    await difficulty.selectOption("hard");
    await expect.poll(values).toEqual(c.groups.hard.ids);
    await expect(sample).toHaveValue("");
  }
});

test("UI-4c Live: no Easy pin when the groups file does not count #4919 as an Easy member", async ({page}) => {
  await page.route("**/data/groups/msmarco1m.json", async route => {
    const data = await (await route.fetch()).json();
    const easy = data.targets["0.97"].groups.easy;
    data.targets["0.97"].groups.easy = {...easy, members: easy.members.filter((id: number) => id !== 4919), count: easy.count - 1};
    await route.fulfill({json: data});
  });
  const curated = (await (await page.request.get("/data/curated/msmarco1m.json")).json()).targets["0.97"];
  await page.goto("/live");
  await expect(page.getByTestId("page-live")).toHaveAttribute("data-target", "0.97");
  const sample = page.getByLabel("Sample", {exact: true});
  await page.getByLabel("Difficulty").selectOption("easy");
  await expect.poll(() => sample.locator('option[value]:not([value=""])').evaluateAll(nodes =>
    nodes.map(o => Number((o as HTMLOptionElement).value)))).toEqual(curated.groups.easy.ids);
  await expect(sample).toHaveValue("");
  await page.getByLabel("Difficulty").selectOption("hard");
  await expect(sample).toHaveValue("2754");
});

/** Each column's text edge against its header's: right edges for numbers, left for the rest. */
async function columnOffsets(table: Locator) {
  return table.evaluate(el => {
    const edge = (node: Element, right: boolean) => {
      const target = node.querySelector("[data-testid=passage-text]") ?? node.querySelector("span.pl-6") ?? node;
      const range = document.createRange();
      range.selectNodeContents(target);
      const rects = [...range.getClientRects()].filter(r => r.width > 0);
      if (!rects.length) return null;
      return right ? Math.max(...rects.map(r => r.right)) : Math.min(...rects.map(r => r.left));
    };
    const heads = [...el.querySelectorAll("thead th")];
    return heads.map((th, col) => {
      const right = th.classList.contains("num");
      const head = edge(th.querySelector("span.pl-6") ?? th, right)!;
      const cells = [...el.querySelectorAll(`tbody tr`)].map(tr => tr.children[col]);
      const offsets = cells.map(td => { const x = edge(td, right); return x === null ? 0 : x - head; });
      const numeric = cells.every(td => td.classList.contains("num") === right) &&
        (!right || cells.every(td => getComputedStyle(td).fontVariantNumeric.includes("tabular-nums")));
      return {head: th.textContent, right, numeric, worst: Math.max(...offsets.map(Math.abs))};
    });
  });
}

test("UI-4 Live: the search walk opens at step 0 with L in the corner; the results tables align with their headers", async ({page}) => {
  await page.emulateMedia({reducedMotion: "reduce"});
  for (const size of [{width: 1920, height: 1080}, {width: 1440, height: 900}]) {
    await page.setViewportSize(size);
    await page.goto("/live");
    await expect(page.getByTestId("page-live")).toHaveAttribute("data-target", "0.97");
    await submitIndex(page, 2754);
    const card = page.getByTestId("search-walk");
    await card.getByRole("button", {name: "Search walk"}).click();
    const slider = card.getByRole("slider");
    await expect(slider).toHaveValue("0");
    for (const method of ["budget_beam", "fixed_matched"]) {
      const figure = card.getByTestId(`walk-${method}`), canvas = figure.locator("canvas");
      await expect(canvas).toHaveAttribute("data-step", "0");
      await expect(canvas).toHaveAttribute("data-list-size", /^\d+$/);
      await expect(canvas).toHaveAttribute("aria-label", /, L \d+$/);
      await expect(figure).toContainText(/Not started · step 0 · [\d,]+ distances? · \d+\/10 hits/);
      await expect(figure).toContainText("No results yet.");
      await expect(figure.getByTestId("walk-ranked-ids")).toHaveCount(0);
    }
    // The L label is drawn on the canvas, below the nodes: its pixels are present at step 0.
    const lit = await card.getByTestId("walk-budget_beam").locator("canvas").evaluate((canvas: HTMLCanvasElement) => {
      const ctx = canvas.getContext("2d")!;
      const {data} = ctx.getImageData(canvas.width - 200, canvas.height - 100, 172, 72);
      let n = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 0) n++;
      return n;
    });
    expect(lit).toBeGreaterThan(200);
    // UI-4c: the label's digits are at most 2.5× the caption's digit height (about 1.8× here),
    // the same in both panels, with equal right and bottom insets (about 16 px at 1920), and no
    // node of this walk falls under it.
    const walk = await (await page.request.get("/api/walk?exp=msmarco1m&target=0.97&query=2754&methods=budget_beam,fixed_matched")).json();
    const projected = [walk.query, ...walk.nodes] as {x: number; y: number}[];
    const xs = projected.map(p => p.x), ys = projected.map(p => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const scale = Math.min(604 / (maxX - minX), 264 / (maxY - minY));
    const points = projected.map(p => [320 + (p.x - (minX + maxX) / 2) * scale, 150 - (p.y - (minY + maxY) / 2) * scale]);
    const labels: number[] = [];
    for (const method of ["budget_beam", "fixed_matched"]) {
      const figure = card.getByTestId(`walk-${method}`);
      const m = await figure.evaluate(el => {
        const canvas = el.querySelector("canvas")!, caption = el.querySelector("p")!;
        const box = canvas.dataset.lBox!.split(",").map(Number), k = canvas.clientWidth / 640;
        const ctx = document.createElement("canvas").getContext("2d")!, cs = getComputedStyle(caption);
        ctx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
        const digits = ctx.measureText("0123456789");
        return {box, label: (box[3] - box[1]) * k, caption: digits.actualBoundingBoxAscent + digits.actualBoundingBoxDescent,
          right: (640 - box[2]) * k, bottom: (300 - box[3]) * k};
      });
      expect(m.label / m.caption, `${method} at ${size.width}: label vs caption`).toBeLessThanOrEqual(2.5);
      expect(m.label / m.caption).toBeGreaterThanOrEqual(1.3);
      expect(Math.abs(m.right - m.bottom), `${method}: insets ${m.right} / ${m.bottom}`).toBeLessThanOrEqual(1);
      if (size.width === 1920) {
        expect(m.right).toBeGreaterThanOrEqual(12);
        expect(m.right).toBeLessThanOrEqual(20);
      }
      const [x0, y0, x1, y1] = m.box;
      expect(points.filter(([x, y]) => x + 7 > x0 && x - 7 < x1 && y + 7 > y0 && y - 7 < y1), `${method}: nodes under L`).toEqual([]);
      labels.push(m.label);
    }
    expect(Math.abs(labels[0] - labels[1])).toBeLessThan(1);
    const before = await card.getByTestId("walk-budget_beam").locator("canvas").getAttribute("data-list-size");
    await slider.press("End");
    await expect(card.getByTestId("walk-budget_beam").locator("canvas")).not.toHaveAttribute("data-list-size", before!);
    await expect(card.getByTestId("walk-budget_beam").locator("canvas")).toHaveAttribute("data-step", /^[1-9]\d*$/);

    const ranked = page.getByTestId("ranked-results");
    await ranked.getByRole("button", {name: "Ranked results", exact: true}).click();
    await ranked.locator("details summary").click();
    for (const id of ["ranked-table", "exact-table"]) {
      const columns = await columnOffsets(ranked.getByTestId(id));
      expect(columns.length).toBeGreaterThanOrEqual(4);
      for (const column of columns) {
        expect(column.worst, `${id} at ${size.width}: ${column.head}`).toBeLessThanOrEqual(2);
        expect(column.numeric, `${id}: ${column.head} numbers right-aligned in tabular figures`).toBe(true);
      }
      expect(columns.filter(c => c.right).map(c => c.head)).toEqual(["Rank", "Base row ID", "Squared L2"]);
    }
    await page.evaluate(() => window.scrollTo(0, 0));
    expect(await overlaps(page)).toEqual([]);
  }
});

test("UI-4b Overview: the headline table spans the card, equal gaps, aligned headers, a full-width last divider", async ({page}) => {
  mkdirSync(SHOTS, {recursive: true});
  for (const size of [{width: 1920, height: 1080}, {width: 1440, height: 900}, {width: 1280, height: 720}, {width: 1000, height: 720}]) {
    await page.setViewportSize(size);
    await page.goto("/");
    const headline = page.getByTestId("headline");
    await expect(headline.locator("tbody tr")).toHaveCount(8);
    await page.evaluate(() => document.fonts.ready);
    await expect(headline.locator("table")).toHaveAttribute("data-gap", /^\d+$/);
    const m = await headline.evaluate(card => {
      const scroll = card.querySelector<HTMLElement>("[data-box=table-scroll]")!;
      const table = scroll.querySelector("table")!;
      const heads = [...table.querySelectorAll("thead th")];
      const range = document.createRange();
      const text = (el: Element) => { range.selectNodeContents(el); return range.getBoundingClientRect(); };
      const cols = heads.map(th => ({box: th.getBoundingClientRect(), right: th.classList.contains("num"),
        head: text(th), left: Infinity, end: -Infinity, worst: 0}));
      for (const cell of table.querySelectorAll("tbody td")) {
        const t = text(cell);
        if (!t.width) continue;
        const b = cell.getBoundingClientRect(), mid = (b.left + b.right) / 2;
        const col = cols.find(c => mid >= c.box.left && mid <= c.box.right)!;
        col.left = Math.min(col.left, t.left, col.head.left);
        col.end = Math.max(col.end, t.right, col.head.right);
        const off = col.right ? t.right - col.head.right : t.left - col.head.left;
        col.worst = Math.max(col.worst, Math.abs(off));
        if (col.right && !getComputedStyle(cell).fontVariantNumeric.includes("tabular-nums")) col.worst = 99;
      }
      const rows = [...table.querySelectorAll("tbody tr")];
      const last = rows.at(-1)!, lastGroup = rows.at(-2)!;
      const divider = [...lastGroup.querySelectorAll("td[data-testid=headline-graph]"), ...last.querySelectorAll("td")]
        .filter(td => parseFloat(getComputedStyle(td).borderBottomWidth) >= 1).map(td => td.getBoundingClientRect());
      return {
        table: table.getBoundingClientRect().width, inner: scroll.clientWidth, scrolls: scroll.scrollWidth > scroll.clientWidth + 1,
        gaps: cols.slice(1).map((c, i) => c.left - cols[i].end),
        align: cols.map(c => ({head: c.head.width ? heads[cols.indexOf(c)].textContent : "", worst: c.worst})),
        alignments: heads.map(th => getComputedStyle(th).textAlign),
        divider: Math.max(...divider.map(r => r.right)) - Math.min(...divider.map(r => r.left)),
      };
    });
    const at = `${size.width} x ${size.height}`;
    expect(m.gaps, at).toHaveLength(8);
    expect(Math.max(...m.gaps) - Math.min(...m.gaps), `${at}: gaps ${m.gaps.map(g => g.toFixed(1))}`).toBeLessThanOrEqual(4);
    expect(Math.min(...m.gaps), at).toBeGreaterThanOrEqual(19);
    if (m.scrolls) expect(size.width, `${at}: only a narrow window scrolls`).toBeLessThan(1280);
    else expect(m.table, `${at}: table spans the card`).toBeGreaterThanOrEqual(0.98 * m.inner);
    for (const c of m.align) expect(c.worst, `${at}: ${c.head} cells under their header`).toBeLessThanOrEqual(2);
    expect(m.alignments).toEqual(["left", "right", "right", "right", "right", "right", "left", "right", "right"]);
    expect(Math.abs(m.divider - m.table), `${at}: last divider`).toBeLessThanOrEqual(1);
    expect(await overlaps(page), at).toEqual([]);
    if (size.width >= 1440) await page.screenshot({path: join(SHOTS, `overview_ui4b_${size.width}x${size.height}.png`), fullPage: true});
  }
});
