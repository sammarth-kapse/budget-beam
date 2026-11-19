// End-to-end checks of the demo screen against the real exports in $BUDGET_BEAM_DATA/demo.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const FOOTER = "Counts on screen are replays of held-out queries at half-A knobs, fixed ef matched in " +
  "recall. No time is measured live.";
const SHOTS = join(process.env.BUDGET_BEAM_DATA ?? "data", "demo", "shots");

async function open(page: Page): Promise<string[]> {
  const fetched: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/data/")) fetched.push(r.url()); });
  await page.goto("/");
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "msmarco1m");
  return fetched;
}

async function doc(page: Page, exp: string) {
  const res = await page.request.get(`/data/${exp}.json`);
  return res.json();
}

test("opens on msmarco1m at 0.95 with the permanent footer", async ({ page }) => {
  await open(page);
  await expect(page.getByTestId("screen")).toHaveAttribute("data-target", "0.95");
  await expect(page.getByTestId("footer")).toHaveText(FOOTER);
  for (const key of ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"]) {
    await expect(page.getByTestId(`target-${key}`)).toBeVisible();
  }
  await expect(page.getByTestId("marker-fixed")).toBeVisible();
  await expect(page.getByTestId("marker-bb")).toBeVisible();
  await expect(page.getByTestId("oracle-tick")).toBeAttached();
  await expect(page.getByTestId("marker-oneshot")).toHaveCount(0);  // O: off by default
  await page.keyboard.press("o");
  await expect(page.getByTestId("marker-oneshot")).toBeAttached();
});

test("T, H, L and E show the exported picks", async ({ page }) => {
  await open(page);
  const d = await doc(page, "msmarco1m");
  const picks = d.targets["0.95"].picks;
  for (const [key, name] of [["t", "typical_matched"], ["h", "hard_median"], ["l", "loss_matched"], ["e", "easy"]]) {
    await page.keyboard.press(key);
    const screen = page.getByTestId("screen");
    await expect(screen).toHaveAttribute("data-pick", name);
    await expect(screen).toHaveAttribute("data-position", String(picks[name].position));
    await expect(page.getByTestId("query-line")).toContainText(`#${picks[name].test_index}`);
  }
});

test("targets 1-6 move the markers on the same query without reloading data", async ({ page }) => {
  const fetched = await open(page);
  await page.keyboard.press("h");
  const position = await page.getByTestId("screen").getAttribute("data-position");
  const before = fetched.length;
  const xs = new Set<string>();
  for (const [i, key] of ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"].entries()) {
    await page.keyboard.press(String(i + 1));
    await expect(page.getByTestId("screen")).toHaveAttribute("data-target", key);
    await expect(page.getByTestId("screen")).toHaveAttribute("data-position", position!);
    xs.add((await page.getByTestId("marker-bb").getAttribute("data-x"))!);
    const style = await page.getByTestId("marker-bb").evaluate((el) => getComputedStyle(el).transitionDuration);
    expect(style).toBe("0.15s");
  }
  expect(xs.size).toBeGreaterThan(1);
  expect(fetched.length).toBe(before);
});

test("a loss is drawn in the loss style", async ({ page }) => {
  await open(page);
  const d = await doc(page, "msmarco1m");
  await page.keyboard.press("l");
  const band = page.getByTestId("band");
  await expect(band).toHaveAttribute("data-style", "loss");
  await expect(band).toContainText("LOSS:");
  const entry = d.queries[d.targets["0.95"].picks.loss_matched.position].rules["0.95"];
  expect(entry.budget_beam.loss_vs_matched).toBe(true);
  await expect(page.locator("[data-testid=scatter] [data-loss='1']")).toHaveCount(d.targets["0.95"].fixed_matched.losses);
  await page.keyboard.press("t");
  await expect(page.getByTestId("band")).toHaveAttribute("data-style", "saved");
  await expect(page.getByTestId("band")).toContainText("saved");
});

test("GIST1M at 0.98 shows the out-of-range cards and no markers", async ({ page }) => {
  await open(page);
  await page.keyboard.press("g");
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "gist1m");
  await page.keyboard.press("5");
  const d = await doc(page, "gist1m");
  const max = d.targets["0.98"].knobs.budget_beam.recall_range_half_a[1].toFixed(4);
  await expect(page.getByTestId("card-bb")).toHaveAttribute("data-out", "1");
  await expect(page.getByTestId("card-bb")).toContainText(`out of range (max ${max})`);
  await expect(page.getByTestId("card-fixed")).toContainText("out of range (max");
  await expect(page.getByTestId("marker-bb")).toHaveCount(0);
  await expect(page.getByTestId("marker-fixed")).toHaveCount(0);
  await expect(page.getByTestId("footer")).toHaveText(FOOTER);
});

test("R draws the same seeded sequence every time", async ({ page }) => {
  await open(page);
  const seen: string[] = [];
  for (let i = 0; i < 3; i++) {
    await page.keyboard.press("r");
    seen.push((await page.getByTestId("screen").getAttribute("data-position"))!);
  }
  await page.reload();
  await expect(page.getByTestId("screen")).toHaveAttribute("data-exp", "msmarco1m");
  for (const expected of seen) {
    await page.keyboard.press("r");
    await expect(page.getByTestId("screen")).toHaveAttribute("data-position", expected);
  }
});

test("screenshots of T, H and L at 0.95 on msmarco1m", async ({ page }) => {
  mkdirSync(SHOTS, { recursive: true });
  await open(page);
  for (const [key, name] of [["t", "typical"], ["h", "hard_median"], ["l", "loss"]]) {
    await page.keyboard.press(key);
    await page.waitForTimeout(250);  // let the 150 ms marker move finish
    await page.screenshot({ path: join(SHOTS, `msmarco1m_0.95_${name}.png`) });
  }
});
