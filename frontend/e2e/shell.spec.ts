import { expect, test, type Page } from "@playwright/test";

/** The shell against the real server: the artboard's measurements and the tab
 * rules, over a project whose pipeline has been run. */

async function open(page: Page) {
  await page.goto("/?token=e2e-token");
  await expect(page.getByText("Tecator meat study")).toBeVisible();
}

/** The numbers in design/canvas/Main.dc.html. They are the design of record,
 * so a shell that drifts from them is wrong even if it looks fine. */
test("the regions carry the artboard's measurements", async ({ page }) => {
  await open(page);
  const height = (locator: string) => page.locator(locator).first().boundingBox();

  expect((await height(".tbar"))?.height).toBe(40);
  expect((await height(".side"))?.width).toBe(248);
  expect((await height(".tabs"))?.height).toBe(34);
  expect((await height(".insp"))?.width).toBe(292);
  expect((await height(".status"))?.height).toBe(28);
});

/** #410: the handle resizes the wrapper; the panel inside must follow it, or
 * widening leaves an empty band and narrowing clips the panel. */
test("each panel fills its wrapper as its handle drags wider and narrower", async ({ page }) => {
  await open(page);
  const cases = [
    { panel: ".side", grip: "Resize outline", step: 120 },
    { panel: ".insp", grip: "Resize inspector", step: -120 },
  ];
  for (const { panel, grip, step } of cases) {
    const handle = page.getByRole("separator", { name: grip });
    for (const delta of [step, -2 * step]) {
      const box = await handle.boundingBox();
      if (!box) throw new Error(`no ${grip} handle`);
      const x = box.x + box.width / 2;
      const y = box.y + box.height / 2;
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x + delta, y, { steps: 5 });
      await page.mouse.up();
      const inner = await page.locator(panel).first().boundingBox();
      const wrapper = await page.locator(panel).first().locator("xpath=../..").boundingBox();
      expect(inner?.width).toBeCloseTo(wrapper?.width ?? -1, 0);
      expect(inner?.x).toBeCloseTo(wrapper?.x ?? -1, 0);
    }
  }
});

test("the outline previews into one transient tab and pins on a double click", async ({ page }) => {
  await open(page);
  const outline = page.getByRole("complementary", { name: "Project outline" });

  await outline.getByRole("button", { name: /^SNV/ }).first().click();
  const tabs = page.getByRole("tab");
  await expect(tabs).toHaveCount(1);
  // The transient style is on the tab's frame, which holds the tab and its close.
  await expect(page.locator(".tab").first()).toHaveClass(/tr/);

  // A second preview replaces the first rather than adding to it.
  await outline.getByRole("button", { name: /MSC/ }).first().click();
  await expect(tabs).toHaveCount(1);

  await outline.getByRole("button", { name: /MSC/ }).first().dblclick();
  await expect(page.locator(".tab").first()).not.toHaveClass(/tr/);
  await outline.getByRole("button", { name: /^SNV/ }).first().click();
  await expect(tabs).toHaveCount(2);
});

test("tabs close, split and overflow into a searchable menu", async ({ page }) => {
  // Opening tabs is the setup, not the claim, and each one mounts a screen.
  // #168: opening every outline button inside the default 30 s budget timed
  // out on the macOS runner twice, so this opens only until the strip
  // overflows and carries a budget sized for a slow machine.
  test.setTimeout(120_000);
  await open(page);
  const outline = page.getByRole("complementary", { name: "Project outline" });
  // The rows themselves, not their rename and delete actions (#414).
  const rows = outline.locator(".srow");
  const count = await rows.count();
  const overflow = page.getByRole("button", { name: /more tabs/ });

  for (let index = 0; index < count; index += 1) {
    await rows.nth(index).dblclick();
    if (await overflow.isVisible()) break;
  }
  await expect(overflow).toBeVisible();

  await overflow.click();
  const menu = page.locator(".omenu button");
  const hidden = await menu.count();
  expect(hidden).toBeGreaterThan(0);

  // Which tabs are clipped depends on how wide their titles render, so the
  // search term is taken from the menu rather than assumed: what is being
  // tested is that typing narrows it, not which tab happened to overflow.
  const first = (await menu.first().innerText()).trim();
  await page.getByRole("textbox", { name: "Search tabs" }).fill(first);
  await expect(menu).toHaveCount(await page.locator(".omenu button").count());
  expect(await menu.count()).toBeLessThanOrEqual(hidden);
  await expect(menu.first()).toContainText(first);

  await page.getByRole("textbox", { name: "Search tabs" }).fill("no such tab");
  await expect(menu).toHaveCount(0);
  await expect(page.getByText("Nothing matches.")).toBeVisible();

  await page.getByRole("textbox", { name: "Search tabs" }).fill(first);
  await menu.first().click();

  await page.getByRole("button", { name: "Split view" }).click();
  await expect(page.locator(".split .pane")).toHaveCount(2);

  const before = await page.getByRole("tab").count();
  // #421: the close is beside its tab, hidden from the accessibility tree.
  await page.locator(".tab").first().locator(".tabx").click();
  await expect(page.getByRole("tab")).toHaveCount(before - 1);
});

/* A run that advances and cancels needs work to do, and every array in this
 * project is already on disk - a run here hits the cache and is over before a
 * second frame renders. That test lives in `runs.spec.ts`, against the project
 * seeded with nothing computed. */

test("both themes are the artboard's palettes", async ({ page }) => {
  await open(page);
  const accent = () =>
    page.evaluate(() => getComputedStyle(document.querySelector(".app")!).getPropertyValue("--accent").trim());

  expect((await accent()).toUpperCase()).toBe("#0B6B62");
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  expect((await accent()).toUpperCase()).toBe("#54BFAB");
});

/** #412: a moon offers the dark theme, a sun the light, named for what it does. */
test("the theme toggle is an icon named for the theme it switches to", async ({ page }) => {
  await open(page);
  const app = page.locator(".app");
  await expect(app).toHaveClass(/\bt-light\b/);
  const toDark = page.getByRole("button", { name: "Switch to dark theme" });
  await expect(toDark).toHaveAttribute("title", "Switch to dark theme");
  await expect(toDark.locator("svg")).toHaveCount(1);
  await toDark.click();
  await expect(app).toHaveClass(/\bt-dark\b/);
  const toLight = page.getByRole("button", { name: "Switch to light theme" });
  await expect(toLight).toHaveAttribute("title", "Switch to light theme");
  await toLight.click();
  await expect(app).toHaveClass(/\bt-light\b/);
  // The same height as the header's other buttons.
  const height = async (name: string) =>
    (await page.getByRole("button", { name }).boundingBox())?.height;
  expect(await height("Switch to dark theme")).toBe(await height("Import…"));
});

test("without a token the shell says so, rather than loading forever", async ({ page }) => {
  // The launch URL carries the token once. Opening the bare address - which a
  // browser's autocomplete does readily - has to say what happened.
  await page.goto("/");

  const notice = page.getByTestId("cannot-load");
  await expect(notice).toBeVisible();
  await expect(notice).toContainText("401 · UNAUTHORIZED");
  await expect(notice).toContainText("Not authenticated");
  await expect(notice).toContainText("?token=");
  await expect(notice).not.toContainText("Traceback");

  // The application chrome stays: this is a window, not a failed browser tab.
  await expect(page.locator(".tbar")).toBeVisible();
  await expect(page.getByText("Loading…")).toHaveCount(0);
});

test("a server that is not answering is told apart from one that refuses", async ({ page }) => {
  await page.route("**/api/**", (route) => route.abort());
  await page.goto("/?token=e2e-token");

  const notice = page.getByTestId("cannot-load");
  await expect(notice).toBeVisible();
  await expect(notice).toContainText("NO RESPONSE");
  await expect(notice).toContainText("not answering");
});

/** A stylesheet that fails to arrive leaves an unstyled page whose regions
 * have no size. The Windows runner lost one to ERR_NO_BUFFER_SPACE twice (#255);
 * the page now reloads once when a bundle asset fails. */
test("a bundle asset that fails to load is fetched again by one reload", async ({ page }) => {
  let failed = false;
  await page.route("**/assets/*.css", (route) => {
    if (failed) return route.continue();
    failed = true;
    return route.abort("failed");
  });
  await open(page);
  expect(failed).toBe(true);
  expect((await page.locator(".tbar").boundingBox())?.height).toBe(40);
});

/** #351. On a Windows runner one loopback request failed with
 * `net::ERR_NO_BUFFER_SPACE`, and the shell put "the server is not answering"
 * over a server that was answering everything else. A read that fails before
 * any response is tried again, so a single failure leaves no trace. */
test("one read that fails at the network is tried again, not reported as a dead server", async ({
  page,
}) => {
  let failed = false;
  await page.route("**/api/projects", (route) => {
    if (failed) return route.continue();
    failed = true;
    return route.abort("failed");
  });
  await open(page);
  expect(failed).toBe(true);
  await expect(page.getByText("The workbench server is not answering")).toHaveCount(0);
});

/** #413: theme, both widths, both collapsed states and the open tabs survive a
 * reload; a stored tab whose node has gone does not come back. */
test("the layout and theme are as left after a reload", async ({ page }) => {
  await open(page);
  const outline = page.getByRole("complementary", { name: "Project outline" });
  const width = async (panel: string) =>
    Math.round((await page.locator(panel).first().boundingBox())?.width ?? -1);
  const drag = async (grip: string, delta: number) => {
    const box = (await page.getByRole("separator", { name: grip }).boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + delta, box.y + box.height / 2, { steps: 5 });
    await page.mouse.up();
  };

  await drag("Resize outline", 80);
  await drag("Resize inspector", -60);
  const side = await width(".side");
  const insp = await width(".insp");
  expect(side).toBeGreaterThan(248);
  expect(insp).toBeGreaterThan(292);
  await outline.getByRole("button", { name: /^SNV/ }).first().dblclick();
  await outline.getByRole("button", { name: /MSC/ }).first().dblclick();
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  const tabs = await page.getByRole("tab").allInnerTexts();
  expect(tabs.length).toBe(2);

  await page.reload();
  await expect(page.locator(".app")).toHaveClass(/\bt-dark\b/);
  await expect(page.getByRole("tab")).toHaveCount(2);
  expect(await page.getByRole("tab").allInnerTexts()).toEqual(tabs);
  await expect(page.getByRole("tab").nth(1)).toHaveAttribute("aria-selected", "true");
  expect(await width(".side")).toBe(side);
  expect(await width(".insp")).toBe(insp);

  await page.getByRole("button", { name: "Outline", exact: true }).click();
  await page.getByRole("button", { name: "Inspector", exact: true }).click();
  await expect(page.locator(".side.rail")).toHaveCount(1);
  await expect(page.locator(".insp.rail")).toHaveCount(1);
  await page.reload();
  await expect(page.getByRole("tab")).toHaveCount(2);
  await expect(page.locator(".side.rail")).toHaveCount(1);
  await expect(page.locator(".insp.rail")).toHaveCount(1);

  // A tab for a node the pipeline no longer has, as a deletion elsewhere
  // would leave it: dropped, and the rest still open.
  await page.evaluate(() => {
    const key = Object.keys(localStorage).find((name) => name.endsWith(":tabs"))!;
    const stored = JSON.parse(localStorage.getItem(key)!);
    stored.tabs.push({ id: "deleted_node", kind: "results", title: "PLS 9 LV · gone", transient: false });
    stored.activeId = "deleted_node";
    localStorage.setItem(key, JSON.stringify(stored));
  });
  await page.reload();
  await expect(page.getByRole("tab")).toHaveCount(2);
  await expect(page.getByRole("tab", { name: /gone/ })).toHaveCount(0);
});

test("a tab opened while the project is still loading stays open (#451)", async ({ page }) => {
  // The stored tabs are restored once the models list arrives; hold it back
  // until a tab has been opened, as a quick first click does.
  let release!: () => void;
  const held = new Promise<void>((resolve) => (release = resolve));
  // The project's own record too: the tabs' storage key comes from it.
  for (const url of ["**/api/models", "**/api/projects"]) {
    await page.route(url, async (route) => {
      await held;
      await route.continue();
    });
  }
  await page.goto("/?token=e2e-token");
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(page.getByTestId("pipeline-canvas")).toBeVisible();

  const models = page.waitForResponse("**/api/models");
  release();
  await models;
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
  await expect(page.getByTestId("pipeline-canvas")).toBeVisible();
});
