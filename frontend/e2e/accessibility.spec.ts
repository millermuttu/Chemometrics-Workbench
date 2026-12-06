import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

/** #421: axe over every screen, in both themes, at serious or critical. On
 * the seeded project; nothing here changes it. */

const SERIOUS = new Set(["serious", "critical"]);

async function violations(page: Page, screen: string): Promise<string[]> {
  // Plotly's own SVG and React Flow's minimap are third-party drawings, not
  // controls; their text is checked where this app writes it.
  const result = await new AxeBuilder({ page }).exclude(".js-plotly-plot .main-svg").analyze();
  return result.violations
    .filter((violation) => SERIOUS.has(violation.impact ?? ""))
    .flatMap((violation) =>
      violation.nodes.map((node) => `${screen}: ${violation.id} ${node.target.join(" ")} - ${node.failureSummary?.split("\n")[1]?.trim() ?? ""}`),
    );
}

async function screens(page: Page): Promise<string[]> {
  const found: string[] = [];
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
  found.push(...(await violations(page, "pipeline")));

  await outline.getByRole("button", { name: /^SG d1 w11/ }).first().dblclick();
  await expect(page.getByTestId("spectra-plot")).toBeVisible();
  found.push(...(await violations(page, "spectra")));

  await outline.getByRole("button", { name: /PCA 5 PC/ }).first().dblclick();
  await expect(page.getByTestId("scores-plot")).toBeVisible();
  found.push(...(await violations(page, "pca results")));

  await outline.getByRole("button", { name: /PLS 5 LV/ }).first().dblclick();
  await expect(page.getByTestId("rmsecv-plot")).toBeVisible();
  found.push(...(await violations(page, "pls results")));

  await outline.getByRole("button", { name: /^tecator_raw v1/ }).first().dblclick();
  found.push(...(await violations(page, "dataset")));

  const run = outline.getByRole("button", { name: /^Run \d+/ }).first();
  if (await run.count()) {
    await run.dblclick();
    await expect(page.getByTestId("experiment-view")).toBeVisible();
    found.push(...(await violations(page, "run")));
  }

  await page.getByRole("button", { name: "Import…" }).click();
  await expect(page.getByRole("heading", { name: "Import data" })).toBeVisible();
  found.push(...(await violations(page, "import")));

  await page.keyboard.press("?");
  await expect(page.getByRole("dialog", { name: "Keyboard shortcuts" })).toBeVisible();
  found.push(...(await violations(page, "shortcuts")));
  await page.keyboard.press("Escape");
  return found;
}

for (const theme of ["light", "dark"] as const) {
  test(`every screen passes axe at serious or critical, ${theme} theme`, async ({ page }) => {
    test.setTimeout(120_000);
    await page.goto("/?token=e2e-token");
    const toggle = page.getByRole("button", { name: /Switch to (dark|light) theme/ });
    const now = (await toggle.getAttribute("aria-label"))?.includes("dark") ? "light" : "dark";
    if (now !== theme) await toggle.click();
    await expect(page.locator(".app")).toHaveClass(new RegExp(`t-${theme}`));
    expect(await screens(page)).toEqual([]);
  });
}

test("from the keyboard alone: a step added on the canvas, saved, run and opened", async ({ page }) => {
  // #421. The pipeline is put back afterwards: the seeded project outlives it.
  test.setTimeout(120_000);
  const auth = { Authorization: "Bearer e2e-token" };
  const original = (await (await page.request.get("/api/pipelines/current", { headers: auth })).json())
    .nodes;
  try {
    await page.goto("/?token=e2e-token");
    await page.getByRole("button", { name: "Pipeline", exact: true }).click();
    await expect(page.locator(".react-flow__node").first()).toBeVisible();

    // Tab until the canvas's "Mean centre" node has the focus.
    const focusedNode = () =>
      page.evaluate(() => document.activeElement?.closest(".react-flow__node")?.textContent ?? "");
    for (let i = 0; i < 80 && !/^preprocessMean centre$|Mean centre(?! \d)/.test(await focusedNode()); i++) {
      await page.keyboard.press("Tab");
    }
    expect(await focusedNode()).toMatch(/Mean centre/);

    const ids = () =>
      page.locator(".react-flow__node").evaluateAll((nodes) => nodes.map((node) => node.getAttribute("data-id")));
    const before = new Set(await ids());

    // A opens the add-step menu after it, focused on a step; Tab to PCA.
    await page.keyboard.press("a");
    const menu = page.getByRole("menu", { name: "Add a step" });
    await expect(menu).toBeVisible();
    await expect(menu).toContainText("Add after Mean centre");
    const pca = menu.getByRole("menuitem", { name: "PCA", exact: true });
    for (let i = 0; i < 40 && !(await pca.evaluate((item) => item === document.activeElement)); i++) {
      await page.keyboard.press("Tab");
    }
    await page.keyboard.press("Enter");
    await expect(menu).toHaveCount(0);

    // Save, by Tab to the button and Enter; then Ctrl/Cmd+Enter runs it.
    const save = page.getByRole("button", { name: "Save", exact: true });
    for (let i = 0; i < 120 && !(await save.evaluate((button) => button === document.activeElement)); i++) {
      await page.keyboard.press("Tab");
    }
    await page.keyboard.press("Enter");
    await expect(page.getByTestId("unsaved")).toHaveCount(0);
    // The node this test added, by id: the seeded canvas has other PCAs.
    const [id] = (await ids()).filter((each) => !before.has(each));
    expect(id).toBeTruthy();
    await page.locator("body").press("ControlOrMeta+Enter");
    // The added node itself turns complete: a status line or a notice could
    // be an earlier run's, and notices are held while the canvas is in front.
    // Its state, not its visibility: where the node is drawn is the canvas's
    // business, and F below brings every node into view (#477).
    await expect(page.locator(`.react-flow__node[data-id="${id}"] [data-state="complete"]`)).toHaveCount(1, {
      timeout: 60_000,
    });
    await page.locator("body").press("f");

    // The new node, focused by Tab and opened with Enter, shows its result.
    for (
      let i = 0;
      i < 400 && (await page.evaluate(() => document.activeElement?.closest(".react-flow__node")?.getAttribute("data-id"))) !== id;
      i++
    ) {
      await page.keyboard.press("Tab");
    }
    expect(
      await page.evaluate(() => document.activeElement?.closest(".react-flow__node")?.getAttribute("data-id")),
    ).toBe(id);
    await page.keyboard.press("Enter");
    await expect(page.getByTestId("scores-plot")).toBeVisible();
  } finally {
    await page.request.put("/api/pipelines/current", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { nodes: original },
    });
  }
});
