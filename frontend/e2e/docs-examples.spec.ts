import path from "node:path";

import { expect, test } from "@playwright/test";

import { apply, branch, canvas, node, outline, ROOT, shoot } from "./docs-helpers";

/** The worked examples' screenshots (#237), taken by doing what the pages
 * tell a reader to do, on a project that starts empty (8769). The numbers the
 * pages quote are checked by tests/test_examples.py; this checks that the
 * steps work as written, through the screens, and pictures each one. The
 * pictures go to docs/images/screens/, which is not committed.
 *
 * One test, because every step builds on the one before it. */

test.describe.configure({ timeout: 300_000 });

const CSV = path.join(ROOT, "docs", "examples", "tecator.csv");

test("the two worked examples, step by step", async ({ page }) => {
  // PCA, step 1: import.
  await page.goto("/?token=e2e-token");
  await page.getByRole("button", { name: "Import data" }).click();
  await page.getByLabel("Choose file").setInputFiles(CSV);
  const commit = page.getByRole("button", { name: "Import 240 × 100" });
  await expect(commit).toBeVisible();
  await shoot(page, "ex-import");
  await commit.click();
  // The dataset's tab, not a row: the preview already shows C001.
  await expect(page.getByRole("tab", { name: /^tecator/ })).toBeVisible();

  // Step 2: the pipeline, through the step list, saved and run.
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  for (const step of ["SNV", "SG d1 w11", "Mean centre", "PCA"]) {
    await page.getByLabel("Step").selectOption(step);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  }
  await page.getByRole("button", { name: "Validate" }).click();
  await expect(page.getByText("valid · 4 steps")).toBeVisible();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 120_000 });
  await expect(page.getByTestId("node-complete")).toHaveCount(5);
  await canvas(page);
  await shoot(page, "ex-pca-pipeline");

  await outline(page).getByRole("button", { name: /^SG d1 w11/ }).first().dblclick();
  await expect(page.getByTestId("spectra-plot")).toBeVisible();
  await shoot(page, "ex-spectra");

  // Step 3: the PCA's results.
  await outline(page).getByRole("button", { name: /PCA 5 PC/ }).first().dblclick();
  await expect(page.getByTestId("scores-plot")).toBeVisible();
  await expect(page.getByTestId("analysis-header")).toContainText("240 × 100");
  await shoot(page, "ex-pca");

  // Step 4: the outlier the page names, and its contributions.
  await page.getByTestId("outlier-row").filter({ hasText: "M002" }).click();
  await expect(page.getByTestId("contributions-plot")).toBeVisible();
  await shoot(page, "ex-outlier");

  // PLS, step 1: a branch off the derivative, by dragging from its port.
  await canvas(page);
  await branch(page, node(page, "SG d1 w11"), "K-fold 10", { shot: "ex-branch-menu" });
  await branch(page, node(page, "K-fold 10"), "Mean centre");
  await branch(page, node(page, "Mean centre").last(), "PLS 5 LV");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(node(page, "PLS 5 LV")).toHaveCount(1);

  await outline(page).getByRole("button", { name: /PLS 5 LV/ }).first().dblclick();
  await apply(page, { Target: "fat", "N components": "10" });
  const header = page.getByTestId("analysis-header");
  await expect(header).toContainText("PLS on fat 10 components", { timeout: 120_000 });

  // Step 2: the curve over ten components, then the chosen four - picked
  // from the curve itself (#439), where the one-SD rule is marked.
  await shoot(page, "ex-rmsecv");
  const curve = page.getByTestId("rmsecv-plot");
  const read = () =>
    curve.evaluate((element) => {
      const data = (element as unknown as { data: { name?: string; x: number[]; y: number[] }[] }).data;
      return {
        values: data[0].x,
        marked: data.find((trace) => trace.name === "one SD")?.x ?? [],
        at4: data[0].y[data[0].x.indexOf(4)],
      };
    });
  const before = await read();
  expect(before.values).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  // The count tests/test_examples.py quotes as docs/examples/pls.md's "4 components".
  expect(before.marked).toEqual([4]);

  await curve.scrollIntoViewIfNeeded();
  const box = (await curve.boundingBox())!;
  const at = await curve.evaluate(
    (element, point) => {
      const layout = (
        element as HTMLElement & {
          _fullLayout: {
            margin: { l: number; t: number };
            xaxis: { l2p: (v: number) => number };
            yaxis: { l2p: (v: number) => number };
          };
        }
      )._fullLayout;
      return {
        x: layout.margin.l + layout.xaxis.l2p(point.x),
        y: layout.margin.t + layout.yaxis.l2p(point.y),
      };
    },
    { x: 4, y: before.at4 },
  );
  await page.mouse.click(box.x + at.x, box.y + at.y);
  await expect(header).toContainText("PLS on fat 4 components", { timeout: 120_000 });
  // The evidence for the choice stays on screen.
  await expect.poll(async () => (await read()).values).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  expect((await read()).marked).toEqual([4]);
  await shoot(page, "ex-pls");

  await canvas(page);
  await expect(node(page, "PLS 4 LV")).toHaveCount(1);
  await shoot(page, "ex-pls-pipeline");

  // Step 5: a wider derivative window, and the two runs compared.
  await outline(page).getByRole("button", { name: /^SG d1 w11/ }).first().dblclick();
  await apply(page, { "Window length": "15" });
  await expect(outline(page).getByRole("button", { name: /^SG d1 w15/ })).toHaveCount(1, {
    timeout: 120_000,
  });
  await expect(page.locator(".status")).toContainText("Done", { timeout: 120_000 });

  await outline(page).getByRole("button", { name: /^Run \d+/ }).first().dblclick();
  await expect(page.getByTestId("experiment-view")).toBeVisible();
  await page.getByTestId("compare-with").selectOption({ index: 1 });
  const lineage = page.getByTestId("lineage-view");
  await expect(lineage).toBeVisible();
  await expect(lineage).toContainText("window_length");
  await shoot(page, "ex-compare");
});
