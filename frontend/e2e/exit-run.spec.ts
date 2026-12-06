import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { expect, test, type Page } from "@playwright/test";

/** Phase 8's exit run (#424), recorded in docs/phase-8/exit-run.md.
 *
 * One walk through the visible controls and the keyboard shortcuts, from an
 * empty project. The only API calls are bookkeeping: one read of where the
 * server started, and the `finally` that switches it back there. The walk
 * itself never uses the API. */

test.describe.configure({ mode: "serial" });

test("Phase 8 exit run: a new project to an exported model, kept layout, deletions", async ({
  page,
}) => {
  test.setTimeout(240_000);
  const auth = { Authorization: "Bearer e2e-token" };
  const folder = await mkdtemp(path.join(tmpdir(), "cw-exit-"));
  const outline = page.getByRole("complementary", { name: "Project outline" });
  // Read only so the `finally` can switch back: the walk itself never uses it.
  const started = (await (await page.request.get("/api/projects", { headers: auth })).json())[0]
    .directory as string;

  try {
    // 1. A new project in a chosen folder, through the project menu.
    await page.goto("/?token=e2e-token");
    await expect(page.getByRole("heading", { name: "This project is empty" })).toBeVisible();
    await page.getByRole("button", { name: /^Project: / }).click();
    await page.getByRole("menuitem", { name: "New project…" }).click();
    const dialog = page.getByRole("dialog", { name: "New project" });
    await dialog.getByLabel("Folder", { exact: true }).fill(folder);
    await dialog.getByLabel("Name").fill("Exit run");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(page.getByRole("button", { name: "Project: Exit run" })).toBeVisible();
    await step(page, "1a. new project created through the menu");

    // ... an example dataset opened ...
    await page.getByRole("button", { name: "Open Tecator meat, NIR" }).click();
    await expect(outline.getByRole("button", { name: /^tecator/ }).first()).toBeVisible();
    await step(page, "1b. example dataset opened");

    // ... a PLS pipeline built through the step list, saved and run ...
    await page.getByRole("button", { name: "Pipeline", exact: true }).click();
    await expect(page.locator(".react-flow__node").first()).toBeVisible();
    for (const kind of ["SNV", "SG d1 w11", "Mean centre", "PLS 5 LV"]) {
      await page.getByLabel("Step").selectOption(kind);
      await page.getByRole("button", { name: "Add", exact: true }).click();
    }
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await expect(page.getByTestId("unsaved")).toHaveCount(0);
    await page.locator("body").press("ControlOrMeta+Enter");
    await expect(outline.getByRole("button", { name: /^Run 1/ })).toBeVisible({ timeout: 60_000 });
    await step(page, "1c. SNV, SG d1, mean centre, PLS 5 LV built, saved and run with Ctrl/Cmd+Enter");

    // ... and the model exported and saved.
    await outline.getByRole("button", { name: /^PLS 5 LV/ }).first().dblclick();
    await expect(page.getByTestId("scores-plot")).toBeVisible();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByTestId("export-json").click(),
    ]);
    expect(download.suggestedFilename()).toMatch(/\.json$/);
    const model = await page.getByTestId("model-name").inputValue();
    await page.getByTestId("save-model").click();
    await expect(outline.getByRole("button", { name: `Delete ${model}` })).toBeVisible();
    await step(page, `1d. model exported as ${download.suggestedFilename()} and saved as "${model}"`);

    // 2. The layout and the theme changed, the page reloaded, both as left.
    await page.getByRole("button", { name: "Switch to dark theme" }).click();
    const inspector = page.getByRole("complementary", { name: "Inspector" });
    await page.keyboard.press("ControlOrMeta+i");
    await expect(inspector).toHaveClass(/rail/);
    await page.reload();
    await expect(page.getByRole("button", { name: "Switch to light theme" })).toBeVisible();
    await expect(inspector).toHaveClass(/rail/);
    await expect(page.getByRole("tab", { name: /PLS 5 LV/ })).toBeVisible();
    await step(page, "2. dark theme, inspector hidden and the result tab all kept across a reload");
    await page.keyboard.press("ControlOrMeta+i");
    await page.getByRole("button", { name: "Switch to light theme" }).click();

    // 3. A run and a model deleted through the confirmation ...
    const confirm = page.getByRole("alertdialog");
    await outline.getByRole("button", { name: `Delete ${model}` }).click();
    await confirm.getByRole("button", { name: "Delete", exact: true }).click();
    await expect(outline.getByRole("button", { name: `Delete ${model}` })).toHaveCount(0);
    await outline.getByRole("button", { name: /^Delete Run 1/ }).click();
    await confirm.getByRole("button", { name: "Delete", exact: true }).click();
    await expect(outline.getByRole("button", { name: /^Delete Run 1/ })).toHaveCount(0);
    await step(page, "3a. model and run deleted, each after its confirmation");

    // ... and the version the pipeline reads refused, naming what reads it.
    await outline.getByRole("button", { name: /^Delete tecator.* v1$/ }).click();
    await confirm.getByRole("button", { name: "Delete", exact: true }).click();
    await expect(confirm.getByRole("alert")).toContainText("the pipeline's Source reads it");
    const refusal = (await confirm.getByRole("alert").textContent())?.trim();
    await confirm.getByRole("button", { name: "Cancel" }).click();
    await step(page, `3b. the version in use refused: "${refusal}"`);
  } finally {
    // Back onto the project this server started with, for any later spec.
    await page.request.post("/api/projects/open", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { path: started },
    });
    await rm(folder, { recursive: true, force: true });
  }
});

/** Each step of the walk, printed for docs/phase-8/exit-run.md. */
async function step(page: Page, what: string) {
  console.log(`EXIT-RUN ${new Date().toISOString()} ${what}`);
  await page.waitForTimeout(0);
}
