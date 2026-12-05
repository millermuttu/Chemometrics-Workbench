import { expect, test } from "@playwright/test";

/** #416: every shortcut, driven by the keyboard, on the seeded project. Run
 * and cancel are driven in runs.spec.ts, where a run lasts long enough to
 * cancel. Nothing here is saved: the node removal is cancelled. */

test("the shell's shortcuts, the canvas's, and the ? overlay that lists them", async ({ page }) => {
  await page.goto("/?token=e2e-token");
  const outline = page.getByRole("complementary", { name: "Project outline" });
  const inspector = page.getByRole("complementary", { name: "Inspector" });
  await expect(outline).toBeVisible();

  // ? opens the list; Esc closes it.
  await page.keyboard.press("?");
  const overlay = page.getByRole("dialog", { name: "Keyboard shortcuts" });
  await expect(overlay).toBeVisible();
  for (const what of ["Run the pipeline", "Cancel the running job", "Close the tab", "Fit the canvas"]) {
    await expect(overlay).toContainText(what);
  }
  await page.keyboard.press("Escape");
  await expect(overlay).toHaveCount(0);

  // Ctrl/Cmd+B and +I fold the outline and the inspector, and unfold them.
  await page.keyboard.press("ControlOrMeta+b");
  await expect(outline).toHaveClass(/rail/);
  await page.keyboard.press("ControlOrMeta+b");
  await expect(outline).not.toHaveClass(/rail/);
  await page.keyboard.press("ControlOrMeta+i");
  await expect(inspector).toHaveClass(/rail/);
  await page.keyboard.press("ControlOrMeta+i");
  await expect(inspector).not.toHaveClass(/rail/);

  // Two tabs; PageDown and PageUp move between them, Alt+W closes one.
  await outline.getByRole("button", { name: /PCA 5 PC/ }).first().dblclick();
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  const pipelineTab = page.getByRole("tab", { name: /^Pipeline/ });
  const pcaTab = page.getByRole("tab", { name: /PCA 5 PC/ });
  await expect(pipelineTab).toHaveAttribute("aria-selected", "true");
  const tabs = page.getByRole("tab");
  const ids = await tabs.evaluateAll((all) => all.map((tab) => tab.textContent));
  const pipelineAt = ids.findIndex((text) => text?.startsWith("Pipeline"));
  const pcaAt = ids.findIndex((text) => /PCA 5 PC/.test(text ?? ""));
  // Step from the pipeline towards the PCA tab, as many times as they are apart.
  const key = pcaAt > pipelineAt ? "ControlOrMeta+PageDown" : "ControlOrMeta+PageUp";
  for (let i = 0; i < Math.abs(pcaAt - pipelineAt); i++) await page.keyboard.press(key);
  await expect(pcaTab).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press(key === "ControlOrMeta+PageDown" ? "ControlOrMeta+PageUp" : "ControlOrMeta+PageDown");
  await expect(pcaTab).toHaveAttribute("aria-selected", "false");
  await pcaTab.click();
  await page.keyboard.press("Alt+w");
  await expect(pcaTab).toHaveCount(0);

  // The canvas: F fits it, and Delete on a focused node asks first.
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  const viewport = page.locator(".react-flow__viewport");
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
  const fitted = await viewport.getAttribute("style");
  await page.locator(".react-flow__pane").hover();
  await page.mouse.wheel(0, 400);
  await expect.poll(() => viewport.getAttribute("style")).not.toBe(fitted);
  await page.keyboard.press("f");
  await expect.poll(() => viewport.getAttribute("style")).toBe(fitted);

  const node = page
    .locator(".react-flow__node")
    .filter({ has: page.getByRole("button", { name: "Remove node PCA 5 PC", exact: true }) });
  await node.focus();
  await page.keyboard.press("Delete");
  const confirm = page.getByRole("alertdialog", { name: "Remove PCA 5 PC?" });
  await expect(confirm).toBeVisible();
  await confirm.getByRole("button", { name: "Cancel" }).click();
  await expect(confirm).toHaveCount(0);

  // No shortcut fires while typing: ? in a field is a character.
  await outline.getByRole("button", { name: /PCA 5 PC/ }).first().dblclick();
  const field = inspector.getByLabel("N components");
  await field.focus();
  await page.keyboard.press("?");
  await expect(overlay).toHaveCount(0);
  await expect(field).toHaveValue("5?");
});
