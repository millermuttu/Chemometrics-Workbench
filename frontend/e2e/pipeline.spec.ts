import { expect, test, type Page } from "@playwright/test";

/** The pipeline canvas against the real server: the branching graph the
 * executor really ran, and a pipeline assembled through the step list.
 *
 * The stub could show all five node states at once because its fixture said
 * so. A real state is a fact about the project: every node here has its arrays
 * on disk, so every node is `complete`. `running`, `failed` and `not_run` are
 * asserted in `runs.spec.ts`, where a run really runs. `stale` is asserted
 * nowhere: the server never reports it (`api.py:955-958`) and #159 removed the
 * client-side marking that used to, so a node edited but not re-run comes back
 * `not_run`. The state stays defined and styled against the day it is
 * derivable. */

async function openCanvas(page: Page) {
  await page.goto("/?token=e2e-token");
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(page.getByTestId("pipeline-canvas")).toBeVisible();
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
}

/** `getComputedStyle` reports a border colour as `rgb(r, g, b)`; the token is
 * a hex string. One of them has to be converted, and the hex is the shorter
 * trip. */
function hexOf(rgb: string): string {
  const [r, g, b] = rgb.match(/\d+/g)!.map(Number);
  return `#${[r, g, b].map((part) => part.toString(16).padStart(2, "0")).join("")}`;
}

test("the branching pipeline renders with every node the executor ran", async ({ page }) => {
  await openCanvas(page);
  // Sixteen since #185: the seeded PLS-DA beside the PLS below the split.
  await expect(page.locator(".react-flow__node")).toHaveCount(16);
  await expect(page.locator(".react-flow__edge")).toHaveCount(15);

  // The node bodies carry their parameters, which is what makes the graph
  // readable without opening anything.
  await expect(page.getByText("window 11 · poly 2 · deriv 1").first()).toBeVisible();
  await expect(page.getByText("10 folds · shuffle · seed 42")).toBeVisible();
});

test("a node that has been run is complete, and says so by form", async ({ page }) => {
  await openCanvas(page);
  await expect(page.getByTestId("node-complete").first()).toBeVisible();
  await expect(page.getByTestId("node-complete")).toHaveCount(16);

  // Form, not only colour: complete is a solid border, which is what the other
  // four states are distinguished *from*.
  const drawn = await page
    .getByTestId("node-complete")
    .first()
    .evaluate((element) => {
      const style = getComputedStyle(element);
      return { style: style.borderTopStyle, opacity: Number(style.opacity) };
    });
  expect(drawn.style).toBe("solid");
  expect(drawn.opacity).toBe(1);

  // Colour as well as form: a node holding a result reads green, and green is
  // its own token rather than the accent - the accent means *running*, and a
  // finished node must not be the same colour as one still working.
  const paint = await page.evaluate(() => {
    const style = getComputedStyle(document.querySelector(".app")!);
    const complete = document.querySelector('[data-testid="node-complete"]')!;
    return {
      border: getComputedStyle(complete).borderTopColor,
      ok: style.getPropertyValue("--ok").trim(),
      accent: style.getPropertyValue("--accent").trim(),
    };
  });
  expect(hexOf(paint.border)).toBe(paint.ok.toLowerCase());
  expect(paint.ok).not.toBe(paint.accent);
});

test("selecting a node focuses its tab", async ({ page }) => {
  await openCanvas(page);
  await page.locator(".react-flow__node").filter({ hasText: "SNV" }).first().click();
  await expect(page.getByRole("tab", { name: /SNV/ })).toBeVisible();
});

test("a linear SNV to Savitzky-Golay to PCA pipeline is assembled through the step list", async ({
  page,
}) => {
  await openCanvas(page);
  const before = await page.locator(".react-flow__node").count();

  for (const step of ["SNV", "SG d1 w11", "PCA"]) {
    await page.getByLabel("Step").selectOption(step);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  }
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 3);

  await page.getByRole("button", { name: "Validate" }).click();
  await expect(page.getByText("valid · 3 steps")).toBeVisible();

  await page.getByRole("button", { name: "Remove PCA" }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 2);
});

test("the step list offers a split and a PLS-DA, as the port menu does (#337)", async ({ page }) => {
  await openCanvas(page);
  const before = await page.locator(".react-flow__node").count();

  for (const step of ["K-fold 10", "SNV", "PLS-DA 5 LV"]) {
    await page.getByLabel("Step").selectOption(step);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  }
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 3);
  await expect(page.getByText("5 components · fat_class").last()).toBeVisible();

  // The drafts reach the server as a split with a PLS-DA below it. The seeded
  // chain they extend ends in a mean centre, so the server names the leak a
  // split placed there would have - which it can only do having read the split.
  await page.getByRole("button", { name: "Validate" }).click();
  await expect(page.getByText(/fitted above the split at 'k_fold_10'/)).toBeVisible();
});

/** Drag a connection between two node ports.
 *
 * React Flow listens to pointer movement rather than to a drop event, so this
 * is a real mouse path: down on the source port, several moves, up on the
 * target. `dragTo` sends too few moves and the connection never starts.
 */
async function connect(page: Page, from: string, to: string) {
  const port = (id: string, side: "right" | "left") =>
    page.locator(`.react-flow__node[data-id="${id}"] .react-flow__handle-${side}`);
  const source = (await port(from, "right").boundingBox())!;
  const target = (await port(to, "left").boundingBox())!;
  await page.mouse.move(source.x + source.width / 2, source.y + source.height / 2);
  await page.mouse.down();
  await page.mouse.move(target.x + target.width / 2, target.y + target.height / 2, { steps: 12 });
  await page.mouse.up();
}

/** #51's direct manipulation. These edit the canvas and never save, so the
 * seeded project on 8765 is left as the other tests expect to find it. */

test("dragging from an output port moves a branch onto a new parent", async ({ page }) => {
  await openCanvas(page);
  // An edge is an SVG <g> with no box of its own, so it is counted rather
  // than asserted visible - Playwright calls every one of them hidden.
  await expect(page.locator('.react-flow__edge[data-id="snv->centre_a"]')).toHaveCount(1);

  await connect(page, "msc", "centre_a");

  // Exactly one input, so the old edge is replaced rather than added to: the
  // graph keeps its fifteen edges and centre_a now reads from msc.
  await expect(page.locator('.react-flow__edge[data-id="msc->centre_a"]')).toHaveCount(1);
  await expect(page.locator('.react-flow__edge[data-id="snv->centre_a"]')).toHaveCount(0);
  await expect(page.locator(".react-flow__edge")).toHaveCount(15);
});

test("a connection that would make a cycle does not drop, and says why", async ({ page }) => {
  await openCanvas(page);

  // pca_a is downstream of snv, so this would close a loop.
  await connect(page, "pca_a", "snv");

  await expect(page.getByText(/would make a cycle/)).toBeVisible();
  await expect(page.locator('.react-flow__edge[data-id="pca_a->snv"]')).toHaveCount(0);
  await expect(page.locator('.react-flow__edge[data-id="source->snv"]')).toHaveCount(1);
});

test("removing a node reconnects its children to its parent", async ({ page }) => {
  await openCanvas(page);
  // The control is on the node because clicking a node opens its tab: anything
  // in the side panel would be replaced by the tab before it could be used.
  await page.locator('.react-flow__node[data-id="snv"] button[aria-label^="Remove node"]').click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Remove" }).click();

  // snv fed centre_a and snv_savgol; both now read from snv's own parent.
  await expect(page.locator('.react-flow__node[data-id="snv"]')).toHaveCount(0);
  await expect(page.locator('.react-flow__edge[data-id="source->centre_a"]')).toHaveCount(1);
  await expect(page.locator('.react-flow__edge[data-id="source->snv_savgol"]')).toHaveCount(1);
  await expect(page.locator(".react-flow__node")).toHaveCount(15);
});

test("removing a node asks first, and cancelling keeps it (#438)", async ({ page }) => {
  await openCanvas(page);
  const snv = page.locator('.react-flow__node[data-id="snv"]');
  await snv.locator('button[aria-label^="Remove node"]').click();
  const dialog = page.getByRole("alertdialog");
  await expect(dialog).toContainText("Remove SNV?");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(snv).toHaveCount(1);
  await expect(page.getByTestId("unsaved")).toHaveCount(0);

  // Confirmed, it goes, and the canvas says it differs from what is saved.
  await snv.locator('button[aria-label^="Remove node"]').click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Remove" }).click();
  await expect(snv).toHaveCount(0);
  await expect(page.getByTestId("unsaved")).toContainText("Unsaved changes");
  await expect(page.getByTestId("unsaved-removed")).toHaveText("− SNV");
  await page.getByTestId("unsaved").getByRole("button", { name: "Discard" }).click();
  await expect(snv).toHaveCount(1);
  await expect(page.getByTestId("unsaved")).toHaveCount(0);
});

test("a step added by port is marked unsaved, and Discard puts the canvas back (#438)", async ({
  page,
}) => {
  await openCanvas(page);
  const before = await page.locator(".react-flow__node").count();
  const port = page.locator('.react-flow__node[data-id="snv"] .react-flow__handle-right');
  await expect(port).toHaveAttribute("title", /Drag from here to branch/);
  const start = (await port.boundingBox())!;
  await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2);
  await page.mouse.down();
  await page.mouse.move(start.x + 200, start.y + 260, { steps: 12 });
  await page.mouse.up();
  const menu = page.getByTestId("add-step-menu");
  // Named by its label, not its id.
  await expect(menu).toContainText("Add after SNV");
  await menu.getByRole("menuitem", { name: "Autoscale" }).click();

  await expect(page.locator(".react-flow__node")).toHaveCount(before + 1);
  await expect(page.getByTestId("unsaved")).toContainText("Unsaved changes");
  await expect(page.getByTestId("unsaved-added")).toContainText("Autoscale");
  await expect(page.getByText(/^No steps yet/)).toHaveCount(0);

  await page.getByTestId("unsaved").getByRole("button", { name: "Discard" }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(before);
  await expect(page.getByTestId("unsaved")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Save", exact: true })).toBeDisabled();
});

test("the source has no remove control, because it is where the data enters", async ({ page }) => {
  await openCanvas(page);
  await expect(
    page.locator('.react-flow__node[data-id="source"] button[aria-label^="Remove node"]'),
  ).toHaveCount(0);
  await expect(
    page.locator('.react-flow__node[data-id="snv"] button[aria-label^="Remove node"]'),
  ).toHaveCount(1);
});

test("duplicating a branch copies it and everything below it", async ({ page }) => {
  await openCanvas(page);
  const before = await page.locator(".react-flow__node").count();

  // snv feeds centre_a and snv_savgol, so duplicating it copies a whole branch
  // rather than a node.
  await page
    .locator('.react-flow__node[data-id="snv"] button[aria-label^="Duplicate node"]')
    .click();

  await expect(page.locator('.react-flow__node[data-id="snv copy"]')).toHaveCount(1);
  await expect(page.locator('.react-flow__node[data-id="centre_a copy"]')).toHaveCount(1);
  await expect(page.locator('.react-flow__node[data-id="pca_a copy"]')).toHaveCount(1);
  // The copy is a sibling branch: it reads from snv's own parent, not from snv.
  await expect(page.locator('.react-flow__edge[data-id="source->snv copy"]')).toHaveCount(1);
  expect(await page.locator(".react-flow__node").count()).toBeGreaterThan(before);
});

test("the source offers no duplicate control, because it cannot be copied", async ({ page }) => {
  await openCanvas(page);
  await expect(
    page.locator('.react-flow__node[data-id="source"] button[aria-label^="Duplicate node"]'),
  ).toHaveCount(0);
});

test("picking two terminal nodes opens a comparison tab", async ({ page }) => {
  await openCanvas(page);

  // Offered on terminal estimators only: pca_a is one, snv is not.
  await expect(
    page.locator('.react-flow__node[data-id="snv"] button[aria-label*="for comparison"]'),
  ).toHaveCount(0);

  const armed = page.locator('.react-flow__node[data-id="pca_a"] button[aria-label^="Pick"]');
  await expect(armed).toHaveCount(1);
  await armed.click();
  // The first pick arms rather than opening anything, and says it is armed.
  await expect(
    page.locator('.react-flow__node[data-id="pca_a"] button[aria-label^="Unpick"]'),
  ).toHaveCount(1);

  await page.locator('.react-flow__node[data-id="pls_d"] button[aria-label^="Pick"]').click();

  await expect(page.getByRole("tab", { name: /pca_a vs pls_d/ })).toBeVisible();
  await expect(page.getByTestId("compare-view")).toBeVisible();
  // Only pls_d carries regression metrics, so every row is one-sided and the
  // difference column is an em dash rather than a number.
  await expect(page.getByRole("region", { name: "Metrics" })).toBeVisible();
  await expect(page.getByTestId("delta-RMSECV")).toHaveText("—");
});

/** Dragging a node writes its position through on the drop, without waiting on
 * Save - a position is not part of the recipe.
 *
 * The survival of a reload is asserted against the layout the server holds,
 * not against a screen coordinate: `fitView` re-fits the viewport on every
 * mount, so a node that has not moved an inch in the graph still lands on a
 * different pixel. Reading the box either side of a reload compares two
 * different zoom levels and fails on a change that did not happen. That the
 * canvas draws what the layout says is `graph.test.ts`'s job, and it has one.
 *
 * Unlike the edits above, this one *does* change the seeded project on 8765.
 * Safe because every other spec there asserts node counts, edges and states,
 * never coordinates - said out loud so the next person to assert a position
 * knows why theirs might move.
 */
test("a dragged node is written through on the drop, and not opened by the drag", async ({
  page,
}) => {
  const auth = { Authorization: "Bearer e2e-token" };
  // #451: the layout is put back afterwards, or a second run finds snv
  // under another node and cannot click it.
  const original = (await (await page.request.get("/api/pipelines/current/state", { headers: auth })).json())
    .layout;
  try {
    await openCanvas(page);
    const node = page.locator('.react-flow__node[data-id="snv"]');
    const before = (await node.boundingBox())!;

    // A real mouse path, for the same reason `connect` uses one: React Flow
    // follows pointer movement rather than a drop event.
    await page.mouse.move(before.x + before.width / 2, before.y + 10);
    await page.mouse.down();
    await page.mouse.move(before.x + before.width / 2 + 160, before.y + 130, { steps: 12 });
    await page.mouse.up();

    // Within one mount the viewport is fixed, so the box is a fair comparison.
    const after = (await node.boundingBox())!;
    expect(Math.round(after.x - before.x)).toBeGreaterThan(100);

    // The drag consumed the click that ends it: moving a node must not open it.
    await expect(page.getByRole("tab", { name: /SNV/ })).toHaveCount(0);

    // The claim: the server holds the position it was actually dropped at.
    //
    // Asserted as an equality against what the canvas is drawing, not as "it
    // changed". #170 was a write that succeeded and a read that looked past it,
    // so every node came back at the position the server *generates* - and a
    // `.not.toEqual(the old value)` is satisfied by a generated position just as
    // well as by a stored one. The test passed while the feature did nothing.
    const drawn = await page
      .locator('.react-flow__node[data-id="snv"]')
      .evaluate((element) => {
        const [x, y] = getComputedStyle(element)
          .transform.match(/-?\d+\.?\d*/g)!
          .slice(-2)
          .map(Number);
        return { x, y };
      });

    await expect
      .poll(async () => {
        const state = await page.request.get("/api/pipelines/current/state", {
          headers: { Authorization: "Bearer e2e-token" },
        });
        const stored = (await state.json()).layout.snv;
        return { x: Math.round(stored.x), y: Math.round(stored.y) };
      })
      .toEqual({ x: Math.round(drawn.x), y: Math.round(drawn.y) });

    // And the positions of the nodes that were *not* dragged survive the write,
    // which sends the whole map because the endpoint replaces rather than merges.
    const stored = await (
      await page.request.get("/api/pipelines/current/state", {
        headers: { Authorization: "Bearer e2e-token" },
      })
    ).json();
    expect(Object.keys(stored.layout).length).toBeGreaterThan(1);
  } finally {
    await page.request.put("/api/pipelines/current/layout", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { layout: original },
    });
  }
});

/** Dropping a connector on empty canvas offers the steps this build can run,
 * and the one that is picked hangs off the node the drag started from.
 *
 * This is the answer to the parent `withDrafts` has to guess: it appends to
 * the first terminal node and says in its own docstring that choosing a branch
 * was left undone. Here the parent is not chosen at all - it is wherever the
 * connector came from.
 *
 * Edits and never saves, so the seeded project on 8765 is left as the other
 * specs expect.
 */
test("a connector dropped on empty canvas adds a step onto the node it came from", async ({
  page,
}) => {
  await openCanvas(page);
  const before = await page.locator(".react-flow__node").count();

  const port = page.locator('.react-flow__node[data-id="msc"] .react-flow__handle-right');
  const source = (await port.boundingBox())!;
  await page.mouse.move(source.x + source.width / 2, source.y + source.height / 2);
  await page.mouse.down();
  // Into empty space well below the graph, so the drop lands on nothing.
  await page.mouse.move(source.x + 220, source.y + 300, { steps: 12 });
  await page.mouse.up();

  const menu = page.getByTestId("add-step-menu");
  await expect(menu).toBeVisible();
  await expect(menu).toContainText("Add after MSC");

  // Only what the executor can actually fit: repeated k-fold and external
  // splits raise at run time. Train/test runs since #183 and PLS-DA since
  // #185 - the seeded Tecator carries a two-valued `fat_class`, so it is
  // offered here.
  await expect(menu.getByRole("menuitem", { name: "PLS-DA 5 LV" })).toHaveCount(1);
  await expect(menu.getByRole("menuitem", { name: "PLS 5 LV" })).toHaveCount(1);
  await expect(menu.getByRole("menuitem", { name: "Train/test 25%" })).toHaveCount(1);

  await menu.getByRole("menuitem", { name: "Autoscale" }).click();
  await expect(page.getByTestId("add-step-menu")).toHaveCount(0);
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 1);

  // Hung off the node the connector came from, not off a terminal node.
  await expect(page.locator('.react-flow__edge[data-id="msc->autoscale"]')).toHaveCount(1);

  // And placed where it was dropped rather than at the origin, where every
  // unplaced node used to land on top of every other.
  const added = (await page.locator('.react-flow__node[data-id="autoscale"]').boundingBox())!;
  expect(added.x).toBeGreaterThan(source.x);
  expect(added.y).toBeGreaterThan(source.y);
});

/** #370. One flat list put the models between the smoothers and the splits;
 * both menus now show them under a heading of their own. */
test("both menus show the models under Regression and Classification", async ({ page }) => {
  await openCanvas(page);

  const port = page.locator('.react-flow__node[data-id="msc"] .react-flow__handle-right');
  const source = (await port.boundingBox())!;
  await page.mouse.move(source.x + source.width / 2, source.y + source.height / 2);
  await page.mouse.down();
  await page.mouse.move(source.x + 220, source.y + 300, { steps: 12 });
  await page.mouse.up();

  const menu = page.getByTestId("add-step-menu");
  const regression = menu.getByRole("group", { name: "Regression" });
  await expect(regression).toContainText("Regression");
  await expect(regression.getByRole("menuitem", { name: "PLS 5 LV" })).toHaveCount(1);
  await expect(regression.getByRole("menuitem", { name: "PCR 5 PC" })).toHaveCount(1);
  const classification = menu.getByRole("group", { name: "Classification" });
  await expect(classification.getByRole("menuitem", { name: "PLS-DA 5 LV" })).toHaveCount(1);
  await expect(menu.getByRole("group", { name: "Validation" }).getByRole("menuitem", { name: "K-fold 10" })).toHaveCount(1);

  const list = page.getByLabel("Step", { exact: true });
  await expect(list.locator('optgroup[label="Regression"] > option', { hasText: "PLS 5 LV" })).toHaveCount(1);
  await expect(list.locator('optgroup[label="Classification"] > option', { hasText: "SVM rbf 5 PC" })).toHaveCount(1);
  // Grouping changes where an entry is drawn, not what picking it adds.
  await list.selectOption("PCR 5 PC");
  await expect(list).toHaveValue("PCR 5 PC");
});
