import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { expect, test, type Page } from "@playwright/test";

import { spectraCsv } from "./spectra-file";

/** Phase 1.1's exit criterion, written as a test.
 *
 * The sub-phase is finished when this passes, not when the screens look done -
 * which is the point of writing it as a test rather than judging by eye at the
 * end. It walks the whole path against the **real** backend: a project with
 * nothing in it, an import of a file the user picks with its detection stated
 * before anything is committed, the dataset loaded, a pipeline assembled
 * through the step list **and saved**, a run watched through its real
 * lifecycle, and the scores read back and compared against the numbers the
 * kernel produced.
 *
 * It was `fixme` between #89 and #108, because the step list built a
 * client-side draft and no endpoint wrote a pipeline back, so the nodes it
 * assembled never reached the server. #108 added `PUT /pipelines/{id}` and the
 * Save that uses it.
 *
 * This runs on the empty project (8766), because it starts by importing.
 */

test.describe.configure({ timeout: 180_000 });

/** What the server says the results are. The walkthrough asserts the screen
 * shows these numbers, not merely that a plot exists. */
async function servedScores(page: Page, node: string) {
  return page.evaluate(async (id) => {
    const response = await fetch(`/api/results/${id}`, {
      headers: { Authorization: `Bearer ${sessionStorage.getItem("token")}` },
    });
    const pca = (await response.json()) as {
      scores: number[][];
      samples: { sample_id: string }[];
      explained_variance_ratio: number[];
    };
    return {
      first: pca.scores[0],
      sample: pca.samples[0].sample_id,
      variance: pca.explained_variance_ratio[0],
    };
  }, node);
}

/** What the scores plot is actually drawing. */
async function drawnScores(page: Page) {
  return page.evaluate(() => {
    const plot = document.querySelector("[data-testid=scores-plot]") as HTMLElement & {
      data?: { x?: number[]; y?: number[]; text?: string[]; name?: string }[];
    };
    const points = (plot.data ?? []).find((trace) => trace.text?.length);
    return { x: points?.x?.[0], y: points?.y?.[0], sample: points?.text?.[0] };
  });
}

test("the whole path: empty project to a scores plot the kernel produced", async ({ page }) => {
  // 1. An empty project, with one obvious action.
  await page.goto("/?token=e2e-token");
  await expect(page.getByRole("heading", { name: "This project is empty" })).toBeVisible();
  await page.getByRole("button", { name: "Import data" }).click();

  // 2. Import the file the user picked, with the detection stated before
  //    anything is committed. Thirty by twenty-four because a PCA of five
  //    components needs a matrix that really has five: see `spectra-file.ts`,
  //    which had two until #101 made the rank tolerance honest enough to say so.
  await page.getByLabel("Choose file").setInputFiles({
    name: "spectra.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(spectraCsv(30, 24)),
  });
  await expect(page.getByText("spectra.csv")).toBeVisible();
  await expect(page.getByLabel("Delimiter")).toHaveValue(",");
  await expect(page.getByLabel("Orientation")).toHaveValue("samples_in_rows");

  // 3. The dataset is loaded only after the preview is confirmed.
  await expect(page.getByRole("tab", { name: /spectra/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Import 30 × 24" }).click();
  await expect(page.getByRole("tab", { name: /spectra/ })).toBeVisible();
  await expect(page.getByRole("cell", { name: "A001" })).toBeVisible();

  // 4. A pipeline assembled through the step list: SNV, then Savitzky-Golay,
  //    then PCA. Direct manipulation is #51; this is 1.1's builder.
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(page.locator(".react-flow__node").first()).toBeVisible();
  const before = await page.locator(".react-flow__node").count();

  for (const step of ["SNV", "SG d1 w11", "PCA"]) {
    await page.getByLabel("Step").selectOption(step);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  }
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 3);
  await page.getByRole("button", { name: "Validate" }).click();
  await expect(page.getByText("valid · 3 steps")).toBeVisible();

  // Saved, not merely drawn. Until #108 the recipe lived in this tab and
  // nowhere else, so a reload lost it and a run had only the source to execute.
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 3);
  await page.reload();
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 3);

  // 5. The run, through its real lifecycle. The result must not have been
  //    there from the start: no results tab is open yet, and the nodes have no
  //    arrays until this runs.
  await expect(page.getByTestId("scores-plot")).toHaveCount(0);
  await expect(page.getByTestId("node-not_run").first()).toBeVisible();

  // `.status` is the run status bar, not the stale banner that shares its role.
  const status = page.locator(".status");
  await page.getByRole("button", { name: "Run pipeline" }).click();

  // The end state, not a frame of the middle. Thirty samples by twelve
  // channels is over in milliseconds - faster than the job poll - so asserting
  // "Queued" here would be asserting that the machine is slow. `runs.spec.ts`
  // watches progress advance, on a project seeded large enough to see it.
  await expect(status).toContainText("Done", { timeout: 60_000 });
  const width = await page.locator(".status .prog i").first().getAttribute("style");
  expect(Number(/width:\s*([\d.]+)%/.exec(width ?? "")?.[1] ?? "-1")).toBe(100);

  // Every node the walkthrough built now has its arrays, which is the thing
  // that was impossible before #108: a saved recipe is what the run executes.
  await expect(page.getByTestId("node-complete")).toHaveCount(before + 3);
  await expect(page.getByTestId("node-not_run")).toHaveCount(0);

  // 6. The scores, read back and compared against what the kernel produced.
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /PCA 5 PC/ }).first().dblclick();
  await expect(page.getByTestId("scores-plot")).toBeVisible();
  await expect(page.locator(".gl-container canvas").first()).toBeVisible();

  // The node the walkthrough built, not the fixture's: `withDrafts` names it
  // after the step, so a PCA added to a fresh pipeline is `pca`.
  const served = await servedScores(page, "pca");
  const drawn = await drawnScores(page);
  expect(drawn.sample).toBe(served.sample);
  expect(drawn.x).toBeCloseTo(served.first[0], 12);
  expect(drawn.y).toBeCloseTo(served.first[1], 12);
  await expect(page.getByTestId("analysis-header")).toContainText(
    `${(served.variance * 100).toFixed(1)}%`,
  );

  // 7. Both themes, on the screen the walkthrough ends on.
  const accent = () =>
    page.evaluate(() =>
      getComputedStyle(document.querySelector(".app")!).getPropertyValue("--accent").trim(),
    );
  expect((await accent()).toUpperCase()).toBe("#0B6B62");
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  expect((await accent()).toUpperCase()).toBe("#54BFAB");
  await expect(page.getByTestId("scores-plot")).toBeVisible();
});

/* The cancel and failure paths were here in Phase 1.1, driven by the stub's
 * `?failrun`. They live in `runs.spec.ts` now, against a project seeded with a
 * branch that genuinely cannot be fitted and nothing computed - a real run to
 * cancel, and a real failure to read. Repeating them here would mean asserting
 * them on a project that has just been imported into, where a cached pipeline
 * gives a run no work to do. */

test("two samples are excluded, the run uses what is left, and v1 comes back", async ({
  page,
}) => {
  // #270. Runs after the walkthrough, on the project it imported into: the
  // only server whose project a test is allowed to change.
  await page.goto("/?token=e2e-token");
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /v1 · 30×24/ }).dblclick();

  await page.getByLabel("Select row 2", { exact: true }).check();
  await page.getByLabel("Select row 5", { exact: true }).check();
  await page.getByRole("button", { name: "Exclude 2 selected" }).click();

  // A second version, without them, and the pipeline moved onto it.
  const derived = outline.getByRole("button", { name: /v2 · 28×24/ });
  await expect(derived).toBeVisible();
  await derived.dblclick();
  await expect(page.getByTestId("excluded-pill")).toHaveText("2 excluded from v1");
  await expect(page.getByTestId("excluded-ids")).toHaveText("Left out of v1: A002, A005");
  await expect(page.getByRole("cell", { name: "A002", exact: true })).toHaveCount(0);

  // The run is on the 28 that are left.
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  await expect
    .poll(async () => {
      const response = await page.request.get("/api/results/pca", {
        headers: { Authorization: "Bearer e2e-token" },
      });
      return response.ok() ? ((await response.json()).samples as unknown[]).length : 0;
    })
    .toBe(28);

  // Undone by putting the source back on v1.
  await page.getByRole("button", { name: "Restore v1" }).click();
  await expect
    .poll(async () => {
      const response = await page.request.get("/api/pipelines/current", {
        headers: { Authorization: "Bearer e2e-token" },
      });
      return (await response.json()).nodes[0].version_id as string;
    })
    .not.toBe(await sourceOfDerived(page));
  await expect(page.getByRole("button", { name: "Restore v1" })).toHaveCount(0);
});

/** The version id the outline's v2 row stands for, read from the server. */
async function sourceOfDerived(page: Page): Promise<string> {
  const projects = await (
    await page.request.get("/api/projects", { headers: { Authorization: "Bearer e2e-token" } })
  ).json();
  const datasets = await (
    await page.request.get(`/api/projects/${projects[0].project_id}/datasets`, {
      headers: { Authorization: "Bearer e2e-token" },
    })
  ).json();
  return datasets[0].versions[1].version_id as string;
}

test("the new smoothers are added from the step list and run", async ({ page }) => {
  // #271, on the walkthrough's project, whose chain ends in its PCA. Until
  // #296 the side list appended below that estimator and the run failed with
  // a KeyError; now it branches from the PCA's input.
  await page.goto("/?token=e2e-token");
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  const before = await page.locator(".react-flow__node").count();
  for (const step of ["Median w5", "Whittaker λ100"]) {
    await page.getByLabel("Step").selectOption(step);
    await page.getByRole("button", { name: "Add", exact: true }).click();
  }
  await expect(page.locator(".react-flow__node")).toHaveCount(before + 2);
  await expect(page.getByText("window 5", { exact: true })).toBeVisible();
  await expect(page.getByText("lambda 100", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  // The drafts clear once the server holds them. Running before that ran the
  // old recipe - #291, a race of its own and not what this test is about.
  await expect(page.getByText(/^No steps yet/)).toBeVisible();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  await expect(page.getByTestId("node-complete")).toHaveCount(before + 2);
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await expect(outline.getByRole("button", { name: /Median w5/ })).toBeVisible();
  await expect(outline.getByRole("button", { name: /Whittaker λ100/ })).toBeVisible();
});

test("a run started while a save is in flight runs what was saved", async ({ page }) => {
  // #291. The save is held back a second, and Run is clicked straight after
  // Save: before the fix the run executed the recipe as it was before the PUT
  // landed, reported "Done", and the new node stayed not run.
  await page.goto("/?token=e2e-token");
  await page.route("**/api/pipelines/current", async (route) => {
    if (route.request().method() === "PUT") await new Promise((resolve) => setTimeout(resolve, 1000));
    await route.continue();
  });
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  const before = await page.locator(".react-flow__node").count();
  await page.getByLabel("Step").selectOption("Autoscale");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  await expect(page.getByTestId("node-complete")).toHaveCount(before + 1);
});

test("a PCR runs on the dataset's target and reads as a regression without VIP", async ({
  page,
}) => {
  // #272. Written through the pipeline's PUT beside the walkthrough's PCA,
  // because the side list offers no estimator that needs a target.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  const pca = nodes.find((node) => node.type === "estimator")!;
  nodes.push({
    id: "pcr",
    type: "estimator",
    inputs: pca.inputs,
    spec: { kind: "pcr", n_components: 3, target: "moisture" },
  } as (typeof nodes)[number]);
  const saved = await page.request.put("/api/pipelines/current", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { nodes },
  });
  expect(saved.status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /PCR 3 PC · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText("PCR on moisture 3 components");
  // No VIP for a PCR (pcr.md section 6); a selection by |b| is offered (#281).
  await expect(page.getByLabel("Variable importance view").locator("option")).toHaveText([
    "Coefficients, raw axis",
    "Select variables",
  ]);
  await expect(page.getByRole("region", { name: "Predicted vs measured" })).toBeVisible();
});

test("a ridge runs below a split, draws its curve over alpha and no X model", async ({ page }) => {
  // #374. On its own split beside the walkthrough's PCA, written through the
  // PUT as the PCR above is; the Step list's Regression group offering it is
  // catalogue.test.tsx's.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  const pca = nodes.find((node) => node.type === "estimator")!;
  nodes.push(
    {
      id: "ridge_split",
      type: "split",
      inputs: pca.inputs,
      spec: { kind: "kfold", n_splits: 5, shuffle: true, seed: 42 },
    } as (typeof nodes)[number],
    {
      id: "ridge",
      type: "estimator",
      inputs: ["ridge_split"],
      spec: { kind: "ridge", alpha: 1, target: "moisture" },
    } as (typeof nodes)[number],
  );
  const saved = await page.request.put("/api/pipelines/current", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { nodes },
  });
  expect(saved.status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /Ridge α1 · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText("Ridge on moisture 30 × 24");
  await expect(page.getByRole("region", { name: "RMSECV" })).toContainText(
    /fitted at alpha = 1 · lowest at alpha = [\d.e+-]+/,
  );
  await expect(page.getByRole("region", { name: "Predicted vs measured" })).toBeVisible();
  // No components: no scores, loadings or X diagnostics drawn empty.
  await expect(page.getByRole("region", { name: "Scores" })).toHaveCount(0);
  await expect(page.getByLabel("Variable importance view").locator("option")).toHaveText([
    "Coefficients, raw axis",
    "Select variables",
  ]);
});

test("a flagged sample is excluded from the outlier table, rerun, and named in lineage", async ({
  page,
}) => {
  // #279, on the PCR the test above added. Excluding writes a derived version
  // (#270's endpoint), the run starts by itself, and the comparison of the two
  // runs names the source as what changed.
  const auth = { Authorization: "Bearer e2e-token" };
  await page.goto("/?token=e2e-token");
  const original = (await (await page.request.get("/api/pipelines/current", { headers: auth })).json())
    .nodes as { id: string; type: string; version_id?: string }[];
  const source = original.find((node) => node.type === "source")!;
  const served = await (await page.request.get("/api/results/pcr", { headers: auth })).json();
  const n = (served.samples as unknown[]).length;
  const block = await (await page.request.get("/api/results/pcr/outliers", { headers: auth })).json();
  const flags = block.flags as { index: number }[];
  expect(flags.length, "a 30-sample calibration flags something").toBeGreaterThan(0);
  const sample = served.samples[flags[0].index].sample_id as string;

  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /PCR 3 PC · moisture/ }).dblclick();
  const row = page.getByTestId("outliers-row");
  await row.scrollIntoViewIfNeeded();
  await row.getByLabel(`Exclude ${sample}`, { exact: true }).check();
  await row.getByRole("button", { name: "Exclude 1 and rerun" }).click();

  try {
    // The rerun is on the version without it.
    await expect
      .poll(
        async () => {
          const response = await page.request.get("/api/results/pcr", { headers: auth });
          return response.ok() ? ((await response.json()).samples as unknown[]).length : 0;
        },
        { timeout: 60_000 },
      )
      .toBe(n - 1);
    await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });

    // And lineage says what changed between the two runs: the source's version.
    await outline.getByRole("button", { name: /^Run \d+/ }).first().dblclick();
    await expect(page.getByTestId("experiment-view")).toBeVisible();
    await page.getByTestId("compare-with").selectOption({ index: 1 });
    const changed = page.getByTestId("lineage-view").getByTestId("lineage-node-changed");
    await expect(changed).toHaveCount(1);
    await expect(changed).toHaveAttribute("data-node", source.id);
    await expect(changed).toContainText("version_id");
  } finally {
    // Back onto the version the walkthrough imported.
    await page.request.put("/api/pipelines/current", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { nodes: original },
    });
  }
});

test("a lasso runs below a split and says how many variables it kept", async ({ page }) => {
  // #375. Beside the ridge above, on the ridge's split; the alpha is small
  // enough for the walkthrough's synthetic spectra to keep some variables.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  nodes.push({
    id: "lasso",
    type: "estimator",
    inputs: ["ridge_split"],
    spec: { kind: "elastic_net", alpha: 0.001, l1_ratio: 1, target: "moisture" },
  } as (typeof nodes)[number]);
  const saved = await page.request.put("/api/pipelines/current", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { nodes },
  });
  expect(saved.status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /Lasso α0.001 · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText(
    /Lasso on moisture 30 × 24 · \d+ of 24 variables kept/,
  );
  await expect(page.getByRole("region", { name: "RMSECV" })).toContainText(
    /fitted at alpha = 0.001 · lowest at alpha = /,
  );
  await expect(page.getByRole("region", { name: "Scores" })).toHaveCount(0);
});

test("an MLR runs below a selection, and on the whole spectrum is refused by name", async ({
  page,
}) => {
  // #376. Five of the 24 variables on the ridge's split: every training fold
  // of 24 rows has full rank. The whole spectrum's 24 variables do not.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  nodes.push(
    {
      id: "pick",
      type: "preprocess",
      inputs: ["ridge_split"],
      step: { kind: "select_variables", indices: [2, 7, 12, 17, 22] },
    } as (typeof nodes)[number],
    {
      id: "mlr",
      type: "estimator",
      inputs: ["pick"],
      spec: { kind: "mlr", target: "moisture" },
    } as (typeof nodes)[number],
  );
  const put = (body: unknown) =>
    page.request.put("/api/pipelines/current", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { nodes: body },
    });
  expect((await put(nodes)).status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /MLR · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText("MLR on moisture 30 × 5");
  await expect(page.getByRole("region", { name: "RMSECV" })).toContainText("no parameter to tune");
  await expect(page.getByRole("region", { name: "Predicted vs measured" })).toBeVisible();

  // Off the selection, onto the whole spectrum: refused, naming the fold.
  const whole = nodes.map((node) => (node.id === "mlr" ? { ...node, inputs: ["ridge_split"] } : node));
  expect((await put(whole.filter((node) => node.id !== "pick"))).status()).toBe(200);
  const job = await (
    await page.request.post("/api/experiments/current/run", { headers: auth })
  ).json();
  await expect
    .poll(async () => (await (await page.request.get(`/api/jobs/${job.job_id}`, { headers: auth })).json()).status)
    .toBe("failed");
  const failed = await (await page.request.get(`/api/jobs/${job.job_id}`, { headers: auth })).json();
  expect(JSON.stringify(failed)).toMatch(/training fold 1 of 5 has rank \d+ and 24 variables/);
  // Put the selection back for the tests that follow.
  expect((await put(nodes)).status()).toBe(200);
});

test("an SVR runs below a split with the PCA front and a curve over C", async ({ page }) => {
  // #377. On the ridge's split, RBF on three components.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  nodes.push({
    id: "svr",
    type: "estimator",
    inputs: ["ridge_split"],
    spec: { kind: "svr", kernel: "rbf", C: 1, epsilon: 0.1, n_components: 3, target: "moisture" },
  } as (typeof nodes)[number]);
  const saved = await page.request.put("/api/pipelines/current", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { nodes },
  });
  expect(saved.status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /SVR rbf 3 PC · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText("SVR on moisture 3 components");
  await expect(page.getByRole("region", { name: "RMSECV" })).toContainText(
    /fitted at C = 1 · lowest at C = /,
  );
  // On PCA scores, so the X model is drawn, as for an SVM.
  await expect(page.getByRole("region", { name: "Scores" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Predicted vs measured" })).toBeVisible();
});

test("an OPLS draws its predictive score against its orthogonal one", async ({ page }) => {
  // #378. On the ridge's split, one predictive and two orthogonal components.
  await page.goto("/?token=e2e-token");
  const auth = { Authorization: "Bearer e2e-token" };
  const pipeline = await (await page.request.get("/api/pipelines/current", { headers: auth })).json();
  const nodes = pipeline.nodes as { id: string; type: string; inputs: string[] }[];
  nodes.push({
    id: "opls",
    type: "estimator",
    inputs: ["ridge_split"],
    spec: { kind: "opls", n_orthogonal: 2, target: "moisture" },
  } as (typeof nodes)[number]);
  const saved = await page.request.put("/api/pipelines/current", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { nodes },
  });
  expect(saved.status()).toBe(200);

  await page.reload();
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText("Done", { timeout: 60_000 });
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: /OPLS 1\+2 · moisture/ }).dblclick();
  await expect(page.getByTestId("analysis-header")).toContainText("OPLS on moisture 3 components");
  await expect(page.getByLabel("Scores x axis")).toHaveValue("0");
  await expect(page.getByLabel("Scores x axis").locator("option")).toHaveText([
    "t pred",
    "t orth 1",
    "t orth 2",
  ]);
  await expect(page.getByRole("region", { name: "RMSECV" })).toContainText(
    /fitted at A orth = 2 · lowest at A orth = \d/,
  );
});

/** #371, #372. A column's role was the reader's guess and could not be
 * changed, and a dataset with no column for a model hid the model. Last, on
 * whatever version the tests above left the pipeline on: the target is made a
 * group, so every model is listed disabled with its reason; the link opens the
 * dataset, the column is made a class and the classifiers are enabled; then it
 * is a target again. */
test("a column's role is changed in the dataset view, and the step menu follows", async ({
  page,
}) => {
  await page.goto("/?token=e2e-token");
  const auth = { headers: { Authorization: "Bearer e2e-token" } };
  const source = (await (await page.request.get("/api/pipelines/current", auth)).json()).nodes[0];
  const projects = await (await page.request.get("/api/projects", auth)).json();
  const [entry] = await (
    await page.request.get(`/api/projects/${projects[0].project_id}/datasets`, auth)
  ).json();
  const on = entry.versions.find(
    (version: { version_id: string }) => version.version_id === source.version_id,
  ).version as number;
  const next = Math.max(...entry.versions.map((version: { version: number }) => version.version)) + 1;
  const outline = page.getByRole("complementary", { name: "Project outline" });
  const version = (n: number) => outline.getByRole("button", { name: new RegExp(` v${n} · `) });
  const list = page.getByLabel("Step", { exact: true });
  const option = (group: string, kind: string) =>
    list.locator(`optgroup[label="${group}"] > option`, { hasText: kind });

  await version(on).dblclick();
  await expect(page.getByLabel("Role of moisture")).toHaveValue("target");
  await page.getByLabel("Role of moisture").selectOption("group");
  // #483: staged, not written, until the button.
  await expect(version(next)).toHaveCount(0);
  await page.getByRole("button", { name: "Create version (1 role change)" }).click();
  await expect(version(next)).toBeVisible();

  // No target and no class: every model listed, disabled, with the reason.
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(option("Regression", "PLS 5 LV")).toBeDisabled();
  await expect(option("Classification", "PLS-DA 5 LV")).toBeDisabled();
  await expect(page.getByText("No target column. Mark one in Dataset view.").first()).toBeVisible();
  await expect(
    page.getByText("No class column (two or more values). Mark one in Dataset view.").first(),
  ).toBeVisible();

  // The link opens the version the pipeline runs on, where the role is set.
  await page.getByRole("button", { name: "Open Dataset view" }).first().click();
  await expect(page.getByTestId("role-changes")).toHaveText(`Changed from v${on}: moisture → group`);
  await page.getByLabel("Role of moisture").selectOption("class");
  await page.getByRole("button", { name: "Create version (1 role change)" }).click();
  await expect(version(next + 1)).toBeVisible();
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(option("Classification", "PLS-DA 5 LV")).toBeEnabled();
  await expect(option("Regression", "PLS 5 LV")).toBeDisabled();

  await page.getByRole("button", { name: "Open Dataset view" }).first().click();
  await expect(page.getByTestId("roles-pill")).toHaveText(`1 role changed from v${next}`);
  await page.getByLabel("Role of moisture").selectOption("target");
  await page.getByRole("button", { name: "Create version (1 role change)" }).click();
  await version(next + 2).dblclick();
  await expect(page.getByTestId("role-changes")).toHaveText(
    `Changed from v${next + 1}: moisture → target`,
  );
  await page.getByRole("button", { name: "Pipeline", exact: true }).click();
  await expect(option("Regression", "PLS 5 LV")).toBeEnabled();
  await expect(page.getByText("No target column. Mark one in Dataset view.")).toHaveCount(0);
});

test("the source is pointed at a second dataset, and the run reads it", async ({ page }) => {
  // #429. A second import leaves the pipeline where it was; the Source node's
  // inspector moves it, and every step below runs on the new data.
  const auth = { Authorization: "Bearer e2e-token" };
  await page.goto("/?token=e2e-token");
  const original = (await (await page.request.get("/api/pipelines/current", { headers: auth })).json())
    .nodes;
  try {
    await page.getByRole("button", { name: "Import…" }).click();
    await page.getByLabel("Choose file").setInputFiles({
      name: "second.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(spectraCsv(40, 24)),
    });
    await page.getByRole("button", { name: "Import 40 × 24" }).click();
    const outline = page.getByRole("complementary", { name: "Project outline" });
    await expect(outline.getByRole("button", { name: /^second/ }).first()).toBeVisible();
    // Still on the first dataset, and the outline says which.
    await expect(outline.getByRole("button", { name: /^Source · spectra v\d+/ })).toBeVisible();

    await outline.getByRole("button", { name: /^Source/ }).click();
    const inspector = page.getByRole("complementary", { name: "Inspector" });
    const picker = inspector.getByLabel("Dataset");
    const second = await picker.locator("option", { hasText: "second · v1 · 40 × 24" }).getAttribute("value");
    await picker.selectOption(second!);
    await expect(outline.getByRole("button", { name: "Source · second v1" })).toBeVisible();

    await page.getByRole("button", { name: "Run pipeline" }).click();
    await expect(page.locator(".status")).toContainText("Done", { timeout: 120_000 });
    await outline.getByRole("button", { name: /Ridge α1 · moisture/ }).dblclick();
    await expect(page.getByTestId("analysis-header")).toContainText("Ridge on moisture 40 × 24");
  } finally {
    await page.request.put("/api/pipelines/current", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { nodes: original },
    });
  }
});

test("the preview names each column's role, and one changed there is v1's (#433)", async ({
  page,
}) => {
  await page.goto("/?token=e2e-token");
  await page.getByRole("button", { name: "Import…" }).click();
  await page.getByLabel("Choose file").setInputFiles(
    path.join(import.meta.dirname, "..", "..", "docs", "examples", "meat.csv"),
  );

  // Labels are classes, not targets; the headers are the axis, rounded.
  await expect(page.getByLabel("Role of meat")).toHaveValue("class");
  await expect(page.getByLabel("Role of supplier")).toHaveValue("class");
  await expect(page.getByText("Targets")).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "1868" })).toBeVisible();
  await expect(page.getByText("1868–1005 cm-1")).toBeVisible();

  await page.getByLabel("Role of supplier").selectOption("group");
  await page.getByRole("button", { name: "Import 60 × 448" }).click();

  // The dataset view of v1, not a v2 derived after the import.
  await expect(page.getByRole("tab", { name: /meat/ })).toBeVisible();
  await expect(page.getByLabel("Role of supplier")).toHaveValue("group");
  await expect(page.getByLabel("Role of meat")).toHaveValue("class");
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await expect(outline.getByRole("button", { name: /v1 · 60×448/ })).toBeVisible();
  await expect(outline.getByRole("button", { name: /v2 · 60×448/ })).toHaveCount(0);

  // #483: two roles changed, Discard writes nothing, Create writes one version with both.
  await page.getByLabel("Role of supplier").selectOption("class");
  await page.getByLabel("Role of meat").selectOption("group");
  await page.getByRole("button", { name: "Discard" }).click();
  await expect(page.getByLabel("Role of supplier")).toHaveValue("group");
  await expect(page.getByLabel("Role of meat")).toHaveValue("class");
  await expect(outline.getByRole("button", { name: /v2 · 60×448/ })).toHaveCount(0);

  await page.getByLabel("Role of supplier").selectOption("class");
  await page.getByLabel("Role of meat").selectOption("group");
  await page.getByRole("button", { name: "Create version (2 role changes)" }).click();
  await expect(outline.getByRole("button", { name: /v2 · 60×448/ })).toBeVisible();
  await expect(outline.getByRole("button", { name: /v3 · 60×448/ })).toHaveCount(0);
  await outline.getByRole("button", { name: /v2 · 60×448/ }).dblclick();
  await expect(page.getByTestId("role-changes")).toContainText("Changed from v1:");
  await expect(page.getByTestId("role-changes")).toContainText("supplier → class");
  await expect(page.getByTestId("role-changes")).toContainText("meat → group");
});

test("a run is renamed, and a run and a model are deleted through the confirmation", async ({
  page,
}) => {
  // #414. Everything through the outline and the views; the API only saves
  // the model, which is the analysis tab's job and covered elsewhere.
  const auth = { Authorization: "Bearer e2e-token" };
  await page.goto("/?token=e2e-token");
  const outline = page.getByRole("complementary", { name: "Project outline" });
  const runs = outline.locator(".srow").filter({ hasText: /^Run \d+/ });
  // #475: counted once the outline has drawn them, not as the page opens.
  await expect(runs.nth(1)).toBeVisible();
  expect(await runs.count()).toBeGreaterThan(1);

  // Rename the newest run in place.
  const newest = (await runs.first().innerText()).split("\n")[0].trim();
  await outline.getByRole("button", { name: `Rename ${newest}` }).click();
  const field = outline.getByLabel(`New name for ${newest}`);
  await field.fill("baseline");
  await field.press("Enter");
  await expect(outline.getByRole("button", { name: /^baseline/ })).toBeVisible();
  await page.reload();
  await expect(outline.getByRole("button", { name: /^baseline/ })).toBeVisible();

  // A model, saved so there is one to delete: from a run on the current data.
  await page.getByRole("button", { name: "Run pipeline" }).click();
  await expect(page.locator(".status")).toContainText(/Done|Failed/, { timeout: 120_000 });
  const saved = await page.request.post("/api/results/ridge/save", {
    headers: { ...auth, "Content-Type": "application/json" },
    data: { name: "ridge to delete" },
  });
  expect(saved.status(), await saved.text()).toBe(201);
  await page.reload();
  await outline.getByRole("button", { name: /^ridge to delete/ }).dblclick();
  await expect(page.getByTestId("model-view")).toBeVisible();

  // #481: the run the model came from - the newest - is refused, naming it.
  const dialog = page.getByRole("alertdialog");
  const origin = (await runs.first().innerText()).split("\n")[0].trim();
  await outline.getByRole("button", { name: `Delete ${origin}`, exact: true }).click();
  await dialog.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText("saved model 'ridge to delete' came from it");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(runs.first()).toContainText(origin);

  // Cancel first: nothing goes.
  await outline.getByRole("button", { name: "Delete ridge to delete" }).click();
  await expect(dialog).toContainText("Delete ridge to delete?");
  await expect(dialog).toContainText("artifact file");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(outline.getByRole("button", { name: /^ridge to delete/ })).toBeVisible();

  await outline.getByRole("button", { name: "Delete ridge to delete" }).click();
  await dialog.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(dialog).toHaveCount(0);
  await expect(outline.getByRole("button", { name: /^ridge to delete/ })).toHaveCount(0);
  // Its open tab closed with it.
  await expect(page.getByTestId("model-view")).toHaveCount(0);

  // A run, from its own view.
  const before = await runs.count();
  await outline.getByRole("button", { name: /^baseline/ }).dblclick();
  await expect(page.getByTestId("experiment-view")).toBeVisible();
  await page.getByTestId("experiment-view").getByRole("button", { name: "Delete baseline" }).click();
  await expect(dialog).toContainText("Delete baseline?");
  await dialog.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(outline.getByRole("button", { name: /^baseline/ })).toHaveCount(0);
  await expect(page.getByTestId("experiment-view")).toHaveCount(0);
  await expect(runs).toHaveCount(before);

  // A version the pipeline reads is refused, with the server's reason.
  const source = (await (await page.request.get("/api/pipelines/current", { headers: auth })).json())
    .nodes[0].version_id as string;
  const datasets = await (await page.request.get("/api/projects", { headers: auth })).json();
  const entries = await (
    await page.request.get(`/api/projects/${datasets[0].project_id}/datasets`, { headers: auth })
  ).json();
  const inUse = entries
    .flatMap((entry: { versions: { version_id: string; version: number }[]; dataset: { name: string } }) =>
      entry.versions.map((version) => ({ name: entry.dataset.name, ...version })),
    )
    .find((version: { version_id: string }) => version.version_id === source);
  await outline.getByRole("button", { name: `Delete ${inUse.name} v${inUse.version}` }).click();
  await dialog.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText("the pipeline's Source reads it");
  await dialog.getByRole("button", { name: "Cancel" }).click();
});

test("a second project is created, imported into, and the first switched back to", async ({
  page,
}) => {
  // #415, through the project menu and the in-app folder dialog. The folder
  // is a fresh temporary one, typed in full as a user without a browser to
  // hand would; the browser's own listing is the API test's.
  const auth = { Authorization: "Bearer e2e-token" };
  await page.goto("/?token=e2e-token");
  const first = (await (await page.request.get("/api/projects", { headers: auth })).json())[0];
  const folder = await mkdtemp(path.join(tmpdir(), "cw-second-"));
  const outline = page.getByRole("complementary", { name: "Project outline" });
  try {
    await expect(outline.getByRole("button", { name: /^spectra/ }).first()).toBeVisible();

    await page.getByRole("button", { name: `Project: ${first.name}` }).click();
    await page.getByRole("menuitem", { name: "New project…" }).click();
    const dialog = page.getByRole("dialog", { name: "New project" });
    await dialog.getByLabel("Folder", { exact: true }).fill(folder);
    await dialog.getByLabel("Name").fill("second study");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Project: second study" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "This project is empty" })).toBeVisible();
    // The first project's tabs did not come along.
    await expect(page.getByRole("tab")).toHaveCount(0);

    await page.getByRole("button", { name: "Import data" }).click();
    await page.getByLabel("Choose file").setInputFiles({
      name: "other.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(spectraCsv(20, 24)),
    });
    await page.getByRole("button", { name: "Import 20 × 24" }).click();
    await expect(outline.getByRole("button", { name: /^other/ }).first()).toBeVisible();
    await expect(outline.getByRole("button", { name: /^spectra/ })).toHaveCount(0);

    await page.getByRole("button", { name: "Project: second study" }).click();
    // By folder: every e2e server shares one config home, so names repeat.
    await page.getByRole("menuitem").filter({ hasText: first.directory }).click();
    await expect(page.getByRole("button", { name: `Project: ${first.name}` })).toBeVisible();
    await expect(outline.getByRole("button", { name: /^spectra/ }).first()).toBeVisible();
    await expect(outline.getByRole("button", { name: /^other/ })).toHaveCount(0);
  } finally {
    await page.request.post("/api/projects/open", {
      headers: { ...auth, "Content-Type": "application/json" },
      data: { path: first.directory },
    });
    await rm(folder, { recursive: true, force: true });
  }
});
