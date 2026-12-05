import { expect, test, type Page } from "@playwright/test";

/** The spectra view against the stub server: WebGL traces over a density
 * band, the counts the artboard shows, and a plot that follows the theme. */

async function openSpectra(page: Page, node = /^SNV/) {
  await page.goto("/?token=e2e-token");
  const outline = page.getByRole("complementary", { name: "Project outline" });
  await outline.getByRole("button", { name: node }).first().dblclick();
  await expect(page.getByTestId("spectra-plot")).toBeVisible();
  await expect(page.locator(".gl-container canvas").first()).toBeVisible();
}

test("240 spectra arrive as a band plus the drawn subset, and the counts say so", async ({
  page,
}) => {
  await openSpectra(page);
  await expect(page.getByText("240 spectra · 0 highlighted · 100 variables")).toBeVisible();
  await expect(page.getByText("60 of 240 drawn")).toBeVisible();
  await expect(page.getByText("shaded band = full set (240)")).toBeVisible();

  // Tecator is 100 variables wide, so nothing is dropped along the x axis -
  // the screen says which of the two decimations is in play.
  await expect(page.getByText("no x decimation")).toBeVisible();
});

test("highlighting a sample draws it over the band and names it", async ({ page }) => {
  await openSpectra(page);
  await page.getByLabel("Highlight sample").selectOption({ index: 3 });

  await expect(page.getByText("240 spectra · 1 highlighted · 100 variables")).toBeVisible();
  const named = page.locator("text=Highlighted:");
  await expect(named).toBeVisible();

  // The selected sample is drawn at full strength; the others stay faint.
  const opacities = await page.evaluate(() => {
    const plot = document.querySelector("[data-testid=spectra-plot]") as HTMLElement & {
      data?: { opacity?: number; customdata?: number }[];
    };
    return (plot.data ?? []).filter((trace) => typeof trace.customdata === "number").map((t) => t.opacity);
  });
  expect(opacities).toContain(1);
  expect(opacities.filter((value) => value !== 1).length).toBeGreaterThan(50);

  await page.getByRole("button", { name: "Clear highlight" }).click();
  await expect(page.getByText("240 spectra · 0 highlighted · 100 variables")).toBeVisible();
});

test("the band is the token's envelope over the whole set", async ({ page }) => {
  await openSpectra(page);
  const band = await page.evaluate(() => {
    const plot = document.querySelector("[data-testid=spectra-plot]") as HTMLElement & {
      data?: { fill?: string; fillcolor?: string }[];
    };
    const filled = (plot.data ?? []).find((trace) => trace.fill === "tonexty");
    const token = getComputedStyle(document.querySelector(".app")!)
      .getPropertyValue("--band")
      .trim();
    return { fillcolor: filled?.fillcolor, token };
  });
  expect(band.fillcolor).toBe(band.token);
});

test("the axes carry their real units", async ({ page }) => {
  await openSpectra(page);
  const plot = page.getByTestId("spectra-plot");
  await expect(plot).toContainText("wavelength_nm (nm)");
  await expect(plot).toContainText("Absorbance");
});

test("the layers switch, and a source node has only raw", async ({ page }) => {
  await openSpectra(page);
  const group = page.getByRole("group", { name: "Layers" });
  await expect(group.getByRole("button", { name: "Both" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await group.getByRole("button", { name: "Processed" }).click();
  await expect(group.getByRole("button", { name: "Processed" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );

  await openSpectra(page, /^Source/);
  await expect(page.getByRole("group", { name: "Layers" }).getByRole("button", { name: "Processed" })).toBeDisabled();
});

test("Both stacks raw over processed, each on a y-axis that fits it (#437)", async ({ page }) => {
  // A first derivative runs about ±0.1 under absorbance of 2 to 5: on one
  // axis it was a flat line at zero.
  await openSpectra(page, /^SG d1 w11/);
  await expect(page.getByText("Layers", { exact: true })).toBeVisible();
  const layers = page.getByRole("group", { name: "Layers" });
  await expect(layers.getByRole("button", { name: "Both" })).toHaveAttribute("aria-pressed", "true");

  const axes = await page.getByTestId("spectra-plot").evaluate((element) => {
    const plot = element as unknown as {
      data: { yaxis?: string; y: number[]; customdata?: number }[];
      _fullLayout: Record<string, { range: number[]; domain: number[] }>;
    };
    const span = (axis: string) => {
      const values = plot.data
        .filter((trace) => (trace.yaxis ?? "y") === axis && typeof trace.customdata === "number")
        .flatMap((trace) => trace.y);
      return [Math.min(...values), Math.max(...values)];
    };
    return {
      lower: { data: span("y"), range: plot._fullLayout.yaxis.range, domain: plot._fullLayout.yaxis.domain },
      upper: { data: span("y2"), range: plot._fullLayout.yaxis2.range, domain: plot._fullLayout.yaxis2.domain },
    };
  });
  for (const { data, range } of [axes.lower, axes.upper]) {
    // The axis covers its own layer, and is not stretched to the other's.
    expect(range[0]).toBeLessThanOrEqual(data[0]);
    expect(range[1]).toBeGreaterThanOrEqual(data[1]);
    expect(range[1] - range[0]).toBeLessThan(2 * (data[1] - data[0]));
  }
  // Raw above, processed below, apart.
  expect(axes.upper.domain[0]).toBeGreaterThan(axes.lower.domain[1]);
});

test("the plot is drawn from the tokens, in whichever theme is applied", async ({ page }) => {
  await openSpectra(page);
  // Plotly paints the paper on the first main-svg. Reading it back is the
  // only honest check that the plot took the token rather than its default
  // white, which would look right in the light theme and wrong in the dark.
  const paper = () =>
    page.evaluate(
      () => (document.querySelector(".main-svg") as SVGElement | null)?.style.background ?? "",
    );

  expect(await paper()).toContain("rgb(255, 255, 255)");
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  await expect
    .poll(async () => await paper())
    .toContain("rgb(12, 20, 19)");
});
