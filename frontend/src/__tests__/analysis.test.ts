/** The analysis panels draw what the kernel computed, and nothing else.
 *
 * The rule from #48: nothing is computed in the frontend. Scores, loadings,
 * variances, T², SPE and both limits arrive as data. The one piece of
 * arithmetic is turning the limit and the eigenvalues into the points of an
 * ellipse, which is drawing rather than deciding - and it is checked here
 * against the limit the fixture carries.
 */
import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import type { CoefficientsPayload, ContributionsPayload, PcaPayload } from "@/api/queries";
import {
  coefficientTrace,
  contributionTrace,
  ellipseTrace,
  carsTraces,
  influenceTraces,
  iplsFigure,
  leverageTraces,
  loadingsTraces,
  outliers,
  outliersFor,
  bandTraces,
  permutationFigure,
  predictedTraces,
  chosenLine,
  parameterSymbol,
  rmsecvTrace,
  sPlotTrace,
  scoresTraces,
  selectionTraces,
  thresholdSelection,
  varianceFigure,
  vipFigure,
} from "@/plot/analysis";
import type { PlotTheme } from "@/plot/theme";

const FIXTURES = path.resolve(import.meta.dirname, "../../../tests/fixtures/contract");
const pca = (JSON.parse(readFileSync(path.join(FIXTURES, "pca.json"), "utf8")) as Record<string, PcaPayload>)
  .pca_a;

const theme: PlotTheme = {
  ink: "#0F1A18",
  ink3: "#6E7D79",
  surface: "#FFFFFF",
  grid: "#EDF1F0",
  band: "#CBD7D4",
  stale: "#9A6206",
  series: ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"],
  font: "sans",
  mono: "mono",
};

describe("the T² ellipse", () => {
  const ellipse = ellipseTrace(pca, 0, 1, theme);

  it("has the semi-axes the served limit and eigenvalues imply", () => {
    const limit = pca.diagnostics.hotelling_t2_limit;
    expect(Math.max(...(ellipse.x as number[]))).toBeCloseTo(
      Math.sqrt(limit * pca.eigenvalues[0]),
      10,
    );
    expect(Math.max(...(ellipse.y as number[]))).toBeCloseTo(
      Math.sqrt(limit * pca.eigenvalues[1]),
      10,
    );
  });

  it("closes, so it reads as a boundary rather than an arc", () => {
    const x = ellipse.x as number[];
    const y = ellipse.y as number[];
    expect(x[0]).toBeCloseTo(x.at(-1)!, 12);
    expect(y[0]).toBeCloseTo(y.at(-1)!, 12);
  });
});

describe("the scores plot", () => {
  const traces = scoresTraces(pca, 0, 1, theme);
  const limit = pca.diagnostics.hotelling_t2_limit;

  it("plots the components asked for, and names every point", () => {
    const x = traces.flatMap((trace) => trace.x).sort();
    expect(x).toEqual(pca.scores.map((row) => row[0]).sort());
    expect(traces.flatMap((trace) => trace.text)).toContain(pca.samples[0].sample_id);
    traces.forEach((trace) => expect(String(trace.hovertemplate)).toContain("%{text}"));
  });

  it("puts samples beyond the served limit in their own --stale entry", () => {
    const beyond = traces.find((trace) => trace.name === "beyond T² limit")!;
    expect(beyond.marker.color).toBe(theme.stale);
    const ids = pca.samples
      .filter((_, index) => pca.diagnostics.hotelling_t2[index] > limit)
      .map((sample) => sample.sample_id);
    expect(beyond.text).toEqual(ids);
    expect(traces.find((trace) => trace.name === "within T² limit")!.marker.color).toBe(theme.series[0]);
  });

  it("colours a classifier's samples by class, outlining the ones beyond the limit", () => {
    const classes = ["a", "b"];
    const observed = pca.samples.map((_, index) => index % 2);
    const classified = { ...pca, classification: { classes, observed_class: observed } } as typeof pca;
    const byClass = scoresTraces(classified, 0, 1, theme);
    expect(byClass.map((trace) => trace.name)).toEqual(classes);
    expect(byClass[1].marker.color).toBe(theme.series[1]);
    const widths = byClass[0].marker.line.width as number[];
    byClass[0].text.forEach((id, point) => {
      const row = pca.samples.findIndex((sample) => sample.sample_id === id);
      expect(widths[point]).toBe(pca.diagnostics.hotelling_t2[row] > limit ? 1.5 : 0);
    });
  });
});

it("draws loadings against the axis in its real units", () => {
  const traces = loadingsTraces(pca, [0, 1], theme);
  expect(traces).toHaveLength(2);
  expect(traces[0].x).toEqual(pca.loadings.axis.values);
  expect(traces[0].y).toEqual(pca.loadings.components[0]);
  expect(pca.loadings.axis.unit).toBe("nm");
});

it("shows per-component variance as bars and the cumulative as a line", () => {
  const { data, shapes } = varianceFigure(pca, theme);

  // The bars are shapes, because the loaded bundle has no bar trace and a
  // second bundle for five rectangles is not worth a megabyte.
  expect(shapes).toHaveLength(pca.explained_variance_ratio.length);
  expect(shapes[0].y1).toBeCloseTo(pca.explained_variance_ratio[0] * 100, 10);
  expect(shapes[0].y0).toBe(0);
  expect(shapes[0].fillcolor).toBe(theme.series[0]);

  const cumulative = data[1];
  expect(cumulative.yaxis).toBe("y2");
  expect((cumulative.y as number[]).at(-1)).toBeCloseTo(
    pca.cumulative_explained_variance.at(-1)! * 100,
    10,
  );
});

it("lists exactly the samples the served limits put outside", () => {
  const beyond = outliers(pca);
  const expected = pca.samples.filter(
    (_, index) =>
      pca.diagnostics.hotelling_t2[index] > pca.diagnostics.hotelling_t2_limit ||
      pca.diagnostics.spe[index] > pca.diagnostics.spe_limit,
  );
  expect(beyond.map((row) => row.sample)).toEqual(expected.map((sample) => sample.sample_id));
  expect(beyond.length).toBeGreaterThan(0);
  expect(beyond.length).toBeLessThan(pca.n_samples);
});

describe("the T² ellipse on a regression", () => {
  /* A PLS node reaches this screen through the same payload a PCA node does -
   * `task` differs and the shared half does not. The ellipse is drawn from
   * `eigenvalues`, which #142 published as an empty array for a regression, so
   * both radii were `Math.sqrt(limit * undefined)`. Nothing caught it: the
   * frozen `pca.json` fixture is a decomposition and no demo had a PLS node to
   * open. #146 publishes the score variances and this asserts the consequence
   * rather than the cause - radii that are numbers. */
  it("has finite semi-axes, which an absent eigenvalue would not give", () => {
    const regression: PcaPayload = { ...pca, task: "regression" };
    const ellipse = ellipseTrace(regression, 0, 1, theme);

    expect((ellipse.x as number[]).every(Number.isFinite)).toBe(true);
    expect((ellipse.y as number[]).every(Number.isFinite)).toBe(true);
    expect(Math.max(...(ellipse.x as number[]))).toBeGreaterThan(0);
  });
});

describe("a regression's own panels", () => {
  /* `results/{node}` serves these only when `task === "regression"`. The
   * fixture is a decomposition, so a regression payload is built from it -
   * the shared half is genuinely identical, which is the point of #142's
   * additive shape. */
  const pls: PcaPayload = {
    ...pca,
    task: "regression",
    regression: {
      target: "fat",
      observed: [10, 20, 30, 40],
      predicted: [11, 19, 31, 39],
      coefficients: [0.1, 0.2],
      vip: [1.0, 0.9],
      y_loadings: [0.5],
      y_explained_variance_ratio: [0.8],
    },
    metrics: { rmsec: 1.0, rmsecv: 1.2, r2: 0.99 },
    rmsecv_curve: [4.9, 3.2, 2.8, 2.5],
    tuning_curve: {
      parameter: "components",
      metric: "rmsecv",
      values: [1, 2, 3, 4],
      scores: [4.9, 3.2, 2.8, 2.5],
      log: false,
      chosen: 3,
    },
  };

  it("draws calibration against a 1:1 line, and held-out separately", () => {
    const withHeld: PcaPayload = {
      ...pls,
      validation: {
        fold: 0,
        samples: [],
        scores: [],
        hotelling_t2: [],
        spe: [],
        observed: [15, 25],
        predicted: [14, 26],
      },
    };
    const traces = predictedTraces(withHeld, theme);

    expect(traces).toHaveLength(3);
    const [line, calibration, heldOut] = traces as Record<string, unknown>[];
    // y = x across the full extent of both sets, not a fit of either.
    expect(line.x).toEqual([10, 40]);
    expect(line.y).toEqual([10, 40]);
    expect(calibration.name).toBe("calibration");
    expect(heldOut.name).toBe("held out");
  });

  it("omits the held-out trace when the node is not below a split", () => {
    expect(predictedTraces(pls, theme)).toHaveLength(2);
  });

  it("draws nothing at all for a decomposition", () => {
    expect(predictedTraces(pca, theme)).toEqual([]);
  });

  it("draws an OPLS-DA's S-plot, one point per variable named by its axis value (#379)", () => {
    const withSPlot = { ...pls, s_plot: { covariance: [0.2, -0.1], correlation: [0.9, -0.4] } };
    expect(sPlotTrace(withSPlot, theme)).toMatchObject({
      x: [0.2, -0.1],
      y: [0.9, -0.4],
      text: withSPlot.loadings.axis.values.map((value) => value.toFixed(1)),
    });
  });

  it("plots RMSECV against component count starting at one", () => {
    const trace = rmsecvTrace(pls, theme) as Record<string, unknown>;
    expect(trace.x).toEqual([1, 2, 3, 4]);
    expect(trace.y).toEqual([4.9, 3.2, 2.8, 2.5]);
    expect(trace.hovertemplate).toContain("A = %{x");
  });

  it("plots a curve against its own parameter and marks the value fitted (#373)", () => {
    const penalty = {
      ...pls,
      tuning_curve: {
        parameter: "alpha",
        metric: "rmsecv",
        values: [0.01, 0.1, 1, 10],
        scores: [3.1, 2.4, 2.6, 4.0],
        log: true,
        chosen: 1,
      },
    };
    const trace = rmsecvTrace(penalty, theme) as Record<string, unknown>;
    expect(trace.x).toEqual([0.01, 0.1, 1, 10]);
    expect(trace.hovertemplate).toContain("alpha = %{x");
    expect(parameterSymbol(penalty.tuning_curve)).toBe("alpha");
    expect(chosenLine(penalty.tuning_curve, theme)).toMatchObject({ x0: 1, x1: 1, yref: "paper" });
    expect(rmsecvTrace({ ...pls, tuning_curve: undefined }, theme)).toMatchObject({ x: [], y: [] });
    // #375: a value a fold could not fit is a gap in the line, not a point.
    const gapped = { ...penalty.tuning_curve, scores: [3.1, 2.4, null, null] };
    expect((rmsecvTrace({ ...pls, tuning_curve: gapped }, theme) as Record<string, unknown>).y).toEqual(
      [3.1, 2.4, null, null],
    );
  });
});

/** #184: VIP against the node's axis with the VIP = 1 line, and the folded
 * coefficients against the raw axis or nothing, with the reason left to the
 * panel. */
describe("variable importance", () => {
  const pls: PcaPayload = {
    ...pca,
    task: "regression",
    regression: {
      target: "fat",
      observed: [],
      predicted: [],
      coefficients: [],
      vip: pca.loadings.axis.values.map((_, index) => (index % 2 ? 1.4 : 0.6)),
      y_loadings: [],
      y_explained_variance_ratio: [],
    },
  };

  it("draws VIP against the node's own axis, with the rule-of-thumb line at 1", () => {
    const { data, shapes } = vipFigure(pls, theme);
    expect(data[0].x).toEqual(pca.loadings.axis.values);
    expect(data[0].y).toEqual(pls.regression!.vip);
    expect(shapes).toHaveLength(1);
    expect(shapes[0]).toMatchObject({ y0: 1, y1: 1, xref: "paper" });
  });

  it("draws the folded vector against the axis the endpoint sent", () => {
    const folded: CoefficientsPayload = {
      node_id: "pls",
      available: true,
      target: "fat",
      intercept: 2.5,
      coefficients: [0.1, -0.2, 0.3],
      axis: { kind: "wavelength_nm", unit: "nm", values: [850, 852, 854] },
    };
    const trace = coefficientTrace(folded, theme)!;
    expect(trace.x).toEqual([850, 852, 854]);
    expect(trace.y).toEqual([0.1, -0.2, 0.3]);
  });

  it("draws nothing when the chain cannot be folded, leaving the sentence to the panel", () => {
    const refused: CoefficientsPayload = {
      node_id: "pls",
      available: false,
      reason: "SNVTransformer cannot be folded into a coefficient vector",
    };
    expect(coefficientTrace(refused, theme)).toBeNull();
  });
});

/** #186: a picked outlier's contributions, drawn from the server's numbers. */
describe("contributions", () => {
  const payload: ContributionsPayload = {
    node_id: "pca_a",
    sample: { index: 7, sample_id: "C008" },
    axis: { kind: "wavelength_nm", unit: "nm", values: [850, 852, 854] },
    hotelling_t2: { total: 1.5, contributions: [1.0, -0.5, 1.0] },
    spe: { total: 0.06, residual: [0.1, -0.2, 0.1], contributions: [0.01, 0.04, 0.01] },
  };

  it("carries the dataset row on every outlier, so a contribution can be asked for", () => {
    for (const row of outliers(pca)) {
      expect(pca.samples.some((sample) => sample.index === row.index && sample.sample_id === row.sample)).toBe(true);
    }
  });

  it("draws the picked quantity against the node's axis, filled to zero", () => {
    const t2 = contributionTrace(payload, "hotelling_t2", theme);
    expect(t2.x).toEqual([850, 852, 854]);
    expect(t2.y).toEqual([1.0, -0.5, 1.0]);
    expect(t2.fill).toBe("tozeroy");
    const spe = contributionTrace(payload, "spe", theme);
    expect(spe.y).toEqual([0.01, 0.04, 0.01]);
    expect(String(spe.hovertemplate)).toContain("C008");
  });
});

describe("the outlier plots (#278)", () => {
  // The contract fixture predates outliers.md, so the block is added here as
  // the server serves it: two flagged rows, one fitted exactly.
  const n = pca.samples.length;
  const served: PcaPayload = {
    ...pca,
    outliers: {
      leverage: Array.from({ length: n }, (_, i) => (i === 1 ? 0.5 : 0.01)),
      studentised_residuals: Array.from({ length: n }, (_, i) => (i === 2 ? null : i === 3 ? 4 : 0.5)),
      robust_distance: Array.from({ length: n }, () => 1),
      limits: { t2: 10, q: 1, leverage: 0.1, residual: 3, robust: 12 },
      caveats: {},
      dataset_id: "d",
      version_id: "v",
      flags: [
        { index: 1, rules: ["leverage"], n_rules: 1 },
        { index: 3, rules: ["residual"], n_rules: 1 },
      ],
    },
  };

  it("draws T² against Q with both served limits and every sample named", () => {
    const [t2Line, qLine, last] = influenceTraces(served, theme);
    const points = last as { text: string[]; marker: { color: string[] } };
    expect(t2Line.x).toEqual([pca.diagnostics.hotelling_t2_limit, pca.diagnostics.hotelling_t2_limit]);
    expect(qLine.y).toEqual([pca.diagnostics.spe_limit, pca.diagnostics.spe_limit]);
    expect(points.text).toEqual(pca.samples.map((sample) => sample.sample_id));
    const colours = points.marker.color;
    expect(colours[1]).toBe(theme.stale);
    expect(colours[0]).toBe(theme.series[0]);
  });

  it("leaves out a row with no studentised residual and keeps the identity of the rest", () => {
    const points = leverageTraces(served, theme).at(-1) as {
      x: number[];
      text: string[];
      marker: { color: string[] };
    };
    expect(points.x.length).toBe(n - 1);
    expect(points.text).not.toContain(pca.samples[2].sample_id);
    expect(points.text[2]).toBe(pca.samples[3].sample_id);
    expect(points.marker.color[2]).toBe(theme.stale);
  });

  it("uses an outlier block only for the result it was computed on (#442)", () => {
    const block = served.outliers!;
    expect(outliersFor(served, block)).toBe(block);
    // After an exclusion the result is refetched with one sample fewer while
    // the block is still the old one: its last flag points past the end.
    const fewer: PcaPayload = { ...served, n_samples: n - 1, samples: pca.samples.slice(0, n - 1) };
    expect(outliersFor(fewer, block)).toBeUndefined();
    const flaggedLast = { ...block, flags: [{ index: n - 1, rules: ["t2" as const], n_rules: 1 }] };
    expect(outliersFor({ ...served, samples: pca.samples.slice(0, n - 1) }, flaggedLast)).toBeUndefined();
    expect(outliersFor(served, undefined)).toBeUndefined();
  });

  it("draws nothing for a PCA, which has no residuals", () => {
    expect(leverageTraces({ ...served, outliers: { ...served.outliers!, studentised_residuals: null } }, theme)).toEqual([]);
  });
});

describe("a variable selection (#281)", () => {
  it("keeps VIP at or above the cut, and |b| by magnitude", () => {
    expect(thresholdSelection([0.4, 1, 1.7, 0.99], 1, false)).toEqual([1, 2]);
    expect(thresholdSelection([-0.3, 0.1, 0.25, -0.05], 0.2, true)).toEqual([0, 2]);
  });

  it("marks the kept variables on the mean spectrum, at their own wavelengths", () => {
    const mean = pca.loadings.axis.values.map((_, i) => i * 0.01);
    const served: PcaPayload = {
      ...pca,
      regression: {
        target: "fat",
        observed: [],
        predicted: [],
        coefficients: [],
        vip: [],
        y_loadings: [],
        y_explained_variance_ratio: [],
        x_mean: mean,
      },
    };
    const [line, marks] = selectionTraces(served, [2, 5], theme) as { x: number[]; y: number[] }[];
    expect(line.y).toEqual(mean);
    expect(marks.x).toEqual([pca.loadings.axis.values[2], pca.loadings.axis.values[5]]);
    expect(marks.y).toEqual([mean[2], mean[5]]);
  });
});

describe("the iPLS figure (#282)", () => {
  const payload = {
    intervals: [
      { start: 0, stop: 5, axis_start: 850, axis_end: 858, rmsecv: 2.1, n_components: 3 },
      { start: 5, stop: 10, axis_start: 860, axis_end: 868, rmsecv: 1.4, n_components: 4 },
      { start: 10, stop: 15, axis_start: 870, axis_end: 878, rmsecv: 3.0, n_components: 2 },
    ],
    full: { rmsecv: 1.8, n_components: 5 },
    steps: [{ interval: 1, rmsecv: 1.4 }],
    selected: [5, 6, 7, 8, 9],
  };

  it("puts each interval's bar at its place on the axis, the kept one in the series colour", () => {
    const { data, shapes } = iplsFigure(payload, theme);
    const bars = data[0] as { x: number[]; y: number[]; width: number[]; marker: { color: string[] } };
    expect(bars.x).toEqual([854, 864, 874]);
    expect(bars.y).toEqual([2.1, 1.4, 3.0]);
    expect(bars.width).toEqual([8, 8, 8]);
    expect(bars.marker.color).toEqual([theme.band, theme.series[0], theme.band]);
    // The full spectrum's RMSECV is the line they are read against.
    expect(shapes[0].y0).toBe(1.8);
  });
});

describe("the CARS plot (#283)", () => {
  it("draws RMSECV per run and rings the run that was kept", () => {
    const payload = {
      runs: [
        { n_variables: 100, rmsecv: 3.1, n_components: 5 },
        { n_variables: 40, rmsecv: 2.2, n_components: 5 },
        { n_variables: 9, rmsecv: 2.6, n_components: 4 },
      ],
      best: 1,
      seed: 0,
      selected: [1, 2],
    };
    const [line, kept] = carsTraces(payload, theme) as { x: number[]; y: number[]; text?: string[] }[];
    expect(line.x).toEqual([1, 2, 3]);
    expect(line.y).toEqual([3.1, 2.2, 2.6]);
    expect(line.text![2]).toBe("9 variables · A 4");
    expect(kept.x).toEqual([2]);
    expect(kept.y).toEqual([2.2]);
  });
});


describe("the permutation test's figure (#333)", () => {
  it("bins every permuted score, and marks the observed one", () => {
    const payload = {
      node_id: "pls",
      n_permutations: 6,
      observed: 1,
      null: [4, 5, 5, 6, 7, 9],
      p_value: 1 / 7,
      seed: 0,
      greater_is_better: false,
    };
    const figure = permutationFigure(payload, theme);
    const counts = figure.data[0].y as number[];
    expect(counts).toHaveLength(20);
    expect(counts.reduce((total, n) => total + n, 0)).toBe(6);
    expect(figure.shapes[0].x0).toBe(1);
    // The observed value is the low end of the axis, outside every bar.
    expect(counts[0]).toBe(0);
  });
});


describe("bootstrap bands (#334)", () => {
  it("draw the lower bound, then the upper filled down to it", () => {
    const [lower, upper] = bandTraces([1, 2], { lower: [0, 1], upper: [2, 3] }, "VIP band", theme);
    expect(lower.y).toEqual([0, 1]);
    expect(upper.y).toEqual([2, 3]);
    expect(upper.fill).toBe("tonexty");
    expect(lower.fill).toBeUndefined();
  });
});


describe("a classifier's influence plot (#335)", () => {
  it("draws each class's T² and Q as ratios to that class's own limit", () => {
    const pca = {
      samples: [0, 1, 2].map((index) => ({ index, sample_id: `s${index}` })),
      diagnostics: { hotelling_t2: [], spe: [], hotelling_t2_limit: 1, spe_limit: 1, alpha: 0.05 },
      outliers: {
        leverage: [0.1, 0.2, 0.3],
        studentised_residuals: null,
        robust_distance: null,
        limits: {},
        caveats: {},
        flags: [],
        dataset_id: "d",
        version_id: "v",
        classwise: {
          classes: ["a", "b"],
          class_of: [0, 1, 1],
          n_components: [1, 1],
          t2: [2, 3, 8],
          t2_limit: [4, 6, 4],
          q: [1, 1, 1],
          q_limit: [2, 2, 0.5],
          leverage_limit: [1, 1, 1],
        },
      },
    } as unknown as PcaPayload;
    const traces = influenceTraces(pca, theme);
    const [, , a, b] = traces as { name?: string; x: number[]; y: number[] }[];
    expect(a.name).toBe("a");
    expect(a.x).toEqual([0.5]);
    expect(b.x).toEqual([0.5, 2]);
    expect(b.y).toEqual([0.5, 2]);
  });
});
