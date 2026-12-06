import type {
  CoefficientsPayload,
  CarsPayload,
  ContributionsPayload,
  IplsPayload,
  PcaPayload,
  PermutationPayload,
  TuningCurve,
} from "@/api/queries";

import type { PlotTheme } from "./theme";

/** Traces for the analysis panels. Pure, and tested.
 *
 * Nothing here computes a statistic. Scores, loadings, variances, T², SPE and
 * both limits arrive as data; the only arithmetic is turning the limit and the
 * eigenvalues the server sent into the points of an ellipse, which is drawing,
 * not deciding.
 */

/** The scores as legend entries (#436).
 *
 * A classifier's samples are one trace per class, in the data palette, and a
 * sample beyond the served T² limit keeps its class colour with a --stale
 * outline: the class is what a classification reader looks for first, and
 * an outlier is a warning on a sample rather than a class of its own. Any
 * other model's samples split into within and beyond the limit, the beyond
 * ones in --stale, an outlier being a warning and not a data series. */
export function scoresTraces(pca: PcaPayload, x: number, y: number, theme: PlotTheme) {
  const { hotelling_t2: t2, hotelling_t2_limit: limit } = pca.diagnostics;
  const beyond = (row: number) => t2[row] > limit;
  const group = (name: string, rows: number[], colour: string, outline: boolean) => ({
    type: "scattergl",
    mode: "markers",
    name,
    x: rows.map((row) => pca.scores[row][x]),
    y: rows.map((row) => pca.scores[row][y]),
    text: rows.map((row) => pca.samples[row].sample_id),
    marker: {
      size: 5,
      color: colour,
      line: outline
        ? { width: rows.map((row) => (beyond(row) ? 1.5 : 0)), color: theme.stale }
        : { width: 0 },
    },
    hovertemplate: `%{text} · ${name}<br>%{x:.3f} · %{y:.3f}<extra></extra>`,
  });
  const rows = pca.scores.map((_, row) => row);
  const observed = pca.classification?.observed_class;
  if (pca.classification && observed) {
    return pca.classification.classes.map((name, code) =>
      group(
        name,
        rows.filter((row) => observed[row] === code),
        theme.series[code % theme.series.length],
        true,
      ),
    );
  }
  return [
    group("within T² limit", rows.filter((row) => !beyond(row)), theme.series[0], false),
    group("beyond T² limit", rows.filter(beyond), theme.stale, false),
  ].filter((trace) => trace.x.length > 0);
}

/** The Hotelling T² ellipse, drawn from the limit and the eigenvalues in the
 * payload. `t²  = Σ tᵢ²/λᵢ ≤ limit` is an ellipse with semi-axes
 * `√(limit · λᵢ)`; every number in that comes off the wire. */
export function ellipseTrace(pca: PcaPayload, x: number, y: number, theme: PlotTheme) {
  const limit = pca.diagnostics.hotelling_t2_limit;
  const a = Math.sqrt(limit * pca.eigenvalues[x]);
  const b = Math.sqrt(limit * pca.eigenvalues[y]);
  const points = Array.from({ length: 121 }, (_, index) => (index / 120) * 2 * Math.PI);
  return {
    type: "scattergl",
    mode: "lines",
    x: points.map((angle) => a * Math.cos(angle)),
    y: points.map((angle) => b * Math.sin(angle)),
    line: { width: 1, color: theme.ink3, dash: "dot" },
    hoverinfo: "skip",
    name: "T² limit",
  };
}

export function loadingsTraces(pca: PcaPayload, components: number[], theme: PlotTheme) {
  return components.map((component) => ({
    type: "scattergl",
    mode: "lines",
    x: pca.loadings.axis.values,
    y: pca.loadings.components[component],
    line: { width: 1.3, color: theme.series[component % theme.series.length] },
    name: `PC ${component + 1}`,
    hovertemplate: `PC ${component + 1}<br>%{x:.1f} · %{y:.4f}<extra></extra>`,
  }));
}

/** Per-component variance as bars, cumulative as a line.
 *
 * The bars are layout shapes rather than a `bar` trace: the WebGL bundle this
 * project loads carries scatter and scattergl and nothing else, and a second
 * bundle for five rectangles would be a megabyte for a shape. The invisible
 * marker trace over them is what carries the hover readout.
 */
export function varianceFigure(pca: PcaPayload, theme: PlotTheme) {
  const labels = pca.explained_variance_ratio.map((_, index) => `PC${index + 1}`);
  const percent = pca.explained_variance_ratio.map((value) => value * 100);
  return {
    data: [
      {
        type: "scattergl",
        mode: "markers",
        x: labels,
        y: percent,
        marker: { size: 1, color: theme.series[0], opacity: 0 },
        hovertemplate: "%{x}<br>%{y:.2f}%<extra></extra>",
      },
      {
        type: "scattergl",
        mode: "lines+markers",
        x: labels,
        y: pca.cumulative_explained_variance.map((value) => value * 100),
        line: { width: 1.3, color: theme.ink3 },
        marker: { size: 4, color: theme.ink3 },
        yaxis: "y2",
        hovertemplate: "cumulative %{y:.2f}%<extra></extra>",
      },
    ],
    shapes: percent.map((value, index) => ({
      type: "rect",
      xref: "x",
      yref: "y",
      x0: index - 0.32,
      x1: index + 0.32,
      y0: 0,
      y1: value,
      line: { width: 0 },
      fillcolor: theme.series[0],
      layer: "below",
    })),
  };
}

/** Which samples the server's own limits put outside. Comparison, not
 * statistics: both limits arrived with the payload. */
export function outliers(
  pca: PcaPayload,
): { index: number; sample: string; t2: number; spe: number }[] {
  return pca.samples
    .map((sample, index) => ({
      // The dataset row, which is what a contribution is asked for by (#186).
      index: sample.index,
      sample: sample.sample_id,
      t2: pca.diagnostics.hotelling_t2[index],
      spe: pca.diagnostics.spe[index],
    }))
    .filter(
      (row) =>
        row.t2 > pca.diagnostics.hotelling_t2_limit || row.spe > pca.diagnostics.spe_limit,
    );
}

/** Predicted against measured, with the 1:1 line a reader judges it against.
 *
 * Calibration and held-out rows are separate traces rather than one coloured
 * series: they are different claims — a residual on a row the model was fitted
 * on and one on a row it never saw — and `metrics-and-validation.md` §9 keeps
 * them apart for that reason. Held-out rows take a second *series* colour and
 * an open marker, deliberately not `stale`: that token is a warning about an
 * outlier, and a validation row is not one.
 *
 * The line is drawn from the extremes of the data rather than from a
 * regression of it: it is `y = x`, not a fit, and fitting one here would be
 * deciding something rather than drawing it. */
export function predictedTraces(pca: PcaPayload, theme: PlotTheme) {
  const regression = pca.regression;
  if (!regression) return [];

  const held = pca.validation;
  const all = [
    ...regression.observed,
    ...regression.predicted,
    ...(held?.observed ?? []),
    ...(held?.predicted ?? []),
  ];
  const low = Math.min(...all);
  const high = Math.max(...all);

  const points = (x: number[], y: number[], name: string, colour: string, open: boolean) => ({
    type: "scattergl",
    mode: "markers",
    name,
    x,
    y,
    marker: { size: 5, color: open ? "transparent" : colour, line: { width: 1, color: colour } },
    hovertemplate: `${name}<br>measured %{x:.4g}<br>predicted %{y:.4g}<extra></extra>`,
  });

  return [
    {
      type: "scattergl",
      mode: "lines",
      name: "1:1",
      x: [low, high],
      y: [low, high],
      line: { width: 1, dash: "dot", color: theme.grid },
      hoverinfo: "skip",
      showlegend: false,
    },
    points(regression.observed, regression.predicted, "calibration", theme.series[0], false),
    ...(held?.observed && held.predicted
      ? [points(held.observed, held.predicted, "held out", theme.series[1], true)]
      : []),
  ];
}

/** How a curve's parameter is written: `A` for components, else its own name. */
export function parameterSymbol(curve: TuningCurve | undefined) {
  if (curve?.parameter === "orthogonal components") return "A orth";
  return !curve || curve.parameter === "components" ? "A" : curve.parameter;
}

/** The metric against its named parameter (#373, `metrics-and-validation.md`
 * section 15). One trace, because the curve is one experiment over one fold
 * assignment rather than one per value. */
export function rmsecvTrace(pca: PcaPayload, theme: PlotTheme) {
  const curve = pca.tuning_curve;
  const metric = (curve?.metric ?? "rmsecv").toUpperCase();
  return {
    type: "scattergl",
    mode: "lines+markers",
    x: curve?.values ?? [],
    y: curve?.scores ?? [],
    line: { width: 1.5, color: theme.series[0] },
    marker: { size: 5, color: theme.series[0] },
    hovertemplate: `${parameterSymbol(curve)} = %{x:.4g}<br>${metric} %{y:.4g}<extra></extra>`,
  };
}

/** An OPLS-DA's S-plot (#379, opls.md section 8): one point per variable,
 * covariance with the predictive score against correlation, the variable's
 * axis value on hover. */
export function sPlotTrace(pca: PcaPayload, theme: PlotTheme) {
  return {
    type: "scattergl",
    mode: "markers",
    x: pca.s_plot?.covariance ?? [],
    y: pca.s_plot?.correlation ?? [],
    text: pca.loadings.axis.values.map((value) => value.toFixed(1)),
    marker: { size: 5, color: theme.series[0] },
    hovertemplate: "%{text}<br>cov %{x:.3g} · corr %{y:.3f}<extra></extra>",
  };
}

/** The value the node was fitted with, as a vertical line: the user's choice,
 * which the curve's minimum is read against rather than substituted for. */
export function chosenLine(curve: TuningCurve, theme: PlotTheme) {
  return {
    type: "line",
    yref: "paper",
    x0: curve.chosen,
    x1: curve.chosen,
    y0: 0,
    y1: 1,
    line: { width: 1, dash: "dot", color: theme.ink3 },
  };
}

/** VIP against the node's own axis (#184), with the `VIP = 1` line
 * `pls-regression.md` §8 explains: `Σ VIP² = p`, so 1 is the average and the
 * origin of the rule of thumb. The line is a shape rather than a trace so it
 * neither appears in the legend nor answers a hover. */
export function vipFigure(pca: PcaPayload, theme: PlotTheme) {
  return {
    data: [
      {
        type: "scattergl",
        mode: "lines",
        name: "VIP",
        x: pca.loadings.axis.values,
        y: pca.regression?.vip ?? [],
        line: { width: 1.3, color: theme.series[0] },
        hovertemplate: "%{x:.1f} · VIP %{y:.3f}<extra></extra>",
      },
    ],
    shapes: [
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        y0: 1,
        y1: 1,
        line: { width: 1, dash: "dot", color: theme.ink3 },
      },
    ],
  };
}

/** The folded coefficient vector on the dataset's raw axis (#184), or `null`
 * when the chain cannot be folded - the panel prints the reason instead. */
export function coefficientTrace(payload: CoefficientsPayload, theme: PlotTheme) {
  if (!payload.available || !payload.axis || !payload.coefficients) return null;
  return {
    type: "scattergl",
    mode: "lines",
    name: "b",
    x: payload.axis.values,
    y: payload.coefficients,
    line: { width: 1.3, color: theme.series[1] },
    hovertemplate: "%{x:.1f} · b %{y:.4g}<extra></extra>",
  };
}

/** One sample's contributions to its `T²` or its SPE against the node's axis
 * (#186), filled to zero so a signed `T²` contribution reads as a bar. The
 * numbers are the server's; their sum is the total the panel prints. */
export function contributionTrace(
  payload: ContributionsPayload,
  which: "hotelling_t2" | "spe",
  theme: PlotTheme,
) {
  const values = which === "spe" ? payload.spe.contributions : payload.hotelling_t2.contributions;
  return {
    type: "scattergl",
    mode: "lines",
    name: which === "spe" ? "SPE contribution" : "T² contribution",
    x: payload.axis.values,
    y: values,
    fill: "tozeroy",
    line: { width: 1.2, color: theme.series[which === "spe" ? 1 : 0] },
    hovertemplate: `${payload.sample.sample_id}<br>%{x:.1f} · %{y:.4g}<extra></extra>`,
  };
}

/** Calibration rows the server flagged under any rule (outliers.md section 5),
 * by their position in `samples`. */
function flagged(pca: PcaPayload): Set<number> {
  return new Set((pca.outliers?.flags ?? []).map((flag) => flag.index));
}

/** A limit drawn as a dotted line across the plot, from the server's number. */
function limitLine(x: number[], y: number[], theme: PlotTheme, name: string) {
  return {
    type: "scattergl",
    mode: "lines",
    x,
    y,
    line: { width: 1, color: theme.ink3, dash: "dot" },
    hoverinfo: "skip",
    name,
    showlegend: false,
  };
}

/** The influence plot: T² against Q, each sample named on hover, a flagged
 * one in `stale`, and both limits as the lines it is judged against. */
export function influenceTraces(pca: PcaPayload, theme: PlotTheme) {
  const wise = pca.outliers?.classwise;
  if (wise) return classwiseInfluenceTraces(pca, wise, theme);
  const { hotelling_t2: t2, spe, hotelling_t2_limit: t2Limit, spe_limit: qLimit } = pca.diagnostics;
  const marked = flagged(pca);
  const xMax = Math.max(t2Limit, ...t2) * 1.05;
  const yMax = Math.max(qLimit, ...spe) * 1.05;
  return [
    limitLine([t2Limit, t2Limit], [0, yMax], theme, "T² limit"),
    limitLine([0, xMax], [qLimit, qLimit], theme, "Q limit"),
    {
      type: "scattergl",
      mode: "markers",
      x: t2,
      y: spe,
      text: pca.samples.map((sample) => sample.sample_id),
      marker: {
        size: 5,
        color: t2.map((_, index) => (marked.has(index) ? theme.stale : theme.series[0])),
      },
      hovertemplate: "%{text}<br>T² %{x:.3f} · Q %{y:.3g}<extra></extra>",
    },
  ];
}

/** A ring over each point whose sample is in `samples` (#435): the samples
 * ticked in Flagged samples, or the one under the pointer, found by the
 * sample id every marker trace carries as its text. Drawn as its own trace so
 * the points keep their flag colour underneath. */
export function markedTrace(
  traces: ReturnType<typeof influenceTraces>,
  samples: Set<string>,
  name: string,
  colour: string,
) {
  const x: number[] = [];
  const y: number[] = [];
  const text: string[] = [];
  for (const trace of traces as { mode?: string; x: number[]; y: number[]; text?: string[] }[]) {
    if (trace.mode !== "markers" || !trace.text) continue;
    trace.text.forEach((id, point) => {
      if (!samples.has(id)) return;
      x.push(trace.x[point]);
      y.push(trace.y[point]);
      text.push(id);
    });
  }
  return {
    type: "scattergl",
    mode: "markers",
    name,
    x,
    y,
    text,
    marker: { size: 12, color: "rgba(0,0,0,0)", line: { width: 2, color: colour } },
    hoverinfo: "skip",
    showlegend: false,
  };
}

/** Leverage against studentised residual (outliers.md sections 2 and 3), for a
 * regression: the limit on each, and every sample named on hover. */
export function leverageTraces(pca: PcaPayload, theme: PlotTheme) {
  const block = pca.outliers;
  if (!block?.leverage || !block.studentised_residuals) return [];
  const residuals = block.studentised_residuals;
  const rows = block.leverage
    .map((h, index) => ({ h, r: residuals[index], index }))
    .filter((row): row is { h: number; r: number; index: number } => row.r !== null);
  const marked = flagged(pca);
  const hMax = Math.max(block.limits.leverage, ...block.leverage) * 1.05;
  const rMax = Math.max(block.limits.residual, ...rows.map((row) => Math.abs(row.r))) * 1.05;
  const r = block.limits.residual;
  return [
    limitLine([block.limits.leverage, block.limits.leverage], [-rMax, rMax], theme, "leverage limit"),
    limitLine([0, hMax], [r, r], theme, "residual limit"),
    limitLine([0, hMax], [-r, -r], theme, "residual limit"),
    {
      type: "scattergl",
      mode: "markers",
      x: rows.map((row) => row.h),
      y: rows.map((row) => row.r),
      text: rows.map((row) => pca.samples[row.index].sample_id),
      marker: {
        size: 5,
        color: rows.map((row) => (marked.has(row.index) ? theme.stale : theme.series[0])),
      },
      hovertemplate: "%{text}<br>leverage %{x:.3f} · residual %{y:.2f}<extra></extra>",
    },
  ];
}

/** The positions a threshold keeps (#281): VIP at or above it, or |b| at or
 * above it. Positions on the estimator's own axis, which is what a
 * `select_variables` step on its input selects from. */
export function thresholdSelection(values: number[], threshold: number, absolute: boolean): number[] {
  return values.flatMap((value, index) => ((absolute ? Math.abs(value) : value) >= threshold ? [index] : []));
}

/** The mean spectrum with the selected variables marked on it (#281). */
export function selectionTraces(pca: PcaPayload, selected: number[], theme: PlotTheme) {
  const axis = pca.loadings.axis.values;
  const mean = pca.regression?.x_mean ?? [];
  return [
    {
      type: "scattergl",
      mode: "lines",
      name: "mean spectrum",
      x: axis,
      y: mean,
      line: { width: 1.1, color: theme.ink3 },
      hovertemplate: "%{x:.1f} · %{y:.4g}<extra></extra>",
    },
    {
      type: "scattergl",
      mode: "markers",
      name: "selected",
      x: selected.map((index) => axis[index]),
      y: selected.map((index) => mean[index]),
      marker: { size: 5, color: theme.series[0] },
      hovertemplate: "%{x:.1f} · selected<extra></extra>",
    },
  ];
}

/** iPLS over the spectrum (#282): one bar per interval at its place on the
 * axis, as tall as its RMSECV, the intervals forward selection kept in the
 * series colour, and the full spectrum's RMSECV as the line they are read
 * against. */
export function iplsFigure(payload: IplsPayload, theme: PlotTheme) {
  const kept = new Set(payload.steps.map((step) => step.interval));
  const centre = (one: IplsPayload["intervals"][number]) => (one.axis_start + one.axis_end) / 2;
  return {
    data: [
      {
        type: "bar",
        x: payload.intervals.map(centre),
        y: payload.intervals.map((one) => one.rmsecv),
        width: payload.intervals.map((one) => Math.abs(one.axis_end - one.axis_start) || 1),
        marker: {
          color: payload.intervals.map((_, k) => (kept.has(k) ? theme.series[0] : theme.band)),
        },
        text: payload.intervals.map((one) => `A ${one.n_components}`),
        hovertemplate: "%{x:.1f} · RMSECV %{y:.4g} · %{text}<extra></extra>",
        name: "interval",
      },
    ],
    shapes: [
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        y0: payload.full.rmsecv,
        y1: payload.full.rmsecv,
        line: { width: 1, dash: "dot", color: theme.ink3 },
      },
    ],
  };
}

/** CARS (#283): RMSECV per sampling run, the run kept marked on it. The x
 * axis is the run, and each point names how many variables it kept. */
export function carsTraces(payload: CarsPayload, theme: PlotTheme) {
  const runs = payload.runs.map((_, i) => i + 1);
  const best = payload.runs[payload.best];
  return [
    {
      type: "scattergl",
      mode: "lines+markers",
      name: "RMSECV",
      x: runs,
      y: payload.runs.map((run) => run.rmsecv),
      text: payload.runs.map((run) => `${run.n_variables} variables · A ${run.n_components}`),
      line: { width: 1.2, color: theme.series[0] },
      marker: { size: 3, color: theme.series[0] },
      hovertemplate: "run %{x} · RMSECV %{y:.4g}<br>%{text}<extra></extra>",
    },
    {
      type: "scattergl",
      mode: "markers",
      name: "kept",
      x: [payload.best + 1],
      y: [best.rmsecv],
      marker: { size: 9, color: "transparent", line: { width: 1.5, color: theme.stale } },
      hoverinfo: "skip",
    },
  ];
}

/** The null distribution as twenty bins, with the observed score as a line
 * (#333). Counted here rather than by a histogram trace: the bins are a
 * drawing decision and the counts the reader sees should be the ones drawn. */
export function permutationFigure(payload: PermutationPayload, theme: PlotTheme) {
  const values = payload.null;
  const low = Math.min(...values, payload.observed);
  const high = Math.max(...values, payload.observed);
  const bins = 20;
  const width = (high - low) / bins || 1;
  const counts = new Array<number>(bins).fill(0);
  for (const value of values) counts[Math.min(bins - 1, Math.floor((value - low) / width))] += 1;
  return {
    data: [
      {
        type: "bar",
        x: counts.map((_, k) => low + (k + 0.5) * width),
        y: counts,
        width: width,
        marker: { color: theme.band },
        hovertemplate: "%{x:.4g} · %{y} permutations<extra></extra>",
        name: "permuted",
      },
    ],
    shapes: [
      {
        type: "line",
        yref: "paper",
        x0: payload.observed,
        x1: payload.observed,
        y0: 0,
        y1: 1,
        line: { width: 1.5, color: theme.series[0] },
      },
    ],
  };
}

/** A bootstrap percentile band (#334): the lower bound, then the upper filled
 * down to it. Drawn beneath the line it belongs to, in the band colour, so a
 * stable variable reads as a narrow ribbon and an unstable one as a wide one. */
export function bandTraces(
  x: number[],
  band: { lower: number[]; upper: number[] },
  label: string,
  theme: PlotTheme,
) {
  return [
    {
      type: "scattergl",
      mode: "lines",
      name: `${label} lower`,
      x,
      y: band.lower,
      line: { width: 0, color: theme.band },
      hoverinfo: "skip",
      showlegend: false,
    },
    {
      type: "scattergl",
      mode: "lines",
      name: label,
      x,
      y: band.upper,
      fill: "tonexty",
      fillcolor: theme.band,
      line: { width: 0, color: theme.band },
      hoverinfo: "skip",
      showlegend: false,
    },
  ];
}

/** A classifier's influence plot (#335, outliers.md section 8): each sample's
 * T² and Q as a ratio to its own class's limit, so one line at 1 serves every
 * class, and one trace per class so the legend says which is which. */
function classwiseInfluenceTraces(
  pca: PcaPayload,
  wise: NonNullable<NonNullable<PcaPayload["outliers"]>["classwise"]>,
  theme: PlotTheme,
) {
  const t2 = wise.t2.map((value, i) => value / wise.t2_limit[i]);
  const q = wise.q.map((value, i) => value / wise.q_limit[i]);
  const xMax = Math.max(1, ...t2) * 1.05;
  const yMax = Math.max(1, ...q) * 1.05;
  return [
    limitLine([1, 1], [0, yMax], theme, "T² limit"),
    limitLine([0, xMax], [1, 1], theme, "Q limit"),
    ...wise.classes.map((name, code) => {
      const rows = wise.class_of.flatMap((c, i) => (c === code ? [i] : []));
      return {
        type: "scattergl",
        mode: "markers",
        name,
        x: rows.map((i) => t2[i]),
        y: rows.map((i) => q[i]),
        text: rows.map((i) => pca.samples[i].sample_id),
        marker: { size: 5, color: theme.series[code % theme.series.length] },
        hovertemplate: `%{text} · ${name}<br>T² / limit %{x:.3f} · Q / limit %{y:.3g}<extra></extra>`,
      };
    }),
  ];
}

/** The outlier block, if it is the one for this result (#442).
 *
 * The block comes from its own request, so after an exclusion the tab can
 * hold the new result and the old block for a moment: rows that no longer
 * line up, and a flag past the last sample. That pair is not drawn. */
export function outliersFor(
  pca: PcaPayload,
  block: PcaPayload["outliers"],
): PcaPayload["outliers"] {
  if (!block) return undefined;
  const n = pca.samples.length;
  const rows = block.leverage ?? block.robust_distance ?? block.classwise?.t2;
  if (rows && rows.length !== n) return undefined;
  if (block.flags.some((flag) => flag.index >= n)) return undefined;
  return block;
}
