import Plotly from "plotly.js-gl2d-dist-min";
import { useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import {
  useCoefficients,
  useContributions,
  useExcludeSamples,
  useIpls,
  useCars,
  useNested,
  useBootstrap,
  useJob,
  usePermutation,
  useStartPermutation,
  usePipeline,
  useSavePipeline,
  useOutliers,
  useResults,
  useSaveModel,
  type OutlierRule,
  type PcaPayload,
} from "@/api/queries";
import {
  coefficientTrace,
  contributionTrace,
  ellipseTrace,
  carsTraces,
  influenceTraces,
  iplsFigure,
  leverageTraces,
  markedTrace,
  loadingsTraces,
  outliers,
  predictedTraces,
  chosenLine,
  parameterSymbol,
  rmsecvTrace,
  sPlotTrace,
  scoresTraces,
  selectionTraces,
  thresholdSelection,
  bandTraces,
  permutationFigure,
  varianceFigure,
  vipFigure,
  outliersFor,
} from "@/plot/analysis";
import {
  PLOT_CONFIG,
  ThemeName,
  axisLayout,
  baseLayout,
  readTheme,
  type PlotTheme,
} from "@/plot/theme";
import { applySelection } from "@/canvas/edits";
import { axisTitle, formatNumber } from "@/format";
import { Panel } from "@/screens/analysis/Panel";
import { DownloadButton } from "@/screens/DownloadButton";
import { CannotLoad } from "@/states/CannotLoad";
import { NotRun, notRun } from "@/states/NotRun";

/** One analysis tab, a grid of titled panels - the artboard's answer to open
 * design question 11.1, and the layout Phase 2's predicted-vs-measured panel
 * drops into rather than one that has to be torn up.
 *
 * Nothing here is computed. Scores, loadings, variances, T², SPE and both
 * limits arrive as data; the ellipse is drawn from the limit the server sent.
 */

function usePlot(
  build: (theme: ReturnType<typeof readTheme>) => {
    data: Record<string, unknown>[];
    layout: Record<string, unknown>;
  },
  deps: unknown[],
  /** Called with the x of a clicked point (#439). Read through a ref, so it
   * is bound once, when Plotly has made the div an event source. */
  onClick?: (x: number) => void,
) {
  const host = useRef<HTMLDivElement>(null);
  const themeName = useContext(ThemeName);
  const click = useRef(onClick);
  click.current = onClick;
  useLayoutEffect(() => {
    const element = host.current;
    if (!element) return;
    const theme = readTheme(element);
    const { data, layout } = build(theme);
    void Plotly.react(element, data, { ...baseLayout(theme), ...layout }, PLOT_CONFIG).then(() => {
      const node = element as HTMLDivElement & {
        on?: (event: string, handler: (event: { points: { x?: unknown }[] }) => void) => void;
      };
      if (!click.current || node.dataset.clickBound) return;
      node.dataset.clickBound = "yes";
      node.on?.("plotly_click", (event) => {
        const x = event.points[0]?.x;
        if (typeof x === "number") click.current?.(x);
      });
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, themeName]);
  // #428: purged on unmount only. Purging on every change made each redraw a
  // new WebGL context, and past the browser's limit (about 16) it dropped the
  // oldest live one - the panels at the top of the tab went blank.
  useEffect(() => {
    const element = host.current;
    return () => {
      if (element) Plotly.purge(element);
    };
  }, []);
  return host;
}

/** One legend style for every multi-trace plot (#436): a row above the plot. */
const LEGEND = { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { size: 9.5 } } as const;

function Scores({ pca }: { pca: PcaPayload }) {
  const [x, setX] = useState(0);
  const [y, setY] = useState(1);
  const host = usePlot(
    (theme) => ({
      data: [ellipseTrace(pca, x, y, theme), ...scoresTraces(pca, x, y, theme)],
      layout: {
        xaxis: axisLayout(theme, `${componentName(pca, x)} (${(pca.explained_variance_ratio[x] * 100).toFixed(1)}%)`),
        yaxis: axisLayout(theme, `${componentName(pca, y)} (${(pca.explained_variance_ratio[y] * 100).toFixed(1)}%)`),
        margin: { l: 48, r: 12, t: 8, b: 38 },
        showlegend: true,
        legend: LEGEND,
      },
    }),
    [pca, x, y],
  );

  const choose = (value: number, onChange: (value: number) => void, label: string) => (
    <select
      aria-label={label}
      className="mono"
      value={value}
      onChange={(event) => onChange(Number(event.target.value))}
      style={{
        height: 18,
        borderRadius: 3,
        border: "1px solid var(--rule)",
        background: "var(--surface)",
        color: "var(--ink2)",
        font: "inherit",
        fontSize: 9.5,
      }}
    >
      {pca.explained_variance_ratio.map((_, index) => (
        <option key={index} value={index}>
          {componentName(pca, index)}
        </option>
      ))}
    </select>
  );

  return (
    <Panel
      title="Scores"
      note={
        <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {choose(x, setX, "Scores x axis")}
          {choose(y, setY, "Scores y axis")}
          <span className="mono" style={{ fontSize: 9.5, color: "var(--ink3)" }}>
            Hotelling T² {Math.round((1 - pca.diagnostics.alpha) * 100)}%
            {pca.classification?.observed_class ? " · outlined beyond it" : ""}
          </span>
        </span>
      }
    >
      <div ref={host} data-testid="scores-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

function Loadings({ pca }: { pca: PcaPayload }) {
  const [count, setCount] = useState(2);
  const components = Array.from({ length: count }, (_, index) => index);
  const host = usePlot(
    (theme) => ({
      data: loadingsTraces(pca, components, theme),
      layout: {
        xaxis: axisLayout(theme, axisTitle(pca.loadings.axis)),
        yaxis: axisLayout(theme, "Loading"),
        margin: { l: 48, r: 12, t: 8, b: 38 },
        // #436: more than one line says which is which.
        showlegend: count > 1,
        legend: LEGEND,
      },
    }),
    [pca, count],
  );

  return (
    <Panel
      title="Loadings"
      note={
        <select
          aria-label="Loadings components"
          className="mono"
          value={count}
          onChange={(event) => setCount(Number(event.target.value))}
          style={{
            height: 18,
            borderRadius: 3,
            border: "1px solid var(--rule)",
            background: "var(--surface)",
            color: "var(--ink2)",
            font: "inherit",
            fontSize: 9.5,
          }}
        >
          {[1, 2, 3, 5].map((value) => (
            <option key={value} value={value}>
              PC 1–{value}
            </option>
          ))}
        </select>
      }
    >
      <div ref={host} data-testid="loadings-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

/** VIP on the node's axis, or the coefficient vector folded back to the raw
 * axis (#184). Both are things a reader of a calibration looks at beside the
 * loadings, which is why this sits in the loadings' row. Nothing is computed:
 * VIP arrives in the result and the folded vector from its own endpoint,
 * which answers with a sentence when a step in the chain - SNV, MSC, a
 * baseline - is not a fixed linear map and cannot be folded. */
type ImportanceView = "vip" | "coefficients" | "selection" | "splot";

function VariableImportance({ pca, onRun }: { pca: PcaPayload; onRun?: () => void }) {
  // A PCR has no VIP (pcr.md section 6), so its panel is the coefficients.
  const hasVip = (pca.regression?.vip.length ?? 0) > 0;
  const [view, setView] = useState<ImportanceView>(hasVip ? "vip" : "coefficients");
  // #281: a selection is made on a regression's own axis, over the mean
  // spectrum its estimator saw; #332 extends it to a PLS-DA, on its dummy
  // response. A result served before x_mean was kept is not offered one.
  const selectable =
    (pca.task === "regression" || pca.regression?.method === "plsda") &&
    (pca.regression?.x_mean?.length ?? 0) > 0;
  const coefficients = useCoefficients(pca.node_id);
  const folded = coefficients.data;
  // #334: bootstrap bands, a PLS's or PCR's, computed when asked.
  const bootstrappable = ["pls", "pcr"].includes(pca.regression?.method ?? "");
  const [resamples, setResamples] = useState<number | null>(null);
  const bands = useBootstrap(pca.node_id, bootstrappable ? resamples : null).data;

  const vipHost = usePlot(
    (theme) => {
      const figure = vipFigure(pca, theme);
      return {
        data: [
          ...(bands?.vip ? bandTraces(pca.loadings.axis.values, bands.vip, "VIP band", theme) : []),
          ...figure.data,
        ],
        layout: {
          shapes: figure.shapes,
          xaxis: axisLayout(theme, axisTitle(pca.loadings.axis)),
          yaxis: { ...axisLayout(theme, "VIP"), rangemode: "tozero" },
          margin: { l: 48, r: 12, t: 8, b: 38 },
        },
      };
    },
    [pca, view, bands],
  );
  // #379: an OPLS-DA's S-plot, covariance against correlation with t pred.
  const sPlotHost = usePlot(
    (theme) => ({
      data: pca.s_plot ? [sPlotTrace(pca, theme)] : [],
      layout: {
        xaxis: axisLayout(theme, "Covariance with t pred"),
        yaxis: { ...axisLayout(theme, "Correlation with t pred"), range: [-1.05, 1.05] },
        margin: { l: 48, r: 12, t: 8, b: 38 },
      },
    }),
    [pca, view],
  );
  const coefficientHost = usePlot(
    (theme) => {
      const trace = folded ? coefficientTrace(folded, theme) : null;
      const band =
        folded?.axis && bands?.coefficients
          ? bandTraces(folded.axis.values, bands.coefficients, "b band", theme)
          : [];
      return {
        data: trace ? [...band, trace] : [],
        layout: {
          xaxis: axisLayout(
            theme,
            axisTitle(folded?.axis),
          ),
          yaxis: axisLayout(theme, "Coefficient"),
          margin: { l: 48, r: 12, t: 8, b: 38 },
        },
      };
    },
    [folded, view, bands],
  );

  const choose = (
    <select
      aria-label="Variable importance view"
      className="mono"
      value={view}
      onChange={(event) => setView(event.target.value as ImportanceView)}
      style={{
        height: 18,
        borderRadius: 3,
        border: "1px solid var(--rule)",
        background: "var(--surface)",
        color: "var(--ink2)",
        font: "inherit",
        fontSize: 9.5,
      }}
    >
      {hasVip ? <option value="vip">VIP</option> : null}
      <option value="coefficients">Coefficients, raw axis</option>
      {selectable ? <option value="selection">Select variables</option> : null}
      {pca.s_plot ? <option value="splot">S-plot</option> : null}
    </select>
  );
  const note = (
    <span style={{ display: "flex", gap: 6, alignItems: "center" }}>
      {choose}
      {bootstrappable && view !== "selection" ? (
        <button
          type="button"
          className="btn"
          style={{ fontSize: 9.5, height: 18 }}
          onClick={() => setResamples(200)}
          title="Seeded bootstrap percentile bands, 200 resamples, 95% (pls-regression.md section 16)"
        >
          {bands ? `95% bands · ${bands.n_resamples} resamples` : "Bootstrap"}
        </button>
      ) : null}
    </span>
  );

  return (
    <Panel title="Variable importance" note={note}>
      {view === "selection" && selectable ? (
        <SelectVariables pca={pca} hasVip={hasVip} onRun={onRun} />
      ) : view === "splot" && pca.s_plot ? (
        <div ref={sPlotHost} data-testid="s-plot" style={{ flex: 1, minHeight: 0 }} />
      ) : view === "vip" && hasVip ? (
        <div ref={vipHost} data-testid="vip-plot" style={{ flex: 1, minHeight: 0 }} />
      ) : folded?.available ? (
        <div ref={coefficientHost} data-testid="coefficients-plot" style={{ flex: 1, minHeight: 0 }} />
      ) : (
        <div
          role="note"
          data-testid="coefficients-unavailable"
          className="empty"
          style={{ padding: 12, lineHeight: 1.4 }}
        >
          {/* The server's own sentence, which names the step. "Not available"
              alone would leave the reader guessing which node to blame. */}
          {folded ? folded.reason : coefficients.isError ? "Could not load the coefficients." : "Loading…"}
        </div>
      )}
    </Panel>
  );
}

/** #281: threshold VIP or |b| on the estimator's own axis, see what it keeps
 * over the mean spectrum, and Apply it as a `select_variables` step above a
 * copy of the estimator - which is then run, so the two can be compared.
 *
 * #282: or run iPLS on a PLS, see each interval's RMSECV over the spectrum
 * against the full spectrum's, and Apply the intervals forward selection kept. */
type SelectBy = "vip" | "b" | "ipls" | "cars";

/** What `chosen_by` records for each method (#283). */
const CHOSEN_BY = { vip: "vip", b: "coefficients", ipls: "ipls", cars: "cars" } as const;

function SelectVariables({
  pca,
  hasVip,
  onRun,
}: {
  pca: PcaPayload;
  hasVip: boolean;
  onRun?: () => void;
}) {
  const regression = pca.regression!;
  const valuesOf = (by: "vip" | "b") => (by === "vip" ? regression.vip : regression.coefficients);
  // VIP's conventional cut is 1 (pls-regression.md section 9); |b| has no
  // such number, so it starts at the mean magnitude.
  const cutFor = (by: SelectBy) => {
    if (by === "vip") return "1";
    if (by === "ipls" || by === "cars") return "";
    const b = valuesOf("b");
    return String(Number((b.reduce((sum, v) => sum + Math.abs(v), 0) / b.length).toPrecision(3)));
  };
  const [basis, setBasis] = useState<SelectBy>(hasVip ? "vip" : "b");
  const [threshold, setThreshold] = useState<string>(() => cutFor(hasVip ? "vip" : "b"));
  // iPLS is a computation, run when asked: the box is what will be asked for,
  // `requested` what was.
  const width = pca.n_variables;
  const [intervals, setIntervals] = useState<string>(String(Math.min(20, width)));
  const [requested, setRequested] = useState<number | null>(null);
  const ipls = useIpls(pca.node_id, basis === "ipls" ? requested : null);
  // CARS likewise: the run count asked for, and what was run.
  const [runs, setRuns] = useState<string>("50");
  const [carsRequested, setCarsRequested] = useState<number | null>(null);
  const carsQuery = useCars(pca.node_id, basis === "cars" ? carsRequested : null);
  // #331: the same selection, rerun inside each outer fold. The query string
  // is what the current settings ask for; `validated` is what was asked.
  const nestedQuery =
    basis === "vip" || basis === "b"
      ? `method=${basis}&cut=${encodeURIComponent(threshold)}`
      : basis === "ipls"
        ? `method=ipls&n_intervals=${encodeURIComponent(intervals)}`
        : `method=cars&n_runs=${encodeURIComponent(runs)}`;
  const [validated, setValidated] = useState<string | null>(null);
  const nested = useNested(pca.node_id, validated === nestedQuery ? validated : null);

  // An empty or unreadable box selects nothing rather than everything.
  const cut = threshold.trim() === "" ? Number.NaN : Number(threshold);
  const selected =
    basis === "ipls"
      ? (ipls.data?.selected ?? [])
      : basis === "cars"
        ? (carsQuery.data?.selected ?? [])
        : Number.isFinite(cut)
        ? thresholdSelection(valuesOf(basis), cut, basis === "b")
        : [];
  const pipeline = usePipeline();
  const save = useSavePipeline();
  const [error, setError] = useState<string | null>(null);
  const host = usePlot(
    (theme) => {
      const label = axisTitle(pca.loadings.axis);
      const margin = { l: 48, r: 12, t: 8, b: 38 };
      if (basis === "cars" && carsQuery.data) {
        return {
          data: carsTraces(carsQuery.data, theme),
          layout: {
            xaxis: axisLayout(theme, "Sampling run"),
            yaxis: axisLayout(theme, "RMSECV"),
            margin,
            showlegend: false,
          },
        };
      }
      if (basis === "ipls" && ipls.data) {
        const figure = iplsFigure(ipls.data, theme);
        return {
          data: figure.data,
          layout: {
            shapes: figure.shapes,
            xaxis: axisLayout(theme, label),
            yaxis: { ...axisLayout(theme, "RMSECV"), rangemode: "tozero" },
            margin,
          },
        };
      }
      return {
        data: selectionTraces(pca, selected, theme),
        layout: { xaxis: axisLayout(theme, label), yaxis: axisLayout(theme, "Mean"), margin },
      };
    },
    [pca, basis, ipls.data, carsQuery.data, selected.join(",")],
  );
  const apply = async () => {
    setError(null);
    try {
      if (!pipeline.data) throw new Error("The pipeline has not loaded yet.");
      await save.mutateAsync(
        applySelection(pipeline.data.nodes, pca.node_id, selected, CHOSEN_BY[basis]),
      );
      onRun?.();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "The selection could not be applied.");
    }
  };
  const problem =
    error ??
    (basis === "ipls" && ipls.isError
      ? ipls.error.message
      : basis === "cars" && carsQuery.isError
        ? carsQuery.error.message
        : nested.isError
          ? nested.error.message
          : null);
  return (
    <>
      <div
        className="mono"
        style={{ display: "flex", alignItems: "center", gap: 6, padding: "4px 10px", fontSize: 10 }}
      >
        <select
          aria-label="Select by"
          value={basis}
          onChange={(event) => {
            const next = event.target.value as SelectBy;
            setBasis(next);
            setThreshold(cutFor(next));
          }}
        >
          {hasVip ? <option value="vip">VIP ≥</option> : null}
          {/* A PLS-DA of three or more classes has a coefficient vector per class. */}
          {regression.coefficients.length > 0 ? <option value="b">|b| ≥</option> : null}
          {/* iPLS fits PLS models (variable-selection.md section 2). */}
          {hasVip ? <option value="ipls">iPLS</option> : null}
          {hasVip ? <option value="cars">CARS</option> : null}
        </select>
        {basis === "cars" ? (
          <>
            <input
              aria-label="Sampling runs"
              value={runs}
              onChange={(event) => setRuns(event.target.value)}
              style={{ width: 40 }}
            />
            <button
              type="button"
              className="btn"
              disabled={carsQuery.isFetching}
              onClick={() => setCarsRequested(Number(runs))}
            >
              {carsQuery.isFetching ? "Running…" : "Run CARS"}
            </button>
          </>
        ) : basis === "ipls" ? (
          <>
            <input
              aria-label="Intervals"
              value={intervals}
              onChange={(event) => setIntervals(event.target.value)}
              style={{ width: 40 }}
            />
            <button
              type="button"
              className="btn"
              disabled={ipls.isFetching}
              onClick={() => setRequested(Number(intervals))}
            >
              {ipls.isFetching ? "Running…" : "Run iPLS"}
            </button>
          </>
        ) : (
          <input
            aria-label="Threshold"
            value={threshold}
            onChange={(event) => setThreshold(event.target.value)}
            style={{ width: 64 }}
          />
        )}
        <span data-testid="selection-count">
          {selected.length} of {width}
        </span>
        <button
          type="button"
          className="btn"
          disabled={selected.length === 0 || save.isPending}
          onClick={() => void apply()}
        >
          Apply selection
        </button>
        <button
          type="button"
          className="btn"
          disabled={nested.isFetching}
          onClick={() => setValidated(nestedQuery)}
        >
          {nested.isFetching ? "Validating…" : "Validate (nested)"}
        </button>
      </div>
      {nested.data ? (
        <p data-testid="nested-result" className="mono" style={{ margin: "2px 10px", fontSize: 10 }}>
          Nested RMSECV {nested.data.outer_rmsecv.toPrecision(4)} · selected on every sample{" "}
          {nested.data.inner_rmsecv.toPrecision(4)} · {nested.data.n_outer_folds} outer ×{" "}
          {nested.data.inner_splits} inner folds
        </p>
      ) : null}
      {problem ? (
        <p role="alert" className="mono" style={{ margin: "2px 10px", fontSize: 10, color: "var(--fail)" }}>
          {problem}
        </p>
      ) : null}
      <div ref={host} data-testid="selection-plot" style={{ flex: 1, minHeight: 0 }} />
    </>
  );
}

function Variance({ pca }: { pca: PcaPayload }) {
  const host = usePlot(
    (theme) => {
      const figure = varianceFigure(pca, theme);
      return {
      data: figure.data,
      layout: {
        shapes: figure.shapes,
        xaxis: axisLayout(theme, "Component"),
        yaxis: { ...axisLayout(theme, "Explained (%)"), rangemode: "tozero" },
        yaxis2: {
          ...axisLayout(theme, "Cumulative (%)"),
          overlaying: "y",
          side: "right",
          range: [0, 105],
        },
        margin: { l: 44, r: 42, t: 8, b: 38 },
      },
      };
    },
    [pca],
  );
  const cumulative = pca.cumulative_explained_variance.at(-1)! * 100;
  return (
    <Panel title="Explained variance" note={`cumulative ${cumulative.toFixed(1)}%`} width={340}>
      <div ref={host} data-testid="variance-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

/** Exported for its test: the caveat is a sentence the kernel wrote, and the
 * panel's one job with it is to put it beside the number it qualifies. */
export function Diagnostics({
  pca,
  picked = null,
  onPick,
}: {
  pca: PcaPayload;
  /** The dataset row whose contributions are open, if any (#186). */
  picked?: number | null;
  onPick?: (index: number) => void;
}) {
  const beyond = outliers(pca);
  const { diagnostics } = pca;
  return (
    <Panel title="Diagnostics" note={`α = ${diagnostics.alpha}`}>
      <div style={{ padding: "6px 0", borderBottom: "1px solid var(--rule2)" }}>
        <div className="kv">
          <b>Hotelling T² limit</b>
          <span>{diagnostics.hotelling_t2_limit.toFixed(4)}</span>
        </div>
        <div className="kv">
          <b>SPE limit</b>
          <span>{diagnostics.spe_limit.toExponential(3)}</span>
        </div>
        {diagnostics.spe_limit_caveat ? (
          // #71: a limit outside its approximation's domain is drawn, and
          // said to be. The sentence is the kernel's, not one written here.
          <p
            role="note"
            data-testid="spe-limit-caveat"
            className="mono"
            style={{ margin: "2px 12px 4px", fontSize: 10, color: "var(--stale)", lineHeight: 1.35 }}
          >
            {diagnostics.spe_limit_caveat}
          </p>
        ) : null}
        <div className="kv">
          <b>Rank</b>
          <span>{pca.rank}</span>
        </div>
        <div className="kv">
          <b>Beyond a limit</b>
          <span>
            {beyond.length} of {pca.n_samples}
          </span>
        </div>
      </div>
      <div style={{ flex: 1, minHeight: 0, overflow: "auto" }}>
        <table>
          <thead>
            <tr>
              <th style={{ width: 74 }}>Sample</th>
              <th className="n">T²</th>
              <th className="n">SPE</th>
            </tr>
          </thead>
          <tbody>
            {beyond.slice(0, 40).map((row) => (
              // A row opens the sample's contributions (#186): which
              // variables put it beyond the limit is the next question.
              <tr
                key={row.sample}
                data-testid="outlier-row"
                data-index={row.index}
                role={onPick ? "button" : undefined}
                tabIndex={onPick ? 0 : undefined}
                aria-pressed={onPick ? picked === row.index : undefined}
                onClick={onPick ? () => onPick(row.index) : undefined}
                onKeyDown={
                  onPick
                    ? (event) => {
                        if (event.key === "Enter" || event.key === " ") onPick(row.index);
                      }
                    : undefined
                }
                style={{
                  cursor: onPick ? "pointer" : undefined,
                  background: picked === row.index ? "var(--sunken)" : undefined,
                }}
              >
                <td className="mono" style={{ color: "var(--ink)" }}>
                  {row.sample}
                </td>
                <td
                  className="n"
                  style={
                    row.t2 > diagnostics.hotelling_t2_limit ? { color: "var(--stale)" } : undefined
                  }
                >
                  {row.t2.toFixed(3)}
                </td>
                <td
                  className="n"
                  style={row.spe > diagnostics.spe_limit ? { color: "var(--stale)" } : undefined}
                >
                  {row.spe.toExponential(2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

/** Which variables put a picked sample where the diagnostics show it (#186,
 * `pca.md` §7 and §8): signed `T²` contributions or squared residuals against
 * the node's axis, served by the contributions endpoint and drawn, not
 * computed. Empty until a row in the diagnostics table is picked. */
function Contributions({ pca, sample }: { pca: PcaPayload; sample: number | null }) {
  const [which, setWhich] = useState<"hotelling_t2" | "spe">("hotelling_t2");
  const contributions = useContributions(sample === null ? undefined : pca.node_id, sample);
  const payload = contributions.data;
  const host = usePlot(
    (theme) => ({
      data: payload ? [contributionTrace(payload, which, theme)] : [],
      layout: {
        xaxis: axisLayout(theme, axisTitle(pca.loadings.axis)),
        yaxis: axisLayout(theme, which === "spe" ? "e²" : "T² contribution"),
        margin: { l: 48, r: 12, t: 8, b: 38 },
      },
    }),
    [payload, which],
  );
  const total = payload ? (which === "spe" ? payload.spe.total : payload.hotelling_t2.total) : null;
  const choose = (
    <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <select
        aria-label="Contribution view"
        className="mono"
        value={which}
        onChange={(event) => setWhich(event.target.value as "hotelling_t2" | "spe")}
        style={{
          height: 18,
          borderRadius: 3,
          border: "1px solid var(--rule)",
          background: "var(--surface)",
          color: "var(--ink2)",
          font: "inherit",
          fontSize: 9.5,
        }}
      >
        <option value="hotelling_t2">T²</option>
        <option value="spe">SPE</option>
      </select>
      {payload ? (
        <span className="mono" style={{ fontSize: 9.5, color: "var(--ink3)" }} data-testid="contributions-note">
          {payload.sample.sample_id} · Σ = {total!.toPrecision(4)}
        </span>
      ) : null}
    </span>
  );
  return (
    <Panel title="Contributions" note={choose}>
      {sample === null ? (
        <div className="empty" data-testid="contributions-empty" style={{ padding: 12 }}>
          Pick a sample in the diagnostics table to see which variables put it there.
        </div>
      ) : contributions.isError ? (
        <div className="empty" role="note" data-testid="contributions-unavailable" style={{ padding: 12 }}>
          {contributions.error instanceof Error ? contributions.error.message : "Could not load."}
        </div>
      ) : (
        <div ref={host} data-testid="contributions-plot" style={{ flex: 1, minHeight: 0 }} />
      )}
    </Panel>
  );
}

/** `metrics-and-validation.md` §11: a metric that could not be computed is
 * absent, never zero and never NaN, and absence renders as an em dash. RMSECV
 * and Q² really are missing above a split and SEC really is missing when
 * `n - A - 1 <= 0`, so printing 0.0000 would assert something false. */
function metric(value: number | undefined, digits = 4) {
  return value === undefined ? "—" : formatNumber(value, digits);
}

/** One row of the panel grid. It keeps a plot's height once the grid has
 * more rows than fit, and scrolls instead (#278). */
const ROW = { display: "flex", gap: 12, flex: 1, minHeight: 240 } as const;

/** outliers.md section 5's rules as the flags table prints them. */
const RULE_LABELS: Record<OutlierRule, string> = {
  t2: "T²",
  q: "Q",
  leverage: "leverage",
  residual: "residual",
  robust: "robust distance",
};

/** The samples ticked in Flagged samples and the one hovered there, by
 * sample id (#435), so both outlier plots can ring them. */
interface Marked {
  ticked: Set<string>;
  hovered: string | null;
}

function withMarked(
  traces: ReturnType<typeof influenceTraces>,
  marked: Marked,
  theme: PlotTheme,
) {
  return [
    ...traces,
    markedTrace(traces, marked.ticked, "Ticked", theme.ink),
    markedTrace(traces, new Set(marked.hovered ? [marked.hovered] : []), "Hovered", theme.ink3),
  ];
}

function Influence({ pca, marked }: { pca: PcaPayload; marked: Marked }) {
  // #335: a classifier's samples are measured against their own class's limits.
  const wise = Boolean(pca.outliers?.classwise);
  const host = usePlot(
    (theme) => ({
      data: withMarked(influenceTraces(pca, theme), marked, theme),
      layout: {
        xaxis: axisLayout(theme, wise ? "T² / own class's limit" : "Hotelling T²"),
        yaxis: axisLayout(theme, wise ? "Q / own class's limit" : "Q (SPE)"),
        showlegend: wise,
        margin: { l: 52, r: 12, t: 8, b: 38 },
      },
    }),
    [pca, marked],
  );
  return (
    <Panel title={wise ? "Influence, by class" : "Influence"} note={`α = ${pca.diagnostics.alpha}`}>
      <div ref={host} data-testid="influence-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

function LeverageResidual({ pca, marked }: { pca: PcaPayload; marked: Marked }) {
  const host = usePlot(
    (theme) => ({
      data: withMarked(leverageTraces(pca, theme), marked, theme),
      layout: {
        xaxis: axisLayout(theme, "Leverage"),
        yaxis: axisLayout(theme, "Studentised residual"),
        margin: { l: 52, r: 12, t: 8, b: 38 },
      },
    }),
    [pca, marked],
  );
  const caveat = pca.outliers?.caveats.residual ?? pca.outliers?.caveats.leverage;
  return (
    <Panel title="Leverage vs residual" note={`limit ${pca.outliers?.limits.leverage.toFixed(3)}`}>
      {caveat ? (
        <div className="empty" style={{ padding: 12 }} role="note">
          {caveat}
        </div>
      ) : (
        <div ref={host} data-testid="leverage-plot" style={{ flex: 1, minHeight: 0 }} />
      )}
    </Panel>
  );
}

/** The flags table (outliers.md section 5): every calibration row that breaks
 * a rule, and which. A flag asks for a look, not a removal - so a row opens
 * the sample's contributions, as the diagnostics table's do. */
function Flags({
  pca,
  picked,
  onPick,
  onExcluded,
  ticked,
  setTicked,
  onHover,
}: {
  pca: PcaPayload;
  picked: number | null;
  onPick: (index: number) => void;
  /** Called once the derived version exists, to run the pipeline on it (#279). */
  onExcluded?: () => void;
  /** Ticked rows, by dataset row: what an exclusion is made of (#279). Held
   * by the outlier row so the plots beside it can ring them (#435). */
  ticked: Set<number>;
  setTicked: React.Dispatch<React.SetStateAction<Set<number>>>;
  onHover: (index: number | null) => void;
}) {
  const exclude = useExcludeSamples();
  const block = pca.outliers;
  if (!block) return null;
  const caveats = Object.entries(block.caveats) as [OutlierRule, string][];
  const toggle = (row: number) =>
    setTicked((current) => {
      const next = new Set(current);
      if (next.has(row)) next.delete(row);
      else next.add(row);
      return next;
    });
  return (
    <Panel title="Flagged samples" note={`${block.flags.length} of ${pca.n_samples}`} width={300}>
      {/* Flagging is the diagnostics' job; leaving a sample out is the user's
          (outliers.md section 1). It writes a derived version, as the dataset
          table's exclusion does, and the pipeline reruns on it. */}
      {/* #435: always there, so ticking the first row does not move the rest
          from under the pointer. */}
      <div style={{ padding: "6px 12px", borderBottom: "1px solid var(--rule2)" }}>
          <button
            type="button"
            className="btn"
            disabled={exclude.isPending || ticked.size === 0}
            title={ticked.size === 0 ? "Tick the samples to leave out" : undefined}
            onClick={() =>
              exclude.mutate(
                {
                  datasetId: block.dataset_id,
                  fromVersionId: block.version_id,
                  exclude: [...ticked],
                },
                {
                  onSuccess: () => {
                    setTicked(new Set());
                    onExcluded?.();
                  },
                },
              )
            }
          >
            {ticked.size === 0 ? "Exclude and rerun" : `Exclude ${ticked.size} and rerun`}
          </button>
      </div>
      {exclude.error ? (
        <p role="alert" className="mono" style={{ margin: "4px 12px", fontSize: 10, color: "var(--fail)" }}>
          {exclude.error.message}
        </p>
      ) : null}
      {caveats.map(([rule, sentence]) => (
        <p
          key={rule}
          role="note"
          className="mono"
          style={{ margin: "4px 12px", fontSize: 10, color: "var(--stale)", lineHeight: 1.35 }}
        >
          {RULE_LABELS[rule]}: {sentence}
        </p>
      ))}
      <div style={{ flex: 1, minHeight: 0, overflow: "auto" }}>
        <table>
          <thead>
            <tr>
              <th style={{ width: 26 }} aria-label="Exclude" />
              <th style={{ width: 74 }}>Sample</th>
              <th style={{ width: 22 }} title="Rules broken">#</th>
              <th>Rules</th>
            </tr>
          </thead>
          <tbody>
            {block.flags.map((flag) => {
              const sample = pca.samples[flag.index];
              return (
                <tr
                  key={sample.index}
                  data-testid="flag-row"
                  data-index={sample.index}
                  // #421: the row is clicked with the mouse; from the
                  // keyboard, its sample is the button (a row holding the
                  // checkbox cannot also be one).
                  onClick={() => onPick(sample.index)}
                  onMouseEnter={() => onHover(sample.index)}
                  onMouseLeave={() => onHover(null)}
                  style={{
                    cursor: "pointer",
                    background: picked === sample.index ? "var(--sunken)" : undefined,
                  }}
                >
                  {/* Its own control: ticking a row is not opening it. */}
                  <td onClick={(event) => event.stopPropagation()}>
                    <input
                      type="checkbox"
                      aria-label={`Exclude ${sample.sample_id}`}
                      checked={ticked.has(sample.index)}
                      onChange={() => toggle(sample.index)}
                    />
                  </td>
                  <td className="mono" style={{ color: "var(--ink)" }}>
                    <button
                      type="button"
                      className="cellbtn"
                      aria-pressed={picked === sample.index}
                      onClick={(event) => {
                        event.stopPropagation();
                        onPick(sample.index);
                      }}
                    >
                      {sample.sample_id}
                    </button>
                  </td>
                  <td className="mono" data-testid="flag-count">
                    {flag.n_rules}
                  </td>
                  <td className="mono" style={{ color: "var(--stale)" }}>
                    {flag.rules.map((rule) => RULE_LABELS[rule]).join(" · ")}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

/** The outlier row (#278), fetched on its own (#314) so the panels above draw
 * while the robust-distance search runs. */
function OutlierRow({
  pca,
  nodeId,
  picked,
  onPick,
  onRun,
}: {
  pca: PcaPayload;
  nodeId: string;
  picked: number | null;
  onPick: (index: number) => void;
  onRun?: () => void;
}) {
  const query = useOutliers(nodeId, true);
  const block = outliersFor(pca, query.data);
  const [ticked, setTicked] = useState<Set<number>>(new Set());
  const [hovered, setHovered] = useState<number | null>(null);
  const marked = useMemo<Marked>(
    () => ({
      ticked: new Set([...ticked].map((index) => pca.samples[index]?.sample_id ?? "")),
      hovered: hovered === null ? null : (pca.samples[hovered]?.sample_id ?? null),
    }),
    [ticked, hovered, pca],
  );
  if (!block) {
    return (
      <div data-testid="outliers-row" style={ROW}>
        <Panel title="Outliers">
          <div className="empty" style={{ padding: 12 }} role={query.isError ? "alert" : undefined}>
            {query.isError ? query.error.message : "Computing the outlier diagnostics…"}
          </div>
        </Panel>
      </div>
    );
  }
  const diagnosed = { ...pca, outliers: block };
  return (
    <div data-testid="outliers-row" style={ROW}>
      <Influence pca={diagnosed} marked={marked} />
      {block.studentised_residuals !== null || block.caveats.residual ? (
        <LeverageResidual pca={diagnosed} marked={marked} />
      ) : null}
      <Flags
        pca={diagnosed}
        picked={picked}
        onPick={onPick}
        onExcluded={onRun}
        ticked={ticked}
        setTicked={setTicked}
        onHover={setHovered}
      />
    </div>
  );
}

function PredictedVsMeasured({ pca }: { pca: PcaPayload }) {
  const host = usePlot(
    (theme) => ({
      data: predictedTraces(pca, theme),
      layout: {
        xaxis: axisLayout(theme, `Measured ${pca.regression?.target ?? ""}`),
        yaxis: axisLayout(theme, "Predicted"),
        margin: { l: 48, r: 12, t: 8, b: 38 },
        showlegend: true,
        legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { size: 9.5 } },
      },
    }),
    [pca],
  );
  const held = pca.validation?.observed?.length ?? 0;
  return (
    <Panel
      title="Predicted vs measured"
      // #330: the model is fitted on every sample; the held-out points are
      // fold 0's model's, which never saw them.
      note={held ? `${pca.n_samples} fitted · ${held} held out (fold 0)` : `${pca.n_samples} samples`}
    >
      <div ref={host} data-testid="predicted-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

/** The fewest components whose RMSECV is within one standard deviation of
 * the curve's lowest (#439), the spread being the folds' at that lowest, as
 * docs/examples/pls.md teaches. Undefined for a curve that is not over
 * components or a result served before the spread was. */
export function oneSdChoice(pca: PcaPayload): number | undefined {
  const curve = pca.tuning_curve;
  const spread = pca.metrics?.rmsecv_std_at_min;
  if (!curve || spread === undefined || curve.parameter !== "components") return undefined;
  const scores = curve.scores.filter((score): score is number => score !== null);
  if (!scores.length) return undefined;
  const lowest = Math.min(...scores);
  const index = curve.scores.findIndex((score) => score !== null && score <= lowest + spread);
  return index < 0 ? undefined : curve.values[index];
}

function RmsecvCurve({
  pca,
  onPick,
}: {
  pca: PcaPayload;
  /** #439: a point on a components curve sets the node to it and reruns. */
  onPick?: (components: number) => void;
}) {
  const curve = pca.tuning_curve;
  const metric = (curve?.metric ?? "rmsecv").toUpperCase();
  const pickable = Boolean(
    onPick && curve && (curve.parameter === "components" || curve.parameter === "orthogonal components"),
  );
  const rule = oneSdChoice(pca);
  const host = usePlot(
    (theme) => ({
      data: [
        rmsecvTrace(pca, theme),
        ...(rule !== undefined && curve
          ? [
              {
                type: "scattergl",
                mode: "markers",
                name: "one SD",
                x: [rule],
                y: [curve.scores[curve.values.indexOf(rule)]],
                marker: { size: 13, color: "rgba(0,0,0,0)", line: { width: 2, color: theme.ink } },
                hovertemplate: `fewest within one SD of the lowest: ${rule}<extra></extra>`,
              },
            ]
          : []),
      ],
      layout: {
        // #373: against the model's own parameter, on a log axis when its
        // grid is log-spaced, with the value fitted marked.
        xaxis: {
          ...axisLayout(theme, curve?.parameter === "components" || !curve ? "Components" : curve.parameter),
          ...(curve?.log ? { type: "log" } : { dtick: 1 }),
        },
        yaxis: { ...axisLayout(theme, metric), rangemode: "tozero" },
        shapes: curve ? [chosenLine(curve, theme)] : [],
        margin: { l: 48, r: 12, t: 8, b: 38 },
      },
    }),
    [pca, rule],
    pickable
      ? (x) => {
          const components = curve!.parameter === "orthogonal components" ? x + 1 : x;
          if (x !== curve!.chosen) onPick!(components);
        }
      : undefined,
  );
  // The minimum is reported, never chosen: §9 and §15 say picking the value
  // there and then quoting that minimum as the model's expected error is
  // optimistic, and that it is the user's call rather than the application's.
  const symbol = parameterSymbol(curve);
  const fitted = (curve?.scores ?? []).filter((score): score is number => score !== null);
  const best = fitted.length
    ? curve!.values[curve!.scores.indexOf(Math.min(...fitted))]
    : undefined;
  const note =
    curve && best !== undefined
      ? `fitted at ${symbol} = ${curve.chosen} · lowest at ${symbol} = ${best}${
          rule !== undefined ? ` · one SD at ${symbol} = ${rule}` : ""
        }${pickable ? " · click a point to fit it" : ""}`
      : // #376: cross-validated, but with nothing to tune - an MLR.
        pca.metrics?.rmsecv !== undefined
        ? "no parameter to tune"
        : "needs a split";
  return (
    <Panel title={metric} note={note} width={340}>
      <div
        ref={host}
        data-testid="rmsecv-plot"
        style={{ flex: 1, minHeight: 0, cursor: pickable ? "pointer" : undefined }}
      />
    </Panel>
  );
}

/** `metrics-and-validation.md` section 14 (#333): is the model better than
 * chance? The response is permuted N times, the whole cross-validation rerun
 * on each, and the observed score placed in that null. A job, because it is
 * the cross-validation N times over. */
function PermutationTest({ pca }: { pca: PcaPayload }) {
  const [count, setCount] = useState("100");
  const [jobId, setJobId] = useState<string | null>(null);
  const start = useStartPermutation(pca.node_id);
  const job = useJob(jobId);
  const done = job.data?.status === "succeeded";
  const result = usePermutation(jobId, done);
  const host = usePlot(
    (theme) => {
      if (!result.data) return { data: [], layout: { margin: { l: 48, r: 12, t: 8, b: 38 } } };
      const figure = permutationFigure(result.data, theme);
      return {
        data: figure.data,
        layout: {
          shapes: figure.shapes,
          xaxis: axisLayout(theme, result.data.greater_is_better ? "CV accuracy" : "RMSECV"),
          yaxis: axisLayout(theme, "Permutations"),
          margin: { l: 48, r: 12, t: 8, b: 38 },
          showlegend: false,
        },
      };
    },
    [result.data],
  );
  const running = job.data?.status === "queued" || job.data?.status === "running";
  const failed = job.data?.status === "failed" ? job.data.message : null;
  return (
    <Panel
      title="Permutation test"
      note={
        result.data
          ? `p = ${result.data.p_value.toPrecision(3)} · ${result.data.n_permutations} permutations · seed ${result.data.seed}`
          : "is it better than chance?"
      }
    >
      <div
        className="mono"
        style={{ display: "flex", alignItems: "center", gap: 6, padding: "4px 10px", fontSize: 10 }}
      >
        <label htmlFor="permutation-count">Permutations</label>
        <input
          id="permutation-count"
          value={count}
          inputMode="numeric"
          onChange={(event) => setCount(event.target.value)}
          style={{ width: 48 }}
        />
        <button
          type="button"
          className="btn"
          disabled={running || start.isPending}
          onClick={() =>
            start.mutate(Number(count), { onSuccess: (submitted) => setJobId(submitted.job_id) })
          }
        >
          {running ? `Running… ${Math.round((job.data?.progress ?? 0) * 100)}%` : "Run permutation test"}
        </button>
      </div>
      {failed || start.error ? (
        <p role="alert" className="mono" style={{ margin: "2px 10px", fontSize: 10, color: "var(--fail)" }}>
          {failed ?? start.error?.message}
        </p>
      ) : null}
      {/* #440: no empty axes before it has run; the plot keeps its node so
          it draws in place once there is a result. */}
      {result.data ? null : (
        <div className="empty" data-testid="permutation-empty" style={{ padding: 12 }}>
          Not run yet. It refits the model on shuffled responses, so it takes a while.
        </div>
      )}
      <div
        ref={host}
        data-testid="permutation-plot"
        style={{ flex: 1, minHeight: 0, display: result.data ? undefined : "none" }}
      />
    </Panel>
  );
}

/** The confusion matrices a classification reports (`classification.md`):
 * rows observed, columns assigned, in the classes' order, for the calibration
 * set and - below a split - the cross-validated and held-out sets, each with
 * its per-class table beneath. Counts, not a plot: N-by-N numbers are read,
 * not drawn. Exported for its test. */
/** #380, logistic-regression.md section 4: each calibration sample's assigned
 * class beside every class's probability. The first rows only, as the dataset
 * view shows them; the whole table is in the payload and the export. */
const PROBABILITY_ROWS = 60;

function Probabilities({ pca }: { pca: PcaPayload }) {
  const classification = pca.classification;
  const probabilities = classification?.probabilities;
  if (!classification || !probabilities) return null;
  const { classes } = classification;
  return (
    <Panel title="Class probabilities" note={`${probabilities.length} samples`}>
      <div data-testid="class-probabilities" style={{ flex: 1, minHeight: 0, overflow: "auto" }}>
        <table>
          <thead>
            <tr>
              <th>Sample</th>
              <th>Assigned</th>
              {classes.map((name) => (
                <th key={name} className="n">
                  p({name})
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {probabilities.slice(0, PROBABILITY_ROWS).map((row, index) => (
              <tr key={pca.samples[index]?.sample_id ?? index}>
                <td className="mono">{pca.samples[index]?.sample_id}</td>
                <td>{classes[classification.predicted_class[index]]}</td>
                {row.map((value, k) => (
                  <td key={classes[k]} className="n">
                    {value.toFixed(3)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export function ConfusionMatrix({ pca }: { pca: PcaPayload }) {
  const classification = pca.classification;
  if (!classification) return null;
  const sets: [string, string][] = [
    // #436: the honest estimate first, where the panel opens; the
    // calibration table, fitted on the rows it scores, last.
    ["cross_validation", "Cross-validated"],
    ["held_out", "Held out (fold 0)"],
    ["calibration", "Calibration"],
  ];
  const { classes } = classification;
  return (
    <Panel title="Confusion" note={classes.join(" · ")}>
      <div
        data-testid="confusion-matrix"
        style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "6px 0" }}
      >
        {sets
          .filter(([key]) => classification.confusion[key])
          .map(([key, label]) => {
            const table = classification.class_metrics?.[key];
            return (
              <div key={key} style={{ marginBottom: 10 }}>
                <table data-testid={`confusion-${key}`}>
                  <thead>
                    <tr>
                      <th style={{ width: 110 }}>{label}</th>
                      {classes.map((name) => (
                        <th key={name} className="n">
                          → {name}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {classification.confusion[key].map((row, j) => (
                      <tr key={classes[j]}>
                        <td className="mono">{classes[j]}</td>
                        {row.map((count, k) => (
                          <td key={classes[k]} className="n">
                            {count}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {table ? (
                  <table data-testid={`class-metrics-${key}`}>
                    <thead>
                      <tr>
                        <th style={{ width: 110 }}>Class</th>
                        <th className="n">n</th>
                        <th className="n">Sens.</th>
                        <th className="n">Spec.</th>
                        <th className="n">Prec.</th>
                      </tr>
                    </thead>
                    <tbody>
                      {table.map((entry, j) => (
                        <tr key={classes[j]}>
                          <td className="mono">{classes[j]}</td>
                          <td className="n">{entry.n}</td>
                          <td className="n">{metric(entry.sensitivity, 3)}</td>
                          <td className="n">{metric(entry.specificity, 3)}</td>
                          <td className="n">{metric(entry.precision, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : null}
              </div>
            );
          })}
      </div>
    </Panel>
  );
}

function RegressionMetrics({ pca }: { pca: PcaPayload }) {
  const m = pca.metrics ?? {};
  const rows: [string, string][] =
    pca.task === "classification"
      ? [
          // pls-da.md section 6, by set: none is calibration, _cv the pooled
          // held-out assignments, _p fold zero's held-out rows.
          ["Accuracy", metric(m.accuracy, 3)],
          ["Accuracy (CV)", metric(m.accuracy_cv, 3)],
          ["Accuracy (held out)", metric(m.accuracy_p, 3)],
          ["Sensitivity", metric(m.sensitivity, 3)],
          ["Sensitivity (CV)", metric(m.sensitivity_cv, 3)],
          ["Specificity", metric(m.specificity, 3)],
          ["Specificity (CV)", metric(m.specificity_cv, 3)],
          ["RMSECV (dummy)", metric(m.rmsecv)],
        ]
      : [
          ["RMSEC", metric(m.rmsec)],
          ["RMSECV", metric(m.rmsecv)],
          ["RMSEP", metric(m.rmsep)],
          ["R²", metric(m.r2)],
          ["Q²", metric(m.q2)],
          ["Bias", metric(m.bias)],
          ["SEC", metric(m.sec)],
          ["SEP", metric(m.sep)],
          ["RMSECV spread", metric(m.rmsecv_std)],
        ];
  return (
    <Panel title="Calibration metrics" note={pca.regression?.target ?? ""} width={260}>
      <div style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "6px 0" }}>
        {rows.map(([label, value]) => (
          <div className="kv" key={label}>
            <b>{label}</b>
            <span className="mono" data-testid={`metric-${label}`}>
              {value}
            </span>
          </div>
        ))}
      </div>
    </Panel>
  );
}

/** Save this fitted estimator as a model the project holds (#219).
 *
 * The name is the user's, so it is an input rather than something generated:
 * a registry of "pls", "pls (2)" and "pls (3)" is a list nobody can read. It
 * starts as the node's title because that is the obvious first answer, and a
 * saved model is not a correction of the last one - saving twice is two
 * entries, which is what the server does.
 */
function SaveModel({ nodeId, title }: { nodeId: string; title: string }) {
  const save = useSaveModel();
  const [name, setName] = useState<string | null>(null);
  const value = name ?? title;

  return (
    <form
      style={{ display: "flex", alignItems: "center", gap: 6 }}
      onSubmit={(event) => {
        event.preventDefault();
        if (value.trim()) save.mutate({ nodeId, name: value.trim() });
      }}
    >
      <input
        aria-label="Model name"
        data-testid="model-name"
        value={value}
        onChange={(event) => setName(event.target.value)}
        // #430: drawn as a field, so it does not read as the title twice.
        style={{
          width: 150,
          height: 24,
          padding: "0 6px",
          border: "1px solid var(--rule)",
          borderRadius: 3,
          background: "var(--surface)",
          color: "var(--ink)",
        }}
      />
      <button type="submit" data-testid="save-model" disabled={save.isPending || !value.trim()}>
        {save.isPending ? "Saving…" : "Save model"}
      </button>
      {/* A failed save says why. The server's sentence is the message, as
          every other failure on this screen has it. */}
      {save.isError ? (
        <span className="mono" role="alert" style={{ fontSize: 10.5, color: "var(--fail)" }}>
          {save.error instanceof Error ? save.error.message : "The save failed."}
        </span>
      ) : save.isSuccess ? (
        <span className="pill mono" data-testid="model-saved" style={{ fontSize: 10.5 }}>
          saved
        </span>
      ) : null}
    </form>
  );
}

const SIMCA_SETS: [string, string][] = [
  ["cross_validation", "Cross-validated"],
  ["held_out", "Held out (fold 0)"],
  ["calibration", "Calibration"],
];

/** A SIMCA's acceptance tables (simca.md section 5): rows the observed
 * class, columns the class model, a cell counting that class's samples the
 * model accepted, and the samples no model accepted beside them. A row may
 * add up to more or less than its class, because acceptance is per model.
 * Exported for its test. */
export function AcceptanceTable({ pca }: { pca: PcaPayload }) {
  const simca = pca.simca;
  if (!simca) return null;
  const { classes } = simca;
  return (
    <Panel title="Acceptance" note={classes.join(" · ")}>
      <div data-testid="acceptance" style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "6px 0" }}>
        {SIMCA_SETS.filter(([key]) => simca.sets[key]).map(([key, label]) => {
          const one = simca.sets[key];
          return (
            <div key={key} style={{ marginBottom: 10 }}>
              <table data-testid={`acceptance-${key}`}>
                <thead>
                  <tr>
                    <th style={{ width: 110 }}>{label}</th>
                    {classes.map((name) => (
                      <th key={name} className="n">
                        ✓ {name}
                      </th>
                    ))}
                    <th className="n">none</th>
                    <th className="n">Sens.</th>
                    <th className="n">Spec.</th>
                  </tr>
                </thead>
                <tbody>
                  {one.table.map((row, j) => (
                    <tr key={classes[j]}>
                      <td className="mono">
                        {classes[j]} ({one.sizes[j]})
                      </td>
                      {row.map((count, k) => (
                        <td key={classes[k]} className="n">
                          {count}
                        </td>
                      ))}
                      <td className="n">{one.none[j]}</td>
                      <td className="n">{metric(one.class_metrics[j].sensitivity, 3)}</td>
                      <td className="n">{metric(one.class_metrics[j].specificity, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

/** Reduced distance to one class model against another's, with h = 1 drawn
 * on both axes: the four quadrants are accepted by both, either, or neither
 * (simca.md section 5). The set read is the cross-validated one when there is
 * one, because a model's own calibration rows flatter it. */
function Coomans({ pca }: { pca: PcaPayload }) {
  const simca = pca.simca!;
  const [a, setA] = useState(0);
  const [b, setB] = useState(Math.min(1, simca.classes.length - 1));
  const key = simca.sets.cross_validation ? "cross_validation" : "calibration";
  const one = simca.sets[key];
  const host = usePlot(
    (theme) => {
      const top = Math.max(1.5, ...one.distances.flatMap((row) => [row[a], row[b]]));
      return {
        data: [
          {
            type: "scattergl",
            mode: "markers",
            x: one.distances.map((row) => row[a]),
            y: one.distances.map((row) => row[b]),
            text: one.samples.map((sample) => sample.sample_id),
            hovertemplate: "%{text}<br>h %{x:.3f} · %{y:.3f}<extra></extra>",
            marker: { size: 6, color: theme.series[0], opacity: 0.8 },
          },
        ],
        layout: {
          shapes: [
            { type: "line", x0: 1, x1: 1, y0: 0, y1: top, line: { color: theme.stale, dash: "dot", width: 1 } },
            { type: "line", x0: 0, x1: top, y0: 1, y1: 1, line: { color: theme.stale, dash: "dot", width: 1 } },
          ],
          xaxis: { ...axisLayout(theme, `h to ${simca.classes[a]}`), rangemode: "tozero" },
          yaxis: { ...axisLayout(theme, `h to ${simca.classes[b]}`), rangemode: "tozero" },
          margin: { l: 48, r: 12, t: 8, b: 38 },
        },
      };
    },
    [pca, a, b],
  );
  const pick = (value: number, set: (n: number) => void, label: string) => (
    <select
      aria-label={label}
      className="mono"
      value={value}
      onChange={(event) => set(Number(event.target.value))}
      style={{ height: 18, fontSize: 9.5, border: "1px solid var(--rule)", background: "var(--surface)", color: "var(--ink2)" }}
    >
      {simca.classes.map((name, index) => (
        <option key={name} value={index}>
          {name}
        </option>
      ))}
    </select>
  );
  return (
    <Panel
      title="Coomans"
      note={
        <span style={{ display: "flex", gap: 4 }}>
          {pick(a, setA, "Coomans x class")}
          {pick(b, setB, "Coomans y class")}
        </span>
      }
    >
      <div ref={host} data-testid="coomans-plot" style={{ flex: 1, minHeight: 0 }} />
    </Panel>
  );
}

function SimcaResults({ pca, nodeId, title }: { pca: PcaPayload; nodeId: string; title: string }) {
  const simca = pca.simca!;
  const m = pca.metrics ?? {};
  return (
    <div className="pane">
      <div
        data-testid="analysis-header"
        style={{
          height: 52,
          flex: "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 14px",
          borderBottom: "1px solid var(--rule2)",
          whiteSpace: "nowrap",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 9, minWidth: 0 }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>{title}</span>
          <span className="mono" style={{ fontSize: 11, color: "var(--ink3)" }}>
            SIMCA on {simca.class_column} {pca.n_components} components per class · {pca.n_samples} ×{" "}
            {pca.n_variables}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center" }}>
          <div style={{ paddingRight: 11 }}>
            <SaveModel nodeId={nodeId} title={title} />
          </div>
          {(
            [
              ["SENSITIVITY (CV)", metric(m.sensitivity_cv, 3)],
              ["SPECIFICITY (CV)", metric(m.specificity_cv, 3)],
            ] as [string, string][]
          ).map(([label, value]) => (
            <div
              key={label}
              style={{ display: "flex", flexDirection: "column", gap: 1, padding: "0 11px", borderLeft: "1px solid var(--rule2)" }}
            >
              <span className="ilabel" style={{ fontSize: 9 }}>
                {label}
              </span>
              <span className="mono" style={{ fontSize: 14, fontWeight: 600, color: "var(--accentInk)" }}>
                {value}
              </span>
            </div>
          ))}
        </div>
      </div>
      <div style={{ flex: 1, minHeight: 0, padding: "12px 14px", display: "flex", gap: 12 }}>
        <AcceptanceTable pca={pca} />
        <Coomans pca={pca} />
        <Panel title="Class models" note={`α ${pca.diagnostics.alpha}`} width={260}>
          <div style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "6px 0" }}>
            {simca.models.map((model) => (
              <div className="kv" key={model.class} title={model.spe_limit_caveat ?? undefined}>
                <b>{model.class}</b>
                <span className="mono">
                  n {model.n_samples} · T² {model.t2_limit.toFixed(2)} · Q {model.q_limit.toPrecision(3)}
                </span>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}

/** What a regression's header calls its method, by `regression.method`. */
const METHODS: Record<string, string> = {
  pcr: "PCR",
  ridge: "Ridge",
  elastic_net: "Elastic Net",
  lasso: "Lasso",
  mlr: "MLR",
  svr: "SVR",
  opls: "OPLS",
};

/** A score column's name: an OPLS's predictive one first, then its orthogonal
 * ones (opls.md section 3, #378); a principal component for everything else. */
export function componentName(pca: PcaPayload, index: number): string {
  if (!["opls", "oplsda"].includes(pca.regression?.method ?? "")) return `PC ${index + 1}`;
  return index === 0 ? "t pred" : `t orth ${index}`;
}

export function AnalysisResults({
  nodeId,
  title,
  onRun,
  onApplySpec,
}: {
  nodeId: string;
  title: string;
  /** Starts a run the shell tracks, after an exclusion from the flags table. */
  onRun?: () => void;
  /** Writes this node's spec and runs it (#439). */
  onApplySpec?: (spec: Record<string, unknown>) => void;
}) {
  const results = useResults(nodeId);
  const pipeline = usePipeline();
  const spec = pipeline.data?.nodes.find((node) => node.id === nodeId)?.spec;
  const pick =
    onApplySpec && spec
      ? (components: number) => onApplySpec({ ...spec, n_components: components })
      : undefined;
  const [picked, setPicked] = useState<number | null>(null);

  // A node with no result answers 404, and this used to render as a loading
  // message that never resolved (#181). The server's sentence says what to do.
  if (results.isError) {
    if (notRun(results.error)) return <NotRun title={title} onRun={onRun} />;
    return <CannotLoad error={results.error} />;
  }
  if (!results.data) {
    return (
      <div className="pane">
        <div className="empty" style={{ padding: 16 }}>
          Loading results…
        </div>
      </div>
    );
  }

  const pca = results.data;
  if (pca.simca) return <SimcaResults pca={pca} nodeId={nodeId} title={title} />;
  const classification = pca.task === "classification";
  // A classification is the regression on a dummy response (pls-da.md
  // section 2), so every regression panel applies; only what it is called and
  // which panel sits first differ.
  const regression = pca.task === "regression" || classification;
  // Whether the model has components and so an X model to draw (#374).
  const latent = pca.scores.length > 0;
  const sparse = ["elastic_net", "lasso"].includes(pca.regression?.method ?? "");
  const kept = (pca.regression?.coefficients ?? []).filter((value) => value !== 0).length;
  return (
    <div className="pane">
      <div
        data-testid="analysis-header"
        style={{
          height: 52,
          flex: "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 14px",
          borderBottom: "1px solid var(--rule2)",
          // The export buttons (#247) filled the header; nothing wraps, and
          // the dim line of shape and task is what gives way first.
          whiteSpace: "nowrap",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 9, minWidth: 0 }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>{title}</span>
          <span
            className="mono"
            style={{ fontSize: 11, color: "var(--ink3)", overflow: "hidden", textOverflow: "ellipsis" }}
          >
            {classification
              ? `${{ lda: "LDA", knn: "kNN", svm: "SVM", oplsda: "OPLS-DA", logistic: "Logistic regression", qda: "QDA" }[pca.regression?.method ?? ""] ?? "PLS-DA"} on ${pca.classification?.class_column ?? "?"}`
              : regression
                ? `${METHODS[pca.regression?.method ?? ""] ?? "PLS"} on ${pca.regression?.target ?? "?"}`
                : "PCA"}{" "}
            {latent ? `${pca.n_components} components · ` : ""}
            {pca.n_samples} × {pca.n_variables}
            {/* #375: an L1 penalty's coefficients are a selection. */}
            {sparse ? ` · ${kept} of ${pca.n_variables} variables kept` : ""}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center" }}>
          <div style={{ paddingRight: 11, display: "flex", alignItems: "center", gap: 6 }}>
            <SaveModel nodeId={nodeId} title={title} />
            {/* The portable forms, docs/model-export.md: a regression's, and a
                classification's since it is the regression on a dummy. */}
            {regression ? (
              <>
                <DownloadButton
                  label="Export JSON"
                  path={`/results/${nodeId}/export.json`}
                  fallback={`${nodeId}_model.json`}
                  testId="export-json"
                />
                <DownloadButton
                  label="Export Python"
                  path={`/results/${nodeId}/export.py`}
                  fallback={`${nodeId}_predict.py`}
                  testId="export-python"
                />
              </>
            ) : null}
          </div>
          {(classification
            ? ([
                ["ACCURACY (CV)", metric(pca.metrics?.accuracy_cv, 3)],
                ["ACCURACY", metric(pca.metrics?.accuracy, 3)],
              ] as [string, string][])
            : regression
            ? // What a reader of a calibration looks at first, and the pair
              // that says whether it generalises. Absent renders as an em dash.
              ([
                ["RMSECV", metric(pca.metrics?.rmsecv)],
                ["Q²", metric(pca.metrics?.q2, 3)],
              ] as [string, string][])
            : ([
                ["PC1", `${(pca.explained_variance_ratio[0] * 100).toFixed(1)}%`],
                ["CUMULATIVE", `${(pca.cumulative_explained_variance.at(-1)! * 100).toFixed(1)}%`],
              ] as [string, string][])
          ).map(([label, value]) => (
            <div
              key={label}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 1,
                padding: "0 11px",
                borderLeft: "1px solid var(--rule2)",
              }}
            >
              <span className="ilabel" style={{ fontSize: 9 }}>
                {label}
              </span>
              <span
                className="mono"
                style={{ fontSize: 14, fontWeight: 600, color: "var(--accentInk)" }}
              >
                {value}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div
        style={{
          flex: 1,
          minHeight: 0,
          padding: "12px 14px",
          display: "flex",
          flexDirection: "column",
          gap: 12,
          // #278's fourth row does not fit beside the other three at the
          // design height, so the grid scrolls rather than squash a plot.
          overflowY: "auto",
        }}
      >
        {/* #374: a model with no components - a ridge - has no scores,
            loadings, variances or X diagnostics, so those panels are left out
            rather than drawn empty. */}
        <div style={ROW}>
          {latent && <Scores pca={pca} />}
          {latent && <Loadings pca={pca} />}
          {regression && <VariableImportance pca={pca} onRun={onRun} />}
        </div>
        {latent && (
          <div style={ROW}>
            <Variance pca={pca} />
            <Diagnostics pca={pca} picked={picked} onPick={setPicked} />
            <Contributions pca={pca} sample={picked} />
          </div>
        )}
        {/* The row this comment reserved in Phase 1.1, now filled. It arrives
            beside the two above rather than replacing them, exactly as the
            layout was drawn for - and only for a regression, because these
            three have no counterpart on a decomposition. */}
        {regression && (
          <div style={ROW}>
            {classification ? <ConfusionMatrix pca={pca} /> : <PredictedVsMeasured pca={pca} />}
            <RmsecvCurve pca={pca} onPick={pick} />
            <RegressionMetrics pca={pca} />
          </div>
        )}
        {/* #380: a row of its own, so the three panels above keep their widths. */}
        {pca.classification?.probabilities ? (
          <div style={ROW}>
            <Probabilities pca={pca} />
          </div>
        ) : null}
        {/* #333: a permutation test, for an estimator with a cross-validated score. */}
        {["pls", "pcr", "plsda", "lda", "knn", "svm"].includes(pca.regression?.method ?? "") &&
        (pca.metrics?.rmsecv !== undefined || pca.metrics?.accuracy_cv !== undefined) ? (
          <div style={ROW}>
            <PermutationTest pca={pca} />
          </div>
        ) : null}
        {/* #278: the outlier diagnostics, a row of their own, for a PCA, PLS
            or PCR (outliers.md section 1). */}
        {pca.task === "decomposition" ||
        ["pls", "pcr", "plsda", "lda", "knn", "svm"].includes(pca.regression?.method ?? "") ? (
          <OutlierRow
            pca={pca}
            nodeId={nodeId}
            picked={picked}
            onPick={setPicked}
            onRun={onRun}
          />
        ) : null}
      </div>
    </div>
  );
}
