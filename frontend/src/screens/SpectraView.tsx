import Plotly from "plotly.js-gl2d-dist-min";
import { useContext, useEffect, useLayoutEffect, useRef, useState } from "react";

import { useSpectra, type SpectraPayload } from "@/api/queries";
import { PLOT_CONFIG, ThemeName, axisLayout, baseLayout, readTheme } from "@/plot/theme";
import { axisTitle } from "@/format";
import { bandTraces, spectraTraces } from "@/plot/traces";
import { CannotLoad } from "@/states/CannotLoad";
import { NotRun, notRun } from "@/states/NotRun";
import { Overloaded } from "@/states/Overloaded";
import { checkEnvelope } from "@/states/envelope";

/** The most-looked-at screen in the product.
 *
 * The performance envelope is the design constraint here, not a later
 * optimisation: 240 spectra arrive as 60 drawn traces plus a 5/50/95 density
 * band, and PROPOSAL.md section 13 is why. Decimation is consumed - the
 * fixture carries both forms and 1.2 computes them server-side.
 */

type Layer = "raw" | "processed" | "both";

interface PlotlyDiv extends HTMLElement {
  on?: (event: string, handler: (data: { points: { customdata?: number }[] }) => void) => void;
  removeAllListeners?: (event: string) => void;
}

function Plot({
  payloads,
  selected,
  onPick,
}: {
  /** `y2` is the upper panel of Both (#437): the raw spectra on their own
   * y-axis above the processed ones, both on the one x-axis. */
  payloads: { payload: SpectraPayload; faded: boolean; axis?: "y" | "y2" }[];
  selected: number[];
  onPick: (index: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  // The handler is read through a ref so it can be attached once, when the
  // plot first exists, rather than re-attached on every render.
  const pick = useRef(onPick);
  pick.current = onPick;

  // The theme is read out of the DOM rather than passed in, so the plot picks
  // up the palette that is actually applied - including a theme switch.
  const themeName = useContext(ThemeName);
  useLayoutEffect(() => {
    const element = host.current;
    if (!element || payloads.length === 0) return;
    const theme = readTheme(element);
    const primary = payloads[0].payload;

    const dark = themeName === "t-dark";
    const data = payloads.flatMap(({ payload, faded, axis = "y" }) =>
      [
        ...(payload.decimation.banded ? bandTraces(payload, theme, { faded }) : []),
        ...spectraTraces(payload, theme, { selected, faded, dark }),
      ].map((trace) => ({ ...trace, yaxis: axis })),
    );
    const upper = payloads.find(({ axis }) => axis === "y2")?.payload;
    const lower = payloads.find(({ axis = "y" }) => axis === "y")?.payload ?? primary;
    const stacked = upper
      ? {
          yaxis: { ...axisLayout(theme, `processed · ${lower.ordinate.label}`), domain: [0, 0.47] },
          yaxis2: {
            ...axisLayout(theme, `raw · ${upper.ordinate.label}`),
            domain: [0.53, 1],
            anchor: "x",
          },
        }
      : { yaxis: axisLayout(theme, primary.ordinate.label) };

    void Plotly.react(
      element,
      data,
      {
        ...baseLayout(theme),
        xaxis: axisLayout(theme, axisTitle(primary.axis)),
        ...stacked,
      },
      PLOT_CONFIG,
    ).then(() => {
      // Plotly attaches `on` to the div while it draws, so the listener can
      // only go on once that has happened - and only once.
      const node = element as PlotlyDiv;
      if (node.dataset.clickBound) return;
      node.dataset.clickBound = "yes";
      node.on?.("plotly_click", (event) => {
        const index = event.points[0]?.customdata;
        if (typeof index === "number") pick.current(index);
      });
    });
  }, [payloads, selected, themeName]);

  useEffect(() => {
    const element = host.current;
    return () => {
      if (element) Plotly.purge(element);
    };
  }, []);

  return <div ref={host} data-testid="spectra-plot" style={{ flex: 1, minHeight: 0 }} />;
}

function Segmented({
  layer,
  onChange,
  disabled,
}: {
  layer: Layer;
  onChange: (layer: Layer) => void;
  disabled: boolean;
}) {
  return (
    <div
      role="group"
      aria-label="Layers"
      style={{
        display: "flex",
        border: "1px solid var(--rule)",
        borderRadius: 3,
        overflow: "hidden",
        background: "var(--sunken)",
      }}
    >
      {(["raw", "processed", "both"] as const).map((option) => {
        const active = option === layer;
        return (
          <button
            key={option}
            disabled={disabled && option !== "raw"}
            aria-pressed={active}
            onClick={() => onChange(option)}
            style={{
              padding: "0 10px",
              height: 24,
              border: "none",
              font: "inherit",
              fontSize: 11.5,
              cursor: "pointer",
              background: active ? "var(--surface)" : "transparent",
              color: active ? "var(--ink)" : "var(--ink3)",
              fontWeight: active ? 600 : 400,
            }}
          >
            {option[0].toUpperCase() + option.slice(1)}
          </button>
        );
      })}
    </div>
  );
}

/** The guard sits outside the view rather than inside it: past the envelope
 * there is no plot to prepare, and preparing one anyway - hooks, queries, a
 * megabyte of payload - is the freeze this state exists to avoid. */
export function SpectraView({
  nodeId,
  title,
  samples,
  variables,
  onRun,
}: {
  nodeId: string;
  title: string;
  samples?: number;
  variables?: number;
  onRun?: () => void;
}) {
  if (samples && variables && !checkEnvelope(samples, variables).within) {
    return (
      <div className="pane">
        <Overloaded samples={samples} variables={variables} what="The spectra plot" />
      </div>
    );
  }
  return <SpectraPlotView nodeId={nodeId} title={title} onRun={onRun} />;
}

function SpectraPlotView({
  nodeId,
  title,
  onRun,
}: {
  nodeId: string;
  title: string;
  onRun?: () => void;
}) {

  const [layer, setLayer] = useState<Layer>("both");
  const [selected, setSelected] = useState<number[]>([]);

  const processed = useSpectra(nodeId);
  const raw = useSpectra("source");
  const isSource = nodeId === "source";

  const pick = (index: number) =>
    setSelected((current) =>
      current.includes(index) ? current.filter((item) => item !== index) : [...current, index],
    );

  // A node that has never been run answers 404 (#181). The processed node's
  // refusal is the one to show: the raw layer fails only when the source has
  // not been read either, and then the sentence is the same.
  const refused = processed.error ?? raw.error;
  if (refused) {
    if (notRun(refused)) return <NotRun title={title} onRun={onRun} />;
    return <CannotLoad error={refused} />;
  }
  if (!processed.data || !raw.data) {
    return (
      <div className="pane">
        <div className="empty" style={{ padding: 16 }}>
          Loading spectra…
        </div>
      </div>
    );
  }

  const primary = isSource ? raw.data : processed.data;
  const payloads =
    isSource || layer === "raw"
      ? [{ payload: raw.data, faded: false }]
      : layer === "processed"
        ? [{ payload: processed.data, faded: false }]
        : // #437: one axis made a derivative a flat line under absorbance.
          [
            { payload: raw.data, faded: false, axis: "y2" as const },
            { payload: processed.data, faded: false, axis: "y" as const },
          ];

  const { decimation } = primary;

  return (
    <div className="pane">
      <div
        style={{
          height: 42,
          flex: "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "0 14px",
          borderBottom: "1px solid var(--rule2)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span className="ilabel" aria-hidden="true">
            Layers
          </span>
          <Segmented layer={isSource ? "raw" : layer} onChange={setLayer} disabled={isSource} />
          <span
            className="mono"
            style={{ fontSize: 11, color: "var(--ink3)", whiteSpace: "nowrap" }}
          >
            {primary.n_spectra} spectra · {selected.length} highlighted ·{" "}
            {decimation.variables_total} variables
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
          <span className="pill mono">
            {decimation.traces_drawn} of {decimation.traces_total} drawn
          </span>
          <span className="pill mono">
            {decimation.variables_kept === decimation.variables_total
              ? "no x decimation"
              : `decimated to ${decimation.variables_kept} px`}
          </span>
          {/* Clicking a trace is the workflow this screen exists for, but
              sixty overlapping lines are a small target - so the drawn samples
              are also a list. */}
          <select
            className="mono"
            aria-label="Highlight sample"
            value=""
            onChange={(event) => pick(Number(event.target.value))}
            style={{
              height: 22,
              padding: "0 6px",
              borderRadius: 3,
              border: "1px solid var(--rule)",
              background: "var(--surface)",
              color: "var(--ink2)",
              font: "inherit",
              fontSize: 11,
            }}
          >
            <option value="">Highlight sample…</option>
            {primary.traces.map((trace) => (
              <option key={trace.index} value={trace.index}>
                {trace.sample_id}
              </option>
            ))}
          </select>
          {selected.length > 0 ? (
            <button className="btn" style={{ height: 22 }} onClick={() => setSelected([])}>
              Clear highlight
            </button>
          ) : null}
        </div>
      </div>

      <div
        style={{
          flex: 1,
          minHeight: 0,
          padding: "8px 14px 10px",
          display: "flex",
          flexDirection: "column",
          gap: 6,
        }}
      >
        <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between" }}>
          <span style={{ fontSize: 11.5, fontWeight: 600 }}>{title}</span>
          <span className="mono" style={{ fontSize: 10.5, color: "var(--ink3)" }}>
            {primary.band
              ? `shaded band = full set (${primary.band.n_spectra})`
              : `every spectrum drawn (${primary.n_spectra})`}{" "}
            · lines drawn at full resolution
          </span>
        </div>
        <Plot payloads={payloads} selected={selected} onPick={pick} />
        {selected.length > 0 ? (
          <div className="mono" style={{ fontSize: 10.5, color: "var(--ink3)" }}>
            Highlighted:{" "}
            {selected
              .map(
                (index) =>
                  primary.traces.find((trace) => trace.index === index)?.sample_id ?? `#${index}`,
              )
              .join(" · ")}
          </div>
        ) : null}
      </div>
    </div>
  );
}
