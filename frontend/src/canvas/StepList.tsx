import { useState } from "react";

import type { DraftStep } from "@/canvas/graph";
import { grouped, type CatalogueStep } from "@/canvas/catalogue";

/** The pipeline builder beside the canvas: appending, and what a drag cannot do.
 *
 * The list is still the right tool for a linear chain - SNV -> Savitzky-Golay
 * -> PCA is three clicks here and three drags on the canvas. #51 made the
 * canvas editable for the case a list cannot express, a branch, and left this
 * where it was.
 *
 * The one thing it gained is a Save enabled by a graph edit as well as by a
 * draft step. Removing a node is a control on the node itself: clicking a node
 * opens its tab, so anything in here would be replaced by the tab before it
 * could be clicked.
 */

/** The catalogue, with the payload each entry becomes.
 *
 * The parameters are the defaults `models.py` already carries, written out
 * rather than left implicit: what is sent is what the canvas shows, and a
 * default that changed in the schema should change the label beside it.
 * Editing them is the inspector's job once the node is saved.
 */

/** Why a heading's models are disabled, and the way to fix it (#372): one line
 * per reason, drawn under the Step list and under the drop menu's heading. */
export function Unavailable({
  steps,
  onOpenDataset,
}: {
  steps: CatalogueStep[];
  onOpenDataset?: () => void;
}) {
  const reasons = [...new Set(steps.flatMap((step) => (step.disabled ? [step.disabled] : [])))];
  return reasons.map((reason) => (
    <div
      key={reason}
      className="mono"
      data-testid="unavailable"
      style={{ fontSize: 10, color: "var(--ink3)", padding: "2px 8px" }}
    >
      {reason}{" "}
      {onOpenDataset ? (
        <button type="button" className="tabx" onClick={onOpenDataset} style={{ fontSize: 10 }}>
          Open Dataset view
        </button>
      ) : null}
    </div>
  ));
}

interface Props {
  /** `stepMenu` for the open dataset, the port menu's list (#337). */
  menu: CatalogueStep[];
  /** Opens the dataset the pipeline runs on, where a column's role is set. */
  onOpenDataset?: () => void;
  steps: DraftStep[];
  onChange: (steps: DraftStep[]) => void;
  onValidate: () => void;
  onSave: () => void;
  saving: boolean;
  validation: string | null;
  /** The canvas holds edits the server has not seen, so Save has work to do. */
  edited: boolean;
  /** Nodes added and removed on the canvas since the last save, by label (#438). */
  pending?: { added: string[]; removed: string[] };
  /** Drops every unsaved change: drafts and canvas edits (#438). */
  onDiscard?: () => void;
}

export function StepList({
  menu,
  onOpenDataset,
  steps,
  onChange,
  onValidate,
  onSave,
  saving,
  validation,
  edited,
  pending = { added: [], removed: [] },
  onDiscard,
}: Props) {
  const unsaved = edited || steps.length > 0;
  const [picked, setPicked] = useState(menu[0].kind);
  // The menu follows the dataset, so a PLS-DA picked on one may be gone on the next.
  const choice = menu.find((step) => step.kind === picked && !step.disabled) ?? menu[0];

  return (
    <aside
      style={{
        width: 236,
        flex: "none",
        borderLeft: "1px solid var(--rule)",
        background: "var(--panel)",
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
      }}
    >
      <div className="ilabel" style={{ padding: "10px 12px 6px" }}>
        Build a pipeline
      </div>

      {unsaved ? (
        // #438: the canvas differs from what is saved, and says so where the
        // Save button is, with the way back beside it.
        <div
          role="status"
          data-testid="unsaved"
          style={{
            margin: "0 12px 8px",
            padding: "6px 8px",
            border: "1px solid var(--stale)",
            borderRadius: 3,
            fontSize: 11,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <b style={{ color: "var(--stale)", fontWeight: 600 }}>Unsaved changes</b>
            {onDiscard ? (
              <button className="btn" style={{ height: 22, marginLeft: "auto" }} onClick={onDiscard}>
                Discard
              </button>
            ) : null}
          </div>
          {pending.added.map((label) => (
            <div key={`+${label}`} className="mono" data-testid="unsaved-added">
              + {label}
            </div>
          ))}
          {pending.removed.map((label) => (
            <div key={`-${label}`} className="mono" data-testid="unsaved-removed">
              − {label}
            </div>
          ))}
        </div>
      ) : null}

      {steps.length === 0 && !unsaved ? (
        <div className="empty">No steps yet. The draft appears on the canvas as you add them.</div>
      ) : steps.length === 0 ? null : (
        steps.map((step, index) => (
          <div key={`${step.kind}-${index}`} className="srow" style={{ paddingLeft: 12 }}>
            <span className="mono" style={{ fontSize: 10, color: "var(--ink3)" }}>
              {index + 1}
            </span>
            <span>{step.kind}</span>
            <button
              className="tabx"
              aria-label={`Remove ${step.kind}`}
              style={{ marginLeft: "auto" }}
              onClick={() => onChange(steps.filter((_, position) => position !== index))}
            >
              ×
            </button>
          </div>
        ))
      )}

      <div style={{ display: "flex", gap: 6, padding: "10px 12px" }}>
        <select
          aria-label="Step"
          className="mono"
          value={choice.kind}
          onChange={(event) => setPicked(event.target.value)}
          style={{
            flex: 1,
            height: 24,
            borderRadius: 3,
            border: "1px solid var(--rule)",
            background: "var(--surface)",
            color: "var(--ink)",
            font: "inherit",
            fontSize: 11,
          }}
        >
          {grouped(menu).map(([group, entries]) => (
            <optgroup key={group} label={group}>
              {entries.map((step) => (
                <option
                  key={step.kind}
                  value={step.kind}
                  disabled={step.disabled !== undefined}
                  title={step.disabled}
                >
                  {step.kind}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        <button
          className="btn"
          style={{ height: 24 }}
          onClick={() => onChange([...steps, choice])}
        >
          Add
        </button>
      </div>
      <div style={{ padding: "0 4px 6px" }}>
        <Unavailable steps={menu} onOpenDataset={onOpenDataset} />
      </div>

      <div style={{ padding: "0 12px 10px", display: "flex", gap: 6, alignItems: "center" }}>
        <button className="btn" style={{ height: 24 }} disabled={steps.length === 0} onClick={onValidate}>
          Validate
        </button>
        {/* Until #108 the draft lived in this tab and nowhere else: closing it
            lost the recipe, and running the experiment ran the source node.
            Saving is what makes the pipeline the record §8 says it is. */}
        <button
          className="btn btn-p"
          style={{ height: 24 }}
          disabled={(steps.length === 0 && !edited) || saving}
          onClick={onSave}
        >
          {saving ? "Saving…" : "Save"}
        </button>
        {validation ? (
          <span className="mono" style={{ fontSize: 10.5, color: "var(--accent)" }}>
            {validation}
          </span>
        ) : null}
      </div>
    </aside>
  );
}
