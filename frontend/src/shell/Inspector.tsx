import { useEffect, useState } from "react";

import type { DatasetEntry, Pipeline, PipelineNode, PipelineState, Project } from "@/api/queries";
import { sourceVersionOf, useSavePipeline, useStepSchema } from "@/api/queries";
import { ParameterForm } from "@/inspector/ParameterForm";
import { Provenance } from "@/inspector/Provenance";
import { specFor, type StepSpec } from "@/inspector/schema";
import { stratifiableColumns, classColumns } from "@/shell/classColumns";
import type { Tab } from "@/shell/tabs";
import { formatNumber } from "@/format";

/** The right sidebar, and the only place a parameter is edited.
 *
 * Context-sensitive: a dataset shows its metadata and its source, a node
 * shows a typed form built from the schema - a preprocessing step, a split or
 * an estimator alike (#182) - and an estimator shows its metrics beneath it.
 * Provenance sits at the foot of all of them, collapsed.
 */

interface Props {
  tab: Tab | undefined;
  project: Project | undefined;
  datasets: DatasetEntry[] | undefined;
  pipeline: Pipeline | undefined;
  state: PipelineState | undefined;
  metrics: Record<string, number | null> | undefined;
  collapsed: boolean;
  onEdit: (nodeId: string, step: Record<string, unknown>) => void;
}

function Kv({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="kv">
      <b>{label}</b>
      <span>{value}</span>
    </div>
  );
}

function short(hash: string): string {
  return hash.length > 22 ? `${hash.slice(0, 11)}…${hash.slice(-4)}` : hash;
}

/** A PLS target is a string in the schema and a column in the dataset. The
 * form offers the columns, because a name that is not one is refused at run
 * time anyway - and a dataset with no targets leaves it a text field, which
 * is at least honest about why the node cannot run. */
function withDatasetColumns(
  spec: StepSpec,
  targets: string[],
  classColumns: string[],
  strata: string[],
): StepSpec {
  return {
    ...spec,
    fields: spec.fields.map((field) =>
      field.name === "target" && field.kind === "string" && targets.length > 0
        ? { ...field, kind: "enum", options: targets }
        : field.name === "class_column" && field.kind === "string" && classColumns.length > 0
          ? { ...field, kind: "enum", options: classColumns }
          : field.name === "stratify_by" && field.kind === "string" && strata.length > 0
            ? { ...field, kind: "enum", options: strata }
            : // #329: a group needs no minimum size, only two of them to split.
              field.name === "group_by" && field.kind === "string" && classColumns.length > 0
              ? { ...field, kind: "enum", options: classColumns }
              : field,
    ),
  };
}

/** The step's current values, as strings, so the form has one representation. */
function valuesOf(node: PipelineNode): Record<string, string> {
  const step = (node.step ?? node.spec ?? {}) as Record<string, unknown>;
  return Object.fromEntries(
    Object.entries(step)
      .filter(([name]) => name !== "kind")
      .map(([name, value]) => [name, value === null ? "" : String(value)]),
  );
}

export function Inspector({
  tab,
  project,
  datasets,
  pipeline,
  state,
  metrics,
  collapsed,
  onEdit,
}: Props) {
  const schema = useStepSchema();
  const node = pipeline?.nodes.find((candidate) => candidate.id === tab?.id);
  const [values, setValues] = useState<Record<string, string>>({});
  const save = useSavePipeline();

  // A different node is a different form. Reset to what the pipeline says
  // rather than carrying the last node's numbers across.
  //
  // Keyed on the node, not on the object: a refetch after an Apply is a new
  // object carrying the values just applied, and resetting on it threw away
  // whatever had been typed while it was in flight (#250). Only this form
  // edits an existing node's parameters, so nothing else changes them under it.
  const formKey = node ? `${node.id}:${(node.step ?? node.spec)?.kind}` : "";
  // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on formKey, see above
  useEffect(() => setValues(node ? valuesOf(node) : {}), [formKey]);

  if (collapsed) return <aside className="insp rail" aria-label="Inspector" />;

  if (!tab) {
    return (
      <aside className="insp" aria-label="Inspector">
        <div className="ihead">
          <span className="ilabel">Nothing selected</span>
        </div>
        <div className="empty">Select a dataset or a node in the outline.</div>
      </aside>
    );
  }

  const version = datasets
    ?.flatMap((entry) => entry.versions.map((v) => ({ entry, v })))
    .find((pair) => pair.v.version_id === tab.id);
  const status = node ? state?.nodes[node.id] : undefined;
  // Preprocessing carries `step`; estimators and splits carry `spec`. The
  // same form serves both, and `onEdit` already writes whichever the node has.
  const kind = node?.step?.kind ?? node?.spec?.kind;
  const found = kind ? specFor(schema.data, String(kind)) : undefined;
  const source = sourceVersionOf(pipeline, datasets);
  const spec =
    found &&
    withDatasetColumns(
      found,
      Object.keys(source?.targets ?? {}),
      classColumns(source?.metadata_columns, source?.column_roles),
      stratifiableColumns(source?.metadata_columns),
    );

  return (
    <aside className="insp" aria-label="Inspector" style={{ overflowY: "auto" }}>
      <div className="ihead">
        <span className="ilabel">
          {version ? "Dataset version" : node ? node.type : tab.kind}
        </span>
        <span style={{ fontWeight: 600, fontSize: 13 }}>
          {version ? `${version.entry.dataset.name} · v${version.v.version}` : tab.title}
        </span>
        {status ? (
          <span
            className="mono"
            style={{
              fontSize: 10,
              color: status.state === "failed" ? "var(--fail)" : "var(--ink3)",
            }}
          >
            {status.state}
            {status.reason ? ` · ${status.reason}` : ""}
          </span>
        ) : null}
      </div>

      {version ? (
        <>
          <div style={{ padding: "8px 0", borderBottom: "1px solid var(--rule)" }}>
            <Kv label="Samples" value={version.v.n_samples} />
            <Kv label="Variables" value={version.v.n_variables} />
            <Kv label="Targets" value={Object.keys(version.v.targets).join(", ") || "—"} />
            <Kv label="Created" value={version.v.created_at.slice(0, 10)} />
          </div>
          {version.v.source ? (
            <div style={{ padding: "8px 0", borderBottom: "1px solid var(--rule)" }}>
              <div className="ilabel" style={{ padding: "2px 12px 4px" }}>
                Source
              </div>
              <Kv label="File" value={version.v.source.filename} />
              <Kv
                label="Reader"
                value={`${version.v.source.reader} ${version.v.source.reader_version}`}
              />
            </div>
          ) : null}
        </>
      ) : null}

      {node?.type === "source" && pipeline ? (
        // #429: which dataset version the recipe reads. Moving it keeps every
        // step; the server refuses a version missing a column a step names.
        <div style={{ padding: "8px 12px", borderBottom: "1px solid var(--rule)" }}>
          <label className="ilabel" htmlFor="source-version" style={{ display: "block", paddingBottom: 4 }}>
            Dataset
          </label>
          <select
            id="source-version"
            value={node.version_id}
            disabled={save.isPending}
            onChange={(event) =>
              save.mutate(
                pipeline.nodes.map((candidate) =>
                  candidate.id === node.id ? { ...candidate, version_id: event.target.value } : candidate,
                ),
              )
            }
            style={{ width: "100%" }}
          >
            {datasets?.flatMap((entry) =>
              entry.versions.map((v) => (
                <option key={v.version_id} value={v.version_id}>
                  {`${entry.dataset.name} · v${v.version} · ${v.n_samples} × ${v.n_variables}`}
                </option>
              )),
            )}
          </select>
          {save.isError ? (
            <div role="alert" style={{ color: "var(--fail)", fontSize: 11, paddingTop: 6 }}>
              {save.error.message}
            </div>
          ) : null}
        </div>
      ) : null}

      {spec ? (
        <ParameterForm
          spec={spec}
          values={values}
          onChange={setValues}
          onApply={(step) => onEdit(node!.id, step)}
        />
      ) : node ? (
        <div style={{ padding: "8px 0", borderBottom: "1px solid var(--rule)" }}>
          <Kv label="Type" value={node.type} />
          <Kv label="Inputs" value={node.inputs.join(", ") || "—"} />
          {node.spec
            ? Object.entries(node.spec)
                .filter(([name]) => name !== "kind")
                .map(([name, value]) => <Kv key={name} label={name} value={String(value)} />)
            : null}
        </div>
      ) : null}

      {metrics ? (
        <div style={{ padding: "8px 0", borderBottom: "1px solid var(--rule)" }}>
          <div className="ilabel" style={{ padding: "2px 12px 4px" }}>
            Metrics
          </div>
          {Object.entries(metrics).map(([label, value]) => (
            <Kv key={label} label={label} value={value === null ? "—" : formatNumber(value)} />
          ))}
        </div>
      ) : null}

      <Provenance
        entries={[
          ["Content hash", version?.v.content_hash ?? datasets?.[0]?.versions[0]?.content_hash ?? "—"],
          ["Pipeline", pipeline?.pipeline_id ?? "—"],
          ["Project", project?.project_id ?? "—"],
          ["App version", project?.app_version ?? "—"],
        ]}
      />
      {version ? (
        <div className="kv" style={{ paddingTop: 8 }}>
          <b>Array</b>
          <span title={version.v.array_path}>{short(version.v.array_path)}</span>
        </div>
      ) : null}
    </aside>
  );
}
