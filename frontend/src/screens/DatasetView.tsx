import { useState } from "react";

import {
  type ColumnRole,
  type DatasetEntry,
  type DatasetVersion,
  useChangeRoles,
  useExcludeSamples,
  usePipeline,
  useSavePipeline,
  useDeleteVersion,
} from "@/api/queries";
import { ConfirmDelete } from "@/shell/ConfirmDelete";
import { versionConsequence } from "@/shell/Sidebar";
import { roleOf } from "@/shell/classColumns";

/** The dataset a user has just imported: what came in, what is excluded, and
 * where it came from. Built from the artboard's table rules - mono uppercase
 * headers, tabular numbers right-aligned.
 *
 * Ticking rows and excluding them writes a new version without them (#270),
 * and the pipeline moves onto it. A version made that way names its parent and
 * the samples it left out, and offers to put the pipeline back on the parent.
 *
 * Each column's header carries its role (#371): a target, a class, a group or
 * ignored. Changes are staged (#483) and "Create version" writes one new
 * version with all of them, the same way, so a class coded as numbers or an
 * identifier read as a class is put right without editing the file. */

export const ROLES: ColumnRole[] = ["target", "class", "group", "ignore"];

/** Stage one column's role; choosing the role it already has unstages it. */
export function stageRole(
  staged: Record<string, ColumnRole>,
  column: string,
  role: ColumnRole,
  current: ColumnRole,
): Record<string, ColumnRole> {
  const next = { ...staged };
  if (role === current) delete next[column];
  else next[column] = role;
  return next;
}

const ROWS = 60;

function summary(version: DatasetVersion) {
  const axis = version.axis.values;
  const range = axis?.length
    ? `${axis[0].toFixed(0)}–${axis.at(-1)!.toFixed(0)} ${version.axis.unit ?? ""}`
    : version.axis.kind;
  return [
    `${version.n_samples} × ${version.n_variables}`,
    range,
    `${Object.keys(version.targets).length} targets`,
  ];
}

export function DatasetView({ entry, version }: { entry: DatasetEntry; version: DatasetVersion }) {
  const targets = Object.keys(version.targets);
  const metadata = Object.keys(version.metadata_columns);
  // `excluded_samples` are rows of the parent, which this version no longer
  // has, so they are named by the parent's ids rather than drawn as rows.
  const parent = entry.versions.find((v) => v.version_id === version.derived_from);
  const left = version.excluded_samples.map(
    (row) => parent?.sample_ids[row] ?? `row ${row}`,
  );
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const exclude = useExcludeSamples();
  const roles = useChangeRoles();
  const changed = Object.entries(version.role_changes ?? {});
  const failure = exclude.error ?? roles.error;
  // Staged role changes belong to the version they were made on: opening
  // another one drops them.
  const [staging, setStaging] = useState<{ on: string; roles: Record<string, ColumnRole> }>({
    on: version.version_id,
    roles: {},
  });
  const staged = staging.on === version.version_id ? staging.roles : {};
  const nStaged = Object.keys(staged).length;
  const discard = () => setStaging({ on: version.version_id, roles: {} });
  const createVersion = () =>
    roles.mutate(
      { datasetId: entry.dataset.dataset_id, fromVersionId: version.version_id, roles: staged },
      { onSuccess: discard },
    );
  const header = (column: string) => (
    <>
      <span>{column}</span>
      <select
        aria-label={`Role of ${column}`}
        className="mono"
        value={staged[column] ?? roleOf(version, column)}
        disabled={roles.isPending}
        onChange={(event) =>
          setStaging({
            on: version.version_id,
            roles: stageRole(
              staged,
              column,
              event.target.value as ColumnRole,
              roleOf(version, column),
            ),
          })
        }
        style={{
          display: "block",
          font: "inherit",
          fontSize: 10,
          marginTop: 2,
          ...(column in staged ? { color: "var(--stale)", borderColor: "var(--stale)" } : {}),
        }}
      >
        {ROLES.map((role) => (
          <option key={role} value={role}>
            {role}
          </option>
        ))}
      </select>
    </>
  );
  const pipeline = usePipeline();
  const save = useSavePipeline();
  const remove = useDeleteVersion();
  const source = pipeline.data?.nodes.find((node) => node.type === "source");
  const inUse = source?.version_id === version.version_id;
  const restore = () => {
    if (!pipeline.data || !parent) return;
    save.mutate(
      pipeline.data.nodes.map((node) =>
        node.type === "source" ? { ...node, version_id: parent.version_id } : node,
      ),
    );
  };
  const toggle = (row: number) =>
    setPicked((current) => {
      const next = new Set(current);
      if (next.has(row)) next.delete(row);
      else next.add(row);
      return next;
    });

  return (
    <div className="pane">
      <div
        style={{
          height: 40,
          flex: "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 14px",
          borderBottom: "1px solid var(--rule2)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>{entry.dataset.name}</span>
          <span className="pill mono">v{version.version}</span>
          <span className="mono" style={{ fontSize: 10.5, color: "var(--ink3)" }}>
            {version.content_hash.slice(0, 18)}…
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
          {summary(version).map((item) => (
            <span key={item} className="pill mono">
              {item}
            </span>
          ))}
          {parent && changed.length > 0 ? (
            <span
              className="pill mono"
              data-testid="roles-pill"
              style={{ color: "var(--stale)", borderColor: "var(--stale)" }}
            >
              {changed.length} {changed.length === 1 ? "role" : "roles"} changed from v
              {parent.version}
            </span>
          ) : null}
          {parent && left.length > 0 ? (
            <span
              className="pill mono"
              data-testid="excluded-pill"
              title={left.join(", ")}
              style={{ color: "var(--stale)", borderColor: "var(--stale)" }}
            >
              {left.length} excluded from v{parent.version}
            </span>
          ) : null}
          {parent && inUse ? (
            <button type="button" className="btn" onClick={restore} disabled={save.isPending}>
              Restore v{parent.version}
            </button>
          ) : null}
          {nStaged > 0 ? (
            <>
              <button type="button" className="btn" onClick={discard} disabled={roles.isPending}>
                Discard
              </button>
              <button
                type="button"
                className="btn btn-p"
                onClick={createVersion}
                disabled={roles.isPending}
              >
                Create version ({nStaged} role {nStaged === 1 ? "change" : "changes"})
              </button>
            </>
          ) : null}
          {picked.size > 0 ? (
            <button
              type="button"
              className="btn"
              disabled={exclude.isPending}
              onClick={() =>
                exclude.mutate(
                  {
                    datasetId: entry.dataset.dataset_id,
                    fromVersionId: version.version_id,
                    exclude: [...picked],
                  },
                  { onSuccess: () => setPicked(new Set()) },
                )
              }
            >
              Exclude {picked.size} selected
            </button>
          ) : null}
          <ConfirmDelete
            what={`${entry.dataset.name} v${version.version}`}
            consequence={versionConsequence(entry)}
            onDelete={() => remove.mutateAsync(`${entry.dataset.dataset_id}/${version.version_id}`)}
          />
        </div>
      </div>

      {parent || failure ? (
        <div
          className="mono"
          style={{ padding: "6px 14px", fontSize: 11, borderBottom: "1px solid var(--rule2)" }}
        >
          {failure ? (
            <span role="alert" style={{ color: "var(--fail)" }}>
              {failure.message}
            </span>
          ) : changed.length > 0 ? (
            <span data-testid="role-changes" style={{ color: "var(--ink3)" }}>
              Changed from v{parent!.version}:{" "}
              {changed.map(([column, role]) => `${column} → ${role}`).join(", ")}
            </span>
          ) : (
            <span data-testid="excluded-ids" style={{ color: "var(--ink3)" }}>
              Left out of v{parent!.version}: {left.join(", ")}
            </span>
          )}
        </div>
      ) : null}

      <div style={{ flex: 1, minHeight: 0, overflow: "auto" }}>
        <table>
          <thead>
            <tr>
              <th style={{ width: 26 }} aria-label="Select" />
              <th className="n" style={{ width: 38 }}>
                #
              </th>
              <th style={{ width: 90 }}>Sample</th>
              {metadata.map((column) => (
                <th key={column}>{header(column)}</th>
              ))}
              {targets.map((target) => (
                <th key={target} className="n">
                  {header(target)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {version.sample_ids.slice(0, ROWS).map((id, index) => (
              <tr key={id}>
                <td>
                  <input
                    type="checkbox"
                    aria-label={`Select row ${index + 1}`}
                    checked={picked.has(index)}
                    onChange={() => toggle(index)}
                  />
                </td>
                <td className="n" style={{ color: "var(--ink3)" }}>
                  {index + 1}
                </td>
                <td className="mono" style={{ color: "var(--ink)" }}>
                  {id}
                </td>
                {metadata.map((column) => (
                  <td key={column}>{String(version.metadata_columns[column][index])}</td>
                ))}
                {targets.map((target) => (
                  <td key={target} className="n">
                    {version.targets[target][index]?.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        {version.sample_ids.length > ROWS ? (
          <div className="empty">
            {/* Virtualised scrolling is #45's problem, where the payload is
                large enough to need it. */}
            Showing {ROWS} of {version.sample_ids.length} samples.
          </div>
        ) : null}
      </div>
    </div>
  );
}
