import { useState } from "react";

import {
  useDatasets,
  useDeleteExperiment,
  useDeleteModel,
  useDeleteVersion,
  useRenameExperiment,
  useExperiments,
  useKeepRuns,
  useModels,
  usePipeline,
  usePipelineState,
  useProjects,
  type DatasetEntry,
  type ExperimentRow,
  type ModelRow,
  type PipelineNode,
} from "@/api/queries";
import { ConfirmDelete } from "@/shell/ConfirmDelete";
import { DatasetIcon, FlaskIcon, ModelIcon, NodeIcon, PencilIcon } from "@/shell/icons";
import type { Tab } from "@/shell/tabs";

/** The left outline: datasets, the pipeline as a node list, experiments and
 * models. Selecting a row opens it as a preview; a double click pins it. That
 * is the mechanism tying the outline to the pages, so it lives here and the
 * shell owns nothing but the handler. */

interface Props {
  projectId: string | undefined;
  activeId: string | null;
  collapsed: boolean;
  onOpen: (tab: Omit<Tab, "transient">, transient: boolean) => void;
}

function Row({
  icon,
  label,
  dim,
  depth,
  selected,
  onOpen,
  actions,
}: {
  icon: React.ReactNode;
  label: string;
  dim?: string;
  depth: number;
  selected: boolean;
  onOpen: (transient: boolean) => void;
  /** Rename and delete (#414): beside the row, not inside it, because a
   * button cannot hold another. */
  actions?: React.ReactNode;
}) {
  const row = (
    <button
      className={`srow${selected ? " sel" : ""}`}
      style={{ paddingLeft: depth }}
      onClick={() => onOpen(true)}
      onDoubleClick={() => onOpen(false)}
      title={label}
    >
      {icon}
      <span>{label}</span>
      {dim ? <span className="sdim mono">{dim}</span> : null}
    </button>
  );
  if (!actions) return row;
  return (
    <div className="srow-wrap">
      {row}
      {actions}
    </div>
  );
}

/** A run's name edited where it is shown (#414). Enter saves, Escape leaves. */
function RenameRun({ run, label }: { run: ExperimentRow; label: string }) {
  const [editing, setEditing] = useState(false);
  const rename = useRenameExperiment();
  if (!editing) {
    return (
      <button
        className="sact"
        aria-label={`Rename ${label}`}
        title={`Rename ${label}`}
        onClick={() => setEditing(true)}
      >
        <PencilIcon />
      </button>
    );
  }
  return (
    <input
      className="srename"
      aria-label={`New name for ${label}`}
      defaultValue={run.name ?? label}
      autoFocus
      onFocus={(event) => event.currentTarget.select()}
      onBlur={() => setEditing(false)}
      onKeyDown={(event) => {
        if (event.key === "Escape") setEditing(false);
        if (event.key !== "Enter") return;
        const name = event.currentTarget.value.trim();
        if (name && name !== label) rename.mutate({ id: run.experiment_id, name });
        setEditing(false);
      }}
    />
  );
}

function Head({ label, note }: { label: string; note?: string }) {
  return (
    <div className="shead">
      <span>{label}</span>
      {note ? (
        <span className="mono" style={{ fontSize: 10 }}>
          {note}
        </span>
      ) : null}
    </div>
  );
}

/** "SNV", "SG d1 w11", "K-fold 10 · seed 42" - what the artboard's outline
 * shows. A node reads as what it does, not as its id or its node type. */
export function nodeLabel(node: PipelineNode, datasets?: DatasetEntry[]): string {
  const step = node.step as Record<string, number | string> | undefined;
  const spec = node.spec as Record<string, number | string> | undefined;
  switch (step?.kind ?? spec?.kind ?? node.type) {
    case "snv":
      return "SNV";
    case "msc":
      return `MSC · ${step?.reference}`;
    case "mean_centre":
      return "Mean centre";
    case "autoscale":
      return "Autoscale";
    case "normalise":
      return `Normalise · ${step?.norm}`;
    case "savgol":
      return `SG d${step?.deriv} w${step?.window_length}`;
    case "moving_average":
      return `Moving avg w${step?.window_length}`;
    case "median":
      return `Median w${step?.window_length}`;
    case "gaussian":
      return `Gaussian σ${step?.sigma}`;
    case "whittaker":
      return `Whittaker λ${step?.lam}`;
    case "select_variables":
      // #280: what an applied selection writes. How many it kept is what
      // tells two of them apart in the outline.
    {
      const chosen = node.step as unknown as { indices: number[]; chosen_by?: string };
      const methods: Record<string, string> = {
        vip: "VIP",
        coefficients: "|b|",
        ipls: "iPLS",
        cars: "CARS",
      };
      const by = methods[chosen.chosen_by ?? ""];
      return `Select ${chosen.indices.length} vars${by ? ` · ${by}` : ""}`;
    }
    case "kfold":
      return `K-fold ${spec?.n_splits} · seed ${spec?.seed}`;
    case "train_test":
      return `Train/test ${Math.round(Number(spec?.test_size) * 100)}% · seed ${spec?.seed}`;
    case "pca":
      return `PCA ${spec?.n_components} PC`;
    case "pls":
      // Latent variables rather than PCs, and the response, because two PLS
      // nodes on one branch differ by what they model rather than by their
      // component count.
      return `PLS ${spec?.n_components} LV · ${spec?.target}`;
    case "pcr":
      return `PCR ${spec?.n_components} PC · ${spec?.target}`;
    case "ridge":
      return `Ridge α${spec?.alpha} · ${spec?.target}`;
    case "oplsda":
      return `OPLS-DA 1+${spec?.n_orthogonal} · ${spec?.class_column}`;
    case "opls":
      return `OPLS 1+${spec?.n_orthogonal} · ${spec?.target}`;
    case "svr":
      return `SVR ${spec?.kernel} ${spec?.n_components} PC · ${spec?.target}`;
    case "mlr":
      return `MLR · ${spec?.target}`;
    case "elastic_net":
      return `${spec?.l1_ratio === 1 ? "Lasso" : "Elastic Net"} α${spec?.alpha} · ${spec?.target}`;
    case "qda":
      return `QDA ${spec?.n_components} PC · ${spec?.class_column}`;
    case "logistic":
      return `Logistic ${spec?.n_components} PC · ${spec?.class_column}`;
    case "knn":
      return `kNN k${spec?.k} · ${spec?.class_column}`;
    case "svm":
      return `SVM ${spec?.kernel} ${spec?.n_components} PC · ${spec?.class_column}`;
    case "lda":
      return `LDA ${spec?.n_components} PC · ${spec?.class_column}`;
    case "simca":
      return `SIMCA ${spec?.n_components} PC · ${spec?.class_column}`;
    case "plsda":
      return `PLS-DA ${spec?.n_components} LV · ${spec?.class_column}`;
    case "source": {
      // #429: which data the recipe reads, as the outline names it.
      const entry = datasets?.find((candidate) =>
        candidate.versions.some((version) => version.version_id === node.version_id),
      );
      const version = entry?.versions.find((candidate) => candidate.version_id === node.version_id);
      return entry && version ? `Source · ${entry.dataset.name} v${version.version}` : "Source";
    }
    default:
      return node.id;
  }
}

/** Every node's label, numbered where two would read alike (#430): the
 * second "Mean centre" is "Mean centre 2", in pipeline order. The outline,
 * the canvas and the tab titles all read these, so they cannot disagree. */
export function nodeLabels(
  nodes: PipelineNode[] | undefined,
  datasets?: DatasetEntry[],
): Map<string, string> {
  const labels = new Map<string, string>();
  const seen = new Map<string, number>();
  for (const node of nodes ?? []) {
    const label = nodeLabel(node, datasets);
    const count = (seen.get(label) ?? 0) + 1;
    seen.set(label, count);
    labels.set(node.id, count === 1 ? label : `${label} ${count}`);
  }
  return labels;
}

/** "Run 12": the number the server gave the run when it was recorded (#481),
 * so it holds when older runs are deleted. A run recorded before numbers
 * existed is counted from the project's first. */
export function runLabel(run: ExperimentRow, index: number, total: number): string {
  return run.name || `Run ${run.number ?? total - index}`;
}

/** "Keep latest N unnamed runs" (#481), saved when the field is left. */
function KeepRuns({ projectId }: { projectId: string | undefined }) {
  const project = useProjects().data?.find((entry) => entry.project_id === projectId);
  const save = useKeepRuns();
  const [draft, setDraft] = useState<string | null>(null);
  if (!project || !projectId) return null;
  const commit = () => {
    const keep = Number(draft);
    if (draft !== null && Number.isInteger(keep) && keep >= 1 && keep !== project.keep_runs)
      save.mutate({ projectId, keep });
    setDraft(null);
  };
  return (
    <label
      className="sdim"
      style={{ display: "block", padding: "4px 10px 4px 26px", fontSize: 11 }}
      title="Older unnamed runs are deleted after each run. Named runs and runs a saved model came from are always kept."
    >
      Keep latest{" "}
      <input
        type="number"
        min={1}
        aria-label="Unnamed runs to keep"
        value={draft ?? project.keep_runs}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") commit();
        }}
        style={{ width: 48 }}
      />{" "}
      unnamed runs
    </label>
  );
}

/** Every run's label by id, numbered as the outline numbers them (#434). */
export function runNames(runs: ExperimentRow[] | undefined): Map<string, string> {
  return new Map(
    (runs ?? []).map((run, index, all) => [run.experiment_id, runLabel(run, index, all.length)]),
  );
}

/** A run's start to the second (#434): two runs in one minute are two runs. */
export function runTime(value: string | null): string {
  return value ? value.replace("T", " ").slice(0, 19) : "—";
}

/** The one figure a row carries: whichever headline the run has. A run that
 * failed says so instead, because a failed experiment is a result (section 8.2)
 * and its status is the thing to read. */
export function runFigure(run: ExperimentRow): string {
  if (run.status !== "succeeded") return run.status;
  const m = run.metrics;
  if (m?.rmsecv != null) return `RMSECV ${m.rmsecv.toFixed(4)}`;
  if (m?.accuracy != null) return `accuracy ${m.accuracy.toFixed(3)}`;
  if (m?.explained_variance != null) return `PC1 ${(m.explained_variance * 100).toFixed(1)}%`;
  return run.status;
}

/** The one figure a saved model carries: whichever headline its metrics hold.
 * A decomposition has no error to quote and reads as what it is, because a
 * metric it does not have is absent rather than zero (section 11). */
export function modelFigure(model: ModelRow): string {
  const m = model.metrics;
  if (m.rmsecv != null) return `RMSECV ${m.rmsecv.toFixed(4)}`;
  if (m.rmsec != null) return `RMSEC ${m.rmsec.toFixed(4)}`;
  if (m.accuracy != null) return `accuracy ${m.accuracy.toFixed(3)}`;
  if (m.explained_variance != null) return `PC1 ${(m.explained_variance * 100).toFixed(1)}%`;
  return model.task;
}

/** What goes with each kind of item, as the confirmation states it (#414). */
export const RUN_CONSEQUENCE =
  "Its record and the results no other run and not the pipeline still read are removed.";
export const MODEL_CONSEQUENCE = "Its registry entry and its artifact file are removed.";
export function versionConsequence(entry: DatasetEntry): string {
  return entry.versions.length === 1
    ? `It is the only version of ${entry.dataset.name}, so the dataset goes with it, and its array unless another version shares it.`
    : "Its record and its array, unless another version shares it, are removed.";
}

export function Sidebar({ projectId, activeId, collapsed, onOpen }: Props) {
  const datasets = useDatasets(projectId);
  const pipeline = usePipeline();
  const pipelineState = usePipelineState();
  const experiments = useExperiments();
  const models = useModels();
  const removeVersion = useDeleteVersion();
  const removeRun = useDeleteExperiment();
  const removeModel = useDeleteModel();
  const labels = nodeLabels(pipeline.data?.nodes, datasets.data);

  return (
    <aside className={`side${collapsed ? " rail" : ""}`} aria-label="Project outline">
      <div style={{ overflowY: "auto" }}>
        <Head label="Datasets" note={datasets.data ? String(datasets.data.length) : undefined} />
        {datasets.data?.map((entry) =>
          entry.versions.map((version) => (
            <Row
              key={version.version_id}
              icon={<DatasetIcon />}
              label={entry.dataset.name}
              dim={`v${version.version} · ${version.n_samples}×${version.n_variables}`}
              depth={16}
              selected={activeId === version.version_id}
              onOpen={(transient) =>
                onOpen(
                  { id: version.version_id, kind: "dataset", title: entry.dataset.name },
                  transient,
                )
              }
              actions={
                <ConfirmDelete
                  compact
                  what={`${entry.dataset.name} v${version.version}`}
                  consequence={versionConsequence(entry)}
                  onDelete={() =>
                    removeVersion.mutateAsync(`${entry.dataset.dataset_id}/${version.version_id}`)
                  }
                />
              }
            />
          )),
        )}

        <Head
          label="Pipeline"
          note={pipeline.data ? `${pipeline.data.nodes.length} nodes` : undefined}
        />
        {pipeline.data?.nodes.map((node) => {
          const state = pipelineState.data?.nodes[node.id]?.state;
          return (
            <Row
              key={node.id}
              icon={<NodeIcon />}
              label={labels.get(node.id)!}
              dim={state && state !== "complete" ? state : node.id}
              depth={node.type === "source" ? 26 : 34}
              selected={activeId === node.id}
              onOpen={(transient) =>
                onOpen(
                  {
                    id: node.id,
                    kind: node.type === "estimator" ? "results" : "spectra",
                    title: labels.get(node.id)!,
                  },
                  transient,
                )
              }
            />
          );
        })}

        <Head
          label="Experiments"
          note={experiments.data ? String(experiments.data.length) : undefined}
        />
        {/* Every run this project has recorded, newest first (#209). The
            table has kept them since #121; until then the outline drew one
            row labelled "Runs" however many there were. */}
        {experiments.data?.length === 0 ? (
          <div className="empty">{collapsed ? <FlaskIcon /> : "Nothing run yet."}</div>
        ) : null}
        {experiments.data?.map((run, index) => (
          <Row
            key={run.experiment_id}
            icon={<FlaskIcon />}
            label={runLabel(run, index, experiments.data!.length)}
            dim={runFigure(run)}
            depth={26}
            selected={activeId === run.experiment_id}
            onOpen={(transient) =>
              onOpen(
                {
                  id: run.experiment_id,
                  kind: "experiment",
                  title: runLabel(run, index, experiments.data!.length),
                },
                transient,
              )
            }
            actions={
              <>
                <RenameRun run={run} label={runLabel(run, index, experiments.data!.length)} />
                <ConfirmDelete
                  compact
                  what={runLabel(run, index, experiments.data!.length)}
                  consequence={RUN_CONSEQUENCE}
                  onDelete={() => removeRun.mutateAsync(run.experiment_id)}
                />
              </>
            }
          />
        ))}

        {collapsed ? null : <KeepRuns projectId={projectId} />}

        <Head label="Models" note={models.data ? String(models.data.length) : undefined} />
        {/* What this project holds, newest first (#219). Saving a fitted
            estimator from the analysis tab is what puts one here; a run on its
            own does not, because which fitted node is worth keeping is the
            user's judgement rather than the executor's. */}
        {models.data?.length === 0 ? (
          <div className="empty">
            {collapsed ? <ModelIcon /> : "No models yet — save one from a fitted estimator."}
          </div>
        ) : null}
        {models.data?.map((model) => (
          <Row
            key={model.model_id}
            icon={<ModelIcon />}
            label={model.name}
            dim={modelFigure(model)}
            depth={26}
            selected={activeId === model.model_id}
            onOpen={(transient) =>
              onOpen({ id: model.model_id, kind: "model", title: model.name }, transient)
            }
            actions={
              <ConfirmDelete
                compact
                what={model.name}
                consequence={MODEL_CONSEQUENCE}
                onDelete={() => removeModel.mutateAsync(model.model_id)}
              />
            }
          />
        ))}
      </div>
    </aside>
  );
}
