import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import type { StepSchema } from "@/inspector/schema";

import { api } from "./client";

/** The payload shapes the server publishes; the Phase 1.1 contract they grew
 * from is kept in tests/fixtures/contract/. Only the fields the shell reads are
 * typed. */

export interface Project {
  project_id: string;
  name: string;
  description: string;
  directory: string;
  created_at: string;
  /** The server's own version, which is what every experiment records. */
  app_version: string;
  /** How many unnamed runs are kept; older ones go after each run (#481). */
  keep_runs: number;
}

/** What a column of a dataset is for (#371), as `models.ColumnRole` says. */
export type ColumnRole = "target" | "class" | "group" | "ignore";

export interface DatasetVersion {
  version_id: string;
  version: number;
  content_hash: string;
  n_samples: number;
  n_variables: number;
  axis: { kind: string; unit: string | null; values?: number[] };
  sample_ids: string[];
  targets: Record<string, number[]>;
  metadata_columns: Record<string, (string | number)[]>;
  excluded_samples: number[];
  excluded_variables: number[];
  /** Metadata columns whose role the user chose (#371); absent when none was. */
  column_roles?: Record<string, "class" | "group">;
  /** What this version changed from its parent, each column to its new role. */
  role_changes?: Record<string, ColumnRole>;
  source: {
    filename: string;
    reader: string;
    reader_version: string;
    file_hash: string;
    imported_at?: string;
  } | null;
  derived_from: string | null;
  array_path: string;
  created_at: string;
}

/** What a reader says it found, before anything is committed. Every value the
 * user can correct arrives with the alternatives the reader considered. */
export interface Detected<T> {
  value: T;
  alternatives: T[];
}

export interface ImportPreview {
  source: {
    filename: string;
    file_hash: string;
    reader: string;
    reader_version: string;
    size_bytes: number;
  };
  detected: {
    delimiter: Detected<string>;
    decimal: Detected<string>;
    orientation: Detected<string>;
    n_samples: number;
    n_variables: number;
    axis: {
      kind: string;
      unit: string | null;
      start: number;
      end: number;
      reconstructed: boolean;
      note?: string;
    };
    metadata_columns: string[];
    targets: string[];
    discarded: { what: string; why: string }[];
    /** Which spectrum block an OPUS file is read from (#187); absent for
     * every other format. */
    block?: Detected<string>;
    /** Which array of a MAT-file is the spectra, and which vector its axis
     * (#284); absent for every other format. */
    matrix?: Detected<string>;
    axis_variable?: Detected<string>;
    /** What the axis's numbers are, where the reader guessed it from them
     * alone (#336); absent when the file states its unit. */
    axis_kind?: Detected<string>;
  };
  /** The axis values of the columns in `rows` (#433). */
  head: { sample_ids: string[]; rows: number[][]; axis?: number[] };
  /** The role the import gives each non-spectral column (#433). */
  roles?: Record<string, ColumnRole>;
}

export interface DatasetEntry {
  dataset: { dataset_id: string; name: string; description: string };
  versions: DatasetVersion[];
}

export interface PipelineNode {
  id: string;
  type: string;
  inputs: string[];
  /** Preprocessing nodes carry `step`; estimators and splits carry `spec`. */
  step?: { kind: string; [key: string]: unknown };
  spec?: { kind: string; [key: string]: unknown };
  version_id?: string;
}

export interface Pipeline {
  pipeline_id: string;
  name: string;
  nodes: PipelineNode[];
}

export interface PipelineState {
  pipeline_id: string;
  nodes: Record<string, { state: string; progress?: number; reason?: string; message?: string }>;
  /** Presentation only, and deliberately outside Pipeline.content_hash():
   * moving a node must not change the science (design/data-model.md). */
  layout: Record<string, { x: number; y: number }>;
}

export interface Experiment {
  experiment_id: string;
  status: string;
  started_at: string | null;
  finished_at: string | null;
  /** The last estimator's numbers. A regression fills the named fields
   * (#188); a decomposition leaves them null, which is section 11's absence. */
  metrics: {
    explained_variance: number[] | null;
    rmsec?: number | null;
    rmsecv?: number | null;
    rmsep?: number | null;
    r2?: number | null;
    q2?: number | null;
    bias?: number | null;
    /** A classification's, filled since #185; null for every other task. */
    accuracy?: number | null;
    extra?: Record<string, number>;
  } | null;
  /** Each estimator node's own metrics, by node id (#434); absent on runs
   * recorded before. */
  node_metrics?: Record<string, NonNullable<Experiment["metrics"]>>;
}

/** What the spectra endpoint returns for one node. Decimation is consumed,
 * never computed here: the fixture carries the decimated and band forms and
 * 1.2 computes them server-side, where PROPOSAL.md section 13 puts them. */
export interface SpectraPayload {
  node_id: string;
  label: string;
  axis: { kind: string; unit: string | null; values: number[] };
  ordinate: { label: string };
  n_spectra: number;
  decimation: {
    variables_total: number;
    variables_kept: number;
    traces_total: number;
    traces_drawn: number;
    banded: boolean;
  };
  traces: { index: number; sample_id: string; y: number[] }[];
  /** Present only when the set is banded, more spectra than are drawn (#355). */
  band?: { n_spectra: number; y_lower: number[]; y_median: number[]; y_upper: number[] };
}

/** `outliers.md` section 5's rules, in the order the flags table names them. */
export type OutlierRule = "t2" | "q" | "leverage" | "residual" | "robust";

/** One estimator node's results. Every number is the kernel's: scores,
 * loadings, variances, T², SPE and both limits arrive as data. */
export interface PcaPayload {
  node_id: string;
  task: string;
  n_components: number;
  n_samples: number;
  n_variables: number;
  rank: number;
  samples: { index: number; sample_id: string }[];
  scores: number[][];
  loadings: {
    axis: { kind: string; unit: string | null; values: number[] };
    components: number[][];
  };
  eigenvalues: number[];
  explained_variance_ratio: number[];
  cumulative_explained_variance: number[];
  diagnostics: {
    hotelling_t2: number[];
    hotelling_t2_limit: number;
    spe: number[];
    spe_limit: number;
    /** The kernel's own sentence when the limit is outside Jackson-Mudholkar's
     * domain (#71); `null` for every ordinary model and every regression. */
    spe_limit_caveat?: string | null;
    alpha: number;
  };
  /** `outliers.md` (#278): PCA, PLS and PCR only. Calibration rows, in the
   * order of `samples`. A diagnostic that could not be computed is `null`,
   * with the kernel's sentence in `caveats` under its rule's name.
   *
   * Not in `/results/{node}` (#314): the robust distance is a search the rest
   * of the tab should not wait for. The outlier row fetches it from
   * `/results/{node}/outliers` and attaches it here for the panels. */
  outliers?: {
    leverage: number[] | null;
    /** `null` for a PCA; an entry is `null` where the row is fitted exactly. */
    studentised_residuals: (number | null)[] | null;
    robust_distance: number[] | null;
    limits: Record<OutlierRule, number>;
    caveats: Partial<Record<OutlierRule, string>>;
    /** Every calibration row that breaks a rule, naming each rule it breaks
     * and how many, most rules first (#335). */
    flags: { index: number; rules: OutlierRule[]; n_rules: number }[];
    /** A classifier's diagnostics, each sample against its own class's PCA
     * (outliers.md section 8); its limits are per sample, its class's. */
    classwise?: {
      classes: string[];
      class_of: number[];
      n_components: number[];
      t2: number[];
      t2_limit: number[];
      q: number[];
      q_limit: number[];
      leverage_limit: number[];
    };
    /** The version these rows are rows of (#279): an exclusion from the flags
     * table is made against it, not against wherever the source is now. */
    dataset_id: string;
    version_id: string;
  };
  /** The held-out rows of the fitted fold, present only below a split. Its
   * `observed` and `predicted` are there only for a regression. */
  validation?: {
    fold: number;
    samples: { index: number; sample_id: string }[];
    scores: number[][];
    hotelling_t2: number[];
    spe: number[];
    observed?: number[];
    predicted?: number[];
    /** A classification's held-out assignments, as indices into `classes`. */
    predicted_class?: number[];
  };
  /** Present only when `task === "regression"`. The half of a PLS result that
   * has no counterpart on a decomposition; everything above is shared. */
  regression?: {
    /** `pls` or `pcr` (#272); a result stored before it is served as `pls`. */
    method?: string;
    target: string | null;
    observed: number[];
    predicted: number[];
    coefficients: number[];
    /** The estimator's input mean on the node's own axis (#281): the spectrum
     * a variable selection is marked over. Absent on a result served before. */
    x_mean?: number[];
    vip: number[];
    y_loadings: number[];
    y_explained_variance_ratio: number[];
  };
  /** Present only when `task === "classification"` (#185, `pls-da.md`). The
   * model is the regression block above on a {0, 1} dummy response; this is
   * the coding, the assignments and the confusion matrices. */
  /** A SIMCA's own block (#275, simca.md section 5); the shared scores,
   * loadings and limits are empty for it. */
  simca?: {
    class_column: string;
    classes: string[];
    models: {
      class: string;
      n_samples: number;
      t2_limit: number;
      q_limit: number;
      spe_limit_caveat: string | null;
    }[];
    sets: Record<
      string,
      {
        table: number[][];
        none: number[];
        sizes: number[];
        class_metrics: { n: number; sensitivity?: number; specificity?: number }[];
        samples: { index: number; sample_id: string }[];
        distances: number[][];
      }
    >;
  };
  classification?: {
    class_column: string | null;
    classes: string[];
    predicted_class: number[];
    /** Each calibration row's own class as a code into `classes` (#436);
     * null for a label the model never saw. Absent from a cached response
     * from before it. */
    observed_class?: (number | null)[];
    /** A logistic regression's (#380): n x K, columns in `classes` order. */
    probabilities?: number[][];
    /** `calibration`, and below a split `cross_validation` and `held_out`:
     * rows observed, columns assigned, in `classes` order. */
    confusion: Record<string, number[][]>;
    /** `classification.md` section 3, per set and per class in `classes`
     * order; a metric whose denominator is zero is absent. Served since #269,
     * so a cached response from before it may lack it. */
    class_metrics?: Record<
      string,
      { n: number; sensitivity?: number; specificity?: number; precision?: number }[]
    >;
  };
  /** `metrics-and-validation.md` section 11's table, flat. **A metric that
   * could not be computed is absent** - never zero, never NaN - so a reader
   * must render `undefined` as an em dash rather than a number. */
  metrics?: Partial<Record<string, number>>;
  /** RMSECV against component count, one point per `A`. Empty above a split. */
  rmsecv_curve?: number[];
  /** An OPLS-DA's S-plot (#379): each variable's covariance and correlation with t pred. */
  s_plot?: { covariance: number[]; correlation: number[] };
  /** The same curve against its named parameter (#373); absent with no curve. */
  tuning_curve?: TuningCurve;
}

/** `metrics-and-validation.md` section 15: a metric against one complexity
 * parameter over one fold assignment, and the value the node was fitted with. */
export interface TuningCurve {
  parameter: string;
  metric: string;
  values: number[];
  /** `null` where a fold could not fit that value (#375): absent, never a guess. */
  scores: (number | null)[];
  log: boolean;
  chosen: number;
}

/** `GET /results/{id}/coefficients`: the model as `y = intercept + X_raw · b`
 * on the dataset's own axis (#144), or `available: false` with the sentence
 * naming the step that cannot be folded. */
export interface CoefficientsPayload {
  node_id: string;
  available: boolean;
  reason?: string;
  target?: string | null;
  intercept?: number;
  coefficients?: number[];
  axis?: { kind: string; unit: string | null; values: number[] };
}

/** `GET /results/{id}/contributions/{sample}` (#186): which variables put one
 * sample where the diagnostics show it. Signed `T²` contributions summing to
 * its `T²`, and the residual with its squares summing to its SPE, on the
 * node's own axis. */
export interface ContributionsPayload {
  node_id: string;
  sample: { index: number; sample_id: string };
  axis: { kind: string; unit: string | null; values: number[] };
  hotelling_t2: { total: number; contributions: number[] };
  spe: { total: number; residual: number[]; contributions: number[] };
}

export interface Job {
  job_id: string;
  experiment_id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  progress: number;
  message: string;
  /** Which node the run is on, or the one a failure stopped at. Added by #85;
   * the five fields above are Phase 1.1's and did not change. */
  node_id: string | null;
}

/** The dataset version the pipeline's source node names.
 *
 * Not `datasets[0]`: a project can hold more than one import, and the one the
 * recipe runs on is the one whose columns a PLS node can model (#182). */
export function sourceVersionOf(
  pipeline: Pipeline | undefined,
  datasets: DatasetEntry[] | undefined,
): DatasetVersion | undefined {
  const wanted = pipeline?.nodes.find((node) => node.type === "source")?.version_id;
  if (!wanted) return undefined;
  return datasets
    ?.flatMap((entry) => entry.versions)
    .find((version) => version.version_id === wanted);
}

export function useProjects() {
  return useQuery({ queryKey: ["projects"], queryFn: () => api<Project[]>("/projects") });
}

/** How many unnamed runs the project keeps (#481). */
export function useKeepRuns() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ projectId, keep }: { projectId: string; keep: number }) =>
      api<Project>(`/projects/${projectId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keep_runs: keep }),
      }),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["projects"] }),
  });
}

/** A new project is empty because nothing has been imported into it, and a
 * dataset is past the envelope because of its own shape. Both states used to
 * need a query parameter; #89 removed the parameters and the states are
 * reached by being in them. */
export function useDatasets(projectId: string | undefined) {
  return useQuery({
    queryKey: ["datasets", projectId],
    queryFn: () => api<DatasetEntry[]>(`/projects/${projectId}/datasets`),
    enabled: Boolean(projectId),
  });
}

/** Nothing is committed by a preview: it reports what the reader found and the
 * user confirms or corrects it. The corrections ride along on the import, so
 * the reader parses with the ones the user actually made.
 *
 * The file goes as multipart, because the request has to carry a file *and*
 * fields. Phase 1.1 sent neither — the screen's file input discarded what was
 * picked and posted an empty body, which the stub answered from a fixture
 * whatever it was sent (#99). The URL is the one it always was. */
/** The import preview, with the user's corrections applied when there are
 * any (#284): another matrix of a MAT-file is another table. */
export function useImportPreview() {
  return useMutation({
    mutationFn: ({ file, corrections }: { file: File; corrections?: Record<string, string> }) => {
      const body = new FormData();
      body.append("file", file);
      if (corrections) body.append("corrections", JSON.stringify(corrections));
      return api<ImportPreview>("/import/preview", { method: "POST", body });
    },
  });
}

export function useImportDataset() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      file,
      corrections,
      roles = {},
    }: {
      file: File;
      corrections: Record<string, string>;
      roles?: Record<string, ColumnRole>;
    }) => {
      const body = new FormData();
      body.append("file", file);
      body.append("corrections", JSON.stringify(corrections));
      body.append("roles", JSON.stringify(roles));
      return api<DatasetEntry>("/import", { method: "POST", body });
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["datasets"] });
      void client.invalidateQueries({ queryKey: ["pipeline"] });
      void client.invalidateQueries({ queryKey: ["pipeline-state"] });
    },
  });
}

/** A project holds one pipeline and serves it, and its latest experiment, as
 * `current`. */
/** Leave rows of a version out (#270): the server writes a new version
 * without them and moves the pipeline's source onto it, so the datasets, the
 * recipe and its state all change. */
export function useExcludeSamples() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      datasetId,
      fromVersionId,
      exclude,
    }: {
      datasetId: string;
      fromVersionId: string;
      exclude: number[];
    }) =>
      api<DatasetEntry>(`/datasets/${datasetId}/versions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_version_id: fromVersionId, exclude }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["datasets"] });
      void client.invalidateQueries({ queryKey: ["pipeline"] });
      void client.invalidateQueries({ queryKey: ["pipeline-state"] });
    },
  });
}

/** Give columns of a version new roles (#371): the server writes a new version
 * with them and moves the pipeline's source onto it, as an exclusion does. */
export function useChangeRoles() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      datasetId,
      fromVersionId,
      roles,
    }: {
      datasetId: string;
      fromVersionId: string;
      roles: Record<string, ColumnRole>;
    }) =>
      api<DatasetEntry>(`/datasets/${datasetId}/roles`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_version_id: fromVersionId, roles }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["datasets"] });
      void client.invalidateQueries({ queryKey: ["pipeline"] });
      void client.invalidateQueries({ queryKey: ["pipeline-state"] });
    },
  });
}

export function usePipeline() {
  return useQuery({ queryKey: ["pipeline"], queryFn: () => api<Pipeline>("/pipelines/current") });
}

export function usePipelineState() {
  return useQuery({
    queryKey: ["pipeline-state"],
    queryFn: () => api<PipelineState>("/pipelines/current/state"),
    // Run state changes because something in this session changed it - an edit
    // marking downstream nodes stale, or a run advancing. Refetching on every
    // remount would throw those away, and 1.1 has nothing else writing it.
    staleTime: Infinity,
  });
}

/** Save the recipe. The whole node list, not a patch (#108).
 *
 * One project holds one pipeline and one user edits it, so last-write-wins
 * needs no conflict rules, and the canvas already holds the entire graph it is
 * drawing - sending a diff would mean inventing an operation language for a
 * problem nobody has yet.
 *
 * Both queries are invalidated because both change: the pipeline is the new
 * recipe, and the state is derived from it - a node whose key changed has no
 * arrays under the new key and comes back `not_run`. Nothing here writes
 * staleness; it is read back out of the store.
 */
/** Where the canvas put its nodes.
 *
 * Its own mutation against its own endpoint, mirroring the split the server
 * makes: a position lives outside `Pipeline.content_hash()`, so writing one
 * must not go through the body that carries the recipe. Nothing is
 * invalidated afterwards - the canvas already holds the position it just
 * sent, and the next `pipeline-state` fetch will echo the same value back.
 */
export function useSaveLayout() {
  return useMutation({
    mutationFn: (layout: Record<string, { x: number; y: number }>) =>
      api<{ layout: Record<string, { x: number; y: number }> }>("/pipelines/current/layout", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ layout }),
      }),
  });
}

/** Shared by every `useSavePipeline`, so the Run button can see a save in
 * flight from any screen (#291): a run started before the PUT lands executes
 * the recipe as it was. */
export const SAVE_PIPELINE = ["save-pipeline"] as const;

export function useSavePipeline() {
  const client = useQueryClient();
  return useMutation({
    mutationKey: SAVE_PIPELINE,
    mutationFn: (nodes: PipelineNode[]) =>
      api<Pipeline>("/pipelines/current", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nodes }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["pipeline"] });
      void client.invalidateQueries({ queryKey: ["pipeline-state"] });
      void client.invalidateQueries({ queryKey: ["experiment"] });
    },
  });
}

/** One line of the history (#209): what a row draws, not the whole record.
 * The record is `GET /experiments/{id}`, which serves any run, not only the
 * newest. */
export interface ExperimentRow {
  experiment_id: string;
  /** What the user called it (#414); `null` reads as "Run N". */
  name?: string | null;
  /** Its number in the project, fixed when recorded (#481); absent on older runs. */
  number?: number | null;
  status: string;
  started_at: string | null;
  finished_at: string | null;
  pipeline_hash: string;
  n_nodes: number;
  dataset_version_id: string;
  error: string | null;
  /** Absent renders as an em dash: a metric that could not be computed is
   * null, never zero (`metrics-and-validation.md` section 11). */
  metrics: {
    rmsecv: number | null;
    q2: number | null;
    accuracy: number | null;
    explained_variance: number | null;
  } | null;
}

/** The whole record of one run: what it ran, against what, and what it scored. */
export interface ExperimentRecord extends Experiment {
  project_id: string;
  dataset_version_id: string;
  dataset_content_hash: string;
  error: string | null;
  pipeline_snapshot: Pipeline;
  resolved_splits: { node_id: string; train_indices: number[][]; test_indices: number[][] }[];
  environment: {
    app_version: string;
    python_version: string;
    platform: string;
    packages: Record<string, string>;
    recorded_at: string;
  } | null;
}

export function useExperiments() {
  return useQuery({
    queryKey: ["experiments"],
    queryFn: () => api<ExperimentRow[]>("/experiments"),
  });
}

export function useExperimentRecord(experimentId: string | undefined) {
  return useQuery({
    queryKey: ["experiment-record", experimentId],
    queryFn: () => api<ExperimentRecord>(`/experiments/${experimentId}`),
    enabled: Boolean(experimentId),
    staleTime: Infinity,
  });
}

export function useExperiment() {
  return useQuery({
    queryKey: ["experiment"],
    queryFn: () => api<Experiment>("/experiments/current"),
  });
}

/** A run is a real job: it advances, it can be cancelled and it can fail. The
 * poll stops when the job reaches a terminal status. */
export function useSpectra(nodeId: string | undefined) {
  return useQuery({
    queryKey: ["spectra", nodeId],
    queryFn: () => api<SpectraPayload>(`/spectra/${nodeId}`),
    enabled: Boolean(nodeId),
    // The decimated payload is the largest thing crossing the wire; holding it
    // means switching between two nodes does not refetch either.
    staleTime: Infinity,
  });
}

export function useResults(nodeId: string | undefined) {
  return useQuery({
    queryKey: ["results", nodeId],
    queryFn: () => api<PcaPayload>(`/results/${nodeId}`),
    enabled: Boolean(nodeId),
    staleTime: Infinity,
  });
}

export function useCoefficients(nodeId: string | undefined) {
  return useQuery({
    queryKey: ["coefficients", nodeId],
    queryFn: () => api<CoefficientsPayload>(`/results/${nodeId}/coefficients`),
    enabled: Boolean(nodeId),
    staleTime: Infinity,
  });
}

export function useOutliers(nodeId: string, enabled: boolean) {
  return useQuery({
    queryKey: ["outliers", nodeId],
    queryFn: () => api<NonNullable<PcaPayload["outliers"]>>(`/results/${nodeId}/outliers`),
    enabled,
    staleTime: Infinity,
  });
}

/** `variable-selection.md` section 4 (#282). */
export interface IplsPayload {
  intervals: {
    start: number;
    stop: number;
    axis_start: number;
    axis_end: number;
    rmsecv: number;
    n_components: number;
  }[];
  full: { rmsecv: number; n_components: number };
  steps: { interval: number; rmsecv: number }[];
  /** The column positions Apply writes: every interval on the forward path. */
  selected: number[];
}

/** `variable-selection.md` section 6 (#283). */
export interface CarsPayload {
  runs: { n_variables: number; rmsecv: number; n_components: number }[];
  best: number;
  seed: number;
  selected: number[];
}

/** `variable-selection.md` section 8 (#331): a selection validated in an outer loop. */
export interface NestedPayload {
  method: "vip" | "b" | "ipls" | "cars";
  outer_rmsecv: number;
  inner_rmsecv: number;
  n_outer_folds: number;
  inner_splits: number;
  selected: number;
  selected_per_fold: number[];
}

/** `metrics-and-validation.md` section 14 (#333): a y-permutation test. */
export interface PermutationPayload {
  node_id: string;
  n_permutations: number;
  observed: number;
  null: number[];
  p_value: number;
  seed: number;
  greater_is_better: boolean;
}

/** Submit a permutation test; the answer is a job, polled with `useJob`. */
export function useStartPermutation(nodeId: string) {
  return useMutation({
    mutationFn: (n: number) =>
      api<Job>(`/results/${nodeId}/permutation?n_permutations=${n}`, { method: "POST" }),
  });
}

/** A finished permutation test's result; asked for only once its job succeeded. */
export function usePermutation(jobId: string | null, done: boolean) {
  return useQuery({
    queryKey: ["permutation", jobId],
    queryFn: () => api<PermutationPayload>(`/permutations/${jobId}`),
    enabled: Boolean(jobId) && done,
    staleTime: Infinity,
    retry: false,
  });
}

/** `pls-regression.md` section 16 (#334): percentile bands, or null where
 * there is none - a PCR's VIP, an unfoldable chain's coefficients. */
export interface BootstrapPayload {
  node_id: string;
  level: number;
  n_resamples: number;
  seed: number;
  vip: { lower: number[]; upper: number[] } | null;
  coefficients: { lower: number[]; upper: number[] } | null;
}

/** Run only when asked: `resamples` is null until the user presses Bootstrap. */
export function useBootstrap(nodeId: string, resamples: number | null) {
  return useQuery({
    queryKey: ["bootstrap", nodeId, resamples],
    queryFn: () => api<BootstrapPayload>(`/results/${nodeId}/bootstrap?n_resamples=${resamples}`),
    enabled: resamples !== null,
    staleTime: Infinity,
    retry: false,
  });
}

/** Run only when asked: `query` is null until the user presses Validate. */
export function useNested(nodeId: string, query: string | null) {
  return useQuery({
    queryKey: ["nested", nodeId, query],
    queryFn: () => api<NestedPayload>(`/results/${nodeId}/nested?${query}`),
    enabled: query !== null,
    staleTime: Infinity,
    retry: false,
  });
}

/** Run only when asked: `runs` is null until the user presses Run. */
export function useCars(nodeId: string, runs: number | null) {
  return useQuery({
    queryKey: ["cars", nodeId, runs],
    queryFn: () => api<CarsPayload>(`/results/${nodeId}/cars?n_runs=${runs}`),
    enabled: runs !== null,
    staleTime: Infinity,
    retry: false,
  });
}

/** Run only when asked: `intervals` is null until the user presses Run. */
export function useIpls(nodeId: string, intervals: number | null) {
  return useQuery({
    queryKey: ["ipls", nodeId, intervals],
    queryFn: () => api<IplsPayload>(`/results/${nodeId}/ipls?n_intervals=${intervals}`),
    enabled: intervals !== null,
    staleTime: Infinity,
    retry: false,
  });
}

export function useContributions(nodeId: string | undefined, sample: number | null) {
  return useQuery({
    queryKey: ["contributions", nodeId, sample],
    queryFn: () => api<ContributionsPayload>(`/results/${nodeId}/contributions/${sample}`),
    enabled: Boolean(nodeId) && sample !== null,
    staleTime: Infinity,
  });
}

export function useStepSchema() {
  return useQuery({
    queryKey: ["step-schema"],
    queryFn: () => api<StepSchema>("/schema/steps"),
    staleTime: Infinity,
  });
}

export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api<Job>(`/jobs/${jobId}`),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "queued" || status === "running" ? 400 : false;
    },
  });
}

/** A run fails when it fails. #89 removed the parameter that used to make one. */
export function useRunExperiment() {
  return useMutation({
    mutationFn: () => api<Job>("/experiments/current/run", { method: "POST" }),
  });
}

export function useCancelJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => api<Job>(`/jobs/${jobId}/cancel`, { method: "POST" }),
    onSuccess: (job) => client.setQueryData(["job", job.job_id], job),
  });
}

/** One saved model, as the registry lists it and its screen reads it (#219).
 *
 * `artifact_path` is a path inside the project directory and never contents:
 * `PROPOSAL.md` section 11 splits storage so a project directory can be zipped
 * and sent, and the database holds the reference.
 */
export interface ModelRow {
  model_id: string;
  experiment_id: string;
  name: string;
  task: string;
  node_id: string;
  artifact_path: string;
  artifact_hash: string;
  created_at: string;
  metrics: {
    rmsec: number | null;
    rmsecv: number | null;
    rmsep: number | null;
    r2: number | null;
    q2: number | null;
    accuracy: number | null;
    explained_variance: number | null;
  };
}

export function useModels() {
  return useQuery({ queryKey: ["models"], queryFn: () => api<ModelRow[]>("/models") });
}

export function useModel(modelId: string | undefined) {
  return useQuery({
    queryKey: ["model", modelId],
    queryFn: () => api<ModelRow>(`/models/${modelId}`),
    enabled: Boolean(modelId),
    staleTime: Infinity,
  });
}

/** Save one fitted estimator as a model this project holds.
 *
 * The saved row is seeded into its own cache entry as well as invalidating the
 * list, so opening the model the save just produced does not wait for a second
 * request to say what the first already returned.
 */
export function useSaveModel() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ nodeId, name }: { nodeId: string; name: string }) =>
      api<ModelRow>(`/results/${nodeId}/save`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      }),
    onSuccess: (model) => {
      client.setQueryData(["model", model.model_id], model);
      void client.invalidateQueries({ queryKey: ["models"] });
    },
  });
}

/** Deleting and renaming (#414). Each delete refetches what lists the item;
 * the shell closes any tab left pointing at it. */
export const DELETED_EVENT = "cw:deleted";

function useRemove(path: (id: string) => string, lists: string[][]) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api<void>(path(id), { method: "DELETE" }),
    onSuccess: (_, id) => {
      for (const queryKey of lists) void client.invalidateQueries({ queryKey });
      // The tab id is the last part: a version's tab is its version id.
      window.dispatchEvent(new CustomEvent(DELETED_EVENT, { detail: id.split("/").at(-1) }));
    },
  });
}

export const useDeleteExperiment = () =>
  useRemove((id) => `/experiments/${id}`, [["experiments"], ["experiment"], ["pipeline-state"]]);

export const useDeleteModel = () => useRemove((id) => `/models/${id}`, [["models"]]);

/** `id` is `datasetId/versionId`, the route's own two parts. */
export const useDeleteVersion = () =>
  useRemove((id) => `/datasets/${id.replace("/", "/versions/")}`, [["datasets"]]);

export function useRenameExperiment() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ id, name }: { id: string; name: string }) =>
      api<ExperimentRow>(`/experiments/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["experiments"] });
      void client.invalidateQueries({ queryKey: ["experiment"] });
    },
  });
}

/** The project switcher (#415). */
export interface RecentProject {
  directory: string;
  project_id: string;
  name: string;
  last_opened: string;
  exists: boolean;
  current: boolean;
}

export interface FolderListing {
  path: string;
  parent: string | null;
  dirs: { name: string; path: string; is_project: boolean }[];
}

export function useRecentProjects(enabled: boolean) {
  return useQuery({
    queryKey: ["projects-recent"],
    queryFn: () => api<RecentProject[]>("/projects/recent"),
    enabled,
  });
}

export function useFolder(path: string | undefined) {
  return useQuery({
    queryKey: ["fs-dirs", path ?? ""],
    queryFn: () => api<FolderListing>(`/fs/dirs${path ? `?path=${encodeURIComponent(path)}` : ""}`),
  });
}

/** Create or open a project and make it the server's current one. Every
 * cached answer was the old project's, so all of them are dropped and the
 * screens refetch. */
export function useSwitchProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ mode, path, name }: { mode: "new" | "open"; path: string; name?: string }) =>
      api<Project>(mode === "new" ? "/projects" : "/projects/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(mode === "new" ? { path, name } : { path }),
      }),
    onSuccess: () => {
      void client.resetQueries();
    },
  });
}
