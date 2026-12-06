import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { useIsMutating, useQueryClient } from "@tanstack/react-query";

import type { DatasetEntry, ExperimentRow } from "@/api/queries";
import {
  DELETED_EVENT,
  sourceVersionOf,
  useCancelJob,
  useDatasets,
  useJob,
  usePipeline,
  usePipelineState,
  useExperiments,
  useModels,
  useProjects,
  useResults,
  SAVE_PIPELINE,
  useRunExperiment,
  useSavePipeline,
} from "@/api/queries";
import { DatasetView } from "@/screens/DatasetView";
import { ExperimentView } from "@/screens/ExperimentView";
import { LineageView } from "@/screens/LineageView";
import { ModelView } from "@/screens/ModelView";
import { EmptyProject } from "@/screens/EmptyProject";
import { CannotLoad } from "@/states/CannotLoad";
import { Import } from "@/screens/Import";
import { PipelineCanvas } from "@/canvas/PipelineCanvas";
import { AnalysisResults } from "@/screens/analysis/AnalysisResults";
import { CompareResults } from "@/screens/analysis/CompareResults";
import { SpectraView } from "@/screens/SpectraView";
import { ThemeName } from "@/plot/theme";
import { Inspector } from "@/shell/Inspector";
import { ProjectMenu } from "@/shell/ProjectMenu";
import { Sidebar, nodeLabels } from "@/shell/Sidebar";
import { StatusBar } from "@/shell/StatusBar";
import { TabStrip } from "@/shell/TabStrip";
import { FlaskIcon, KIND_ICONS, MoonIcon, SunIcon } from "@/shell/icons";
import { nodeMetrics } from "@/shell/nodeMetrics";
import { MOST, Notices, type Notice } from "@/shell/Notices";
import { mod, ShortcutsOverlay, typing } from "@/shell/shortcuts";
import { emptyTabs, restorable, tabsReducer, type Tab, type TabState } from "@/shell/tabs";
import { classColumns as classColumnsOf } from "@/shell/classColumns";

/** The frame every screen opens inside. The measurements are the artboard's -
 * see src/styles/shell.css, which is ported from design/canvas/_base.css. */

type Theme = "t-light" | "t-dark";

/** Where #413 keeps the layout. One key per project, so two projects keep
 * their own tabs; the theme is the user's, not a project's. */
const THEME_KEY = "cw:theme";

function readStored<T>(key: string | undefined): T | undefined {
  if (!key) return undefined;
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? undefined : (JSON.parse(raw) as T);
  } catch {
    return undefined;
  }
}

function writeStored(key: string | undefined, value: unknown) {
  if (!key) return;
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // A full or disabled store loses the layout, not the session.
  }
}

/** State kept under `key`, read again when the key changes (the project id
 * arrives after the first render). Held with its key, so a value is never
 * written under a key it was not read from. */
function useStored<T>(key: string | undefined, fallback: T, clean: (value: T) => T = (v) => v) {
  const [held, setHeld] = useState(() => ({ key, value: clean(readStored<T>(key) ?? fallback) }));
  let current = held;
  if (held.key !== key) {
    current = { key, value: clean(readStored<T>(key) ?? fallback) };
    setHeld(current);
  }
  useEffect(() => writeStored(held.key, held.value), [held]);
  const set = useCallback((value: T) => setHeld((h) => ({ ...h, value })), []);
  return [current.value, set] as const;
}

function initialTheme(): Theme {
  const picked = readStored<Theme>(THEME_KEY);
  if (picked === "t-light" || picked === "t-dark") return picked;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "t-dark" : "t-light";
}

/** A region the user can drag wider or collapse. The handle straddles the rule
 * so the pointer target is bigger than the line it moves. */
function useResizable(
  key: string | undefined,
  initial: number,
  min: number,
  max: number,
  side: "left" | "right",
) {
  const clamp = useCallback(
    (value: number) => (Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : initial),
    [initial, min, max],
  );
  const [width, setWidth] = useStored(key, initial, clamp);
  const dragging = useRef(false);

  const onPointerDown = useCallback(
    (event: React.PointerEvent) => {
      dragging.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
      const startX = event.clientX;
      const startWidth = width;
      const move = (moveEvent: PointerEvent) => {
        if (!dragging.current) return;
        const delta = side === "left" ? moveEvent.clientX - startX : startX - moveEvent.clientX;
        setWidth(Math.min(max, Math.max(min, startWidth + delta)));
      };
      const up = () => {
        dragging.current = false;
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    },
    [width, min, max, side, setWidth],
  );

  return { width, onPointerDown };
}

function Pane({
  tab,
  datasets,
  targets,
  classColumns,
  onImported,
  onCloseImport,
  onOpenNode,
  onOpenDataset,
  onCompare,
  onCompareRuns,
  onRun,
  onApplySpec,
}: {
  tab: Tab | undefined;
  datasets: DatasetEntry[] | undefined;
  targets: string[];
  classColumns: string[];
  onOpenNode: (id: string, label: string) => void;
  onOpenDataset?: () => void;
  onCompare: (left: string, right: string) => void;
  onCompareRuns: (left: string, right: string) => void;
  onRun: () => void;
  /** Writes a node's spec and runs it (#439: a point picked on its curve). */
  onApplySpec?: (nodeId: string, spec: Record<string, unknown>) => void;
  onImported: (versionId: string, name: string) => void;
  onCloseImport: () => void;
}) {
  if (tab?.kind === "import") {
    return <Import onImported={onImported} onCancel={onCloseImport} />;
  }

  if (tab?.kind === "pipeline")
    return (
      <PipelineCanvas
        onOpenNode={onOpenNode}
        onOpenDataset={onOpenDataset}
        onCompare={onCompare}
        targets={targets}
        classColumns={classColumns}
      />
    );
  if (tab?.kind === "spectra") {
    const shape = datasets?.[0]?.versions.at(-1);
    return (
      <SpectraView
        nodeId={tab.id}
        title={tab.title}
        samples={shape?.n_samples}
        onRun={onRun}
        variables={shape?.n_variables}
      />
    );
  }
  if (tab?.kind === "results")
    return (
      <AnalysisResults
        nodeId={tab.id}
        title={tab.title}
        onRun={onRun}
        onApplySpec={onApplySpec && ((spec) => onApplySpec(tab.id, spec))}
      />
    );
  if (tab?.kind === "model") return <ModelView modelId={tab.id} title={tab.title} />;
  if (tab?.kind === "experiment")
    return (
      <ExperimentView experimentId={tab.id} title={tab.title} onCompareRuns={onCompareRuns} />
    );
  if (tab?.kind === "lineage") {
    // Both runs in the id, as the node comparison above has it: picking the
    // same pair twice reuses the tab rather than stacking another.
    const [left, right] = tab.id.split("|");
    return <LineageView left={left} right={right} />;
  }
  if (tab?.kind === "compare") {
    // The id carries both nodes, so this tab is stable across opens the way
    // every other one is: picking the same pair twice reuses it.
    const [left, right] = tab.id.split("|");
    return <CompareResults left={left} right={right} />;
  }

  const found = datasets
    ?.flatMap((entry) => entry.versions.map((version) => ({ entry, version })))
    .find((pair) => pair.version.version_id === tab?.id);
  if (found) return <DatasetView entry={found.entry} version={found.version} />;

  if (!tab) {
    return (
      <div className="pane">
        <div className="empty" style={{ padding: 16 }}>
          Nothing open. Select something in the outline.
        </div>
      </div>
    );
  }
  const KindIcon = KIND_ICONS[tab.kind];
  return (
    <div className="pane">
      <div
        style={{
          height: 40,
          flex: "none",
          display: "flex",
          alignItems: "center",
          gap: 9,
          padding: "0 14px",
          borderBottom: "1px solid var(--rule2)",
        }}
      >
        <KindIcon />
        <span style={{ fontWeight: 600, fontSize: 13.5 }}>{tab.title}</span>
        <span className="pill mono">{tab.kind}</span>
      </div>
      {/* The documents themselves are #44 to #48. The shell's job is to open,
          close, reorder, split and focus them. */}
      <div className="empty" style={{ padding: 16 }}>
        {tab.kind} view — built in a later issue.
      </div>
    </div>
  );
}

export function Shell() {
  const [theme, setThemeState] = useState<Theme>(initialTheme);
  // Stored only once picked: until then the system's preference decides.
  const setTheme = (next: Theme) => {
    setThemeState(next);
    writeStored(THEME_KEY, next);
  };
  const [state, dispatch] = useReducer(tabsReducer, emptyTabs);

  const queryClient = useQueryClient();
  const projects = useProjects();
  const project = projects.data?.[0];
  const prefix = project ? `cw:${project.project_id}:` : undefined;
  const at = (name: string) => (prefix ? prefix + name : undefined);
  const [sidebarCollapsed, setSidebarCollapsed] = useStored(at("sidebar-collapsed"), false);
  const [inspectorCollapsed, setInspectorCollapsed] = useStored(at("inspector-collapsed"), false);
  const sidebar = useResizable(at("sidebar-width"), 248, 180, 420, "left");
  const inspector = useResizable(at("inspector-width"), 292, 220, 460, "right");
  const datasets = useDatasets(project?.project_id);
  const pipeline = usePipeline();
  const pipelineState = usePipelineState();
  const experiments = useExperiments();
  const models = useModels();

  // #414: a deleted run, model or version closes every tab showing it,
  // including a comparison that names it as one side.
  const openTabs = useRef(state.tabs);
  openTabs.current = state.tabs;
  useEffect(() => {
    const closeDeleted = (event: Event) => {
      const id = (event as CustomEvent<string>).detail;
      for (const tab of openTabs.current) {
        if (tab.id.split("|").includes(id)) dispatch({ type: "close", id: tab.id });
      }
    };
    window.addEventListener(DELETED_EVENT, closeDeleted);
    return () => window.removeEventListener(DELETED_EVENT, closeDeleted);
  }, []);

  // #413: the open tabs, per project. Written only once this project's have
  // been read back, so the empty start never overwrites them; read back only
  // once everything a tab can point at has loaded, so a tab for something
  // since deleted is dropped rather than reopened onto "not found".
  const tabsKey = at("tabs");
  const restored = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (tabsKey && restored.current === tabsKey) writeStored(tabsKey, state);
  }, [state, tabsKey]);
  // #415: another project's tabs never carry over to this one. Cleared as
  // the project changes, so a tab opened before the restore below is this
  // project's, and the restore keeps it (#451).
  const shownKey = useRef<string | undefined>(undefined);
  useEffect(() => {
    // Only a switch from one project to another: the first project's key
    // arriving after a quick first click must not clear that click's tab.
    if (shownKey.current && tabsKey && shownKey.current !== tabsKey) dispatch({ type: "reset" });
    if (tabsKey) shownKey.current = tabsKey;
  }, [tabsKey]);
  useEffect(() => {
    if (!tabsKey || restored.current === tabsKey) return;
    // An empty project has no pipeline yet: its 404 is an answer, not a wait.
    if (!datasets.data || !(pipeline.data || pipeline.isError) || !experiments.data || !models.data)
      return;
    restored.current = tabsKey;
    const stored = readStored<TabState>(tabsKey);
    if (!stored?.tabs) return;
    dispatch({
      type: "restore",
      state: restorable(stored, {
        nodes: new Set((pipeline.data?.nodes ?? []).map((node) => node.id)),
        versions: new Set(datasets.data.flatMap((entry) => entry.versions.map((v) => v.version_id))),
        runs: new Set(experiments.data.map((run) => run.experiment_id)),
        models: new Set(models.data.map((model) => model.model_id)),
      }),
    });
  }, [tabsKey, datasets.data, pipeline.data, pipeline.isError, experiments.data, models.data]);

  const [dismissedFailure, setDismissedFailure] = useState(false);
  /** A save or a run the server refused. Its sentence is the message: without
   * this, Apply and Run failed as an unhandled rejection and nothing moved. */
  /** Why Run pipeline cannot start, or null when it can (#432). Only a
   * project with no dataset has nothing to run: a source alone is worth
   * running, because the spectra it draws are a result. */
  const nothingToRun = pipeline.data ? null : "Nothing to run yet: import a dataset first.";
  const [actionError, setActionError] = useState<string | null>(null);
  // #432: a refusal describes the pipeline as it was. Once the pipeline
  // changes - an import starts one, a save edits it - the banner is about
  // something that is no longer there, so it goes.
  useEffect(() => setActionError(null), [pipeline.data]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const job = useJob(jobId);
  const run = useRunExperiment();
  const save = useSavePipeline();
  const cancel = useCancelJob();

  /** A run moves the canvas, so the canvas has to be asked again.
   *
   * `pipelines/{id}/state` derives each node's state from what is on disk and
   * from the job table, so it is the only thing that knows which node is
   * running now and which one a failure stopped at. Nothing refetched it while
   * a job advanced: in Phase 1.1 the stub's fixture had a node permanently
   * `running` and another permanently `failed`, so the states were on screen
   * without anything asking for them. Against a real backend they are events,
   * and this is what turns the job's progress into the graph the artboard
   * draws. The `job` query already polls; this follows it rather than adding a
   * second timer.
   */
  const advanced = `${job.data?.status ?? ""}:${job.data?.node_id ?? ""}`;
  useEffect(() => {
    if (!jobId) return;
    void queryClient.invalidateQueries({ queryKey: ["pipeline-state"] });
  }, [advanced, jobId, queryClient]);

  /** A run rewrites the arrays every open tab is drawing, and #157 was that
   * nothing said so: only `pipeline-state` was invalidated, so a tab kept
   * drawing what it fetched before the run and a re-run read as a run that
   * did nothing.
   *
   * Once it has settled, not on every advance. A node whose arrays are being
   * recomputed has none under its new key, so refetching mid-run asks for
   * something that does not exist yet, takes a 404 and leaves the tab holding
   * an error instead of the stale plot it is supposed to keep showing. */
  // A cancelled run settles too: the nodes it finished wrote new arrays.
  const settled =
    job.data?.status === "succeeded" ||
    job.data?.status === "failed" ||
    job.data?.status === "cancelled";
  useEffect(() => {
    if (!jobId || !settled) return;
    void queryClient.invalidateQueries({ queryKey: ["spectra"] });
    void queryClient.invalidateQueries({ queryKey: ["results"] });
    void queryClient.invalidateQueries({ queryKey: ["coefficients"] });
    void queryClient.invalidateQueries({ queryKey: ["contributions"] });
    void queryClient.invalidateQueries({ queryKey: ["outliers"] });
    void queryClient.invalidateQueries({ queryKey: ["experiment"] });
    void queryClient.invalidateQueries({ queryKey: ["experiments"] });
  }, [settled, jobId, queryClient]);

  // #417: a run that ends while its user is on another tab says so. Once
  // per job; the pipeline tab already shows the end on its nodes.
  const [notices, setNotices] = useState<Notice[]>([]);
  const noticed = useRef(new Set<string>());
  const activeKind = state.tabs.find((tab) => tab.id === state.activeId)?.kind;
  useEffect(() => {
    const ended = job.data;
    if (!jobId || !settled || !ended || noticed.current.has(jobId)) return;
    noticed.current.add(jobId);
    if (activeKind === "pipeline") return;
    setNotices((current) =>
      [
        ...current,
        {
          jobId,
          before: runsBefore.current,
          status: ended.status,
          nodeId: ended.node_id,
          message: ended.message,
        },
      ].slice(-MOST),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settled, jobId]);

  const saving = useIsMutating({ mutationKey: SAVE_PIPELINE });
  /** #417: the runs listed when the current one was started. */
  const runsBefore = useRef(new Set<string>());
  const startRun = useCallback(async () => {
    // #291: a click can land before the disabled state renders, so the run
    // also waits for any save still in flight before it is posted.
    // ponytail: a 50 ms poll; a save is one PUT, so this resolves within it.
    while (queryClient.isMutating({ mutationKey: SAVE_PIPELINE }) > 0) {
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    runsBefore.current = new Set(
      (queryClient.getQueryData<ExperimentRow[]>(["experiments"]) ?? []).map((row) => row.experiment_id),
    );
    const started = await run.mutateAsync();
    setJobId(started.job_id);
    setStartedAt(Date.now());
  }, [run, queryClient]);

  /** Run an action, and put the server's refusal on screen if it refuses. */
  const attempt = useCallback(async (action: () => Promise<void>) => {
    setActionError(null);
    try {
      await action();
    } catch (error) {
      setActionError(error instanceof Error ? error.message : "The request failed.");
    }
  }, []);

  /** A run the analysis tab asks for after an exclusion (#279), tracked in
   * the status bar like any other. */
  const rerun = useCallback(() => void attempt(startRun), [attempt, startRun]);

  // #416: the shell's shortcuts. Read through a ref so one listener, bound
  // once, always acts on this render's state.
  const [showShortcuts, setShowShortcuts] = useState(false);
  const keys = useRef<(event: KeyboardEvent) => void>(() => {});
  keys.current = (event) => {
    if (event.defaultPrevented || typing(event)) return;
    const running = job.data?.status === "running" || job.data?.status === "queued";
    const order = state.tabs.map((tab) => tab.id);
    const at = order.indexOf(state.activeId ?? "");
    const act = (action: () => void) => {
      event.preventDefault();
      action();
    };
    if (event.key === "?") return act(() => setShowShortcuts((shown) => !shown));
    if (event.key === "Escape" && running && jobId) return act(() => cancel.mutate(jobId));
    if (mod(event) && event.key === "Enter") {
      if (saving > 0 || nothingToRun !== null || running) return;
      return act(() => {
        setDismissedFailure(false);
        void attempt(startRun);
      });
    }
    const key = event.key.toLowerCase();
    if ((mod(event) || event.altKey) && key === "w" && state.activeId)
      return act(() => dispatch({ type: "close", id: state.activeId! }));
    if (mod(event) && (event.key === "PageDown" || event.key === "PageUp") && order.length) {
      const step = event.key === "PageDown" ? 1 : -1;
      return act(() =>
        dispatch({ type: "activate", id: order[(at + step + order.length) % order.length] }),
      );
    }
    if (mod(event) && key === "b") return act(() => setSidebarCollapsed(!sidebarCollapsed));
    if (mod(event) && key === "i") return act(() => setInspectorCollapsed(!inspectorCollapsed));
  };
  useEffect(() => {
    const listener = (event: KeyboardEvent) => keys.current(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  const open = useCallback(
    (tab: Omit<Tab, "transient">, transient: boolean) =>
      dispatch({ type: "open", tab, transient }),
    [],
  );

  const openImport = useCallback(
    () => open({ id: "import", kind: "import", title: "Import" }, false),
    [open],
  );
  const imported = useCallback(
    (versionId: string, name: string) => {
      dispatch({ type: "close", id: "import" });
      dispatch({ type: "open", tab: { id: versionId, kind: "dataset", title: name }, transient: false });
    },
    [],
  );

  const openNode = useCallback(
    (id: string, label: string) => {
      const node = pipeline.data?.nodes.find((candidate) => candidate.id === id);
      open(
        { id, kind: node?.type === "estimator" ? "results" : "spectra", title: label },
        false,
      );
    },
    [open, pipeline.data],
  );

  const openCompare = useCallback(
    // Pinned rather than transient: a comparison took two deliberate picks, so
    // replacing it with the next preview would throw away what was just built.
    (left: string, right: string) =>
      open({ id: `${left}|${right}`, kind: "compare", title: `${left} vs ${right}` }, false),
    [open],
  );

  const openLineage = useCallback(
    // The node comparison's rule, for runs: two deliberate picks, so pinned.
    (left: string, right: string) =>
      open({ id: `${left}|${right}`, kind: "lineage", title: "Two runs compared" }, false),
    [open],
  );

  /** Applying a parameter writes it through and runs it.
   *
   * It used to take two presses: Apply marked the node stale and a banner
   * offered a re-run, which is one press more than an edit is worth and read
   * as an application refusing its own form. Only the edited node and what is
   * below it are recomputed - everything else is still in the store under an
   * unchanged key - so the second press was buying a saving nobody asked for.
   *
   * Which field the step lands in follows the node: preprocessing carries
   * `step`, estimators and splits carry `spec`. The run is started from the
   * saved pipeline rather than the sent one, because #157 was exactly the gap
   * between what was on screen and what was on disk. */
  const applyEdit = useCallback(
    async (nodeId: string, step: Record<string, unknown>) => {
      if (!pipeline.data) return;
      const nodes = pipeline.data.nodes.map((node) =>
        node.id === nodeId
          ? { ...node, [node.step ? "step" : "spec"]: step as { kind: string } }
          : node,
      );
      await attempt(async () => {
        await save.mutateAsync(nodes);
        await startRun();
      });
    },
    [pipeline.data, save, startRun, attempt],
  );

  // #430: a node's tab is titled by the node as it is now, not as it was when
  // the tab opened, so an Apply renames the tab, the header and the inspector
  // - and the name Save model offers.
  const labels = nodeLabels(pipeline.data?.nodes, datasets.data);
  const tabs = state.tabs.map((tab) =>
    (tab.kind === "results" || tab.kind === "spectra") && labels.has(tab.id)
      ? { ...tab, title: labels.get(tab.id)! }
      : tab,
  );
  const activeTab = tabs.find((tab) => tab.id === state.activeId);
  const splitTab = tabs.find((tab) => tab.id === state.splitId);
  const samples = datasets.data?.[0]?.versions.at(-1);
  const noDatasets = datasets.isSuccess && datasets.data.length === 0;
  /** What a PLS node can model: the columns of the version the recipe runs on. */
  const source = sourceVersionOf(pipeline.data, datasets.data);
  const targets = Object.keys(source?.targets ?? {});
  const classColumns = classColumnsOf(source?.metadata_columns, source?.column_roles);
  /** The version the recipe runs on, opened where its columns' roles are set (#372). */
  const sourceEntry = datasets.data?.find((entry) =>
    entry.versions.some((v) => v.version_id === source?.version_id),
  );
  const openSource =
    source && sourceEntry
      ? () => open({ id: source.version_id, kind: "dataset", title: sourceEntry.dataset.name }, false)
      : undefined;

  /** The active estimator node's headline numbers, from its own result. The
   * full results table is #48; this is what fits in 292px. */
  const activeNode = pipeline.data?.nodes.find((candidate) => candidate.id === activeTab?.id);
  const activeResult = useResults(activeNode?.type === "estimator" ? activeNode.id : undefined);

  return (
    <ThemeName.Provider value={theme}>
    <div className={`app ${theme}`} style={{ position: "relative" }}>
      <div className="tbar">
        <div className="tb-l">
          <FlaskIcon />
          <ProjectMenu project={project} fallback={projects.isError ? "No project" : "Loading…"} />
          <span className="crumb mono">{project?.directory ?? ""}</span>
        </div>
        <div className="tb-r">
          {samples ? (
            <span className="pill mono">
              {samples.n_samples} × {samples.n_variables}
            </span>
          ) : null}
          <button
            className="btn"
            onClick={() => open({ id: "pipeline", kind: "pipeline", title: "Pipeline" }, false)}
          >
            Pipeline
          </button>
          <button className="btn" onClick={openImport}>
            Import…
          </button>
          <button
            className="btn"
            aria-label={theme === "t-light" ? "Switch to dark theme" : "Switch to light theme"}
            title={theme === "t-light" ? "Switch to dark theme" : "Switch to light theme"}
            onClick={() => setTheme(theme === "t-light" ? "t-dark" : "t-light")}
          >
            {theme === "t-light" ? <MoonIcon /> : <SunIcon />}
          </button>
          <button className="btn" onClick={() => setSidebarCollapsed(!sidebarCollapsed)}>
            Outline
          </button>
          <button className="btn" onClick={() => setInspectorCollapsed(!inspectorCollapsed)}>
            Inspector
          </button>
          <button
            className="btn btn-p"
            // #291: not while a save is in flight, or the run executes the
            // recipe before the save and reports "Done" over a stale canvas.
            // #432: nor when there is nothing to run, and the tooltip says why.
            disabled={saving > 0 || nothingToRun !== null}
            title={nothingToRun ?? undefined}
            onClick={() => {
              setDismissedFailure(false);
              void attempt(startRun);
            }}
          >
            Run pipeline
          </button>
        </div>
      </div>

      <div className="body">
        <div style={{ display: "flex", width: sidebarCollapsed ? undefined : sidebar.width }}>
          <div style={{ flex: 1, display: "flex", minWidth: 0 }}>
            <Sidebar
              projectId={project?.project_id}
              activeId={state.activeId}
              collapsed={sidebarCollapsed}
              onOpen={open}
            />
          </div>
        </div>
        {sidebarCollapsed ? null : (
          <div className="grip" onPointerDown={sidebar.onPointerDown} role="separator" aria-label="Resize outline" />
        )}

        <main className="doc">
          <TabStrip
            tabs={tabs}
            activeId={state.activeId}
            splitId={state.splitId}
            progress={
              job.data && (job.data.status === "running" || job.data.status === "queued")
                ? { tabId: "pipeline", value: job.data.progress }
                : null
            }
            onActivate={(id) => dispatch({ type: "activate", id })}
            onPin={(id) => dispatch({ type: "pin", id })}
            onClose={(id) => dispatch({ type: "close", id })}
            onMove={(from, to) => dispatch({ type: "move", from, to })}
            onSplit={(id) => dispatch({ type: "split", id })}
          />
          {projects.isError ? (
            // The shell's own load failed. Everything below depends on the
            // project, so there is nothing to show but the reason.
            <CannotLoad error={projects.error} />
          ) : null}

          {actionError ? (
            <div
              role="alert"
              data-testid="action-failed"
              style={{
                margin: 12,
                padding: "10px 12px",
                borderRadius: 3,
                border: "1px solid var(--fail)",
                background: "var(--failSoft)",
                display: "flex",
                alignItems: "center",
                gap: 8,
              }}
            >
              <span style={{ color: "var(--ink)" }}>{actionError}</span>
              <button
                className="tabx"
                aria-label="Dismiss error"
                style={{ marginLeft: "auto" }}
                onClick={() => setActionError(null)}
              >
                ×
              </button>
            </div>
          ) : null}

          {!projects.isError && job.data?.status === "failed" && !dismissedFailure ? (
            <div
              role="alert"
              data-testid="run-failed"
              style={{
                margin: 12,
                padding: "10px 12px",
                borderRadius: 3,
                border: "1px solid var(--fail)",
                background: "var(--failSoft)",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span className="mono" style={{ fontSize: 10, color: "var(--fail)" }}>
                  RUN FAILED
                </span>
                <button
                  className="tabx"
                  aria-label="Dismiss failure"
                  style={{ marginLeft: "auto" }}
                  onClick={() => setDismissedFailure(true)}
                >
                  ×
                </button>
              </div>
              {/* The message the server sent, which names the cause. There is
                  no traceback to show and never should be. */}
              <p style={{ margin: "4px 0 0", color: "var(--ink)" }}>{job.data.message}</p>
            </div>
          ) : null}

          {projects.isError ? null : noDatasets && !activeTab ? (
            <EmptyProject onImport={openImport} onImported={imported} />
          ) : state.splitId ? (
            <div className="split">
              <Pane tab={activeTab} datasets={datasets.data} targets={targets} classColumns={classColumns} onImported={imported} onCloseImport={() => dispatch({ type: "close", id: "import" })} onOpenNode={openNode} onOpenDataset={openSource} onCompare={openCompare} onCompareRuns={openLineage} onRun={rerun} onApplySpec={applyEdit} />
              <Pane tab={splitTab} datasets={datasets.data} targets={targets} classColumns={classColumns} onImported={imported} onCloseImport={() => dispatch({ type: "close", id: "import" })} onOpenNode={openNode} onOpenDataset={openSource} onCompare={openCompare} onCompareRuns={openLineage} onRun={rerun} onApplySpec={applyEdit} />
            </div>
          ) : (
            <Pane tab={activeTab} datasets={datasets.data} targets={targets} classColumns={classColumns} onImported={imported} onCloseImport={() => dispatch({ type: "close", id: "import" })} onOpenNode={openNode} onOpenDataset={openSource} onCompare={openCompare} onCompareRuns={openLineage} onRun={rerun} onApplySpec={applyEdit} />
          )}
        </main>

        {inspectorCollapsed ? null : (
          <div className="grip" onPointerDown={inspector.onPointerDown} role="separator" aria-label="Resize inspector" />
        )}
        <div style={{ display: "flex", width: inspectorCollapsed ? undefined : inspector.width }}>
          <div style={{ flex: 1, display: "flex", minWidth: 0 }}>
            <Inspector
              tab={activeTab}
              project={project}
              datasets={datasets.data}
              pipeline={pipeline.data}
              state={pipelineState.data}
              metrics={activeNode?.type === "estimator" ? nodeMetrics(activeResult.data) : undefined}
              collapsed={inspectorCollapsed}
              onEdit={applyEdit}
            />
          </div>
        </div>
      </div>


      {showShortcuts ? <ShortcutsOverlay onClose={() => setShowShortcuts(false)} /> : null}

      <Notices
        notices={notices}
        onOpen={(id, title) => open({ id, kind: "experiment", title }, false)}
        onDismiss={(id) => setNotices((current) => current.filter((notice) => notice.jobId !== id))}
      />

      <StatusBar
        job={job.data}
        startedAt={startedAt}
        onCancel={() => {
          if (jobId) cancel.mutate(jobId);
        }}
      />
    </div>
    </ThemeName.Provider>
  );
}
