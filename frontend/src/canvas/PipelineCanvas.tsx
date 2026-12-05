import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  type Node,
  type NodeChange,
  type ReactFlowInstance,
} from "@xyflow/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ApiError, api } from "@/api/client";
import type { PipelineNode } from "@/api/queries";
import {
  useDatasets,
  usePipeline,
  usePipelineState,
  useProjects,
  useSaveLayout,
  useSavePipeline,
} from "@/api/queries";
import { grouped, stepMenu } from "@/canvas/catalogue";
import { NodeCard } from "@/canvas/NodeCard";
import { StepList, Unavailable } from "@/canvas/StepList";
import {
  add,
  connect,
  connectionRefusal,
  duplicate,
  numberedId,
  remove,
  terminals,
} from "@/canvas/edits";
import {
  draftGraph,
  toEdges,
  toNodes,
  type DraftStep,
  type FlowEdge,
  type FlowNode,
} from "@/canvas/graph";
import { ConfirmDialog } from "@/shell/ConfirmDelete";
import { nodeLabel, nodeLabels } from "@/shell/Sidebar";

import "@xyflow/react/dist/style.css";
import { typing } from "@/shell/shortcuts";

/** The signature screen: the pipeline as a graph.
 *
 * Editable since #51: a branch is dragged from a node's output port, and a
 * node is removed with its children reconnected to its parent. The step list
 * beside it stays - appending a linear chain is what it is good at, and
 * DESIGN_BRIEF.md section 5 wants the *branch* to be the direct-manipulation
 * case.
 *
 * The rules live in `edits.ts` and are enforced **during the drag**: a
 * connection that would make a cycle will not drop, rather than being refused
 * by the server after a save. Nothing here computes a graph rule of its own.
 *
 * Edits are held locally until Save, which is the same whole-list `PUT` the
 * step list uses (#108). Node positions are written separately, on the drop
 * (#162), because a position is not part of the recipe.
 */

const NODE_TYPES = { workbench: NodeCard };

/** Motion is an accent on a running path, never decoration, and never at all
 * for someone who asked the system not to move things. */
function usesMotion(): boolean {
  return !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

/** The saved nodes with the drafts chained onto the end of the graph.
 *
 * Drafts attach to a **terminal node** - one nothing else consumes - because
 * that is the only end a list can be appended to. A freshly imported project
 * has exactly one, its source, which is the shape the step list exists for. A
 * pipeline with several branches has several ends, and this takes the first;
 * choosing which branch to extend needs somewhere to say so, and that is #51's
 * direct manipulation rather than a guess made here.
 *
 * Ids are derived from the step and the position so that adding a second SNV
 * does not collide with the first. The server refuses duplicates anyway - the
 * point is to not send it something it has to refuse.
 */
export function withDrafts(saved: PipelineNode[], drafts: DraftStep[]): PipelineNode[] {
  if (drafts.length === 0) return saved;
  const consumed = new Set(saved.flatMap((node) => node.inputs));
  const taken = new Set(saved.map((node) => node.id));
  const leaf = saved.find((node) => !consumed.has(node.id)) ?? saved[saved.length - 1];
  // #296: an estimator produces a model, not spectra, so nothing follows it.
  // A step added to a chain ending in one branches from the estimator's input.
  let parent = leaf.type === "estimator" ? leaf.inputs[0] : leaf.id;

  const added = drafts.map((draft) => {
    // `numberedId` rather than a third copy of the same loop: `edits.ts`
    // already mints ids for duplicates and for nodes added from the menu.
    const id = numberedId(taken, draft.kind);
    taken.add(id);

    const node: PipelineNode = { id, type: draft.type, inputs: [parent], ...draft.payload };
    if (draft.type !== "estimator") parent = id;
    return node;
  });
  return [...saved, ...added];
}


export function PipelineCanvas({
  onOpenNode,
  onOpenDataset,
  onCompare,
  targets = [],
  classColumns = [],
}: {
  onOpenNode: (id: string, label: string) => void;
  /** Opens the dataset the pipeline runs on, where a disabled model's
   * missing column can be marked (#372). */
  onOpenDataset?: () => void;
  /** Opens the comparison tab once two terminal estimators are picked (#51). */
  onCompare?: (left: string, right: string) => void;
  /** The dataset's target columns, which decide whether PLS is on the menu
   * and what it models (#182). */
  targets?: string[];
  /** Metadata columns with two or more values, which is what a PLS-DA can
   * classify by (#185). */
  classColumns?: string[];
}) {
  const pipeline = usePipeline();
  const datasets = useDatasets(useProjects().data?.[0]?.project_id).data;
  const state = usePipelineState();
  const save = useSavePipeline();
  const [steps, setSteps] = useState<DraftStep[]>([]);
  const menu = stepMenu(targets, classColumns);
  const [validation, setValidation] = useState<string | null>(null);
  /** The edited graph, or null while it still matches what the server holds. */
  const [edited, setEdited] = useState<PipelineNode[] | null>(null);
  // React Flow asks whether a connection is valid many times during one drag
  // and never reports the drop it refused. The reason for the last refusal is
  // kept here so the end of the drag can say why nothing happened.
  const refusal = useRef<string | null>(null);
  /** The nodes picked for a comparison. Two opens the tab and clears it, so
   * the control is a toggle with a very short memory rather than a mode. */
  const [picked, setPicked] = useState<string[]>([]);
  /** Where the user has dragged nodes since the last fetch, laid over the
   * layout the server sent. Local because a position is not part of the
   * recipe: it is written by its own request and must not wait on Save. */
  const [moved, setMoved] = useState<Record<string, { x: number; y: number }>>({});
  const saveLayout = useSaveLayout();
  // A drag ends with a click on the same node, and a click opens its tab. The
  // drag is recorded here so the click that follows it can be ignored - one
  // gesture should not both move a node and open it.
  const dragged = useRef(false);
  /** Where a connector was dropped on empty canvas, and which node it came
   * from. Non-null while the menu of steps to add is open. */
  const [dropped, setDropped] = useState<
    { parent: string; at: { x: number; y: number }; screen: { x: number; y: number } } | null
  >(null);
  // Captured from onInit rather than useReactFlow(), which would need this
  // component wrapped in a provider it does not currently have.
  const flow = useRef<ReactFlowInstance<FlowNode, FlowEdge> | null>(null);
  /** The node whose × was pressed, waiting on the confirmation (#438). */
  const [removing, setRemoving] = useState<string | null>(null);

  // Memoised because it feeds the graph's useMemo: a fresh [] every render
  // would rebuild the whole graph on every keystroke elsewhere in the tab.
  const nodes = useMemo(
    () => edited ?? pipeline.data?.nodes ?? [],
    [edited, pipeline.data],
  );

  /** Pick a node for comparison; the second pick opens the tab.
   *
   * Two clicks rather than a multi-select because a click on a node body
   * already means "open this", so a selection would need a modifier nobody is
   * told about. The armed node saying so is the affordance instead.
   *
   * Memoised for the same reason `nodes` is: it feeds the graph's useMemo, and
   * a fresh function each render would rebuild the whole graph.
   */
  const pick = useCallback(
    (id: string) => {
      setPicked((current) => {
        if (current.includes(id)) return current.filter((other) => other !== id);
        const next = [...current, id];
        if (next.length < 2) return next;
        onCompare?.(next[0], next[1]);
        return [];
      });
    },
    [onCompare],
  );

  const labels = useMemo(() => nodeLabels(nodes, datasets), [nodes, datasets]);
  const graph = useMemo(() => {
    if (!pipeline.data) return { nodes: [], edges: [] };
    const style = getComputedStyle(document.documentElement);
    const token = (name: string) => style.getPropertyValue(`--${name}`).trim() || "currentColor";
    const committed = {
      nodes: toNodes(
        { ...pipeline.data, nodes },
        state.data,
        (node) => labels.get(node.id) ?? nodeLabel(node, datasets),
        // #438: asked first, in the app, rather than gone on one click.
        (id) => setRemoving(id),
        onCompare && {
          ids: picked,
          terminals: new Set(terminals(nodes).map((node) => node.id)),
          onCompare: pick,
        },
        (id) => edit(() => duplicate(nodes, id)),
      ),
      edges: toEdges(
        { ...pipeline.data, nodes },
        state.data,
        { rule: token("rule"), accent: token("accent") },
        usesMotion(),
      ),
    };
    committed.nodes = committed.nodes.map((node) =>
      moved[node.id] ? { ...node, position: moved[node.id] } : node,
    );
    const lowest = Math.max(...committed.nodes.map((node) => node.position.y), 0);
    const draft = draftGraph(steps, { x: 40, y: lowest + 150 });
    return { nodes: [...committed.nodes, ...draft.nodes], edges: [...committed.edges, ...draft.edges] };
  }, [pipeline.data, state.data, steps, nodes, picked, onCompare, pick, moved, datasets, labels]);

  /** What the canvas holds that the server does not (#438): nodes added and
   * removed since the last save, by label. */
  const saved = pipeline.data?.nodes ?? [];
  const savedIds = new Set(saved.map((node) => node.id));
  const nowIds = new Set(nodes.map((node) => node.id));
  const pending = {
    added: nodes.filter((node) => !savedIds.has(node.id)).map((node) => labels.get(node.id) ?? node.id),
    removed: saved
      .filter((node) => !nowIds.has(node.id))
      .map((node) => nodeLabels(saved, datasets).get(node.id) ?? node.id),
  };

  // The `fitView` prop fits once, on mount, so steps added after it walked off
  // the edge (#258). Refit when a node comes or goes; a refetch or a drag keeps
  // the count and leaves the user's pan and zoom alone. React Flow queues the
  // fit until the new nodes are measured.
  const count = graph.nodes.length;
  useEffect(() => {
    if (count > 0) void flow.current?.fitView();
  }, [count]);

  // #416: F fits the canvas; Delete or Backspace asks to remove the node
  // that has keyboard focus. Focus rather than a click, because a click on a
  // node opens its tab and the canvas with it is gone.
  const keyboard = useRef({
    open: (id: string) => onOpenNode(id, labels.get(id) ?? id),
    add: (id: string, box: DOMRect) => {
      const node = flow.current?.getNode(id);
      if (!node) return;
      setDropped({
        parent: id,
        at: { x: node.position.x + 200, y: node.position.y },
        screen: { x: box.right, y: box.top },
      });
    },
  });
  keyboard.current.open = (id: string) => onOpenNode(id, labels.get(id) ?? id);
  const removable = useRef(new Set<string>());
  removable.current = new Set(nodes.filter((node) => node.type !== "source").map((node) => node.id));
  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (event.defaultPrevented || typing(event) || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === "f" || event.key === "F") {
        event.preventDefault();
        void flow.current?.fitView();
        return;
      }
      const element = (document.activeElement as HTMLElement | null)?.closest<HTMLElement>(
        ".react-flow__node",
      );
      const id = element?.getAttribute("data-id");
      if (!element || !id || id.startsWith("draft-")) return;
      // #421: a focused node opens with Enter, as a click opens it, and A
      // opens the add-step menu after it, as a drag from its port does.
      if (event.key === "Enter") {
        event.preventDefault();
        keyboard.current.open(id);
        return;
      }
      if (event.key === "a" || event.key === "A") {
        event.preventDefault();
        keyboard.current.add(id, element.getBoundingClientRect());
        return;
      }
      if (event.key !== "Delete" && event.key !== "Backspace") return;
      if (!removable.current.has(id)) return;
      event.preventDefault();
      setRemoving(id);
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  /** An edit that a rule refuses says so, rather than throwing into the void. */
  const edit = (apply: () => PipelineNode[]) => {
    try {
      setEdited(apply());
      setValidation(null);
    } catch (error) {
      setValidation(error instanceof Error ? error.message : "That edit is not allowed.");
    }
  };

  return (
    <div className="pane" style={{ flexDirection: "row" }}>
      <div style={{ flex: 1, minWidth: 0, background: "var(--surface)" }} data-testid="pipeline-canvas">
        <ReactFlow
          nodes={graph.nodes}
          edges={graph.edges}
          nodeTypes={NODE_TYPES}
          fitView
          nodesConnectable
          // #416: the canvas's own Delete is the confirmed one above, not
          // React Flow's silent removal.
          deleteKeyCode={null}
          onNodesChange={(changes: NodeChange[]) => {
            // Only positions. React Flow also reports selection, dimensions
            // and removal here, and this canvas derives all three from the
            // pipeline rather than from React Flow's own node state.
            const positions = changes.filter(
              (change): change is Extract<NodeChange, { type: "position" }> =>
                change.type === "position" && change.position !== undefined,
            );
            if (positions.length === 0) return;
            setMoved((current) => {
              const next = { ...current };
              for (const change of positions) next[change.id] = change.position!;
              return next;
            });
          }}
          onNodeDragStop={(_event, node) => {
            dragged.current = true;
            // A draft has no node on the server to hang a position on; it gets
            // one when Save turns it into a real node.
            if (String(node.id).startsWith("draft-")) return;
            // The whole map, because the endpoint replaces rather than merges:
            // sending only what moved this session would drop every position
            // the server already holds for the nodes that did not.
            saveLayout.mutate({
              ...(state.data?.layout ?? {}),
              ...moved,
              [node.id]: node.position,
            });
          }}
          proOptions={{ hideAttribution: true }}
          isValidConnection={(connection) => {
            const { source, target } = connection;
            if (!source || !target) return false;
            // A draft belongs to the step list, which is where it is edited.
            if (source.startsWith("draft-") || target.startsWith("draft-")) {
              refusal.current = "A draft step is edited in the list until it is saved.";
              return false;
            }
            refusal.current = connectionRefusal(nodes, source, target);
            return refusal.current === null;
          }}
          onConnect={({ source, target }) => {
            if (source && target) edit(() => connect(nodes, source, target));
          }}
          onInit={(instance) => {
            flow.current = instance;
          }}
          onConnectEnd={(event, state) => {
            if (refusal.current) setValidation(refusal.current);
            refusal.current = null;
            // A connector dropped on empty canvas is an offer to add a step
            // there. The parent is the node it was dragged from and the
            // position is where it was let go, so neither has to be guessed -
            // which is what `withDrafts` could not do and says so.
            if (state.isValid !== null) return;
            const parent = state.fromNode?.id;
            if (!parent || !flow.current || String(parent).startsWith("draft-")) return;
            const point =
              "clientX" in event
                ? { x: event.clientX, y: event.clientY }
                : { x: event.changedTouches[0].clientX, y: event.changedTouches[0].clientY };
            setDropped({
              parent,
              at: flow.current.screenToFlowPosition(point),
              screen: point,
            });
          }}
          onNodeClick={(_, node: Node) => {
            // A drag ends with a click on the node it moved. Opening its tab
            // there would mean no node could be moved without also being
            // opened, so the drag consumes the click that follows it.
            if (dragged.current) {
              dragged.current = false;
              return;
            }
            // Selecting a node focuses its tab - the mechanism that ties the
            // graph to the pages.
            if (String(node.id).startsWith("draft-")) return;
            onOpenNode(node.id, String((node.data as { label: string }).label));
          }}
        >
          {/* The artboard's ground: a 22px dot grid in --grid. */}
          <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="var(--grid)" />
          <Controls showInteractive={false} className="flow-controls" />
        </ReactFlow>
      </div>

      {dropped ? (
        <div
          role="menu"
          aria-label="Add a step"
          data-testid="add-step-menu"
          // #421: opened from the keyboard or a drag, it takes the focus on
          // its first step it can add, and Esc puts it away.
          ref={(menuElement) => {
            if (menuElement && !menuElement.contains(document.activeElement)) {
              menuElement.querySelector<HTMLButtonElement>("button[role=menuitem]:not(:disabled)")?.focus();
            }
          }}
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              event.stopPropagation();
              setDropped(null);
            }
          }}
          style={{
            position: "fixed",
            // Opens away from the nearer window edge, so a drop low or far
            // right does not put the menu's end out of reach (#258), and a
            // little off the drop point so it does not cover what is there (#438).
            ...(dropped.screen.y > window.innerHeight / 2
              ? { bottom: window.innerHeight - dropped.screen.y + 12, maxHeight: dropped.screen.y - 20 }
              : { top: dropped.screen.y + 12, maxHeight: window.innerHeight - dropped.screen.y - 20 }),
            ...(dropped.screen.x > window.innerWidth / 2
              ? { right: window.innerWidth - dropped.screen.x + 16 }
              : { left: dropped.screen.x + 16 }),
            overflowY: "auto",
            zIndex: 10,
            background: "var(--surface)",
            border: "1px solid var(--rule)",
            borderRadius: 3,
            padding: 4,
            boxShadow: "0 6px 18px rgb(0 0 0 / 0.16)",
            minWidth: 150,
          }}
        >
          <div className="ilabel" style={{ padding: "2px 8px 4px" }}>
            Add after {labels.get(dropped.parent) ?? dropped.parent}
          </div>
          {grouped(menu).map(([group, entries]) => (
            <div key={group} role="group" aria-label={group}>
              <div className="ilabel" style={{ padding: "6px 8px 2px" }}>
                {group}
              </div>
              <Unavailable steps={entries} onOpenDataset={onOpenDataset} />
              {entries.map((step) => (
                <button
                  key={step.kind}
                  role="menuitem"
                  disabled={step.disabled !== undefined}
                  title={step.disabled}
                  // #421: named by its step; why it cannot be added is the
                  // description, not the name.
                  aria-label={step.kind}
                  aria-description={step.disabled}
                  className="srow"
                  style={{ display: "block", width: "100%", textAlign: "left", padding: "3px 8px" }}
                  onClick={() => {
                    // Minted once and used twice: `add` derives the same id from
                    // the same set, and the position has to be filed under it.
                    const id = numberedId(new Set(nodes.map((node) => node.id)), step.kind);
                    edit(() =>
                      add(nodes, dropped.parent, { type: step.type, ...step.payload }, step.kind),
                    );
                    // Placed where the connector was let go. #162's layout write
                    // carries it to the server when the pipeline is saved.
                    setMoved((current) => ({ ...current, [id]: dropped.at }));
                    setDropped(null);
                  }}
                >
                  {step.kind}
                </button>
              ))}
            </div>
          ))}
        </div>
      ) : null}

      {removing ? (
        <ConfirmDialog
          title={`Remove ${labels.get(removing) ?? removing}?`}
          body="Its children reconnect to its parent. Nothing changes on disk until you save, and Discard brings it back."
          action="Remove"
          onCancel={() => setRemoving(null)}
          onConfirm={() => {
            const id = removing;
            setRemoving(null);
            edit(() => remove(nodes, id));
          }}
        />
      ) : null}

      <StepList
        menu={menu}
        pending={pending}
        onDiscard={() => {
          setSteps([]);
          setEdited(null);
          setValidation(null);
          setDropped(null);
        }}
        onOpenDataset={onOpenDataset}
        steps={steps}
        saving={save.isPending}
        edited={edited !== null}
        onSave={async () => {
          if (!pipeline.data) return;
          try {
            await save.mutateAsync(withDrafts(nodes, steps));
            // A node added from the drop menu has a position only here until
            // now: it had no id on the server to file one under (#175).
            if (Object.keys(moved).length > 0) {
              await saveLayout.mutateAsync({ ...(state.data?.layout ?? {}), ...moved });
            }
            // The drafts are nodes now; keeping them would draw each one twice,
            // and the edits are what the server holds.
            setSteps([]);
            setEdited(null);
            setValidation(null);
          } catch (error) {
            setValidation(error instanceof ApiError ? error.message : "Could not save.");
          }
        }}
        onChange={(next) => {
          setSteps(next);
          setValidation(null);
        }}
        onValidate={async () => {
          // What is drawn, drafts and unsaved edits included - validating the
          // stored pipeline reported on a graph nobody was looking at (#175).
          try {
            const result = await api<{ valid: boolean; problems: string[] }>(
              "/pipelines/current/validate",
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ nodes: withDrafts(nodes, steps) }),
              },
            );
            setValidation(
              result.valid ? `valid · ${steps.length} steps` : result.problems.join(" · "),
            );
          } catch (error) {
            setValidation(error instanceof ApiError ? error.message : "Could not validate.");
          }
        }}
        validation={validation}
      />
    </div>
  );
}
