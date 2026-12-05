import { ApiError } from "@/api/client";

/** A 404 from a node's result or spectra: the node has not been run (#431). */
export function notRun(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404;
}

/** A node that has not run yet - the normal state of a new node, so neutral
 * rather than an error. The tab fills in by itself when a run finishes: the
 * shell refetches every result when one does. */
export function NotRun({ title, onRun }: { title: string; onRun?: () => void }) {
  return (
    <div className="pane">
      <div className="empty" data-testid="not-run" style={{ padding: 16, maxWidth: 520 }}>
        <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)", marginBottom: 6 }}>
          {title} has not run yet
        </div>
        <p style={{ margin: "0 0 10px" }}>
          Its results appear here when the pipeline has run. Nothing needs reopening.
        </p>
        {onRun ? (
          // Not "Run pipeline": that is the toolbar's, and this runs the same
          // thing from where the user is looking.
          <button className="btn btn-p" onClick={onRun} aria-label={`Run to compute ${title}`}>
            Run
          </button>
        ) : null}
      </div>
    </div>
  );
}
