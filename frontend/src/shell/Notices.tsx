import { useEffect } from "react";

import { useExperiments, type Job } from "@/api/queries";
import { runFigure, runNames } from "@/shell/Sidebar";

/** A run that ended while its user was looking elsewhere (#417). */
export interface Notice {
  jobId: string;
  /** The runs listed before this one started. A job carries its pipeline's
   * id, not its run's, so the run is the one the list gains. */
  before: Set<string>;
  status: Job["status"];
  nodeId: string | null;
  message: string;
}

/** How many stack before the oldest goes. */
export const MOST = 3;
/** How long a finished run's notice stays; a failure stays until dismissed. */
const LINGER_MS = 8_000;

function NoticeCard({
  notice,
  text,
  onOpen,
  onDismiss,
}: {
  notice: Notice;
  text: string;
  onOpen: () => void;
  onDismiss: () => void;
}) {
  const failed = notice.status === "failed";
  useEffect(() => {
    if (failed) return;
    const timer = setTimeout(onDismiss, LINGER_MS);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [failed]);
  return (
    <div className={`notice${failed ? " notice-fail" : ""}`} data-testid="run-notice">
      <button className="notice-body" onClick={onOpen} title="Open the run">
        {text}
      </button>
      <button className="tabx" aria-label="Dismiss" onClick={onDismiss}>
        ×
      </button>
    </div>
  );
}

/** The corner stack. Always mounted, so the live region exists before the
 * first notice is put in it and a screen reader announces it. */
export function Notices({
  notices,
  onOpen,
  onDismiss,
}: {
  notices: Notice[];
  onOpen: (experimentId: string, title: string) => void;
  onDismiss: (jobId: string) => void;
}) {
  const experiments = useExperiments();
  const names = runNames(experiments.data);
  return (
    <div className="notices" aria-live="polite" role="status" aria-label="Run notices">
      {notices.map((notice) => {
        const row = experiments.data?.find((run) => !notice.before.has(run.experiment_id));
        const name = (row && names.get(row.experiment_id)) ?? "The run";
        const text =
          notice.status === "failed"
            ? `${name} failed${notice.nodeId ? ` at node ${notice.nodeId}` : ""}: ${notice.message.replace(/^node '[^']*' \([^)]*\) failed: /, "")}`
            : notice.status === "cancelled"
              ? `${name} cancelled`
              : `${name} finished${row && row.status === "succeeded" ? ` · ${runFigure(row)}` : ""}`;
        return (
          <NoticeCard
            key={notice.jobId}
            notice={notice}
            text={text}
            onOpen={() => {
              if (row) onOpen(row.experiment_id, name);
              onDismiss(notice.jobId);
            }}
            onDismiss={() => onDismiss(notice.jobId)}
          />
        );
      })}
    </div>
  );
}
