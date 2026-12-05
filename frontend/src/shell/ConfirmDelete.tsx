import { useState } from "react";

import { TrashIcon } from "@/shell/icons";

/** A delete behind a confirmation inside the app (#414).
 *
 * Not `window.confirm`: it stops the page, and the browser automation the
 * tests and the audit use with it. The dialog names the item and what goes
 * with it; a refusal is the server's sentence, shown in place. */
export function ConfirmDelete({
  what,
  consequence,
  onDelete,
  compact = false,
}: {
  /** The item, as the user knows it: "Run 3", "model 'pca 2'". */
  what: string;
  /** What is removed with it, in one sentence. */
  consequence: string;
  onDelete: () => Promise<unknown>;
  /** An icon button for an outline row, rather than a labelled one. */
  compact?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const close = () => {
    setOpen(false);
    setError(null);
  };
  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onDelete();
      setOpen(false);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button
        className={compact ? "sact" : "btn"}
        aria-label={`Delete ${what}`}
        title={`Delete ${what}`}
        onClick={(event) => {
          event.stopPropagation();
          setOpen(true);
        }}
      >
        {compact ? <TrashIcon /> : "Delete"}
      </button>
      {open ? (
        <div className="overlay" onClick={close}>
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="confirm-delete-title"
            className="dialog"
            onClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => {
              if (event.key === "Escape") close();
            }}
          >
            <h2 id="confirm-delete-title">Delete {what}?</h2>
            <p>{consequence} This cannot be undone.</p>
            {error ? (
              <p role="alert" className="dialog-error">
                {error}
              </p>
            ) : null}
            <div className="dialog-actions">
              <button className="btn" onClick={close} autoFocus>
                Cancel
              </button>
              <button className="btn danger" onClick={() => void confirm()} disabled={busy}>
                {busy ? "Deleting…" : "Delete"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
