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
        <ConfirmDialog
          title={`Delete ${what}?`}
          body={`${consequence} This cannot be undone.`}
          action={busy ? "Deleting…" : "Delete"}
          busy={busy}
          error={error}
          onCancel={close}
          onConfirm={() => void confirm()}
        />
      ) : null}
    </>
  );
}

/** The in-app confirmation itself (#414), for a caller that opens it from
 * its own control - a canvas node's × (#438). Cancel has the focus, so
 * Enter does not destroy anything by accident. */
export function ConfirmDialog({
  title,
  body,
  action,
  busy = false,
  error = null,
  onCancel,
  onConfirm,
}: {
  title: string;
  body: string;
  action: string;
  busy?: boolean;
  error?: string | null;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return (
    <div className="overlay" onClick={onCancel}>
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        className="dialog"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Escape") onCancel();
        }}
      >
        <h2 id="confirm-title">{title}</h2>
        <p>{body}</p>
        {error ? (
          <p role="alert" className="dialog-error">
            {error}
          </p>
        ) : null}
        <div className="dialog-actions">
          <button className="btn" onClick={onCancel} autoFocus>
            Cancel
          </button>
          <button className="btn danger" onClick={onConfirm} disabled={busy}>
            {action}
          </button>
        </div>
      </div>
    </div>
  );
}
