import { useState } from "react";

import {
  useFolder,
  useRecentProjects,
  useSwitchProject,
  type Project,
} from "@/api/queries";

/** The project name at the top left, as a menu (#415): the recent projects,
 * "New project…" and "Open folder…". A browser cannot hand the server a
 * native folder picker's choice, so both ask through an in-app folder
 * browser, or a path typed in full. */
export function ProjectMenu({ project, fallback }: { project: Project | undefined; fallback: string }) {
  const [open, setOpen] = useState(false);
  const [asking, setAsking] = useState<"new" | "open" | null>(null);
  const recent = useRecentProjects(open);
  const change = useSwitchProject();

  const switchTo = (directory: string) => {
    setOpen(false);
    change.mutate({ mode: "open", path: directory });
  };

  return (
    <div style={{ position: "relative" }}>
      <button
        className="proj proj-btn"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Project: ${project?.name ?? fallback}`}
        onClick={() => setOpen(!open)}
      >
        {project?.name ?? fallback} <span aria-hidden="true">▾</span>
      </button>
      {open ? (
        <div className="omenu pmenu" role="menu">
          {recent.data
            ?.filter((entry) => !entry.current)
            .map((entry) => (
              <button
                key={entry.directory}
                role="menuitem"
                disabled={!entry.exists}
                title={entry.exists ? entry.directory : `${entry.directory} is not there any more`}
                onClick={() => switchTo(entry.directory)}
              >
                <span>{entry.name}</span>
                <span className="sdim mono">{entry.exists ? entry.directory : "missing"}</span>
              </button>
            ))}
          <button role="menuitem" onClick={() => (setOpen(false), setAsking("new"))}>
            New project…
          </button>
          <button role="menuitem" onClick={() => (setOpen(false), setAsking("open"))}>
            Open folder…
          </button>
        </div>
      ) : null}
      {change.isError && !asking ? (
        <span role="alert" className="mono" style={{ color: "var(--fail)", fontSize: 11, marginLeft: 8 }}>
          {change.error.message}
        </span>
      ) : null}
      {asking ? (
        <FolderDialog
          mode={asking}
          start={project?.directory}
          busy={change.isPending}
          error={change.isError ? change.error.message : null}
          onCancel={() => {
            setAsking(null);
            change.reset();
          }}
          onChoose={(path, name) =>
            change.mutate({ mode: asking, path, name }, { onSuccess: () => setAsking(null) })
          }
        />
      ) : null}
    </div>
  );
}

function parentOf(path: string | undefined): string | undefined {
  if (!path) return undefined;
  const cut = path.replace(/[\\/]+$/, "").replace(/[\\/][^\\/]*$/, "");
  return cut || undefined;
}

function FolderDialog({
  mode,
  start,
  busy,
  error,
  onCancel,
  onChoose,
}: {
  mode: "new" | "open";
  start: string | undefined;
  busy: boolean;
  error: string | null;
  onCancel: () => void;
  onChoose: (path: string, name?: string) => void;
}) {
  // Browsing starts beside the open project, where the next one usually goes.
  const [at, setAt] = useState<string | undefined>(parentOf(start));
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const folder = useFolder(at);
  const listing = folder.data;
  const chosen = path.trim();
  const leaf = chosen.replace(/[\\/]+$/, "").split(/[\\/]/).at(-1) ?? "";

  return (
    <div className="overlay" onClick={onCancel}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="folder-dialog-title"
        className="dialog"
        style={{ width: 460 }}
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Escape") onCancel();
        }}
      >
        <h2 id="folder-dialog-title">{mode === "new" ? "New project" : "Open a project"}</h2>
        <p>
          {mode === "new"
            ? "Choose an empty folder, or type the path of one to create."
            : "Choose the folder a project was created in."}
        </p>
        <div className="fbrowse" aria-label="Folders">
          <div className="fpath mono">{listing?.path ?? "…"}</div>
          {listing?.parent ? (
            <button onClick={() => setAt(listing.parent!)} aria-label="Up one folder">
              ..
            </button>
          ) : null}
          {listing?.dirs.map((dir) => (
            <button
              key={dir.path}
              onClick={() => setPath(dir.path)}
              onDoubleClick={() => setAt(dir.path)}
              className={path === dir.path ? "sel" : undefined}
            >
              <span>{dir.name}</span>
              {dir.is_project ? <span className="pill mono">project</span> : null}
            </button>
          ))}
          {folder.isError ? <div role="alert">{folder.error.message}</div> : null}
        </div>
        <label className="ilabel" htmlFor="folder-path">
          Folder
        </label>
        <input
          id="folder-path"
          className="mono"
          value={path}
          placeholder={listing ? `${listing.path}/…` : ""}
          onChange={(event) => setPath(event.target.value)}
          style={{ width: "100%", marginBottom: 8 }}
        />
        {mode === "new" ? (
          <>
            <label className="ilabel" htmlFor="project-name">
              Name
            </label>
            <input
              id="project-name"
              value={name}
              placeholder={leaf}
              onChange={(event) => setName(event.target.value)}
              style={{ width: "100%", marginBottom: 8 }}
            />
          </>
        ) : null}
        {error ? (
          <p role="alert" className="dialog-error">
            {error}
          </p>
        ) : null}
        <div className="dialog-actions">
          <button className="btn" onClick={onCancel}>
            Cancel
          </button>
          <button
            className="btn btn-p"
            disabled={busy || !chosen || (mode === "new" && !(name || leaf))}
            onClick={() => onChoose(chosen, mode === "new" ? name.trim() || leaf : undefined)}
          >
            {mode === "new" ? "Create" : "Open"}
          </button>
        </div>
      </div>
    </div>
  );
}
