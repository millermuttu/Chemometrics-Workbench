import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { api, send } from "@/api/client";
import { useImportDataset } from "@/api/queries";

interface Example {
  name: string;
  title: string;
  file: string;
  description: string;
  licence: string;
}

/** First run: a project with nothing in it, and one obvious next action -
 * or, for someone without a file of their own, an example (#418). An
 * example is imported through `POST /import` like any file, so it becomes an
 * ordinary versioned dataset. */
export function EmptyProject({
  onImport,
  onImported,
}: {
  onImport: () => void;
  onImported?: (versionId: string, name: string) => void;
}) {
  const examples = useQuery({ queryKey: ["examples"], queryFn: () => api<Example[]>("/examples") });
  const commit = useImportDataset();
  const [opening, setOpening] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const open = async (example: Example) => {
    setOpening(example.name);
    setError(null);
    try {
      const response = await send(`/examples/${example.name}/data`);
      if (!response.ok) throw new Error(`The example could not be read (${response.status}).`);
      const file = new File([await response.blob()], example.file, { type: "text/csv" });
      const entry = await commit.mutateAsync({ file, corrections: {} });
      onImported?.(entry.versions.at(-1)!.version_id, entry.dataset.name);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "The example could not be opened.");
    } finally {
      setOpening(null);
    }
  };

  return (
    <div className="pane">
      <div style={{ padding: 40, maxWidth: 520, margin: "0 auto", textAlign: "center" }}>
        <h2 style={{ margin: "0 0 6px", fontSize: 14, fontWeight: 600 }}>This project is empty</h2>
        <p style={{ margin: "0 0 16px", color: "var(--ink3)", lineHeight: 1.5 }}>
          Import spectra to begin. CSV, TXT, XLSX and JCAMP-DX are read here; the file stays on this
          machine and nothing is committed until you have seen what the reader found.
        </p>
        <button className="btn btn-p" style={{ margin: "0 auto" }} onClick={onImport}>
          Import data
        </button>

        {examples.data?.length ? (
          <section aria-labelledby="examples-title" style={{ marginTop: 28, textAlign: "left" }}>
            <h3 id="examples-title" style={{ margin: "0 0 8px", fontSize: 12.5, fontWeight: 600 }}>
              Or open an example
            </h3>
            {examples.data.map((example) => (
              <div
                key={example.name}
                style={{ display: "flex", gap: 12, alignItems: "flex-start", padding: "8px 0" }}
              >
                <button
                  className="btn"
                  style={{ flex: "none", width: 180 }}
                  disabled={opening !== null}
                  onClick={() => void open(example)}
                >
                  {opening === example.name ? "Opening…" : `Open ${example.title}`}
                </button>
                <div style={{ fontSize: 11.5, lineHeight: 1.45 }}>
                  <div>{example.description}</div>
                  <div style={{ color: "var(--ink3)" }}>{example.licence}</div>
                </div>
              </div>
            ))}
            {error ? (
              <p role="alert" style={{ color: "var(--fail)", fontSize: 11.5 }}>
                {error}
              </p>
            ) : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}
