/** The keyboard shortcuts (#416): one list, read by the handlers' overlay. */

/** Ctrl on Linux and Windows, Cmd on a Mac. */
export const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);
const MOD = isMac ? "⌘" : "Ctrl";

export const SHORTCUTS: [keys: string, what: string][] = [
  [`${MOD}+Enter`, "Run the pipeline"],
  ["Esc", "Cancel the running job"],
  [`${MOD}+W or Alt+W`, "Close the tab"],
  [`${MOD}+PageDown / PageUp`, "Next / previous tab"],
  ["Tab, then Enter", "Move between canvas nodes, and open one"],
  ["A", "Add a step after the focused canvas node"],
  ["Delete or Backspace", "Remove the focused canvas node (asks first)"],
  ["F", "Fit the canvas"],
  [`${MOD}+B`, "Show or hide the outline"],
  [`${MOD}+I`, "Show or hide the inspector"],
  ["?", "This list"],
];

/** True when the key belongs to whatever has focus: a field being typed in,
 * or a dialog, takes its own keys and no shortcut fires. */
export function typing(event: KeyboardEvent): boolean {
  const target = event.target as HTMLElement | null;
  if (!target) return false;
  if (target.isContentEditable) return true;
  if (target.closest("[role=dialog], [role=alertdialog]")) return true;
  const tag = target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag !== "INPUT") return false;
  const type = (target as HTMLInputElement).type;
  return !["checkbox", "radio", "button", "submit", "range"].includes(type);
}

/** Ctrl, or Cmd on a Mac. */
export const mod = (event: KeyboardEvent) => (isMac ? event.metaKey : event.ctrlKey);

export function ShortcutsOverlay({ onClose }: { onClose: () => void }) {
  return (
    <div className="overlay" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="shortcuts-title"
        className="dialog"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === "Escape" || event.key === "?") onClose();
        }}
      >
        <h2 id="shortcuts-title">Keyboard shortcuts</h2>
        <table className="mono" style={{ fontSize: 11.5, borderCollapse: "collapse", width: "100%" }}>
          <tbody>
            {SHORTCUTS.map(([keys, what]) => (
              <tr key={keys}>
                <td style={{ padding: "3px 12px 3px 0", whiteSpace: "nowrap" }}>
                  <kbd>{keys}</kbd>
                </td>
                <td style={{ padding: "3px 0" }}>{what}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p style={{ fontSize: 11 }}>None of them fires while you are typing in a field.</p>
        <div className="dialog-actions">
          {/* Focused on open, so Esc and Enter reach the dialog. */}
          <button className="btn" autoFocus onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
