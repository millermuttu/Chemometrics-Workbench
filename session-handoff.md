# Session handoff

Compact state for the next session. **Overwrite this file at the end of every session** — it is a snapshot, not a log. Read it first, then `feature_list.json`, `git log` on `dev`, and the open issues.

**Updated:** 2026-12-06 (after #481 and #483, on dev since v1.4.0; #485 in PR #486)

---

## Where things stand

**`v1.4.0` is released** (2026-12-06):
- #474 merged dev into main after its e2e matrix (run 47622977936) passed on all three platforms.
- The annotated tag was pushed, and the Release workflow (run 47624257551) published https://github.com/millermuttu/Chemometrics-Workbench/releases/tag/v1.4.0 with the Linux (74.0 MB), macOS (48.1 MB) and Windows (63.8 MB) packages.
- #480 closed the phase: CLAUDE.md, the README, and the evidence in `feature_list.json`. Its exit run is `docs/phase-8/exit-run.md`, walked by `frontend/e2e/exit-run.spec.ts`.

Getting the matrix green on #474 took three fixes:
- **#475:** a project switch now disposes the cached SQLite engines. Before, the old `project.db` stayed open, so on Windows its folder could not be moved or deleted.
- **#477 (PRs #478 and #479):** three e2e races, in the keyboard-only accessibility test, a walkthrough run count, and `docs-helpers.ts` `branch()` reading a null box.

Every `feature_list.json` entry is `passing` except #339, signed packages, which stays `blocked` on an Apple Developer ID and a Windows signing certificate.

**Since v1.4.0, on `dev` only: #481 (PR #482, merged 2026-12-06)**, taken up ad hoc on the Phase 8 list by the maintainer's choice, not as a new phase. Its entry is `prune-runs` in `feature_list.json`, `passing`.
- After every run, however it ended, unnamed finished runs beyond `Project.keep_runs` (default 20) are deleted with the results nothing else reads. Named runs, runs a saved model came from, and unfinished runs are never deleted and do not count.
- `keep_runs` is set by `PATCH /projects/{id}` and edited in the outline under the runs ("Keep latest N unnamed runs", `KeepRuns` in `Sidebar.tsx`). A lower value applies at the next run.
- `Experiment.number` is assigned once by `project.write_experiment`, so the outline's "Run N" no longer shifts when older runs go. Runs recorded before it fall back to their position.
- `DELETE /experiments/{id}` now refuses (409 `run_in_use`, naming the model) a run a saved model came from. Before, it left the model pointing at a missing run.
- `executor.delete_runs` is the one delete path for runs; the endpoint and `prune_runs` both use it.
- The keep-runs field has no e2e test. Its API is tested.
- This is unreleased: the next dev-into-main merge carries it, and the e2e matrix runs only then.

**#483 (PR #484, merged 2026-12-06), also ad hoc:** Dataset view stages role changes; "Create version (N role changes)" writes one version with all of them, Discard drops them. Frontend only (`stageRole` in `DatasetView.tsx`); the roles endpoint already took several. Entry `batch-roles`, `passing`.

**#485 (PR #486, open, awaiting CI and the maintainer's merge):** an autouse fixture in `tests/conftest.py` gives every test its own `CHEMOMETRICS_CONFIG_HOME`. Before it, tests registered their temporary projects in the real `~/.config/chemometrics-workbench/projects.json` (15,377 entries on the maintainer's machine, cleaned by hand to the two real projects on 2026-12-06). Entry `test-config-home`, `passing` on its branch.

**No next phase is opened.** `PROPOSAL.md` §16 holds the roadmap. Opening a phase is the maintainer's call.

## What Phase 8 left behind, worth knowing

- **Tabs.** A tab is now a `role="presentation"` frame around a `role="tab"` span. The close × is `.tabx`, `aria-hidden`, so e2e should reach it through `.tab .tabx`, not `getByRole("tab").getByRole("button")`. A transient tab's `tr` class is on `.tab`.
- **The tab restore merges** stored tabs with any opened while loading. A `reset` happens only when one project key gives way to another (`Shell.tsx`, the `shownKey` ref).
- **e2e hygiene.** A spec that changes the seeded project's pipeline or layout puts it back in a `finally`. The `--repeat-each 3` run of `pipeline.spec.ts` passes.
- **`spectralAxis(theme, axis)`** in `plot/theme.ts` is the one way to draw a spectral x axis. It reverses a wavenumber axis.
- **Every e2e server shares one config home**, so the project menu lists many test projects. A docs screenshot of that menu was dropped for this reason.
- `@axe-core/playwright` is a dev dependency. If `pnpm add` fails with ERR_PNPM_UNEXPECTED_STORE, pass `--store-dir` with the existing store's path.

## Development data

All Phase 5 data comes from open, licensed internet sources (decision 0006). It is downloaded into
`dataset/` at the root, which is **gitignored**, so it is only on this machine. Re-download it from the
DOIs listed in `docs/decisions/0006-phase-5-data-sources.md`. The multi-class set is the Quadram fresh-meat
FTIR CSV (3 classes, CC0). Tests that need a file in CI get a small copy in `tests/fixtures/` with its licence.

## How a new estimator lands

Spec in `docs/algorithms/`, reference values, kernel, `parity.check`, `COVERAGE` row; then the Spec
class in `EstimatorSpec`, `has_kernel` and the `_estimator` branch in `executor.py`, the payload in
`api.py`, artifact/export/report (they branch on `result.task`), and on screen `catalogue.ts`,
`nodeLabel`, `parameterLine`, `AnalysisResults.tsx`. `docs/adding-a-step.md` is the checklist.

## Operational notes

**The docs site is live**, deployed by the `pages` job on every push to `main`. Locally: run the
screenshot spec, then `uv run mkdocs build --strict`.

**#250, fixed in #251.** A red `e2e (macos-latest)` on a bookkeeping PR was a real bug: the inspector
reset its form on every pipeline refetch, so the refetch after an Apply put the old value back over
a newly typed one. The form now resets on node id and kind only, and `inspector.spec.ts` holds the
app's refetch back with `page.route` so the race runs every time.

**#351, fixed in #359**: the same `ERR_NO_BUFFER_SPACE` on one `GET /api/projects` showed "server
is not answering". `api/client.ts` `send` now retries a GET twice on a network failure.

**#255, explained and fixed in #262.** The Windows trace showed `net::ERR_NO_BUFFER_SPACE` on the
bundle's CSS: the page rendered unstyled and the canvas div had no size. #221's red had the same
signature. `frontend/index.html` now reloads once on a LINK or SCRIPT load error (sessionStorage
guard). **A Windows-only red that finds an element "hidden" is this; look for the console error first.**
Public job annotations answer without auth: `curl -s https://api.github.com/repos/millermuttu/Chemometrics-Workbench/check-runs/<job id>/annotations`.

**#260's macOS red** was the docs-examples `branch()` reading a port before the canvas's second fit
after a remount; it now waits for the port to stop moving.

**The worked examples are tested three ways** (and since #288 there are three of them, plus two how-tos). `tests/test_examples.py` recomputes every number
`docs/examples/*.md` quotes, over HTTP on `docs/examples/tecator.csv`, and asserts the page prints
it; `frontend/e2e/docs-examples.spec.ts` walks both pages through the screens on a fifth Playwright
server (8769, `examples`) and takes their screenshots; the CSV is asserted byte-equal to
`tecator_csv()` and ships with the Tecator permission note, which its terms require. A kernel change
that moves a quoted number fails the suite until the page is updated.

**#258, fixed in #260.** The canvas refits when the node count changes (not on refetch or drag,
so a user's pan survives), React Flow's `Controls` give a fit-view button, and the add-step menu
opens away from the nearer window edge. `docs-examples.spec.ts` no longer reloads or drops upward.

**Merging:** on 2026-12-06 the maintainer approved the v1.4.0 release (dev into main, and the tag); done. No standing approval carries into a new session.

**CI polling:** the unauthenticated `api.github.com` is rate-limited (60 requests an hour) and a
30-second poll exhausts it; read check runs through `mcp__github__pull_request_read` instead.

**#247, `ui-export-buttons`, is done.** `download()` in `api/client.ts` fetches with the token and
saves through a blob URL; `screens/DownloadButton.tsx` shows the server's refusal beside the button.
`e2e/downloads.spec.ts` covers it. The `.cwmodel` download (optional) was not built.

**Releasing.** `git tag -a vX.Y.Z -m "notes"` then push the tag: release.yml builds through the
reusable package.yml, refuses a lightweight tag, and publishes with the annotation, a size table and
a link to docs/how-to-open.md. A hyphenated tag is a pre-release. `v0.9.0-rc1` is the proof and is
public; delete it or keep it as history.

**Packaging.** `uv run pyinstaller packaging/workbench.spec --noconfirm` after `pnpm build` gives
`dist/ChemometricsWorkbench/`; `uv run python -m tests.smoke_package dist/ChemometricsWorkbench`
drives it. The reusable `package.yml` does both on three platforms and uploads the archives. `.gitignore`
ignores `*.spec`, so the spec is un-ignored by name. Download / unpacked: macOS 48 / 95 MB, Windows 62 / 146 MB, Linux 68 / 174 MB.

**The launcher is `python -m chemometrics_workbench`** (`src/chemometrics_workbench/__main__.py`),
and it is the entry script PyInstaller should take. It serves on an ephemeral port and, once the
socket is listening, hands the token URL to `webbrowser.open` **on a daemon thread**: called on the
event loop, a browser that blocks holds the loop that has to answer it, and the first version of the
test deadlocked exactly that way. `python -m chemometrics_workbench.server` stays serve-only, because
Playwright's `seed_e2e --serve`, the exit runs and the dev loop all start it and none should open a
browser. `./run.sh` now execs the launcher. In a frozen application the bundle resolves to
`sys._MEIPASS/frontend/dist`, so the PyInstaller spec has to put the built bundle at that relative
path.

**The auto mode permission check failed for a stretch on 2026-09-28**: every Bash and GitHub write
answered "the classifier gave no verdict". It was transient, and leaving auto mode got past it. If
it happens again, stop retrying (repeated failures end the turn) and say so.

**An unexplained Windows e2e failure.** #221's last run went red on `e2e (windows-latest)` only, on a
markdown-only change. Nobody has read that job's log. If a Windows e2e check goes red again, read the
log first and open an issue for the cause rather than re-running:
https://github.com/millermuttu/Chemometrics-Workbench/actions/runs/35343976638/job/105596198698

**`./run.sh` is the way in.** It syncs, installs with **pnpm** — this project has no
`package-lock.json` and `npm ci` refuses it — builds the bundle if there is not one, and launches,
opening the browser and printing `http://127.0.0.1:<port>/?token=<token>`. `--build` forces the
rebuild a changed `frontend/src` needs.

**Scripts worth knowing.** `uv run python -m tests.exit_run`, `tests.exit_run_phase3` and `tests.exit_run_phase5` each drive
the served application end to end and rewrite their phase's `docs/phase-N/exit-run.md`.
`uv run python -m tests.memory_probe 6000 1200` prints the peak resident memory of a ten-fold branch,
which is the number #176 is judged by.


## Next action

1. Merge PR #486 once CI is green, if the maintainer approves, and delete `fix/485_test-config-home`.
2. When the maintainer opens Phase 9: archive `feature_list.json` into `docs/phase-8/`, write the new list from its issues and decisions, update CLAUDE.md, add the phase to `PROPOSAL.md` §16, and republish the proposal artifact.
