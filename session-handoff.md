# Session handoff

Compact state for the next session. **Overwrite this file at the end of every session** — it is a snapshot, not a log. Read it first, then `feature_list.json`, `git log` on `dev`, and the open issues.

**Updated:** 2026-12-06 (Phase 8 complete on `dev`; release not yet done)

---

## Where things stand

**Every Phase 8 feature is merged into `dev` and `passing`** in `feature_list.json`, except:
- `phase-8-exit-run` (#424) is `in_progress`. Its walk and record are merged (#473): `docs/phase-8/exit-run.md`, recorded by `frontend/e2e/exit-run.spec.ts` in the `exit` Playwright project (port 8773). Version 1.4.0 is in `pyproject.toml`. Only the release half remains.
- `signed-packages` (#339) stays `blocked` on an Apple Developer ID and a Windows signing certificate.

Merged this session, in order:
- #421, accessibility: axe in e2e, `--ink3` contrast, the tab list, canvas keys Enter and A.
- #422, design brief §11 settled: decision 0008.
- #468, wavenumber axes drawn high to low. This was a new issue raised by #422's answer.
- #451, the seeded e2e flake. Its root cause: #413's tab restore wiped a tab opened before the project loaded.
- #423, how-tos for projects, deleting and shortcuts.
- #424, the exit walk and version 1.4.0.

The full local Playwright suite on the last branch passed 136/136.

**The release half of #424 is not started, and waits on the maintainer's go-ahead.** It is:
1. a pull request from `dev` into `main`, whose CI runs the e2e matrix, which only runs on that PR (#392);
2. once green, the merge;
3. `git tag -a v1.4.0` and push it, which makes release.yml publish the release;
4. then close #424, set `phase-8-exit-run` to `passing` with the release evidence, and close the phase: CLAUDE.md, the README's Phase 8 paragraph, and archiving `feature_list.json` into `docs/phase-8/`.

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

**Merging:** on 2026-12-05 the maintainer said to finish Phase 8's tasks in order, each through a pull request into `dev` merged once green; done through #473. That did not cover the dev-into-main merge or the v1.4.0 tag. No standing approval carries into a new session.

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

1. With the maintainer's go-ahead, release v1.4.0: open the `dev` into `main` pull request, wait for the e2e matrix, merge, push the annotated tag `v1.4.0`, and check the published release.
2. Record the release in `phase-8-exit-run`'s evidence, then close the phase: CLAUDE.md, README and the archived feature list.
