# Phase 8 exit run

Recorded 2026-12-06 from `frontend/e2e/exit-run.spec.ts` (#424). The walk runs in the `exit` Playwright project, on a server that starts on an empty project:

    cd frontend && pnpm build && pnpm exec playwright test --project=exit

The criterion (`feature_list.json`, #424) has four parts:

1. From an empty project, a new project is created in a chosen folder through the dropdown. An example dataset is opened, a PLS pipeline is built and run, and the model is exported. Only visible controls and keyboard shortcuts are used, with no API calls and no dead ends.
2. The layout and theme are changed, the page is reloaded, and both are as they were left.
3. A run and a model are deleted through the confirmation, and a dataset version in use is refused, naming what uses it.
4. Every friction point from the usability audit is closed, or deferred with a reason.

Timing the walk was optional (maintainer, 2026-11-02). The step times below come from the walk's own log and are not a measured target.

## Verdict: **Met.**

## Parts 1 to 3: the walk

The spec makes two API calls. Before the walk, it reads which project the server started on. In its `finally`, it switches the server back to that project so later specs find it. The walk itself never calls the API: each step is a click, a typed value or a key.

| Step | What was done, through the screen | Logged (UTC) |
| --- | --- | --- |
| 1a | **Project: …** menu, then **New project…**, a fresh temporary folder typed into **Folder**, "Exit run" into **Name**, then **Create**. The header reads **Project: Exit run**, and the empty project offers an import or an example. | 04:03:05.772 |
| 1b | **Open Tecator meat, NIR**. The dataset appears in the outline. | 04:03:05.921 |
| 1c | **Pipeline**. Through the **Step** list and **Add**: SNV, SG d1 w11, Mean centre, PLS 5 LV. Then **Save**, and **Ctrl/Cmd+Enter** runs it. Run 1 appears in the outline. | 04:03:07.165 |
| 1d | The PLS node opened from the outline, with its scores plot shown. **Export JSON** downloaded `pls_5_lv_model.json`. **Save model** registered "PLS 5 LV · moisture". | 04:03:08.564 |
| 2 | **Switch to dark theme**; **Ctrl/Cmd+I** folds the inspector; the page reloaded. The theme is still dark, the inspector still folded, and the PLS result tab still open. | 04:03:09.790 |
| 3a | **Delete PLS 5 LV · moisture**, confirmed in the dialog. **Delete Run 1**, confirmed. Both left the outline. | 04:03:10.775 |
| 3b | **Delete tecator v1**, confirmed. The deletion was refused with "tecator v1 cannot be deleted: the pipeline's Source reads it; point the Source at another version first." | 04:03:10.982 |

These times are from the full suite on `feature/424_exit-run`, which is `dev` with every other Phase 8 feature merged: `pnpm exec playwright test` gave `136 passed (7.4m)`, the walk among them. Run on its own, the walk took 6.3 s.

## Part 4: the usability audit's findings

Every finding in `docs/phase-8/usability-audit.md` is closed by a merged issue whose `feature_list.json` entry is `passing` with its evidence, or is deferred with its reason.

| Finding | Issue | State |
| --- | --- | --- |
| F1 plots empty after a re-run or a theme change | #428, and #442 for the outlier race it uncovered | closed |
| F2 no way to analyse a second dataset | #429, #415 | closed |
| F3 stale labels after Apply; Save model took the old name | #430 | closed |
| F4 a node not yet run shown as a 404 | #431 | closed |
| F5 Run enabled on an empty project | #432 | closed |
| F6 import preview roles | #433 | closed |
| F7 runs named by minute | #434 | closed |
| F8 flagged-sample ticks shift rows | #435 | closed |
| F9 PLS-DA scores uncoloured, no legends | #436 | closed |
| F10 spectra **Both** on one y axis | #437 | closed |
| F11 canvas: unsaved changes unmarked, removal unconfirmed, blank dark controls | #438 | closed |
| F12 RMSECV curve loses its range | #439 | closed |
| F13 number and label formatting | #440 | closed |
| Theme and tabs lost on reload | #413 | closed |
| No rename or delete for runs or models | #414 | closed |
| No way to create, open or switch projects | #415 | closed |
| Mouse-only canvas and header | #416, #421 | closed |
| A run's end shown only in the status bar | #417 | closed |
| Nothing to try without your own file | #418 | closed |
| Inspector fields without a description or range | #419 | closed |
| Messages that do not say what to do | #420 | closed |
| Accessible names missing | #421 | closed |
| `pca.md` says `fat_class` is metadata | #423 | closed |
| Wavenumber axes low to high | #422, then #468 | closed: decided, then built |
| A split node's result shows spectra, not its folds | — | **deferred**: a new view rather than a fix to an existing one, listed for a later phase in the audit |

The audit did not walk `docs/examples/validation.md` or `docs/how-to/variable-selection.md`. Both are checked by the test suite:

- `frontend/e2e/docs-validation.spec.ts` follows `validation.md` step by step on a project of its own, and passes.
- `tests/test_examples.py` checks every number `variable-selection.md` quotes (`test_every_number_the_selection_how_to_quotes` and its nested and bootstrap companion), and passes.

## Also carried

- **#339, signed packages, stays `blocked`.** It is carried over from Phase 7 (and Phase 6). It needs an Apple Developer ID with notarisation and a Windows code-signing certificate, both supplied by the maintainer as repository secrets.
