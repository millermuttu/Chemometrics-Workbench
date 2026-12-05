# Phase 8 usability audit

Issue #411. Walked on 2026-12-05 in the built application (`pnpm build` on `dev` at `bae4341`, served by
`python -m chemometrics_workbench.server`), in Chrome at 1440 × 900, in both themes, from an empty
project. Only what was on screen was used: no API calls, and the source was read only to confirm a
dead end was not a hidden control.

## What was walked

| Page | Walked | Notes |
| --- | --- | --- |
| `docs/examples/pca.md` | all steps | Explained variance 79.5% for PC1, 99.5% to PC5, as quoted. |
| `docs/examples/pls.md` | steps 1–3, 5; step 4 up to **Save model** | RMSECV 2.19 at 10 and 2.46 at 4 components, 2.44 with window 15, as quoted. **Export Python** and **Export JSON** were not clicked: they start a browser download, and `e2e/downloads.spec.ts` covers them. |
| `docs/examples/classification.md` | steps 1–3 | Needed a second empty project, started from the command line (see F2). Accuracy (CV) 1.000 as quoted. LDA, kNN and SIMCA were not added: same canvas path as PLS-DA. |
| `docs/examples/validation.md` | not walked | Needs a third empty project and the same screens as classification plus **Group By**. |
| `docs/examples/model-comparison.md` | covered by pls.md step 5 | |
| `docs/how-to/outliers.md` | all steps | Exclude 3 and rerun produced v2, 237 × 100. |
| `docs/how-to/column-roles.md` | role select seen in the dataset view | Not changed. |
| `docs/how-to/variable-selection.md` | not walked | |

The three pages not walked are listed so the exit run (#424) can cover them.

## Findings

Severity: **blocks** (no way forward on screen), **slows** (a way exists but costs time or invites a
mistake), **cosmetic**.

### New issues

| # | Screen | Expected | Observed | Severity | Issue |
| --- | --- | --- | --- | --- | --- |
| F1 | Results, after Apply and re-run, and after a theme change | Plots redraw | Scores, Loadings and VIP went empty after a re-run; in the dark theme, open plots stayed white. Both fixed by switching tab and back. ![](audit/04-plots-empty-after-rerun.jpg) ![](audit/01-dark-plots-stay-light.jpg) | blocks | #428 |
| F2 | Second dataset | A way to analyse it | The pipeline is fixed to the first import; Source does not name its dataset and offers no choice; no way to start a new project in the UI. The classification and validation examples assume an empty project. | blocks | #429 (and #415) |
| F3 | Tab title, results header, inspector, Models | New label after Apply | Outline reads **PLS 4 LV · fat**; tab, header and inspector still read **PLS 5 LV · moisture**, and **Save model** registered it under that name. Two **Mean centre** rows are indistinguishable. ![](audit/03-stale-labels-after-apply.jpg) | slows | #430 |
| F4 | A node that has not run | A neutral state with a way to run | A red **404 · NOT_FOUND** box; "open this tab again" after running. ![](audit/02-not-run-shown-as-error.jpg) | slows | #431 |
| F5 | Run pipeline on an empty project | Disabled, with the reason | Enabled; shows a red banner that stays after an import fixes it and shifts the import button. ![](audit/05-run-on-empty-project.jpg) | slows | #432 |
| F6 | Import preview | Roles as they will be imported, correctable | Label columns listed under **TARGETS**; roles not editable; spectral headers read `V1…` not wavelengths. | slows | #433 |
| F7 | Compare with, run view | Runs named as in the outline | Runs listed by minute ("10:31 against 10:31"); a two-estimator run mixes PCA and PLS scores in one block. | slows | #434 |
| F8 | Flagged samples | Tick three rows in a row | The first tick inserts the Exclude button and shifts rows, so the next click misses; ticked samples are not marked in the plots. ![](audit/07-flagged-samples.jpg) | slows | #435 |
| F9 | PLS-DA results | Scores coloured by class; legends | Scores coloured by T² limit only; Loadings has no legend; the cross-validated confusion table is below the fold of a small panel. ![](audit/06-plsda-scores-uncoloured.jpg) | slows | #436 |
| F10 | Spectra, **Both** | Raw and processed both readable | One y-axis: the derivative is a flat line under the raw spectra. | slows | #437 |
| F11 | Canvas | Unsaved changes shown; removal confirmed | Nothing marks unsaved nodes and the builder says "No steps yet"; × removes at once; the port-drag menu says "Add after sg_d1_w11"; dark-theme zoom controls are blank white boxes. ![](audit/08-node-removed-unconfirmed.jpg) | slows | #438 |
| F12 | RMSECV curve | Evidence for the choice stays visible | After setting 4 components the curve shows only 1–4; choosing means typing a value read off the curve. | slows | #439 |
| F13 | Metrics, inspector, axes | Clean numbers and fields | "5.0000" components, "-0.0000" bias, Shuffle as a text field holding `true`, mixed label case, "wavelength_nm (nm)", an empty permutation chart. | cosmetic | #440 |

### Already covered by a planned issue

| Finding | Severity | Issue |
| --- | --- | --- |
| Theme and open tabs lost on reload. | slows | #413 |
| 24 runs called "Run N" in the maintainer's screenshot; no rename or delete for runs or models. | slows | #414 |
| No way to create, open or switch project from the UI (the root of F2's workaround). | blocks | #415 |
| Everything after the header needs the mouse; a canvas node cannot be added from the keyboard. | slows | #416, #421 |
| A run's end is shown only in the status bar. | slows | #417 |
| A new user has nothing to try without their own file. | slows | #418 |
| Inspector fields carry no description or range (Target is the exception). | slows | #419 |
| Messages start lower case and some do not say what to do ("this project has no pipeline yet"). | cosmetic | #420 |
| No accessible name on the **Step** select in Build a pipeline, the **Stratify By** and **Group By** selects, or the Provenance record "+" button; disabled models in the step menu are announced by their reason alone ("No target column…"), not their name. | slows | #421 |
| `pca.md` says `fat_class` is imported as metadata; it is imported as a class column. | cosmetic | #423 |

### Out of scope for Phase 8

| Finding | Reason |
| --- | --- |
| A split node's result shows the spectra, not which samples fall in which fold or stratum. | A new view, not a usability fix of an existing one; listed for a later phase. |
| Wavenumber axes run low to high, against the spectroscopy convention of high to low. | A design question; raised under #422 rather than changed here. |

## What worked

The import preview read both files correctly. Every number the walked pages quote matched. Outlier
exclusion produced a new version and re-ran in one click. The comparison named exactly the one
parameter that differed. The keyboard focus ring is visible on header controls.
