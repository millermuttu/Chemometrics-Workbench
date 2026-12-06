# 0008 — The design brief's open questions

**Date:** 2026-12-06
**Status:** accepted
**Issue:** [#422](https://github.com/millermuttu/Chemometrics-Workbench/issues/422)
**Evidence:** `docs/phase-8/usability-audit.md` (#411)

---

## Decision

The maintainer settled four questions from `design/DESIGN_BRIEF.md` §11. The first three were asked there; the fourth was added to #422 by the usability audit.

1. **Comparing two models opens a tab of its own.** It is not a split of the two models' tabs. This is what is built: picking two nodes opens an "A vs B" comparison tab, and comparing two runs opens a lineage tab. The split view stays available for putting any two tabs side by side.
2. **The canvas has no groups or subgraphs.** Pan and zoom, Fit (F), the outline's node list and keyboard Tab between nodes are what a larger pipeline is navigated with.
3. **Dataset versions appear in the outline only, not as canvas nodes.** The canvas's source node names the version the pipeline runs on. The canvas shows what is done to the data; the outline shows where the data came from.
4. **Wavenumber axes draw high to low by default**, as IR software draws them. Raman shift keeps its own convention, low to high. Wavelength and variable-index axes are unchanged. This needs building, and is #468, `ir-axis-direction` in `feature_list.json`.

## Why

1. **The comparison tab.** The audit walked the model comparison and found it named exactly the one parameter that differed. A tab of its own has room for the step-by-step diff and both sets of scores. A split of two results tabs would show two full screens of plots with the difference left for the reader to find.
2. **No groups.** The audit raised no finding on the canvas's size. The worked examples build pipelines of up to sixteen nodes, and pan, zoom, fit and the outline were enough for every step. Groups would add a second structure to keep in step with the pipeline's own graph. This is to be revisited if a real project shows otherwise.
3. **Versions in the outline.** A version is data history, not a processing step. Drawing each one as a node would put branches on the canvas that no run uses.
4. **Reversed wavenumber axes.** A spectroscopist reads an IR spectrum high to low, and a band's position is recognised by where it sits on that axis. Raman shift is conventionally drawn low to high, so it keeps that direction.

## Consequences

- The first three record behaviour that is already built. No code changes for them.
- #468 changes the direction of every x axis that is a wavenumber. The data and its stored order are unchanged.
