# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository state

**Phase 8 — UI/UX and usability — was released as `v1.4.0` (2026-12-06); the next phase is not yet opened. Phase 7 was released as `v1.3.0`, Phase 6 was released as `v1.2.0`, Phase 5 as `v1.1.0`, Phase 4 as `v1.0.0`.** Phase 0 is tagged `v0.1.0`, 1.1 `v0.2.0`, 1.2 `v0.3.0`, 1.3 `v0.4.0`, 2 `v0.7.0`, 3 `v0.8.0`; `v0.5.0` and `v0.6.0` are mid-phase snapshots. The kernels, the parity programme and the reproducibility schema are green in CI, and the React shell walks its screens over the real backend: readers, the array store, the executor, real jobs, the HTTP surface, and **SQLite in each project directory**. A project directory is now `project.db`, `arrays/` and `results/` — no JSON index anywhere in it — and a killed server restarts onto its datasets, its pipeline, its layout and its last experiment.

**Phase 2 added the chemometrics depth `PROPOSAL.md` §16 asks for**: PLS in the executor, a train/test split, two-class PLS-DA with its own specification and parity claims, VIP and folded coefficients drawn, contribution plots, the Bruker OPUS reader, and a run that holds its frontier rather than every array it has computed. Its exit criterion is demonstrated in `docs/phase-2/exit-run.md`, not reasoned.

**Phase 3 added reproducibility and export**: an experiment history, a self-describing model artifact and a model registry, a plain JSON model and a NumPy-only prediction snippet, a step-by-step lineage comparison, and a standalone HTML report. Its exit criterion is demonstrated in `docs/phase-3/exit-run.md`. **Phase 4 added packaging and release**: localhost hardening, the launcher, PyInstaller builds and a release workflow, the documentation site, the published parity report and worked examples. Its exit criterion was not timed: `docs/phase-4/exit-run.md` records two untimed smoke tests and the maintainer's decision to release 1.0 on them.

- `PROPOSAL.md` — the specification. Read it before proposing or writing anything.
- `feature_list.json` — Phase 8's list (#410 to #424, plus #451, #468, #475 and #477), every entry `passing` except #339, which is `blocked`. Archive it into `docs/phase-8/` when the next phase opens. It covers the sidebar/inspector resize gap, a usability audit, a sun/moon theme icon, a remembered layout, deleting and renaming items, a project switcher, keyboard shortcuts, run notices, an example dataset, parameter help, error messages, an accessibility pass, the design brief's open questions, the docs, the exit run, and signed packages carried over blocked. Its `decisions` records what was settled when the phase opened. Each entry names its GitHub issue; read the issue too before calling the entry done.
- `docs/phase-0/`, `docs/phase-1-1/`, `docs/phase-1-2/`, `docs/phase-1-3/`, `docs/phase-2/`, `docs/phase-3/`, `docs/phase-4/`, `docs/phase-5/`, `docs/phase-6/`, `docs/phase-7/` — the completed lists, kept as their record. Do not add to them. Each phase's `exit-run.md` is its exit criterion: Phase 2's recorded by `tests/exit_run.py`, Phase 3's by `tests/exit_run_phase3.py`, Phase 5's by `tests/exit_run_phase5.py`, Phase 6's (`docs/phase-6/exit-run.md`) by `tests/exit_run_phase6.py`, Phase 7's (`docs/phase-7/exit-run.md`) by `tests/exit_run_phase7.py`, and Phase 8's (`docs/phase-8/exit-run.md`) by the Playwright walk `frontend/e2e/exit-run.spec.ts`.
- `design/DESIGN_BRIEF.md` — screens, states and plot rules for the UI.
- `src/chemometrics_workbench/` — the kernels: preprocessing, PCA, PLS, validation, reference datasets.
- `src/chemometrics_workbench/models.py` — the Pydantic schema for the reproducibility model; its invariants are exercised by `tests/test_models.py`.
- `design/data-model.md` — the same schema as mermaid diagrams, plus what is deliberately not modelled yet.
- `design/canvas/` — artboard sources for the five core screens.
- `frontend/` — the React application: the shell, the five screens, the Plotly theme bridge and the Playwright walkthrough.
- `tests/fixtures/contract/` — the Phase 1.1 stub's generated fixtures, kept as regression inputs after `stub/` was deleted in #89. They are the contract the frontend was built against; they are not regenerated and nothing in `src/` reads them.
- `docs/parity-report.md` — generated, never hand-edited.

**Phase 1 runs in three sub-phases**, because the interface and the backend are independently riskiest and a frontend built against invented JSON would encode an API contract nobody agreed to:

- **1.1 — walking skeleton, done and tagged `v0.2.0`.** The React shell and the core screens over a **stub server**: FastAPI on `127.0.0.1`, token-authenticated, serving fixtures generated from the real kernels at the endpoint paths 1.2 will implement. Jobs advance and can be cancelled and made to fail; there is no executor, no database and no persistence behind them. The frontend talks HTTP from its first commit, so 1.2 replaces handlers behind unchanged URLs rather than integrating in one moment.
- **1.2 — backend, done and tagged `v0.3.0`.** The project directory and the array store, the CSV/TXT, XLSX and JCAMP-DX readers, the pipeline executor, real jobs and the HTTP surface, replacing the stub's handlers behind unchanged URLs. It ended when #50's walkthrough passed against the real backend on all three platforms with `stub/` deleted. **SQLite was not part of it** — a restart loses the project list, not the data.
- **1.3 — database and integration, done and tagged `v0.4.0`.** SQLite in each project directory: `project.db` replaced `project.json`, `datasets.json`, `pipeline.json`, `pipeline_layout.json`, `experiment.json` and the executor's `cache.json`. Arrays and estimator results stay files, because the database holds references and never contents. A directory written before it is read into one on the way past.

Everything below summarises decisions recorded in those documents that are easy to violate accidentally.

The project is an open-source, local-first chemometrics workbench: a Python/FastAPI backend and React UI shipped as one double-clickable desktop application, aimed at replacing closed tools such as Unscrambler, SIMCA and OPUS for research and academic users.

## Working protocol

Follow this on every session. It exists because the failure mode in a long solo project is not bad code — it is half-finished work with no record of what was actually verified.

**Read the state before starting.** Never begin from this file's summary alone. Read, in order: `session-handoff.md` (where the last session stopped and what to pick up), `feature_list.json` (what is done, in progress and blocked), `git log` on `dev` (what actually landed), and the open GitHub issues (what the task really asks for). If those three disagree, the repository is the truth and the disagreement is itself worth fixing first.

**One feature at a time.** Pick the highest-priority feature whose `status` is `not_started` and whose every `depends_on` entry is `passing`. Set it to `in_progress`. **At most one feature may be `in_progress` at any moment.** Anything discovered mid-feature that falls outside its scope becomes a new GitHub issue and a new `feature_list.json` entry — never a quietly widened branch.

**Evidence before done.** A feature becomes `passing` only after its `verification` steps have actually been run, with the result recorded in `evidence`: the command, its real output or the path to the artifact, and the date. Never mark `passing` from reasoning, from a code review, or because the implementation looks correct. If a verification step cannot be run, the status is `blocked` with the reason in `notes` — not `passing` with a caveat.

**Blocked is a real status.** Use it. Record in `notes` what is blocking and what would unblock it. A blocked feature that is honestly labelled is worth more than an optimistic `in_progress` that hides a dead end.

**A session ends clean when all of these hold** — `clean-state-checklist.md` is the runnable version of this list, and takes precedence when the two differ:
- No feature is left `in_progress` without a note recording exactly where it stands and what the next step is.
- `feature_list.json` is committed if any status, evidence or note changed.
- The working tree is clean, or every remaining change is explained in the handover.
- The branch is pushed, and a completed feature has its pull request open or merged.
- The next feature to pick up is named.
- `session-handoff.md` is rewritten to match the state just described, and committed.

## Toolchain

The recorded stack; deviating from it is a decision worth surfacing. The installed halves are in `pyproject.toml` and `frontend/package.json` — what is recorded here is what those files do not yet say.

- **`scikit-learn` and `chemotools` are development dependencies, not runtime ones**, and must not be added to `[project.dependencies]`. They are the open reference implementations the parity fixtures are generated against; a kernel that imported either would be a wrapper around the thing we claim parity with. `chemotools` was evaluated in Phase 0 (#13) and rejected for the runtime for that reason plus its weight — it requires scikit-learn and installs 20 MB, 17 MB of it bundled example data. It is adopted as a reference for SNV, MSC and the baselines, which have no other. The evidence is in `docs/decisions/0001-chemotools.md`.
- **Frontend:** shadcn/ui is the component library — recorded, not yet installed.
- **Data:** SQLite via SQLAlchemy for metadata, pipelines, experiments, metrics and lineage — **installed, in `src/chemometrics_workbench/db.py`**, one database per project directory at `project.db`. Files (datasets, processed arrays, model artifacts, reports) live in the project directory on disk; the database stores references, never contents. The schema stays engine-portable, there is no Alembic (`create_all` plus a `PRAGMA user_version` guard), and jobs are deliberately **not** persisted.
- **Packaging:** PyInstaller, three-platform GitHub Actions matrix.

Docker is a developer-environment tool only. End users never see a container.

## Branching and release

Three levels, and work never skips one.

```
feature/<n>_<short-name>  ──merge──►  dev  ──merge at phase end──►  main  ──►  release tag
fix/<n>_<short-name>      ──merge──►
```

- **`main`** is the release line. It only ever receives a merge from `dev`, and only when a whole phase is complete. Never commit to it directly.
- **`dev`** is the integration line. Every feature and fix branch is cut from `dev` and merged back into `dev`. It is the default base for all new work.
- **`feature/<n>_<short-name>` / `fix/<n>_<short-name>`** — one per GitHub issue, `<n>` being the issue number. See the `new-branch` skill for the naming rules.

**Merges happen through pull requests, not local `git merge`** — with one exception: a commit that only rewrites `session-handoff.md` is committed and pushed straight to `dev`, no branch and no pull request (maintainer, 2026-10-05). A feature branch reaches `dev` by:

1. Push the branch.
2. Open a pull request **with `dev` as the base** — never `main`. GitHub's default base is the repository's default branch, so if that is still `main` the base must be set explicitly or the pull request targets the release line.
3. Wait for CI to pass. The pull request is the gate; a red check is not merged around.
4. Merge, then delete the branch locally and on origin.
5. Reference the issue in the pull request body (`Closes #n`) so it closes on merge.

`gh` is not installed on this machine — use the GitHub MCP tools to open and merge pull requests.

At the end of a phase: open a pull request from `dev` into `main`, merge it, tag a release, and only then start the next phase's branches.

The repository's release branch is named `main` — there is no `master`.

## Documents

Decisions that were taken with evidence and should not be re-argued from preference live in `docs/decisions/`, numbered and dated. Read the relevant one before revisiting a dependency or a convention it covers.

`PROPOSAL.md` is canonical and git-diffable. A designed HTML rendering of the same content is published as an artifact at https://claude.ai/code/artifact/3d5f2071-b55a-4197-aa97-409146fbb488 — when `PROPOSAL.md` changes materially, the artifact should be republished to that same URL so the two do not drift.
