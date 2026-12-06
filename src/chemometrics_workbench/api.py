"""The HTTP surface: every `/api` route the frontend calls.

Phase 1.1 built the frontend against a stub server so that 1.2 could replace
handlers behind unchanged URLs; #89 finished that and deleted `stub/`. The
contract the frontend was built against is kept in `tests/fixtures/contract/`.

- `GET  /api/projects`, `GET /api/projects/{id}`, `GET /api/projects/{id}/datasets`
- `POST /api/import/preview` — the reader's detection, nothing committed
- `POST /api/import` — commits with the user's corrections applied, and starts
  a pipeline on the dataset if the project has none
- `GET/PUT /api/pipelines/{id}`, `GET /state`, `PUT /layout`, `POST /validate`
- `GET  /api/experiments`, `GET /api/experiments/{id}`, `POST /api/experiments/{id}/run`
- `GET  /api/experiments/{id}/report.html` — one run as a standalone file
- `GET  /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`
- `GET  /api/spectra/{node_id}`, `GET /api/results/{node_id}` and `/coefficients`
- `GET  /api/results/{node_id}/export.json` and `/export.py` — the portable model
- `POST /api/results/{node_id}/save` — save the fitted node as a model
- `GET  /api/models`, `GET /api/models/{model_id}` — what this project holds
- `GET /api/projects/recent`, `POST /api/projects`, `POST /api/projects/open`,
  `GET /api/fs/dirs` — switch projects in place (#415)
- `PATCH /api/experiments/{id}` (rename), `DELETE /api/experiments/{id}`,
  `DELETE /api/models/{id}`, `DELETE /api/datasets/{id}/versions/{version_id}` (#414)
- `GET  /api/schema/steps`, `POST /api/steps/validate`

`current` is a real id: a project holds one pipeline, and the frontend has
asked for `pipelines/current` and `experiments/current` since its first commit.

## The open project

The server starts on `CHEMOMETRICS_PROJECT` if it is set, else
`<config dir>/projects/default`, created on first use, and the project menu
switches it to another in place (#415). Its index is `project.db` inside the directory.

## Uploads

A file arrives as a multipart upload and is written to a temporary file, whose
name is the original's because `reader_for` chooses by suffix. It is deleted
whether or not the read succeeded. `MAX_UPLOAD_BYTES` bounds it: §4.3 calls
localhost a trust boundary, and an unbounded upload fills the user's disk.

## Errors

Every failure has a body: `{"error": {"code", "message", "detail"}}`. A
`ReaderError` or a `ProjectError` becomes one with its own sentence intact —
§6's rule that an unreadable file produces a specific diagnostic rather than a
stack trace.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from numpy.typing import NDArray
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from chemometrics_workbench import __version__, db, outliers, preprocessing, readers, selection
from chemometrics_workbench.artifact import ArtifactError, write_artifact
from chemometrics_workbench.checks import PipelineWarning, check_pipeline
from chemometrics_workbench.classification import simca_class_metrics
from chemometrics_workbench.decomposition import spe_contributions, t2_contributions
from chemometrics_workbench.executor import (
    EstimatorResult,
    Progress,
    RunCancelled,
    class_metrics,
    delete_runs,
    governing_split,
    has_kernel,
    metrics_for,
    node_axis,
    permutation_test_for,
    stored,
)
from chemometrics_workbench.executor import stored_display as _stored_display
from chemometrics_workbench.executor import stored_fitted_matrix as _stored_fitted_matrix
from chemometrics_workbench.executor import stored_fold_matrices as _stored_fold_matrices
from chemometrics_workbench.executor import stored_result as _stored_result
from chemometrics_workbench.export import ExportError, json_model, python_snippet
from chemometrics_workbench.jobs import Job, Jobs, JobStatus, Reporter, submit_run
from chemometrics_workbench.models import (
    ColumnRole,
    Dataset,
    DatasetVersion,
    EstimatorSpec,
    Experiment,
    ExperimentStatus,
    Model,
    NodeId,
    Pipeline,
    PipelineNode,
    PreprocessStep,
    Project,
    SourceNode,
    SplitSpec,
)
from chemometrics_workbench.project import (
    MODELS_DIR,
    DatasetEntry,
    ProjectError,
    add_dataset,
    apply_roles,
    class_label,
    config_dir,
    create_project,
    delete_model,
    delete_version,
    derive_roles,
    derive_version,
    is_project,
    known_projects,
    open_project,
    read_array,
    read_datasets,
    read_experiment,
    read_experiments,
    read_layout,
    read_model,
    read_models,
    read_pipeline,
    read_role,
    resolve_inside,
    write_array,
    write_experiment,
    write_layout,
    write_model,
    write_pipeline,
    write_project,
)
from chemometrics_workbench.regression import PCR, PLS, coefficients_original_units
from chemometrics_workbench.report import render_report, report_filename
from chemometrics_workbench.validation import Fold, bootstrap

__all__ = [
    "ESTIMATOR_NOT_FITTED",
    "MAX_POINTS",
    "MAX_TRACES",
    "MAX_UPLOAD_BYTES",
    "contributions_payload",
    "experiment_row",
    "folded_coefficients",
    "model_row",
    "node_axis",
    "open_project_directory",
    "results_payload",
    "router",
    "spectra_payload",
    "validation_payload",
]

#: How many individually drawn traces a plot carries before the remainder
#: becomes a density band. §13: 20,000 spectra is far past what Plotly draws,
#: and 60 is what the artboards were designed against.
MAX_TRACES = 60

#: How many x positions a decimated trace carries. §13 again: 4,000 points per
#: trace times 20,000 traces is 80 million, so the axis is bucketed before
#: anything is drawn. Kept even, because min/max decimation emits two points
#: per bucket.
MAX_POINTS = 1000

#: An upload past this is refused before it is written. Above §13's envelope —
#: 20,000 x 4,000 float64 is about 640 MB — because a text file holding that
#: many values is several times larger than the array it becomes, and refusing
#: a file the application could have read would be the wrong failure.
MAX_UPLOAD_BYTES = 2_000_000_000

#: Read in blocks, so a refused upload is refused without being held in memory.
_BLOCK = 1 << 20

router = APIRouter()

#: The one job table this process has. Jobs deliberately do not survive a
#: restart; see `jobs.py`.
JOBS = Jobs()

#: Where the canvas puts a node it has never seen. Left to right by depth, in
#: the artboards' spacing, so a generated graph reads like a drawn one until
#: the user moves something.
_LAYOUT_STEP_X = 170
_LAYOUT_STEP_Y = 130


#: Serialises the check-then-create in `open_project_directory`; see there.
_CREATE_LOCK = threading.Lock()

#: The project switched to in place (#415), beside the start-up setting it
#: replaced. Held with that setting so a different `CHEMOMETRICS_PROJECT` -
#: a new test, a relaunch - starts from its own project rather than this one.
_switched: tuple[str | None, Path] | None = None


def _configured() -> tuple[str | None, Path]:
    configured = os.environ.get("CHEMOMETRICS_PROJECT")
    return configured, Path(configured) if configured else config_dir() / "projects" / "default"


def open_project_directory() -> Path:
    """The project this server has open: the one switched to, else the
    start-up one, created on first use.

    Returning a path rather than a `Project` because most callers want to read
    or write inside the directory, and the record is one `open_project` away.
    Every route asks this per request, so a switch is seen by the next one.
    """
    setting, directory = _configured()
    if _switched is not None and _switched[0] == setting:
        return _switched[1]
    # Check-then-act, under a lock. A page load asks six questions at once and
    # every one of them opens the project, so on a directory that is not a
    # project yet every one of them tries to create it. `create_project` makes
    # `arrays/` before it writes `project.db`, so the losers found a
    # directory that was neither empty nor yet a project and refused - turning
    # the first load of a new project into a 500, intermittently.
    #
    # A lock rather than a retry because the two cases a retry has to tell
    # apart - a winner halfway through and a directory that really is not a
    # project - look identical from outside, and only waiting distinguishes
    # them. This lock is about *this process*: it stops six requests on one
    # page load racing each other. Two *processes* over one directory is the
    # database's to arbitrate and it does - WAL lets a reader read while a
    # write is in flight, writers take turns, and one that cannot get its turn
    # inside the busy timeout is told which project is busy (#123).
    with _CREATE_LOCK:
        if not is_project(directory):
            create_project(directory, name=directory.name, description="")
    return directory


def _fail(status: int, code: str, message: str, **detail: Any) -> HTTPException:
    """The documented error body, as an exception the router can raise."""
    return HTTPException(
        status_code=status, detail={"code": code, "message": message, "detail": detail}
    )


def _project() -> tuple[Path, Project]:
    directory = open_project_directory()
    try:
        return directory, open_project(directory)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error), directory=str(directory)) from error


def _entry_json(entry: DatasetEntry) -> Any:
    return json.loads(entry.model_dump_json())


def _project_json(project: Project) -> Any:
    """The project, plus the version of the application serving it.

    Additive: the inspector's provenance footer used to print a literal that
    had not moved since 1.1 (#181), and the only number worth showing there is
    the one `capture_environment` writes into every experiment.
    """
    return {**json.loads(project.model_dump_json()), "app_version": __version__}


# --- Projects and datasets ------------------------------------------------
#
# ## Pagination is deferred (#89)
#
# The list endpoints return a bare JSON array. A server opens one project, and
# a project's datasets are a handful of rows, so a cursor would buy nothing.
# When there is a project browser and more than one pipeline, the store can
# page properly; adding the envelope before then fixes the shape of an answer
# before knowing the question.


@router.get("/projects")
def list_projects() -> Any:
    _, project = _project()
    return [_project_json(project)]


# --- Switching projects in place (#415) ------------------------------------


class NewProject(BaseModel):
    path: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=200)


class OpenProject(BaseModel):
    path: str = Field(min_length=1)


def _folder(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise _fail(422, "invalid_path", f"{raw} is not an absolute path. Give the whole path.")
    return path


def _switch_to(directory: Path, make: Any) -> Any:
    """Make `directory` the open project, through `make` (create or open).

    Refused while any run is unfinished: its worker writes into the project it
    started in, and the screen would then show another project's progress.
    """
    global _switched
    job = JOBS.unfinished()
    if job is not None:
        raise _fail(
            409,
            "job_running",
            f"a run is in progress (job {job.job_id}). Wait for it or cancel it, then switch.",
            job_id=job.job_id,
        )
    with _CREATE_LOCK:
        # The project left behind is closed, not kept open until the server
        # stops: on Windows an open project.db cannot be moved or deleted
        # (#475). The new project's engine is made again as it is opened.
        db.dispose_all()
        try:
            project = make(directory)
        except ProjectError as error:
            raise _fail(409, "project_refused", str(error), path=str(directory)) from error
        _switched = (_configured()[0], directory)
    _robust_distances.cache_clear()
    return _project_json(project)


@router.get("/projects/recent")
def recent_projects() -> Any:
    """Projects this user has created or opened, newest first, marked if gone."""
    current = str(open_project_directory().resolve())
    return [
        {
            **entry,
            "exists": is_project(entry["directory"]),
            "current": entry.get("directory") == current,
        }
        for entry in known_projects()
        if entry.get("directory")
    ]


@router.post("/projects", status_code=201)
def new_project(body: NewProject) -> Any:
    """A new project in the folder given, which must be empty or not yet exist."""
    name = body.name.strip()
    return _switch_to(_folder(body.path), lambda path: create_project(path, name=name))


@router.post("/projects/open")
def open_existing(body: OpenProject) -> Any:
    """An existing project, by its folder."""
    directory = _folder(body.path)
    if not is_project(directory):
        raise _fail(
            422,
            "not_a_project",
            f"{directory} is not a project: it has no project.db. "
            "Choose the folder a project was created in, or create a new one.",
            path=str(directory),
        )
    return _switch_to(directory, open_project)


@router.get("/fs/dirs")
def list_dirs(path: str | None = None) -> Any:
    """Subdirectories of `path` (home by default), for the in-app folder browser.

    Names only, and only directories: a browser cannot hand the server a
    native folder picker's choice, and this is the least that replaces one.
    Hidden directories are left out.
    """
    directory = Path(path).expanduser() if path else Path.home()
    if not directory.is_absolute() or not directory.is_dir():
        raise _fail(422, "invalid_path", f"{directory} is not a folder.", path=str(directory))
    try:
        children = sorted(
            (
                child
                for child in directory.iterdir()
                if child.is_dir() and not child.name.startswith(".")
            ),
            key=lambda child: child.name.lower(),
        )
    except OSError as error:
        raise _fail(422, "invalid_path", f"cannot list {directory}: {error.strerror}") from error
    return {
        "path": str(directory),
        "parent": str(directory.parent) if directory.parent != directory else None,
        "dirs": [
            {"name": child.name, "path": str(child), "is_project": is_project(child)}
            for child in children
        ],
    }


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> Any:
    _, project = _project()
    if str(project.project_id) != project_id:
        raise _fail(404, "not_found", f"no project {project_id} is open.", project_id=project_id)
    return _project_json(project)


class ProjectSettings(BaseModel):
    keep_runs: int = Field(ge=1, le=10_000)


@router.patch("/projects/{project_id}")
def update_project(project_id: str, body: ProjectSettings) -> Any:
    """Change the project's settings: how many unnamed runs are kept (#481).

    A lower value prunes on the next run, not here: a setting that deleted on
    the keystroke would take runs while a number is still being typed.
    """
    directory, project = _project()
    if str(project.project_id) != project_id:
        raise _fail(404, "not_found", f"no project {project_id} is open.", project_id=project_id)
    changed = project.model_copy(update={"keep_runs": body.keep_runs})
    write_project(directory, changed)
    return _project_json(changed)


@router.get("/projects/{project_id}/datasets")
def list_datasets(project_id: str) -> Any:
    directory, project = _project()
    if str(project.project_id) != project_id:
        raise _fail(404, "not_found", f"no project {project_id} is open.", project_id=project_id)
    try:
        return [_entry_json(entry) for entry in read_datasets(directory)]
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error


# --- Import ---------------------------------------------------------------


@router.post("/import/preview")
def import_preview(
    file: Annotated[UploadFile, File()], corrections: Annotated[str, Form()] = "{}"
) -> Any:
    """What the reader found, with alternatives. Nothing is committed.

    With the user's corrections applied when there are any (#284): choosing
    another matrix in a MAT-file, or another block in an OPUS file, is a
    different table, and the preview shows the one that will be imported.
    """
    corrected = _corrections(corrections)
    with _uploaded(file) as path:
        try:
            payload = readers.preview(path, corrected)
            # #433: the roles the import will give each column, and the axis
            # values the first columns stand for, come from reading the file
            # as the import will.
            # ponytail: reads the whole file per preview; cache by file hash
            # if a large file makes corrections slow.
            imported = readers.read(path, corrected)
        except readers.ReaderError as error:
            raise _reader_failed(file, error) from error
    columns = [*imported.targets, *imported.metadata_columns]
    payload["roles"] = {
        column: read_role(column, imported.targets, imported.metadata_columns) for column in columns
    }
    shown = len(payload["head"]["rows"][0]) if payload["head"]["rows"] else 0
    payload["head"]["axis"] = [float(value) for value in imported.axis.values[:shown]]
    return payload


EXAMPLES_DIR = Path(__file__).parent / "data" / "examples"
#: #418: the datasets a new project can open, each with the note its licence
#: asks to travel with it. Bundled in the package, so the built app has them.
EXAMPLES: dict[str, dict[str, str]] = {
    "tecator": {
        "title": "Tecator meat, NIR",
        "file": "tecator.csv",
        "description": "240 samples, 100 wavelengths 850-1050 nm; fat, moisture and protein.",
        "licence": "Redistributed with Tecator's permission: name the instrument and the company "
        "(Tecator) in a publication that uses it.",
        "note": "tecator-permission.txt",
    },
    "meat": {
        "title": "Quadram minced meat, mid-IR",
        "file": "meat.csv",
        "description": "60 samples, 448 points 1005-1868 cm-1; chicken, pork or turkey.",
        "licence": "Quadram Institute, CC0-1.0 (public domain).",
        "note": "meat-source.md",
    },
}


@router.get("/examples")
def list_examples() -> list[dict[str, str]]:
    """The example datasets an empty project offers (#418)."""
    return [{"name": name, **example} for name, example in EXAMPLES.items()]


@router.get("/examples/{name}/{kind}")
def get_example(name: str, kind: Literal["data", "note"]) -> FileResponse:
    """An example's CSV, imported through `POST /import` like any file, or the
    note its licence asks to travel with it."""
    example = EXAMPLES.get(name)
    if example is None:
        raise _fail(404, "not_found", f"no example {name!r}.")
    filename = example["file" if kind == "data" else "note"]
    return FileResponse(EXAMPLES_DIR / filename, filename=filename, media_type="text/plain")


@router.post("/import")
def import_dataset(
    file: Annotated[UploadFile, File()],
    corrections: Annotated[str, Form()] = "{}",
    name: Annotated[str | None, Form()] = None,
    roles: Annotated[str, Form()] = "{}",
) -> Any:
    """Read the file with the user's corrections applied and record what it became.

    The array is written through the store, float64 on disk since #402, and
    the `content_hash` falls out of storing it. The `DatasetVersion` references
    that path; the index never holds values.
    """
    directory, project = _project()
    corrected = _corrections(corrections)

    with _uploaded(file) as path:
        try:
            imported = readers.read(path, corrected)
        except readers.ReaderError as error:
            raise _reader_failed(file, error) from error

        chosen = _roles(roles)
        try:
            targets, metadata, column_roles = _imported_roles(imported, chosen)
        except ProjectError as error:
            raise _fail(422, "bad_request", str(error)) from error

        try:
            array_path, content_hash = write_array(directory, imported.values)
        except ProjectError as error:
            raise _fail(500, "project_unavailable", str(error)) from error

    dataset = Dataset(
        project_id=project.project_id,
        name=name or Path(imported.source.filename).stem,
        description="",
    )
    version = DatasetVersion(
        dataset_id=dataset.dataset_id,
        version=1,
        content_hash=content_hash,
        n_samples=int(imported.values.shape[0]),
        n_variables=int(imported.values.shape[1]),
        axis=imported.axis,
        sample_ids=list(imported.sample_ids),
        targets=targets,
        metadata_columns=metadata,
        column_roles=column_roles,
        source=imported.source,
        array_path=array_path,
    )

    try:
        entry = add_dataset(directory, dataset, version)
        if read_pipeline(directory) is None:
            start_pipeline(directory, project, version)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    return _entry_json(entry)


class Exclusion(BaseModel):
    """Which rows of which version to leave out (#270)."""

    from_version_id: str
    exclude: list[int]


def _parent_version(directory: Path, dataset_id: str, version_id: str) -> DatasetVersion:
    """The version an edit starts from, or a 404 naming what is missing."""
    parent = next(
        (
            version
            for entry in read_datasets(directory)
            if str(entry.dataset.dataset_id) == dataset_id
            for version in entry.versions
            if str(version.version_id) == version_id
        ),
        None,
    )
    if parent is None:
        raise _fail(
            404,
            "not_found",
            f"dataset {dataset_id} has no version {version_id}.",
            dataset_id=dataset_id,
        )
    return parent


def _follow(directory: Path, parent: DatasetVersion, version: DatasetVersion) -> Any:
    """Move the pipeline onto `version` if it was on `parent`, and return the dataset.

    The pipeline follows only when its source is the version edited, so an
    edit made while looking at another dataset does not swap the data under
    the canvas. Undoing it is pointing the source back at the parent, which
    the pipeline's own write already does.
    """
    pipeline = read_pipeline(directory)
    if pipeline is not None:
        nodes = [
            node.model_copy(update={"version_id": version.version_id})
            if isinstance(node, SourceNode) and node.version_id == parent.version_id
            else node
            for node in pipeline.nodes
        ]
        if nodes != pipeline.nodes:
            write_pipeline(directory, pipeline.model_copy(update={"nodes": nodes}))
    entry = next(e for e in read_datasets(directory) if e.dataset.dataset_id == parent.dataset_id)
    return _entry_json(entry)


@router.post("/datasets/{dataset_id}/versions", status_code=201)
def exclude_samples(dataset_id: str, body: Exclusion) -> Any:
    """A new version without the rows named, and the pipeline moved onto it."""
    directory, _ = _project()
    parent = _parent_version(directory, dataset_id, body.from_version_id)
    try:
        version = derive_version(directory, parent, body.exclude)
    except ProjectError as error:
        raise _fail(422, "invalid_exclusion", str(error)) from error
    return _follow(directory, parent, version)


class Roles(BaseModel):
    """Which columns of which version to give which role (#371)."""

    from_version_id: str
    roles: dict[str, ColumnRole]


@router.post("/datasets/{dataset_id}/roles", status_code=201)
def change_roles(dataset_id: str, body: Roles) -> Any:
    """A new version with the columns named given their roles, and the pipeline moved onto it."""
    directory, _ = _project()
    parent = _parent_version(directory, dataset_id, body.from_version_id)
    try:
        version = derive_roles(directory, parent, body.roles)
    except ProjectError as error:
        raise _fail(422, "invalid_roles", str(error)) from error
    return _follow(directory, parent, version)


def _roles(raw: str) -> dict[str, ColumnRole]:
    """The roles field of an import (#433): column to role, as JSON."""
    try:
        roles = json.loads(raw)
    except json.JSONDecodeError as error:
        raise _fail(422, "bad_request", f"roles is not JSON: {error}") from error
    allowed = get_args(ColumnRole)
    if not isinstance(roles, dict) or any(role not in allowed for role in roles.values()):
        raise _fail(422, "bad_request", f"roles must map columns to one of {', '.join(allowed)}.")
    return roles


def _imported_roles(
    imported: readers.Imported, chosen: dict[str, ColumnRole]
) -> tuple[dict[str, list[float]], dict[str, list[str]], dict[str, Literal["class", "group"]]]:
    """An import's targets, metadata and chosen roles, with the roles picked
    in the preview applied the way a derived version applies them (#433)."""
    targets = {key: list(values) for key, values in imported.targets.items()}
    metadata = {key: list(values) for key, values in imported.metadata_columns.items()}
    unknown = sorted(set(chosen) - set(targets) - set(metadata))
    if unknown:
        raise ProjectError(
            f"the file has no column {', '.join(map(repr, unknown))}. "
            f"It has: {', '.join(sorted([*targets, *metadata])) or 'none'}."
        )
    changes = {
        name: role for name, role in chosen.items() if read_role(name, targets, metadata) != role
    }
    ids = list(imported.sample_ids) or [f"row {row + 1}" for row in range(imported.values.shape[0])]
    return apply_roles(targets, metadata, {}, ids, changes)


def _corrections(raw: str) -> dict[str, str]:
    """The corrections field, which arrives as JSON in a form part."""
    try:
        parsed = json.loads(raw or "{}")
    except ValueError as error:
        raise _fail(422, "bad_request", f"corrections is not JSON: {error}") from error
    if not isinstance(parsed, dict) or not all(isinstance(v, str) for v in parsed.values()):
        raise _fail(422, "bad_request", "corrections must be an object of strings.")
    return {str(key): str(value) for key, value in parsed.items()}


def _reader_failed(file: UploadFile, error: readers.ReaderError) -> HTTPException:
    """A file the reader refuses is a 422 with the reader's own sentence.

    Not a 500: nothing went wrong with the server. The message is the one the
    reader wrote, because it names what is wrong with the file and what to do
    about it, and replacing it with "could not read file" would throw that away.
    """
    return _fail(422, "reader_failed", str(error), file=file.filename or "upload")


class _uploaded:
    """An upload as a path on disk, removed afterwards whichever way it ends.

    The readers take a path — they read files in blocks, seek inside workbooks
    and reopen with a different encoding — so an upload has to become a real
    file before one can look at it.

    It keeps the user's own filename inside a temporary directory, rather than
    a temporary name with the right suffix, because that name is what the
    reader records in `SourceFile` and what the import screen shows. A dataset
    whose provenance says `tmpw3k1p8.csv` is a dataset with no provenance.

    The name is taken apart first: only its final component is used, so an
    upload calling itself `../../project.json` writes a file called
    `project.json` in a temporary directory and nothing else. §4.3 calls
    localhost a trust boundary.

    **Synchronous on purpose, and so are the handlers that use it** (#174).
    Reading a file at §13's envelope takes seconds of CPU and disk; in an
    `async def` handler that time was spent on the event loop, and every other
    request - the job poll included - waited behind the import. A plain `def`
    handler runs on FastAPI's thread pool, and the multipart body is already
    spooled by the time it is called, so reading `file.file` blocks nothing.
    """

    def __init__(self, file: UploadFile) -> None:
        self._file = file
        self._directory: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        name = Path(self._file.filename or "").name
        if not Path(name).suffix:
            raise _fail(
                422,
                "bad_request",
                f"{name or 'the upload'} has no file extension, so no reader claims it. "
                "The readers choose by suffix rather than by guessing at content.",
                file=name,
            )

        self._directory = tempfile.TemporaryDirectory(prefix="chemometrics-import-")
        path = Path(self._directory.name) / name
        written = 0
        try:
            with path.open("wb") as handle:
                while block := self._file.file.read(_BLOCK):
                    written += len(block)
                    if written > MAX_UPLOAD_BYTES:
                        raise _fail(
                            413,
                            "upload_too_large",
                            f"{name} is larger than the "
                            f"{MAX_UPLOAD_BYTES // 1_000_000} MB an import accepts.",
                            file=name,
                            limit_bytes=MAX_UPLOAD_BYTES,
                        )
                    handle.write(block)
        except BaseException:
            self._cleanup()
            raise
        return path

    def __exit__(self, *_: object) -> None:
        self._cleanup()

    def _cleanup(self) -> None:
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


# --- Results --------------------------------------------------------------


def results_payload(
    result: EstimatorResult,
    version: DatasetVersion,
    *,
    axis: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """What `results/{node_id}` serves: a fitted estimator, ready to draw.

    The kernel's numbers come from the executor unrounded; the sample ids and
    the variable axis come from the `DatasetVersion`, because a model does not
    know what its rows and columns were called. The shape is the one
    `tests/fixtures/contract/pca.json` publishes and the analysis screen already renders.

    **`axis` is the node's own**, from `node_axis`, because a model fitted
    under a range selection has fewer loadings than the dataset has variables.
    This used to publish `version.axis` unconditionally and say nothing: a PCA
    on a 500-1000 nm selection served 167 loadings beside a 306-value axis, so
    every peak on the loadings plot was attributed to the wrong wavelength. It
    is checked rather than trusted now — a mismatch here is silent in a way the
    spectra payload's never was.

    A split branch adds `validation`: the held-out rows of the fitted fold,
    projected through the model that never saw them. It is an addition rather
    than a change — the calibration arrays keep the lengths the fixture has, so
    a screen that ignores the new key renders exactly what it rendered before.
    """
    values = (
        [float(value) for value in version.axis.values]
        if axis is None
        else [float(value) for value in np.asarray(axis, dtype=np.float64)]
    )
    if len(values) != result.n_variables:
        raise _fail(
            500,
            "shape_mismatch",
            f"node {result.node_id!r} was fitted on {result.n_variables} variables and its "
            f"axis has {len(values)}. Every step that changes the variable count has to be "
            "in `node_axis`, and this one is not.",
            node_id=result.node_id,
        )

    payload: dict[str, Any] = {
        "node_id": result.node_id,
        "task": result.task,
        "n_components": result.n_components,
        "n_samples": result.n_samples,
        "n_variables": result.n_variables,
        "rank": result.rank,
        "samples": _samples(result.rows, version),
        "scores": result.scores,
        "loadings": {
            "axis": {
                "kind": version.axis.kind,
                "unit": version.axis.unit,
                "values": values,
            },
            "components": result.loadings,
        },
        "eigenvalues": result.eigenvalues,
        "explained_variance_ratio": result.explained_variance_ratio,
        "cumulative_explained_variance": result.cumulative_explained_variance,
        "diagnostics": {
            "hotelling_t2": result.hotelling_t2,
            "hotelling_t2_limit": result.hotelling_t2_limit,
            "spe": result.spe,
            "spe_limit": result.spe_limit,
            # Additive (#71): `null` unless the limit is outside its domain.
            "spe_limit_caveat": result.spe_limit_caveat,
            "alpha": result.alpha,
        },
    }
    if result.fold is not None:
        payload["validation"] = {
            "fold": result.fold,
            "samples": _samples(result.held_out, version),
            "scores": result.held_out_scores,
            "hotelling_t2": result.held_out_hotelling_t2,
            "spe": result.held_out_spe,
        }
        if result.task in ("regression", "classification"):
            payload["validation"]["observed"] = result.held_out_observed
            payload["validation"]["predicted"] = result.held_out_predicted
        if result.task == "classification":
            payload["validation"]["predicted_class"] = result.held_out_predicted_class
            if result.held_out_probabilities:
                payload["validation"]["probabilities"] = result.held_out_probabilities

    # A regression's own half, added rather than substituted: `scores`,
    # `loadings`, the x-variances and both diagnostics above mean the same
    # thing for both tasks, so a screen that draws those draws either. What is
    # here is what has no counterpart on a decomposition. A classification is
    # this on a dummy response (#185, `pls-da.md` §2), so it carries the same
    # block and adds `classification` beside it.
    if result.task in ("regression", "classification"):
        payload["regression"] = {
            "method": result.method or "pls",
            "target": result.target,
            "observed": result.observed,
            "predicted": result.predicted,
            # #383: each row's prediction by the fold model that did not see it;
            # empty above a split.
            "cross_validated": result.cross_validated_predicted,
            # On the node's own axis, like `loadings` — #134. Folding the
            # preprocessing back out to the raw axis is #144.
            "coefficients": result.coefficients,
            # #281: the estimator's input mean, on the node's own axis - the
            # spectrum a variable selection is marked over.
            "x_mean": result.x_mean,
            "vip": result.vip,
            "y_loadings": result.y_loadings,
            "y_explained_variance_ratio": result.y_explained_variance_ratio,
        }
        # §11: a metric that could not be computed is absent, never zero. The
        # curve is lifted out of the flat table so a screen plots it without
        # parsing key names, and the table keeps every key regardless.
        payload["metrics"] = dict(result.metrics)
        # #439: every point the executor computed, which can run past the
        # node's own `A`; `chosen` below says which one the node is at.
        payload["rmsecv_curve"] = [
            result.metrics[key]
            for key in (f"rmsecv_a{a}" for a in range(1, CURVE_LIMIT + 1))
            if key in result.metrics
        ]
        # §15 (#373): the same curve against its named parameter, the shape
        # every model's curve takes - components here, a penalty or C for
        # the models tuned by one. `chosen` is the value the node was fitted
        # with; the curve's minimum is reported beside it, never adopted.
        if payload["rmsecv_curve"]:
            # opls.md section 4: OPLS's curve is over its orthogonal components,
            # 0 to A - 1, the same numbers as PLS1's over 1 to A.
            opls = result.method in ("opls", "oplsda")
            payload["tuning_curve"] = {
                "parameter": "orthogonal components" if opls else "components",
                "metric": "rmsecv",
                "values": [a - opls for a in range(1, len(payload["rmsecv_curve"]) + 1)],
                "scores": payload["rmsecv_curve"],
                "log": False,
                "chosen": result.n_components - 1 if opls else result.n_components,
            }
        elif result.tuning:
            payload["tuning_curve"] = result.tuning
        if result.s_plot:
            # opls.md section 8 (#379): an OPLS-DA's S-plot, on the node's axis.
            payload["s_plot"] = result.s_plot
    if result.simca:
        # simca.md section 5: no single X model and no confusion matrix, so
        # its own block - the class models' sizes and limits and, per set, the
        # acceptance table, its per-class reading and the reduced distances.
        payload["simca"] = {
            "class_column": result.target,
            "classes": result.classes,
            "models": [
                {
                    name: model[name]
                    for name in ("class", "n_samples", "t2_limit", "q_limit", "spe_limit_caveat")
                }
                for model in result.simca["models"]
            ],
            "sets": {
                name: {
                    "table": one["table"],
                    "none": one["none"],
                    "sizes": one["sizes"],
                    "class_metrics": simca_class_metrics(one["table"], one["sizes"]),
                    "samples": _samples(one["rows"], version),
                    "distances": one["distances"],
                }
                for name, one in result.simca["sets"].items()
            },
        }
        payload["metrics"] = dict(result.metrics)
        return payload
    if result.task == "classification":
        payload["classification"] = {
            "class_column": result.target,
            "classes": result.classes,
            "predicted_class": result.predicted_class,
            # #436: each calibration row's own class, as a code into `classes`,
            # so Scores can colour by it; null for a label the model never saw.
            "observed_class": _observed_class(result, version),
            "confusion": result.confusion,
            # classification.md section 4: derived from each set's matrix, not
            # stored, so the table cannot disagree with it.
            "class_metrics": {
                name: class_metrics(matrix) for name, matrix in result.confusion.items()
            },
        }
        if result.probabilities:
            # logistic-regression.md section 4 (#380): n x K, columns in class order.
            payload["classification"]["probabilities"] = result.probabilities
    return payload


def diagnosed(result: EstimatorResult) -> bool:
    """`outliers.md` section 1: PCA, PLS and PCR on their own model, and since
    #335 PLS-DA, LDA, kNN and SVM class by class (section 8). SIMCA's class models
    are its decision, not a diagnostic."""
    return result.task == "decomposition" or result.method in ("pls", "pcr", *CLASSWISE)


#: `outliers.md` section 8: the classifiers diagnosed against their own class.
CLASSWISE = ("plsda", "lda", "knn", "svm")


def outliers_payload(result: EstimatorResult, version: DatasetVersion) -> dict[str, Any]:
    """`outliers.md`'s diagnostics for one result, served on their own (#314).

    Not part of `results_payload`: the robust distance is a FastMCD search,
    about a second at 3,000 samples, and every tab that opens a result waited
    on it. Only the outlier row asks for this, and the rest of the tab draws
    without it.
    """
    block = _outliers(result)
    # #279: the version these rows are rows of, so an exclusion from the
    # flags table is made against exactly the version the table was drawn
    # from - never against wherever the source has moved since.
    block["dataset_id"] = str(version.dataset_id)
    block["version_id"] = str(version.version_id)
    return block


def _outliers(result: EstimatorResult) -> dict[str, Any]:
    """`outliers.md`'s three diagnostics on the calibration rows, and the
    flags table (section 5) naming every rule each listed sample breaks.

    A diagnostic that cannot be computed is `null` with the kernel's sentence
    beside it, as a metric that cannot be is absent rather than zero.
    """
    scores = np.asarray(result.scores, dtype=np.float64)
    n, a = result.n_samples, result.n_components
    caveats: dict[str, str] = {}

    def attempt(name: str, compute: Callable[[], NDArray[np.float64]]) -> list[float | None] | None:
        try:
            values = compute()
        except ValueError as error:
            caveats[name] = str(error)
            return None
        return [None if np.isnan(value) else float(value) for value in values]

    hat = attempt("leverage", lambda: outliers.leverage(scores))
    residuals = None
    if result.task == "regression" and hat is not None:
        residuals = attempt(
            "residual",
            lambda: outliers.studentised_residuals(
                np.subtract(result.observed, result.predicted), np.asarray(hat, dtype=float), a
            ),
        )
    robust = attempt(
        "robust", lambda: _robust_distances(result.key, scores.tobytes(), scores.shape[1])
    )

    limits = {
        "t2": result.hotelling_t2_limit,
        "q": result.spe_limit,
        "leverage": outliers.leverage_limit(n, a),
        "residual": outliers.RESIDUAL_LIMIT,
        "robust": outliers.robust_distance_limit(a),
    }
    columns: dict[str, list[float | None] | None] = {
        "t2": list(result.hotelling_t2),
        "q": list(result.spe),
        "leverage": hat,
        "residual": [None if v is None else abs(v) for v in residuals] if residuals else None,
        "robust": robust,
    }
    flags = _flags(n, columns, {rule: [value] * n for rule, value in limits.items()})
    return {
        "leverage": hat,
        "studentised_residuals": residuals,
        "robust_distance": robust,
        "limits": limits,
        "caveats": caveats,
        "flags": flags,
    }


def _flags(
    n: int,
    columns: dict[str, list[float | None] | None],
    limits: dict[str, list[float]],
) -> list[dict[str, Any]]:
    """`outliers.md` section 5: every sample that breaks a rule, the rules it
    breaks and how many, most rules first (#335) and by row within a count."""
    flags = []
    for index in range(n):
        rules = [
            rule
            for rule, values in columns.items()
            if values is not None
            and values[index] is not None
            and values[index] > limits[rule][index]  # type: ignore[operator]
        ]
        if rules:
            flags.append({"index": index, "rules": rules, "n_rules": len(rules)})
    return sorted(flags, key=lambda flag: (-flag["n_rules"], flag["index"]))


def classwise_payload(
    result: EstimatorResult, matrix: NDArray[np.float64], version: DatasetVersion
) -> dict[str, Any]:
    """`outliers.md` section 8 (#335): a classifier's samples, each against
    its own class's PCA on the estimator's input. The same keys as a PCA's
    block, so the flags table reads both; `classwise` carries what has a
    limit per class, which the influence plot draws as ratios to it."""
    labels = [str(label) for label in version.metadata_columns[result.target or ""]]
    codes = np.asarray([result.classes.index(label) for label in labels])
    rows = np.asarray(result.rows, dtype=np.intp)
    found = outliers.class_diagnostics(matrix[rows], codes[rows], result.n_components, result.alpha)

    def listed(values: NDArray[np.float64]) -> list[float]:
        return [float(value) for value in values]

    columns: dict[str, list[float | None] | None] = {
        "t2": list(listed(found.t2)),
        "q": list(listed(found.q)),
        "leverage": list(listed(found.leverage)),
    }
    limits = {
        "t2": listed(found.t2_limit),
        "q": listed(found.q_limit),
        "leverage": listed(found.leverage_limit),
    }
    return {
        "leverage": list(listed(found.leverage)),
        "studentised_residuals": None,
        "robust_distance": None,
        # The flags table reads one number per rule; per class there are several.
        "limits": {},
        "caveats": {},
        "flags": _flags(len(rows), columns, limits),
        "classwise": {
            "classes": result.classes,
            "class_of": [int(code) for code in codes[rows]],
            "n_components": found.n_components,
            "t2": columns["t2"],
            "t2_limit": limits["t2"],
            "q": columns["q"],
            "q_limit": limits["q"],
            "leverage_limit": limits["leverage"],
        },
        "dataset_id": str(version.dataset_id),
        "version_id": str(version.version_id),
    }


@functools.lru_cache(maxsize=32)
def _robust_distances(key: str, scores: bytes, n_components: int) -> NDArray[np.float64]:
    """FastMCD costs about 0.3 s on Tecator's scores, and a result under one
    key never changes, so the analysis screen's refetches reuse it. The scores'
    bytes are in the key too, so a cache can never answer for other numbers."""
    # ponytail: per-process memo; vectorise the 500 starts if a first view is too slow.
    values = np.frombuffer(scores, dtype=np.float64).reshape(-1, n_components)
    return outliers.min_cov_det(values).distances


#: No curve is longer than this; the executor's ceiling or a node's own `A`.
CURVE_LIMIT = 200


def _observed_class(result: EstimatorResult, version: DatasetVersion) -> list[int | None]:
    """Each calibration row's class as a code into `result.classes` (#436)."""
    column = result.target or ""
    labels = version.metadata_columns.get(column) or [
        class_label(value) for value in version.targets.get(column, [])
    ]
    code = {name: index for index, name in enumerate(result.classes)}
    return [code.get(labels[row]) if row < len(labels) else None for row in result.rows]


def _samples(rows: list[int], version: DatasetVersion) -> list[dict[str, Any]]:
    """Row indices with the ids the dataset gave them, or none if it gave none."""
    ids = version.sample_ids
    return [
        {"index": row, "sample_id": ids[row] if row < len(ids) else f"row {row}"} for row in rows
    ]


# --- Validation -----------------------------------------------------------


#: A node this build cannot fit. Not a `checks.py` code, because that module
#: catches mistakes whose symptom is a plausible result and this is not one:
#: the recipe is right and the application is short. #136.
ESTIMATOR_NOT_FITTED = "estimator_not_fitted"


def _not_fitted(pipeline: Pipeline) -> list[PipelineWarning]:
    """The estimator nodes a run will skip, said before the run rather than after.

    **Deliberately not in `checks.py`.** That module's contract is written at
    the top of it — every warning there catches a mistake whose symptom is a
    plausible result, and has a document behind it saying what the consequence
    is. This is neither. Nothing is wrong with the recipe; the build has no
    kernel for part of it, which is a fact about the application. Filing it
    under "what is wrong with your pipeline" would blame the user for #142.

    What made this worth saying at all: a PLS node validated clean, the run
    reported `succeeded` and `"Done"`, and the node was left `not_run` — which
    is the same state it has before it has ever been run. Nothing anywhere
    distinguished "not yet" from "never will be", though `Run.pending_estimators`
    had named it the whole time.
    """
    return [
        PipelineWarning(
            code=ESTIMATOR_NOT_FITTED,
            node_id=node.id,
            message=(
                f"{node.spec.kind!r} at {node.id!r} has no kernel in this build and will not "
                "be fitted. The run will report success and this node will stay unrun; every "
                "other node is unaffected."
            ),
            severity="info",
        )
        for node in pipeline.nodes
        if node.type == "estimator" and not has_kernel(node.spec)
    ]


def validation_payload(pipeline: Pipeline) -> dict[str, Any]:
    """What `pipelines/{id}/validate` answers, computed rather than constant.

    The Phase 1.1 envelope was published as a GUESS — `{"valid", "problems"}`,
    with `problems` a list of sentences — and the screen renders `problems`
    joined together when `valid` is false. Both are kept exactly, so no screen
    changes, and the structured form is added alongside under `warnings`, where
    a canvas that wants to point at the node can find its id.

    `valid` therefore means "there is nothing to tell you" rather than "this
    will run". Everything here runs: `checks.py` warns and never blocks, and
    reporting `valid: true` while holding a warning would mean the screen said
    "valid" and dropped the sentence.
    """
    # Two sources, one list: what is wrong with the recipe (`checks.py`) and
    # what this build cannot run (#136). A screen tells them apart by `code`
    # and by `severity`, which is why both are on the wire.
    warnings = [*check_pipeline(pipeline), *_not_fitted(pipeline)]
    return {
        "pipeline_id": str(pipeline.pipeline_id),
        "valid": not warnings,
        "problems": [warning.message for warning in warnings],
        "warnings": [
            {
                "code": warning.code,
                "node_id": warning.node_id,
                "related": list(warning.related),
                "severity": warning.severity,
                "message": warning.message,
            }
            for warning in warnings
        ],
    }


# --- Spectra --------------------------------------------------------------


def decimate(
    values: NDArray[np.float64], axis: NDArray[np.float64], *, max_points: int = MAX_POINTS
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Which variable indices survive, per bucket, preserving peaks.

    **Min and max per bucket, never a plain stride.** A stride keeps every
    `k`-th point and drops whatever falls between, so a peak one or two
    channels wide appears at one zoom level and vanishes at the next — which is
    the flicker §13's "preserves the visible shape" is about. Taking each
    bucket's extremes keeps the envelope of the signal at every zoom, so a
    peak's *height* survives even when its exact position is rounded to the
    bucket.

    Two indices come out of each bucket, in the order they occur in the data,
    so the drawn line goes up and down as the real one does. A bucket whose
    extremes are the same sample yields that sample twice, which keeps every
    trace the same length as the axis and costs one duplicated point.

    Returns the indices and the axis values at them. Below the budget the axis
    is returned whole and nothing is decided about it.
    """
    n_variables = values.shape[1]
    if n_variables <= max_points:
        kept = np.arange(n_variables, dtype=np.intp)
        return kept, axis[kept]

    # Two points per bucket, so the bucket count is half the budget.
    buckets = np.array_split(np.arange(n_variables, dtype=np.intp), max_points // 2)
    # The extremes are taken over the mean spectrum rather than per trace: the
    # axis is shared by every trace in the payload, and a per-trace axis would
    # mean the payload carried one x array per spectrum.
    profile = values.mean(axis=0)

    kept_list: list[int] = []
    for bucket in buckets:
        if bucket.size == 0:
            continue
        window = profile[bucket]
        low, high = int(bucket[int(window.argmin())]), int(bucket[int(window.argmax())])
        kept_list.extend(sorted((low, high)))
    kept = np.asarray(kept_list, dtype=np.intp)
    return kept, axis[kept]


def _preprocess_chain(pipeline: Pipeline, node_id: NodeId) -> tuple[list[PipelineNode], NodeId]:
    """The preprocess nodes from the source down to `node_id`, and the source's id."""
    by_id = {node.id: node for node in pipeline.nodes}
    chain: list[PipelineNode] = []
    current = node_id
    while True:
        node = by_id[current]
        if node.type == "preprocess":
            chain.append(node)
        if not node.inputs:
            return list(reversed(chain)), node.id
        current = node.inputs[0]


def _fit_chain(
    chain: list[PipelineNode],
    values: NDArray[np.float64],
    rows: NDArray[np.intp],
    version: DatasetVersion,
) -> tuple[list[preprocessing.Transformer], NDArray[np.float64]]:
    """Fit each step of `chain` on `rows` of its input and transform every row."""
    axis = np.asarray(version.axis.values, dtype=np.float64)
    transformers: list[preprocessing.Transformer] = []
    for node in chain:
        assert node.type == "preprocess"
        transformer = preprocessing.from_spec(node.step, axis=axis)
        transformer.fit(values[rows])
        values = transformer.transform(values)
        if isinstance(transformer, preprocessing.Selection):
            axis = transformer.selected_axis()
        transformers.append(transformer)
    return transformers, values


def folded_coefficients(
    directory: Path,
    pipeline: Pipeline,
    node_id: NodeId,
    version: DatasetVersion,
    result: EstimatorResult,
) -> dict[str, Any]:
    """A regression's coefficients against the dataset's own axis (#144).

    `PROPOSAL.md` §9 promises a portable model — a coefficient vector and a
    NumPy-only snippet — and `result.coefficients` is not that: it is `b` on
    whatever the last preprocessing node produced. `regression.py` already does
    the arithmetic, by measuring the chain rather than restating its rules. What
    it needs is the **fitted** chain, and the executor has none to give:
    `_transform` builds a transformer, uses it and drops it, and a node whose
    key hits the cache never builds one at all.

    **So the chain is refitted here, from the recipe.** That is #134's shape
    again, and for the same reason: a pure function of the pipeline and the
    stored source array cannot disagree with the cache, cannot move a content
    hash, and works identically whether the run was hot or cold. Keeping the
    transformers beside the cached arrays would put a second thing there that
    has to stay consistent with them, which `executor.py:5-8` refuses.

    **The estimator's own centring is folded in too.** `_pls` centres `X` by the
    fit rows' mean, which is not a pipeline node and so is not in the measured
    chain; since #211 the result records it, and a result stored before that
    falls back to recomputing it from the refitted chain. Since the model
    computes `(chain(X) - x̄)·b + ȳ` and the helper
    returns an intercept of `y_mean + offset·b`, passing `ȳ - x̄·b` as `y_mean`
    puts it exactly where it belongs.
    """
    if not result.coefficients:
        # #377: an SVR predicts from its support vectors through a kernel,
        # which is not a coefficient vector on any axis.
        return {
            "node_id": node_id,
            "available": False,
            "reason": "This model has no coefficient vector: it predicts from its support "
            "vectors through a kernel, so there is nothing to fold.",
        }
    chain, source_id = _preprocess_chain(pipeline, node_id)
    if source_id not in {node.id for node in pipeline.nodes}:  # pragma: no cover - defensive
        raise _fail(404, "not_found", f"node {node_id!r} has no source above it.", node_id=node_id)

    try:
        values = read_array(directory, version.array_path)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error

    # The rows the model was fitted on - every row since #330, fold zero's
    # training rows on a result stored before it - so the parameters folded
    # here are the parameters the coefficients were produced with.
    rows = np.asarray(result.rows, dtype=np.intp)

    transformers, values = _fit_chain(chain, values, rows, version)

    # The estimator's own centring, as it recorded it (#211). This used to be
    # recomputed from the refitted chain - the same number when the chain is
    # the same, and one more thing that had to stay in step with the model.
    observed = np.asarray(result.observed, dtype=np.float64)
    x_mean = (
        np.asarray(result.x_mean, dtype=np.float64) if result.x_mean else values[rows].mean(axis=0)
    )
    coefficients = np.asarray(result.coefficients, dtype=np.float64)

    try:
        folded, intercept = coefficients_original_units(
            coefficients,
            transformers,
            n_variables=version.n_variables,
            y_mean=float(observed.mean()) - float(x_mean @ coefficients),
        )
    except ValueError as error:
        # §7's "says so when it is not available". Not an error: a chain with an
        # SNV in it genuinely has no fixed linear map, and the honest answer is
        # the sentence naming the step rather than an approximation.
        return {"node_id": node_id, "available": False, "reason": str(error)}

    return {
        "node_id": node_id,
        "available": True,
        "target": result.target,
        "intercept": float(intercept),
        "coefficients": [float(value) for value in folded],
        "axis": {
            "kind": version.axis.kind,
            "unit": version.axis.unit,
            "values": [float(value) for value in version.axis.values],
        },
    }


def contributions_payload(
    result: EstimatorResult,
    matrix: NDArray[np.float64],
    sample: int,
    version: DatasetVersion,
    axis: NDArray[np.float64],
) -> dict[str, Any]:
    """Which variables put one sample where the diagnostics show it (#186).

    `pca.md` §7 and §8: signed `T²` contributions summing to the sample's `T²`,
    and the residual with its squares summing to its SPE. Computed here from the
    stored result's rotations and loadings and the stored input row - nothing
    is refitted, and the totals returned are these sums, so a reader can check
    them against the diagnostics panel's numbers.

    A regression or classification centred its rows by the fit rows' mean
    inside the estimator (`pls-regression.md` §3), which no node did; the same
    centring is applied to the row here, so the row is the one the model saw.
    """
    if not result.rotations:
        raise _fail(
            409,
            "rerun_needed",
            f"node {result.node_id!r} was fitted before its rotations were kept with the "
            "result, so contributions cannot be computed from it. Run the pipeline again.",
            node_id=result.node_id,
        )
    if not 0 <= sample < matrix.shape[0]:
        raise _fail(
            404,
            "not_found",
            f"node {result.node_id!r} has {matrix.shape[0]} samples and was asked for {sample}.",
            node_id=result.node_id,
        )
    row = matrix[sample]
    if result.task in ("regression", "classification"):
        row = row - matrix[result.rows].mean(axis=0)

    rotations = np.asarray(result.rotations, dtype=np.float64).T
    loadings = np.asarray(result.loadings, dtype=np.float64).T
    t2 = t2_contributions(row, rotations, result.eigenvalues)
    residual, spe = spe_contributions(row, rotations, loadings)
    return {
        "node_id": result.node_id,
        "sample": _samples([sample], version)[0],
        "axis": {
            "kind": version.axis.kind,
            "unit": version.axis.unit,
            "values": [float(value) for value in axis],
        },
        "hotelling_t2": {"total": float(t2.sum()), "contributions": _values(t2)},
        "spe": {
            "total": float(spe.sum()),
            "residual": _values(residual),
            "contributions": _values(spe),
        },
    }


def _values(array: NDArray[np.float64]) -> list[float]:
    return [float(value) for value in array]


def spectra_payload(
    node_id: str,
    values: NDArray[np.float64],
    version: DatasetVersion,
    *,
    axis: NDArray[np.float64] | None = None,
    label: str | None = None,
    ordinate: str = "Absorbance",
    highlight: Sequence[int] = (),
    max_traces: int = MAX_TRACES,
    max_points: int = MAX_POINTS,
) -> dict[str, Any]:
    """One spectra plot's worth of data, decimated for the wire.

    The shape is the one `tests/fixtures/contract/spectra.json` publishes and the plot
    screen already renders: a shared axis, individually drawn traces, and a
    band when there are more spectra than the cap. `highlighted` is added
    beside them for §13's "selected or highlighted spectra are drawn at full
    resolution", and carries its own full axis because that is what full
    resolution means. A screen that ignores the key renders what it rendered
    before.

    The band is taken over **every** spectrum rather than over the undrawn
    remainder: it describes the distribution, and leaving out the drawn ones
    would make it describe a subset nobody asked about.
    """
    # `axis` is the node's own, from `node_axis`. It falls back to the
    # dataset's for a caller that has no pipeline to hand — which is every
    # caller that draws the source node, where the two are the same thing.
    axis = (
        np.asarray(version.axis.values, dtype=np.float64)
        if axis is None
        else np.asarray(axis, dtype=np.float64)
    )
    n_spectra, n_variables = values.shape
    if axis.size != n_variables:
        raise _fail(
            500,
            "shape_mismatch",
            f"node {node_id!r} produced {n_variables} variables and its axis has "
            f"{axis.size}. Every step that changes the variable count has to be in "
            "`node_axis`, and this one is not.",
            node_id=node_id,
        )

    kept, kept_axis = decimate(values, axis, max_points=max_points)
    banded = n_spectra > max_traces
    # An evenly spaced subset, so the drawn traces span the set rather than
    # showing its first sixty samples.
    drawn = (
        np.linspace(0, n_spectra - 1, max_traces).round().astype(int)
        if banded
        else np.arange(n_spectra)
    )

    payload: dict[str, Any] = {
        "node_id": node_id,
        "label": label or node_id,
        "axis": {
            "kind": version.axis.kind,
            "unit": version.axis.unit,
            "values": [float(value) for value in kept_axis],
        },
        "ordinate": {"label": ordinate},
        "n_spectra": int(n_spectra),
        "decimation": {
            "variables_total": int(n_variables),
            "variables_kept": int(kept.size),
            "traces_total": int(n_spectra),
            "traces_drawn": int(drawn.size),
            "banded": banded,
        },
        "traces": [_trace(int(i), values[i, kept], version) for i in drawn],
    }
    if banded:
        window = values[:, kept]
        lower, median, upper = np.percentile(window, (5, 50, 95), axis=0)
        payload["band"] = {
            "n_spectra": int(n_spectra),
            "y_lower": [float(value) for value in lower],
            "y_median": [float(value) for value in median],
            "y_upper": [float(value) for value in upper],
        }
    if highlight:
        rows = sorted({int(row) for row in highlight})
        unknown = [row for row in rows if not 0 <= row < n_spectra]
        if unknown:
            raise _fail(
                404,
                "not_found",
                f"node {node_id!r} has {n_spectra} spectra and was asked for {unknown}.",
                node_id=node_id,
            )
        payload["highlighted"] = {
            "axis": {"values": [float(value) for value in axis]},
            "traces": [_trace(row, values[row], version) for row in rows],
        }
    return payload


def _trace(index: int, y: NDArray[np.float64], version: DatasetVersion) -> dict[str, Any]:
    ids = version.sample_ids
    return {
        "index": index,
        "sample_id": ids[index] if index < len(ids) else f"row {index}",
        "y": [float(value) for value in y],
    }


# --- Pipelines ------------------------------------------------------------


def _current_pipeline(directory: Path) -> Pipeline:
    pipeline = read_pipeline(directory)
    if pipeline is None:
        raise _fail(
            404,
            "not_found",
            "This project has no pipeline yet. Import a dataset, and one is started for it.",
        )
    return pipeline


@router.get("/pipelines/{pipeline_id}")
def get_pipeline(pipeline_id: str) -> Any:
    """The project's pipeline. `current` is the id the frontend has always used."""
    directory, _ = _project()
    pipeline = _current_pipeline(directory)
    if pipeline_id not in ("current", str(pipeline.pipeline_id)):
        raise _fail(404, "not_found", f"no pipeline {pipeline_id}.", pipeline_id=pipeline_id)
    return json.loads(pipeline.model_dump_json())


@router.get("/pipelines/{pipeline_id}/state")
def get_pipeline_state(pipeline_id: str) -> Any:
    """Which nodes have a current result, which are running, and where they sit.

    Derived, never stored: a node is `complete` because its output is on disk
    under its own key, and `not_run` because it is not. That is #83's staleness
    rule read back rather than a second flag kept beside the graph — a flag can
    disagree with the arrays, and this cannot.

    The layout *is* stored, in its own file outside `Pipeline.content_hash()`,
    because where a node sits is not something the arrays can imply.
    """
    directory, _ = _project()
    pipeline = _current_pipeline(directory)
    version = _current_version(directory, pipeline)

    present = stored(directory, pipeline, version) if version is not None else {}
    running = _running_job(str(pipeline.pipeline_id))
    failed = _failed_job(str(pipeline.pipeline_id))
    states: dict[str, dict[str, Any]] = {}
    for node in pipeline.nodes:
        states[node.id] = _node_state(node, present, running, failed)

    return {
        "pipeline_id": str(pipeline.pipeline_id),
        "nodes": states,
        "layout": _layout(directory, pipeline),
    }


class PipelineWrite(BaseModel):
    """What a client may change about a pipeline: its recipe, and its name.

    Identity is not in the body. `pipeline_id`, `project_id` and `created_at`
    belong to the server, and a client that could send them could rename one
    pipeline into another - so they are taken from the stored record and the
    body carries only what the canvas can actually edit.

    Layout is not here either, and deliberately: where a node sits lives in its
    own file outside `Pipeline.content_hash()`, so that moving a node cannot
    invalidate an executor cache entry. Folding coordinates into this body
    would undo that in one line.
    """

    nodes: list[PipelineNode]
    name: str | None = None


@router.put("/pipelines/{pipeline_id}")
def put_pipeline(pipeline_id: str, body: PipelineWrite) -> Any:
    """Replace the pipeline's node list with the one sent.

    **The whole list, not a patch.** One project holds one pipeline and one
    user edits it, so last-write-wins needs no conflict rules, and the canvas
    already holds the entire graph it is drawing - sending a diff would mean
    inventing an operation language for a problem nobody has yet.

    **Nothing here writes staleness.** A node's cache key is its own JSON
    chained through its inputs' keys, so editing a node changes its key and its
    descendants' and nothing else's; the arrays that no longer match simply
    stop being found, and `pipelines/{id}/state` reports those nodes as
    `not_run` because they are. A stale flag written beside the graph could
    disagree with the arrays. This cannot.
    """
    directory, _ = _project()
    existing = _current_pipeline(directory)
    if pipeline_id not in ("current", str(existing.pipeline_id)):
        raise _fail(404, "not_found", f"no pipeline {pipeline_id}.", pipeline_id=pipeline_id)

    updated = _replaced(existing, body)

    # A source node naming a dataset this project does not hold would be
    # accepted by the schema and then fail at run time with nothing to point
    # at. §4.3 makes this a trust boundary; refuse it where it is written.
    if _current_version(directory, updated) is None:
        raise _fail(
            422,
            "invalid_pipeline",
            "the pipeline's source node names a dataset version this project does not hold. "
            "Point it at a dataset in the outline, or import the file again.",
        )

    # #429: a source moved onto another version keeps every step below it, so
    # a step naming a column the new version lacks would fail only at run
    # time. Refused here, naming the column and the step. Only on a move: a
    # pipeline already on its version is the executor's to judge.
    version = _current_version(directory, updated)
    if version is not None and version != _current_version(directory, existing):
        missing = _missing_columns(updated, version)
        if missing:
            node_id, column = missing[0]
            raise _fail(
                422,
                "invalid_pipeline",
                f"version {version.version} has no column {column!r}, which step "
                f"{node_id!r} uses. Choose a version that has it, or change the step first.",
                node=node_id,
                column=column,
            )

    try:
        write_pipeline(directory, updated)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    return json.loads(updated.model_dump_json())


_COLUMN_FIELDS = ("target", "class_column", "stratify_by", "group_by")


def _missing_columns(pipeline: Pipeline, version: DatasetVersion) -> list[tuple[str, str]]:
    """(node, column) for each column a step names that `version` does not hold."""
    held = set(version.targets) | set(version.metadata_columns)

    def named(value: Any) -> list[str]:
        if isinstance(value, dict):
            return [
                found
                for key, inner in value.items()
                for found in (
                    [inner] if key in _COLUMN_FIELDS and isinstance(inner, str) else named(inner)
                )
            ]
        if isinstance(value, list):
            return [found for inner in value for found in named(inner)]
        return []

    return [
        (node.id, column)
        for node in pipeline.nodes
        if not isinstance(node, SourceNode)
        for column in named(node.model_dump(mode="json"))
        if column not in held
    ]


class Position(BaseModel):
    """One node's place on the canvas.

    Typed rather than a bare dict so a coordinate that is not a number is
    refused at the boundary, where the message can say which node and which
    field - `write_layout` would coerce it and store something undrawable.
    """

    x: float
    y: float


class LayoutWrite(BaseModel):
    """Where the canvas put each node.

    Its own body and its own endpoint, for the reason `PipelineWrite` gives for
    not carrying it: a position lives outside `Pipeline.content_hash()` so that
    moving a node cannot invalidate an executor cache entry, and a field on the
    recipe's body would undo that in one line. Separate table, separate route,
    separate write.
    """

    layout: dict[str, Position]


@router.put("/pipelines/{pipeline_id}/layout")
def put_layout(pipeline_id: str, body: LayoutWrite) -> Any:
    """Replace the stored layout with the one sent.

    **The whole map, not a patch**, for the same reason `put_pipeline` takes
    the whole node list: one project holds one pipeline and one person moves
    its nodes, so last-write-wins needs no conflict rules and the canvas
    already knows where everything is.

    **A position for a node that is not in the pipeline is dropped, not
    refused.** The canvas and the recipe are written by two different requests,
    so a drag can land after another tab has deleted the node it moved; a 422
    there would be an error message about a race the user cannot see. Dropping
    is also the only garbage collection in this codebase that costs nothing -
    a removed node's coordinates go with it rather than accumulating in a table
    nobody prunes.
    """
    directory, _ = _project()
    pipeline = _current_pipeline(directory)
    if pipeline_id not in ("current", str(pipeline.pipeline_id)):
        raise _fail(404, "not_found", f"no pipeline {pipeline_id}.", pipeline_id=pipeline_id)

    known = {node.id for node in pipeline.nodes}
    placed = {
        node_id: {"x": float(place.x), "y": float(place.y)}
        for node_id, place in body.layout.items()
        if node_id in known
    }
    try:
        write_layout(directory, placed)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    return {"pipeline_id": str(pipeline.pipeline_id), "layout": placed}


def _replaced(existing: Pipeline, body: PipelineWrite) -> Pipeline:
    """The stored pipeline with the client's recipe, validated as a whole.

    Constructed rather than `model_copy(update=...)`, which does not re-run
    validators: the DAG rules - unique ids, known inputs, at least one source,
    no cycles - are on `Pipeline` itself, and a copy would skip them.
    """
    try:
        replaced = Pipeline(
            pipeline_id=existing.pipeline_id,
            project_id=existing.project_id,
            name=body.name or existing.name,
            nodes=body.nodes,
            created_at=existing.created_at,
        )
    except ValidationError as error:
        first = error.errors()[0]
        raise _fail(
            422,
            "invalid_pipeline",
            str(first.get("msg", "the pipeline is not valid")),
            field=".".join(str(part) for part in first["loc"]),
        ) from error
    if below := replaced.estimator_inputs():
        node_id, estimator = below[0]
        raise _fail(
            422,
            "invalid_pipeline",
            f"node {node_id!r} takes its input from {estimator!r}, which is an estimator: it "
            "produces a model, not spectra, so nothing can follow it. Connect "
            f"{node_id!r} to the step above {estimator!r} instead.",
            node_id=node_id,
        )
    return replaced


@router.post("/pipelines/{pipeline_id}/validate")
def validate_pipeline(pipeline_id: str, body: PipelineWrite | None = None) -> Any:
    """Check the stored pipeline, or the recipe in the body if one is sent.

    The body is what the canvas is drawing, unsaved edits and drafts included
    (#175). Validating the stored pipeline while the screen showed three draft
    steps reported "valid" about a graph the user was not looking at. Nothing
    is written either way.
    """
    directory, _ = _project()
    pipeline = _current_pipeline(directory)
    return validation_payload(pipeline if body is None else _replaced(pipeline, body))


def _node_state(
    node: PipelineNode, present: dict[NodeId, str], running: Job | None, failed: Job | None = None
) -> dict[str, Any]:
    if running is not None:
        if running.node_id == node.id:
            return {"state": "running", "progress": running.progress}
        if node.id not in present:
            return {"state": "queued"}
    # A run that failed names the node it failed on, and that node carries the
    # cause. Without this the canvas showed a failed run as a graph of nodes
    # that merely never ran, and the artboard's `failed` encoding - the left
    # stripe and the footer - was a state only the fixture could produce.
    if failed is not None and failed.node_id == node.id:
        return {"state": "failed", "message": failed.message}
    if node.id not in present:
        return {"state": "not_run" if running is None else "queued"}
    return {"state": "complete"}


def _layout(directory: Path, pipeline: Pipeline) -> dict[str, dict[str, float]]:
    """Where each node sits, generated for any node the canvas has not placed.

    Generated rather than left empty because a graph with every node at the
    origin is unreadable, and the canvas has no way to send a layout back yet.
    Anything already stored wins, so a node the user has moved stays moved.
    """
    stored_layout = read_layout(directory)
    by_id = {node.id: node for node in pipeline.nodes}

    depth: dict[str, int] = {}

    def depth_of(node_id: str) -> int:
        if node_id in depth:
            return depth[node_id]
        inputs = by_id[node_id].inputs
        depth[node_id] = 0 if not inputs else 1 + max(depth_of(parent) for parent in inputs)
        return depth[node_id]

    rows: dict[int, int] = {}
    layout: dict[str, dict[str, float]] = {}
    for node in pipeline.nodes:
        if node.id in stored_layout:
            layout[node.id] = stored_layout[node.id]
            continue
        column = depth_of(node.id)
        row = rows.get(column, 0)
        rows[column] = row + 1
        layout[node.id] = {
            "x": float(40 + column * _LAYOUT_STEP_X),
            "y": float(40 + row * _LAYOUT_STEP_Y),
        }
    return layout


# --- Experiments and jobs -------------------------------------------------


def experiment_row(experiment: Experiment) -> dict[str, Any]:
    """One line of the history: what a row in the outline needs, and no more.

    The whole record - the pipeline snapshot, the resolved splits, the
    environment - stays behind `experiments/{id}`, because a list of thirty
    runs each carrying a ten-fold split's index sets is megabytes to draw a
    list of thirty names. The pipeline is represented by its content hash,
    which is the thing `design/data-model.md` says the model exists to make
    comparable, and by how many nodes it had.
    """
    metrics = experiment.metrics
    return {
        "experiment_id": str(experiment.experiment_id),
        "name": experiment.name,
        "number": experiment.number,
        "status": experiment.status.value,
        "started_at": experiment.started_at.isoformat() if experiment.started_at else None,
        "finished_at": experiment.finished_at.isoformat() if experiment.finished_at else None,
        "pipeline_hash": experiment.pipeline_hash,
        "n_nodes": len(experiment.pipeline_snapshot.nodes),
        "dataset_version_id": str(experiment.dataset_version_id),
        "error": experiment.error,
        # §11: absent, never zero. A decomposition fills neither of these and a
        # screen renders `null` as an em dash.
        "metrics": None
        if metrics is None
        else {
            "rmsecv": metrics.rmsecv,
            "q2": metrics.q2,
            "accuracy": metrics.accuracy,
            "explained_variance": (
                metrics.explained_variance[0] if metrics.explained_variance else None
            ),
        },
    }


@router.get("/experiments")
def list_experiments() -> Any:
    """Every run this project has recorded, newest first (#209).

    A bare list, as the other list endpoints serve: `api.py`'s note on deferred
    pagination applies - a project's runs are tens, and fixing the shape of an
    answer before there is a question is what that note refuses.
    """
    directory, _ = _project()
    try:
        return [experiment_row(experiment) for experiment in read_experiments(directory)]
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> Any:
    # `current` is the newest and an id is looked up in the history (#209),
    # which `_recorded` is; the report asks the same question.
    directory, _ = _project()
    return json.loads(_recorded(directory, experiment_id).model_dump_json())


def _recorded(directory: Path, experiment_id: str) -> Experiment:
    """The experiment this id names, `current` meaning the newest.

    Shared by the record endpoint and the report, because "which run is this"
    has one answer and two handlers asking it differently is how they come to
    disagree.
    """
    experiment = read_experiment(directory)
    if experiment is None:
        raise _fail(404, "not_found", "nothing has been run in this project yet.")
    if experiment_id in ("current", str(experiment.experiment_id)):
        return experiment
    for older in read_experiments(directory):
        if str(older.experiment_id) == experiment_id:
            return older
    raise _fail(404, "not_found", f"no experiment {experiment_id}.")


def _last_estimator(
    directory: Path, experiment: Experiment
) -> tuple[EstimatorResult | None, str | None]:
    """The last estimator's stored result for *this* run, or nothing.

    Asked against the experiment's own pipeline snapshot rather than the
    current pipeline, so the keys are the ones that run wrote. A run whose
    arrays have since been recomputed away answers `None`, and the report says
    so rather than drawing a plot from a different run's numbers.
    """
    pipeline = experiment.pipeline_snapshot
    version = _current_version(directory, pipeline)
    if version is None:
        return None, None
    estimators = [node.id for node in pipeline.nodes if node.type == "estimator"]
    for node_id in reversed(estimators):
        result = _stored_result(directory, pipeline, version, node_id)
        if result is not None:
            return result, node_id
    return None, estimators[-1] if estimators else None


@router.get("/experiments/{experiment_id}/report.html")
def get_report(experiment_id: str) -> PlainTextResponse:
    """One run as a standalone HTML file (#224).

    Served as a download with a filename, the way `export.py` serves the
    snippet: this is a file someone saves and archives, not a page the
    application navigates to.
    """
    directory, project = _project()
    experiment = _recorded(directory, experiment_id)
    version = _current_version(directory, experiment.pipeline_snapshot)
    if version is None:
        raise _fail(
            404,
            "not_found",
            "this run's dataset is not in the project any more, so its report cannot name "
            "what it ran against.",
            experiment_id=experiment_id,
        )
    result, node_id = _last_estimator(directory, experiment)
    document = render_report(experiment, version, project, result, node_id)
    return PlainTextResponse(
        document,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{report_filename(experiment)}"'},
    )


@router.post("/experiments/{experiment_id}/run")
def run_experiment(experiment_id: str) -> Any:
    """Submit the pipeline and answer at once, before any work has happened.

    §11: experiments are submitted as jobs, not waited on. The body is the
    job's, which is what the screen polls.
    """
    directory, project = _project()
    pipeline = _current_pipeline(directory)
    version = _current_version(directory, pipeline)
    if version is None:
        raise _fail(
            409,
            "no_dataset",
            "the pipeline's source node points at a dataset version this project does not "
            "hold. Import the file again, or start a pipeline on a dataset it does have.",
        )
    job = submit_run(
        JOBS, str(pipeline.pipeline_id), directory, pipeline, version, project.keep_runs
    )
    return job.payload()


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> Any:
    job = JOBS.get(job_id)
    if job is None:
        raise _fail(404, "not_found", f"no job {job_id}.", job_id=job_id)
    return job.payload()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Any:
    job = JOBS.cancel(job_id)
    if job is None:
        raise _fail(404, "not_found", f"no job {job_id}.", job_id=job_id)
    return job.payload()


@router.post("/results/{node_id}/permutation")
def run_permutation(node_id: str, n_permutations: int = 100, seed: int = 0) -> Any:
    """`metrics-and-validation.md` §14 (#333): a y-permutation test, as a job.

    It is the cross-validation repeated `n_permutations` times, so it is
    submitted and polled rather than waited on, and its result is read from
    `GET /permutations/{job_id}` once the job has succeeded. Like every job it
    is not persisted: a restart loses it.
    """
    if not 1 <= n_permutations <= 10_000:
        raise _fail(
            422,
            "invalid_permutation",
            f"n_permutations must be between 1 and 10000, got {n_permutations}.",
            node_id=node_id,
        )
    directory, pipeline, version = _runnable()

    def work(reporter: Reporter) -> Any:
        def advance(done: int) -> None:
            if reporter.cancelled:
                raise RunCancelled(f"cancelled after {done} permutations")
            reporter.advance(
                Progress(
                    done, n_permutations, NodeId(node_id), f"Permutation {done} of {n_permutations}"
                )
            )

        found = permutation_test_for(
            directory,
            pipeline,
            version,
            NodeId(node_id),
            n_permutations,
            seed=seed,
            on_progress=advance,
        )
        return {"node_id": node_id, "n_permutations": n_permutations, **asdict(found)}

    # Its own experiment id, so the canvas's "is this pipeline running" is
    # not answered by a permutation test.
    return JOBS.submit(f"permutation:{node_id}", work).payload()


@router.get("/permutations/{job_id}")
def get_permutation(job_id: str) -> Any:
    """A permutation test's result: the observed score, the null and the p-value."""
    job = JOBS.get(job_id)
    if job is None or not job.experiment_id.startswith("permutation:"):
        raise _fail(404, "not_found", f"no permutation test {job_id}.", job_id=job_id)
    if job.status is not JobStatus.SUCCEEDED:
        raise _fail(
            409,
            "not_finished",
            f"permutation test {job_id} is {job.status}: {job.message}",
            job_id=job_id,
        )
    return job.result


def _running_job(experiment_id: str) -> Job | None:
    return JOBS.running_for(experiment_id)


def _failed_job(experiment_id: str) -> Job | None:
    """The most recent failed run for this pipeline, if the last one failed.

    Only the latest, and only while it is still the latest: a node that failed
    an hour ago and has since been re-run is not failed, and the cheapest way
    to say so is to let the next run's job replace this one.
    """
    return JOBS.latest_failed_for(experiment_id)


# --- Node outputs ---------------------------------------------------------


@router.get("/spectra/{node_id}")
def get_spectra(node_id: str, highlight: Annotated[str | None, Query()] = None) -> Any:
    directory, pipeline, version = _runnable()
    values = _stored_display(directory, pipeline, version, node_id)
    if values is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no result yet. Run the pipeline, or pick a node that has.",
            node_id=node_id,
        )
    return spectra_payload(
        node_id,
        values,
        version,
        axis=node_axis(pipeline, NodeId(node_id), version),
        highlight=_indices(highlight),
    )


@router.get("/results/{node_id}")
def get_results(node_id: str) -> Any:
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    return results_payload(result, version, axis=node_axis(pipeline, NodeId(node_id), version))


@router.get("/results/{node_id}/outliers")
def get_outliers(node_id: str) -> Any:
    """`outliers.md`: leverage, residuals, robust distance and the flags table."""
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    if not diagnosed(result):
        raise _fail(
            422,
            "not_diagnosed",
            f"node {node_id!r} is a {result.method or result.task}, which outliers.md does not "
            "diagnose: a PCA, PLS or PCR on its own model, or a PLS-DA, LDA, kNN or SVM class by "
            "class (sections 1 and 8).",
            node_id=node_id,
        )
    if result.method in CLASSWISE:
        matrix = _stored_fitted_matrix(directory, pipeline, version, node_id)
        if matrix is None:
            raise _fail(
                404,
                "not_found",
                f"node {node_id!r}'s input has no stored array. Run the pipeline.",
                node_id=node_id,
            )
        try:
            return classwise_payload(result, matrix, version)
        except ValueError as error:
            raise _fail(422, "not_diagnosed", str(error), node_id=node_id) from error
    return outliers_payload(result, version)


def _selection_inputs(
    node_id: str, method: str
) -> tuple[
    EstimatorResult,
    list[NDArray[np.float64]],
    list[Fold],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """What iPLS and CARS run on (`variable-selection.md` §2, §6): a PLS or
    PLS-DA node's stored per-fold input, its folds, its response and its axis -
    or a refusal naming what is missing. A PLS-DA's response is its dummy
    (§9): the {0, 1} codes for two classes, one-hot for three or more."""
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    plsda = result.task == "classification" and result.method == "plsda"
    if not plsda and (result.task != "regression" or result.method not in ("pls", "")):
        raise _fail(
            422,
            "not_a_pls",
            f"node {node_id!r} is a {result.method or result.task}; {method} fits PLS models, so "
            "it is run from a PLS regression or a PLS-DA (variable-selection.md).",
            node_id=node_id,
        )
    stored = _stored_fold_matrices(directory, pipeline, version, NodeId(node_id))
    if stored is None or len(stored[1]) < 2:
        raise _fail(
            422,
            "needs_cross_validation",
            f"node {node_id!r} has no cross-validation split above it. {method} compares "
            "cross-validated errors, so it needs a K-fold or leave-one-out split with at least "
            "two folds (variable-selection.md).",
            node_id=node_id,
        )
    if plsda:
        labels = [str(label) for label in version.metadata_columns[result.target or ""]]
        codes = np.asarray([result.classes.index(label) for label in labels])
        y = (
            codes.astype(np.float64)
            if len(result.classes) == 2
            else np.eye(len(result.classes))[codes]
        )
    else:
        y = np.asarray(version.targets[result.target or ""], dtype=np.float64)
    return result, stored[0], stored[1], y, node_axis(pipeline, NodeId(node_id), version)


@router.get("/results/{node_id}/ipls")
def get_ipls(node_id: str, n_intervals: int = 20, max_components: int | None = None) -> Any:
    """`variable-selection.md` §2-§4: interval PLS on a PLS node's input (#282)."""
    result, matrices, folds, y, axis = _selection_inputs(node_id, "iPLS")
    try:
        found = selection.ipls(
            matrices, y, folds, n_intervals, max_components or result.n_components
        )
    except ValueError as error:
        raise _fail(422, "invalid_ipls", str(error), node_id=node_id) from error
    return {
        "intervals": [
            {
                "start": one.start,
                "stop": one.stop,
                "axis_start": float(axis[one.start]),
                "axis_end": float(axis[one.stop - 1]),
                "rmsecv": one.rmsecv,
                "n_components": one.n_components,
            }
            for one in found.intervals
        ],
        "full": {"rmsecv": found.full_rmsecv, "n_components": found.full_components},
        "steps": [{"interval": k, "rmsecv": rmsecv} for k, rmsecv in found.steps],
        "selected": found.selected,
    }


@router.get("/results/{node_id}/cars")
def get_cars(
    node_id: str, n_runs: int = 50, seed: int = 0, max_components: int | None = None
) -> Any:
    """`variable-selection.md` §6: CARS on a PLS node's input (#283)."""
    result, matrices, folds, y, _ = _selection_inputs(node_id, "CARS")
    try:
        found = selection.cars(
            matrices, y, folds, max_components or result.n_components, n_runs=n_runs, seed=seed
        )
    except ValueError as error:
        raise _fail(422, "invalid_cars", str(error), node_id=node_id) from error
    return {
        "runs": [
            {
                "n_variables": len(run.variables),
                "rmsecv": run.rmsecv,
                "n_components": run.n_components,
            }
            for run in found.runs
        ],
        "best": found.best,
        "seed": seed,
        "selected": found.selected,
    }


@router.get("/results/{node_id}/nested")
def get_nested(
    node_id: str,
    method: Literal["vip", "b", "ipls", "cars"] = "vip",
    cut: float | None = None,
    n_intervals: int = 20,
    n_runs: int = 50,
    seed: int = 0,
    inner_splits: int = 5,
) -> Any:
    """`variable-selection.md` §8 (#331): a selection validated in an outer loop.

    The selection is rerun inside each outer training fold, on an inner K-fold
    of it, and the selected model scored on the outer held-out rows. Beside it,
    the RMSECV of the same selection made on every sample - the optimistic one
    the pipeline warns about.
    """
    result, matrices, folds, y, _ = _selection_inputs(node_id, "a nested validation")
    a = result.n_components
    if method == "vip":
        threshold = 1.0 if cut is None else cut
        chosen = [int(j) for j in np.flatnonzero(np.asarray(result.vip) >= threshold)]
        select = selection.vip_selector(a, threshold)
    elif method == "b":
        if cut is None:
            raise _fail(422, "invalid_nested", "a |b| selection needs its cut.", node_id=node_id)
        if not result.coefficients:
            raise _fail(
                422,
                "invalid_nested",
                "a |b| cut needs one coefficient vector; this model has one per class.",
                node_id=node_id,
            )
        b = np.abs(np.asarray(result.coefficients))
        chosen = [int(j) for j in np.flatnonzero(b >= cut)]
        select = selection.coefficient_selector(a, cut)
    elif method == "ipls":
        select = selection.ipls_selector(n_intervals, a)
        chosen = []
    else:
        select = selection.cars_selector(a, n_runs=n_runs, seed=seed)
        chosen = []

    _, pipeline, version = _runnable()
    by_id = {node.id: node for node in pipeline.nodes}
    split = governing_split(NodeId(node_id), by_id)
    group_by = getattr(getattr(split, "spec", None), "group_by", None)
    groups = version.metadata_columns.get(group_by) if group_by else None
    try:
        # Chosen on every sample, with the outer folds, as Apply does.
        if method == "ipls":
            chosen = selection.ipls(matrices, y, folds, n_intervals, a).selected
        elif method == "cars":
            chosen = selection.cars(matrices, y, folds, a, n_runs=n_runs, seed=seed).selected
        if not chosen:
            raise ValueError("the selection made on every sample kept no variable")
        inner = selection.selected_rmsecv(matrices, y, folds, chosen, a)
        found = selection.nested(
            matrices, y, folds, select, a, inner_splits=inner_splits, seed=seed, groups=groups
        )
    except ValueError as error:
        raise _fail(422, "invalid_nested", str(error), node_id=node_id) from error
    return {
        "method": method,
        "outer_rmsecv": found.outer_rmsecv,
        "inner_rmsecv": inner,
        "n_outer_folds": len(folds),
        "inner_splits": inner_splits,
        "selected": len(chosen),
        "selected_per_fold": [len(one) for one in found.selected],
    }


@router.get("/results/{node_id}/coefficients")
def get_coefficients(node_id: str) -> Any:
    """The model as `y_hat = intercept + X_raw @ b`, or why it cannot be one."""
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    if result.task != "regression":
        raise _fail(
            422,
            "not_a_regression",
            f"node {node_id!r} is a {result.task}, which has no coefficient vector.",
            node_id=node_id,
        )
    return folded_coefficients(directory, pipeline, NodeId(node_id), version, result)


@router.get("/results/{node_id}/bootstrap")
def get_bootstrap(node_id: str, n_resamples: int = 200, level: float = 0.95, seed: int = 0) -> Any:
    """`pls-regression.md` §16, `pcr.md` §9 (#334): bootstrap intervals for a
    PLS's or PCR's coefficients and VIP.

    Each resample refits every step of the chain from the source, then the
    estimator, on the resampled rows - the same refit `folded_coefficients`
    makes on every row. The coefficients are folded to the dataset's axis, as
    the coefficient plot draws them, or `null` when the chain cannot be folded;
    VIP is on the estimator's own axis, and `null` for a PCR.
    """
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    if result.task != "regression" or result.method not in ("pls", "pcr", ""):
        raise _fail(
            422,
            "not_a_regression",
            f"node {node_id!r} is a {result.method or result.task}; bootstrap intervals are for "
            "a PLS or PCR's coefficients and VIP.",
            node_id=node_id,
        )
    if not 2 <= n_resamples <= 5000:
        raise _fail(
            422,
            "invalid_bootstrap",
            f"n_resamples must be between 2 and 5000, got {n_resamples}.",
            node_id=node_id,
        )
    chain, _ = _preprocess_chain(pipeline, NodeId(node_id))
    try:
        raw = read_array(directory, version.array_path)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    y = np.asarray(version.targets[result.target or ""], dtype=np.float64)
    pcr = result.method == "pcr"
    foldable = folded_coefficients(directory, pipeline, NodeId(node_id), version, result)[
        "available"
    ]

    def statistic(rows: NDArray[np.intp]) -> NDArray[np.float64]:
        sample = raw[rows]
        every = np.arange(rows.size, dtype=np.intp)
        transformers, x = _fit_chain(chain, sample, every, version)
        target = y[rows]
        x_mean, y_mean = x.mean(axis=0), float(target.mean())
        model = (PCR if pcr else PLS)(result.n_components).fit(x - x_mean, target - y_mean)
        b = np.asarray(model.coefficients_, dtype=np.float64).ravel()
        parts = [] if pcr else [np.asarray(model.vip(), dtype=np.float64)]  # type: ignore[union-attr]
        if foldable:
            folded, _ = coefficients_original_units(
                b, transformers, n_variables=version.n_variables, y_mean=y_mean - float(x_mean @ b)
            )
            parts.append(np.asarray(folded, dtype=np.float64))
        return np.concatenate(parts)

    try:
        found = bootstrap(statistic, version.n_samples, n_resamples, level=level, seed=seed)
    except ValueError as error:
        raise _fail(422, "invalid_bootstrap", str(error), node_id=node_id) from error
    p = 0 if pcr else len(result.vip)

    def band(lower: NDArray[np.float64], upper: NDArray[np.float64]) -> dict[str, list[float]]:
        return {"lower": [float(v) for v in lower], "upper": [float(v) for v in upper]}

    return {
        "node_id": node_id,
        "level": found.level,
        "n_resamples": found.n_resamples,
        "seed": found.seed,
        "vip": None if pcr else band(found.lower[:p], found.upper[:p]),
        "coefficients": band(found.lower[p:], found.upper[p:]) if foldable else None,
    }


@router.get("/results/{node_id}/contributions/{sample}")
def get_contributions(node_id: str, sample: int) -> Any:
    """One sample's per-variable contributions to its `T²` and SPE (#186)."""
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    matrix = _stored_fitted_matrix(directory, pipeline, version, node_id)
    if matrix is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r}'s input has no stored array to take a row from. Run the pipeline.",
            node_id=node_id,
        )
    return contributions_payload(
        result, matrix, sample, version, node_axis(pipeline, NodeId(node_id), version)
    )


def _exported(node_id: str) -> dict[str, Any]:
    """The JSON model for one node, or the sentence saying why there is none.

    `PROPOSAL.md` §9's constraint - exported predictions match the
    application's within a stated tolerance - is `docs/model-export.md` §5's
    number and `tests/test_export.py`'s to hold, not this handler's.
    """
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )
    try:
        raw = read_array(directory, version.array_path)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    try:
        return json_model(result, pipeline=pipeline, version=version, raw=raw)
    except ExportError as error:
        # Not a 500: nothing went wrong. This model cannot be carried in this
        # form, and the sentence names the step - §7's "says so when it is not
        # available", which is the same answer `/coefficients` gives.
        raise _fail(422, "not_exportable", str(error), node_id=node_id) from error


@router.get("/results/{node_id}/export.json")
def get_json_model(node_id: str) -> Any:
    """The portable JSON model: preprocessing to re-execute, plus `b` and an
    intercept (`docs/model-export.md` §2)."""
    return _exported(node_id)


@router.get("/results/{node_id}/export.py")
def get_python_snippet(node_id: str) -> PlainTextResponse:
    """The same model as one file that needs nothing but NumPy (§3).

    Served as text rather than JSON because it is a file someone saves, and
    with a filename so a browser saving it gets a name that says what it is.
    """
    source = python_snippet(_exported(node_id))
    return PlainTextResponse(
        source,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{node_id}_predict.py"'},
    )


# --- The model registry (#219) --------------------------------------------


class ModelSave(BaseModel):
    """What a client may say about a model it is saving: what to call it.

    Everything else is the server's, and deliberately: the task, the node, the
    experiment, the metrics and the artifact's hash are all facts about what
    was fitted. A client that could send them could record a model that never
    existed.
    """

    name: str = Field(min_length=1, max_length=120)


def model_row(model: Model) -> dict[str, Any]:
    """One saved model as the outline and its screen read it.

    `artifact_path` is served because it is what `PROPOSAL.md` §11 promises —
    a reference to a file in the project directory — and a reader who has the
    directory can open it with `zipfile` and NumPy alone. The contents are not
    served: this endpoint lists what the project holds, and a model's
    parameters are the file's job.
    """
    metrics = model.metrics
    return {
        "model_id": str(model.model_id),
        "experiment_id": str(model.experiment_id),
        "name": model.name,
        "task": model.task.value,
        "node_id": model.node_id,
        "artifact_path": model.artifact_path,
        "artifact_hash": model.artifact_hash,
        "created_at": model.created_at.isoformat(),
        # §11 again: absent, never zero. A decomposition fills none of these.
        "metrics": {
            "rmsec": metrics.rmsec,
            "rmsecv": metrics.rmsecv,
            "rmsep": metrics.rmsep,
            "r2": metrics.r2,
            "q2": metrics.q2,
            "accuracy": metrics.accuracy,
            "explained_variance": (
                metrics.explained_variance[0] if metrics.explained_variance else None
            ),
        },
    }


@router.post("/results/{node_id}/save", status_code=201)
def save_model(node_id: str, body: ModelSave) -> Any:
    """Save one fitted estimator as a model this project holds.

    Two things happen and the order matters: the artifact is written to the
    project directory first, and only then is the row recorded. A row pointing
    at a file that was never written is a registry entry nobody can open; a
    file with no row is an orphan in `models/` that costs disk and nothing
    else. If this is going to fail it should fail leaving the cheaper mess.

    The environment recorded is the *experiment's*, not this moment's:
    `docs/model-artifact.md` §3 asks what was installed when the model was
    fitted, and saving it an hour later on an upgraded machine would answer a
    different question.
    """
    directory, pipeline, version = _runnable()
    result = _stored_result(directory, pipeline, version, node_id)
    if result is None:
        raise _fail(
            404,
            "not_found",
            f"node {node_id!r} has no fitted result yet. Run the pipeline.",
            node_id=node_id,
        )

    experiment = read_experiment(directory)
    if experiment is None:
        # A fitted result with no experiment means the arrays outlived the
        # record, which a pruned database does. Saying so beats inventing an
        # experiment id the lineage would then point at.
        raise _fail(
            409,
            "no_experiment",
            f"node {node_id!r} has a fitted result but this project has recorded no run, "
            "so there is no experiment to attribute the model to. Run the pipeline.",
            node_id=node_id,
        )

    model = Model(
        project_id=pipeline.project_id,
        experiment_id=experiment.experiment_id,
        name=body.name,
        task=result.task,
        node_id=NodeId(node_id),
        # Filled below, once the file it names exists.
        artifact_path="",
        artifact_hash="sha256:" + "0" * 64,
        metrics=metrics_for(result),
    )
    relative = f"{MODELS_DIR}/{model.model_id}.cwmodel"

    by_id = {node.id: node for node in pipeline.nodes}
    split_node = governing_split(NodeId(node_id), by_id)
    split = next(
        (
            resolved
            for resolved in experiment.resolved_splits
            if split_node is not None and resolved.node_id == split_node.id
        ),
        None,
    )

    try:
        artifact_hash = write_artifact(
            Path(directory) / relative,
            result,
            pipeline=pipeline,
            version=version,
            node_axis=node_axis(pipeline, NodeId(node_id), version),
            split=split,
            environment=experiment.environment,
        )
    except ArtifactError as error:
        raise _fail(500, "artifact_unwritable", str(error), node_id=node_id) from error

    saved = model.model_copy(update={"artifact_path": relative, "artifact_hash": artifact_hash})
    try:
        write_model(directory, saved)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    return model_row(saved)


@router.get("/models")
def list_models() -> Any:
    """Every model this project holds, newest first."""
    directory, _ = _project()
    try:
        return [model_row(model) for model in read_models(directory)]
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error


@router.get("/models/{model_id}")
def get_model(model_id: str) -> Any:
    """One saved model's record."""
    directory, _ = _project()
    try:
        model = read_model(directory, model_id)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    if model is None:
        raise _fail(
            404, "not_found", f"this project holds no model {model_id!r}.", model_id=model_id
        )
    return model_row(model)


# --- Deleting and renaming (#414) -----------------------------------------
#
# Rows first, files after the commit: a file removed before a commit that then
# failed would leave a row naming nothing, where the other order leaves at
# worst an orphan file. A file already gone is not an error - it is the state
# the delete was asking for.


def _unlink(directory: Path, relative: str) -> None:
    with contextlib.suppress(ProjectError, OSError):
        resolve_inside(directory, relative).unlink(missing_ok=True)


class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@router.patch("/experiments/{experiment_id}")
def rename_experiment(experiment_id: str, body: Rename) -> Any:
    """Give a run a name; the outline shows it in place of "Run N"."""
    directory, _ = _project()
    experiment = _recorded(directory, experiment_id)
    renamed = experiment.model_copy(update={"name": body.name.strip() or None})
    write_experiment(directory, renamed)
    return experiment_row(renamed)


@router.delete("/experiments/{experiment_id}", status_code=204)
def remove_experiment(experiment_id: str) -> None:
    """A run's row, and the result files no other run and not the pipeline still read."""
    directory, _ = _project()
    experiment = _recorded(directory, experiment_id)
    if experiment.status in (ExperimentStatus.PENDING, ExperimentStatus.RUNNING):
        raise _fail(
            409,
            "experiment_running",
            "this run has not finished. Cancel it, then delete it.",
            experiment_id=experiment_id,
        )
    models = [
        model.name
        for model in read_models(directory)
        if model.experiment_id == experiment.experiment_id
    ]
    if models:
        raise _fail(
            409,
            "run_in_use",
            f"this run cannot be deleted: saved model {', '.join(repr(m) for m in models)} "
            "came from it. Delete the model first.",
            experiment_id=experiment_id,
            models=models,
        )
    try:
        delete_runs(directory, [str(experiment.experiment_id)])
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error


@router.delete("/models/{model_id}", status_code=204)
def remove_model(model_id: str) -> None:
    """A saved model's registry row and its artifact file."""
    directory, _ = _project()
    try:
        model = delete_model(directory, model_id)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    if model is None:
        raise _fail(
            404, "not_found", f"this project holds no model {model_id!r}.", model_id=model_id
        )
    _unlink(directory, model.artifact_path)


@router.delete("/datasets/{dataset_id}/versions/{version_id}", status_code=204)
def remove_version(dataset_id: str, version_id: str) -> None:
    """A dataset version, refused while the pipeline, a model or a derived version uses it."""
    directory, _ = _project()
    entries = read_datasets(directory)
    entry = next((e for e in entries if str(e.dataset.dataset_id) == dataset_id), None)
    version = next(
        (v for v in (entry.versions if entry else []) if str(v.version_id) == version_id), None
    )
    if entry is None or version is None:
        raise _fail(
            404,
            "not_found",
            f"no version {version_id} of dataset {dataset_id}.",
            version_id=version_id,
        )
    label = f"{entry.dataset.name} v{version.version}"

    users: list[str] = []
    pipeline = read_pipeline(directory)
    if pipeline is not None and any(
        isinstance(node, SourceNode) and str(node.version_id) == version_id
        for node in pipeline.nodes
    ):
        users.append("the pipeline's Source reads it; point the Source at another version first")
    runs = {str(run.experiment_id): run for run in read_experiments(directory)}
    for model in read_models(directory):
        run = runs.get(str(model.experiment_id))
        if run is not None and str(run.dataset_version_id) == version_id:
            users.append(f"model {model.name!r} was fitted on it")
    users += [
        f"{entry.dataset.name} v{other.version} is derived from it"
        for other in entry.versions
        if str(other.derived_from) == version_id
    ]
    if users:
        raise _fail(
            409,
            "version_in_use",
            f"{label} cannot be deleted: " + "; ".join(users) + ".",
            version_id=version_id,
        )

    try:
        delete_version(directory, version_id)
    except ProjectError as error:
        raise _fail(500, "project_unavailable", str(error)) from error
    shared = any(
        other.array_path == version.array_path
        for e in entries
        for other in e.versions
        if other.version_id != version.version_id
    )
    if not shared:
        _unlink(directory, version.array_path)


def _indices(raw: str | None) -> list[int]:
    if not raw:
        return []
    try:
        return [int(part) for part in raw.split(",") if part.strip()]
    except ValueError as error:
        raise _fail(422, "bad_request", f"highlight must be whole numbers: {error}") from error


# --- The step schema ------------------------------------------------------

#: Everything a node can carry, told apart by `kind`. One adapter for the
#: schema and the validator, so the form that is drawn and the check behind it
#: agree on what a field is. Estimators and splits joined the preprocessing
#: steps in #182: until then a PLS node's target and a k-fold's fold count
#: could be set only by whatever the canvas menu wrote when the node was added.
_NODE_PAYLOADS: TypeAdapter[Any] = TypeAdapter(
    Annotated[PreprocessStep | SplitSpec | EstimatorSpec, Field(discriminator="kind")]
)


@router.get("/schema/steps")
def step_schema() -> Any:
    """The JSON Schema of every step, split and estimator, from the live models.

    Served from `models.py` rather than from a file, which is a change of
    source and not of shape: the inspector builds its parameter forms from
    this, so a field's bounds come from the same place the backend enforces
    them. The `$defs` hold one entry per kind plus the enums they reference
    (`PLSAlgorithm`); a form is built from the entries that carry a `kind`.
    """
    return _NODE_PAYLOADS.json_schema()


@router.post("/steps/validate")
def validate_step(step: dict[str, Any]) -> Any:
    """Validate one step, split or estimator against the model that will enforce it.

    The cross-field rules — an odd Savitzky-Golay window, `polyorder` below it,
    `start` below `end` — live in `model_validator` and have no JSON Schema
    equivalent, so a form checking them itself would be restating `models.py`
    in TypeScript and drifting from it.
    """
    try:
        _NODE_PAYLOADS.validate_python(step)
    except ValidationError as error:
        return {
            "valid": False,
            "errors": [
                {
                    "field": ".".join(str(part) for part in problem["loc"]) or "step",
                    "message": problem["msg"].removeprefix("Value error, "),
                }
                for problem in error.errors()
            ],
        }
    return {"valid": True, "errors": []}


# --- What the handlers above share ----------------------------------------


def _current_version(directory: Path, pipeline: Pipeline) -> DatasetVersion | None:
    """The dataset version the pipeline's source node names."""
    sources = [node for node in pipeline.nodes if isinstance(node, SourceNode)]
    wanted = {str(node.version_id) for node in sources}
    for entry in read_datasets(directory):
        for version in entry.versions:
            if str(version.version_id) in wanted:
                return version
    return None


def _runnable() -> tuple[Path, Pipeline, DatasetVersion]:
    directory, _ = _project()
    pipeline = _current_pipeline(directory)
    version = _current_version(directory, pipeline)
    if version is None:
        raise _fail(
            404,
            "not_found",
            "the pipeline's dataset is not in this project. Import the file again, or start "
            "a pipeline on a dataset it does have.",
        )
    return directory, pipeline, version


def start_pipeline(directory: Path, project: Project, version: DatasetVersion) -> Pipeline:
    """The pipeline an import leaves behind: one source node, nothing else.

    A project with a dataset and no recipe has nowhere for the canvas to start,
    and the frontend has no way to create a pipeline — it has asked for
    `pipelines/current` since its first commit and never posted one. So an
    import starts the recipe it is obviously the beginning of, and the user
    builds from there.
    """
    pipeline = Pipeline(
        project_id=project.project_id,
        name=f"{version.source.filename if version.source else 'dataset'} pipeline",
        nodes=[SourceNode(id="source", version_id=version.version_id)],
    )
    write_pipeline(directory, pipeline)
    write_layout(directory, {"source": {"x": 40.0, "y": 40.0}})
    return pipeline
