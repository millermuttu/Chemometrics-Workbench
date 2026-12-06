"""The project directory: a database of references, beside the files it names.

`PROPOSAL.md` §11 splits storage in two — the database holds metadata and
lineage, the project directory holds datasets, processed arrays, model
artifacts and reports, and the database stores references to files rather than
their contents. Both halves live in the same directory, which is what lets it
be zipped and sent to a colleague.

The index is `project.db` (`db.py`). It replaced five JSON files —
`project.json`, `datasets.json`, `pipeline.json`, `pipeline_layout.json` and
`experiment.json` — and every function here kept its signature when it did, so
nothing above this module changed. What did not move: arrays and estimator
results are still files, because they are contents rather than references, and
the registry of directories the user has opened still lives in their config
directory, because it is the one thing a project directory cannot know.

**Arrays are float64 on disk, as at the kernel boundary** (#402, decision
0007). They were float32 until v1.3 (#77), which halved §13's envelope - 20,000
spectra by 4,000 variables is about 640 MB in float64 - and cost an
ill-conditioned model its agreement with its own export: one float32 rounding
of an intermediate array moved a Ridge or MLR prediction by about its condition
number times that rounding. `read_array` still widens whatever it finds, so an
array a project wrote in float32 reads back as it always did.

Arrays are content-addressed — `arrays/<sha256>.npy` — which makes writing the
same array twice a no-op and makes the `content_hash` a `DatasetVersion` needs
fall out of storing it rather than being computed separately and drifting.

Every path recorded inside a project directory is relative to it. An absolute
path would survive zipping and then point at a stranger's home directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from chemometrics_workbench import db
from chemometrics_workbench.arrays import as_float64
from chemometrics_workbench.models import (
    ColumnRole,
    Dataset,
    DatasetVersion,
    Experiment,
    Frozen,
    Model,
    NodeId,
    Pipeline,
    Project,
)

__all__ = [
    "ARRAYS_DIR",
    "CACHE_FILE",
    "DATASETS_FILE",
    "EXPERIMENT_FILE",
    "LAYOUT_FILE",
    "LAYOUT_VERSION",
    "MODELS_DIR",
    "PIPELINE_FILE",
    "PROJECT_FILE",
    "DatasetEntry",
    "ProjectError",
    "add_dataset",
    "apply_roles",
    "class_label",
    "config_dir",
    "create_project",
    "delete_experiment",
    "delete_model",
    "delete_version",
    "derive_roles",
    "derive_version",
    "forget_project",
    "is_project",
    "known_projects",
    "open_project",
    "read_array",
    "read_cache_index",
    "read_datasets",
    "read_experiment",
    "read_experiments",
    "read_layout",
    "read_model",
    "read_models",
    "read_pipeline",
    "read_role",
    "resolve_inside",
    "write_array",
    "write_cache_index",
    "write_experiment",
    "write_json",
    "write_layout",
    "write_model",
    "write_pipeline",
    "write_project",
]

#: The five files the database replaced. They are still named here because a
#: directory written before it exists has them, and #121 reads them once.
PROJECT_FILE = "project.json"
DATASETS_FILE = "datasets.json"
PIPELINE_FILE = "pipeline.json"
LAYOUT_FILE = "pipeline_layout.json"
EXPERIMENT_FILE = "experiment.json"
CACHE_FILE = "cache.json"

ARRAYS_DIR = "arrays"

#: Where a saved model's artifact file lands, inside the project directory.
#: `PROPOSAL.md` §11: the database holds the reference, the directory holds the
#: file, and the directory is the thing you zip and send.
MODELS_DIR = "models"
REGISTRY_FILE = "projects.json"

#: The version those five files were written at. The database carries its own
#: guard now — `db.SCHEMA_VERSION` — and this remains for reading a directory
#: written before there was one.
LAYOUT_VERSION = 1


class ProjectError(Exception):
    """A project directory could not be created, opened or read.

    Every message names what is wrong with which path. The reason this is one
    exception with good messages rather than a hierarchy is that the only
    caller that distinguishes cases is the HTTP layer, and it turns all of them
    into the same error body: §6's rule that an unreadable file produces a
    specific diagnostic, never a stack trace.
    """


# --- The project directory ------------------------------------------------


def create_project(directory: str | os.PathLike[str], name: str, description: str = "") -> Project:
    """Create a project directory and return the `Project` it holds.

    The directory may exist as long as it is empty; that is the normal case
    when the user picks a folder they have just made in a file dialog. It may
    not already be a project, because silently adopting one would lose whatever
    it recorded.
    """
    path = Path(directory)
    if db.database_path(path).exists() or (path / PROJECT_FILE).exists():
        raise ProjectError(f"{path} is already a project. Open it instead of creating one over it.")
    if path.exists() and any(path.iterdir()):
        raise ProjectError(
            f"{path} is not empty and is not a project. Choose an empty directory, or a new one."
        )
    try:
        (path / ARRAYS_DIR).mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ProjectError(f"cannot create a project at {path}: {error.strerror}") from error

    project = Project(name=name, description=description, directory=str(path.resolve()))
    with _session(path, create=True) as session:
        session.add(_project_row(project))
        session.commit()
    _remember(path, project)
    return project


def open_project(directory: str | os.PathLike[str]) -> Project:
    """Open an existing project directory.

    `directory` wins over whatever the file says about where it lives: a
    project that has been zipped, moved or restored from a backup is still that
    project, and the path it was created at is history rather than truth.
    """
    path = Path(directory)
    if not path.exists():
        raise ProjectError(f"there is no directory at {path}.")
    if not path.is_dir():
        raise ProjectError(f"{path} is a file, not a project directory.")

    if not db.database_path(path).exists():
        if not (path / PROJECT_FILE).exists():
            raise ProjectError(f"{path} is not a project directory: it has no {db.DATABASE_FILE}.")
        _import_json_project(path)

    with _session(path) as session:
        record = session.scalars(select(db.ProjectRow)).first()
    if record is None:
        raise ProjectError(f"{db.database_path(path)} holds no project record.")

    try:
        project = Project.model_validate_json(record.document)
    except ValidationError as error:
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "project"
        raise ProjectError(
            f"{db.database_path(path)} does not hold a valid project: {field} {first['msg']}."
        ) from error
    # The recorded directory is history; the one being opened is the truth.
    project.directory = str(path)

    # An empty directory does not survive every zip tool, so a project whose
    # arrays are all still to come is repaired rather than rejected.
    (path / ARRAYS_DIR).mkdir(exist_ok=True)

    _remember(path, project)
    return project


def write_project(directory: str | os.PathLike[str], project: Project) -> None:
    """Replace the project's record: its settings (#481)."""
    with _session(Path(directory)) as session:
        session.merge(_project_row(project))
        session.commit()


def _import_json_project(path: Path) -> None:
    """Read a project written before the database existed, once.

    Phase 1.2 kept the index in five JSON files. A directory holding those and
    no `project.db` is read into a fresh database here, in one transaction, and
    **the files are left where they are and never read again** - they are not a
    second copy to keep in step, they are what this directory used to be.

    Not a refusal, because the alternative was telling anyone with a project on
    disk to import it again, and the seeded end-to-end projects are real users
    of the old shape. Deleted when nothing can plausibly still be on 1.2.
    """
    record = _json_document(path / PROJECT_FILE)
    if not isinstance(record, dict):
        raise ProjectError(f"{path / PROJECT_FILE} should hold an object.")

    written = record.get("layout_version")
    if written != LAYOUT_VERSION:
        raise ProjectError(
            f"{path} was written with layout version {written!r} and this build reads "
            f"version {LAYOUT_VERSION}. Upgrade the application rather than editing the file."
        )

    try:
        project = Project.model_validate({**record.get("project", {}), "directory": str(path)})
    except ValidationError as error:
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "project"
        raise ProjectError(
            f"{path / PROJECT_FILE} is not a valid project: {field} {first['msg']}."
        ) from error

    datasets = _json_document(path / DATASETS_FILE) or []
    cache_record = _json_document(path / CACHE_FILE)
    pipeline_record = _json_document(path / PIPELINE_FILE)
    layout_record = _json_document(path / LAYOUT_FILE)
    experiment_record = _json_document(path / EXPERIMENT_FILE)

    try:
        entries = [DatasetEntry.model_validate(entry) for entry in datasets]
        pipeline = Pipeline.model_validate(pipeline_record) if pipeline_record else None
        experiment = Experiment.model_validate(experiment_record) if experiment_record else None
    except ValidationError as error:
        raise ProjectError(f"the project at {path} could not be read: {error}") from error

    # One transaction: a directory either has a database holding everything the
    # files held, or it still has only the files and is read again next time.
    with _session(path, create=True) as session:
        session.add(_project_row(project))
        for entry in entries:
            session.add(_dataset_row(entry.dataset))
            for version in entry.versions:
                session.add(_version_row(version))
        if pipeline is not None:
            session.add(_pipeline_row(pipeline))
            # Flushed before the layout that points at it: without a declared
            # relationship between the two mappers, the unit of work is free to
            # attempt the child insert first, and the foreign key refuses it.
            session.flush()
            # Layout is keyed on the pipeline, so a layout without one has
            # nothing to hang from and is dropped rather than invented.
            if isinstance(layout_record, dict):
                session.add(_layout_row(pipeline.pipeline_id, layout_record))
        # The executor's index comes too. Without it every node in a migrated
        # project would recompute on the next run - correct, because the arrays
        # are content-addressed and would be rewritten identically, but a
        # pipeline's worth of work to arrive back where it started.
        if isinstance(cache_record, dict):
            for key, stored in cache_record.items():
                if isinstance(key, str) and isinstance(stored, list):
                    session.add(_cache_row(key, [str(entry) for entry in stored]))
        if experiment is not None:
            session.add(_experiment_row(experiment))
        session.commit()


def _json_document(path: Path) -> Any:
    """One of the pre-database files, or `None` if it is not there.

    A file that exists and cannot be parsed is an error rather than an absence:
    a project whose pipeline is unreadable has lost work, and quietly starting
    again from nothing is the wrong answer to that.
    """
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProjectError(f"{path} could not be read: {error}") from error


def _project_row(project: Project) -> db.ProjectRow:
    """One place per row where a model becomes columns.

    Each of these is used twice: once on the normal path, and once by
    `_import_json_project` reading a directory written before the database.
    Written out twice, a column added to `db.py` would reach the path with a
    user and not the path with one test, and the two would disagree quietly.
    """
    return db.ProjectRow(
        project_id=str(project.project_id),
        name=project.name,
        created_at=project.created_at.isoformat(),
        document=_document(project),
    )


def _dataset_row(dataset: Dataset) -> db.DatasetRow:
    return db.DatasetRow(
        dataset_id=str(dataset.dataset_id),
        name=dataset.name,
        created_at=dataset.created_at.isoformat(),
        document=dataset.model_dump_json(),
    )


def _version_row(version: DatasetVersion) -> db.DatasetVersionRow:
    return db.DatasetVersionRow(
        version_id=str(version.version_id),
        dataset_id=str(version.dataset_id),
        version=version.version,
        content_hash=version.content_hash,
        n_samples=version.n_samples,
        n_variables=version.n_variables,
        array_path=version.array_path,
        created_at=version.created_at.isoformat(),
        document=version.model_dump_json(),
    )


def _pipeline_row(pipeline: Pipeline) -> db.PipelineRow:
    return db.PipelineRow(
        pipeline_id=str(pipeline.pipeline_id),
        name=pipeline.name,
        content_hash=pipeline.content_hash(),
        created_at=pipeline.created_at.isoformat(),
        document=pipeline.model_dump_json(),
    )


def _layout_row(pipeline_id: object, layout: object) -> db.PipelineLayoutRow:
    return db.PipelineLayoutRow(pipeline_id=str(pipeline_id), document=json.dumps(layout))


def _experiment_row(experiment: Experiment) -> db.ExperimentRow:
    return db.ExperimentRow(
        experiment_id=str(experiment.experiment_id),
        dataset_version_id=str(experiment.dataset_version_id),
        status=experiment.status.value,
        started_at=experiment.started_at.isoformat() if experiment.started_at else None,
        finished_at=experiment.finished_at.isoformat() if experiment.finished_at else None,
        document=experiment.model_dump_json(),
    )


def _model_row(model: Model) -> db.ModelRow:
    return db.ModelRow(
        model_id=str(model.model_id),
        experiment_id=str(model.experiment_id),
        name=model.name,
        task=model.task.value,
        created_at=model.created_at.isoformat(),
        document=model.model_dump_json(),
    )


def _cache_row(key: str, stored: list[str]) -> db.CacheEntryRow:
    return db.CacheEntryRow(key=key, document=json.dumps(stored))


def _document(project: Project) -> str:
    """The project as JSON, deliberately without the directory it lives in.

    `Project.directory` is absolute and belongs to this machine. Recording it
    would make a zipped project carry a path that is wrong everywhere else, so
    it is dropped here and supplied by `open_project` from the directory the
    caller actually opened. `Project` requires the field, so it is emptied
    rather than omitted.
    """
    return project.model_copy(update={"directory": ""}).model_dump_json()


@contextlib.contextmanager
def _session(path: Path, *, create: bool = False) -> Iterator[Session]:
    """A session on this project's database, with database errors named.

    Every failure arrives at the HTTP layer as `ProjectError`, which §6 turns
    into a diagnostic rather than a stack trace. `db.DatabaseError` and
    SQLAlchemy's own exceptions mean the same thing to a caller - this
    directory cannot be read or written as a project - so they are one type
    here.

    Opening is not the only place that fails. A second application instance
    holding the write lock makes the *commit* fail, and `database is locked` on
    its own names neither the project nor the reason, so it is caught on the
    way out as well.
    """
    if not create and not db.database_path(path).exists():
        raise ProjectError(f"{path} is not a project directory: it has no {db.DATABASE_FILE}.")
    try:
        session = db.open_session(path, create=create)
    except db.DatabaseError as error:
        raise ProjectError(str(error)) from error
    except SQLAlchemyError as error:
        raise ProjectError(f"cannot open the database at {db.database_path(path)}: {error}") from (
            error
        )

    try:
        with session:
            yield session
    except OperationalError as error:
        if "locked" in str(error.orig).lower() or "busy" in str(error.orig).lower():
            raise ProjectError(
                f"the project at {path} is busy: another instance held the write lock for longer "
                f"than {db.BUSY_TIMEOUT_MS} ms. Close the other window and try again."
            ) from error
        raise ProjectError(f"cannot use the database at {db.database_path(path)}: {error}") from (
            error
        )
    except SQLAlchemyError as error:
        raise ProjectError(f"cannot use the database at {db.database_path(path)}: {error}") from (
            error
        )


def write_json(path: Path, document: Any) -> None:
    """Write JSON through a temporary file, so an interrupted write loses nothing.

    A half-written JSON document is one the user can no longer open. The
    rename is atomic on every platform we ship to. Public because every small
    document written inside a project directory wants the same guarantee - the
    executor's cache index is the second.
    """
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise ProjectError(f"cannot write {path}: {error.strerror}") from error


# --- The dataset index ----------------------------------------------------


class DatasetEntry(Frozen):
    """One dataset and its versions, as `GET /projects/{id}/datasets` serves them.

    Assembled from the `dataset` and `dataset_version` tables. The shape is the
    one the Phase 1.1 frontend already reads, so #81 serves it unchanged.

    Contents still live in files. This holds a `DatasetVersion`, which holds an
    `array_path` - never an array.
    """

    dataset: Dataset
    versions: list[DatasetVersion] = Field(min_length=1)


def read_datasets(directory: str | os.PathLike[str]) -> list[DatasetEntry]:
    """Every dataset imported into this project, oldest first.

    A project with nothing imported holds no dataset rows and returns an empty
    list, which is the empty-project state arrived at honestly rather than by a
    query parameter.
    """
    path = Path(directory)
    with _session(path) as session:
        datasets = session.scalars(
            select(db.DatasetRow).order_by(db.DatasetRow.created_at, db.DatasetRow.dataset_id)
        ).all()
        versions = session.scalars(
            select(db.DatasetVersionRow).order_by(
                db.DatasetVersionRow.dataset_id, db.DatasetVersionRow.version
            )
        ).all()

    by_dataset: dict[str, list[DatasetVersion]] = {}
    try:
        for row in versions:
            by_dataset.setdefault(row.dataset_id, []).append(
                DatasetVersion.model_validate_json(row.document)
            )
        return [
            DatasetEntry(
                dataset=Dataset.model_validate_json(row.document),
                versions=by_dataset[row.dataset_id],
            )
            for row in datasets
            if row.dataset_id in by_dataset
        ]
    except ValidationError as error:
        raise ProjectError(
            f"the dataset index in {db.database_path(path)} is not valid: {error}"
        ) from error


def add_dataset(
    directory: str | os.PathLike[str], dataset: Dataset, version: DatasetVersion
) -> DatasetEntry:
    """Record an imported dataset, or a new version of one already recorded.

    A version is appended to its dataset rather than replacing it, because a
    `DatasetVersion` is an immutable snapshot and lineage is the whole point of
    keeping them. Which dataset it belongs to is `version.dataset_id`, not the
    name: two files can be given the same name and remain two datasets.
    """
    path = Path(directory)

    if version.dataset_id != dataset.dataset_id:
        raise ProjectError(
            f"version {version.version_id} says it belongs to dataset "
            f"{version.dataset_id}, which is not {dataset.dataset_id}."
        )

    # One insert in one transaction. The JSON index this replaced was a
    # read-modify-write of the whole list with nothing holding the two halves
    # together, so two imports at once could lose one.
    with _session(path) as session:
        existing = session.get(db.DatasetRow, str(dataset.dataset_id))
        if existing is None:
            session.add(_dataset_row(dataset))
        session.add(_version_row(version))
        session.commit()

    for entry in read_datasets(path):
        if entry.dataset.dataset_id == dataset.dataset_id:
            return entry
    raise ProjectError(
        f"dataset {dataset.dataset_id} was not recorded in {db.database_path(path)}."
    )


def derive_version(
    directory: str | os.PathLike[str], parent: DatasetVersion, exclude: list[int]
) -> DatasetVersion:
    """A new version of `parent`'s dataset with the rows `exclude` names removed (#270).

    The kept rows are written as a new array, so the version has its own
    content hash and every run on it says, through that hash, that it ran on
    different data. `excluded_samples` records which of the parent's rows were
    left out and `derived_from` which parent, so the exclusion is lineage and
    can be undone by pointing the pipeline back at the parent.
    """
    path = Path(directory)
    dropped = sorted(set(exclude))
    if not dropped:
        raise ProjectError("an exclusion names no samples: tick at least one sample to exclude.")
    outside = [row for row in dropped if not 0 <= row < parent.n_samples]
    if outside:
        raise ProjectError(
            f"rows {outside} are outside version {parent.version}, which has "
            f"{parent.n_samples} samples."
        )
    keep = [row for row in range(parent.n_samples) if row not in set(dropped)]
    if len(keep) < 2:
        raise ProjectError(
            f"excluding {len(dropped)} of {parent.n_samples} samples leaves {len(keep)}; "
            "a model needs at least 2."
        )

    values = read_array(path, parent.array_path)[keep]
    array_path, content_hash = write_array(path, values)
    entry = next(
        (e for e in read_datasets(path) if e.dataset.dataset_id == parent.dataset_id), None
    )
    if entry is None:
        raise ProjectError(f"dataset {parent.dataset_id} is not in this project.")

    version = DatasetVersion(
        dataset_id=parent.dataset_id,
        version=max(v.version for v in entry.versions) + 1,
        content_hash=content_hash,
        n_samples=len(keep),
        n_variables=parent.n_variables,
        axis=parent.axis,
        sample_ids=[parent.sample_ids[row] for row in keep] if parent.sample_ids else [],
        targets={name: [column[row] for row in keep] for name, column in parent.targets.items()},
        metadata_columns={
            name: [column[row] for row in keep] for name, column in parent.metadata_columns.items()
        },
        excluded_samples=dropped,
        excluded_variables=list(parent.excluded_variables),
        column_roles=dict(parent.column_roles),
        source=parent.source,
        derived_from=parent.version_id,
        array_path=array_path,
    )
    add_dataset(path, entry.dataset, version)
    return version


def role_of(version: DatasetVersion, column: str) -> ColumnRole:
    """What `column` is for in `version`: chosen (#371), or as the import read it.

    A metadata column nobody gave a role is a class when it has two or more
    values - the rule `shell/classColumns.ts` applied before roles could be
    chosen - and a group otherwise.
    """
    if column in version.column_roles:
        return version.column_roles[column]
    return read_role(column, version.targets, version.metadata_columns)


def read_role(
    column: str, targets: dict[str, list[float]], metadata: dict[str, list[str]]
) -> ColumnRole:
    """The role a column has as a reader read it, before anyone chose one:
    numeric reference values are a target, and a metadata column is a class
    when it has two or more values and a group otherwise (#433: the import
    preview shows this, so it names what the import will make)."""
    if column in targets:
        return "target"
    return "class" if len(set(metadata[column])) >= 2 else "group"


def class_label(value: float) -> str:
    """A reference value written as a class label: `1.0` is the class `1`."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def apply_roles(
    targets: dict[str, list[float]],
    metadata: dict[str, list[str]],
    chosen: dict[str, Literal["class", "group"]],
    ids: list[str],
    changes: dict[str, ColumnRole],
) -> tuple[dict[str, list[float]], dict[str, list[str]], dict[str, Literal["class", "group"]]]:
    """Columns moved to the roles `changes` names: what a version's targets,
    metadata and chosen roles become (#371). Shared by a derived version and
    an import with roles chosen in the preview (#433), so the two cannot
    disagree about what a role means.
    """

    targets = dict(targets)
    metadata = dict(metadata)
    chosen = dict(chosen)
    for name, role in changes.items():
        if role == "ignore":
            targets.pop(name, None)
            metadata.pop(name, None)
            chosen.pop(name, None)
        elif role == "target":
            values: list[float] = []
            for row, label in enumerate(metadata[name]):
                try:
                    values.append(float(label))
                except ValueError:
                    raise ProjectError(
                        f"{name!r} cannot be a target: sample {ids[row]!r} has {label!r}, "
                        "which is not a number."
                    ) from None
            targets[name] = values
            del metadata[name]
            chosen.pop(name, None)
        else:
            labels = metadata.get(name) or [class_label(value) for value in targets.pop(name)]
            if role == "class" and len(set(labels)) < 2:
                raise ProjectError(
                    f"{name!r} cannot be a class: it has one value ({labels[0]!r} on every "
                    "sample), and a classifier needs two to separate."
                )
            metadata[name] = labels
            chosen[name] = "class" if role == "class" else "group"
    return targets, metadata, chosen


def derive_roles(
    directory: str | os.PathLike[str], parent: DatasetVersion, roles: dict[str, ColumnRole]
) -> DatasetVersion:
    """A new version of `parent`'s dataset with the columns `roles` names given those roles (#371).

    The spectra are the parent's, so the array and its hash are reused; what
    changes is which columns are targets and which are metadata, and that is
    what a run on the new version reads. `role_changes` records what changed
    and `derived_from` from what, so the change is lineage and is undone by
    pointing the pipeline back at the parent.
    """
    path = Path(directory)
    known = set(parent.targets) | set(parent.metadata_columns)
    unknown = sorted(set(roles) - known)
    if unknown:
        raise ProjectError(
            f"version {parent.version} has no column {', '.join(map(repr, unknown))}. "
            f"It has: {', '.join(sorted(known)) or 'none'}."
        )
    changes = {name: role for name, role in roles.items() if role_of(parent, name) != role}
    if not changes:
        raise ProjectError(
            "the roles chosen are the roles the columns already have: change at least one "
            "role, or cancel."
        )
    ids = parent.sample_ids or [f"row {row + 1}" for row in range(parent.n_samples)]
    targets, metadata, chosen = apply_roles(
        parent.targets, parent.metadata_columns, parent.column_roles, ids, changes
    )

    entry = next(
        (e for e in read_datasets(path) if e.dataset.dataset_id == parent.dataset_id), None
    )
    if entry is None:
        raise ProjectError(f"dataset {parent.dataset_id} is not in this project.")
    # Validated rather than copied, so the shape checks run on what changed.
    version = DatasetVersion.model_validate(
        parent.model_dump()
        | {
            "version_id": uuid.uuid4(),
            "version": max(v.version for v in entry.versions) + 1,
            "targets": targets,
            "metadata_columns": metadata,
            "column_roles": chosen,
            "role_changes": changes,
            "excluded_samples": [],
            "derived_from": parent.version_id,
            "created_at": datetime.now(UTC),
        }
    )
    add_dataset(path, entry.dataset, version)
    return version


# --- The pipeline store ---------------------------------------------------
#
# One pipeline per project. The table could hold more; the screens cannot. The
# frontend has asked for `pipelines/current` since its first commit, which is
# the shape this matches: a project is a dataset and the recipe being built on
# it. A second pipeline is a schema question and a screen that does not exist.


def read_pipeline(directory: str | os.PathLike[str]) -> Pipeline | None:
    """The project's pipeline, or `None` if nothing has been built yet.

    Newest first, so a table that somehow holds two answers the same way the
    single file it replaced did: the last write wins.
    """
    path = Path(directory)
    with _session(path) as session:
        row = session.scalars(
            select(db.PipelineRow).order_by(
                db.PipelineRow.created_at.desc(), db.PipelineRow.pipeline_id
            )
        ).first()
    if row is None:
        return None
    try:
        return Pipeline.model_validate_json(row.document)
    except ValidationError as error:
        raise ProjectError(
            f"the pipeline in {db.database_path(path)} is not valid: {error}"
        ) from error


def write_pipeline(directory: str | os.PathLike[str], pipeline: Pipeline) -> None:
    path = Path(directory)
    with _session(path) as session:
        session.merge(_pipeline_row(pipeline))
        session.commit()


def read_layout(directory: str | os.PathLike[str]) -> dict[NodeId, dict[str, float]]:
    """Where the canvas put each node.

    Kept in its own table, deliberately outside `Pipeline` and therefore
    outside `Pipeline.content_hash()`: moving a node must not change the
    science, and must not invalidate an executor cache entry either.
    `design/data-model.md` says so and #83's keys depend on it. A separate
    table rather than a column on `pipeline` is the same argument in schema
    form - writing a position touches a different row than the recipe.

    **Keyed on the pipeline, not `.first()`.** A project can hold more than one
    row here - `start_pipeline` writes one when the project is created, and the
    canvas writes another against whichever pipeline is current. Taking the
    first row returned every position the canvas wrote to the wrong graph and
    generated one for the right one, which is #170: the write succeeded, the
    read looked past it, and a dragged node came back where it started.
    """
    path = Path(directory)
    pipeline = read_pipeline(path)
    if pipeline is None:
        return {}
    with _session(path) as session:
        row = session.get(db.PipelineLayoutRow, str(pipeline.pipeline_id))
        document = json.loads(row.document) if row is not None else None
    if not isinstance(document, dict):
        return {}
    return {
        str(node): {"x": float(place.get("x", 0.0)), "y": float(place.get("y", 0.0))}
        for node, place in document.items()
        if isinstance(place, dict)
    }


def write_layout(directory: str | os.PathLike[str], layout: dict[NodeId, dict[str, float]]) -> None:
    """Record where the canvas put each node, against the project's pipeline.

    A layout with no pipeline to belong to is refused rather than stored: the
    row is keyed on the pipeline, and a position for a graph that does not
    exist is a coordinate nobody can draw.
    """
    path = Path(directory)
    pipeline = read_pipeline(path)
    if pipeline is None:
        raise ProjectError(f"{path} has no pipeline for a layout to belong to.")
    with _session(path) as session:
        session.merge(_layout_row(pipeline.pipeline_id, layout))
        session.commit()


# --- The executor's cache index -------------------------------------------


def read_cache_index(directory: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Every cache key this project holds, against the arrays it produced.

    References, which is why it is in the database rather than beside the
    arrays it names: `PROPOSAL.md` §11 keeps contents in files and everything
    that points at them here. One list per key, one entry per fold below a
    split.
    """
    path = Path(directory)
    with _session(path) as session:
        rows = session.scalars(select(db.CacheEntryRow)).all()
    index: dict[str, list[str]] = {}
    for row in rows:
        stored = json.loads(row.document)
        if isinstance(stored, list):
            index[row.key] = [str(entry) for entry in stored]
    return index


def write_cache_index(directory: str | os.PathLike[str], index: dict[str, list[str]]) -> None:
    """Record every entry in `index`, replacing any it already holds.

    ponytail: the index only grows - an edited-away node's entry stays, and so
    does its array. Pruning wants a mark-and-sweep against the pipelines in the
    project, which needs a list of them to sweep against.
    """
    path = Path(directory)
    with _session(path) as session:
        for key, stored in index.items():
            session.merge(_cache_row(key, stored))
        session.commit()


def read_experiments(
    directory: str | os.PathLike[str], limit: int | None = None
) -> list[Experiment]:
    """Every experiment this project has recorded, most recently started first.

    The table has kept them all since #121; until #209 only the newest was ever
    read. Ordering is `started_at` descending with the id as a tiebreak, which
    is `read_experiment`'s order - that one is this list's head, and the two
    cannot disagree about which run is current.

    A record that no longer validates is skipped rather than refusing the whole
    history: one run written by a version whose schema has since moved should
    cost its own row, not every other run in the project. `read_experiment`
    keeps its stricter contract, because a caller asking for *the* experiment
    gets an answer or an error rather than silence.
    """
    path = Path(directory)
    with _session(path) as session:
        rows = session.scalars(
            select(db.ExperimentRow)
            .order_by(db.ExperimentRow.started_at.desc(), db.ExperimentRow.experiment_id)
            .limit(limit)
        ).all()

    experiments: list[Experiment] = []
    for row in rows:
        try:
            experiments.append(Experiment.model_validate_json(row.document))
        except ValidationError:
            continue
    return experiments


def read_experiment(directory: str | os.PathLike[str]) -> Experiment | None:
    """The last experiment recorded, or `None` if nothing has been run.

    The file this replaced held exactly one; the table keeps every one it is
    given and this returns the most recently started. `read_experiments` is the
    whole history, in this same order, and this is its head.
    """
    path = Path(directory)
    with _session(path) as session:
        row = session.scalars(
            select(db.ExperimentRow).order_by(
                db.ExperimentRow.started_at.desc(), db.ExperimentRow.experiment_id
            )
        ).first()
    if row is None:
        return None
    try:
        return Experiment.model_validate_json(row.document)
    except ValidationError as error:
        raise ProjectError(
            f"the experiment in {db.database_path(path)} is not valid: {error}"
        ) from error


def write_experiment(directory: str | os.PathLike[str], experiment: Experiment) -> None:
    """Record a run, numbering it if it is new (#481).

    The number is one past the highest given, or past the count of runs for a
    project whose older runs were recorded before numbers existed, so a run
    keeps its "Run N" when older runs are deleted.
    """
    path = Path(directory)
    with _session(path) as session:
        if experiment.number is None:
            previous = session.get(db.ExperimentRow, str(experiment.experiment_id))
            if previous is not None:
                number = json.loads(previous.document).get("number")
            else:
                rows = session.scalars(select(db.ExperimentRow.document)).all()
                numbers = [json.loads(row).get("number") or 0 for row in rows]
                number = max([len(rows), *numbers]) + 1
            experiment = experiment.model_copy(update={"number": number})
        session.merge(_experiment_row(experiment))
        session.commit()


def delete_experiment(directory: str | os.PathLike[str], experiment_id: str) -> bool:
    """Remove one experiment's row (#414). False if there was none.

    Rows only: the result files are the caller's to remove after this commits,
    because which of them another run still needs is the executor's question.
    """
    with _session(Path(directory)) as session:
        row = session.get(db.ExperimentRow, experiment_id)
        if row is None:
            return False
        session.delete(row)
        session.commit()
    return True


# --- The model registry ---------------------------------------------------


def read_models(directory: str | os.PathLike[str]) -> list[Model]:
    """Every model this project has saved, most recently created first.

    A row that no longer validates is skipped rather than refusing the whole
    registry, which is `read_experiments`' rule and is right for the same
    reason: one model written by a version whose schema has since moved should
    cost its own row, not every other model in the project.
    """
    path = Path(directory)
    with _session(path) as session:
        rows = session.scalars(
            select(db.ModelRow).order_by(db.ModelRow.created_at.desc(), db.ModelRow.model_id)
        ).all()

    models: list[Model] = []
    for row in rows:
        try:
            models.append(Model.model_validate_json(row.document))
        except ValidationError:
            continue
    return models


def read_model(directory: str | os.PathLike[str], model_id: str) -> Model | None:
    """One saved model, or `None` if this project has no such row.

    Stricter than `read_models`: a caller asking for *this* model gets it or an
    error, never silence, because a row that cannot be read is the answer to
    the question rather than one entry in a list.
    """
    path = Path(directory)
    with _session(path) as session:
        row = session.get(db.ModelRow, model_id)
        document = None if row is None else row.document
    if document is None:
        return None
    try:
        return Model.model_validate_json(document)
    except ValidationError as error:
        raise ProjectError(
            f"model {model_id} in {db.database_path(path)} is not valid: {error}"
        ) from error


def write_model(directory: str | os.PathLike[str], model: Model) -> None:
    """Record one saved model. The artifact itself is already on disk.

    This never touches the artifact: `artifact.write_artifact` wrote the file
    and returned its hash, and what lands here is the reference to it. A
    `Model` whose `artifact_path` pointed outside the project directory would
    break the promise that a project directory is self-contained, so the
    caller resolves it inside — `api.py` does, through `resolve_inside`.
    """
    path = Path(directory)
    with _session(path) as session:
        session.merge(_model_row(model))
        session.commit()


def delete_model(directory: str | os.PathLike[str], model_id: str) -> Model | None:
    """Remove one saved model's row and return what it was, or `None` (#414).

    The artifact file goes after this commits, by the caller: a file removed
    before a commit that then failed would leave a row naming nothing.
    """
    model = read_model(directory, model_id)
    if model is None:
        return None
    with _session(Path(directory)) as session:
        row = session.get(db.ModelRow, model_id)
        if row is not None:
            session.delete(row)
        session.commit()
    return model


def delete_version(directory: str | os.PathLike[str], version_id: str) -> DatasetVersion | None:
    """Remove one dataset version's row, and its dataset's when it was the last (#414).

    Whether anything still depends on it is the caller's check; its array is
    the caller's to remove after this commits, if no other version shares it.
    """
    with _session(Path(directory)) as session:
        row = session.get(db.DatasetVersionRow, version_id)
        if row is None:
            return None
        version = DatasetVersion.model_validate_json(row.document)
        dataset_id = row.dataset_id
        session.delete(row)
        session.flush()
        remaining = session.scalars(
            select(db.DatasetVersionRow).where(db.DatasetVersionRow.dataset_id == dataset_id)
        ).first()
        if remaining is None:
            dataset = session.get(db.DatasetRow, dataset_id)
            if dataset is not None:
                session.delete(dataset)
        session.commit()
    return version


# --- The array store ------------------------------------------------------


def write_array(directory: str | os.PathLike[str], values: object) -> tuple[str, str]:
    """Store one matrix and return its path within the project and its content hash.

    The path is relative — `arrays/<sha256>.npy` — because it is recorded in a
    `DatasetVersion` that travels with the directory. The hash is the same
    string a `DatasetVersion.content_hash` takes, `sha256:` and sixty-four hex
    digits, and it is the hash of the stored float64 bytes: it identifies what
    is on disk, which is what a later read can actually be checked against.

    `as_float64` is the same contract every kernel enforces, so a NaN or a 1-D
    array is refused here with the message it would have been refused with
    three steps later.
    """
    path = Path(directory)
    _require_project(path)
    stored = as_float64(values, "array")

    blob = _npy_bytes(stored)
    digest = hashlib.sha256(blob).hexdigest()
    relative = f"{ARRAYS_DIR}/{digest}.npy"
    target = path / ARRAYS_DIR / f"{digest}.npy"

    # Content-addressed, so an identical array is already stored and rewriting
    # it would only risk truncating a file something else is reading.
    if not target.exists():
        temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(blob)
            temporary.replace(target)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            raise ProjectError(f"cannot write {target}: {error.strerror}") from error

    return relative, f"sha256:{digest}"


def read_array(directory: str | os.PathLike[str], array_path: str) -> NDArray[np.float64]:
    """Read a stored matrix back as float64, ready for a kernel.

    `array_path` is the relative path a `DatasetVersion` recorded. It is
    resolved inside the project directory and refused if it points outside it:
    §4.3 calls localhost a trust boundary, and this path arrives from a client
    over HTTP one issue later.
    """
    path = Path(directory)
    target = resolve_inside(path, array_path)
    if not target.exists():
        raise ProjectError(f"{array_path} is recorded but missing from {path}.")

    try:
        stored = np.load(target, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ProjectError(f"cannot read the array at {array_path}: {error}") from error
    return as_float64(stored, array_path)


def _npy_bytes(values: NDArray[np.float64]) -> bytes:
    """Serialise to `.npy` in memory, so the bytes can be hashed before they land.

    Hashing the file after writing it would name a file by a digest taken from
    a different read, and would mean writing a file whose name is not yet known.
    """
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def is_project(directory: str | os.PathLike[str]) -> bool:
    """Whether this directory is a project - the database is the marker.

    Public because `api.py` decides whether to create or open, and the answer
    is a fact about the directory layout, which is this module's to know. It
    asked for `project.json` by name until the database replaced it.
    """
    directory = Path(directory)
    # A directory written before the database counts: `open_project` reads it
    # into one on the way past, and answering "no" here would send `api.py` to
    # `create_project`, which refuses over an existing project.
    return db.database_path(directory).exists() or (directory / PROJECT_FILE).exists()


def _require_project(path: Path) -> None:
    """The database is the marker: a directory with one is a project."""
    if not db.database_path(path).exists():
        raise ProjectError(f"{path} is not a project directory: it has no {db.DATABASE_FILE}.")


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve `relative` under `root`, refusing anything that escapes it."""
    if Path(relative).is_absolute():
        raise ProjectError(
            f"{relative} is an absolute path. Paths recorded in a project are relative to it."
        )
    root_resolved = root.resolve()
    target = (root_resolved / relative).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ProjectError(f"{relative} points outside the project directory.")
    return target


# --- The registry of known projects ---------------------------------------


def config_dir() -> Path:
    """Where the list of projects the user has opened is kept.

    Mirrors `datasets.cache_dir`: an explicit override first, then the XDG
    variable, then the conventional home directory. This is the one piece of
    state that lives outside every project, because it is the one thing a
    project directory cannot know — that the user has it.
    """
    override = os.environ.get("CHEMOMETRICS_CONFIG_HOME")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "chemometrics-workbench"


def known_projects() -> list[dict[str, str]]:
    """The projects this user has created or opened, most recently opened first.

    Entries whose directory has since been moved, unmounted or deleted are
    still listed. Pruning them silently is how a project on an external drive
    disappears while the drive is unplugged; whether an entry still resolves is
    the caller's question and `Path.exists` answers it.
    """
    registry = config_dir() / REGISTRY_FILE
    if not registry.exists():
        return []
    try:
        entries = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        # The registry is a convenience, not a record of anything. A corrupt
        # one costs the user a re-open; refusing to start would cost more.
        return []
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict) and "directory" in entry]


def forget_project(directory: str | os.PathLike[str]) -> None:
    """Drop a directory from the registry. The project itself is untouched."""
    wanted = str(Path(directory).resolve())
    remaining = [entry for entry in known_projects() if entry.get("directory") != wanted]
    _write_registry(remaining)


def _remember(path: Path, project: Project) -> None:
    """Record that this project exists, newest first, without duplicates.

    Two things this deliberately does not do, both because `open_project` is on
    the path of every HTTP request that touches a project:

    **It does not rewrite the registry when nothing would change.** A server
    answering six queries on one page load opened the project six times, and
    each open rewrote a file shared by every project on the machine. The
    registry says which projects exist and which was opened last; re-recording
    the same directory as the newest entry says nothing new, so it is skipped.

    **It never fails the open.** The registry is a convenience - `known_projects`
    already says so by returning `[]` for a corrupt one - and a project that
    cannot be listed is still a project that can be used. Before this, two
    concurrent requests racing on the write turned a `GET` into a 500.
    """
    directory = str(path.resolve())
    entries = known_projects()
    if entries and entries[0].get("directory") == directory:
        return

    entry = {
        "directory": directory,
        "project_id": str(project.project_id),
        "name": project.name,
        "last_opened": datetime.now(UTC).isoformat(),
    }
    others = [item for item in entries if item.get("directory") != directory]
    with contextlib.suppress(ProjectError, OSError):
        _write_registry([entry, *others])


def _write_registry(entries: list[dict[str, str]]) -> None:
    directory = config_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ProjectError(f"cannot write the project registry: {error.strerror}") from error
    write_json(directory / REGISTRY_FILE, entries)
