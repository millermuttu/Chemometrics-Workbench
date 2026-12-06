"""Core data models for the Chemometrics Workbench.

These are the schema for the reproducibility model described in PROPOSAL.md
section 8: a pipeline is a serialisable DAG of typed steps, datasets are
identified by content hash rather than filename, and an experiment captures
everything needed to reproduce its own result.

Design notes worth knowing before changing anything here:

* An Experiment stores a *snapshot* of the pipeline it ran, not a reference to
  it. Pipelines are edited constantly; without the snapshot, editing one would
  silently invalidate the provenance of every experiment that used it.
* A SplitSpec holds strategy and seed. The resolved index sets live on the
  Experiment, because they are a fact about one run rather than part of the
  recipe. Storing them means a split survives a change in library version.
* Node parameters use discriminated unions rather than free-form dicts, so an
  invalid pipeline fails at parse time instead of halfway through a ten-minute
  cross-validation.

The invariants these models enforce are exercised in tests/test_models.py.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------
# shared
# --------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


class Base(BaseModel):
    """Mutable entity base."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Frozen(BaseModel):
    """Value objects that must not change once recorded."""

    model_config = ConfigDict(extra="forbid", frozen=True)


NodeId = str
ContentHash = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class AxisKind(StrEnum):
    WAVELENGTH_NM = "wavelength_nm"
    WAVENUMBER_CM1 = "wavenumber_cm-1"
    RAMAN_SHIFT_CM1 = "raman_shift_cm-1"
    INDEX = "index"


class TaskKind(StrEnum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    DECOMPOSITION = "decomposition"


class ExperimentStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------


class Environment(Frozen):
    """Captured at execution time so a result can be explained years later."""

    app_version: str
    python_version: str
    platform: str
    packages: dict[str, str] = Field(
        default_factory=dict,
        description="Version of every package that can move a number: numpy, scipy, "
        "and any algorithm-providing dependency. Not scikit-learn, which is a "
        "development dependency and never runs here.",
    )
    recorded_at: datetime = Field(default_factory=_now)


class SourceFile(Frozen):
    """Where a dataset came from, and what read it."""

    filename: str
    file_hash: ContentHash
    reader: str = Field(description="Reader module, e.g. 'jcamp_dx' or 'bruker_opus'.")
    reader_version: str
    imported_at: datetime = Field(default_factory=_now)
    corrections: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description="What the user corrected in the import preview, each field to the value "
        "chosen over the detected one (#336). Left out of the dump when nothing was.",
    )


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------


class VariableAxis(Frozen):
    """The x-axis shared by every spectrum in a dataset."""

    kind: AxisKind
    values: list[float] = Field(min_length=1)
    unit: str | None = None

    @model_validator(mode="after")
    def _monotonic(self) -> Self:
        pairs = list(pairwise(self.values))
        if not (all(a < b for a, b in pairs) or all(a > b for a, b in pairs)):
            raise ValueError("variable axis must be strictly monotonic")
        return self


#: What a column of a dataset is for (#371). A target is a reference value a
#: regression models; a class is a metadata column a classifier separates; a
#: group is a metadata column a split keeps together (replicates, batches) and
#: is not offered as a class; an ignored column is left out of the version.
ColumnRole = Literal["target", "class", "group", "ignore"]


class DatasetVersion(Frozen):
    """An immutable snapshot of a 2-D dataset: n_samples x n_variables.

    Identified by the hash of its contents, never by filename. Renaming a file
    must not break lineage; silently editing one must not go unnoticed.
    """

    version_id: UUID = Field(default_factory=uuid4)
    dataset_id: UUID
    version: int = Field(ge=1)
    content_hash: ContentHash
    n_samples: int = Field(gt=0)
    n_variables: int = Field(gt=0)
    axis: VariableAxis
    sample_ids: list[str] = Field(default_factory=list)
    targets: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Reference values by property name, e.g. {'moisture': [...]}.",
    )
    metadata_columns: dict[str, list[str]] = Field(default_factory=dict)
    excluded_samples: list[int] = Field(
        default_factory=list,
        description=(
            "Rows of the `derived_from` version this one leaves out, as positional indices "
            "into that version (#270). The rows are gone from this version's array, ids, "
            "targets and metadata, so everything downstream runs on what is left."
        ),
    )
    excluded_variables: list[int] = Field(default_factory=list)
    column_roles: dict[str, Literal["class", "group"]] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description=(
            "Metadata columns whose role the user chose (#371). A column not named here is a "
            "class when it has two or more values, as it was before roles could be chosen."
        ),
    )
    role_changes: dict[str, ColumnRole] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description=(
            "The roles this version changed from its `derived_from` parent, each column to the "
            "role it was given (#371). Left out of the dump when it changed none."
        ),
    )
    source: SourceFile | None = None
    derived_from: UUID | None = Field(
        default=None,
        description="Parent version, when this one came from an edit rather than an import.",
    )
    array_path: str = Field(
        description="Path within the project directory. The database never stores contents."
    )
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def _shapes_agree(self) -> Self:
        if len(self.axis.values) != self.n_variables:
            raise ValueError(
                f"axis has {len(self.axis.values)} values but n_variables is {self.n_variables}"
            )
        if self.sample_ids and len(self.sample_ids) != self.n_samples:
            raise ValueError(f"{len(self.sample_ids)} sample ids for {self.n_samples} samples")
        for name, values in self.targets.items():
            if len(values) != self.n_samples:
                raise ValueError(
                    f"target {name!r} has {len(values)} values for {self.n_samples} samples"
                )
        return self


class Dataset(Base):
    """Named container for an ordered series of versions."""

    dataset_id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    name: str = Field(min_length=1)
    description: str = ""
    created_at: datetime = Field(default_factory=_now)


# --------------------------------------------------------------------------
# pipeline: preprocessing steps
# --------------------------------------------------------------------------


class SNV(Frozen):
    kind: Literal["snv"] = "snv"


class MSC(Frozen):
    kind: Literal["msc"] = "msc"
    # No "supplied": the kernel's MSCTransformer takes a reference spectrum,
    # but a step has no field to carry one, so a saved pipeline could never
    # express it and the executor could only raise. Re-adding it means adding
    # the spectrum's field too, which is additive and needs no migration.
    reference: Literal["mean", "median"] = Field(
        default="mean", description="Spectrum each one is regressed on: the mean or the median."
    )


class SavitzkyGolay(Frozen):
    kind: Literal["savgol"] = "savgol"
    window_length: int = Field(gt=2, description="Variables in the window; odd.")
    polyorder: int = Field(
        ge=0, description="Degree of the polynomial fitted in the window; below the window."
    )
    deriv: int = Field(
        default=0, ge=0, le=2, description="Derivative taken: 0 smooths, 1 or 2 differentiates."
    )

    @model_validator(mode="after")
    def _valid_window(self) -> Self:
        if self.window_length % 2 == 0:
            raise ValueError(
                f"window_length must be odd, and {self.window_length} is even: "
                f"use {self.window_length - 1} or {self.window_length + 1}."
            )
        if self.polyorder >= self.window_length:
            raise ValueError(
                f"polyorder must be less than window_length, and {self.polyorder} is not below "
                f"{self.window_length}: lower polyorder, or widen the window."
            )
        if self.deriv > self.polyorder:
            raise ValueError(
                f"deriv cannot exceed polyorder: derivative {self.deriv} needs polyorder "
                f"{self.deriv} or more, and it is {self.polyorder}."
            )
        return self


class _OddWindow(Frozen):
    """A centred window of `window_length` variables (`smoothing-and-baselines.md` §10)."""

    window_length: int = Field(gt=2, description="Variables in the window; odd.")

    @model_validator(mode="after")
    def _odd(self) -> Self:
        if self.window_length % 2 == 0:
            raise ValueError(
                f"window_length must be odd, and {self.window_length} is even: "
                f"use {self.window_length - 1} or {self.window_length + 1}."
            )
        return self


class MovingAverage(_OddWindow):
    kind: Literal["moving_average"] = "moving_average"


class MedianFilter(_OddWindow):
    kind: Literal["median"] = "median"


class GaussianSmooth(Frozen):
    kind: Literal["gaussian"] = "gaussian"
    sigma: float = Field(gt=0, description="Standard deviation of the kernel, in variables.")


class WhittakerSmooth(Frozen):
    kind: Literal["whittaker"] = "whittaker"
    lam: float = Field(gt=0, description="Smoothness: the weight on the second differences.")


class MeanCentre(Frozen):
    kind: Literal["mean_centre"] = "mean_centre"


class Autoscale(Frozen):
    kind: Literal["autoscale"] = "autoscale"
    ddof: int = Field(
        default=1, ge=0, le=1, description="Denominator convention for the standard deviation."
    )


class Normalise(Frozen):
    kind: Literal["normalise"] = "normalise"
    norm: Literal["l1", "l2", "max", "area"] = Field(
        default="l2",
        description="What each spectrum is divided by: its L1, L2 or max norm, or its sum.",
    )


class BaselineCorrect(Frozen):
    kind: Literal["baseline"] = "baseline"
    method: Literal["asls", "rubberband", "polynomial"] = Field(
        default="asls", description="How the baseline is estimated before it is subtracted."
    )
    order: int | None = Field(
        default=None, ge=0, description="Polynomial order, when method is polynomial."
    )
    lam: float | None = Field(default=None, gt=0, description="Smoothness, when method is asls.")
    p: float | None = Field(default=None, gt=0, lt=1, description="Asymmetry, when method is asls.")


class RangeSelect(Frozen):
    kind: Literal["range_select"] = "range_select"
    start: float = Field(description="Lower end of the kept range, in axis units, inclusive.")
    end: float = Field(description="Upper end of the kept range, in axis units, inclusive.")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError(
                f"start must be less than end, and {self.start:g} is not below {self.end:g}: "
                "swap them, or widen the range."
            )
        return self


class SelectVariables(Frozen):
    """Keep the variables at explicit column positions of this step's input (#280).

    What "Apply selection" from a VIP threshold, iPLS or CARS writes into the
    pipeline, so a selection is part of the recipe and of its lineage rather
    than a property of one result. Not fitted, and foldable: it is a fixed
    column subset. The positions are stored sorted and without repeats, so one
    selection has one content hash however it was listed.
    """

    kind: Literal["select_variables"] = "select_variables"
    indices: list[int] = Field(
        min_length=1, description="Column positions kept, counted from 0 in this step's input."
    )
    chosen_by: Literal["vip", "coefficients", "ipls", "cars"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "The method that chose the positions, if one did (#283). A selection chosen "
            "from the data shares its samples with any validation below it, which "
            "checks.py says."
        ),
    )

    @model_validator(mode="after")
    def _canonical(self) -> Self:
        if min(self.indices) < 0:
            raise ValueError(
                f"variable positions are counted from 0, so {min(self.indices)} is not one."
            )
        canonical = sorted(set(self.indices))
        if canonical != self.indices:
            object.__setattr__(self, "indices", canonical)
        return self


PreprocessStep = Annotated[
    SNV
    | MSC
    | SavitzkyGolay
    | MovingAverage
    | MedianFilter
    | GaussianSmooth
    | WhittakerSmooth
    | MeanCentre
    | Autoscale
    | Normalise
    | BaselineCorrect
    | RangeSelect
    | SelectVariables,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------
# pipeline: splits and estimators
# --------------------------------------------------------------------------


def _unset(value: object) -> bool:
    return value is None


def _empty(value: object) -> bool:
    return not value


class _Grouped(Frozen):
    """`group_by` names a metadata column whose rows always fall on one side
    together (`metrics-and-validation.md` §8.8, #329). It is left out of the dump
    when unset, so a split written before grouping existed serialises, and
    therefore hashes into its cache key, as it did. Declared on each split rather
    than here so it follows the split's own fields in the inspector.
    """

    @model_validator(mode="after")
    def _not_grouped_and_stratified(self) -> Self:
        if getattr(self, "group_by", None) is not None and getattr(self, "stratify_by", None):
            raise ValueError(
                "a split is either grouped or stratified, not both: dealing whole groups "
                "into folds while balancing a class within each is not specified (§8.8)."
            )
        return self


class TrainTestSplit(_Grouped):
    kind: Literal["train_test"] = "train_test"
    test_size: float = Field(gt=0, lt=1, description="Share of the rows held out for testing.")
    seed: int = Field(
        default=42, description="Seeds the random generator, so the same seed gives the same split."
    )
    stratify_by: str | None = Field(
        default=None,
        description="Metadata column whose levels each keep their share of the held-out rows.",
    )
    group_by: str | None = Field(
        default=None,
        exclude_if=_unset,
        description="Metadata column whose rows stay together, such as one sample's replicates.",
    )


class KFoldSplit(_Grouped):
    kind: Literal["kfold"] = "kfold"
    n_splits: int = Field(ge=2, description="Folds; each row is held out in exactly one.")
    shuffle: bool = Field(
        default=True, description="Shuffle the rows before folding; off keeps them in file order."
    )
    seed: int = Field(
        default=42, description="Seeds the random generator, so the same seed gives the same split."
    )
    # Left out of the dump when unset, so a K-fold written before stratification
    # existed (#268) serialises, and therefore hashes into its cache key, as it did.
    stratify_by: str | None = Field(
        default=None,
        exclude_if=_unset,
        description="Metadata column whose levels each keep their share of the held-out rows.",
    )
    group_by: str | None = Field(
        default=None,
        exclude_if=_unset,
        description="Metadata column whose rows stay together, such as one sample's replicates.",
    )


class RepeatedKFoldSplit(Frozen):
    kind: Literal["repeated_kfold"] = "repeated_kfold"
    n_splits: int = Field(ge=2, description="Folds in each repeat.")
    n_repeats: int = Field(ge=2, description="Times the K-fold is run, each with seed + repeat.")
    seed: int = Field(default=42, description="Seed of the first repeat; repeat r uses seed + r.")


class LeaveOneOut(_Grouped):
    """Leave-one-out, or leave-one-group-out when `group_by` is set (§8.4, §8.8)."""

    kind: Literal["loo"] = "loo"
    group_by: str | None = Field(
        default=None,
        exclude_if=_unset,
        description="Metadata column whose rows stay together, such as one sample's replicates.",
    )


class ExternalSet(Frozen):
    kind: Literal["external"] = "external"
    validation_version_id: UUID = Field(
        description="The imported dataset version the model is tested on."
    )


SplitSpec = Annotated[
    TrainTestSplit | KFoldSplit | RepeatedKFoldSplit | LeaveOneOut | ExternalSet,
    Field(discriminator="kind"),
]


class PLSAlgorithm(StrEnum):
    NIPALS = "nipals"
    SIMPLS = "simpls"


class PCASpec(Frozen):
    kind: Literal["pca"] = "pca"
    n_components: int = Field(ge=1, description="Principal components extracted.")


class PLSRegressionSpec(Frozen):
    kind: Literal["pls"] = "pls"
    n_components: int = Field(ge=1, description="Latent variables.")
    algorithm: PLSAlgorithm = Field(
        default=PLSAlgorithm.NIPALS,
        description="NIPALS or SIMPLS; for one response they give the same predictions.",
    )
    target: str = Field(description="Which target column in the dataset is being modelled.")


class PCRSpec(Frozen):
    kind: Literal["pcr"] = "pcr"
    n_components: int = Field(ge=1, description="Principal components regressed on.")
    target: str = Field(description="Which target column in the dataset is being modelled.")


class RidgeSpec(Frozen):
    """`penalised-regression.md`: least squares with a penalty on the squared coefficients."""

    kind: Literal["ridge"] = "ridge"
    alpha: float = Field(default=1.0, gt=0, description="Penalty on the squared coefficients.")
    target: str = Field(description="Which target column in the dataset is being modelled.")


class OPLSDASpec(Frozen):
    """`opls.md` §8: OPLS on a two-class dummy, assigned as two-class PLS-DA is."""

    kind: Literal["oplsda"] = "oplsda"
    n_orthogonal: int = Field(
        default=1, ge=0, description="Orthogonal components, removed before the predictive one."
    )
    class_column: str = Field(description="Which metadata column holds the class labels.")


class OPLSSpec(Frozen):
    """`opls.md`: one predictive component and `n_orthogonal` orthogonal ones."""

    kind: Literal["opls"] = "opls"
    n_orthogonal: int = Field(
        default=1, ge=0, description="Orthogonal components, removed before the predictive one."
    )
    target: str = Field(description="Which target column in the dataset is being modelled.")


class SVRSpec(Frozen):
    """`svr.md`: epsilon-SVR on principal component scores, as `SVMSpec` for a classifier."""

    kind: Literal["svr"] = "svr"
    kernel: Literal["linear", "rbf"] = Field(
        default="rbf", description="Linear, or a radial basis function for a curved response."
    )
    C: float = Field(default=1.0, gt=0, description="Penalty on a residual outside the tube.")
    epsilon: float = Field(
        default=0.1, ge=0, description="Half-width of the tube residuals inside cost nothing."
    )
    gamma: float | None = Field(
        default=None,
        gt=0,
        description="RBF width. Unset is 1 / (A var(T)), scikit-learn's 'scale'.",
    )
    n_components: int = Field(ge=1, description="Principal components the kernel is taken on.")
    target: str = Field(description="Which target column in the dataset is being modelled.")


class MLRSpec(Frozen):
    """`mlr.md`: ordinary least squares, for a selected set of variables."""

    kind: Literal["mlr"] = "mlr"
    target: str = Field(description="Which target column in the dataset is being modelled.")


class ElasticNetSpec(Frozen):
    """`penalised-regression.md` §3: an L1 and an L2 penalty; `l1_ratio = 1` is the Lasso."""

    kind: Literal["elastic_net"] = "elastic_net"
    alpha: float = Field(default=1.0, gt=0, description="Overall strength of the penalty.")
    l1_ratio: float = Field(
        default=0.5, gt=0, le=1, description="Share of the penalty that is L1; 1 is the Lasso."
    )
    target: str = Field(description="Which target column in the dataset is being modelled.")


class SIMCASpec(Frozen):
    kind: Literal["simca"] = "simca"
    n_components: int = Field(ge=1, description="Components in every class's PCA.")
    class_column: str = Field(description="Which metadata column holds the class labels.")


class LDASpec(Frozen):
    kind: Literal["lda"] = "lda"
    n_components: int = Field(ge=1, description="Principal components the discriminant uses.")
    class_column: str = Field(description="Which metadata column holds the class labels.")


class KNNSpec(Frozen):
    kind: Literal["knn"] = "knn"
    k: int = Field(ge=1, description="Neighbours that vote.")
    n_components: int = Field(ge=1, description="Principal components distances are taken in.")
    class_column: str = Field(description="Which metadata column holds the class labels.")


class SVMSpec(Frozen):
    """`svm.md`: a C-SVM on principal component scores, one-vs-one."""

    kind: Literal["svm"] = "svm"
    kernel: Literal["linear", "rbf"] = Field(
        default="rbf", description="Linear, or a radial basis function for curved boundaries."
    )
    C: float = Field(default=1.0, gt=0, description="Penalty on a margin violation.")
    gamma: float | None = Field(
        default=None,
        gt=0,
        description="RBF width. Unset is 1 / (A var(T)), scikit-learn's 'scale'.",
    )
    n_components: int = Field(ge=1, description="Principal components the kernel is taken on.")
    class_column: str = Field(description="Which metadata column holds the class labels.")


class QDASpec(Frozen):
    """`qda.md`: one Gaussian per class on principal component scores."""

    kind: Literal["qda"] = "qda"
    n_components: int = Field(ge=1, description="Principal components the model is fitted on.")
    reg_param: float = Field(
        default=0.0, ge=0, le=1, description="Shrinkage of each class's covariance toward one."
    )
    class_column: str = Field(description="Which metadata column holds the class labels.")


class LogisticSpec(Frozen):
    """`logistic-regression.md`: L2-penalised logistic regression on principal
    component scores, binomial for two classes and multinomial for more."""

    kind: Literal["logistic"] = "logistic"
    C: float = Field(default=1.0, gt=0, description="Inverse strength of the L2 penalty.")
    n_components: int = Field(ge=1, description="Principal components the model is fitted on.")
    class_column: str = Field(description="Which metadata column holds the class labels.")


class PLSDASpec(Frozen):
    kind: Literal["plsda"] = "plsda"
    n_components: int = Field(ge=1, description="Latent variables.")
    algorithm: PLSAlgorithm = Field(
        default=PLSAlgorithm.NIPALS,
        description="NIPALS or SIMPLS; for one response they give the same predictions.",
    )
    class_column: str = Field(description="Which metadata column holds the class labels.")


EstimatorSpec = Annotated[
    PCASpec
    | PLSRegressionSpec
    | PCRSpec
    | RidgeSpec
    | ElasticNetSpec
    | MLRSpec
    | SVRSpec
    | OPLSSpec
    | OPLSDASpec
    | PLSDASpec
    | SIMCASpec
    | LDASpec
    | KNNSpec
    | SVMSpec
    | LogisticSpec
    | QDASpec,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------
# pipeline: nodes and graph
# --------------------------------------------------------------------------


class SourceNode(Frozen):
    type: Literal["source"] = "source"
    id: NodeId
    inputs: tuple[()] = ()
    version_id: UUID


class PreprocessNode(Frozen):
    type: Literal["preprocess"] = "preprocess"
    id: NodeId
    inputs: tuple[NodeId]
    step: PreprocessStep


class SplitNode(Frozen):
    type: Literal["split"] = "split"
    id: NodeId
    inputs: tuple[NodeId]
    spec: SplitSpec


class EstimatorNode(Frozen):
    type: Literal["estimator"] = "estimator"
    id: NodeId
    inputs: tuple[NodeId]
    spec: EstimatorSpec


PipelineNode = Annotated[
    SourceNode | PreprocessNode | SplitNode | EstimatorNode, Field(discriminator="type")
]


class Pipeline(Frozen):
    """A serialisable DAG. Executing one is the only path from data to result.

    Frozen because experiments embed a snapshot: editing means producing a new
    Pipeline, which keeps every prior experiment's provenance intact.
    """

    pipeline_id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    name: str = Field(min_length=1)
    nodes: list[PipelineNode] = Field(min_length=1)
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def _valid_dag(self) -> Self:
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            repeated = sorted({nid for nid in ids if ids.count(nid) > 1})
            raise ValueError(
                f"node ids must be unique, and {', '.join(map(repr, repeated))} "
                "appears more than once: rename or remove the copy."
            )
        known = set(ids)
        for node in self.nodes:
            for parent in node.inputs:
                if parent not in known:
                    raise ValueError(f"node {node.id!r} references unknown input {parent!r}")
        if not any(n.type == "source" for n in self.nodes):
            raise ValueError("pipeline needs at least one source node")

        by_id = {n.id: n for n in self.nodes}
        state: dict[NodeId, int] = {}  # 0 = visiting, 1 = done

        def visit(nid: NodeId) -> None:
            mark = state.get(nid)
            if mark == 1:
                return
            if mark == 0:
                raise ValueError(f"pipeline contains a cycle through node {nid!r}")
            state[nid] = 0
            for parent in by_id[nid].inputs:
                visit(parent)
            state[nid] = 1

        for nid in ids:
            visit(nid)
        return self

    def estimator_inputs(self) -> list[tuple[NodeId, NodeId]]:
        """`(node, estimator)` for every node fed by an estimator (#296).

        An estimator produces a model, not an array, so nothing can sit below
        it. Not a validator: a pipeline saved before this was checked must
        still load, so the write and the run refuse it instead.
        """
        estimators = {node.id for node in self.nodes if node.type == "estimator"}
        return [
            (node.id, parent)
            for node in self.nodes
            for parent in node.inputs
            if parent in estimators
        ]

    def content_hash(self) -> str:
        """Stable hash of the recipe, ignoring identity and timestamps.

        Two pipelines that would compute the same thing hash the same, which is
        what makes "these two models differ only in preprocessing" answerable.
        """
        payload = self.model_dump_json(include={"nodes"})
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()

    def terminal_nodes(self) -> list[PipelineNode]:
        consumed = {p for n in self.nodes for p in n.inputs}
        return [n for n in self.nodes if n.id not in consumed]


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------


class ResolvedSplit(Frozen):
    """The index sets a split actually produced, stored so the run can be repeated."""

    node_id: NodeId
    train_indices: list[list[int]] = Field(
        description="One list per fold; a single entry for a plain split."
    )
    test_indices: list[list[int]]

    @model_validator(mode="after")
    def _folds_match(self) -> Self:
        if len(self.train_indices) != len(self.test_indices):
            raise ValueError("train and test index sets must have the same number of folds")
        return self


class Metrics(Frozen):
    """Named explicitly, because metric definitions vary between packages.

    The definition used for each is documented per algorithm; see PROPOSAL.md
    section 10. `extra` carries anything algorithm-specific.
    """

    rmsec: float | None = None
    rmsecv: float | None = None
    rmsep: float | None = None
    r2: float | None = None
    q2: float | None = None
    bias: float | None = None
    explained_variance: list[float] | None = None
    accuracy: float | None = None
    extra: dict[str, float] = Field(default_factory=dict)


class Experiment(Base):
    """One execution of a pipeline against one dataset version."""

    experiment_id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    pipeline_snapshot: Pipeline = Field(
        description=(
            "Frozen copy of the pipeline as it was when run. Not a reference: pipelines get edited."
        )
    )
    dataset_version_id: UUID
    dataset_content_hash: ContentHash
    status: ExperimentStatus = ExperimentStatus.PENDING
    resolved_splits: list[ResolvedSplit] = Field(default_factory=list)
    metrics: Metrics | None = None
    node_metrics: dict[str, Metrics] = Field(
        default_factory=dict,
        exclude_if=_empty,
        description=(
            "Each estimator node's own metrics, by node id (#434). `metrics` is the last "
            "estimator's; a run with two shows both here. Absent on runs recorded before."
        ),
    )
    environment: Environment | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = Field(default=None, description="A failed experiment is a result. Keep it.")
    name: str | None = Field(
        default=None,
        exclude_if=_unset,
        description="What the user called this run (#414). Absent, the outline numbers it.",
    )
    number: int | None = Field(
        default=None,
        ge=1,
        exclude_if=_unset,
        description=(
            "The run's number in its project, given once when it is first recorded (#481), so "
            "a run keeps its number when older ones are deleted. Absent on runs recorded before."
        ),
    )

    @model_validator(mode="after")
    def _status_consistent(self) -> Self:
        if self.status == ExperimentStatus.FAILED and not self.error:
            raise ValueError("a failed experiment must record its error")
        if self.status == ExperimentStatus.SUCCEEDED and self.environment is None:
            raise ValueError("a succeeded experiment must record its environment")
        return self

    @property
    def pipeline_hash(self) -> str:
        return self.pipeline_snapshot.content_hash()


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------


class Model(Base):
    """A fitted model produced by an experiment, saved for prediction and export."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, protected_namespaces=())

    model_id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    experiment_id: UUID
    name: str = Field(min_length=1)
    task: TaskKind
    node_id: NodeId = Field(description="Which estimator node in the pipeline produced this.")
    artifact_path: str = Field(
        description="Fitted parameters on disk; the database stores the reference only."
    )
    artifact_hash: ContentHash
    metrics: Metrics
    created_at: datetime = Field(default_factory=_now)


class Project(Base):
    project_id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1)
    description: str = ""
    directory: str = Field(
        description="Project directory on the user's disk. Datasets and artifacts live here."
    )
    created_at: datetime = Field(default_factory=_now)
    keep_runs: int = Field(
        default=20,
        ge=1,
        description=(
            "How many unnamed runs are kept (#481). Older ones are deleted after each run; a "
            "named run and a run a saved model came from are never counted or deleted."
        ),
    )
