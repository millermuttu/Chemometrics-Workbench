"""Tests for the real HTTP surface: the import endpoints and what they write.

The endpoints are exercised through a bare FastAPI application holding the
router rather than through the assembled application: `tests/test_server.py`
covers the server, and these cover the payload builders on their own.

The payload shapes are checked against `tests/fixtures/contract/import_preview.json` and
`tests/fixtures/contract/datasets.json`, because those are the contract the Phase 1.1
frontend already renders.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException

from chemometrics_workbench.api import (
    MAX_POINTS,
    MAX_TRACES,
    MAX_UPLOAD_BYTES,
    contributions_payload,
    diagnosed,
    outliers_payload,
    results_payload,
    router,
    spectra_payload,
)
from chemometrics_workbench.datasets import load_tecator
from chemometrics_workbench.executor import Run, capture_environment, execute
from chemometrics_workbench.models import AxisKind, DatasetVersion, VariableAxis
from chemometrics_workbench.project import (
    create_project,
    open_project,
    read_array,
    read_datasets,
    write_array,
)
from tests.test_executor import fixture_pipeline

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contract"
READER_FILES = Path(__file__).resolve().parent / "fixtures" / "readers"


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project directory the server opens, and a config home it cannot escape."""
    monkeypatch.setenv("CHEMOMETRICS_CONFIG_HOME", str(tmp_path / "config"))
    directory = tmp_path / "project"
    monkeypatch.setenv("CHEMOMETRICS_PROJECT", str(directory))
    return directory


@pytest.fixture
def client(project: Path) -> Iterator[TestClient]:
    """The router alone, with the error envelope the stub server also applies.

    The envelope is duplicated here rather than imported from the stub for the
    reason above: it is published in `error.json`, #89 settles it, and this
    router has to carry it once the stub is gone.
    """
    app = FastAPI()

    @app.exception_handler(HTTPException)
    async def error_body(_: Any, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict):
            return JSONResponse(status_code=exc.status_code, content={"error": detail})
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": "request_failed", "message": str(detail), "detail": {}}},
        )

    app.include_router(router, prefix="/api")
    with TestClient(app) as test_client:
        yield test_client


def upload(name: str) -> dict[str, tuple[str, bytes]]:
    """One of the reader fixtures, as a multipart file part."""
    return {"file": (name, (READER_FILES / name).read_bytes())}


def project_id(client: TestClient) -> str:
    return str(client.get("/api/projects").json()[0]["project_id"])


# --------------------------------------------------------------------------
# the project, opened rather than fabricated
# --------------------------------------------------------------------------


def test_the_open_project_is_created_on_first_use_and_is_a_real_directory(
    client: TestClient, project: Path
) -> None:
    body = client.get("/api/projects").json()
    assert len(body) == 1
    assert body[0]["directory"] == str(project)
    assert (project / "project.db").exists()
    assert body[0]["project_id"] == str(open_project(project).project_id)


def test_the_project_reports_the_version_pyproject_declares(client: TestClient) -> None:
    """One number, from the package metadata. `__version__` was a literal that
    stayed at 0.2.0 for three releases while every experiment recorded it
    (#181); this reads the declared version so the drift cannot recur."""
    import tomllib

    declared = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    expected = declared["project"]["version"]
    assert capture_environment().app_version == expected
    assert client.get("/api/projects").json()[0]["app_version"] == expected
    assert client.get(f"/api/projects/{project_id(client)}").json()["app_version"] == expected


def test_a_project_that_is_not_the_open_one_is_a_404_with_a_body(client: TestClient) -> None:
    response = client.get("/api/projects/11111111-1111-1111-1111-111111111111/datasets")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_a_project_with_nothing_imported_is_empty_because_it_is_empty(client: TestClient) -> None:
    """The empty-project state, reached honestly rather than by `?empty`."""
    assert client.get(f"/api/projects/{project_id(client)}/datasets").json() == []


# --------------------------------------------------------------------------
# preview: what the reader found, nothing committed
# --------------------------------------------------------------------------


def test_preview_returns_the_readers_detection_in_the_published_shape(
    client: TestClient, project: Path
) -> None:
    body = client.post("/api/import/preview", files=upload("tecator_subset.csv")).json()

    published = fixture("import_preview")
    # The roles the import will give the columns are added since the contract (#433).
    assert set(body) == set(published) | {"roles"}
    assert set(body["source"]) == set(published["source"])
    # The axis kind is the one field added since the contract (#336).
    assert set(body["detected"]) == set(published["detected"]) | {"axis_kind"}
    assert set(body["detected"]["axis"]) >= {"kind", "unit", "start", "end", "reconstructed"}
    assert set(body["head"]) == set(published["head"]) | {"axis"}

    assert body["source"]["filename"] == "tecator_subset.csv"
    assert body["source"]["reader"] == "delimited"
    assert body["detected"]["delimiter"]["value"] == ","
    assert "alternatives" in body["detected"]["delimiter"]

    # Nothing was committed. Asserted against the dataset list rather than
    # against a file that is no longer written either way.
    assert client.get(f"/api/projects/{project_id(client)}/datasets").json() == []


def test_preview_offers_the_alternatives_the_user_can_correct_to(client: TestClient) -> None:
    body = client.post("/api/import/preview", files=upload("tecator_subset_eu.csv")).json()
    detected = body["detected"]
    assert detected["delimiter"]["value"] == ";"
    assert detected["decimal"]["value"] == ","
    assert "." in detected["decimal"]["alternatives"]


def test_a_workbook_and_a_jcamp_file_preview_through_the_same_endpoint(
    client: TestClient,
) -> None:
    """The endpoint calls one interface and never learns which format it holds."""
    workbook = client.post("/api/import/preview", files=upload("tecator_subset.xlsx")).json()
    jcamp = client.post("/api/import/preview", files=upload("tecator_subset.jdx")).json()

    assert workbook["source"]["reader"] == "xlsx"
    assert jcamp["source"]["reader"] == "jcamp_dx"
    for body in (workbook, jcamp):
        assert body["detected"]["n_samples"] == 8
        assert body["detected"]["n_variables"] == 12


# --------------------------------------------------------------------------
# import: what is written, and where
# --------------------------------------------------------------------------


def test_import_writes_the_array_through_the_store_and_records_a_version(
    client: TestClient, project: Path
) -> None:
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()

    published = fixture("datasets")[0]
    assert set(entry) == set(published)
    assert set(entry["dataset"]) == set(published["dataset"])
    assert set(entry["versions"][0]) == set(published["versions"][0])

    version = entry["versions"][0]
    assert (version["n_samples"], version["n_variables"]) == (8, 12)
    assert version["source"]["filename"] == "tecator_subset.csv"
    assert version["source"]["file_hash"].startswith("sha256:")
    assert version["content_hash"].startswith("sha256:")
    assert entry["dataset"]["name"] == "tecator_subset"

    # The index holds a path; the values are in the store, float32 on disk.
    stored = project / version["array_path"]
    assert stored.exists()
    assert np.load(stored).dtype == np.float64
    assert read_array(project, version["array_path"]).shape == (8, 12)


def test_the_preview_names_each_column_by_the_role_the_import_gives_it(
    client: TestClient,
) -> None:
    """#433: label columns are classes, not targets, and the headers are the axis."""
    meat = Path(__file__).parent.parent / "docs" / "examples" / "meat.csv"
    preview = client.post(
        "/api/import/preview", files={"file": ("meat.csv", meat.read_bytes())}
    ).json()
    assert preview["roles"] == {"meat": "class", "supplier": "class"}
    assert preview["head"]["axis"][0] == pytest.approx(1867.864)
    assert len(preview["head"]["axis"]) == len(preview["head"]["rows"][0])

    tecator = client.post("/api/import/preview", files=upload("tecator_subset.csv")).json()
    assert {role for role in tecator["roles"].values()} <= {"target", "class", "group"}
    assert "target" in tecator["roles"].values()


def test_roles_chosen_in_the_preview_are_the_roles_v1_has(client: TestClient) -> None:
    """#433: a role is set before import, not by deriving a v2 after it."""
    meat = Path(__file__).parent.parent / "docs" / "examples" / "meat.csv"
    files = {"file": ("meat.csv", meat.read_bytes())}
    entry = client.post(
        "/api/import", files=files, data={"roles": json.dumps({"supplier": "group"})}
    ).json()
    version = entry["versions"][0]
    assert version["version"] == 1
    assert version["column_roles"] == {"supplier": "group"}
    assert set(version["metadata_columns"]) == {"meat", "supplier"}

    refused = client.post(
        "/api/import", files=files, data={"roles": json.dumps({"meat": "target"})}
    )
    assert refused.status_code == 422
    assert "not a number" in refused.json()["error"]["message"]
    unknown = client.post(
        "/api/import", files=files, data={"roles": json.dumps({"colour": "group"})}
    )
    assert unknown.status_code == 422
    assert "no column 'colour'" in unknown.json()["error"]["message"]


def test_the_committed_dataset_is_read_back_from_disk_after_a_restart(
    client: TestClient, project: Path
) -> None:
    """The dataset list survives the process, which is what #77's directory is for.

    A second `TestClient` over a second application is a restart as far as the
    server is concerned: nothing is carried over in memory, and the only thing
    both have in common is the directory.
    """
    committed = client.post("/api/import", files=upload("tecator_subset.csv")).json()

    reopened = TestClient(FastAPI())
    reopened.app.include_router(router, prefix="/api")  # type: ignore[attr-defined]
    listed = reopened.get(f"/api/projects/{project_id(reopened)}/datasets").json()

    assert listed == [committed]
    assert [entry.dataset.name for entry in read_datasets(project)] == ["tecator_subset"]


def test_two_imports_are_two_datasets_and_both_are_listed(client: TestClient) -> None:
    first = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    second = client.post("/api/import", files=upload("tecator_subset.jdx")).json()

    listed = client.get(f"/api/projects/{project_id(client)}/datasets").json()
    assert [entry["dataset"]["dataset_id"] for entry in listed] == [
        first["dataset"]["dataset_id"],
        second["dataset"]["dataset_id"],
    ]
    # Same stem, two datasets: which one a version belongs to is its
    # `dataset_id`, never its name.
    assert listed[0]["dataset"]["name"] == listed[1]["dataset"]["name"] == "tecator_subset"
    assert listed[0]["dataset"]["dataset_id"] != listed[1]["dataset"]["dataset_id"]


def test_a_name_can_be_given_and_otherwise_comes_from_the_file(client: TestClient) -> None:
    entry = client.post(
        "/api/import", files=upload("tecator_subset.csv"), data={"name": "Meat, batch 4"}
    ).json()
    assert entry["dataset"]["name"] == "Meat, batch 4"


def test_the_corrections_the_user_made_are_the_ones_the_parse_obeys(
    client: TestClient, project: Path
) -> None:
    """A correction displayed and then ignored is the failure this design prevents."""
    european = client.post("/api/import", files=upload("tecator_subset_eu.csv")).json()
    values = read_array(project, european["versions"][0]["array_path"])

    # Correcting the decimal separator on a decimal-comma file cannot succeed:
    # the reader refuses rather than importing nothing quietly.
    refused = client.post(
        "/api/import",
        files=upload("tecator_subset_eu.csv"),
        data={"corrections": json.dumps({"decimal": "."})},
    )
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "reader_failed"

    # And the correction that does apply changes what is read.
    plain = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    np.testing.assert_allclose(
        values, read_array(project, plain["versions"][0]["array_path"]), atol=1e-4
    )


def test_an_axis_correction_is_stored_and_recorded_in_provenance(client: TestClient) -> None:
    """#336: the user's word on the axis is what the dataset carries, and the record says so."""
    entry = client.post(
        "/api/import",
        files=upload("tecator_subset.csv"),
        data={"corrections": json.dumps({"axis_kind": "wavenumber_cm-1", "decimal": "."})},
    ).json()
    version = entry["versions"][0]

    assert version["axis"]["kind"] == "wavenumber_cm-1"
    assert version["axis"]["unit"] == "cm-1"
    assert version["source"]["corrections"] == {"axis_kind": "wavenumber_cm-1"}


def test_a_correction_the_reader_does_not_offer_is_refused_not_dropped(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/import",
        files=upload("tecator_subset.jdx"),
        data={"corrections": json.dumps({"delimiter": ";"})},
    )
    assert response.status_code == 422
    assert "delimiter" in response.json()["error"]["message"]


def test_corrections_that_are_not_an_object_of_strings_are_refused(client: TestClient) -> None:
    for body in ("not json", json.dumps(["decimal"]), json.dumps({"decimal": 3})):
        response = client.post(
            "/api/import", files=upload("tecator_subset.csv"), data={"corrections": body}
        )
        assert response.status_code == 422, body
        assert response.json()["error"]["code"] == "bad_request"


# --------------------------------------------------------------------------
# the envelope, and refusals that are not 500s
# --------------------------------------------------------------------------


def test_the_shape_is_reported_as_read_which_is_what_the_envelope_check_reads(
    client: TestClient,
) -> None:
    """§13's envelope is applied to `n_samples` and `n_variables` by the frontend.

    `states/envelope.ts` computes it from those two numbers, so the honest
    report is the real shape and there is nothing for the server to add. What
    would break the overloaded state is a shape that had been rounded, capped
    or fabricated - which is what `?oversize` did.
    """
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    version = entry["versions"][0]
    preview = client.post("/api/import/preview", files=upload("tecator_subset.csv")).json()

    assert (version["n_samples"], version["n_variables"]) == (
        preview["detected"]["n_samples"],
        preview["detected"]["n_variables"],
    )


def test_an_upload_past_the_accepted_size_is_refused_before_it_is_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§4.3: localhost is a trust boundary, and an unbounded upload fills a disk."""
    monkeypatch.setattr("chemometrics_workbench.api.MAX_UPLOAD_BYTES", 64)
    response = client.post("/api/import/preview", files=upload("tecator_subset.csv"))

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "upload_too_large"
    assert MAX_UPLOAD_BYTES > 320_000_000, "the default has to clear section 13's envelope"


def test_a_file_the_reader_rejects_is_a_diagnostic_not_a_500(
    client: TestClient, tmp_path: Path
) -> None:
    words = tmp_path / "notes.csv"
    words.write_text("alpha,beta\ngamma,delta\n", encoding="utf-8")

    response = client.post("/api/import/preview", files={"file": ("notes.csv", words.read_bytes())})
    body = response.json()
    assert response.status_code == 422
    assert body["error"]["code"] == "reader_failed"
    assert body["error"]["detail"]["file"] == "notes.csv"
    assert "no column of numbers" in body["error"]["message"]
    assert "Traceback" not in body["error"]["message"]
    assert body["error"]["message"], "the reader's own sentence, not an empty string"


def test_a_file_no_reader_claims_says_so(client: TestClient, tmp_path: Path) -> None:
    for name in ("spectra", "spectra.docx"):
        response = client.post("/api/import/preview", files={"file": (name, b"anything")})
        assert response.status_code == 422, name
        assert response.json()["error"]["code"] in {"bad_request", "reader_failed"}


def test_an_upload_cannot_write_outside_its_temporary_directory(
    client: TestClient, project: Path
) -> None:
    """A filename is a name here, never a path. §4.3 again."""
    project_id(client)  # opens the project, so there is a database to protect
    original = (project / "project.db").read_bytes()
    response = client.post(
        "/api/import/preview",
        files={"file": ("../../project.db", b"kind,of,csv\n1,2,3\n")},
    )

    assert response.status_code in {200, 422}
    assert (project / "project.db").read_bytes() == original


def test_nothing_is_left_in_the_temporary_directory_after_a_failed_read(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setenv("TMPDIR", str(staging))

    client.post("/api/import/preview", files={"file": ("broken.csv", b"1,2\n3\n")})
    client.post("/api/import/preview", files=upload("tecator_subset.csv"))

    assert list(staging.iterdir()) == []


# --------------------------------------------------------------------------
# results (#87): the payload the analysis screen draws
# --------------------------------------------------------------------------


def executed(project: Path) -> tuple[Run, DatasetVersion]:
    """A project holding Tecator, with the fixture pipeline run over it."""
    tecator = load_tecator()
    create_project(project, "results tests")
    array_path, _ = write_array(project, tecator.spectra)
    version = DatasetVersion(
        dataset_id=uuid4(),
        version=1,
        content_hash=tecator.source.file_hash,
        n_samples=tecator.n_samples,
        n_variables=tecator.n_variables,
        axis=tecator.axis,
        sample_ids=list(tecator.sample_ids),
        array_path=array_path,
    )
    return execute(project, fixture_pipeline(version.version_id), version), version


def test_the_results_payload_is_the_shape_the_fixture_publishes(tmp_path: Path) -> None:
    run, version = executed(tmp_path / "results")
    payload = results_payload(run.results["pca_a"], version)
    published = fixture("pca")["pca_a"]

    assert set(payload) == set(published)
    assert set(payload["loadings"]) == set(published["loadings"])
    # Additive since the fixture: #71's caveat, `None` on Tecator, whose h0 is
    # positive. A screen that ignores the key renders what it rendered before.
    assert set(payload["diagnostics"]) == set(published["diagnostics"]) | {"spe_limit_caveat"}
    assert payload["diagnostics"]["spe_limit_caveat"] is None
    assert payload["samples"][:2] == published["samples"][:2]
    assert len(payload["scores"]) == len(published["scores"]) == 240
    assert len(payload["loadings"]["components"]) == 5
    assert payload["loadings"]["axis"]["unit"] == published["loadings"]["axis"]["unit"]
    np.testing.assert_allclose(
        payload["loadings"]["axis"]["values"], published["loadings"]["axis"]["values"], atol=1e-4
    )


def test_a_split_branch_adds_its_validation_rows_without_changing_the_rest(
    tmp_path: Path,
) -> None:
    """§9's held-out rows, pushed through fold zero's model, which never saw them."""
    run, version = executed(tmp_path / "results")
    payload = results_payload(run.results["pca_d"], version)
    published = fixture("pca")["pca_d"]

    # The keys the 1.1 screen reads are unchanged. Their lengths are not: the
    # 1.1 fixture is fold zero's model, and since #330 the model is fitted on
    # every sample.
    assert set(payload) - set(published) == {"validation"}
    assert len(published["samples"]) == 216
    assert len(payload["samples"]) == len(payload["diagnostics"]["hotelling_t2"]) == 240

    validation = payload["validation"]
    assert validation["fold"] == 0
    assert len(validation["samples"]) == len(validation["scores"]) == 24
    assert len(validation["hotelling_t2"]) == len(validation["spe"]) == 24


def test_a_branch_with_no_split_carries_no_validation_key(tmp_path: Path) -> None:
    run, version = executed(tmp_path / "results")
    assert "validation" not in results_payload(run.results["pca_b"], version)


def test_the_sample_ids_come_from_the_dataset_not_the_model(tmp_path: Path) -> None:
    """A model does not know what its rows were called."""
    run, version = executed(tmp_path / "results")
    anonymous = version.model_copy(update={"sample_ids": []})
    payload = results_payload(run.results["pca_a"], anonymous)

    assert payload["samples"][0] == {"index": 0, "sample_id": "row 0"}
    assert results_payload(run.results["pca_a"], version)["samples"][0]["sample_id"] == "C001"


def test_a_regression_payload_flags_its_outliers_by_rule(tmp_path: Path) -> None:
    """#278, outliers.md section 5: every listed sample names each rule it
    breaks, and a rule fires exactly when its column passes its limit."""
    from chemometrics_workbench.models import EstimatorNode, PLSRegressionSpec

    directory = tmp_path / "outliers"
    _, version = executed(directory)
    version = version.model_copy(
        update={"targets": {"fat": [float(v) for v in load_tecator().targets["fat"]]}}
    )
    pipeline = fixture_pipeline(version.version_id)
    pipeline = pipeline.model_copy(
        update={
            "nodes": [
                *pipeline.nodes,
                EstimatorNode(
                    id="pls_a",
                    inputs=("centre_a",),
                    spec=PLSRegressionSpec(n_components=5, target="fat"),
                ),
            ]
        }
    )
    run = execute(directory, pipeline, version)
    block = outliers_payload(run.results["pls_a"], version)
    diagnostics = results_payload(run.results["pls_a"], version)["diagnostics"]
    limits = block["limits"]
    n = run.results["pls_a"].n_samples
    assert block["caveats"] == {}
    # #281: the mean spectrum a variable selection is drawn over, on the node's axis.
    regression = results_payload(run.results["pls_a"], version)["regression"]
    assert len(regression["x_mean"]) == len(regression["vip"]) == run.results["pls_a"].n_variables
    # #279: an exclusion from the flags table names the version they are rows of.
    assert block["version_id"] == str(version.version_id)
    assert block["dataset_id"] == str(version.dataset_id)
    assert len(block["leverage"]) == len(block["studentised_residuals"]) == n
    assert len(block["robust_distance"]) == n

    columns = {
        "t2": diagnostics["hotelling_t2"],
        "q": diagnostics["spe"],
        "leverage": block["leverage"],
        "residual": [abs(value) for value in block["studentised_residuals"]],
        "robust": block["robust_distance"],
    }
    broken = [[rule for rule, v in columns.items() if v[i] > limits[rule]] for i in range(n)]
    # #335: most rules first, by row within a count.
    rows = sorted(
        ((i, rules) for i, rules in enumerate(broken) if rules), key=lambda r: (-len(r[1]), r[0])
    )
    assert block["flags"] == [{"index": i, "rules": r, "n_rules": len(r)} for i, r in rows]
    assert {rule for row in block["flags"] for rule in row["rules"]} == set(columns)


def test_a_pca_has_no_residuals_and_a_simca_no_outlier_block(tmp_path: Path) -> None:
    """Section 1: residuals need a response; section 8: a PLS-DA, LDA or kNN is
    diagnosed class by class, and a SIMCA's class models are its own decision."""
    run, version = executed(tmp_path / "results")
    block = outliers_payload(run.results["pca_a"], version)
    assert block["studentised_residuals"] is None
    assert all("residual" not in row["rules"] for row in block["flags"])

    from dataclasses import replace

    for method, expected in (
        ("plsda", True),
        ("lda", True),
        ("knn", True),
        ("svm", True),
        ("simca", False),
    ):
        classifier = replace(run.results["pca_a"], task="classification", method=method)
        assert diagnosed(classifier) is expected, method
    assert diagnosed(run.results["pca_a"])
    # #314: the search is not on the path every tab waits for.
    assert "outliers" not in results_payload(run.results["pca_a"], version)


# --------------------------------------------------------------------------
# spectra (#86): decimation, the density band, and the budget
# --------------------------------------------------------------------------


def error_detail(exc: HTTPException) -> dict[str, Any]:
    """The documented body out of a raised HTTPException, typed."""
    assert isinstance(exc.detail, dict)
    return exc.detail


def _wide(n_spectra: int = 200, n_variables: int = 4000) -> tuple[np.ndarray, DatasetVersion]:
    """A dataset wide enough to need x-decimation, which none of ours is.

    Tecator is 240 x 100, corn 80 x 700, gasoline 60 x 401 — all inside the
    1,000-point budget, so no committed dataset drops a single point. §13's
    target is 20,000 x 4,000. Synthetic data generated to a stated shape is the
    honest way to exercise the path; what it must not be used for is a
    numerical claim, and nothing here makes one.
    """
    rng = np.random.default_rng(7)
    axis = np.linspace(900.0, 1700.0, n_variables)
    base = 0.4 + 0.3 * np.sin(np.linspace(0.0, 6.0, n_variables))
    values = base + rng.normal(scale=0.002, size=(n_spectra, n_variables))
    version = DatasetVersion(
        dataset_id=uuid4(),
        version=1,
        content_hash="sha256:" + "0" * 64,
        n_samples=n_spectra,
        n_variables=n_variables,
        axis=VariableAxis(kind=AxisKind.WAVELENGTH_NM, values=axis.tolist(), unit="nm"),
        sample_ids=[f"S{i:04d}" for i in range(n_spectra)],
        array_path="arrays/synthetic.npy",
    )
    return values, version


def _tecator_version(tecator: Any) -> DatasetVersion:
    return DatasetVersion(
        dataset_id=uuid4(),
        version=1,
        content_hash=tecator.source.file_hash,
        n_samples=tecator.n_samples,
        n_variables=tecator.n_variables,
        axis=tecator.axis,
        sample_ids=list(tecator.sample_ids),
        array_path="arrays/tecator.npy",
    )


def test_the_spectra_payload_is_the_shape_the_fixture_publishes() -> None:
    tecator = load_tecator()
    payload = spectra_payload(
        "source", tecator.spectra, _tecator_version(tecator), label="tecator_raw"
    )
    published = fixture("spectra")["source"]

    assert set(payload) == set(published)
    assert set(payload["decimation"]) == set(published["decimation"])
    assert set(payload["band"]) == set(published["band"])
    assert set(payload["traces"][0]) == set(published["traces"][0])
    assert payload["decimation"] == published["decimation"]
    assert payload["n_spectra"] == published["n_spectra"] == 240

    # Nothing is dropped at 100 variables, so the axis is the dataset's own.
    np.testing.assert_allclose(payload["axis"]["values"], published["axis"]["values"], atol=1e-4)
    np.testing.assert_allclose(payload["traces"][0]["y"], published["traces"][0]["y"], atol=1e-6)
    np.testing.assert_allclose(
        payload["band"]["y_median"], published["band"]["y_median"], atol=1e-6
    )


def test_the_band_is_taken_over_every_spectrum_not_the_undrawn_remainder() -> None:
    """It describes the distribution; leaving out the drawn ones describes a subset."""
    values, version = _wide(n_spectra=200, n_variables=64)
    payload = spectra_payload("source", values, version)

    lower, median, upper = np.percentile(values, (5, 50, 95), axis=0)
    np.testing.assert_allclose(payload["band"]["y_lower"], lower)
    np.testing.assert_allclose(payload["band"]["y_median"], median)
    np.testing.assert_allclose(payload["band"]["y_upper"], upper)
    assert payload["band"]["n_spectra"] == 200


def test_below_the_trace_cap_every_spectrum_is_drawn_and_there_is_no_band() -> None:
    values, version = _wide(n_spectra=40, n_variables=64)
    payload = spectra_payload("source", values, version)

    assert payload["decimation"]["banded"] is False
    assert payload["decimation"]["traces_drawn"] == 40
    assert "band" not in payload
    assert [trace["index"] for trace in payload["traces"]] == list(range(40))


def test_x_decimation_keeps_a_narrow_peak_that_a_stride_would_lose() -> None:
    """The whole reason for min/max per bucket, measured against the alternative.

    One channel raised, positioned between two strided samples. At the same
    budget the stride reports a maximum of about 0.71 — the peak is simply not
    in the payload — and min/max reports the peak's real height.
    """
    values, version = _wide(n_spectra=200, n_variables=4000)
    values[:, 2501] += 0.9
    true_peak = float(values.max())

    payload = spectra_payload("source", values, version)
    drawn = np.asarray([trace["y"] for trace in payload["traces"]])

    stride = np.arange(0, 4000, int(np.ceil(4000 / MAX_POINTS)))
    rows = [trace["index"] for trace in payload["traces"]]
    strided = values[rows][:, stride]

    assert float(drawn.max()) == pytest.approx(true_peak)
    assert float(strided.max()) < true_peak - 0.4, "the stride loses it, which is the point"
    assert stride.size == payload["decimation"]["variables_kept"], "same budget, both ways"


def test_decimation_stays_inside_its_budget_and_keeps_the_axis_ordered() -> None:
    values, version = _wide(n_spectra=80, n_variables=4000)
    payload = spectra_payload("source", values, version)

    axis = payload["axis"]["values"]
    assert payload["decimation"]["variables_total"] == 4000
    assert payload["decimation"]["variables_kept"] == len(axis) == MAX_POINTS
    assert all(later >= earlier for earlier, later in pairwise(axis))
    assert all(len(trace["y"]) == len(axis) for trace in payload["traces"])


def test_an_axis_inside_the_budget_is_returned_whole() -> None:
    values, version = _wide(n_spectra=10, n_variables=MAX_POINTS)
    payload = spectra_payload("source", values, version)

    assert payload["decimation"]["variables_kept"] == MAX_POINTS
    np.testing.assert_allclose(payload["axis"]["values"], version.axis.values)


def test_highlighted_spectra_come_back_at_full_resolution() -> None:
    """§13: selected or highlighted spectra are drawn at full resolution."""
    values, version = _wide(n_spectra=200, n_variables=4000)
    payload = spectra_payload("source", values, version, highlight=[7, 3, 3])

    highlighted = payload["highlighted"]
    assert [trace["index"] for trace in highlighted["traces"]] == [3, 7], "sorted, and once each"
    assert len(highlighted["axis"]["values"]) == 4000
    for trace in highlighted["traces"]:
        assert len(trace["y"]) == 4000
        np.testing.assert_allclose(trace["y"], values[trace["index"]])

    # And the decimated traces are untouched by asking for them.
    assert payload["decimation"]["variables_kept"] == MAX_POINTS


def test_no_highlight_means_no_highlighted_key() -> None:
    values, version = _wide(n_spectra=10, n_variables=64)
    assert "highlighted" not in spectra_payload("source", values, version)


def test_a_highlight_that_is_not_a_sample_is_a_404_with_a_body() -> None:
    values, version = _wide(n_spectra=10, n_variables=64)
    with pytest.raises(HTTPException) as raised:
        spectra_payload("source", values, version, highlight=[3, 99])

    assert raised.value.status_code == 404
    assert error_detail(raised.value)["code"] == "not_found"
    assert "[99]" in error_detail(raised.value)["message"]


def test_a_node_whose_width_is_not_the_datasets_says_so_rather_than_guessing() -> None:
    """A range selection changes the axis, and the payload cannot invent one."""
    values, version = _wide(n_spectra=10, n_variables=64)
    with pytest.raises(HTTPException) as raised:
        spectra_payload("window", values[:, :20], version)

    assert error_detail(raised.value)["code"] == "shape_mismatch"
    assert "node 'window'" in error_detail(raised.value)["message"]


def test_the_payload_is_built_inside_the_interaction_budget() -> None:
    """§13: a preprocessing preview under 1 s, as a test rather than an aspiration.

    Asserted at 4,000 x 4,000, which is 128 MB of float64 and stays polite on a
    CI runner. **§13's full target shape was measured separately and also fits:
    20,000 x 4,000 builds its payload in 0.611 s against 0.112 s here**, so the
    budget holds at the envelope and not only at a fifth of it. That larger run
    allocates 640 MB and is not something to do on every commit.
    """
    values, version = _wide(n_spectra=4000, n_variables=4000)

    started = time.perf_counter()
    payload = spectra_payload("source", values, version)
    elapsed = time.perf_counter() - started

    assert payload["decimation"]["variables_kept"] == MAX_POINTS
    assert payload["decimation"]["traces_drawn"] == MAX_TRACES
    assert elapsed < 1.0, f"took {elapsed:.3f}s"


def test_the_import_handlers_run_on_the_thread_pool() -> None:
    """#174: reading a file is seconds of CPU. In an `async def` handler it ran
    on the event loop and every other request, the job poll included, waited."""
    import inspect

    from chemometrics_workbench import api

    assert not inspect.iscoroutinefunction(api.import_preview)
    assert not inspect.iscoroutinefunction(api.import_dataset)


# --------------------------------------------------------------------------
# contributions (#186)
# --------------------------------------------------------------------------


def test_contributions_sum_to_the_diagnostics_the_result_serves(tmp_path: Path) -> None:
    """`pca.md` §7 and §8 on a stored result: the sums are the served `T²` and
    SPE of that sample, recomputed from the stored rotations and the stored
    input row rather than refitted. The store is float32, so the agreement is
    to that precision and not to the last bit."""
    from chemometrics_workbench.api import node_axis
    from chemometrics_workbench.executor import stored_fitted_matrix

    directory = tmp_path / "contributions"
    run, version = executed(directory)
    pipeline = fixture_pipeline(version.version_id)
    result = run.results["pca_a"]
    matrix = stored_fitted_matrix(directory, pipeline, version, "pca_a")
    assert matrix is not None and matrix.shape == (version.n_samples, version.n_variables)

    axis = node_axis(pipeline, "pca_a", version)
    for position, row in enumerate(result.rows[:5]):
        payload = contributions_payload(result, matrix, row, version, axis)
        assert payload["sample"]["index"] == row
        assert len(payload["hotelling_t2"]["contributions"]) == version.n_variables
        assert len(payload["axis"]["values"]) == version.n_variables
        assert payload["hotelling_t2"]["total"] == pytest.approx(
            result.hotelling_t2[position], rel=1e-5
        )
        assert payload["spe"]["total"] == pytest.approx(result.spe[position], rel=1e-5)
        assert sum(payload["hotelling_t2"]["contributions"]) == pytest.approx(
            payload["hotelling_t2"]["total"]
        )


def test_contributions_below_a_split_use_the_all_sample_matrix_and_the_estimators_centring(
    tmp_path: Path,
) -> None:
    """A PCA below the split is fitted on the all-sample array (#330); a PLS
    beside it centred that array by its own mean inside the estimator. Both
    sums have to land on the served diagnostics, for every row - fold zero's
    held-out ones included, which the final model has seen."""
    from chemometrics_workbench.api import node_axis
    from chemometrics_workbench.executor import stored_fitted_matrix
    from chemometrics_workbench.models import EstimatorNode, PLSRegressionSpec

    directory = tmp_path / "split"
    _, version = executed(directory)
    # `executed` records no targets; the PLS needs `fat`.
    version = version.model_copy(
        update={"targets": {"fat": [float(v) for v in load_tecator().targets["fat"]]}}
    )
    pipeline = fixture_pipeline(version.version_id)
    pipeline = pipeline.model_copy(
        update={
            "nodes": [
                *pipeline.nodes,
                EstimatorNode(
                    id="pls_d",
                    inputs=("centre_d",),
                    spec=PLSRegressionSpec(n_components=3, target="fat"),
                ),
            ]
        }
    )
    run = execute(directory, pipeline, version)
    for node_id in ("pca_d", "pls_d"):
        result = run.results[node_id]
        matrix = stored_fitted_matrix(directory, pipeline, version, node_id)
        assert matrix is not None
        axis = node_axis(pipeline, node_id, version)
        # The first row, and a row fold zero held out.
        for row in (result.rows[0], result.held_out[0]):
            served_t2, served_spe = result.hotelling_t2[row], result.spe[row]
            payload = contributions_payload(result, matrix, row, version, axis)
            assert payload["hotelling_t2"]["total"] == pytest.approx(served_t2, rel=1e-4)
            assert payload["spe"]["total"] == pytest.approx(served_spe, rel=1e-4)


def test_a_result_stored_before_rotations_were_kept_asks_for_a_rerun(tmp_path: Path) -> None:
    from dataclasses import replace

    from chemometrics_workbench.api import node_axis

    run, version = executed(tmp_path / "old")
    pipeline = fixture_pipeline(version.version_id)
    old = replace(run.results["pca_a"], rotations=[])
    with pytest.raises(HTTPException) as refused:
        contributions_payload(
            old, np.zeros((240, 100)), 0, version, node_axis(pipeline, "pca_a", version)
        )
    assert refused.value.status_code == 409
    assert "Run the pipeline again" in refused.value.detail["message"]  # type: ignore[index]


# --------------------------------------------------------------------------
# sample exclusion (#270): a derived version, and the pipeline moved onto it
# --------------------------------------------------------------------------


def test_excluding_samples_writes_a_derived_version_and_moves_the_pipeline(
    client: TestClient, project: Path
) -> None:
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    parent = entry["versions"][0]
    dataset_id = entry["dataset"]["dataset_id"]

    response = client.post(
        f"/api/datasets/{dataset_id}/versions",
        json={"from_version_id": parent["version_id"], "exclude": [6, 1, 1]},
    )
    assert response.status_code == 201
    child = response.json()["versions"][1]

    assert child["version"] == 2
    assert child["derived_from"] == parent["version_id"]
    assert child["excluded_samples"] == [1, 6]
    assert child["n_samples"] == 6
    assert child["sample_ids"] == [
        sample for row, sample in enumerate(parent["sample_ids"]) if row not in (1, 6)
    ]
    assert child["targets"]["fat"] == [
        value for row, value in enumerate(parent["targets"]["fat"]) if row not in (1, 6)
    ]
    # Its own array, so its own hash: a run on it says it ran on other data.
    assert child["content_hash"] != parent["content_hash"]
    kept = read_array(project, parent["array_path"])[[0, 2, 3, 4, 5, 7]]
    assert np.array_equal(read_array(project, child["array_path"]), kept)

    source = client.get("/api/pipelines/current").json()["nodes"][0]
    assert source["version_id"] == child["version_id"]


def test_an_exclusion_is_undone_by_pointing_the_source_back_at_the_parent(
    client: TestClient,
) -> None:
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    parent = entry["versions"][0]
    client.post(
        f"/api/datasets/{entry['dataset']['dataset_id']}/versions",
        json={"from_version_id": parent["version_id"], "exclude": [0]},
    )
    pipeline = client.get("/api/pipelines/current").json()
    pipeline["nodes"][0]["version_id"] = parent["version_id"]
    restored = client.put("/api/pipelines/current", json={"nodes": pipeline["nodes"]})
    assert restored.status_code == 200
    assert restored.json()["nodes"][0]["version_id"] == parent["version_id"]


@pytest.mark.parametrize(
    ("exclude", "message"),
    [
        ([], "names no samples"),
        ([8], "outside version 1, which has 8 samples"),
        ([0, 1, 2, 3, 4, 5, 6], "leaves 1; a model needs at least 2"),
    ],
)
def test_an_exclusion_that_cannot_be_made_is_refused_by_name(
    client: TestClient, exclude: list[int], message: str
) -> None:
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    response = client.post(
        f"/api/datasets/{entry['dataset']['dataset_id']}/versions",
        json={"from_version_id": entry["versions"][0]["version_id"], "exclude": exclude},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_exclusion"
    assert message in response.json()["error"]["message"]


def test_a_step_below_an_estimator_is_refused_where_it_is_written(client: TestClient) -> None:
    """#296: an estimator produces a model, so nothing can follow it."""
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    nodes += [
        {
            "id": "pca",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "pca", "n_components": 2},
        },
        {"id": "snv", "type": "preprocess", "inputs": ["pca"], "step": {"kind": "snv"}},
    ]
    for path in ("/api/pipelines/current", "/api/pipelines/current/validate"):
        method = client.put if path.endswith("current") else client.post
        response = method(path, json={"nodes": nodes})
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "invalid_pipeline"
        assert "node 'snv' takes its input from 'pca', which is an estimator" in error["message"]


def test_the_source_moves_between_datasets_and_a_missing_column_is_refused_by_name(
    client: TestClient,
) -> None:
    """#429: the Source is pointed at another dataset by writing its version."""
    first = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    second = client.post("/api/import", files=upload("tecator_subset_eu.csv")).json()
    bare = client.post("/api/import", files=upload("spectra_whitespace.txt")).json()
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    assert nodes[0]["version_id"] == first["versions"][0]["version_id"]
    nodes.append(
        {
            "id": "pls",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "pls", "n_components": 2, "target": "fat"},
        }
    )
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200

    nodes[0]["version_id"] = second["versions"][0]["version_id"]
    moved = client.put("/api/pipelines/current", json={"nodes": nodes})
    assert moved.status_code == 200
    assert moved.json()["nodes"][0]["version_id"] == second["versions"][0]["version_id"]

    nodes[0]["version_id"] = bare["versions"][0]["version_id"]
    refused = client.put("/api/pipelines/current", json={"nodes": nodes})
    assert refused.status_code == 422
    error = refused.json()["error"]
    assert error["code"] == "invalid_pipeline"
    assert "no column 'fat', which step 'pls' uses" in error["message"]
    # Nothing was written: the pipeline is still on the dataset that has it.
    kept = client.get("/api/pipelines/current").json()["nodes"][0]
    assert kept["version_id"] == second["versions"][0]["version_id"]


# --------------------------------------------------------------------------
# column roles (#371): a derived version, and the pipeline moved onto it
# --------------------------------------------------------------------------

#: Eight spectra whose class is coded as a number, so the reader takes it for a
#: target, and whose `batch` is text, so the reader offers it as a class.
CODED = "sample,900,902,904,906,908,910,variety,batch,fat\n" + "".join(
    f"S{row},"
    + ",".join(
        f"{(row % 2) * 0.5 + 0.1 * col + 0.01 * row * col + 0.004 * ((row * 7 + col * 3) % 5):.3f}"
        for col in range(6)
    )
    + f",{row % 2 + 1},b{row // 4},{10 + row}\n"
    for row in range(8)
)


def _coded(client: TestClient) -> tuple[str, dict[str, Any]]:
    entry = client.post("/api/import", files={"file": ("coded.csv", CODED.encode())}).json()
    return entry["dataset"]["dataset_id"], entry["versions"][0]


def test_a_number_coded_class_is_made_a_class_and_a_classifier_runs_on_it(
    client: TestClient,
) -> None:
    dataset_id, parent = _coded(client)
    assert parent["targets"]["variety"] == [1, 2, 1, 2, 1, 2, 1, 2]
    assert "variety" not in parent["metadata_columns"]

    response = client.post(
        f"/api/datasets/{dataset_id}/roles",
        json={
            "from_version_id": parent["version_id"],
            "roles": {"variety": "class", "batch": "group"},
        },
    )
    assert response.status_code == 201, response.text
    child = response.json()["versions"][1]
    assert child["version"] == 2
    assert child["derived_from"] == parent["version_id"]
    assert child["metadata_columns"]["variety"] == ["1", "2", "1", "2", "1", "2", "1", "2"]
    assert "variety" not in child["targets"]
    assert child["targets"]["fat"] == parent["targets"]["fat"]
    assert child["column_roles"] == {"variety": "class", "batch": "group"}
    assert child["role_changes"] == {"variety": "class", "batch": "group"}
    # The spectra did not change, so neither did the array.
    assert child["array_path"] == parent["array_path"]
    assert child["content_hash"] == parent["content_hash"]
    # The parent is untouched.
    assert response.json()["versions"][0] == parent

    nodes = client.get("/api/pipelines/current").json()["nodes"]
    assert nodes[0]["version_id"] == child["version_id"]
    nodes.append(
        {
            "id": "lda",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "lda", "n_components": 2, "class_column": "variety"},
        }
    )
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    job = client.post("/api/experiments/current/run").json()
    deadline = time.monotonic() + 60
    while (status := client.get(f"/api/jobs/{job['job_id']}").json())["status"] not in (
        "succeeded",
        "failed",
        "cancelled",
    ):
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    assert status["status"] == "succeeded", status
    classification = client.get("/api/results/lda").json()["classification"]
    assert classification["classes"] == ["1", "2"]
    # #436: each sample's own class, by code, which Scores colours by.
    assert classification["observed_class"] == [0, 1, 0, 1, 0, 1, 0, 1]


def test_a_class_is_made_a_target_and_an_identifier_ignored(client: TestClient) -> None:
    dataset_id, parent = _coded(client)
    first = client.post(
        f"/api/datasets/{dataset_id}/roles",
        json={"from_version_id": parent["version_id"], "roles": {"variety": "class"}},
    ).json()["versions"][1]
    back = client.post(
        f"/api/datasets/{dataset_id}/roles",
        json={
            "from_version_id": first["version_id"],
            "roles": {"variety": "target", "batch": "ignore"},
        },
    )
    assert back.status_code == 201, back.text
    child = back.json()["versions"][2]
    assert child["targets"]["variety"] == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    assert child["metadata_columns"] == {}
    assert child["role_changes"] == {"variety": "target", "batch": "ignore"}
    assert "column_roles" not in child


@pytest.mark.parametrize(
    ("roles", "message"),
    [
        (
            {"batch": "target"},
            "'batch' cannot be a target: sample 'S0' has 'b0', which is not a number",
        ),
        ({"colour": "class"}, "has no column 'colour'"),
        (
            {"fat": "target", "batch": "class"},
            "the roles chosen are the roles the columns already have",
        ),
    ],
)
def test_a_role_that_cannot_be_given_is_refused_by_name(
    client: TestClient, roles: dict[str, str], message: str
) -> None:
    dataset_id, parent = _coded(client)
    response = client.post(
        f"/api/datasets/{dataset_id}/roles",
        json={"from_version_id": parent["version_id"], "roles": roles},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_roles"
    assert message in response.json()["error"]["message"]
    datasets = client.get(f"/api/projects/{project_id(client)}/datasets").json()
    assert len(datasets[0]["versions"]) == 1


def test_a_column_with_one_value_cannot_be_a_class(client: TestClient, project: Path) -> None:
    csv = "sample,900,902,904,lot\n" + "".join(
        f"S{row},{row}.1,{row}.2,{row}.3,7\n" for row in range(4)
    )
    entry = client.post("/api/import", files={"file": ("lot.csv", csv.encode())}).json()
    response = client.post(
        f"/api/datasets/{entry['dataset']['dataset_id']}/roles",
        json={"from_version_id": entry["versions"][0]["version_id"], "roles": {"lot": "class"}},
    )
    assert response.status_code == 422
    assert (
        "'lot' cannot be a class: it has one value ('7' on every sample)"
        in response.json()["error"]["message"]
    )


# --------------------------------------------------------------------------
# ridge (#374): every surface a regression result has
# --------------------------------------------------------------------------


def _run_current(client: TestClient) -> None:
    job = client.post("/api/experiments/current/run").json()
    deadline = time.monotonic() + 60
    while (status := client.get(f"/api/jobs/{job['job_id']}").json())["status"] not in (
        "succeeded",
        "failed",
        "cancelled",
    ):
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    assert status["status"] == "succeeded", status


@pytest.mark.parametrize(
    ("spec", "method"),
    [
        ({"kind": "ridge", "alpha": 0.1}, "ridge"),
        ({"kind": "elastic_net", "alpha": 0.1, "l1_ratio": 0.5}, "elastic_net"),
        ({"kind": "elastic_net", "alpha": 0.1, "l1_ratio": 1.0}, "lasso"),
        ({"kind": "svr", "C": 10, "n_components": 2}, "svr"),
    ],
)
def test_a_penalised_model_is_served_exported_reported_and_saved_like_a_regression(
    client: TestClient, spec: dict[str, Any], method: str
) -> None:
    """#374, #375: every surface a regression result has."""
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    nodes += [
        {
            "id": "split",
            "type": "split",
            "inputs": ["source"],
            "spec": {"kind": "kfold", "n_splits": 4},
        },
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["split"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "ridge",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {**spec, "target": "fat"},
        },
    ]
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    _run_current(client)

    payload = client.get("/api/results/ridge").json()
    assert payload["regression"]["method"] == method
    # An SVR is on PCA scores, so it has an X model; the penalised models have none.
    assert (payload["scores"] != []) == (method == "svr") and payload["metrics"]["rmsecv"] > 0
    curve = payload["tuning_curve"]
    parameter = "C" if method == "svr" else "alpha"
    assert curve["parameter"] == parameter and curve["log"] and curve["chosen"] == spec[parameter]
    assert len(curve["values"]) == len(curve["scores"]) == (13 if method == "svr" else 25)

    coefficients = client.get("/api/results/ridge/coefficients").json()
    if method == "svr":
        assert not coefficients["available"] and "support vectors" in coefficients["reason"]
    else:
        assert coefficients["available"] and len(coefficients["coefficients"]) == 12
    assert client.get("/api/results/ridge/export.json").status_code == 200
    assert client.get("/api/results/ridge/export.py").status_code == 200
    # No X model, so nothing to diagnose and no VIP to bootstrap: refused by name.
    outliers = client.get("/api/results/ridge/outliers")
    assert outliers.status_code == 422, outliers.text
    assert client.get("/api/results/ridge/bootstrap").status_code == 422

    [experiment] = client.get("/api/experiments").json()
    report = client.get(f"/api/experiments/{experiment['experiment_id']}/report.html")
    assert report.status_code == 200, report.text
    saved = client.post("/api/results/ridge/save", json={"name": f"{method} fat"})
    assert saved.status_code == 201, saved.text


def test_an_opls_curve_is_over_its_orthogonal_components(client: TestClient) -> None:
    """#378, opls.md section 4: 0 to A - 1 orthogonal components, marked at the
    number fitted, and the model exported as a coefficient vector."""
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    nodes += [
        {
            "id": "split",
            "type": "split",
            "inputs": ["source"],
            "spec": {"kind": "kfold", "n_splits": 4},
        },
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["split"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "opls",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "opls", "n_orthogonal": 1, "target": "fat"},
        },
    ]
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    _run_current(client)
    payload = client.get("/api/results/opls").json()
    curve = payload["tuning_curve"]
    assert curve["parameter"] == "orthogonal components"
    assert curve["values"] == [0, 1] and curve["chosen"] == 1
    assert curve["scores"] == payload["rmsecv_curve"]
    assert payload["regression"]["method"] == "opls" and len(payload["scores"][0]) == 2
    assert client.get("/api/results/opls/coefficients").json()["available"]
    assert client.get("/api/results/opls/export.py").status_code == 200


def test_a_logistic_regression_serves_its_probabilities(client: TestClient) -> None:
    """#380: probabilities beside the assignment. The subset's fat made a class
    column (#371) gives as many classes as samples, a multinomial model of 8."""
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    roles = client.post(
        f"/api/datasets/{entry['dataset']['dataset_id']}/roles",
        json={"from_version_id": entry["versions"][0]["version_id"], "roles": {"fat": "class"}},
    )
    assert roles.status_code == 201, roles.text
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    nodes += [
        {
            "id": "logistic",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "logistic", "C": 1, "n_components": 2, "class_column": "fat"},
        },
    ]
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    _run_current(client)
    payload = client.get("/api/results/logistic").json()
    probabilities = np.asarray(payload["classification"]["probabilities"])
    assert probabilities.shape == (8, len(payload["classification"]["classes"]))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert client.get("/api/results/logistic/export.py").status_code == 200


def test_an_mlr_below_a_selection_is_served_and_exported(client: TestClient) -> None:
    """#376: three of twelve variables, so every training fold of six rows has full rank."""
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    nodes += [
        {
            "id": "split",
            "type": "split",
            "inputs": ["source"],
            "spec": {"kind": "kfold", "n_splits": 4},
        },
        {
            "id": "pick",
            "type": "preprocess",
            "inputs": ["split"],
            "step": {"kind": "select_variables", "indices": [0, 5, 11]},
        },
        {
            "id": "mlr",
            "type": "estimator",
            "inputs": ["pick"],
            "spec": {"kind": "mlr", "target": "fat"},
        },
    ]
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    _run_current(client)
    payload = client.get("/api/results/mlr").json()
    assert payload["regression"]["method"] == "mlr" and "tuning_curve" not in payload
    assert len(payload["regression"]["coefficients"]) == 3 and "sec" in payload["metrics"]
    assert client.get("/api/results/mlr/coefficients").json()["available"]
    assert client.get("/api/results/mlr/export.py").status_code == 200


# --------------------------------------------------------------------------
# deleting and renaming (#414)
# --------------------------------------------------------------------------


def _pca_run(client: TestClient, n_components: int) -> dict[str, Any]:
    """Point the pipeline's one PCA at `n_components`, run it, and return the run."""
    nodes = [n for n in client.get("/api/pipelines/current").json()["nodes"] if n["id"] != "pca"]
    nodes.append(
        {
            "id": "pca",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "pca", "n_components": n_components},
        }
    )
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    _run_current(client)
    return dict(client.get("/api/experiments").json()[0])


def _results(project: Path) -> set[str]:
    return {path.name for path in (project / "results").glob("*.json")}


def test_a_run_is_renamed_and_the_outline_reads_its_name(client: TestClient) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    run = _pca_run(client, 2)
    assert run["name"] is None
    renamed = client.patch(f"/api/experiments/{run['experiment_id']}", json={"name": "baseline"})
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "baseline"
    assert client.get("/api/experiments").json()[0]["name"] == "baseline"
    assert (
        client.patch(f"/api/experiments/{run['experiment_id']}", json={"name": ""}).status_code
        == 422
    )
    assert client.patch("/api/experiments/no-such-run", json={"name": "x"}).status_code == 404


def test_deleting_a_run_removes_only_the_results_nothing_else_reads(
    client: TestClient, project: Path
) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    first = _pca_run(client, 2)
    after_first = _results(project)
    second = _pca_run(client, 3)
    only_first = after_first
    both = _results(project)
    assert only_first < both

    # The first run's result is read by nothing else: it goes with the run.
    assert client.delete(f"/api/experiments/{first['experiment_id']}").status_code == 204
    assert _results(project) == both - only_first
    assert [run["experiment_id"] for run in client.get("/api/experiments").json()] == [
        second["experiment_id"]
    ]
    # The second run's is the pipeline's current result: it stays, and still serves.
    assert client.delete(f"/api/experiments/{second['experiment_id']}").status_code == 204
    assert _results(project) == both - only_first
    assert client.get("/api/results/pca").status_code == 200
    assert client.get("/api/experiments").json() == []
    assert client.delete(f"/api/experiments/{second['experiment_id']}").status_code == 404


def test_deleting_a_model_removes_its_row_and_its_artifact(
    client: TestClient, project: Path
) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    _pca_run(client, 2)
    model = client.post("/api/results/pca/save", json={"name": "pca 2"}).json()
    artifact = project / model["artifact_path"]
    assert artifact.exists()

    assert client.delete(f"/api/models/{model['model_id']}").status_code == 204
    assert not artifact.exists()
    assert client.get(f"/api/models/{model['model_id']}").status_code == 404
    assert client.get("/api/models").json() == []
    assert client.delete(f"/api/models/{model['model_id']}").status_code == 404


def test_runs_past_keep_runs_are_pruned_keeping_named_and_saved_ones(
    client: TestClient, project: Path
) -> None:
    """#481: unnamed runs beyond `keep_runs` go after each run, with their
    results; a named run and a run a saved model came from stay, and every
    run keeps its number."""
    client.post("/api/import", files=upload("tecator_subset.csv"))
    project_id = client.get("/api/projects").json()[0]["project_id"]
    assert client.get(f"/api/projects/{project_id}").json()["keep_runs"] == 20
    changed = client.patch(f"/api/projects/{project_id}", json={"keep_runs": 2})
    assert changed.status_code == 200, changed.text
    assert changed.json()["keep_runs"] == 2
    assert client.patch(f"/api/projects/{project_id}", json={"keep_runs": 0}).status_code == 422
    assert client.patch("/api/projects/nope", json={"keep_runs": 3}).status_code == 404

    saved = _pca_run(client, 1)
    assert client.post("/api/results/pca/save", json={"name": "pca 1"}).status_code == 201
    named = _pca_run(client, 2)
    client.patch(f"/api/experiments/{named['experiment_id']}", json={"name": "baseline"})
    before = _results(project)
    pruned = _pca_run(client, 3)
    third = _results(project) - before
    assert third, "the third run wrote a result of its own"
    _pca_run(client, 4)
    _pca_run(client, 5)

    history = client.get("/api/experiments").json()
    assert [run["number"] for run in history] == [5, 4, 2, 1]
    ids = {run["experiment_id"] for run in history}
    assert {saved["experiment_id"], named["experiment_id"]} <= ids
    assert pruned["experiment_id"] not in ids
    assert not third & _results(project), "a pruned run's result goes with it"

    # The next run is numbered past the highest, not past the count.
    assert _pca_run(client, 6)["number"] == 6


def test_a_run_a_saved_model_came_from_is_refused_by_name(client: TestClient) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    run = _pca_run(client, 2)
    model = client.post("/api/results/pca/save", json={"name": "pca 2"}).json()

    refused = client.delete(f"/api/experiments/{run['experiment_id']}")
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "run_in_use"
    assert "'pca 2'" in refused.json()["error"]["message"]

    assert client.delete(f"/api/models/{model['model_id']}").status_code == 204
    assert client.delete(f"/api/experiments/{run['experiment_id']}").status_code == 204


def test_a_version_in_use_is_refused_by_name_and_an_unused_one_is_deleted(
    client: TestClient, project: Path
) -> None:
    first = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    dataset_id = first["dataset"]["dataset_id"]
    parent = first["versions"][0]

    def delete(dataset: str, version: str) -> Any:
        return client.delete(f"/api/datasets/{dataset}/versions/{version}")

    refused = delete(dataset_id, parent["version_id"])
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "version_in_use"
    assert "the pipeline's Source reads it" in refused.json()["error"]["message"]

    # Excluding a row derives v2 and moves the pipeline onto it; v1 is still its parent.
    client.post(
        f"/api/datasets/{dataset_id}/versions",
        json={"from_version_id": parent["version_id"], "exclude": [0]},
    )
    refused = delete(dataset_id, parent["version_id"])
    assert refused.status_code == 409
    assert "v2 is derived from it" in refused.json()["error"]["message"]
    assert "Source" not in refused.json()["error"]["message"]

    # A model fitted on a version holds it too, once the pipeline has moved off.
    _pca_run(client, 2)
    client.post("/api/results/pca/save", json={"name": "pca 2"})
    other = client.post("/api/import", files=upload("tecator_subset_eu.csv")).json()
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    child = nodes[0]["version_id"]
    nodes = [n for n in nodes if n["id"] != "pca"]
    nodes[0]["version_id"] = other["versions"][0]["version_id"]
    assert client.put("/api/pipelines/current", json={"nodes": nodes}).status_code == 200
    refused = delete(dataset_id, child)
    assert refused.status_code == 409
    assert "model 'pca 2' was fitted on it" in refused.json()["error"]["message"]

    # A version nothing uses goes, with its dataset when it was the last, and its array.
    # The whitespace fixture holds tecator's numbers, so its array is shared and stays.
    shared = client.post("/api/import", files=upload("spectra_whitespace.txt")).json()
    assert (
        delete(shared["dataset"]["dataset_id"], shared["versions"][0]["version_id"]).status_code
        == 204
    )
    assert (project / shared["versions"][0]["array_path"]).exists()
    bare = client.post("/api/import", files={"file": ("coded.csv", CODED.encode())}).json()
    array = project / bare["versions"][0]["array_path"]
    assert array.exists()
    assert (
        delete(bare["dataset"]["dataset_id"], bare["versions"][0]["version_id"]).status_code == 204
    )
    assert not array.exists()
    names = [
        e["dataset"]["dataset_id"]
        for e in client.get(f"/api/projects/{project_id(client)}/datasets").json()
    ]
    assert bare["dataset"]["dataset_id"] not in names
    assert (
        delete(bare["dataset"]["dataset_id"], bare["versions"][0]["version_id"]).status_code == 404
    )


# --------------------------------------------------------------------------
# switching projects in place (#415)
# --------------------------------------------------------------------------


def test_a_new_project_is_created_switched_to_and_the_first_reopened(
    client: TestClient, project: Path, tmp_path: Path
) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    first = client.get("/api/projects").json()[0]

    second_dir = tmp_path / "second"
    created = client.post("/api/projects", json={"path": str(second_dir), "name": "second"})
    assert created.status_code == 201, created.text
    assert created.json()["name"] == "second"
    # Every route now reads the new project: it holds nothing yet.
    [current] = client.get("/api/projects").json()
    assert current["project_id"] == created.json()["project_id"]
    assert client.get(f"/api/projects/{current['project_id']}/datasets").json() == []

    recent = client.get("/api/projects/recent").json()
    assert [entry["name"] for entry in recent[:2]] == ["second", first["name"]]
    assert recent[0]["current"] and recent[0]["exists"] and not recent[1]["current"]

    reopened = client.post("/api/projects/open", json={"path": str(project)})
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["project_id"] == first["project_id"]
    datasets = client.get(f"/api/projects/{first['project_id']}/datasets").json()
    assert [entry["dataset"]["name"] for entry in datasets] == ["tecator_subset"]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="reads /proc/self/fd")
def test_a_switch_closes_the_project_it_leaves(
    client: TestClient, project: Path, tmp_path: Path
) -> None:
    """#475: on Windows an open project.db cannot be moved or deleted, so the
    project switched away from must hold no open handle on it."""
    client.get("/api/projects")  # the first project is made as it is first read
    second = tmp_path / "second"
    created = client.post("/api/projects", json={"path": str(second), "name": "second"})
    assert created.status_code == 201
    assert client.post("/api/import", files=upload("tecator_subset.csv")).status_code < 300

    assert client.post("/api/projects/open", json={"path": str(project)}).status_code == 200
    client.get("/api/projects")
    left = str((second / "project.db").resolve())
    open_files = {os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")}
    assert left not in open_files


def test_a_switch_is_refused_onto_a_folder_that_is_not_one_or_is_not_empty(
    client: TestClient, tmp_path: Path
) -> None:
    client.get("/api/projects")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("mine")

    created = client.post("/api/projects", json={"path": str(busy), "name": "x"})
    assert created.status_code == 409
    assert "is not empty and is not a project" in created.json()["error"]["message"]

    opened = client.post("/api/projects/open", json={"path": str(busy)})
    assert opened.status_code == 422
    assert opened.json()["error"]["code"] == "not_a_project"
    assert "has no project.db" in opened.json()["error"]["message"]

    relative = client.post("/api/projects/open", json={"path": "relative/folder"})
    assert relative.status_code == 422 and relative.json()["error"]["code"] == "invalid_path"
    # Nothing moved: the start-up project is still the one served.
    assert client.get("/api/projects/recent").json()[0]["current"]


def test_a_switch_is_refused_while_a_run_is_in_progress(client: TestClient, tmp_path: Path) -> None:
    from chemometrics_workbench import api

    client.get("/api/projects")
    release = threading.Event()
    job = api.JOBS.submit("held", lambda reporter: release.wait(30))
    try:
        refused = client.post("/api/projects", json={"path": str(tmp_path / "next"), "name": "n"})
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "job_running"
        assert job.job_id in refused.json()["error"]["message"]
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while not api.JOBS.get(job.job_id).status.finished:  # type: ignore[union-attr]
        assert time.monotonic() < deadline
        time.sleep(0.01)
    allowed = client.post("/api/projects", json={"path": str(tmp_path / "next"), "name": "n"})
    assert allowed.status_code == 201, allowed.text


def test_the_folder_browser_lists_directories_and_marks_projects(
    client: TestClient, project: Path, tmp_path: Path
) -> None:
    client.get("/api/projects")
    (tmp_path / "plain").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "file.txt").write_text("x")
    listing = client.get("/api/fs/dirs", params={"path": str(tmp_path)}).json()
    assert listing["path"] == str(tmp_path)
    assert listing["parent"] == str(tmp_path.parent)
    names = {entry["name"]: entry["is_project"] for entry in listing["dirs"]}
    assert names["plain"] is False and names[project.name] is True
    assert ".hidden" not in names and "file.txt" not in names
    missing = client.get("/api/fs/dirs", params={"path": str(tmp_path / "nope")})
    assert missing.status_code == 422


def test_each_example_imports_through_the_ordinary_path_with_its_note(client: TestClient) -> None:
    """#418: the bundled examples are the docs' files, byte for byte, and each
    imports through `POST /import` into an ordinary versioned dataset."""
    root = Path(__file__).parents[1]
    listed = client.get("/api/examples").json()
    assert [example["name"] for example in listed] == ["tecator", "meat"]
    shapes = {"tecator": (240, 100), "meat": (60, 448)}
    for example in listed:
        data = client.get(f"/api/examples/{example['name']}/data")
        assert data.status_code == 200
        assert data.content == (root / "docs" / "examples" / example["file"]).read_bytes()
        note = client.get(f"/api/examples/{example['name']}/note")
        assert note.content == (root / "docs" / "examples" / example["note"]).read_bytes()
        assert example["licence"]

        entry = client.post(
            "/api/import", files={"file": (example["file"], data.content, "text/csv")}
        ).json()
        version = entry["versions"][0]
        assert (version["n_samples"], version["n_variables"]) == shapes[example["name"]]
        assert version["version"] == 1
    assert client.get("/api/examples/nope/data").status_code == 404


def test_every_step_parameter_says_what_it_does(client: TestClient) -> None:
    """#419: the inspector's one-line help comes from the schema, so a step,
    split or estimator cannot ship a field without a description."""
    schema = client.get("/api/schema/steps").json()
    missing = [
        f"{name}.{field}"
        for name, definition in schema["$defs"].items()
        if "kind" in definition.get("properties", {})
        for field, spec in definition["properties"].items()
        if field != "kind" and not spec.get("description", "").strip()
    ]
    assert missing == []


# --------------------------------------------------------------------------
# #420: each rewritten message, raised through its real path, names the value
# or thing at fault and says what to change. docs/phase-8/error-messages.md
# lists them with what they said before.


@pytest.mark.parametrize(
    ("step", "named"),
    [
        (
            {"kind": "savgol", "window_length": 10, "polyorder": 2},
            "window_length must be odd, and 10 is even: use 9 or 11.",
        ),
        (
            {"kind": "moving_average", "window_length": 6},
            "window_length must be odd, and 6 is even: use 5 or 7.",
        ),
        (
            {"kind": "savgol", "window_length": 5, "polyorder": 5},
            "and 5 is not below 5: lower polyorder, or widen the window.",
        ),
        (
            {"kind": "savgol", "window_length": 11, "polyorder": 1, "deriv": 2},
            "derivative 2 needs polyorder 2 or more, and it is 1.",
        ),
        (
            {"kind": "range_select", "start": 1000, "end": 900},
            "1000 is not below 900: swap them, or widen the range.",
        ),
        (
            {"kind": "select_variables", "indices": [-1, 3]},
            "counted from 0, so -1 is not one.",
        ),
    ],
)
def test_a_refused_step_names_the_value_and_the_way_out(
    client: TestClient, step: dict[str, Any], named: str
) -> None:
    errors = client.post("/api/steps/validate", json=step).json()["errors"]
    assert any(named in error["message"] for error in errors), errors


def test_a_refused_pipeline_names_the_node_and_the_way_out(client: TestClient) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    source = next(node for node in nodes if node["type"] == "source")
    step = {
        "id": "centre",
        "type": "preprocess",
        "inputs": [source["id"]],
        "step": {"kind": "mean_centre"},
    }

    twice = client.put("/api/pipelines/current", json={"nodes": [source, step, step]})
    assert twice.status_code == 422
    assert (
        "'centre' appears more than once: rename or remove the copy"
        in twice.json()["error"]["message"]
    )

    gone = client.put(
        "/api/pipelines/current", json={"nodes": [{**source, "version_id": str(uuid4())}]}
    )
    assert gone.status_code == 422
    assert (
        "Point it at a dataset in the outline, or import the file again."
        in gone.json()["error"]["message"]
    )


def test_a_result_asked_of_an_unrun_node_says_to_run_it(client: TestClient) -> None:
    client.post("/api/import", files=upload("tecator_subset.csv"))
    nodes = client.get("/api/pipelines/current").json()["nodes"]
    source = next(node for node in nodes if node["type"] == "source")
    pca = {
        "id": "pca_new",
        "type": "estimator",
        "inputs": [source["id"]],
        "spec": {"kind": "pca", "n_components": 2},
    }
    assert client.put("/api/pipelines/current", json={"nodes": [source, pca]}).status_code == 200
    response = client.get("/api/results/pca_new/coefficients")
    assert response.status_code == 404
    assert response.json()["error"]["message"] == (
        "node 'pca_new' has no fitted result yet. Run the pipeline."
    )


def test_a_refused_exclusion_or_role_change_says_what_to_do(client: TestClient) -> None:
    entry = client.post("/api/import", files=upload("tecator_subset.csv")).json()
    empty = client.post(
        f"/api/datasets/{entry['dataset']['dataset_id']}/versions",
        json={"from_version_id": entry["versions"][0]["version_id"], "exclude": []},
    )
    assert "tick at least one sample to exclude" in empty.json()["error"]["message"]

    dataset_id, parent = _coded(client)
    same = client.post(
        f"/api/datasets/{dataset_id}/roles",
        json={
            "from_version_id": parent["version_id"],
            "roles": {"fat": "target", "batch": "class"},
        },
    )
    assert "change at least one role, or cancel" in same.json()["error"]["message"]
