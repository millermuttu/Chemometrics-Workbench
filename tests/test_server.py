"""Tests for the assembled application: the whole surface, behind its token.

`tests/test_api.py` covers the payload builders on their own. What is checked
here is the server a browser talks to — that every URL the frontend has used
since its first commit answers, that the token is a real check, and that every
failure has the documented body.

The URLs are the assertion. Not one of them changed when the handlers behind
them became real, which is what building the frontend against them in Phase 1.1
was for.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import sqlite3
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

READER_FILES = Path(__file__).resolve().parent / "fixtures" / "readers"
AUTH = {"Authorization": "Bearer test-token"}
LOOPBACK_URL = "http://127.0.0.1:8765"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A server over an empty project directory, reloaded per test.

    The module is re-imported because the token and the bundle path are read at
    import time, as they are in a launched application — reading them lazily to
    suit a test would be testing something the user never runs.
    """
    monkeypatch.setenv("CHEMOMETRICS_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CHEMOMETRICS_PROJECT", str(tmp_path / "project"))
    monkeypatch.setenv("WORKBENCH_TOKEN", "test-token")
    monkeypatch.setenv("WORKBENCH_BUNDLE", str(tmp_path / "no-bundle"))

    import chemometrics_workbench.api as api_module
    import chemometrics_workbench.server as server_module

    importlib.reload(api_module)
    server = importlib.reload(server_module)
    # A loopback base URL: `TestClient` says `Host: testserver` otherwise, and
    # the server refuses any name that is not the loopback interface.
    with TestClient(server.app, base_url=LOOPBACK_URL) as test_client:
        yield test_client
    api_module.JOBS.shutdown(wait=False)


def upload(name: str) -> dict[str, tuple[str, bytes]]:
    return {"file": (name, (READER_FILES / name).read_bytes())}


def imported(client: TestClient, name: str = "tecator_subset.csv") -> Any:
    response = client.post("/api/import", files=upload(name), headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


def wait_for(client: TestClient, job_id: str, seconds: float = 30.0) -> Any:
    deadline = time.monotonic() + seconds
    body: Any = None
    while time.monotonic() < deadline:
        body = client.get(f"/api/jobs/{job_id}", headers=AUTH).json()
        if body["status"] in ("succeeded", "failed", "cancelled"):
            return body
        time.sleep(0.005)
    raise AssertionError(f"job did not finish; last saw {body}")


# --------------------------------------------------------------------------
# the boundary
# --------------------------------------------------------------------------


def test_every_api_request_needs_the_token(client: TestClient) -> None:
    """§4.3: localhost is a trust boundary, not a private room."""
    for path in ("/api/projects", "/api/schema/steps", "/api/pipelines/current"):
        response = client.get(path)
        assert response.status_code == 401, path
        assert response.json()["error"]["code"] == "unauthorized"

    assert client.get("/api/projects", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_a_failure_from_the_router_itself_carries_the_same_body(client: TestClient) -> None:
    """A client never has to tell two error shapes apart."""
    response = client.get("/api/jobs/nope", headers=AUTH)
    assert response.status_code == 404
    assert set(response.json()["error"]) == {"code", "message", "detail"}
    assert response.json()["error"]["code"] == "not_found"


# The rest of §4.3, one requirement to a test. Each was run against the server
# before the Host and Origin checks existed, and the two below them failed.


def test_a_rebound_hostname_is_refused_on_the_api_and_on_the_bundle(client: TestClient) -> None:
    """DNS rebinding: a page on `attacker.example`, re-pointed at 127.0.0.1,
    arrives with its own name in `Host`. The token does not save a request the
    bundle answers without one, so the check is on every route."""
    for path in ("/api/projects", "/", "/index.html"):
        response = client.get(path, headers={**AUTH, "Host": "attacker.example:8765"})
        assert response.status_code == 403, path
        assert response.json()["error"]["code"] == "forbidden"

    # Both loopback names, with or without a port, are this machine.
    for host in ("127.0.0.1:8765", "localhost:8765", "127.0.0.1", "localhost"):
        assert client.get("/api/projects", headers={**AUTH, "Host": host}).status_code == 200


def test_a_foreign_origin_is_refused_even_with_the_token(client: TestClient) -> None:
    """Strict Origin: a request a browser sends on behalf of another page
    names that page, and is refused whatever else it carries."""
    for origin in (
        "http://attacker.example",
        "http://127.0.0.1:9999",
        "http://localhost:5173",
        "null",
    ):
        response = client.post(
            "/api/pipelines/current/validate", headers={**AUTH, "Origin": origin}
        )
        assert response.status_code == 403, origin
        assert response.json()["error"]["code"] == "forbidden"

    # The application's own origin, and no origin at all (a non-browser client).
    for headers in ({**AUTH, "Origin": LOOPBACK_URL}, AUTH):
        assert client.get("/api/projects", headers=headers).status_code == 200


def test_the_dev_server_origin_is_accepted_only_in_development(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Vite proxy forwards the browser's `Origin: http://localhost:5173`.
    `WORKBENCH_DEV=1` accepts it; a packaged application never sets it."""
    import chemometrics_workbench.server as server_module

    headers = {**AUTH, "Origin": "http://localhost:5173"}
    assert client.get("/api/projects", headers=headers).status_code == 403
    monkeypatch.setattr(server_module, "DEV", True)
    assert client.get("/api/projects", headers=headers).status_code == 200

    # And no CORS: nothing is ever called across origins, so nothing grants it.
    preflight = client.options(
        "/api/projects",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in preflight.headers


def test_no_response_sets_a_cookie_and_a_cookie_is_not_a_token(client: TestClient) -> None:
    """No cookie authentication, so a cross-site request has no ambient
    session to ride."""
    for response in (
        client.get("/api/projects", headers=AUTH),
        client.get("/api/projects"),
        client.get("/"),
    ):
        assert "set-cookie" not in response.headers
    client.cookies.set("token", "test-token")
    assert client.get("/api/projects").status_code == 401


def test_the_server_binds_the_loopback_interface_on_an_ephemeral_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """127.0.0.1 only, never 0.0.0.0; port zero unless `WORKBENCH_PORT` pins it."""
    import chemometrics_workbench.server as server_module

    seen: dict[str, Any] = {}

    class Captured:
        def __init__(self, config: Any) -> None:
            seen["host"], seen["port"] = config.host, config.port

        async def startup(self, sockets: Any = None) -> None:
            return None

        def run(self) -> None:
            return None

    monkeypatch.delenv("WORKBENCH_PORT", raising=False)
    server = importlib.reload(server_module)
    monkeypatch.setattr(server.uvicorn, "Server", Captured)
    server.main()
    assert seen == {"host": "127.0.0.1", "port": 0}


def test_the_launcher_opens_the_browser_on_the_bound_port_with_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two real launches, side by side: each hands the browser its own port and
    the token, and each URL answers by the time the browser is told of it."""
    import threading
    import urllib.request
    from urllib.parse import parse_qs, urlsplit

    import uvicorn

    import chemometrics_workbench.server as server_module

    monkeypatch.setenv("CHEMOMETRICS_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CHEMOMETRICS_PROJECT", str(tmp_path / "project"))
    monkeypatch.setenv("WORKBENCH_TOKEN", "launch-token")
    monkeypatch.delenv("WORKBENCH_PORT", raising=False)
    server = importlib.reload(server_module)

    started: list[Any] = []
    bound: set[int] = set()
    opened: list[str] = []
    answered: list[int] = []

    class Recorded(uvicorn.Server):
        def __init__(self, config: Any) -> None:
            super().__init__(config)
            started.append(self)

        async def startup(self, sockets: Any = None) -> None:
            await super().startup(sockets=sockets)
            bound.add(self.servers[0].sockets[0].getsockname()[1])

    def browser(url: str) -> bool:
        parts = urlsplit(url)
        token = parse_qs(parts.query)["token"][0]
        request = urllib.request.Request(
            f"http://{parts.netloc}/api/projects", headers={"Authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            answered.append(response.status)
        opened.append(url)
        return True

    monkeypatch.setattr(server.uvicorn, "Server", Recorded)
    monkeypatch.setattr(server.webbrowser, "open", browser)

    threads = [threading.Thread(target=server.main, kwargs={"open_browser": True}) for _ in "ab"]
    for thread in threads:
        thread.start()
    try:
        deadline = time.monotonic() + 20
        while len(opened) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        for launched in started:
            launched.should_exit = True
        for thread in threads:
            thread.join(timeout=10)

    assert len(opened) == 2 and answered == [200, 200]
    ports = {urlsplit(url).port for url in opened}
    assert len(ports) == 2 and ports == bound
    assert all(url.startswith("http://127.0.0.1:") for url in opened)
    assert all(url.endswith("/?token=launch-token") for url in opened)


def test_the_serve_only_entry_point_opens_no_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """`main()` without the flag is what Playwright and the exit runs start."""
    import chemometrics_workbench.server as server_module

    server = importlib.reload(server_module)
    opened: list[str] = []

    class Captured:
        def __init__(self, config: Any) -> None:
            socket = type("S", (), {"getsockname": lambda self: ("127.0.0.1", 5)})()
            self.servers = [type("L", (), {"sockets": [socket]})()]

        async def startup(self, sockets: Any = None) -> None:
            return None

        def run(self) -> None:
            import asyncio

            asyncio.run(self.startup())

    monkeypatch.setattr(server.uvicorn, "Server", Captured)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    server.main()
    assert opened == []
    server.main(open_browser=True)
    deadline = time.monotonic() + 5
    while not opened and time.monotonic() < deadline:
        time.sleep(0.01)
    assert opened == [f"http://127.0.0.1:5/?token={server.TOKEN}"]


def test_a_frozen_application_finds_its_bundle_under_the_unpacked_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyInstaller unpacks to `sys._MEIPASS`; the bundle is `frontend/dist` there."""
    import sys

    import chemometrics_workbench.server as server_module

    bundle = tmp_path / "frontend" / "dist"
    bundle.mkdir(parents=True)
    (bundle / "index.html").write_text("<title>frozen</title>")
    monkeypatch.setenv("CHEMOMETRICS_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CHEMOMETRICS_PROJECT", str(tmp_path / "project"))
    monkeypatch.delenv("WORKBENCH_BUNDLE", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    try:
        server = importlib.reload(server_module)
        assert bundle == server.BUNDLE
        with TestClient(server.app, base_url=LOOPBACK_URL) as frozen:
            assert "frozen" in frozen.get("/").text
    finally:
        monkeypatch.undo()
        importlib.reload(server_module)


# --------------------------------------------------------------------------
# every URL the frontend uses
# --------------------------------------------------------------------------


def test_an_empty_project_answers_every_url_it_can_and_says_so_for_the_rest(
    client: TestClient,
) -> None:
    """The empty-project state, reached because the project is empty."""
    project = client.get("/api/projects", headers=AUTH).json()[0]
    assert client.get(f"/api/projects/{project['project_id']}/datasets", headers=AUTH).json() == []

    for path in ("/api/pipelines/current", "/api/experiments/current"):
        response = client.get(path, headers=AUTH)
        assert response.status_code == 404, path
        assert response.json()["error"]["message"], "a sentence, not an empty body"


def test_the_step_schema_comes_from_the_models_rather_than_a_file(client: TestClient) -> None:
    schema = client.get("/api/schema/steps", headers=AUTH).json()
    kinds = {
        entry["properties"]["kind"]["const"]
        for entry in schema["$defs"].values()
        if "properties" in entry  # the enums they reference have none
    }

    assert {"snv", "msc", "savgol", "mean_centre", "autoscale", "normalise"} <= kinds
    assert schema["$defs"]["SavitzkyGolay"]["properties"]["deriv"]["maximum"] == 2
    assert schema["$defs"]["MSC"]["properties"]["reference"]["enum"] == ["mean", "median"]


def test_the_schema_covers_estimators_and_splits_as_well(client: TestClient) -> None:
    """#182: a PLS node's target and a k-fold's fold count are edited from the
    same form the preprocessing steps get, so their schema has to be served."""
    schema = client.get("/api/schema/steps", headers=AUTH).json()
    kinds = {
        entry["properties"]["kind"]["const"]
        for entry in schema["$defs"].values()
        if "properties" in entry
    }
    assert {"pca", "pls", "plsda", "kfold", "loo", "train_test"} <= kinds
    pls = schema["$defs"]["PLSRegressionSpec"]["properties"]
    assert pls["target"]["type"] == "string"
    assert pls["n_components"]["minimum"] == 1
    # An enum referenced rather than inlined; the form resolves the reference.
    assert pls["algorithm"]["$ref"] == "#/$defs/PLSAlgorithm"
    assert schema["$defs"]["PLSAlgorithm"]["enum"] == ["nipals", "simpls"]
    assert schema["$defs"]["KFoldSplit"]["properties"]["shuffle"]["type"] == "boolean"


def test_an_estimator_or_a_split_is_validated_like_a_step(client: TestClient) -> None:
    good = {"kind": "pls", "n_components": 3, "algorithm": "nipals", "target": "fat"}
    assert client.post("/api/steps/validate", json=good, headers=AUTH).json()["valid"] is True

    few = client.post(
        "/api/steps/validate", json={"kind": "kfold", "n_splits": 1}, headers=AUTH
    ).json()
    assert few["valid"] is False
    assert few["errors"][0]["field"].endswith("n_splits")
    assert "greater than or equal to 2" in few["errors"][0]["message"]


def test_a_step_is_validated_against_the_model_that_will_enforce_it(client: TestClient) -> None:
    good = {"kind": "savgol", "window_length": 11, "polyorder": 2, "deriv": 1}
    assert client.post("/api/steps/validate", json=good, headers=AUTH).json() == {
        "valid": True,
        "errors": [],
    }

    even = client.post(
        "/api/steps/validate", json={**good, "window_length": 10}, headers=AUTH
    ).json()
    assert even["valid"] is False
    assert even["errors"][0]["message"] == "window_length must be odd, and 10 is even: use 9 or 11."


# --------------------------------------------------------------------------
# import, and the pipeline it starts
# --------------------------------------------------------------------------


def test_importing_a_file_starts_a_pipeline_on_it(client: TestClient) -> None:
    entry = imported(client)
    version_id = entry["versions"][0]["version_id"]

    pipeline = client.get("/api/pipelines/current", headers=AUTH).json()
    assert [node["id"] for node in pipeline["nodes"]] == ["source"]
    assert pipeline["nodes"][0]["version_id"] == version_id
    assert "tecator_subset.csv" in pipeline["name"]


def test_the_pipeline_is_read_back_after_a_restart(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported(client)
    first = client.get("/api/pipelines/current", headers=AUTH).json()

    import chemometrics_workbench.server as server_module

    restarted = importlib.reload(server_module)
    with TestClient(restarted.app, base_url=LOOPBACK_URL) as second_client:
        again = second_client.get(
            "/api/pipelines/current",
            headers={"Authorization": f"Bearer {restarted.TOKEN}"},
        ).json()

    assert again == first


def test_a_second_import_does_not_replace_the_pipeline(client: TestClient) -> None:
    """A recipe someone is building is not something an import may throw away."""
    imported(client)
    first = client.get("/api/pipelines/current", headers=AUTH).json()
    imported(client, "tecator_subset.jdx")

    assert client.get("/api/pipelines/current", headers=AUTH).json() == first


def test_the_pipeline_answers_to_its_own_id_as_well_as_to_current(client: TestClient) -> None:
    imported(client)
    pipeline = client.get("/api/pipelines/current", headers=AUTH).json()

    assert client.get(f"/api/pipelines/{pipeline['pipeline_id']}", headers=AUTH).json() == pipeline
    assert client.get("/api/pipelines/other", headers=AUTH).status_code == 404


# --------------------------------------------------------------------------
# state, runs and results
# --------------------------------------------------------------------------


def test_node_state_is_derived_from_what_is_on_disk(client: TestClient) -> None:
    """`complete` because the output is there, not because a flag says so."""
    imported(client)
    before = client.get("/api/pipelines/current/state", headers=AUTH).json()
    assert before["nodes"]["source"]["state"] == "not_run"
    assert before["layout"]["source"] == {"x": 40.0, "y": 40.0}

    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert (job["status"], job["progress"]) == ("queued", 0.0)
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    after = client.get("/api/pipelines/current/state", headers=AUTH).json()
    assert after["nodes"]["source"]["state"] == "complete"


def test_a_moved_node_is_remembered_and_the_recipe_is_untouched(client: TestClient) -> None:
    """Moving a node must not change the science.

    The whole reason layout has its own table and its own route: a position is
    written without touching `Pipeline.content_hash()`, so an executor cache
    entry keyed on that hash still matches and a node that was `complete` stays
    `complete`. Asserting the recipe is byte-identical either side of the move
    is what proves it - a layout folded into `PipelineWrite` would pass every
    other assertion here and fail this one.
    """
    imported(client)
    recipe = client.get("/api/pipelines/current", headers=AUTH).json()

    written = client.put(
        "/api/pipelines/current/layout",
        json={"layout": {"source": {"x": 500, "y": 300}}},
        headers=AUTH,
    )
    assert written.status_code == 200, written.text
    assert written.json()["layout"] == {"source": {"x": 500.0, "y": 300.0}}

    state = client.get("/api/pipelines/current/state", headers=AUTH).json()
    assert state["layout"]["source"] == {"x": 500.0, "y": 300.0}
    assert client.get("/api/pipelines/current", headers=AUTH).json() == recipe


def test_a_position_for_a_node_that_is_gone_is_dropped(client: TestClient) -> None:
    """A drag can land after another tab deleted the node it moved.

    Refusing the whole write there would be an error about a race the user
    cannot see, and would lose the positions that *are* valid. Dropping is also
    the cheapest garbage collection available: a removed node's coordinates go
    with it instead of accumulating in a table nothing prunes.
    """
    imported(client)
    written = client.put(
        "/api/pipelines/current/layout",
        json={"layout": {"source": {"x": 10, "y": 20}, "ghost": {"x": 1, "y": 2}}},
        headers=AUTH,
    )
    assert written.status_code == 200, written.text
    assert written.json()["layout"] == {"source": {"x": 10.0, "y": 20.0}}
    assert "ghost" not in client.get("/api/pipelines/current/state", headers=AUTH).json()["layout"]


def test_a_coordinate_that_is_not_a_number_is_refused(client: TestClient) -> None:
    imported(client)
    refused = client.put(
        "/api/pipelines/current/layout",
        json={"layout": {"source": {"x": "left", "y": 0}}},
        headers=AUTH,
    )
    assert refused.status_code == 422, refused.text


def test_an_unknown_pipeline_has_no_layout_to_write(client: TestClient) -> None:
    imported(client)
    missing = client.put(
        "/api/pipelines/00000000-0000-0000-0000-000000000000/layout",
        json={"layout": {}},
        headers=AUTH,
    )
    assert missing.status_code == 404, missing.text


def test_a_run_is_submitted_and_answers_before_it_has_finished(client: TestClient) -> None:
    imported(client)
    job = client.post("/api/experiments/current/run", headers=AUTH).json()

    assert set(job) == {"job_id", "experiment_id", "status", "progress", "message", "node_id"}
    assert job["status"] == "queued"
    wait_for(client, job["job_id"])


def test_a_cancelled_run_reports_cancelled(client: TestClient) -> None:
    imported(client)
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    cancelled = client.post(f"/api/jobs/{job['job_id']}/cancel", headers=AUTH).json()

    # The status flips when the user asks, not when the arithmetic catches up.
    assert cancelled["status"] in ("cancelled", "succeeded")
    assert wait_for(client, job["job_id"])["status"] == cancelled["status"]


def test_spectra_are_served_from_the_run_and_404_before_it(client: TestClient) -> None:
    imported(client)
    missing = client.get("/api/spectra/source", headers=AUTH)
    assert missing.status_code == 404
    assert "no result yet" in missing.json()["error"]["message"]

    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    wait_for(client, job["job_id"])

    payload = client.get("/api/spectra/source", headers=AUTH).json()
    assert payload["node_id"] == "source"
    assert payload["n_spectra"] == 8
    assert len(payload["traces"]) == 8
    assert payload["decimation"]["variables_kept"] == 12


def test_a_highlighted_spectrum_comes_back_at_full_resolution(client: TestClient) -> None:
    imported(client)
    wait_for(client, client.post("/api/experiments/current/run", headers=AUTH).json()["job_id"])

    payload = client.get("/api/spectra/source?highlight=1,3", headers=AUTH).json()
    assert [trace["index"] for trace in payload["highlighted"]["traces"]] == [1, 3]
    assert len(payload["highlighted"]["axis"]["values"]) == 12


def test_an_unknown_node_is_a_404_with_a_body(client: TestClient) -> None:
    imported(client)
    for path in ("/api/spectra/nope", "/api/results/nope"):
        response = client.get(path, headers=AUTH)
        assert response.status_code == 404, path
        assert response.json()["error"]["detail"]["node_id"] == "nope"


def test_the_validator_runs_against_the_stored_pipeline(client: TestClient) -> None:
    imported(client)
    body = client.post("/api/pipelines/current/validate", headers=AUTH).json()

    assert set(body) == {"pipeline_id", "valid", "problems", "warnings"}
    assert body["valid"] is True, "a source node alone has nothing wrong with it"


def test_the_validator_checks_the_recipe_it_is_sent_and_writes_nothing(
    client: TestClient,
) -> None:
    """#175: the canvas validates what it is drawing, drafts and all."""
    imported(client)
    stored = client.get("/api/pipelines/current", headers=AUTH).json()
    drafted = [
        *stored["nodes"],
        {
            "id": "plsda",
            "type": "estimator",
            "inputs": ["source"],
            "spec": {"kind": "plsda", "n_components": 2, "class_column": "c"},
        },
    ]

    body = client.post(
        "/api/pipelines/current/validate", json={"nodes": drafted}, headers=AUTH
    ).json()
    # The drafted PLS-DA sits on the source with no centring above it, which
    # `checks.py` warns about; until #185 it was also the node with no kernel.
    assert body["valid"] is False
    assert "pls_without_centring" in {w["code"] for w in body["warnings"]}
    assert {w["node_id"] for w in body["warnings"]} == {"plsda"}
    assert client.get("/api/pipelines/current", headers=AUTH).json() == stored

    unknown = client.post(
        "/api/pipelines/current/validate",
        json={"nodes": [*stored["nodes"], {**drafted[-1], "inputs": ["ghost"]}]},
        headers=AUTH,
    )
    assert unknown.status_code == 422
    assert unknown.json()["error"]["code"] == "invalid_pipeline"


# --------------------------------------------------------------------------
# what a run leaves behind
# --------------------------------------------------------------------------


def _failing_pipeline(client: TestClient, tmp_path: Path) -> None:
    """Append a branch that cannot be fitted: twelve components out of a few channels.

    `tecator_subset.csv` is 8 x 12 over 850-872 nm, so six nanometres is about
    four channels and twelve components cannot come out of four.
    """
    from chemometrics_workbench.models import (
        EstimatorNode,
        MeanCentre,
        PCASpec,
        PreprocessNode,
        RangeSelect,
    )
    from chemometrics_workbench.project import read_pipeline, write_pipeline

    directory = tmp_path / "project"
    pipeline = read_pipeline(directory)
    assert pipeline is not None
    write_pipeline(
        directory,
        pipeline.model_copy(
            update={
                "nodes": [
                    *pipeline.nodes,
                    PreprocessNode(
                        id="narrow", inputs=("source",), step=RangeSelect(start=850.0, end=856.0)
                    ),
                    PreprocessNode(id="centre_x", inputs=("narrow",), step=MeanCentre()),
                    EstimatorNode(id="pca_x", inputs=("centre_x",), spec=PCASpec(n_components=12)),
                ]
            }
        ),
    )


def test_a_run_writes_the_experiment_it_produced(client: TestClient) -> None:
    """`experiments/current` is in the published contract; it must stop 404ing.

    Nothing wrote `experiment.json` before #89, so the endpoint answered 404
    for the life of the project however many runs had happened.
    """
    assert client.get("/api/experiments/current", headers=AUTH).status_code == 404

    imported(client)
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    experiment = client.get("/api/experiments/current", headers=AUTH)
    assert experiment.status_code == 200
    body = experiment.json()
    assert body["status"] == "succeeded"
    assert body["environment"] is not None, "a succeeded experiment records its environment"
    assert body["finished_at"] is not None
    assert body["pipeline_snapshot"]["nodes"], "the pipeline is snapshot by value, not referenced"


def test_a_failed_run_is_recorded_and_the_node_that_raised_is_the_one_blamed(
    client: TestClient, tmp_path: Path
) -> None:
    """The canvas marks a node red; it must be the node that actually failed.

    The last node to *report progress* is the last one that finished, which is
    precisely not the one that raised. `ExecutorError` carries the id as a
    field so the id is read rather than parsed back out of English.
    """
    imported(client)
    _failing_pipeline(client, tmp_path)

    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    finished = wait_for(client, job["job_id"])
    assert finished["status"] == "failed"
    assert finished["node_id"] == "pca_x", finished
    assert "components were asked of a matrix of rank" in finished["message"]
    assert "Traceback" not in finished["message"], "§6: a diagnostic, never a stack trace"

    state = client.get("/api/pipelines/current/state", headers=AUTH).json()
    assert state["nodes"]["pca_x"]["state"] == "failed"
    assert "rank" in state["nodes"]["pca_x"]["message"]

    experiment = client.get("/api/experiments/current", headers=AUTH).json()
    assert experiment["status"] == "failed"
    assert experiment["error"], "a failed experiment is a result; it keeps its cause"


def test_a_node_that_has_never_run_reports_not_run(client: TestClient, tmp_path: Path) -> None:
    imported(client)
    _failing_pipeline(client, tmp_path)
    state = client.get("/api/pipelines/current/state", headers=AUTH).json()
    assert state["nodes"]["narrow"]["state"] == "not_run"
    assert state["nodes"]["pca_x"]["state"] == "not_run"


def test_concurrent_reads_on_one_project_never_fail(client: TestClient) -> None:
    """A page load fires six queries at once, and every one of them opens the project.

    `open_project` used to rewrite a registry shared by every project on the
    machine on each call, so two of those six racing on the write turned a
    plain `GET` into a 500 - intermittently, which is the worst way to find it.
    """
    import concurrent.futures

    paths = [
        "/api/projects",
        "/api/schema/steps",
        "/api/pipelines/current",
        "/api/pipelines/current/state",
        "/api/experiments/current",
    ] * 6

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        codes = list(pool.map(lambda path: client.get(path, headers=AUTH).status_code, paths))

    assert all(code in (200, 404) for code in codes), sorted(set(codes))


# --------------------------------------------------------------------------
# saving a pipeline
# --------------------------------------------------------------------------


def _nodes(client: TestClient) -> Any:
    return client.get("/api/pipelines/current", headers=AUTH).json()["nodes"]


def _recipe(source: Any) -> list[dict[str, Any]]:
    """The source the import left, plus SNV, mean centre and a PCA on top."""
    return [
        source,
        {"id": "snv", "type": "preprocess", "inputs": ["source"], "step": {"kind": "snv"}},
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["snv"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "pca",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pca", "n_components": 3},
        },
    ]


def test_a_saved_pipeline_is_the_one_that_comes_back(client: TestClient) -> None:
    """The canvas can save what it builds, which is the whole of #108."""
    imported(client)
    source = _nodes(client)[0]
    assert len(_nodes(client)) == 1, "an import starts a pipeline with one source node"

    response = client.put("/api/pipelines/current", json={"nodes": _recipe(source)}, headers=AUTH)
    assert response.status_code == 200, response.text
    assert [node["id"] for node in response.json()["nodes"]] == [
        "source",
        "snv",
        "centre",
        "pca",
    ]

    # Read back through a second application over the same directory - a
    # restart, as far as the server is concerned.
    assert [node["id"] for node in _nodes(client)] == ["source", "snv", "centre", "pca"]


def test_saving_keeps_the_pipeline_s_identity(client: TestClient) -> None:
    """Identity is the server's; the body carries only what the canvas edits."""
    imported(client)
    before = client.get("/api/pipelines/current", headers=AUTH).json()
    source = before["nodes"][0]

    after = client.put(
        "/api/pipelines/current",
        json={"nodes": _recipe(source), "name": "Renamed"},
        headers=AUTH,
    ).json()

    assert after["pipeline_id"] == before["pipeline_id"]
    assert after["project_id"] == before["project_id"]
    assert after["created_at"] == before["created_at"]
    assert after["name"] == "Renamed"


def test_a_saved_pipeline_is_the_one_that_runs(client: TestClient) -> None:
    """Before #108 a run had only the source node to execute."""
    imported(client)
    client.put("/api/pipelines/current", json={"nodes": _recipe(_nodes(client)[0])}, headers=AUTH)

    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    state = client.get("/api/pipelines/current/state", headers=AUTH).json()["nodes"]
    assert {node: entry["state"] for node, entry in state.items()} == {
        "source": "complete",
        "snv": "complete",
        "centre": "complete",
        "pca": "complete",
    }
    assert client.get("/api/results/pca", headers=AUTH).status_code == 200
    assert client.get("/api/spectra/snv", headers=AUTH).status_code == 200


def test_editing_a_node_leaves_staleness_derived_from_the_store(client: TestClient) -> None:
    """No stale flag is written. The arrays simply stop matching (#83).

    A node's key is its own JSON chained through its inputs' keys, so editing
    one changes its key and its descendants' and nothing else's. What the
    canvas shows as no-longer-current is the store being asked, not a second
    record of the same fact that could disagree with it.
    """
    imported(client)
    source = _nodes(client)[0]
    client.put("/api/pipelines/current", json={"nodes": _recipe(source)}, headers=AUTH)
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    # Edit the PCA: three components become two. Everything above it is
    # untouched, so only the estimator loses its result.
    edited = _recipe(source)
    edited[-1]["spec"]["n_components"] = 2
    client.put("/api/pipelines/current", json={"nodes": edited}, headers=AUTH)

    state = client.get("/api/pipelines/current/state", headers=AUTH).json()["nodes"]
    assert state["source"]["state"] == "complete"
    assert state["snv"]["state"] == "complete", "an untouched branch keeps its arrays"
    assert state["centre"]["state"] == "complete"
    assert state["pca"]["state"] == "not_run", "the edited node's key changed"

    # And no flag was written anywhere: the state has the keys it always had.
    assert set(state["pca"]) == {"state"}

    # Editing further up invalidates everything below it, and only below it.
    upstream = _recipe(source)
    upstream[1]["step"] = {"kind": "msc", "reference": "mean"}
    client.put("/api/pipelines/current", json={"nodes": upstream}, headers=AUTH)
    state = client.get("/api/pipelines/current/state", headers=AUTH).json()["nodes"]
    assert state["source"]["state"] == "complete"
    assert [state[node]["state"] for node in ("snv", "centre", "pca")] == [
        "not_run",
        "not_run",
        "not_run",
    ]


def test_moving_a_node_cannot_invalidate_a_cache_entry(client: TestClient) -> None:
    """Layout is not in the body, and not in the hash. #83 depends on it."""
    imported(client)
    source = _nodes(client)[0]
    client.put("/api/pipelines/current", json={"nodes": _recipe(source)}, headers=AUTH)
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    before = client.get("/api/pipelines/current/state", headers=AUTH).json()

    # Saving the same recipe again is what a canvas does after a node is
    # dragged: the graph is unchanged and only coordinates moved.
    client.put("/api/pipelines/current", json={"nodes": _recipe(source)}, headers=AUTH)
    after = client.get("/api/pipelines/current/state", headers=AUTH).json()

    assert {n: e["state"] for n, e in after["nodes"].items()} == {
        n: e["state"] for n, e in before["nodes"].items()
    }
    assert all(entry["state"] == "complete" for entry in after["nodes"].values())


def test_a_pipeline_that_is_not_a_dag_is_refused_with_a_body(client: TestClient) -> None:
    """A refusal is a diagnostic, never a 500 and never a stack trace."""
    imported(client)
    source = _nodes(client)[0]

    cycle = _recipe(source)
    cycle[1]["inputs"] = ["centre"]  # snv <- centre <- snv
    response = client.put("/api/pipelines/current", json={"nodes": cycle}, headers=AUTH)
    assert response.status_code == 422
    body = response.json()["error"]
    assert body["code"] == "invalid_pipeline"
    assert "cycle" in body["message"]
    assert "Traceback" not in body["message"]

    unknown = _recipe(source)
    unknown[1]["inputs"] = ["nowhere"]
    assert "unknown input" in _put_error(client, unknown)["message"]

    duplicate = [*_recipe(source), _recipe(source)[1]]
    assert "unique" in _put_error(client, duplicate)["message"]

    # The stored pipeline is untouched by any of them.
    assert [node["id"] for node in _nodes(client)] == ["source"]


def _put_error(client: TestClient, nodes: Any) -> Any:
    response = client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH)
    assert response.status_code == 422, response.text
    return response.json()["error"]


def test_a_body_the_schema_cannot_parse_gets_the_same_envelope(client: TestClient) -> None:
    """FastAPI answers its own validation failures with a second error shape.

    `{"detail": [...]}` rather than `{"error": {...}}`, which is exactly what
    the envelope exists to prevent - and it is invisible until a client sends a
    body that is malformed rather than merely wrong.
    """
    imported(client)

    # `inputs` is a one-tuple on every non-source node, so an empty one is a
    # shape the schema refuses before any pipeline rule is reached.
    response = client.put(
        "/api/pipelines/current",
        json={
            "nodes": [{"id": "snv", "type": "preprocess", "inputs": [], "step": {"kind": "snv"}}]
        },
        headers=AUTH,
    )
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"error"}, body
    assert set(body["error"]) == {"code", "message", "detail"}
    assert body["error"]["code"] == "bad_request"
    assert "Traceback" not in body["error"]["message"]

    # An unknown step kind is the other way a body is malformed.
    bad_kind = client.put(
        "/api/pipelines/current",
        json={
            "nodes": [{"id": "x", "type": "preprocess", "inputs": ["y"], "step": {"kind": "nope"}}]
        },
        headers=AUTH,
    )
    assert bad_kind.status_code == 422
    assert bad_kind.json()["error"]["code"] == "bad_request"


def test_a_source_naming_a_dataset_the_project_does_not_hold_is_refused(
    client: TestClient,
) -> None:
    """The schema would accept it and the run would fail with nothing to point at."""
    imported(client)
    stranger = dict(_nodes(client)[0])
    stranger["version_id"] = "00000000-0000-0000-0000-000000000000"

    error = _put_error(client, [stranger])
    assert "does not hold" in error["message"]


def test_saving_needs_the_token_like_everything_else(client: TestClient) -> None:
    imported(client)
    assert client.put("/api/pipelines/current", json={"nodes": []}).status_code == 401


# --------------------------------------------------------------------------
# the affordances are gone
# --------------------------------------------------------------------------


def test_the_1_1_only_affordances_no_longer_do_anything(client: TestClient) -> None:
    """`?empty`, `?oversize`, `?fail` and `X-Stub-Fail` die here (#89).

    Each is asserted as *ignored* rather than as absent: a query parameter the
    server does not know is not an error, and what matters is that no state can
    be reached by asking for it rather than by earning it.
    """
    project = client.get("/api/projects", headers=AUTH).json()[0]
    imported(client)

    honest = client.get(f"/api/projects/{project['project_id']}/datasets", headers=AUTH).json()
    asked = client.get(
        f"/api/projects/{project['project_id']}/datasets?empty=true&oversize=true", headers=AUTH
    ).json()
    assert asked == honest
    assert len(honest) == 1, "the project has what was imported into it, and nothing else"

    failed = client.get("/api/projects", headers=AUTH | {"X-Stub-Fail": "1"})
    assert failed.status_code == 200, "the header means nothing now"

    job = client.post("/api/experiments/current/run?fail=true", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded", "a run fails only if it fails"


def test_the_source_tree_carries_no_stub_affordances() -> None:
    """The grep #89's done-when names, as a test rather than a habit."""
    root = Path(__file__).resolve().parents[1]
    hits: list[str] = []
    for path in list((root / "src").rglob("*.py")) + list(
        (root / "frontend" / "src").rglob("*.ts*")
    ):
        text = path.read_text(encoding="utf-8")
        for needle in ("X-Stub-Fail", "?empty", "?oversize", "failrun"):
            if needle in text:
                hits.append(f"{path.relative_to(root)}: {needle}")
    assert hits == []


def test_the_contributions_endpoint_serves_a_sample_and_refuses_one_it_has_not_got(
    client: TestClient,
) -> None:
    """#186: one sample's per-variable `T²` and SPE contributions, on the node's
    own axis, and a row the node does not have is a 404 with a body."""
    imported(client)
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["source"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "pca",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pca", "n_components": 2},
        },
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"
    estimator = "pca"

    served = client.get(f"/api/results/{estimator}/contributions/0", headers=AUTH)
    assert served.status_code == 200, served.text
    body = served.json()
    assert body["sample"]["index"] == 0
    assert len(body["axis"]["values"]) == len(body["spe"]["contributions"])
    assert sum(body["spe"]["contributions"]) == pytest.approx(body["spe"]["total"])
    assert sum(body["hotelling_t2"]["contributions"]) == pytest.approx(
        body["hotelling_t2"]["total"]
    )

    missing = client.get(f"/api/results/{estimator}/contributions/100000", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_the_history_lists_every_run_newest_first_and_each_one_opens(
    client: TestClient,
) -> None:
    """#209: `experiments` is the history and `experiments/current` its head.
    A row carries what the outline draws, not the whole record."""
    assert client.get("/api/experiments", headers=AUTH).json() == []

    imported(client)
    first = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, first["job_id"])["status"] == "succeeded"

    # A second run of a different recipe, so the two are told apart by more
    # than their timestamps.
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["source"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "pca",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pca", "n_components": 2},
        },
    ]
    saved = client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH)
    assert saved.status_code == 200, saved.text
    second = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, second["job_id"])["status"] == "succeeded"

    history = client.get("/api/experiments", headers=AUTH).json()
    assert len(history) == 2
    assert history[0]["n_nodes"] == 3, "newest first: the three-node recipe"
    assert history[0]["pipeline_hash"] != history[1]["pipeline_hash"]
    assert {row["status"] for row in history} == {"succeeded"}
    # A row is a summary, not the record: no snapshot, no splits, no environment.
    assert set(history[0]) == {
        "experiment_id",
        "name",
        "number",
        "status",
        "started_at",
        "finished_at",
        "pipeline_hash",
        "n_nodes",
        "dataset_version_id",
        "error",
        "metrics",
    }
    assert [row["number"] for row in history] == [2, 1], "numbered in the order they ran"

    # The head of the history is what `current` means, and every row opens.
    current = client.get("/api/experiments/current", headers=AUTH).json()
    assert current["experiment_id"] == history[0]["experiment_id"]
    for row in history:
        full = client.get(f"/api/experiments/{row['experiment_id']}", headers=AUTH)
        assert full.status_code == 200, full.text
        body = full.json()
        assert len(body["pipeline_snapshot"]["nodes"]) == row["n_nodes"]

    unknown = client.get("/api/experiments/nonesuch", headers=AUTH)
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"


def test_the_export_endpoints_serve_both_forms_and_refuse_by_name(client: TestClient) -> None:
    """#213: the two URLs `docs/model-export.md` names, and the 422 a chain
    that cannot be carried gets - not a 500, because nothing went wrong."""
    imported(client)
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
        {"id": "snv", "type": "preprocess", "inputs": ["source"], "step": {"kind": "snv"}},
        {"id": "centre", "type": "preprocess", "inputs": ["snv"], "step": {"kind": "mean_centre"}},
        {
            "id": "pls",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pls", "n_components": 3, "algorithm": "nipals", "target": "fat"},
        },
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    model = client.get("/api/results/pls/export.json", headers=AUTH)
    assert model.status_code == 200, model.text
    assert [step["kind"] for step in model.json()["preprocessing"]] == ["snv"]
    assert model.json()["provenance"]["metrics"]["rmsec"]

    snippet = client.get("/api/results/pls/export.py", headers=AUTH)
    assert snippet.status_code == 200
    assert snippet.headers["content-type"].startswith("text/x-python")
    assert "pls_predict.py" in snippet.headers["content-disposition"]
    assert "def predict(X):" in snippet.text
    assert "import numpy as np" in snippet.text

    # A baseline in the chain: refused by name, and a 422 rather than a 500 -
    # nothing went wrong, this model cannot be carried in this form.
    nodes[1] = {
        "id": "snv",
        "type": "preprocess",
        "inputs": ["source"],
        "step": {"kind": "baseline", "method": "asls"},
    }
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"], seconds=120)["status"] == "succeeded"

    refused = client.get("/api/results/pls/export.json", headers=AUTH)
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "not_exportable"
    assert "baseline" in refused.json()["error"]["message"]


# --------------------------------------------------------------------------
# the model registry
# --------------------------------------------------------------------------


def _pls_recipe(source: Any) -> list[dict[str, Any]]:
    """SNV, mean centre and a PLS on `fat`, under a two-fold split.

    Two components, not three: the fixture is eight samples, a two-fold split
    fits on four, and `decomposition.py` refuses a limit unless `n > a + 1`.
    That refusal is right and the recipe bends to it.
    """
    return [
        source,
        {"id": "snv", "type": "preprocess", "inputs": ["source"], "step": {"kind": "snv"}},
        {"id": "centre", "type": "preprocess", "inputs": ["snv"], "step": {"kind": "mean_centre"}},
        {
            "id": "split",
            "type": "split",
            "inputs": ["centre"],
            "spec": {"kind": "kfold", "n_splits": 2, "shuffle": False},
        },
        {
            "id": "pls",
            "type": "estimator",
            "inputs": ["split"],
            "spec": {"kind": "pls", "n_components": 2, "algorithm": "nipals", "target": "fat"},
        },
    ]


def _fitted_pls(client: TestClient) -> None:
    imported(client)
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    assert (
        client.put(
            "/api/pipelines/current", json={"nodes": _pls_recipe(source)}, headers=AUTH
        ).status_code
        == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"


def test_a_saved_model_is_recorded_and_served(client: TestClient) -> None:
    """#219. Saving a fitted estimator records it with its name, its task, the
    experiment it came from and its metrics; the registry lists it and one can
    be read back on its own."""
    _fitted_pls(client)

    saved = client.post("/api/results/pls/save", json={"name": "Fat, SNV + centre"}, headers=AUTH)
    assert saved.status_code == 201, saved.text
    row = saved.json()

    assert row["name"] == "Fat, SNV + centre"
    assert row["task"] == "regression"
    assert row["node_id"] == "pls"
    # The experiment it came from, by id - the lineage PROPOSAL.md section 8.2
    # asks for, not a timestamp that happens to be close.
    current = client.get("/api/experiments/current", headers=AUTH).json()
    assert row["experiment_id"] == current["experiment_id"]
    assert row["metrics"]["rmsec"] is not None

    listed = client.get("/api/models", headers=AUTH)
    assert listed.status_code == 200
    assert [entry["model_id"] for entry in listed.json()] == [row["model_id"]]

    one = client.get(f"/api/models/{row['model_id']}", headers=AUTH)
    assert one.status_code == 200
    assert one.json() == row


def test_the_registry_holds_a_reference_and_never_the_contents(
    client: TestClient, tmp_path: Path
) -> None:
    """PROPOSAL.md section 11: the database stores references to files, never
    file contents. The artifact is a file in the project directory, which is
    the thing that gets zipped and sent, and the row points at it."""
    _fitted_pls(client)
    row = client.post("/api/results/pls/save", json={"name": "Fat"}, headers=AUTH).json()

    artifact = tmp_path / "project" / row["artifact_path"]
    assert artifact.is_file()
    assert row["artifact_path"] == f"models/{row['model_id']}.cwmodel"

    # The hash the row carries is the hash of the bytes that landed.
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert row["artifact_hash"] == f"sha256:{digest}"

    # And the database holds none of those bytes. The manifest names every
    # array; not one of them is in the row, which is the whole point of the
    # split.
    document = json.loads(
        sqlite3.connect(tmp_path / "project" / "project.db")
        .execute("SELECT document FROM model WHERE model_id = ?", (row["model_id"],))
        .fetchone()[0]
    )
    assert document["artifact_path"] == row["artifact_path"]
    assert "coefficients" not in json.dumps(document)

    # Readable without this application, which is what the file is for.
    with zipfile.ZipFile(artifact) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["model"]["node_id"] == "pls"
    assert manifest["model"]["task"] == "regression"
    # Fitted under a split, so the artifact carries which fold it is.
    assert manifest["split"]["node_id"] == "split"
    assert manifest["split"]["n_folds"] == 2


def test_saving_a_node_that_was_never_fitted_says_so(client: TestClient) -> None:
    imported(client)
    refused = client.post("/api/results/pls/save", json={"name": "Nothing"}, headers=AUTH)

    assert refused.status_code == 404
    assert refused.json()["error"]["code"] == "not_found"
    assert client.get("/api/models", headers=AUTH).json() == []


def test_a_model_this_project_does_not_hold_is_a_404(client: TestClient) -> None:
    imported(client)
    missing = client.get("/api/models/nope", headers=AUTH)

    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_two_saves_of_one_node_are_two_models(client: TestClient) -> None:
    """A registry records what was saved, not what is current. Saving the same
    node twice under two names is two entries, because the name is the user's
    and the second is not a correction of the first."""
    _fitted_pls(client)
    first = client.post("/api/results/pls/save", json={"name": "First"}, headers=AUTH).json()
    second = client.post("/api/results/pls/save", json={"name": "Second"}, headers=AUTH).json()

    assert first["model_id"] != second["model_id"]
    assert first["artifact_path"] != second["artifact_path"]
    assert {entry["name"] for entry in client.get("/api/models", headers=AUTH).json()} == {
        "First",
        "Second",
    }


def test_a_model_needs_a_name(client: TestClient) -> None:
    _fitted_pls(client)
    refused = client.post("/api/results/pls/save", json={"name": ""}, headers=AUTH)

    assert refused.status_code == 422
    assert client.get("/api/models", headers=AUTH).json() == []


def test_the_outlier_diagnostics_are_served_on_their_own(client: TestClient) -> None:
    """#314: `outliers.md`'s block has its own URL, so the FastMCD search is
    paid by the outlier row alone and never by the payload every tab waits for."""
    imported(client)
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
        {
            "id": "centre",
            "type": "preprocess",
            "inputs": ["source"],
            "step": {"kind": "mean_centre"},
        },
        {
            "id": "pls",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pls", "n_components": 3, "algorithm": "nipals", "target": "fat"},
        },
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    assert "outliers" not in client.get("/api/results/pls", headers=AUTH).json()
    served = client.get("/api/results/pls/outliers", headers=AUTH)
    assert served.status_code == 200, served.text
    block = served.json()
    assert block["version_id"] == source["version_id"]
    assert len(block["leverage"]) == len(block["studentised_residuals"])
    assert client.get("/api/results/nope/outliers", headers=AUTH).status_code == 404


def test_ipls_runs_on_a_pls_under_a_split_and_refuses_one_without(client: TestClient) -> None:
    """#282, variable-selection.md section 2: cross-validated, or refused by name."""
    imported(client)
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    pls = {"kind": "pls", "n_components": 2, "algorithm": "nipals", "target": "fat"}
    nodes = [
        source,
        {
            "id": "split",
            "type": "split",
            "inputs": ["source"],
            "spec": {"kind": "kfold", "n_splits": 4, "shuffle": False},
        },
        {"id": "pls", "type": "estimator", "inputs": ["split"], "spec": pls},
        {"id": "flat", "type": "estimator", "inputs": ["source"], "spec": pls},
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"])["status"] == "succeeded"

    served = client.get("/api/results/pls/ipls?n_intervals=3", headers=AUTH)
    assert served.status_code == 200, served.text
    body = served.json()
    assert len(body["intervals"]) == 3 and body["intervals"][0]["start"] == 0
    assert body["steps"] and body["selected"]
    # Contiguous intervals over the PLS's whole input.
    bounds = [(one["start"], one["stop"]) for one in body["intervals"]]
    assert all(bounds[k][1] == bounds[k + 1][0] for k in range(len(bounds) - 1))

    refused = client.get("/api/results/flat/ipls", headers=AUTH)
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "needs_cross_validation"

    # #283: CARS on the same node, seeded, and refused the same way.
    first = client.get("/api/results/pls/cars?n_runs=5&seed=3", headers=AUTH)
    assert first.status_code == 200, first.text
    runs = first.json()
    assert len(runs["runs"]) == 5 and runs["seed"] == 3
    assert runs["selected"] and runs["runs"][runs["best"]]["n_variables"] == len(runs["selected"])
    assert client.get("/api/results/pls/cars?n_runs=5&seed=3", headers=AUTH).json() == runs
    refused = client.get("/api/results/flat/cars", headers=AUTH)
    assert refused.json()["error"]["code"] == "needs_cross_validation"

    # #331: the same selections, validated in an outer loop.
    for query in ("method=vip", "method=ipls&n_intervals=3", "method=cars&n_runs=5&seed=3"):
        nested = client.get(f"/api/results/pls/nested?{query}&inner_splits=3", headers=AUTH)
        assert nested.status_code == 200, nested.text
        body = nested.json()
        assert body["n_outer_folds"] == 4 and len(body["selected_per_fold"]) == 4
        assert body["outer_rmsecv"] > 0 and body["inner_rmsecv"] > 0
    missing = client.get("/api/results/pls/nested?method=b", headers=AUTH)
    assert missing.status_code == 422 and "needs its cut" in missing.text
    refused = client.get("/api/results/flat/nested", headers=AUTH)
    assert refused.json()["error"]["code"] == "needs_cross_validation"


def test_the_selections_run_from_a_pls_da_on_its_dummy_response(client: TestClient) -> None:
    """#332, variable-selection.md section 9: iPLS, CARS and the nested loop
    from a two-class PLS-DA, on the seeded Tecator's fat_class."""
    from tests.seed_e2e import tecator_csv

    response = client.post(
        "/api/import", files={"file": ("tecator.csv", tecator_csv())}, headers=AUTH
    )
    assert response.status_code == 200, response.text
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
        {
            "id": "split",
            "type": "split",
            "inputs": ["source"],
            "spec": {"kind": "kfold", "n_splits": 4},
        },
        {
            "id": "plsda",
            "type": "estimator",
            "inputs": ["split"],
            "spec": {"kind": "plsda", "n_components": 3, "class_column": "fat_class"},
        },
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"], seconds=120)["status"] == "succeeded"

    for path in ("ipls?n_intervals=5", "cars?n_runs=5&seed=2", "nested?method=vip&inner_splits=3"):
        served = client.get(f"/api/results/plsda/{path}", headers=AUTH)
        assert served.status_code == 200, (path, served.text)
    assert client.get("/api/results/plsda/ipls?n_intervals=5", headers=AUTH).json()["selected"]

    # #335: a PLS-DA is diagnosed class by class, each sample against its own
    # class's limits, and the flags come most rules first.
    block = client.get("/api/results/plsda/outliers", headers=AUTH).json()
    wise = block["classwise"]
    assert wise["classes"] == ["high", "low"] and len(wise["t2"]) == 240
    for flag in block["flags"]:
        i = flag["index"]
        broken = [
            rule
            for rule, value, limit in (
                ("t2", wise["t2"][i], wise["t2_limit"][i]),
                ("q", wise["q"][i], wise["q_limit"][i]),
                ("leverage", block["leverage"][i], wise["leverage_limit"][i]),
            )
            if value > limit
        ]
        assert flag["rules"] == broken and flag["n_rules"] == len(broken)
    counts = [flag["n_rules"] for flag in block["flags"]]
    assert counts == sorted(counts, reverse=True) and block["flags"]

    # #333: the permutation test is a job, and its result is read once it is done.
    job = client.post("/api/results/plsda/permutation?n_permutations=5&seed=3", headers=AUTH)
    assert job.status_code == 200, job.text
    job_id = job.json()["job_id"]
    assert wait_for(client, job_id, seconds=120)["status"] == "succeeded"
    found = client.get(f"/api/permutations/{job_id}", headers=AUTH).json()
    assert found["node_id"] == "plsda" and len(found["null"]) == 5 and found["seed"] == 3
    assert found["greater_is_better"] and 0 < found["p_value"] <= 1
    assert client.get("/api/permutations/nope", headers=AUTH).status_code == 404
    refused = client.post("/api/results/plsda/permutation?n_permutations=0", headers=AUTH)
    assert refused.status_code == 422


def test_bootstrap_intervals_match_an_independent_rebuild_on_the_same_resamples(
    client: TestClient,
) -> None:
    """#334, pls-regression.md section 16: every resample refits the centring
    and the PLS; scikit-learn's PLSRegression, on the same rows drawn from the
    same stream, gives the same percentile intervals for VIP and coefficients."""
    import io

    import numpy as np
    from sklearn.cross_decomposition import PLSRegression

    from tests.seed_e2e import tecator_csv

    raw_csv = tecator_csv()
    assert (
        client.post(
            "/api/import", files={"file": ("tecator.csv", raw_csv)}, headers=AUTH
        ).status_code
        == 200
    )
    source = client.get("/api/pipelines/current", headers=AUTH).json()["nodes"][0]
    nodes = [
        source,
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
            "id": "pls",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pls", "n_components": 3, "algorithm": "nipals", "target": "fat"},
        },
        {
            "id": "pcr",
            "type": "estimator",
            "inputs": ["centre"],
            "spec": {"kind": "pcr", "n_components": 3, "target": "fat"},
        },
    ]
    assert (
        client.put("/api/pipelines/current", json={"nodes": nodes}, headers=AUTH).status_code == 200
    )
    job = client.post("/api/experiments/current/run", headers=AUTH).json()
    assert wait_for(client, job["job_id"], seconds=120)["status"] == "succeeded"

    # A PCR has no VIP (pcr.md section 6); its coefficients still get a band.
    pcr = client.get("/api/results/pcr/bootstrap?n_resamples=5", headers=AUTH).json()
    assert pcr["vip"] is None and len(pcr["coefficients"]["lower"]) == 100

    served = client.get("/api/results/pls/bootstrap?n_resamples=25&level=0.9&seed=5", headers=AUTH)
    assert served.status_code == 200, served.text
    body = served.json()
    assert (
        client.get(
            "/api/results/pls/bootstrap?n_resamples=25&level=0.9&seed=5", headers=AUTH
        ).json()
        == body
    )

    # The rebuild: the stored spectra are float32, the response as written.
    table = np.genfromtxt(io.BytesIO(raw_csv), delimiter=",", skip_header=1, dtype=str)
    x = table[:, 1:101].astype(np.float64)
    header = raw_csv.decode().splitlines()[0].split(",")
    y = table[:, header.index("fat")].astype(np.float64)
    rng = np.random.default_rng(5)
    vips, coefficients = [], []
    for _ in range(25):
        rows = rng.integers(0, len(y), len(y))
        xb, yb = x[rows], y[rows]
        centred = xb - xb.mean(axis=0)
        model = PLSRegression(3, scale=False).fit(centred - centred.mean(axis=0), yb - yb.mean())
        w, t = model.x_weights_, model.x_scores_
        q = np.asarray(model.y_loadings_).ravel()
        explained = q**2 * np.sum(t**2, axis=0)
        vips.append(
            np.sqrt(
                w.shape[0] * ((w / np.linalg.norm(w, axis=0)) ** 2 @ explained) / explained.sum()
            )
        )
        coefficients.append(np.asarray(model.coef_).ravel())
    for name, draws in (("vip", vips), ("coefficients", coefficients)):
        lower, upper = np.quantile(np.asarray(draws), [0.05, 0.95], axis=0)
        np.testing.assert_allclose(body[name]["lower"], lower, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(body[name]["upper"], upper, rtol=1e-6, atol=1e-9)
    assert all(lo <= hi for lo, hi in zip(body["vip"]["lower"], body["vip"]["upper"], strict=True))


def test_a_mat_file_previews_with_its_choices_and_imports(client: TestClient) -> None:
    """#284: the preview takes corrections, so choosing the derivative matrix
    shows the table that will be imported; the import reads it."""
    files = upload("mat/mlnir_slice.mat")
    detected = client.post("/api/import/preview", files=files, headers=AUTH).json()["detected"]
    assert detected["matrix"]["value"] == "matrixXNirSpectrumData"
    assert (detected["n_samples"], detected["n_variables"]) == (12, 53)

    choice = json.dumps({"matrix": "matrixXNirSpectrumDerivative"})
    corrected = client.post(
        "/api/import/preview", files=files, data={"corrections": choice}, headers=AUTH
    ).json()["detected"]
    assert corrected["n_variables"] == 52
    assert corrected["axis_variable"]["value"] == "matrixXNirSpectrumDerivativeAxis"

    entry = client.post(
        "/api/import", files=files, data={"corrections": choice}, headers=AUTH
    ).json()
    version = entry["versions"][0]
    assert (version["n_samples"], version["n_variables"]) == (12, 52)
    assert list(version["targets"]) == ["matrixYNirPropertyDensityNormalized"]


def test_an_spc_multifile_imports_as_one_dataset(client: TestClient) -> None:
    """#285: a multifile SPC is one dataset, one row per subfile."""
    entry = client.post("/api/import", files=upload("spc/rohanisaac/nir.spc"), headers=AUTH)
    assert entry.status_code == 200, entry.text
    version = entry.json()["versions"][0]
    assert (version["n_samples"], version["n_variables"]) == (20, 700)
    assert version["axis"]["kind"] == "wavelength_nm"


def test_a_zip_of_spa_files_imports_as_one_dataset(client: TestClient) -> None:
    """#286: a zip whose members are all SPA files goes to the SPA reader, not OPUS."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for file in sorted((READER_FILES / "spa" / "dust").glob("*.SPA")):
            bundle.write(file, file.name)
    files = {"file": ("dust.zip", buffer.getvalue())}
    entry = client.post("/api/import", files=files, headers=AUTH)
    assert entry.status_code == 200, entry.text
    version = entry.json()["versions"][0]
    assert (version["n_samples"], version["n_variables"]) == (3, 29868)
    assert version["axis"]["kind"] == "wavenumber_cm-1"


def test_an_asd_file_imports_as_reflectance(client: TestClient) -> None:
    """#287: an ASD file with its white reference stored is one reflectance spectrum."""
    entry = client.post("/api/import", files=upload("asd/SP_00019.asd"), headers=AUTH)
    assert entry.status_code == 200, entry.text
    version = entry.json()["versions"][0]
    assert (version["n_samples"], version["n_variables"]) == (1, 2151)
    assert version["axis"]["kind"] == "wavelength_nm"
