import json
from io import BytesIO
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lora_lab.analyze.stats import op_of
from lora_lab.comfy.client import ComfyClient
from lora_lab.comfy.workflow import load_workflow
from lora_lab.config import Attribute, LoraEntry, Scenario
from lora_lab.db import Store
from lora_lab.experiment import manifest
from lora_lab.scorers.defects import HealthScorer
from lora_lab.scorers.vlm import VLMJudge
from lora_lab.web.app import create_app
from lora_lab.web.store import save_all_loras

X = "krea2/PersonX/1mp"
Y = "krea2/PersonY/1mp"
Y_SMALL = "krea2/PersonY/075mp"


def _lora(folder, name, subject="subject_b"):
    return LoraEntry(id=name, file=f"{folder}/{name}.safetensors", subject=subject, epoch=0)


@pytest.fixture
def queue_project(project, tmp_path, monkeypatch):
    p = project.model_copy(deep=True, update={
        "root": tmp_path, "data_dir": tmp_path / "data", "db_path": tmp_path / "db",
        "comfyui_url": "http://fake-comfy", "comfy_output_dir": None,
        "vlm_url": None, "vlm_model": None, "vlm_api_key": None,
    })
    for key in ("VLM_JUDGE_URL", "VLM_JUDGE_MODEL", "VLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ARCFACE_MODEL", str(tmp_path / "no-face-model.onnx"))
    workflow = tmp_path / "workflow.json"
    workflow.write_bytes(project.path(p.grid.workflow_for(p.grid.profile)).read_bytes())
    p.grid.workflow = str(workflow)
    p.grid.seeds = [11]
    p.grid.strengths = [1.0]
    p.grid.scenarios = ["day", "night"]
    p.scenarios = {
        "day": Scenario(id="day", category="core", prompt="{trigger}, daylight",
                        attributes=[Attribute(id="bright", question="Is it bright?")]),
        "night": Scenario(id="night", category="optional", prompt="{trigger}, moonlight"),
    }
    p.grid.loras = [_lora(Y, "y1")]
    scanned = [*p.grid.loras, _lora(X, "x1", "subject_a"), _lora(X, "x2", "subject_a"),
               _lora(X + "/child", "nested", "subject_a"), _lora(Y_SMALL, "y2")]
    save_all_loras(p.root, [item.model_dump() for item in scanned])
    return p


@pytest.fixture
def comfy(monkeypatch):
    events = []
    on_prompt = []
    saved = {}
    png = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(png, "PNG")

    def reply(request):
        path = request.url.path
        if path == "/object_info":
            events.append(("object_info",))
            return httpx.Response(200, json={})
        if path == "/prompt":
            prompt = json.loads(request.content)["prompt"]
            lora = prompt["11"]["inputs"]["lora_name"]
            text = prompt["4"]["inputs"]["text"]
            seed = prompt["7"]["inputs"]["seed"]
            events.append(("render", lora, text, seed))
            if on_prompt and on_prompt[0](lora, text):
                return httpx.Response(400, json={"error": "simulated invalid render"})
            pid = str(len(saved) + 1)
            saved[pid] = {"outputs": {"9": {"images": [{"filename": "frame.png"}]}}}
            return httpx.Response(200, json={"prompt_id": pid})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={pid: saved[pid]})
        if path == "/queue" and request.method == "POST":
            events.append(("cancel_pending", json.loads(request.content)["delete"]))
            return httpx.Response(200, json={})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/view":
            return httpx.Response(200, content=png.getvalue())
        raise AssertionError(f"unexpected request {path}")

    monkeypatch.setattr("lora_lab.web.runner.ComfyClient",
                        lambda url: ComfyClient(url, transport=httpx.MockTransport(reply)))
    return events, on_prompt


def _post(client, path, *, ok=True, **data):
    response = client.post("/run/" + path, data=data, follow_redirects=False)
    assert response.status_code == 303
    assert ("ok=" if ok else "err=") in response.headers["location"], response.headers["location"]


def _enqueue(client, *, score=False, ok=True, render_run=""):
    _post(client, "queue/add", ok=ok, render_run=render_run, auto_score="1" if score else "0")


def _finish(client):
    client.app.state.lora.runner._thread.join(timeout=8)
    snapshot = client.get("/api/run").json()
    assert not snapshot["running"], snapshot
    return snapshot


def _statuses(snapshot):
    return [entry["status"] for entry in snapshot["queue"]]


def test_retest_preserves_source_and_reserves_fresh_seeds(queue_project, comfy):
    p = queue_project
    p.grid.loras.append(_lora(Y, "y3"))
    p.grid.strengths = [0.8, 1.0]
    client = TestClient(create_app(p))
    _post(client, "generate", mode="resume", name="Original")
    assert _finish(client)["error"] is None
    a, b = [op_of("y1", "subject_b", 0, strength, p.grid.profile, "lora") for strength in (0.8, 1.0)]
    params = {"source": "Original", "scenario": "day", "a": a, "b": b}
    # Setup changes must not affect the frozen follow-up.
    p.grid.loras.clear()
    p.scenarios.clear()
    page = client.get("/run/retest", params=params)
    assert "2 Einstellungen × 4 neue Seeds = 8 geplante Bilder" in page.text
    assert 'name="seeds" value="1,2,3,4"' in page.text
    _post(client, "retest", **params, seeds="1,2,3,4")
    _post(client, "retest", ok=False, **params, seeds="1,2,3,4")
    _post(client, "retest", ok=False, **dict(params, b="invalid"), seeds="5,6,7,8")
    with Store(p.db_path) as store:
        entry = store.next_queued_run()
        plan = json.loads(entry["plan"])
        assert len(store.queued_runs()) == 1
    assert plan["grid"]["seeds"] == [1, 2, 3, 4]
    assert [(item["id"], item["strengths"]) for item in plan["grid"]["loras"]] == [("y1", [0.8, 1.0])]
    assert set(plan["scenarios"]) == {"day"}
    _post(client, "queue/start")
    assert _finish(client)["error"] is None
    rendered = [ev for ev in comfy[0] if ev[0] == "render" and ev[-1] != 11]
    assert sorted(ev[-1] for ev in rendered) == [1, 1, 2, 2, 3, 3, 4, 4]
    assert all(ev[1].endswith("y1.safetensors") and "daylight" in ev[2] for ev in rendered)


def test_queue_freezes_selected_loras_and_scenarios_per_entry(queue_project, comfy, monkeypatch):
    p = queue_project
    events, _ = comfy
    client = TestClient(create_app(p))
    page = client.get("/run").text
    assert "Renderplan zur Warteschlange hinzufügen" in page
    assert "Nach dem Rendern scoren" in page
    _post(client, "queue/start", ok=False)
    p.grid.scenarios = []
    _enqueue(client, ok=False)
    p.grid.loras = []
    p.grid.scenarios = ["night"]
    _enqueue(client, ok=False)

    p.grid.loras = [_lora(X, "x1", "subject_a"), _lora(Y, "y1")]
    _enqueue(client, score=True)
    p.grid.loras = [_lora(X, "x2", "subject_a")]
    p.grid.scenarios = ["day"]
    _enqueue(client)
    p.grid.loras = [_lora(Y_SMALL, "y2")]
    p.grid.scenarios = ["day", "night"]
    p.grid.seeds = [22]
    _enqueue(client, score=True)
    assert not events  # staging doesn't touch ComfyUI
    assert [lora.id for lora in p.grid.loras] == ["y2"]
    assert p.grid.scenarios == ["day", "night"]

    health_score = HealthScorer.score

    def track_score(scorer, image):
        events.append(("score", image.lora_id))
        return health_score(scorer, image)

    monkeypatch.setattr(HealthScorer, "score", track_score)
    p.grid.seeds = [99]
    p.subjects["subject_a"].trigger = "new-trigger"
    p.scenarios["day"].prompt = "{trigger}, edited later"
    p.scenarios.pop("night")
    p.path(p.grid.workflow).write_text("{}")
    client = TestClient(create_app(p))
    assert _statuses(client.get("/api/run").json()) == ["pending"] * 3
    _post(client, "queue/start")
    snapshot = _finish(client)
    assert snapshot["error"] is None, snapshot
    assert _statuses(snapshot) == ["done"] * 3
    renders = [event for event in events if event[0] == "render"]
    assert [(file, prompt.rsplit(", ", 1)[-1], seed) for _, file, prompt, seed in renders] == [
        (f"{X}/x1.safetensors", "moonlight", 11), (f"{Y}/y1.safetensors", "moonlight", 11),
        (f"{X}/x2.safetensors", "daylight", 11),
        (f"{Y_SMALL}/y2.safetensors", "daylight", 22), (f"{Y_SMALL}/y2.safetensors", "moonlight", 22),
    ]
    assert all("new-trigger" not in event[2] for event in renders)
    assert [event[0] for event in events if event[0] != "object_info"] == (
        ["render", "render", "score", "score", "render", "render", "render", "score", "score"]
    )
    with Store(p.db_path) as store:
        for entry, images, scored in zip(store.queued_runs(), (2, 1, 2), (True, False, True), strict=True):
            run_id = store.run_by_name(entry["run_name"])["id"]
            assert len(store.images_for_run(run_id)) == images
            assert [row["quality"] is not None for row in store.scored_images(run_id)] == [scored] * images


@pytest.mark.parametrize("saved_plan", [False, True])
def test_queue_continues_same_run_as_direct_execution(queue_project, comfy, saved_plan):
    p = queue_project
    events, _ = comfy
    client = TestClient(create_app(p))
    run_name = "Lauf mit eigenem Namen"
    _post(client, "generate", mode="smoke", name=run_name)
    assert _finish(client)["error"] is None
    assert p.grid.name != run_name
    if saved_plan:
        p.grid.loras = [_lora(Y_SMALL, "y2")]
        p.grid.scenarios = ["day"]
        p.grid.seeds = [99]
        p.path(p.grid.workflow).write_text("{}")
        page = client.get("/run", params={"render_run": run_name}).text
        assert ">y1</details>" in page and ">day, night</details>" in page
        assert 'id="run-name"' not in page
        _enqueue(client, render_run="not-found", ok=False)
    _post(client, "queue/add", render_run=run_name if saved_plan else "",
          name="Nicht umbenennen" if saved_plan else run_name)
    _post(client, "queue/start")
    snapshot = _finish(client)
    assert _statuses(snapshot) == ["done"], snapshot
    assert snapshot["queue"][0]["run_name"] == run_name
    renders = [event for event in events if event[0] == "render"]
    assert len(renders) == 2  # the smoke render was not submitted again
    assert {(event[1], event[3]) for event in renders} == {(f"{Y}/y1.safetensors", 11)}
    with Store(p.db_path) as store:
        [run] = store.runs()
        assert {row["scenario"] for row in store.images_for_run(run["id"])} == {"day", "night"}


def test_legacy_folder_queue_entry_still_renders(queue_project, comfy):
    p = queue_project
    plan = manifest(p, load_workflow(p.path(p.grid.workflow)))
    with Store(p.db_path) as store:
        store.conn.execute(
            "INSERT INTO run_queue(folder, subject, lora_count, auto_score, plan) VALUES (?, ?, 1, 0, ?)",
            (Y, "subject_b", json.dumps(plan)),
        )
    client = TestClient(create_app(p))
    _post(client, "queue/start")
    snapshot = _finish(client)
    assert _statuses(snapshot) == ["done"], snapshot
    assert snapshot["queue"][0]["run_name"] == f"Queue #1 · subject_b · {Y}"


def test_queue_render_failure_blocks_next_entry_and_can_be_removed(queue_project, comfy):
    events, on_prompt = comfy
    on_prompt.append(lambda lora, text: lora.startswith(Y + "/") and "moonlight" in text)
    client = TestClient(create_app(queue_project))
    _enqueue(client, score=True)
    queue_project.grid.loras = [_lora(Y_SMALL, "y2")]
    _enqueue(client)
    _post(client, "queue/start")
    first = _finish(client)
    assert _statuses(first) == ["failed", "pending"]
    page = client.get("/run").text
    assert 'id="queue-entry-1"' in page and 'id="queue-entry-2"' in page
    assert "1 Renderjobs" in first["queue"][0]["error"]
    assert any("simulated invalid render" in line for line in first["log"])
    assert len([e for e in events if e[0] == "render"]) == 2

    # Retrying the failed entry only submits the failed cell, not the finished one.
    _post(client, "queue/start")
    assert _statuses(_finish(client)) == ["failed", "pending"]
    assert len([e for e in events if e[0] == "render"]) == 3
    _post(client, "queue/1/remove")
    _post(client, "queue/start")
    assert _statuses(_finish(client)) == ["done"]
    _post(client, "queue/2/remove", ok=False)
    with Store(queue_project.db_path) as store:
        run_id = store.run_by_name(first["queue"][0]["run_name"])["id"]
        assert len(store.images_for_run(run_id)) == 1


def test_queue_pause_and_restart_reuses_accepted_comfy_prompt(queue_project, comfy):
    events, on_prompt = comfy
    entered, release = Event(), Event()

    def hold_prompt(lora, text):
        entered.set()
        assert release.wait(timeout=5)

    on_prompt.append(hold_prompt)
    client = TestClient(create_app(queue_project))
    _enqueue(client, score=True)
    queue_project.grid.loras = [_lora(Y_SMALL, "y2")]
    _enqueue(client)
    _post(client, "queue/start")
    try:
        assert entered.wait(timeout=5)
        assert _statuses(client.get("/api/run").json()) == ["rendering", "pending"]
        _post(client, "queue/start", ok=False)
        _post(client, "generate", ok=False, mode="resume")
        _post(client, "queue/1/remove", ok=False)
        _post(client, "stop")
    finally:
        release.set()
    assert _statuses(_finish(client)) == ["paused", "pending"]
    assert ("cancel_pending", ["1"]) in events
    assert len([e for e in events if e[0] == "render"]) == 1

    # Simulate the last saved queue status if the process had exited mid-render.
    with Store(queue_project.db_path) as store:
        store.update_queued_run(1, "rendering")
    client = TestClient(create_app(queue_project))
    assert "Unterbrochen" in client.get("/run").text
    _post(client, "queue/start")
    assert _statuses(_finish(client)) == ["done", "done"]
    assert len([e for e in events if e[0] == "render"]) == 4
    assert len([e for e in events if e[0] == "object_info"]) == 2


def test_queue_continues_when_vlm_is_unreachable(queue_project, comfy, monkeypatch):
    events, _ = comfy
    p = queue_project
    p.vlm_url, p.vlm_model = "http://fake-judge", "test-judge"
    fail = True

    def judge_reply(request):
        events.append(("judge",))
        if fail:
            raise httpx.ConnectError("Ollama unreachable", request=request)
        text = json.loads(request.content)["messages"][-1]["content"][0]["text"]
        content = json.dumps({line[2:].split(":", 1)[0]: True for line in text.splitlines()
                              if line.startswith("- ") and ":" in line})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with httpx.Client(transport=httpx.MockTransport(judge_reply)) as http:
        monkeypatch.setattr("lora_lab.scorers.vlm.VLMJudge", lambda settings: VLMJudge(settings, http))
        client = TestClient(create_app(p))
        _enqueue(client, score=True)
        p.grid.loras = [_lora(Y_SMALL, "y2")]
        _enqueue(client)
        _post(client, "queue/start")
        finished = _finish(client)
        assert _statuses(finished) == ["done", "done"]
        assert finished["error"] is None
        first, second = finished["queue"]
        assert "VLM-Anfragen fehlgeschlagen" in first["error"]
        assert second["error"] is None
        page = client.get("/run").text
        assert 'id="queue-pending"' not in page
        assert "Keine Renderpläne in der Warteschlange." in page
        assert "Letzter Queue-Versuch: Scoring unvollständig:" in page
        report = client.get("/api/report", params={"run": first["run_name"]}).json()
        assert report["samples"] == 0 and report["vlm"] == {"pending": 1, "no_questions": 1}
        with Store(p.db_path) as store:
            run_id = store.run_by_name(first["run_name"])["id"]
            rows = store.scored_images(run_id)
            assert len(rows) == 2
            assert all(row["quality"] is not None and row["adherence"] is None for row in rows)

        fail = False
        response = client.post("/run/score", data={"run": first["run_name"], "mode": "missing"},
                               follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/run#run-live"
        assert _finish(client)["error"] is None
    assert len([e for e in events if e[0] == "render"]) == 4
    with Store(p.db_path) as store:
        rows = store.scored_images(run_id)
        assert next(row for row in rows if row["scenario"] == "day")["adherence"] == 1.0
