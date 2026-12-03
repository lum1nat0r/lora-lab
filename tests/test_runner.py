import json
from dataclasses import replace
from io import BytesIO

import httpx
import pytest
from PIL import Image

from lora_lab.comfy.client import ComfyClient, ComfyUnavailable
from lora_lab.db import Store
from lora_lab.experiment import load_api, manifest
from lora_lab.grid import expand
from lora_lab.runner import build_prompt, run_jobs


@pytest.fixture
def rendering(project, tmp_path):
    project = project.model_copy(update={
        "db_path": tmp_path / "db.sqlite", "data_dir": tmp_path, "comfy_output_dir": None,
    })
    _, api = load_api(project, None)
    job = expand(project.grid, project.scenario_list(), project.subjects)[0]
    with Store(project.db_path) as store:
        run = store.open_experiment("render", manifest(project, api))
    return project, api, job, run


def test_render_job_keys_keep_equal_prompts_in_distinct_cells(rendering):
    project, api, job, _ = rendering
    project = project.model_copy(deep=True)
    project.scenarios[job.scenario].prompt = "A quiet landscape."
    normal, normal_key = build_prompt(job, project, api)
    control, control_key = build_prompt(replace(job, condition="no_trigger"), project, api)
    bindings = project.grid.bindings
    assert normal[str(bindings.positive.id)] == control[str(bindings.positive.id)]
    assert normal_key != control_key


def _image():
    out = BytesIO()
    Image.new("RGB", (8, 8)).save(out, format="PNG")
    return out.getvalue()


def _history():
    return {"ours": {"status": {"status_str": "success"},
                     "outputs": {"9": {"images": [{"filename": "frame.png"}]}}}}


def test_poll_retry_and_restart_recover_the_same_prompt(rendering, monkeypatch):
    project, api, job, run = rendering
    monkeypatch.setattr("lora_lab.comfy.client.time.sleep", lambda _: None)
    requests = []
    polls = 0

    def reply(request):
        nonlocal polls
        path = request.url.path
        requests.append((request.method, path))
        if path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "ours"})
        if path == "/history/ours":
            with Store(project.db_path) as reader:
                saved = reader.conn.execute("SELECT prompt_id FROM jobs").fetchone()[0]
                assert saved == "ours"  # visible to other connections before the first poll
            polls += 1
            if polls == 1:
                raise httpx.ReadError("connection lost", request=request)
            if polls == 2:
                return httpx.Response(503)
            return httpx.Response(200, json=_history())
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/view":
            if requests.count(("GET", "/view")) == 1:
                return httpx.Response(503)
            return httpx.Response(200, content=_image())
        pytest.fail(f"unexpected request {request.method} {path}")

    with Store(project.db_path) as store, ComfyClient("http://fake", transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ComfyUnavailable, match="fetch rendered image"):
            run_jobs(project, store, [job], client, run_id=run, api=api)
        assert store.counts(run) == {"pending": 1, "total": 1}
        assert store.pending_jobs(run)[0]["prompt_id"] == "ours"
        assert store.image_count() == 0
    with Store(project.db_path) as store, ComfyClient("http://fake", transport=httpx.MockTransport(reply)) as client:
        assert run_jobs(project, store, [job], client, run_id=run, api=api).done == 1
        assert store.image_count() == 1
        assert store.counts(run) == {"done": 1, "total": 1}
    assert requests.count(("POST", "/prompt")) == 1
    assert polls >= 4


@pytest.mark.parametrize("executing", [False, True])
def test_pause_only_touches_own_waiting_prompt(rendering, executing):
    project, api, job, run = rendering
    paused = False
    pending = {"theirs", "ours"} - ({"ours"} if executing else set())
    running = {"foreign-running", "ours"} if executing else {"foreign-running"}
    submitted = 0

    def reply(request):
        nonlocal paused, submitted
        path = request.url.path
        if path == "/prompt":
            submitted += 1
            paused = submitted == 1
            return httpx.Response(200, json={"prompt_id": "ours"})
        if path == "/queue" and request.method == "POST":
            assert json.loads(request.content) == {"delete": ["ours"]}
            pending.discard("ours")
            return httpx.Response(200)
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [[0, p] for p in running],
                                            "queue_pending": [[1, p] for p in pending]})
        if path == "/history/ours":
            return httpx.Response(200, json=_history() if executing or submitted > 1 else {})
        if path == "/view":
            return httpx.Response(200, content=_image())
        pytest.fail(f"unexpected request {request.method} {path}")

    with Store(project.db_path) as store, ComfyClient("http://fake", transport=httpx.MockTransport(reply)) as client:
        assert run_jobs(project, store, [job], client, run_id=run, api=api,
                        should_cancel=lambda: paused).done == 0
        assert store.pending_jobs(run)[0]["prompt_id"] == "ours"
        assert pending == {"theirs"}
        assert ("ours" in running) == executing
        assert "foreign-running" in running
    with Store(project.db_path) as store, ComfyClient("http://fake", transport=httpx.MockTransport(reply)) as client:
        assert run_jobs(project, store, [job], client, run_id=run, api=api).done == 1
    assert submitted == (1 if executing else 2)


def test_ambiguous_submission_is_not_replayed_in_the_same_attempt(rendering):
    project, api, job, run = rendering
    calls = []

    def reply(request):
        calls.append(request.url.path)
        raise httpx.ReadTimeout("no acknowledgement", request=request)

    with Store(project.db_path) as store, ComfyClient("http://fake", transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(ComfyUnavailable, match="did not confirm submission"):
            run_jobs(project, store, [job], client, run_id=run, api=api)
        assert store.pending_jobs(run)[0]["prompt_id"] is None
    assert calls == ["/prompt"]
