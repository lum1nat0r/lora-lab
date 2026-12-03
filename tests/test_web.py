from pathlib import Path
from threading import Event

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from lora_lab.comfy.client import ComfyClient
from lora_lab.config import load_project
from lora_lab.db import Store
from lora_lab.grid import Job, expand
from lora_lab.scorers.defects import HealthScorer
from lora_lab.scorers.run import score_run
from lora_lab.web.app import create_app


def _seed(root: Path, tmp: Path, *, scored: bool = True):
    project = load_project(root, use_local=False).model_copy(deep=True)
    project.data_dir = tmp / "data"
    project.db_path = tmp / "db.sqlite"
    project.data_dir.mkdir(parents=True, exist_ok=True)

    store = Store(project.db_path)
    run_id = store.upsert_run("smoke", "hash", "fast", {})
    for lora in ("lora_a", "lora_b"):
        for scenario in ("still_life", "landscape"):
            job = Job(
                subject="subject_a",
                lora_id=lora,
                epoch=20,
                strength=1.0,
                scenario=scenario,
                seed=1,
                lora_file=f"{lora}.safetensors",
            )
            job_id = store.add_job(run_id, f"{lora}-{scenario}", job, {})
            relative = f"images/{job.prefix()}/frame.png"
            target = project.data_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.effect_noise((96, 96), 120).convert("RGB").save(target)
            store.add_image(job_id, 0, "frame.png", "", "output", relative, "sha", 96, 96, 1)
            store.set_status(job_id, "done")
    if scored:
        score_run(project, store, [HealthScorer()], run_id=run_id)
    store.close()
    return project


def test_dashboard_and_report_render(root: Path, tmp_path: Path) -> None:
    project = _seed(root, tmp_path)
    client = TestClient(create_app(project))

    assert client.get("/healthz").json() == {"status": "ok"}
    index = client.get("/")
    assert index.status_code == 200
    assert "Dashboard" in index.text

    report = client.get("/report")
    assert report.status_code == 200
    assert "Ranking" in report.text
    assert "Szenario-Matrix" in report.text
    assert "Side-by-Side Bildvergleich" in report.text
    assert "/images/images/" in report.text

    api = client.get("/api/report").json()
    assert api["samples"] == 4
    assert len(api["results"]) == 2
    assert len(api["results"][0]["images"]) == 2
    assert api["results"][0]["axes"]["quality"] is not None
    assert api["results"][0]["axis_coverage"] == {"identity": 0, "adherence": 0, "quality": 2}
    assert api["results"][0]["ranking_axes"] == ["quality"]
    assert len(api["compare"]) == 2

    # Delete a single LoRA operating point and verify files + DB records are gone
    res = client.post(
        "/report/delete-lora",
        data={"lora_id": "lora_a", "subject": "subject_a", "epoch": "20", "profile": "fast",
              "condition": "lora", "strength": "1.0", "all_runs": "1"},
        follow_redirects=False,
    )
    assert res.status_code == 303
    api_after_lora = client.get("/api/report").json()
    assert api_after_lora["samples"] == 2
    assert [r["lora_id"] for r in api_after_lora["results"]] == ["lora_b"]
    assert not any((project.data_dir / "images").rglob("*lora_a*"))

    # Delete the entire run and verify everything is cleaned up
    res_run = client.post(
        "/report/delete-run",
        data={"run": "smoke"},
        follow_redirects=False,
    )
    assert res_run.status_code == 303
    api_empty = client.get("/api/report").json()
    assert api_empty["samples"] == 0
    assert api_empty["results"] == []
    assert list((project.data_dir / "images").rglob("*.png")) == []


def test_report_deletion_requires_exact_scope(root: Path, tmp_path: Path) -> None:
    project = _seed(root, tmp_path)
    with Store(project.db_path) as store:
        smoke = store.run_by_name("smoke")["id"]
        other = store.upsert_run("other", "hash", "fast", {})
        for run, subject in ((smoke, "subject_a"), (smoke, "subject_b"), (other, "subject_a")):
            job = Job(subject, "", 0, 0, "landscape", 1, condition="base_only")
            job_id = store.add_job(run, subject, job, {})
            relative = f"images/baseline-{run}-{subject}.png"
            (project.data_dir / relative).write_bytes(b"png")
            store.add_image(job_id, 0, "frame.png", "", "output", relative, None, 1, 1, 3)
            store.set_status(job_id, "done")
    client = TestClient(create_app(project))
    form = {"lora_id": "subject_a:base", "subject": "subject_a", "epoch": "0", "strength": "0",
            "profile": "fast", "condition": "base_only"}
    for scope in ({"run": "missing"}, {}, {"run": "smoke", "all_runs": "1"}):
        for target, data in (("lora", form | scope), ("run", scope)):
            res = client.post(f"/report/delete-{target}", data=data, follow_redirects=False)
            assert "err=" in res.headers["location"]
    with Store(project.db_path) as store:
        assert store.image_count() == 7

    res = client.post("/report/delete-lora", data=form | {"run": "smoke"}, follow_redirects=False)
    assert "ok=" in res.headers["location"]
    assert not (project.data_dir / f"images/baseline-{smoke}-subject_a.png").exists()
    assert (project.data_dir / f"images/baseline-{smoke}-subject_b.png").exists()
    assert (project.data_dir / f"images/baseline-{other}-subject_a.png").exists()

    res = client.post("/report/delete-run", data={"all_runs": "1"}, follow_redirects=False)
    assert "ok=" in res.headers["location"]
    with Store(project.db_path) as store:
        assert store.image_count() == 0


def test_report_payload_is_cached_until_data_changes(root, tmp_path, monkeypatch) -> None:
    import lora_lab.analyze.report as report_mod

    project = _seed(root, tmp_path)
    calls = {"n": 0}
    original = report_mod.build_report

    def counting(store, **kwargs):
        calls["n"] += 1
        return original(store, **kwargs)

    monkeypatch.setattr(report_mod, "build_report", counting)
    client = TestClient(create_app(project))
    first = client.get("/api/report").json()
    second = client.get("/api/report").json()
    assert calls["n"] == 1
    assert second == first

    # a new score invalidates the cache
    store = Store(project.db_path)
    store.add_score(1, "face_count", "v1", "critical", 1.0, {})
    store.commit()
    store.close()
    third = client.get("/api/report").json()
    assert calls["n"] == 2
    assert third["total_images"] == first["total_images"]


def test_score_selected_completed_jobs(root, tmp_path, monkeypatch) -> None:
    project = _seed(root, tmp_path, scored=False)
    with Store(project.db_path) as store:
        first, second, unselected, unfinished = store.images_for_run()
        store.set_status(unfinished["job_id"], "failed")

    started, release = Event(), Event()

    class BlockingScorer(HealthScorer):
        def score(self, image):
            started.set()
            assert release.wait(5)
            return super().score(image)

    monkeypatch.setattr(
        "lora_lab.scorers.run.build_default_scorers",
        lambda *_args, **_kwargs: ([BlockingScorer()], None),
    )
    monkeypatch.delenv("VLM_JUDGE_URL", raising=False)
    project.vlm_url = None
    app = create_app(project)
    client = TestClient(app)

    page = client.get("/run").text
    assert '<details class="card">\n      <summary>smoke · 3 Jobs</summary>' in page
    for row in (first, second, unselected):
        assert f'name="job_id" value="{row["job_id"]}"' in page
    assert f'name="job_id" value="{unfinished["job_id"]}"' not in page

    def finish():
        app.state.lora.runner._thread.join(timeout=5)
        status = client.get("/api/run").json()
        assert not status["running"]
        return status

    assert "err=" in client.post("/run/score", follow_redirects=False).headers["location"]
    assert client.get("/api/run").json()["kind"] is None

    client.post("/run/score", data={"job_id": [first["job_id"], unfinished["job_id"]]})
    assert "nicht abgeschlossen" in finish()["error"]
    assert not started.is_set()

    selected = {"job_id": [first["job_id"], second["job_id"]]}
    try:
        client.post("/run/score", data=selected)
        assert started.wait(5)
        status = client.get("/api/run").json()
        assert status["running"]
        assert status["progress"] == {"done": 0, "total": 2}
    finally:
        release.set()
    status = finish()
    assert status["error"] is None
    assert status["progress"] == {"done": 2, "total": 2}
    assert client.get("/run").text.count('class="num">1 / 1') == 2
    with Store(project.db_path) as store:
        assert {row["id"] for row in store.scored_images() if row["quality"] is not None} == {
            first["id"],
            second["id"],
        }

    started.clear()
    client.post("/run/score", data=selected)
    assert sum(line.startswith("skip (already scored)") for line in finish()["log"]) == 2
    assert not started.is_set()
    client.post("/run/score", data={**selected, "force": "1"})
    assert finish()["error"] is None
    assert started.is_set()


def test_score_missing_shortcut_is_scoped_to_completed_jobs(root, tmp_path, monkeypatch):
    project = _seed(root, tmp_path, scored=False)
    project.vlm_url = None
    monkeypatch.delenv("VLM_JUDGE_URL", raising=False)
    monkeypatch.setattr("lora_lab.scorers.run.build_default_scorers",
                        lambda *_args, **_kwargs: ([HealthScorer()], None))
    with Store(project.db_path) as store:
        run = store.run_by_name("smoke")["id"]
        rows = store.images_for_run(run)
        already, missing, _, failed = [row["id"] for row in rows]
        score_run(project, store, [HealthScorer()], job_ids=[rows[0]["job_id"]])
        store.set_status(rows[-1]["job_id"], "failed")
        other = store.upsert_run("other", "hash", "fast", {})
        job = Job("subject_a", "other", 1, 1, "landscape", 1)
        other_job = store.add_job(other, "different", job, {})
        store.add_image(other_job, 0, "frame.png", "", "output", rows[0]["path"], None, 1, 1, 1)
        store.set_status(other_job, "done")

    app = create_app(project)
    client = TestClient(app)
    assert 'name="missing_run" value="smoke"' in client.get("/run").text
    assert "err=" in client.post("/run/score", data={"missing_run": "unknown"},
                                 follow_redirects=False).headers["location"]
    # The per-run shortcut ignores manual selections and the force checkbox.
    client.post("/run/score", data={"missing_run": "smoke", "force": "1", "job_id": str(other_job)})
    app.state.lora.runner._thread.join(timeout=5)
    status = client.get("/api/run").json()
    assert status["error"] is None and not status["running"]
    assert sum(line.startswith("skip (already scored)") for line in status["log"]) == 1
    with Store(project.db_path) as store:
        scores = {row["id"]: row["quality"] for row in store.scored_images()}
    assert scores[already] is not None and scores[missing] is not None
    assert scores[failed] is None and scores[max(scores)] is None


def test_smoke_and_resume_render_plan(root, tmp_path, monkeypatch):
    project = _seed(root, tmp_path, scored=False)
    project.comfy_output_dir = None
    project.grid.name = "new-render"
    project.grid.scenarios = [next(iter(project.scenarios))]
    project.grid.seeds = [11, 22]
    project.grid.conditions = ["lora"]
    project.grid.strengths = [0.8, 1.0]
    planned = expand(project.grid, project.scenario_list(), project.subjects)
    submissions = []
    png = next(project.data_dir.rglob("*.png")).read_bytes()

    def reply(request):
        path = request.url.path
        if path == "/object_info":
            return httpx.Response(200, json={})
        if path == "/prompt":
            pid = str(len(submissions) + 1)
            submissions.append(pid)
            return httpx.Response(200, json={"prompt_id": pid})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={pid: {"outputs": {"9": {"images": [{"filename": "frame.png"}]}}}})
        if path == "/view":
            return httpx.Response(200, content=png)
        raise AssertionError(f"unexpected request {path}")

    monkeypatch.setattr("lora_lab.web.runner.ComfyClient",
                        lambda url: ComfyClient(url, transport=httpx.MockTransport(reply)))
    app = create_app(project)
    client = TestClient(app)

    def generate(mode, run=None):
        data = {"mode": mode, "render_run": run or ""}
        res = client.post("/run/generate", data=data, follow_redirects=False)
        assert "ok=" in res.headers["location"]
        app.state.lora.runner._thread.join(timeout=5)
        status = client.get("/api/run").json()
        assert status["error"] is None and not status["running"]

    assert 'name="limit"' not in client.get("/run").text
    generate("smoke")
    with Store(project.db_path) as store:
        run_id = store.run_by_name("new-render")["id"]
        rendered = store.images_for_run(run_id)
    assert {row["lora_id"] for row in rendered} == {job.lora_id for job in planned}
    assert {row["seed"] for row in rendered} == {11}
    assert {row["strength"] for row in rendered} == {1.0}
    page = client.get("/run", params={"render_run": "new-render"}).text
    assert f"{len(planned) - len(rendered)} von {len(planned)} offen" in page
    # Resume the same frozen plan after editing the current seed list.
    project.grid.seeds = [101]
    generate("resume", "new-render")
    assert len(submissions) == len(planned)
    assert f"0 von {len(planned)} offen" in client.get("/run", params={"render_run": "new-render"}).text
    generate("resume", "new-render")
    assert len(submissions) == len(planned)
