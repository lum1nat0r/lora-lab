import re
from itertools import product
from pathlib import Path
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lora_lab.comfy.client import ComfyClient
from lora_lab.config import load_project
from lora_lab.db import Store
from lora_lab.grid import Job, expand
from lora_lab.scorers.defects import HealthScorer
from lora_lab.scorers.run import score_run
from lora_lab.web.app import create_app


def _seed(root: Path, tmp: Path, *, scored: bool = True, epochs: tuple[int, ...] = (20,)):
    project = load_project(root, use_local=False).model_copy(deep=True)
    project.data_dir = tmp / "data"
    project.db_path = tmp / "db.sqlite"
    project.data_dir.mkdir(parents=True, exist_ok=True)

    store = Store(project.db_path)
    run_id = store.upsert_run("smoke", "hash", "fast", {})
    for lora, epoch in product(("lora_a", "lora_b"), epochs):
        for scenario in ("still_life", "landscape"):
            job = Job(
                subject="subject_a",
                lora_id=lora,
                epoch=epoch,
                strength=1.0,
                scenario=scenario,
                seed=1,
                lora_file=f"{lora}.safetensors",
            )
            job_id = store.add_job(run_id, f"{lora}-{epoch}-{scenario}", job, {})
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


def test_report_compare_groups_sort_by_numeric_epoch(root: Path, tmp_path: Path) -> None:
    project = _seed(root, tmp_path, scored=False, epochs=(20, 10, 5, 15))
    client = TestClient(create_app(project))

    page = client.get("/report", params={"run": "smoke"}).text
    groups = page.split('class="compare-block"')[1:]
    assert 'name="group" value="epoch"' in page
    assert len(groups) == 2
    for scenario, group in zip(("landscape", "still_life"), groups, strict=True):
        assert f"<strong>Szenario: {scenario}</strong>" in group
        assert re.findall(r'data-epoch="(\d+)"', group) == ["5", "5", "10", "10", "15", "15", "20", "20"]

    page = client.get("/report", params={
        "run": "smoke", "group": "epoch", "scenario": "still_life", "seed": "1",
    }).text
    groups = page.split('class="compare-block"')[1:]
    assert 'name="group" value="scenario"' in page
    assert '<option value="still_life" selected>' in page
    assert '<option value="1" selected>Seed 1</option>' in page
    assert len(groups) == 4
    for epoch, group in zip((5, 10, 15, 20), groups, strict=True):
        assert f"<strong>Epoche {epoch}</strong>" in group
        assert re.findall(r'data-epoch="(\d+)"', group) == [str(epoch)] * 4
        assert re.findall(r'data-scenario="([^"]+)"', group) == ["landscape"] * 2 + ["still_life"] * 2


def test_dashboard_and_report_render(root: Path, tmp_path: Path) -> None:
    project = _seed(root, tmp_path)
    client = TestClient(create_app(project))

    assert client.get("/healthz").json() == {"status": "ok"}
    index = client.get("/")
    assert index.status_code == 200
    assert '<a href="/" aria-current="page">Übersicht</a>' in index.text
    assert 'href="/report">Auswertung öffnen' in index.text
    assert 'data-compare-url="/report?scenario=landscape&amp;seed=1&amp;subject=subject_a' in index.text
    assert '<dialog id="img-modal"' in index.text

    report = client.get("/report")
    assert report.status_code == 200
    assert "Ranking noch nicht verfügbar" in report.text
    assert "Szenario-Matrix" not in report.text
    assert "Empfohlene Einstellung" not in report.text
    assert '<a class="button primary" href="#compare-section">Bilder direkt vergleichen</a>' in report.text
    assert 'id="compare-section" tabindex="-1"' in report.text
    assert 'aria-haspopup="dialog"' in report.text
    assert '<dialog id="img-modal"' in report.text
    assert "/images/images/" in report.text
    assert "0 von 4 Bildern im Ranking" in report.text
    assert "VLM-Bewertung: 0/4 Bilder vollständig" in report.text
    assert "Gesichtstreue: <strong>0/4</strong>" in report.text
    assert "Prompt-Treue: <strong>0/4</strong>" in report.text
    assert "Bildqualität: <strong>4/4</strong>" in report.text
    assert 'data-quality=' in report.text
    assert report.text.index('id="manage-runs"') < report.text.index('action="/report/delete-run"')
    assert 'name="all_runs" value="1"' in report.text

    api = client.get("/api/report").json()
    assert api["samples"] == 0 and api["results"] == []
    assert api["compare"][0]["by_op"].popitem()[1]["utility"] is None
    assert len(api["compare"]) == 2

    with Store(project.db_path) as store:
        for row in store.images_for_run():
            _add_vlm_scores(store, row["id"])
    api = client.get("/api/report").json()
    assert api["samples"] == 4 and len(api["results"]) == 2
    assert api["results"][0]["axis_coverage"] == {"identity": 0, "adherence": 2, "quality": 2}
    assert api["results"][0]["ranking_axes"] == ["adherence", "quality"]
    report = client.get("/report").text
    assert "Szenario-Matrix" in report and "VLM-Bewertung: 4/4 Bilder vollständig" in report
    assert '<button type="button" class="matrix-cell"' in report
    assert 'aria-expanded="false" aria-controls="gal-1"' in report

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


@pytest.mark.parametrize("stage, target", [
    ("unscored", "/run#scoring"), ("running", "/run#run-live"), ("ready", "/run#generate"),
    ("no_loras", "/loras"), ("no_subjects", "/setup/subjects/new"),
    ("no_scenarios", "/setup/scenarios/new"),
])
def test_dashboard_recommends_next_step(root, tmp_path, monkeypatch, stage, target):
    project = _seed(root, tmp_path, scored=False)
    if stage not in ("unscored", "running"):
        project.db_path = tmp_path / "empty.sqlite"
    if stage == "no_loras":
        project.grid.loras = []
    elif stage == "no_subjects":
        project.subjects = {}
    elif stage == "no_scenarios":
        project.scenarios = {}
    app = create_app(project)
    if stage == "running":
        monkeypatch.setattr(app.state.lora.runner, "snapshot", lambda: {"running": True})
    page = TestClient(app).get("/").text
    assert f'class="button primary" href="{target}"' in page


def _add_vlm_scores(store, image_id, *, missing_prompt=False, missing_defects=False):
    for axis, missing in (("adherence", missing_prompt), ("defects", missing_defects)):
        store.add_score(image_id, axis, "v1", axis, 0.8 if axis == "adherence" else 0.0,
                        {"judge": "vlm", "missing": ["test_question"] if missing else [],
                         "retryable": missing})


@pytest.mark.parametrize("missing_prompt", [True, False])
def test_partial_vlm_blocks_entire_cohort_but_not_other_cohorts(root, tmp_path, missing_prompt):
    project = _seed(root, tmp_path)
    project.vlm_url, project.vlm_model = "http://example.test/v1", "test"
    with Store(project.db_path) as store:
        rows = store.images_for_run()
        for row in rows:
            _add_vlm_scores(store, row["id"])
        partial = rows[-1]["id"]
        _add_vlm_scores(store, partial, missing_prompt=missing_prompt, missing_defects=not missing_prompt)
        run = store.upsert_run("independent", "hash", "fast", {})
        job = Job("subject_b", "other", 1, 1, "landscape", 1)
        job_id = store.add_job(run, "independent", job, {})
        store.add_image(job_id, 0, "frame.png", "", "output", rows[0]["path"], None, 1, 1, 1)
        store.set_status(job_id, "done")
        _add_vlm_scores(store, store.images_for_run(run)[0]["id"])
    client = TestClient(create_app(project))
    blocked = client.get("/api/report", params={"run": "smoke"}).json()
    assert blocked["results"] == [] and blocked["vlm"] == {"complete": 3, "partial": 1}
    assert len(blocked["compare"]) == 2
    assert all(item["utility"] is None for cell in blocked["compare"] for item in cell["by_op"].values())
    assert "VLM unvollständig" in client.get("/run").text
    assert "(3/4)" in client.get("/run").text
    payload = client.get("/api/report").json()
    assert [row["subject"] for row in payload["results"]] == ["subject_b"]
    with Store(project.db_path) as store:
        _add_vlm_scores(store, partial)
    assert "VLM vollständig" in client.get("/run").text
    assert len(client.get("/api/report").json()["results"]) == 3


def test_unconfigured_vlm_and_missing_scenario_questions(root, tmp_path, monkeypatch):
    project = _seed(root, tmp_path)
    project.vlm_url = None
    monkeypatch.delenv("VLM_JUDGE_URL", raising=False)
    project.scenarios["landscape"].attributes = []
    client = TestClient(create_app(project))
    run = client.get("/run").text
    assert "VLM nicht konfiguriert" in run
    assert "2 Bilder ohne Szenario-Prüffragen" in run
    assert client.get("/api/report").json()["vlm"] == {"pending": 2, "no_questions": 2}
    assert "Für 2 Bilder fehlen Szenario-Prüffragen" in client.get("/report").text


def test_unscored_filtered_report_shows_coverage_and_run_management(root, tmp_path):
    project = _seed(root, tmp_path, scored=False)
    client = TestClient(create_app(project))
    page = client.get("/report", params={"run": "smoke"}).text
    assert "0 von 4 Bildern im Ranking" in page
    assert "Bildqualität: <strong>0/4</strong>" in page
    assert 'href="/run?score_run=smoke#scoring"' in page
    scoring = client.get("/run", params={"score_run": "smoke"}).text
    assert 'name="run" value="smoke"' in scoring
    assert 'name="all_runs"' not in scoring
    assert "Runs verwalten · smoke" in page
    assert 'name="all_runs" value="1"' not in page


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


def test_score_progress_disables_actions(root, tmp_path, monkeypatch) -> None:
    project = _seed(root, tmp_path, scored=False)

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

    try:
        response = client.post("/run/score", data={"run": "smoke", "mode": "missing"},
                               follow_redirects=False)
        assert response.headers["location"] == "/run#run-live"
        assert started.wait(5)
        status = client.get("/api/run").json()
        assert status["running"]
        assert status["progress"] == {"done": 0, "total": 4}
        page = client.get("/run").text
        assert page.index('id="run-live"') < page.index('id="generate"')
        assert page.count('id="run-live"') == 1
        assert page.count('name="mode" value="missing" data-run-button disabled') == 2
        assert page.count('name="mode" value="force" data-run-button disabled') == 2
    finally:
        release.set()
        app.state.lora.runner._thread.join(timeout=5)
    status = client.get("/api/run").json()
    assert status["error"] is None and not status["running"]
    assert status["progress"] == {"done": 4, "total": 4}
    page = client.get("/run").text
    assert page.index('id="generate"') < page.index('id="run-live"')


@pytest.mark.parametrize("mode", ["missing", "force"])
@pytest.mark.parametrize("all_runs", [False, True])
def test_score_actions_are_scoped_to_completed_jobs(root, tmp_path, monkeypatch, mode, all_runs):
    project = _seed(root, tmp_path, scored=False)
    project.vlm_url = None
    monkeypatch.delenv("VLM_JUDGE_URL", raising=False)
    monkeypatch.setattr("lora_lab.scorers.run.build_default_scorers",
                        lambda *_args, **_kwargs: ([HealthScorer()], None))
    with Store(project.db_path) as store:
        run = store.run_by_name("smoke")["id"]
        rows = store.images_for_run(run)
        already, missing, third, failed = [row["id"] for row in rows]
        score_run(project, store, [HealthScorer()], job_ids=[rows[0]["job_id"]])
        store.set_status(rows[-1]["job_id"], "failed")
        other = store.upsert_run("other", "hash", "fast", {})
        job = Job("subject_a", "other", 1, 1, "landscape", 1)
        other_job = store.add_job(other, "different", job, {})
        store.add_image(other_job, 0, "frame.png", "", "output", rows[0]["path"], None, 1, 1, 1)
        store.set_status(other_job, "done")
        empty = store.upsert_run("empty", "hash", "fast", {})
        store.set_status(store.add_job(empty, "empty", job, {}), "done")
        other_image = store.images_for_run(other)[0]["id"]

    app = create_app(project)
    client = TestClient(app)
    page = client.get("/run").text
    for label in ("Fehlende Scores für alle Runs berechnen", "Alle Runs neu berechnen",
                  "Fehlende Scores berechnen", "Alle neu bewerten"):
        assert label in page
    assert 'name="run" value="smoke"' in page and 'name="run" value="other"' in page
    assert 'name="run" value="empty"' not in page and 'name="job_id"' not in page

    for invalid in ({}, {"mode": mode}, {"all_runs": "1", "mode": "invalid"},
                    {"run": "unknown", "mode": mode},
                    {"run": "smoke", "all_runs": "1", "mode": mode}):
        response = client.post("/run/score", data=invalid, follow_redirects=False)
        assert "err=" in response.headers["location"]
    assert client.get("/api/run").json()["kind"] is None

    scope = {"all_runs": "1"} if all_runs else {"run": "smoke"}
    response = client.post("/run/score", data={"mode": mode, **scope}, follow_redirects=False)
    app.state.lora.runner._thread.join(timeout=5)
    page = client.get(response.headers["location"]).text
    assert 'name="all_runs" value="1"' in page
    assert 'name="run" value="smoke"' in page and 'name="run" value="other"' in page
    status = client.get("/api/run").json()
    assert status["error"] is None and not status["running"]
    assert sum(line.startswith("skip (already scored)") for line in status["log"]) == (mode == "missing")
    with Store(project.db_path) as store:
        scored = {row["id"] for row in store.scored_images() if row["quality"] is not None}
    assert failed not in scored
    assert scored == {already, missing, third} | ({other_image} if all_runs else set())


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
        assert res.headers["location"].endswith("#run-live")
        app.state.lora.runner._thread.join(timeout=5)
        status = client.get("/api/run").json()
        assert status["error"] is None and not status["running"]

    initial = client.get("/run").text
    assert 'name="limit"' not in initial
    assert f"Grid starten · ca. {len(planned)} neue Bilder" in initial
    generate("smoke")
    with Store(project.db_path) as store:
        run_id = store.run_by_name("new-render")["id"]
        rendered = store.images_for_run(run_id)
    assert {row["lora_id"] for row in rendered} == {job.lora_id for job in planned}
    assert {row["seed"] for row in rendered} == {11}
    assert {row["strength"] for row in rendered} == {1.0}
    page = client.get("/run", params={"render_run": "new-render"}).text
    assert f"{len(planned) - len(rendered)} von {len(planned)} offen" in page
    assert f"Grid fortsetzen · ca. {len(planned) - len(rendered)} neue Bilder" in page
    # Resume the same frozen plan after editing the current seed list.
    project.grid.seeds = [101]
    generate("resume", "new-render")
    assert len(submissions) == len(planned)
    finished = client.get("/run", params={"render_run": "new-render"}).text
    assert f"0 von {len(planned)} offen" in finished
    assert "Grid fortsetzen · 0 neue Bilder" in finished
    generate("resume", "new-render")
    assert len(submissions) == len(planned)
