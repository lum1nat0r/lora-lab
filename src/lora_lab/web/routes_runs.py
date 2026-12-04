"""Run page: plan, queue, generate, score, stop."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..analyze.agreement import calibration
from ..analyze.report import gate_by_calibration, samples_from_store
from ..comfy.workflow import WorkflowError, load_workflow
from ..config import ProjectConfig
from ..db import Store
from ..experiment import load_api, manifest
from ..grid import expand, smoke_jobs
from .runner import frozen_render, remaining_renders
from .state import vlm_configured

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _state(request: Request):
    return request.app.state.lora


def _flash(
    url: str, *, ok: str | None = None, err: str | None = None, render_run: str | None = None,
    anchor: str = "", score_run: str | None = None,
) -> RedirectResponse:
    params = {"render_run": render_run} if render_run else {}
    if score_run:
        params["score_run"] = score_run
    if ok:
        params["ok"] = ok
    if err:
        params["err"] = err
    return RedirectResponse(url + ("?" + urlencode(params) if params else "") + anchor, status_code=303)


def _plan(project: ProjectConfig, store: Store, render_run: str | None) -> dict:
    if render_run:
        try:
            project, api, _ = frozen_render(project, store, render_run)
        except ValueError as exc:
            return {"error": str(exc), "total": 0}
    scenarios = project.scenario_list()
    jobs = expand(project.grid, scenarios, project.subjects)
    preview = smoke_jobs(jobs)
    plan = {
        "total": len(jobs), "smoke_total": len(preview), "profile": project.grid.profile,
        "loras": project.grid.loras, "scenarios": scenarios,
    }
    try:
        if not render_run:
            _, api = load_api(project, None)
        completed = store.completed_render_hashes()
        plan["remaining"] = remaining_renders(project, jobs, api, completed)
        plan["smoke_remaining"] = remaining_renders(project, preview, api, completed)
    except (OSError, ValueError, WorkflowError) as exc:
        plan["warning"] = (str(exc) if render_run else
                           "Offene Renderjobs werden beim Start mit den Live-Node-Daten ermittelt.")
    return plan


def _require_render_selection(project: ProjectConfig) -> None:
    if not project.grid.loras or not project.scenario_list() or not project.grid.conditions:
        raise ValueError("LoRAs, Szenarien und mindestens einen Render-Modus auswählen.")


def _queue_view(store: Store, snapshot: dict) -> list[dict]:
    labels = {
        "pending": "Wartet", "rendering": "Rendert", "scoring": "Scoring",
        "failed": "Fehler", "paused": "Pausiert", "done": "Rendern fertig",
    }
    active = snapshot["queue_id"] if snapshot["running"] else None
    entries = []
    for row in store.queued_runs():
        label = labels[row["status"]]
        if row["status"] in ("rendering", "scoring") and row["id"] != active:
            label = "Unterbrochen"
        entries.append(dict(row, label=label))
    return entries


@router.get("/run", response_class=HTMLResponse)
def run_page(
    request: Request, render_run: str | None = None, score_run: str | None = None,
) -> HTMLResponse:
    state = _state(request)
    project = state.project
    snapshot = state.runner.snapshot()
    with Store(project.db_path) as store:
        plan = _plan(project, store, render_run)
        render_runs = store.frozen_runs()
        queue = _queue_view(store, snapshot)
        samples = gate_by_calibration(samples_from_store(store, project=project), calibration(store))
        coverage = defaultdict(Counter)
        for sample in samples:
            coverage[sample.run_id][sample.vlm_status] += 1
        queue_errors = {entry["run_name"]: entry["error"] for entry in queue
                        if (entry["error"] or "").startswith("Scoring unvollständig:")}
        completed = [dict(name=run["name"], counts=coverage[run["id"]],
                          total=coverage[run["id"]].total(), error=queue_errors.get(run["name"]))
                     for run in store.runs() if run["id"] in coverage]
    refs = {
        subject.id: bool(
            subject.ref_dir
            and project.path(subject.ref_dir).is_dir()
            and any(project.path(subject.ref_dir).iterdir())
        )
        for subject in project.subjects.values()
    }
    return templates.TemplateResponse(
        request,
        "run.html",
        {
            "project": project,
            "plan": plan,
            "render_runs": render_runs,
            "render_run": render_run,
            "snapshot": snapshot,
            "queue": queue,
            "queue_open": any(entry["status"] != "done" for entry in queue),
            "completed": [run for run in completed if not score_run or run["name"] == score_run],
            "score_run": score_run,
            "refs": refs,
            "refs_ok": sum(1 for value in refs.values() if value),
            "refs_total": len(refs),
            "vlm": vlm_configured(project),
            "identity": Path(
                os.environ.get("ARCFACE_MODEL", "/opt/face/w600k_r50.onnx")
            ).is_file(),
        },
    )


@router.post("/run/queue/add")
async def queue_add(request: Request) -> RedirectResponse:
    form = await request.form()
    render_run = str(form.get("render_run", "")).strip() or None
    project = _state(request).project
    try:
        with Store(project.db_path) as store:
            run_id = None
            if render_run:
                project, workflow, run_id = frozen_render(project, store, render_run)
            _require_render_selection(project)
            if run_id is None:
                workflow = load_workflow(project.path(project.grid.workflow_for(project.grid.profile)))
            plan = manifest(project, workflow)
            if run_id is None:
                plan["grid"]["name"] = str(form.get("name", "")).strip() or project.grid.name
            entry_id = store.enqueue_run(
                plan, auto_score=form.get("auto_score") == "1", run_id=run_id,
            )
    except (OSError, ValueError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok=f"Run #{entry_id} zur Warteschlange hinzugefügt.", render_run=render_run)


@router.post("/run/queue/start")
def queue_start(request: Request, render_run: str | None = None) -> RedirectResponse:
    state = _state(request)
    project = state.project
    try:
        with Store(project.db_path) as store:
            if store.next_queued_run() is None:
                raise ValueError("Keine offenen Einträge in der Warteschlange.")
        state.runner.start("queue", state.runner.process_queue, project)
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Warteschlange gestartet.", render_run=render_run)


@router.post("/run/queue/{entry_id}/remove")
def queue_remove(request: Request, entry_id: int, render_run: str | None = None) -> RedirectResponse:
    state = _state(request)
    try:
        if not 1 <= entry_id <= 2**63 - 1:
            raise ValueError("Ungültiger Warteschlangeneintrag.")
        with Store(state.project.db_path) as store:
            state.runner.remove_from_queue(store, entry_id)
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Eintrag entfernt. Vorhandene Ergebnisse bleiben erhalten.", render_run=render_run)


@router.post("/run/generate")
async def run_generate(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    mode = str(form.get("mode", ""))
    render_run = str(form.get("render_run", "")).strip() or None
    if mode not in ("smoke", "resume"):
        return _flash("/run", err="Smoke-Test oder Grid-Fortsetzen auswählen.", render_run=render_run)
    project = state.project
    try:
        if render_run:
            with Store(project.db_path) as store:
                project, _, _ = frozen_render(project, store, render_run)
        _require_render_selection(project)
        name = str(form.get("name", "")).strip() or None
        state.runner.start("generate", state.runner.generate, mode, render_run, name=name)
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Generierung gestartet.", render_run=render_run, anchor="#run-live")


@router.post("/run/score")
async def run_score(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    render_run = str(form.get("render_run", "")).strip() or None
    run_name = str(form.get("run", ""))
    all_runs = form.get("all_runs") == "1"
    mode = form.get("mode")
    try:
        if bool(run_name) == all_runs or mode not in ("missing", "force"):
            raise ValueError("Einen Run oder ausdrücklich alle Runs und eine Bewertungsart auswählen.")
        run_id = None
        if run_name:
            with Store(state.project.db_path) as store:
                run = store.run_by_name(run_name)
            if run is None:
                raise ValueError("Run nicht gefunden.")
            run_id = run["id"]
        state.runner.start(
            "score", state.runner.score, only_missing=mode == "missing",
            run_id=run_id, completed_only=True, fail_on_judge_error=True,
        )
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Bewertung gestartet.", render_run=render_run,
                  score_run=run_name, anchor="#run-live")


@router.post("/run/stop")
def run_stop(request: Request, render_run: str | None = None) -> RedirectResponse:
    _state(request).runner.stop()
    return _flash("/run", ok="Pause angefordert.", render_run=render_run)


@router.get("/api/run")
def run_status(request: Request) -> dict:
    state = _state(request)
    snapshot = state.runner.snapshot()
    with Store(state.project.db_path) as store:
        return dict(snapshot, queue=_queue_view(store, snapshot))
