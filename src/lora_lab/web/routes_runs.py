"""Run page: plan, generate, score, stop."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..comfy.workflow import WorkflowError
from ..config import ProjectConfig
from ..db import Store
from ..experiment import load_api
from ..grid import expand, smoke_jobs
from .runner import frozen_render, remaining_renders

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _state(request: Request):
    return request.app.state.lora


def _flash(
    url: str, *, ok: str | None = None, err: str | None = None, render_run: str | None = None
) -> RedirectResponse:
    params = {"render_run": render_run} if render_run else {}
    if ok:
        params["ok"] = ok
    if err:
        params["err"] = err
    return RedirectResponse(url + ("?" + urlencode(params) if params else ""), status_code=303)


def _plan(project: ProjectConfig, store: Store, render_run: str | None) -> dict:
    if render_run:
        try:
            project, api, _ = frozen_render(project, store, render_run)
        except ValueError as exc:
            return {"error": str(exc), "total": 0}
    jobs = expand(project.grid, project.scenario_list(), project.subjects)
    preview = smoke_jobs(jobs)
    plan = {"total": len(jobs), "smoke_total": len(preview), "profile": project.grid.profile}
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


@router.get("/run", response_class=HTMLResponse)
def run_page(request: Request, render_run: str | None = None) -> HTMLResponse:
    state = _state(request)
    project = state.project
    snapshot = state.runner.snapshot()
    completed = {}
    with Store(project.db_path) as store:
        plan = _plan(project, store, render_run)
        render_runs = store.frozen_runs()
        for job in store.completed_jobs():
            completed.setdefault(job["run_name"], []).append(job)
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
            "completed": completed,
            "loras": len(project.grid.loras),
            "scenarios": len(project.scenario_list()),
            "refs": refs,
            "refs_ok": sum(1 for value in refs.values() if value),
            "refs_total": len(refs),
            "vlm": bool(
                (project.vlm_url or os.environ.get("VLM_JUDGE_URL"))
                and (project.vlm_model or os.environ.get("VLM_JUDGE_MODEL"))
            ),
            "identity": Path(
                os.environ.get("ARCFACE_MODEL", "/opt/face/w600k_r50.onnx")
            ).is_file(),
        },
    )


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
        if not project.grid.loras or not project.scenario_list():
            raise ValueError("LoRAs und Szenarien auswählen, bevor ein Lauf gestartet wird.")
        state.runner.start("generate", state.runner.generate, mode, render_run)
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Generierung gestartet.", render_run=render_run)


@router.post("/run/score")
async def run_score(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    render_run = str(form.get("render_run", "")).strip() or None
    missing_run = str(form.get("missing_run", "")).strip()
    try:
        if missing_run:
            with Store(state.project.db_path) as store:
                run = store.run_by_name(missing_run)
            if run is None:
                raise ValueError("Run nicht gefunden.")
            state.runner.start("score", state.runner.score, run_id=run["id"], completed_only=True)
        else:
            try:
                job_ids = sorted({int(value) for value in form.getlist("job_id")})
            except (ValueError, TypeError) as exc:
                raise ValueError("Ungültige Job-Auswahl.") from exc
            if not job_ids:
                raise ValueError("Bitte abgeschlossene Jobs auswählen.")
            if job_ids[0] < 1 or job_ids[-1] > 2**63 - 1:
                raise ValueError("Ungültige Job-Auswahl.")
            state.runner.start(
                "score", state.runner.score, only_missing=not bool(form.get("force")), job_ids=job_ids
            )
    except (ValueError, RuntimeError) as exc:
        return _flash("/run", err=str(exc), render_run=render_run)
    return _flash("/run", ok="Scoring gestartet.", render_run=render_run)


@router.post("/run/stop")
def run_stop(request: Request, render_run: str | None = None) -> RedirectResponse:
    _state(request).runner.stop()
    return _flash("/run", ok="Pause angefordert.", render_run=render_run)


@router.get("/api/run")
def run_status(request: Request) -> dict:
    return _state(request).runner.snapshot()
