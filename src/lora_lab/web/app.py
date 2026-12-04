"""FastAPI application: dashboard, report, images and the setup/run routers."""

from __future__ import annotations

import os
from collections import defaultdict
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..analyze.agreement import calibration
from ..analyze.report import gate_by_calibration, samples_from_store
from ..config import ProjectConfig, load_project
from ..db import Store
from . import routes_loras, routes_review, routes_runs, routes_setup
from .routes_loras import router as loras_router
from .routes_review import router as review_router
from .routes_runs import router as runs_router
from .routes_setup import router as setup_router
from .state import AppState, vlm_configured

HERE = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=str(HERE / "templates"))


def _compare_groups(rows: list[dict], by_epoch: bool) -> list[dict]:
    if by_epoch:
        groups = defaultdict(list)
        for row in rows:
            for img in row["by_op"].values():
                groups[img["epoch"], row["cohort"], row["seed"]].append(img)
        return [
            dict(title=f"Epoche {epoch}", cohort=cohort, seed=seed,
                 images=sorted(images, key=lambda img: (img["scenario"], img["lora_id"], img["strength"])))
            for (epoch, cohort, seed), images in sorted(groups.items())
        ]
    return [
        dict(title=f"Szenario: {row['scenario']}", cohort=row["cohort"], seed=row["seed"],
             images=sorted(row["by_op"].values(), key=lambda img: (img["epoch"], img["lora_id"], img["strength"])))
        for row in rows
    ]


def create_app(
    project: ProjectConfig,
    reload_fn=None,
) -> FastAPI:
    app = FastAPI(title="lora-lab", version="0.2.0")
    state = AppState(project, reload_fn)
    app.state.lora = state

    # every router keeps its own template env; all of them render base.html
    fizgig_url = os.environ.get("FIZGIG_URL") or "http://localhost"
    for env in (TEMPLATES, routes_loras.templates, routes_review.templates,
                routes_runs.templates, routes_setup.templates):
        env.env.globals["fizgig_url"] = fizgig_url

    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    app.include_router(setup_router)
    app.include_router(loras_router)
    app.include_router(runs_router)
    app.include_router(review_router)

    def store() -> Store:
        return Store(state.project.db_path)

    def report_payload(run_id: int | None) -> dict[str, object]:
        from ..analyze.report import build_report

        db = store()
        try:
            # cheap invalidation key: any new/deleted job, image or score
            # changes one of these three numbers
            key = (
                tuple(sorted(db.counts(run_id).items())),
                db.image_count(),
                db.score_count(),
                db.score_max_created_at(),
                # gold labels move the judge gate
                db.label_count(),
                db.label_max_created_at(),
            )
            cached = state.report_cache.get(run_id)
            if cached is not None and cached[0] == key:
                return cached[1]
            payload = build_report(db, run_id=run_id, bootstrap=800, stability_draws=300,
                                   project=state.project)
        finally:
            db.close()
        state.report_cache[run_id] = (key, payload)
        return payload

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        project = state.project
        snapshot = state.runner.snapshot()
        scenarios = len(project.scenario_list())
        with store() as db:
            counts = db.counts()
            images_recent = list(db.recent_images(24))
            samples = gate_by_calibration(samples_from_store(
                db, image_ids=[row["id"] for row in images_recent],
            ), calibration(db))
            recent = [dict(img=sample, compare_url="/report?" + urlencode({
                "scenario": sample.scenario, "seed": sample.seed, "subject": sample.subject,
                "profile": sample.profile, "condition": sample.condition,
                "context": sample.render_context or "",
            }) + "#compare-section") for sample in reversed(samples)]
            images = db.image_count()
            if snapshot["running"]:
                next_step = ("/run#run-live", "Fortschritt ansehen", "Ein Auftrag läuft bereits.")
            elif db.has_unscored_completed_images():
                next_step = ("/run#scoring", "Bilder bewerten", "Es gibt fertige Bilder ohne Bewertung.")
            elif images:
                next_step = ("/report", "Auswertung öffnen", "Sieh dir die Auswertung und den Bildvergleich an.")
            elif not project.subjects:
                next_step = ("/setup/subjects/new", "Subjekt anlegen", "Ein Subjekt verbindet LoRAs mit ihrem Triggerwort und optionalen Referenzbildern.")
            elif not project.grid.loras:
                next_step = ("/loras", "LoRAs auswählen", "Wähle die Checkpoints, die du vergleichen möchtest.")
            elif not scenarios:
                next_step = ("/setup/grid" if project.scenarios else "/setup/scenarios/new",
                             "Szenarien auswählen" if project.scenarios else "Szenario anlegen",
                             "Der Renderplan braucht mindestens ein Szenario.")
            else:
                next_step = ("/run#generate", "Bilder generieren", "Starte mit einem kurzen Testlauf oder rendere das ganze Grid.")
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "project": project,
                "counts": counts,
                "recent": recent,
                "images": images,
                "loras": len(project.grid.loras),
                "scenarios": scenarios,
                "next_step": next_step,
            },
        )

    @app.get("/report", response_class=HTMLResponse)
    def report(
        request: Request,
        run: str | None = None,
        a: str | None = None,
        b: str | None = None,
        a_run: str | None = None,
        b_run: str | None = None,
        group: str = "scenario",
        reference: bool = False,
    ) -> HTMLResponse:
        run_id = _run_id_from_name(state, run)
        payload = report_payload(run_id)
        rows = payload["compare"]
        query = request.query_params
        scope_keys = ("subject", "profile", "condition", "context")
        compare_scope = {key: query[key] for key in scope_keys} if all(key in query for key in scope_keys) else {}
        if compare_scope:
            cohort_filter = tuple(compare_scope[key] for key in scope_keys[:3])
            rows = [row for row in rows if row["cohort"] == cohort_filter and row["context"] == compare_scope["context"]]
        db = store()
        try:
            runs = [dict(r) for r in db.runs()]
            paired = _paired(db, state.project, payload, a, b, a_run, b_run) if a and b else None
            can_retest = run_id is not None and db.run_manifest(run_id) is not None
        finally:
            db.close()
        return TEMPLATES.TemplateResponse(
            request,
            "report.html",
            {
                "project": state.project,
                "payload": payload,
                "by_epoch": group == "epoch",
                "compare_groups": _compare_groups(rows, group == "epoch"),
                "compare_scope": compare_scope,
                "can_retest": can_retest,
                "runs": runs,
                "selected": run,
                "paired": paired,
                "reference_comparison": reference,
                "pair_query": {"a": a, "b": b, "a_run": a_run, "b_run": b_run},
                "vlm": vlm_configured(state.project),
            },
        )

    @app.get("/api/report")
    def api_report(run: str | None = None) -> dict[str, object]:
        return report_payload(_run_id_from_name(state, run))

    @app.post("/report/delete-lora")
    async def report_delete_lora(request: Request) -> RedirectResponse:
        if state.runner.running():
            return RedirectResponse(
                "/report?" + urlencode({"err": "Lauf aktiv – bitte erst stoppen"}),
                status_code=303,
            )
        form = await request.form()
        lora_id = str(form.get("lora_id", "")).strip()
        run_name = str(form.get("run", "")).strip() or None
        subject = str(form.get("subject", "")).strip()
        all_runs = form.get("all_runs") == "1"
        query_id = "" if lora_id == f"{subject}:base" else lora_id
        profile = str(form.get("profile", "")).strip()
        condition = str(form.get("condition", "")).strip()
        db = store()
        try:
            try:
                epoch = int(str(form.get("epoch", "")))
                strength = float(str(form.get("strength", "")))
                if not all((lora_id, subject, profile, condition)) or not isfinite(strength):
                    raise ValueError("Die vollständige LoRA-Einstellung auswählen.")
                run_id = _deletion_scope(db, run_name, all_runs)
            except ValueError as exc:
                return _delete_error(str(exc))
            stats = db.delete_lora(
                state.project.data_dir,
                query_id,
                subject=subject,
                profile=profile,
                condition=condition,
                epoch=epoch,
                strength=strength,
                run_id=run_id,
                all_runs=all_runs,
            )
        finally:
            db.close()

        params: dict[str, str] = {
            "ok": f"{lora_id} gelöscht ({stats['files']} Bilder, {stats['jobs']} Jobs entfernt)"
        }
        if run_name:
            params["run"] = run_name
        return RedirectResponse("/report?" + urlencode(params), status_code=303)

    @app.post("/report/rescore-lora")
    async def report_rescore_lora(request: Request) -> RedirectResponse:
        if state.runner.running():
            return RedirectResponse(
                "/report?" + urlencode({"err": "Lauf aktiv – bitte erst stoppen"}),
                status_code=303,
            )
        form = await request.form()
        lora_id = str(form.get("lora_id", "")).strip()
        run_name = str(form.get("run", "")).strip() or None
        subject = str(form.get("subject", "")).strip()
        profile = str(form.get("profile", "")).strip()
        condition = str(form.get("condition", "")).strip()
        try:
            epoch = int(str(form.get("epoch", "")))
            strength = float(str(form.get("strength", "")))
            if not all((lora_id, subject, profile, condition)) or not isfinite(strength):
                raise ValueError("Die vollständige LoRA-Einstellung auswählen.")
            run_id = _run_id_from_name(state, run_name)
        except (ValueError, HTTPException) as exc:
            return _delete_error(str(exc))

        query_id = "" if lora_id == f"{subject}:base" else lora_id
        try:
            state.runner.start(
                "score", state.runner.score, False, query_id, epoch, strength, run_id,
                subject=subject, profile=profile, condition=condition,
            )
        except RuntimeError as exc:
            return RedirectResponse("/report?" + urlencode({"err": str(exc)}), status_code=303)

        params: dict[str, str] = {
            "ok": (
                f"Neubewertung von {lora_id} (ep{epoch}, "
                f"s{strength:g}) gestartet – Seite nach Abschluss neu laden"
            )
        }
        if run_name:
            params["run"] = run_name
        return RedirectResponse("/report?" + urlencode(params), status_code=303)

    @app.post("/report/delete-run")
    async def report_delete_run(request: Request) -> RedirectResponse:
        if state.runner.running():
            return RedirectResponse(
                "/report?" + urlencode({"err": "Lauf aktiv – bitte erst stoppen"}),
                status_code=303,
            )
        form = await request.form()
        run_name = str(form.get("run", "")).strip() or None

        all_runs = form.get("all_runs") == "1"
        db = store()
        try:
            try:
                run_id = _deletion_scope(db, run_name, all_runs)
            except ValueError as exc:
                return _delete_error(str(exc))
            stats = db.delete_run(state.project.data_dir, run_id=run_id, all_runs=all_runs)
        finally:
            db.close()

        label = f"Run '{run_name}'" if run_name else "Alle Runs"
        params = {"ok": f"{label} gelöscht ({stats['files']} Bilder, {stats['jobs']} Jobs entfernt)"}
        return RedirectResponse("/report?" + urlencode(params), status_code=303)

    @app.get("/api/summary")
    def summary() -> dict[str, object]:
        db = store()
        try:
            return {
                "grid": state.project.grid.name,
                "profile": state.project.grid.profile,
                "counts": db.counts(),
                "images": db.image_count(),
                "runs": [dict(r) for r in db.runs()],
            }
        finally:
            db.close()

    @app.get("/images/{path:path}")
    def image(path: str) -> FileResponse:
        root = (state.project.data_dir / "images").resolve()
        target = (state.project.data_dir / path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(target)

    return app


def _deletion_scope(db: Store, name: str | None, all_runs: bool) -> int | None:
    if bool(name) == all_runs:
        raise ValueError("Einen Run oder ausdrücklich alle Runs auswählen.")
    if all_runs:
        return None
    row = db.run_by_name(name)
    if row is None:
        raise ValueError(f"Run '{name}' nicht gefunden")
    return int(row["id"])


def _delete_error(message: str) -> RedirectResponse:
    return RedirectResponse("/report?" + urlencode({"err": message}), status_code=303)


def _paired(
    db: Store, project: ProjectConfig, payload: dict, a: str, b: str,
    a_run: str | None, b_run: str | None,
) -> dict:
    from ..analyze.report import (
        gate_by_calibration,
        paired_report,
        samples_from_store,
        vlm_ready_cohorts,
    )
    from ..analyze.stats import cohort

    samples = {}
    for side, name in (("a", a_run), ("b", b_run)):
        run_id = None
        if name:
            row = db.run_by_name(name)
            if row is None:
                return {"error": f"Run '{name}' nicht gefunden"}
            run_id = int(row["id"])
        rows = gate_by_calibration(samples_from_store(db, run_id, project=project), payload["calibration"])
        ready = vlm_ready_cohorts(rows)
        samples[side] = [row for row in rows if cohort(row) in ready]
    result = paired_report(samples["a"], samples["b"], a, b, bootstrap=1000)
    if result and result["axis_pairs"]["adherence"] == result["pairs"]:
        return result
    return {"error": f"{a} und {b} haben keine gemeinsamen Szenario/Seed-Zellen "
                     "mit vergleichbaren VLM-Scores in vollständig bewerteten Gruppen "
                     "(bei mehrdeutigen Namen die vollständige Einstellung wählen)."}


def _run_id_from_name(state: AppState, run: str | None) -> int | None:
    if not run:
        return None
    db = Store(state.project.db_path)
    try:
        row = db.run_by_name(run)
        if row is None:
            raise HTTPException(404, f"Run '{run}' nicht gefunden")
        return int(row["id"])
    finally:
        db.close()


def serve(project: ProjectConfig, host: str = "127.0.0.1", port: int = 8099) -> None:
    import uvicorn

    app = create_app(project, reload_fn=lambda: load_project(project.root))
    uvicorn.run(app, host=host, port=port, log_level="info")
