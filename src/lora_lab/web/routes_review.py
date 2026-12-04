"""Human review: gold labels for judge calibration and the blind A/B tournament."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..analyze.agreement import DEFECT_PREFIX, MIN_LABELS, REJECT_KAPPA, TRUST_KAPPA, calibration
from ..analyze.report import gate_by_calibration, samples_from_store
from ..analyze.stats import analyse_all, cohort, op_of, operating_point
from ..analyze.tournament import pick_pair, render_cell, row_op, standings
from ..config import ProjectConfig, WorkflowBindings
from ..db import Store
from ..experiment import comparison_context, run_project
from ..scorers.defects import DEFECT_QUESTIONS, PROMPT_DEFECT_QUESTIONS

# the label page shows the prompt, so a human can tick the prompt defects too
LABEL_DEFECTS = {**DEFECT_QUESTIONS, **PROMPT_DEFECT_QUESTIONS}

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

FINALISTS = 6


def _state(request: Request):
    return request.app.state.lora


def _run_id(store: Store, name: str | None) -> int | None:
    if not name:
        return None
    row = store.run_by_name(name)
    if row is None:
        raise HTTPException(404, f"Run '{name}' nicht gefunden")
    return int(row["id"])


def _back(url: str, run: str | None, **params: str) -> RedirectResponse:
    if run:
        params["run"] = run
    return RedirectResponse(url + ("?" + urlencode(params) if params else ""), status_code=303)


def _votes(store: Store, run_id: int | None) -> dict[tuple, list[tuple[str, str, str]]]:
    votes: dict[tuple, list[tuple[str, str, str]]] = {}
    for r in store.comparisons(run_id):
        group = (r["subject"], r["profile"], r["condition"])
        left = op_of(r["left_lora"], r["subject"], r["left_epoch"], r["left_strength"], *group[1:])
        right = op_of(r["right_lora"], r["subject"], r["right_epoch"], r["right_strength"], *group[1:])
        if left != right:
            votes.setdefault(group, []).append((left, right, r["winner"]))
    return votes


def _render_contexts(store: Store, rows: list[dict]) -> None:
    by_run: dict[int, WorkflowBindings | None] = {}
    for row in rows:
        run_id = row["run_id"]
        if run_id not in by_run:
            snapshot = store.run_manifest(run_id)
            by_run[run_id] = (WorkflowBindings.model_validate(snapshot["grid"]["bindings"])
                              if snapshot else None)
        row["render_context"] = comparison_context(row["prompt_json"], by_run[run_id])


def _review_prompt(project: ProjectConfig, image: Any) -> str | None:
    scenario = project.scenarios.get(image["scenario"])
    if scenario is None:
        return None
    subject = project.subjects.get(image["subject"])
    trigger = subject.trigger if subject else ""
    return scenario.strip_trigger(trigger) if image["condition"] == "no_trigger" else scenario.render(trigger)


# -- gold labels -----------------------------------------------------------
@router.get("/label", response_class=HTMLResponse)
def label_page(request: Request, run: str | None = None) -> HTMLResponse:
    state = _state(request)
    store = Store(state.project.db_path)
    try:
        image = store.next_label_image(_run_id(store, run))
        image = dict(image) if image else None
        snapshot = store.run_manifest(image["run_id"]) if image else None
        project = run_project(state.project, snapshot)
        result = calibration(store)
        labelled = store.label_count()
        runs = [dict(r) for r in store.runs()]
    finally:
        store.close()

    scenario = project.scenarios.get(image["scenario"]) if image else None
    return templates.TemplateResponse(
        request,
        "label.html",
        {
            "project": state.project,
            "image": image,
            "scenario": scenario,
            "prompt": _review_prompt(project, image) if image else None,
            "legacy": image is not None and snapshot is None,
            "defects": LABEL_DEFECTS,
            "calibration": result,
            "labelled": labelled,
            "runs": runs,
            "selected": run,
            "min_labels": MIN_LABELS,
            "trust_kappa": TRUST_KAPPA,
            "reject_kappa": REJECT_KAPPA,
        },
    )


@router.post("/label")
async def label_save(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    run = str(form.get("run", "")).strip() or None
    try:
        image_id = int(str(form.get("image_id", "")))
    except ValueError:
        return _back("/label", run, err="image_id fehlt")

    labels: dict[str, bool] = {}
    for key, value in form.items():
        if key.startswith("attr:") and value in ("yes", "no"):
            labels[key.removeprefix("attr:")] = value == "yes"
    # the defect list is a checklist: what is not ticked was looked at and absent
    for key in LABEL_DEFECTS:
        labels[DEFECT_PREFIX + key] = form.get(f"defect:{key}") == "on"

    store = Store(state.project.db_path)
    try:
        if store.conn.execute("SELECT 1 FROM images WHERE id = ?", (image_id,)).fetchone() is None:
            return _back("/label", run, err="Bild nicht gefunden")
        store.set_labels(image_id, labels)
    finally:
        store.close()
    return _back("/label", run)


# -- blind A/B --------------------------------------------------------------
@router.get("/duel", response_class=HTMLResponse)
def duel_page(request: Request, run: str | None = None) -> HTMLResponse:
    state = _state(request)
    store = Store(state.project.db_path)
    try:
        run_id = _run_id(store, run)
        rows = [dict(r) for r in store.images_for_run(run_id)]
        _render_contexts(store, rows)
        votes = _votes(store, run_id)
        samples = gate_by_calibration(samples_from_store(store, run_id), calibration(store))
        results = analyse_all(samples, bootstrap=800)
        runs = [dict(r) for r in store.runs()]
        # Without scores every operating point takes part.
        finalists = {
            operating_point(r) for _, group in groupby(results, key=cohort)
            for r in list(group)[:FINALISTS]
        } or None
        pair = pick_pair(rows, [vote for group in votes.values() for vote in group], finalists)
        project = run_project(state.project, store.run_manifest(pair[0]["run_id"])) if pair else state.project
    finally:
        store.close()
    return templates.TemplateResponse(
        request,
        "duel.html",
        {
            "project": state.project,
            "pair": pair,
            "prompt": _review_prompt(project, pair[0]) if pair else None,
            "standings": [(group, standings(items)) for group, items in sorted(votes.items())],
            "votes": sum(map(len, votes.values())),
            "finalists": sorted(finalists or ()),
            "runs": runs,
            "selected": run,
        },
    )


@router.get("/duel/disagreements", response_class=HTMLResponse)
def duel_disagreements(request: Request, run: str | None = None) -> HTMLResponse:
    project = _state(request).project
    with Store(project.db_path) as store:
        run_id = _run_id(store, run)
        votes = [vote for vote in store.comparisons(run_id) if vote["winner"] in ("left", "right")]
        ids = {vote[side] for vote in votes for side in ("left_id", "right_id")}
        samples = gate_by_calibration(samples_from_store(store, run_id), calibration(store)) if ids else []
        images = {sample.image_id: sample for sample in samples if sample.image_id in ids}
    conflicts = []
    seen = set()
    for vote in reversed(votes):
        left, right = images.get(vote["left_id"]), images.get(vote["right_id"])
        if left is None or right is None or left.render_context != right.render_context:
            continue
        picked, other = (left, right) if vote["winner"] == "left" else (right, left)
        signature = picked.score_provenance.get("adherence")
        key = (picked.image_id, other.image_id)
        if (key in seen or not signature or signature != other.score_provenance.get("adherence")
                or picked.vlm_status != "complete" or other.vlm_status != "complete"
                or picked.adherence is None or other.adherence is None
                or round(picked.adherence * 100, 1) >= round(other.adherence * 100, 1)):
            continue
        seen.add(key)
        conflicts.append((picked, other))
    return templates.TemplateResponse(request, "disagreements.html", {
        "project": project, "conflicts": conflicts, "selected": run,
    })


@router.post("/duel")
async def duel_vote(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    run = str(form.get("run", "")).strip() or None
    winner = str(form.get("winner", ""))
    try:
        left_id = int(str(form.get("left_id", "")))
        right_id = int(str(form.get("right_id", "")))
    except ValueError:
        return _back("/duel", run, err="Bild-IDs fehlen")
    if any(not 0 < value <= 2**63 - 1 for value in (left_id, right_id)):
        return _back("/duel", run, err="Ungültige Bild-ID")
    if winner not in ("left", "right", "tie"):
        return _back("/duel", run, err="ungültige Stimme")

    store = Store(state.project.db_path)
    try:
        try:
            run_id = _run_id(store, run)
        except HTTPException as exc:
            return _back("/duel", run, err=str(exc.detail))
        rows = [dict(r) for r in store.images_for_run(run_id, image_ids=(left_id, right_id))]
        if len(rows) != 2:
            return _back("/duel", run, err="Bild nicht gefunden")
        _render_contexts(store, rows)
        left, right = rows
        if (render_cell(left) != render_cell(right) or row_op(left) == row_op(right)
                or left["path"] == right["path"]):
            return _back("/duel", run, err="Die Bilder sind nicht vergleichbar.")
        store.add_comparison(left_id, right_id, winner)
    finally:
        store.close()
    return _back("/duel", run)
