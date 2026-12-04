"""LoRA curation UI: scan the models mount, pick candidates, assign subjects."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..config import LoraEntry
from ..discover import discover_loras
from .store import (
    ConfigError,
    lora_catalog,
    lora_folder,
    save_all_loras,
    save_grid,
    save_loras,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _state(request: Request):
    return request.app.state.lora


def _flash(url: str, *, ok: str | None = None, err: str | None = None) -> RedirectResponse:
    params = {}
    if ok:
        params["ok"] = ok
    if err:
        params["err"] = err
    return RedirectResponse(url + ("?" + urlencode(params) if params else ""), status_code=303)


@router.get("/loras", response_class=HTMLResponse)
def loras_page(request: Request) -> HTMLResponse:
    state = _state(request)
    project = state.project
    items = lora_catalog(project)
    selected = {lora.file for lora in project.grid.loras}
    subjects = sorted(project.subjects)
    grouped: dict[str, list[dict]] = {}
    by_folder: dict[str, list[dict]] = {}
    for index, item in enumerate(items):
        rel = item["file"].replace("\\", "/")
        parts = [p for p in rel.split("/") if p]
        folder = lora_folder(rel)
        family = parts[0] if len(parts) > 1 else "(root)"
        item["index"] = index
        item["folder"] = folder
        item["family"] = family
        item["filename"] = parts[-1] if parts else rel
        item["selected"] = item["file"] in selected
        grouped.setdefault(str(item.get("subject") or "?"), []).append(item)
        by_folder.setdefault(folder, []).append(item)

    groups = []
    for folder, group_items in sorted(by_folder.items()):
        groups.append(
            {
                "folder": folder,
                "family": group_items[0]["family"],
                "subject": group_items[0].get("subject") or (subjects[0] if subjects else ""),
                "rank": next((it.get("rank") for it in group_items if it.get("rank")), None),
                "selected_count": sum(1 for it in group_items if it["selected"]),
                "entries": group_items,
            }
        )
    families = sorted({g["family"] for g in groups})

    from ..grid import expand

    try:
        jobs = len(expand(project.grid, project.scenario_list(), project.subjects))
    except Exception:
        jobs = 0

    return templates.TemplateResponse(
        request,
        "loras.html",
        {
            "project": project,
            "items": items,
            "grouped": sorted(grouped.items()),
            "groups": groups,
            "families": families,
            "subjects": subjects,
            "selected_count": len(selected),
            "jobs": jobs,
            "scan_path": os.environ.get("LORA_LAB_LORA_ROOT", "/models/loras"),
            "estimate_minutes": round(jobs * 15 / 60),
        },
    )


@router.post("/loras/scan")
async def loras_scan(request: Request) -> RedirectResponse:
    state = _state(request)
    form = await request.form()
    default_root = Path(os.environ.get("LORA_LAB_LORA_ROOT", "/models/loras"))
    path = Path(str(form.get("path", "")).strip() or default_root)
    if not path.is_dir():
        return _flash("/loras", err=f"not a directory: {path}")

    skipped: list[str] = []
    found = discover_loras(
        path,
        subjects=list(state.project.subjects),
        skipped=skipped,
        base_root=default_root,
    )
    if not found:
        return _flash(
            "/loras",
            err=f"no LoRAs matched a subject under {path} — add subjects first",
        )

    # Keep saved assignments and epochs for files still found by the scan.
    project = state.project
    previous = {item["file"]: item for item in lora_catalog(project)}
    for item in found:
        old = previous.get(item["file"], {})
        subject = old.get("subject")
        if isinstance(subject, str) and subject in project.subjects:
            item.update(subject=subject, epoch=old.get("epoch", item["epoch"]))
    save_all_loras(state.root, found)

    message = f"{len(found)} LoRAs found under {path}"
    if skipped:
        message += f", {len(skipped)} skipped (no matching subject)"
    return _flash("/loras", ok=message)


@router.post("/loras/save")
async def loras_save(request: Request) -> RedirectResponse:
    state = _state(request)
    project = state.project
    items = lora_catalog(project)
    # The form sends subject and epoch for every row, plus checked picks and the submit button.
    form = await request.form(max_fields=3 * len(items) + 1, max_files=0)
    picked: list[LoraEntry] = []

    try:
        for index, item in enumerate(items):
            selected = bool(form.get(f"pick_{index}"))
            subject_key, epoch_key = f"subject_{index}", f"epoch_{index}"
            if not selected and subject_key not in form and epoch_key not in form:
                continue
            subject = str(form.get(subject_key, item.get("subject", ""))).strip()
            if subject not in project.subjects:
                raise ConfigError(f"{item.get('id')}: unknown subject")
            epoch_raw = str(form.get(epoch_key, item.get("epoch") or 0)).strip() or "0"
            try:
                epoch = int(epoch_raw)
            except ValueError as exc:
                raise ConfigError(f"{item.get('id')}: epoch is not a number") from exc
            item.update(subject=subject, epoch=epoch)
            if selected:
                picked.append(LoraEntry.model_validate(item))
        save_loras(state.root, picked)
        save_all_loras(state.root, items)

        grid = project.grid.model_copy(update={"loras": [], "loras_file": "config/local/loras.yaml"})
        save_grid(state.root, grid)
        state.reload()
    except (ConfigError, ValueError) as exc:
        return _flash("/loras", err=str(exc))

    target = "/run" if form.get("continue") == "1" else "/loras"
    return _flash(target, ok=f"{len(picked)} LoRAs ausgewählt.")
