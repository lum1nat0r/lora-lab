"""Frozen inputs for rendering and later review of an experiment."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .comfy.workflow import is_ui_format, load_workflow, prompt_hash, ui_to_api
from .config import GridConfig, ProjectConfig, Scenario, Subject, WorkflowBindings


def fingerprint(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_api(project: ProjectConfig, object_info: dict | None) -> tuple[dict, dict]:
    path = project.path(project.grid.workflow_for(project.grid.profile))
    raw = load_workflow(path)
    return raw, ui_to_api(raw, object_info) if is_ui_format(raw) else raw


def manifest(project: ProjectConfig, api: dict) -> dict:
    return {
        "version": 1,
        "comfy_backend": fingerprint(project.comfyui_url.rstrip("/")),
        "grid": project.grid.model_dump(mode="json"),
        "subjects": {key: s.model_dump(mode="json") for key, s in project.subjects.items()},
        "scenarios": {s.id: s.model_dump(mode="json") for s in project.scenario_list()},
        "workflow": api,
    }


def comparison_context(prompt: str | None, bindings: WorkflowBindings | None) -> str | None:
    if not prompt or bindings is None:
        return None
    api = json.loads(prompt)
    node = api.get(str(bindings.lora_node))
    if node:
        inputs = node.get("inputs", {})
        inputs.pop(bindings.lora_file_input, None)
        inputs.pop(bindings.lora_strength_input, None)
    return prompt_hash(api, bindings)


def run_project(project: ProjectConfig, snapshot: dict | None) -> ProjectConfig:
    if snapshot is None:  # pre-manifest runs can only use the current scenario definitions
        return project
    return project.model_copy(update={
        "grid": GridConfig.model_validate(snapshot["grid"]),
        "subjects": {key: Subject.model_validate(s) for key, s in snapshot["subjects"].items()},
        "scenarios": {key: Scenario.model_validate(s) for key, s in snapshot["scenarios"].items()},
    })