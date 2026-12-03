"""Job runner: build prompts, talk to ComfyUI, persist results."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from .comfy.client import ComfyClient, ComfyError, ComfyRenderFailed, ComfyUnavailable
from .comfy.workflow import (
    bypass_lora,
    drop_nodes,
    prompt_hash,
    render_prompt,
    required_nodes,
    validate_prompt,
)
from .config import ProjectConfig
from .db import Store
from .experiment import fingerprint
from .grid import Job


@dataclass
class RunStats:
    total: int = 0
    done: int = 0
    skipped: int = 0
    failed: int = 0


def build_prompt(
    job: Job,
    project: ProjectConfig,
    api: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Render one job into an API prompt plus its content hash."""

    scenario = project.scenarios[job.scenario]
    subject = project.subjects[job.subject]
    bindings = project.grid.bindings
    profile = project.grid.profiles.get(job.profile)

    if job.condition == "no_trigger":
        positive = scenario.strip_trigger(subject.trigger)
    else:
        positive = scenario.render(subject.trigger)

    prompt = render_prompt(
        api,
        bindings=bindings,
        positive=positive,
        negative=project.grid.negative_prompt,
        seed=job.seed,
        filename_prefix=job.prefix(),
        lora_file=job.lora_file or None,
        lora_strength=job.strength,
        width=scenario.width or project.grid.width,
        height=scenario.height or project.grid.height,
        overrides=profile.overrides if profile else None,
    )

    if job.is_baseline:
        prompt = bypass_lora(prompt, bindings.lora_node)

    prompt = drop_nodes(prompt, bindings.drop_nodes)

    required = required_nodes(bindings)
    if job.is_baseline:
        required.discard(str(bindings.lora_node))
    validate_prompt(prompt, required)

    # Keep distinct experiment cells even when two scenarios render identical prompts.
    return prompt, fingerprint((project.comfyui_url.rstrip("/"), prompt_hash(prompt, bindings), asdict(job)))


def run_jobs(
    project: ProjectConfig,
    store: Store,
    jobs: Iterable[Job],
    client: ComfyClient,
    *,
    run_id: int,
    limit: int | None = None,
    retries: int = 2,
    on_progress: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    api: dict[str, Any],
) -> RunStats:
    stats = RunStats()
    images_root = project.data_dir / "images"

    for job in jobs:
        if should_cancel is not None and should_cancel():
            break
        stats.total += 1
        prompt, job_hash = build_prompt(job, project, api)

        if store.reuse_completed_job(run_id, job_hash, job, prompt):
            stats.skipped += 1
            _progress(on_progress, f"skip  {job.label()}")
            continue

        job_id = store.add_job(run_id, job_hash, job, prompt)
        store.commit()
        prompt_id = store.job_prompt_id(job_id)
        try:
            if prompt_id and not client.knows_prompt(prompt_id):
                prompt_id = None  # ComfyUI no longer has it queued or in history
            for attempt in range(retries + 1):
                if should_cancel is not None and should_cancel():
                    store.set_status(job_id, "pending", prompt_id=prompt_id)
                    store.commit()
                    return stats
                if not prompt_id:
                    prompt_id = client.queue_prompt(prompt)
                # Persist the accepted ID before the first history request.
                store.set_status(job_id, "running", prompt_id=prompt_id)
                store.commit()
                try:
                    entry = client.wait(prompt_id, should_cancel=should_cancel)
                except ComfyRenderFailed:
                    prompt_id = None
                    if attempt == retries:
                        raise
                    store.set_status(job_id, "pending")
                    store.commit()
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if entry is None:
                    client.cancel_pending(prompt_id)
                    store.set_status(job_id, "pending", prompt_id=prompt_id, error="paused")
                    store.commit()
                    return stats
                with store.conn:
                    _save_outputs(project, store, job_id, job, job_hash, entry, images_root, client)
                    store.set_status(job_id, "done", prompt_id=prompt_id)
                stats.done += 1
                _progress(on_progress, f"done  {job.label()}")
                break
        except (ComfyUnavailable, OSError, KeyboardInterrupt) as exc:
            # Keep the accepted ID for retrying the wait or saving outputs after restart.
            store.set_status(job_id, "pending", prompt_id=prompt_id, error=str(exc) or "paused")
            store.commit()
            raise
        except ComfyError as exc:
            store.set_status(job_id, "failed", error=str(exc))
            store.commit()
            stats.failed += 1
            _progress(on_progress, f"FAIL  {job.label()}: {exc}")

        if limit is not None and stats.done + stats.failed >= limit:
            break

    return stats


def _save_outputs(
    project: ProjectConfig,
    store: Store,
    job_id: int,
    job: Job,
    job_hash: str,
    entry: dict[str, Any],
    images_root: Path,
    client: ComfyClient,
) -> None:
    outputs = entry.get("outputs") or {}
    refs: list[dict[str, Any]] = []
    for node_output in outputs.values():
        for image in node_output.get("images") or []:
            refs.append(image)
    if not refs:
        raise ComfyError("ComfyUI returned no images")

    target_dir = (images_root / job.prefix() / job_hash).resolve()
    if not target_dir.is_relative_to(images_root.resolve()):
        raise ComfyError("Invalid image directory for job")
    target_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for idx, ref in enumerate(refs):
        filename = ref.get("filename") or f"image_{idx}.png"
        subfolder = ref.get("subfolder") or ""
        type_ = ref.get("type") or "output"
        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ComfyError("ComfyUI returned an invalid image filename")
        data = client_view(project, client, filename, subfolder, type_)
        with Image.open(BytesIO(data)) as im:
            width, height = im.size
            im.verify()
        path = target_dir / f"{idx}-{filename}"
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)

        saved.append((idx, filename, subfolder, type_, str(path.relative_to(project.data_dir.resolve())),
                      hashlib.sha256(data).hexdigest(), width, height, len(data)))
    for image in saved:
        store.add_image(job_id, *image)


def client_view(
    project: ProjectConfig,
    client: ComfyClient,
    filename: str,
    subfolder: str,
    type_: str,
) -> bytes:
    """Download a produced image.

    Uses the shared output volume when it is configured (fast, no HTTP), and
    falls back to ComfyUI's ``/view`` endpoint otherwise.
    """

    if project.comfy_output_dir:
        root = project.comfy_output_dir.resolve()
        candidate = (root / subfolder / filename).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate.read_bytes()

    return client.view(filename, subfolder, type_)


def _progress(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)
