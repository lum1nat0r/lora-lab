"""Background generation and scoring started from the web UI."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Any

from ..comfy.client import ComfyClient
from ..comfy.workflow import is_ui_format, ui_to_api
from ..config import ProjectConfig
from ..db import Store
from ..experiment import fingerprint, load_api, manifest, run_project
from ..grid import Job, expand, smoke_jobs
from ..runner import RunStats, build_prompt, run_jobs


def frozen_render(project: ProjectConfig, store: Store, name: str) -> tuple[ProjectConfig, dict, int]:
    row = store.run_by_name(name)
    snapshot = store.run_manifest(row["id"]) if row else None
    if snapshot is None:
        raise ValueError(f"Kein gespeicherter Renderplan für '{name}'.")
    if snapshot.get("comfy_backend") != fingerprint(project.comfyui_url.rstrip("/")):
        raise ValueError("Dieser Run gehört zu einer anderen ComfyUI-Adresse.")
    return run_project(project, snapshot), snapshot["workflow"], row["id"]


def remaining_renders(project: ProjectConfig, jobs: list[Job], api: dict, completed: set[str]) -> int:
    return sum(build_prompt(job, project, api)[1] not in completed for job in jobs)


class Cancelled(Exception):
    pass


class RunManager:
    """One background job at a time; the web UI polls :meth:`snapshot`."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.cancel = threading.Event()
        self.kind: str | None = None
        self.queue_id: int | None = None
        self.phase: str | None = None
        self.error: str | None = None
        self.log: deque[str] = deque(maxlen=400)
        self.progress = {"done": 0, "total": 0}
        self.started_at: float | None = None
        self.finished_at: float | None = None

    # -- lifecycle ---------------------------------------------------------
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self, kind: str, target, *args, **kwargs) -> None:
        with self._lock:
            if self.running():
                raise RuntimeError("a run is already in progress")
            self.cancel.clear()
            self.kind = kind
            self.queue_id = None
            self.phase = None
            self.error = None
            self.log.clear()
            self.progress = {"done": 0, "total": 0}
            self.started_at = time.time()
            self.finished_at = None
            self._thread = threading.Thread(
                target=self._wrap,
                args=(target, *args),
                kwargs=kwargs,
                daemon=True,
                name=f"lora-lab-{kind}",
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.cancel.set()
            self._append("stop requested")

    def remove_from_queue(self, store: Store, entry_id: int) -> None:
        with self._lock:
            if self.running():
                raise RuntimeError("Bitte den laufenden Vorgang zuerst pausieren.")
            if not store.remove_queued_run(entry_id):
                raise ValueError("Kein offener Eintrag mit dieser Nummer.")

    def _wrap(self, target, *args, **kwargs) -> None:
        try:
            target(*args, **kwargs)
        except Cancelled:
            self.error = "cancelled"
            self._append("cancelled")
        except Exception as exc:  # surface any failure in the UI
            self.error = str(exc)
            self._append(f"ERROR {exc}")
        finally:
            self.finished_at = time.time()

    def _append(self, message: str) -> None:
        self.log.append(message)

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running(),
            "kind": self.kind,
            "queue_id": self.queue_id,
            "phase": self.phase,
            "error": self.error,
            "progress": dict(self.progress),
            "log": list(self.log)[-120:],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    # -- jobs --------------------------------------------------------------
    def generate(
        self, mode: str = "resume", render_run: str | None = None, *, name: str | None = None,
    ) -> None:
        project = self.state.project
        with Store(project.db_path) as store, ComfyClient(project.comfyui_url) as client:
            if render_run:
                project, api, run_id = frozen_render(project, store, render_run)
            else:
                _, api = load_api(project, client.object_info())
                plan = manifest(project, api)
                name = name or project.grid.name
                plan["grid"]["name"] = name
                run_id = store.open_experiment(name, plan)
            self._render(project, store, client, run_id, api, mode=mode)

    def _render(
        self, project: ProjectConfig, store: Store, client: ComfyClient, run_id: int, api: dict,
        *, mode: str = "resume",
    ) -> RunStats:
        self._check_cancel()
        jobs = expand(project.grid, project.scenario_list(), project.subjects)
        if mode == "smoke":
            jobs = smoke_jobs(jobs)
        self.progress = {"done": 0, "total": len(jobs)}
        remaining = remaining_renders(project, jobs, api, store.completed_render_hashes())
        self._append(f"{remaining}/{len(jobs)} Renderjobs offen · {project.grid.profile}")

        def on_progress(message: str) -> None:
            self._append(message)
            if message.startswith(("done", "skip", "FAIL")):
                self.progress["done"] += 1
            self._check_cancel()

        stats = run_jobs(
            project, store, jobs, client, run_id=run_id, on_progress=on_progress,
            should_cancel=self.cancel.is_set, api=api,
        )
        self._check_cancel()
        self._append(
            f"finished: {stats.done} done · {stats.skipped} skipped · {stats.failed} failed"
        )
        return stats

    def process_queue(self, project: ProjectConfig) -> None:
        # shortcut: one web process owns the runner; add a DB claim before supporting multiple workers.
        with Store(project.db_path) as store:
            while not self.cancel.is_set() and (item := store.next_queued_run()) is not None:
                entry_id = self.queue_id = item["id"]
                self._append(f"Queue #{entry_id}")
                scoring_warning = None
                try:
                    self._queue_phase(store, entry_id, "rendering")
                    run_id = item["run_id"]
                    plan = (json.loads(item["plan"]) if run_id is None
                            else store.run_manifest(run_id))
                    if plan is None:
                        raise ValueError("Gespeicherter Renderplan fehlt.")
                    if plan["comfy_backend"] != fingerprint(project.comfyui_url.rstrip("/")):
                        raise ValueError("Dieser Eintrag gehört zu einer anderen ComfyUI-Adresse.")
                    planned = run_project(project, plan)
                    api = plan["workflow"]
                    with ComfyClient(project.comfyui_url) as client:
                        if run_id is None:
                            if is_ui_format(api):
                                api = ui_to_api(api, client.object_info())
                            # Preserve the run names of entries from the old folder-based queue.
                            name = (f"Queue #{entry_id} · {item['subject']} · {item['folder']}"
                                    if item["folder"] else planned.grid.name)
                            run_id = store.open_experiment(name, manifest(planned, api))
                            store.update_queued_run(entry_id, "rendering", run_id=run_id)
                        stats = self._render(planned, store, client, run_id, api)
                    if stats.failed:
                        raise RuntimeError(f"{stats.failed} Renderjobs fehlgeschlagen. Details im Protokoll.")
                    if item["auto_score"]:
                        self._queue_phase(store, entry_id, "scoring")
                        try:
                            self.score(run_id=run_id, completed_only=True, project=project,
                                       fail_on_judge_error=True)
                        except Cancelled:
                            raise
                        except Exception as exc:
                            scoring_warning = f"Scoring unvollständig: {exc}"
                            self._append(scoring_warning)
                    self._check_cancel()
                except Cancelled:
                    store.update_queued_run(entry_id, "paused")
                    raise
                except Exception as exc:
                    store.update_queued_run(entry_id, "failed", error=str(exc))
                    raise
                store.update_queued_run(entry_id, "done", error=scoring_warning)

    def _queue_phase(self, store: Store, entry_id: int, phase: str) -> None:
        self._check_cancel()
        self.phase = phase
        self.progress = {"done": 0, "total": 0}
        store.update_queued_run(entry_id, phase)

    def score(
        self,
        only_missing: bool = True,
        lora_id: str | None = None,
        epoch: int | None = None,
        strength: float | None = None,
        run_id: int | None = None,
        job_ids: list[int] | None = None,
        *,
        subject: str | None = None,
        profile: str | None = None,
        condition: str | None = None,
        completed_only: bool = False,
        project: ProjectConfig | None = None,
        fail_on_judge_error: bool = False,
    ) -> None:
        from ..scorers.run import score_selection

        if not job_ids and run_id is None and lora_id is None:
            raise ValueError("Bitte abgeschlossene Jobs auswählen.")

        def on_progress(message: str) -> None:
            self._append(message)
            self.progress["done"] += 1

        project = project if project is not None else self.state.project
        store = Store(project.db_path)
        judge = None
        try:
            rows = store.images_for_run(
                run_id, lora_id=lora_id, epoch=epoch, strength=strength, job_ids=job_ids,
                subject=subject, profile=profile, condition=condition, completed_only=completed_only,
            )
            if job_ids is not None and {row["job_id"] for row in rows} != set(job_ids):
                raise ValueError("Mindestens ein Job ist nicht abgeschlossen oder hat keine Bilder.")
            self.progress["total"] = len(rows)
            if not rows:
                self._append("Keine Bilder zum Bewerten gefunden.")
                return
            if job_ids is not None:
                self._append(f"Scoring: {len(rows)} Bilder aus {len(job_ids)} ausgewählten Jobs")
            self._check_cancel()

            vlm_url = project.vlm_url or os.environ.get("VLM_JUDGE_URL")
            vlm_model = project.vlm_model or os.environ.get("VLM_JUDGE_MODEL")
            vlm_api_key = project.vlm_api_key or os.environ.get("VLM_API_KEY") or None
            if vlm_url and vlm_model:
                from ..scorers.vlm import VLMJudge, VLMSettings

                judge = VLMJudge(
                    VLMSettings(base_url=vlm_url, model=vlm_model, api_key=vlm_api_key)
                )
                self._append(f"adherence judge: {vlm_model} at {vlm_url}")
            else:
                self._append("no VLM configured (VLM_JUDGE_URL / VLM_JUDGE_MODEL) — quality only")

            counts = score_selection(
                project, store, rows, judge=judge, log=self._append,
                skip_existing=only_missing,
                on_progress=on_progress,
                should_cancel=self.cancel.is_set,
                workers=4,
            )
            if fail_on_judge_error or counts["images"] < self.progress["total"]:
                self._check_cancel()
            self._append(" · ".join(f"{axis} {value}" for axis, value in sorted(counts.items())))
            if fail_on_judge_error and judge is not None and judge.stats["errors"]:
                raise RuntimeError(f"{judge.stats['errors']} VLM-Anfragen fehlgeschlagen.")
        finally:
            store.close()
            if judge is not None:
                stats = judge.stats
                self._append(
                    f"vlm: {stats['parsed']}/{stats['requests']} parsed · "
                    f"{stats['refused']} refused · {stats['errors']} errors"
                )
                judge.close()
