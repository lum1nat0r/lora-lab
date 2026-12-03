"""Apply scorers to stored images."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..config import ProjectConfig
from ..db import Store
from ..experiment import fingerprint, run_project
from .adherence import AdherenceScorer
from .base import ImageRef, Scorer
from .defects import DefectScorer, FaceCountScorer, HealthScorer
from .identity import (
    ArcFaceEmbedder,
    IdentityScorer,
    build_references,
    build_training_embeddings,
    calibrate_from_references,
)


def build_default_scorers(
    project: ProjectConfig,
    *,
    log: Callable[[str], None] | None = None,
    judge: Any | None = None,
    identity: bool = True,
    target_megapixels: float = 1.0,
) -> tuple[list[Scorer], RuntimeError | None]:
    """Health + adherence + identity stack shared by CLI and web UI.

    Returns the scorers and the error that stopped the identity stack, if any.
    Scoring still works without identity; the caller decides whether to abort
    (CLI does, the web UI just logs it).
    """

    def note(message: str) -> None:
        if log is not None:
            log(message)

    scorers: list[Scorer] = [HealthScorer(target_megapixels=target_megapixels)]
    if judge is not None:
        attributes = {s.id: s.attributes for s in project.scenarios.values()}
        scorers.append(AdherenceScorer(judge, attributes))
        # a second request per image; keeps the axes separately skippable.
        # strip_trigger("{trigger}") drops the placeholder: the token means nothing to a judge
        prompts = {s.id: s.strip_trigger("{trigger}") for s in project.scenarios.values()}
        scorers.append(DefectScorer(judge, prompts))

    if not identity:
        return scorers, None

    try:
        embedder = ArcFaceEmbedder()
    except RuntimeError as exc:
        return scorers, exc

    # objective multi-face detection comes for free with the detector
    scorers.append(FaceCountScorer(embedder))

    directories = {
        subject.id: project.path(subject.ref_dir)
        for subject in project.subjects.values()
        if subject.ref_dir and project.path(subject.ref_dir).is_dir()
    }
    if not directories:
        note(
            "identity skipped: needs a subject with a reference folder;"
            " face counting still runs"
        )
        return scorers, None

    train_dirs = {
        subject.id: project.path(subject.train_dir)
        for subject in project.subjects.values()
        if subject.train_dir and project.path(subject.train_dir).is_dir()
    }
    cache_path = project.data_dir / "ref_embeddings.json"
    note(f"reference embeddings for {len(directories)} subject(s)")
    references = build_references(directories, embedder, cache_path=cache_path)
    training = (
        build_training_embeddings(train_dirs, embedder, cache_path=cache_path)
        if train_dirs
        else {}
    )
    calibration = calibrate_from_references(references)
    note(
        f"calibration slope={calibration.slope:.2f} intercept={calibration.intercept:.2f}"
        f" genuine={calibration.genuine} impostor={calibration.impostor}"
    )
    scorers.append(IdentityScorer(references, calibration, embedder, training=training))
    return scorers, None


def score_run(
    project: ProjectConfig,
    store: Store,
    scorers: Iterable[Scorer],
    *,
    run_id: int | None = None,
    lora_id: str | None = None,
    epoch: int | None = None,
    strength: float | None = None,
    job_ids: Iterable[int] | None = None,
    subject: str | None = None,
    profile: str | None = None,
    condition: str | None = None,
    limit: int | None = None,
    skip_existing: bool = False,
    on_progress: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    workers: int = 1,
) -> dict[str, int]:
    """Score stored images; model work happens in threads, DB writes do not.

    ``workers`` > 1 runs the scorers (VLM requests above all) in a thread pool.
    The ONNX face stack stays serialised by a lock inside ``ArcFaceEmbedder``;
    SQLite writes stay in this thread, so no extra locking is needed.
    """

    rows = store.images_for_run(
        run_id, lora_id=lora_id, epoch=epoch, strength=strength, job_ids=job_ids,
        subject=subject, profile=profile, condition=condition,
    )
    return _score_rows(project, store, list(scorers), rows[:limit], skip_existing=skip_existing,
                       on_progress=on_progress, should_cancel=should_cancel, workers=workers)


def score_selection(
    project: ProjectConfig,
    store: Store,
    rows: list,
    *,
    judge=None,
    identity: bool = True,
    strict_identity: bool = False,
    target_megapixels: float = 1.0,
    log: Callable[[str], None] | None = None,
    skip_existing: bool = False,
    on_progress: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    workers: int = 1,
) -> dict[str, int]:
    """Use each run's frozen review inputs even when selecting across runs."""
    groups: dict[int, list] = {}
    for row in rows:
        groups.setdefault(row["run_id"], []).append(row)
    counts: Counter[str] = Counter(images=0)
    previous_key = None
    scorers: list[Scorer] = []
    for run_id, group in groups.items():
        if should_cancel is not None and should_cancel():
            break
        snapshot = store.run_manifest(run_id)
        context = run_project(project, snapshot)
        key = fingerprint((snapshot["scenarios"], snapshot["subjects"])) if snapshot else "legacy"
        if key != previous_key:
            if snapshot is None and log:
                log("Legacy run: no frozen inputs; scoring with current scenario and subject configuration.")
            scorers, identity_error = build_default_scorers(
                context, judge=judge, identity=identity, target_megapixels=target_megapixels, log=log,
            )
            if identity_error:
                if strict_identity:
                    raise identity_error
                if log:
                    log(f"identity skipped: {identity_error}")
            previous_key = key
        counts.update(_score_rows(
            context, store, scorers, group, skip_existing=skip_existing,
            on_progress=on_progress, should_cancel=should_cancel, workers=workers,
        ))
    return dict(counts)


def _score_rows(
    project: ProjectConfig, store: Store, scorers: list[Scorer], rows: list, *,
    skip_existing: bool, on_progress: Callable[[str], None] | None,
    should_cancel: Callable[[], bool] | None, workers: int,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    seen = 0
    batch = max(workers, 1)

    def active_scorers(image: ImageRef) -> list:
        active = []
        for scorer in scorers:
            inputs = getattr(scorer, "provenance", {})
            inputs = inputs(image) if callable(inputs) else inputs
            provenance = {"algorithm": scorer.version, "inputs": inputs}
            version = f"{scorer.version}:{fingerprint(provenance)}"
            if not (skip_existing and store.has_axes(
                image.id, scorer.name, version, getattr(scorer, "axes", ()),
            )):
                active.append((scorer, version, provenance))
        return active

    def score_image(job) -> list:
        image, active = job
        return [(score, version, provenance) for scorer, version, provenance in active
                for score in scorer.score(image)]

    for start in range(0, len(rows), batch):
        if should_cancel is not None and should_cancel():
            break
        jobs = []
        for row in rows[start : start + batch]:
            image = ImageRef(
                id=int(row["id"]), path=str(project.data_dir / row["path"]),
                subject=str(row["subject"]), lora_id=str(row["lora_id"]), epoch=int(row["epoch"]),
                strength=float(row["strength"]), scenario=str(row["scenario"]),
                seed=int(row["seed"]), condition=str(row["condition"]),
            )
            jobs.append((image, active_scorers(image)))

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(score_image, jobs))
        else:
            results = [score_image(job) for job in jobs]

        for (image, _), scores in zip(jobs, results, strict=True):
            for score, version, provenance in scores:
                store.add_score(image.id, score.scorer, version, score.axis, score.value,
                                {**score.meta, "provenance": provenance})
                counts[score.axis] = counts.get(score.axis, 0) + 1
        store.commit()
        for image, active in jobs:
            seen += 1
            if on_progress:
                status = "scored" if active else "skip (already scored)"
                on_progress(f"{status} {seen}/{len(rows)}  {Path(image.path).relative_to(project.data_dir)}")

    counts["images"] = seen
    return counts
