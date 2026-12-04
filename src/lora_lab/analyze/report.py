"""Build samples from the database and format a ranking."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from functools import cache
from itertools import groupby

from ..config import ProjectConfig, WorkflowBindings
from ..db import Store
from ..experiment import comparison_context
from ..scorers.defects import pairwise_diversity
from .agreement import calibration as judge_calibration
from .agreement import judge_key
from .stats import (
    AXES,
    LoraResult,
    Sample,
    analyse_all,
    cohort,
    image_utility,
    is_fail,
    is_pass,
    mean,
    operating_point,
    paired_difference,
    pareto_front,
    rank_stability,
    ranking_weights,
)

HEADER = (
    f"{'#':>2}  {'LoRA':<28} {'subj':<12} {'ep':>4} {'s':>4} {'n':>5} "
    f"{'mean':>6} {'lcb':>6} {'rob':>6} {'stab':>6} {'pass':>6} {'fail':>6} {'scen':>4}"
)


def _row_meta(row, column: str) -> dict:
    if column not in row.keys() or not row[column]:
        return {}
    try:
        data = json.loads(row[column])
        return data if isinstance(data, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _format_adherence_details(
    passed: tuple[str, ...], failed: tuple[str, ...], missing: tuple[str, ...]
) -> str:
    parts = []
    if passed:
        parts.append("✓ " + ", ".join(passed))
    if failed:
        parts.append("✗ " + ", ".join(failed))
    if missing:
        parts.append("? " + ", ".join(missing))
    return " · ".join(parts)


def samples_from_store(
    store: Store, run_id: int | None = None, *, project: ProjectConfig | None = None,
    image_ids: list[int] | None = None,
) -> list[Sample]:
    @cache
    def context(run_id: int) -> tuple[WorkflowBindings | None, set[str]]:
        snapshot = store.run_manifest(run_id)
        if snapshot:
            return (WorkflowBindings.model_validate(snapshot["grid"]["bindings"]),
                    {key for key, scenario in snapshot["scenarios"].items() if scenario["attributes"]})
        return None, {key for key, scenario in project.scenarios.items() if scenario.attributes} if project else set()

    samples = []
    for row in store.scored_images(run_id, completed_only=project is not None, image_ids=image_ids):
        critical = row["critical"]
        id_meta = _row_meta(row, "identity_meta")
        adh_meta = _row_meta(row, "adherence_meta")
        crit_meta = _row_meta(row, "critical_meta")
        raw_emb = id_meta.get("embedding")
        embedding = (
            tuple(float(x) for x in raw_emb)
            if isinstance(raw_emb, list) and raw_emb
            else None
        )
        raw_leak = id_meta.get("leakage")
        def_meta = _row_meta(row, "defects_meta")
        raw_def = row["defects"] if row["defects"] is not None else crit_meta.get("defect_index")
        bindings, scenarios_with_questions = context(row["run_id"])
        vlm_status = "pending"
        if project is not None and row["scenario"] not in scenarios_with_questions:
            vlm_status = "no_questions"
        else:
            vlm_scores = [meta for axis, meta in (("adherence", adh_meta), ("defects", def_meta))
                          if row[axis] is not None and meta.get("judge") == "vlm"]
            if len(vlm_scores) == 2 and all(meta.get("missing") == [] and not meta.get("retryable")
                                            for meta in vlm_scores):
                vlm_status = "complete"
            elif vlm_scores:
                vlm_status = "partial"
        samples.append(
            Sample(
                lora_id=str(row["lora_id"]) or f"{row['subject']}:base",
                subject=str(row["subject"]),
                scenario=str(row["scenario"]),
                seed=int(row["seed"]),
                identity=row["identity"],
                adherence=row["adherence"],
                quality=row["quality"],
                critical=bool(critical) if critical is not None else False,
                epoch=int(row["epoch"]),
                strength=float(row["strength"]),
                image_id=int(row["id"]) if "id" in row.keys() and row["id"] is not None else None,
                path=str(row["path"]) if "path" in row.keys() and row["path"] else "",
                adherence_passed=tuple(str(x) for x in (adh_meta.get("passed") or ())),
                adherence_failed=tuple(str(x) for x in (adh_meta.get("failed") or ())),
                adherence_missing=tuple(str(x) for x in (adh_meta.get("missing") or ())),
                leakage=float(raw_leak) if raw_leak is not None else None,
                embedding=embedding,
                defect_index=float(raw_def) if raw_def is not None else None,
                defects=tuple(str(x) for x in (def_meta.get("detected") or ())),
                profile=str(row["profile"]),
                condition=str(row["condition"]),
                render_context=comparison_context(row["prompt_json"], bindings),
                run_id=row["run_id"], vlm_status=vlm_status,
                score_provenance={axis: meta["provenance"] for axis, meta in (
                    ("identity", id_meta), ("adherence", adh_meta), ("defects", def_meta),
                    ("critical", crit_meta), ("quality", _row_meta(row, "quality_meta")),
                ) if "provenance" in meta},
            )
        )
    return samples


def gate_by_calibration(samples: list[Sample], calibration: dict[str, dict]) -> list[Sample]:
    """Drop the judge axes whose agreement with the gold set is at chance level."""

    def rejected(sample: Sample, kind: str) -> bool:
        info = calibration.get(kind, {})
        if "by_judge" in info:
            info = info["by_judge"].get(judge_key(sample.score_provenance.get(kind, {})), {})
        return info.get("status") == "rejected"

    out = []
    for sample in samples:
        changes: dict = {}
        if rejected(sample, "adherence"):
            changes["adherence"] = None
        if rejected(sample, "defects"):
            changes.update(defects=(), defect_index=None)
        if changes and sample.vlm_status == "complete":
            changes["vlm_status"] = "rejected"
        out.append(replace(sample, **changes) if changes else sample)
    return out


def vlm_ready_cohorts(samples: list[Sample], weights: dict[str, float] | None = None) -> set[tuple]:
    """All candidates in a cohort must have finished VLM checks and comparable prompt scores."""
    blocked = {cohort(sample) for sample in samples if sample.vlm_status != "complete"}
    return {group for group, axes in ranking_weights(samples, weights).items()
            if "adherence" in axes and group not in blocked}


def paired_report(
    samples_a: list[Sample],
    samples_b: list[Sample],
    op_a: str,
    op_b: str,
    *,
    bootstrap: int = 2000,
) -> dict | None:
    """Paired difference; short selectors remain valid if unambiguous in their run."""

    def pick(samples: list[Sample], op: str) -> list[Sample]:
        exact = [s for s in samples if operating_point(s) == op]
        if exact:
            return exact
        short = [s for s in samples if operating_point(s).rsplit('@', 1)[0] == op]
        return short if len({operating_point(s) for s in short}) == 1 else []

    result = paired_difference(pick(samples_a, op_a), pick(samples_b, op_b), n=bootstrap)
    if result is not None:
        result.update(a=op_a, b=op_b)
    return result


def scenario_breakdown(images: dict[tuple[str, str], list[dict]]) -> list[dict]:
    return [
        {"op": op, "lora_id": items[0]["lora_id"], "epoch": items[0]["epoch"],
         "strength": items[0]["strength"], "scenario": scenario, "cohort": items[0]["cohort"],
         "mean": mean(item["utility"] for item in items), "n": len(items)}
        for (op, scenario), items in sorted(images.items())
    ]


def _shade(value: float) -> str:
    value = max(0.0, min(1.0, value))
    return f"hsl({int(value * 120)}, 42%, {22 + value * 14:.0f}%)"


def _series(rows: list[dict], field: str) -> dict[str, list[dict]]:
    acc: dict[str, dict[float, list[float]]] = {}
    for row in rows:
        label = f"{row['lora_id']} · {' / '.join(row['cohort'])}"
        acc.setdefault(label, {}).setdefault(row[field], []).append(row["mean"])
    out: dict[str, list[dict]] = {}
    for lora_id, buckets in acc.items():
        out[lora_id] = [
            {field: key, "mean": mean(values), "n": len(values)}
            for key, values in sorted(buckets.items())
        ]
    return out


def format_results(results: list[LoraResult]) -> str:
    lines = []
    for group, rows in groupby(results, key=cohort):
        lines.extend([" / ".join(group), HEADER, "-" * len(HEADER)])
        lines.extend(_format_rows(rows))
    return "\n".join(lines)


def _format_rows(results) -> list[str]:
    lines = []
    for index, result in enumerate(results, start=1):
        stability = f"{result.stability:.2f}" if result.stability is not None else "  - "
        lines.append(
            f"{index:>2}  {result.lora_id[:28]:<28} {result.subject[:12]:<12} "
            f"{result.epoch:>4} {result.strength:>4g} {result.n:>5} "
            f"{result.mean:>6.3f} {result.lcb:>6.3f} {result.robustness:>6.3f} "
            f"{stability:>6} {result.yield_rate:>5.0%} {result.fail_rate:>5.0%} "
            f"{result.scenarios:>4}  {operating_point(result)}"
        )
    return lines


def build_report(
    store: Store,
    *,
    run_id: int | None = None,
    bootstrap: int = 2000,
    weights: dict[str, float] | None = None,
    stability_draws: int = 500,
    project: ProjectConfig | None = None,
) -> dict:
    calibration = judge_calibration(store)
    samples = gate_by_calibration(samples_from_store(store, run_id, project=project), calibration)
    blocked_groups = set()
    if project is not None:
        ready = vlm_ready_cohorts(samples, weights)
        blocked_groups = {cohort(sample) for sample in samples} - ready
    ranked_samples = [sample for sample in samples if cohort(sample) not in blocked_groups]
    results = analyse_all(ranked_samples, weights=weights, bootstrap=bootstrap)
    common_weights = ranking_weights(ranked_samples, weights)
    totals = Counter(operating_point(s) for s in samples)
    sums = {key: dict.fromkeys(AXES, 0.0) for key in totals}
    seen = {key: dict.fromkeys(AXES, 0) for key in totals}

    images_by_op: dict[str, list[dict]] = {}
    images_by_cell: dict[tuple[str, str], list[dict]] = {}
    compare_slots: dict[tuple, dict[str, dict]] = {}
    embeddings_by_op: dict[str, list[list[float]]] = {}
    leakages_by_op: dict[str, list[float]] = {}
    defects_by_op: dict[str, list[bool]] = {}
    unscored: list[dict] = []

    for sample in samples:
        key = operating_point(sample)
        utility = image_utility(sample, common_weights.get(cohort(sample), {}))
        adh_summary = _format_adherence_details(
            sample.adherence_passed, sample.adherence_failed, sample.adherence_missing
        )
        item = {
            "id": sample.image_id,
            "path": sample.path,
            "op": key,
            "lora_id": sample.lora_id,
            "subject": sample.subject,
            "cohort": cohort(sample),
            "score_provenance": sample.score_provenance,
            "epoch": sample.epoch,
            "strength": sample.strength,
            "scenario": sample.scenario,
            "seed": sample.seed,
            "identity": sample.identity,
            "adherence": sample.adherence,
            "adherence_passed": list(sample.adherence_passed),
            "adherence_failed": list(sample.adherence_failed),
            "adherence_missing": list(sample.adherence_missing),
            "adherence_details": adh_summary,
            "vlm_status": sample.vlm_status,
            "quality": sample.quality,
            "critical": sample.critical,
            "leakage": sample.leakage,
            "defect_index": sample.defect_index,
            "defects": list(sample.defects),
            "utility": utility,
            "passed": is_pass(sample) if utility is not None else False,
            "failed": is_fail(sample) if utility is not None else False,
        }
        if sample.embedding is not None:
            embeddings_by_op.setdefault(key, []).append(list(sample.embedding))
        if sample.leakage is not None:
            leakages_by_op.setdefault(key, []).append(sample.leakage)
        if sample.defect_index is not None:
            defects_by_op.setdefault(key, []).append(bool(sample.defects))
        for axis in AXES:
            value = getattr(sample, axis)
            if value is not None:
                sums[key][axis] += value
                seen[key][axis] += 1
        if sample.path:
            cell = (*cohort(sample), sample.scenario, sample.seed, sample.render_context or "")
            compare_slots.setdefault(cell, {})[key] = item
        if utility is None:
            if sample.path:
                unscored.append(item)
            continue
        images_by_cell.setdefault((key, sample.scenario), []).append(item)
        if sample.path:
            images_by_op.setdefault(key, []).append(item)

    for items in images_by_op.values():
        items.sort(key=lambda x: -(x["utility"] or 0.0))
    for items in images_by_cell.values():
        items.sort(key=lambda x: x["seed"])

    components = {
        name: {
            axis: (sums[name][axis] / seen[name][axis] if seen[name][axis] else None)
            for axis in AXES
        }
        for name in sums
    }

    breakdown = scenario_breakdown(images_by_cell)
    scenarios = sorted({row["scenario"] for row in breakdown} | {s.scenario for s in samples})
    seeds = sorted({s.seed for s in samples})
    matrix: dict[str, dict[str, dict]] = {}
    for row in breakdown:
        cell_images = images_by_cell.get((row["op"], row["scenario"]), [])
        matrix.setdefault(row["op"], {})[row["scenario"]] = {
            "mean": row["mean"],
            "n": row["n"],
            "shade": _shade(row["mean"]),
            "images": cell_images,
        }

    op_order = list(dict.fromkeys([*(operating_point(r) for r in results), *sorted(totals)]))
    ranks: dict = {}
    pareto_ops = []
    ranks_in_group = {}
    for group, rows in groupby(results, key=cohort):
        points = {operating_point(r): (r.mean, r.robustness) for r in rows}
        group_weights = common_weights[group]
        ranks.update(rank_stability(
            {op: {axis: components[op][axis] for axis in group_weights} for op in points},
            weights=group_weights, draws=stability_draws,
        ))
        pareto_ops.extend(pareto_front(points))
        ranks_in_group.update({op: rank for rank, op in enumerate(points, 1)})
    top_rank = {
        name: sum(p for rank, p in values.items() if rank <= 1.5)
        for name, values in ranks.items()
    }
    pareto_set = set(pareto_ops)
    return {
        "samples": sum(r.n for r in results),
        "total_images": len(samples),
        "vlm": dict(Counter(sample.vlm_status for sample in samples)),
        "blocked_groups": sorted(blocked_groups),
        "legacy_images": sum(s.render_context is None for s in samples),
        "legacy_scores": sum(
            any(getattr(s, axis) is not None and axis not in s.score_provenance for axis in AXES)
            for s in samples
        ),
        "axis_coverage": {op: {"axes": seen[op], "images_total": total}
                          for op, total in totals.items()},
        "unscored": unscored,
        "operating_points": op_order,
        "pareto_front": pareto_ops,
        "scenario_names": scenarios,
        "seeds": seeds,
        "matrix": matrix,
        "breakdown": breakdown,
        "strength_series": _series(breakdown, "strength"),
        "epoch_series": _series(breakdown, "epoch"),
        "compare": [
            {
                "cohort": (subject, profile, condition),
                "scenario": scenario,
                "seed": seed,
                "context": render_context,
                "by_op": slots,
            }
            for (subject, profile, condition, scenario, seed, render_context), slots in sorted(compare_slots.items())
        ],
        "results": [
            {
                "op": operating_point(r),
                "lora_id": r.lora_id,
                "subject": r.subject,
                "profile": r.profile,
                "condition": r.condition,
                "rank": ranks_in_group[operating_point(r)],
                "ranking_axes": list(common_weights[cohort(r)]),
                "axis_coverage": seen[operating_point(r)],
                "images_total": totals[operating_point(r)],
                "epoch": r.epoch,
                "strength": r.strength,
                "n": r.n,
                "mean": r.mean,
                "lcb": r.lcb,
                "ucb": r.ucb,
                "robustness": r.robustness,
                "stability": r.stability,
                "yield_rate": r.yield_rate,
                "fail_rate": r.fail_rate,
                "scenarios": r.scenarios,
                "per_scenario": r.per_scenario,
                "pareto": operating_point(r) in pareto_set,
                "diversity": pairwise_diversity(embeddings_by_op.get(operating_point(r), [])),
                "max_leakage": (
                    max(leakages_by_op[operating_point(r)])
                    if leakages_by_op.get(operating_point(r))
                    else None
                ),
                "defect_rate": (
                    mean(1.0 if d else 0.0 for d in defects_by_op[operating_point(r)])
                    if defects_by_op.get(operating_point(r))
                    else None
                ),
                "axes": components.get(operating_point(r), {}),
                "images": images_by_op.get(operating_point(r), []),
            }
            for r in results
        ],
        "rank_stability": ranks,
        "top_rank": top_rank,
        "calibration": calibration,
    }


def report_json(payload: dict) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)
