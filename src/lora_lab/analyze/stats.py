"""Aggregation and ranking statistics.

Everything here is pure Python so it can be tested without models or a GPU.

The important choices:

* a per-image **utility** is a weighted mean over the axes that exist; missing
  axes are excluded and the weights renormalised, never treated as zero
* a LoRA is scored **per scenario first**, then averaged over scenarios with
  equal weight, so a heavily sampled scenario cannot dominate
* the ranking uses a **cluster bootstrap lower bound**, resampling scenarios
  and, inside them, seeds
* **robustness** is the 20th percentile of scenario scores, which penalises a
  LoRA that only works in one setting
* **rank stability** perturbs the axis weights and reports how often a LoRA
  keeps its rank; a 0.03-point win over a flat distribution is not a win
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from ..scorers.defects import CATALOG, has_critical

AXES = ("identity", "adherence", "quality")

DEFAULT_WEIGHTS = {"identity": 0.45, "adherence": 0.35, "quality": 0.20}

DEFAULT_THRESHOLDS = {
    "pass_identity": 0.60,
    "pass_adherence": 0.80,
    "pass_quality": 0.30,
    "fail_identity": 0.20,
}


@dataclass(frozen=True)
class Sample:
    lora_id: str
    subject: str
    scenario: str
    seed: int
    identity: float | None = None
    adherence: float | None = None
    quality: float | None = None
    critical: bool = False
    epoch: int = 0
    strength: float = 0.0
    image_id: int | None = None
    path: str = ""
    adherence_passed: tuple[str, ...] = ()
    adherence_failed: tuple[str, ...] = ()
    adherence_missing: tuple[str, ...] = ()
    leakage: float | None = None
    embedding: tuple[float, ...] | None = None
    defect_index: float | None = None
    defects: tuple[str, ...] = ()
    profile: str = "fast"
    condition: str = "lora"
    render_context: str | None = None
    score_provenance: dict[str, dict] = field(default_factory=dict)
    run_id: int = 0
    vlm_status: str = "pending"


@dataclass
class LoraResult:
    lora_id: str
    subject: str
    epoch: int
    strength: float
    n: int
    mean: float
    lcb: float
    ucb: float
    robustness: float
    stability: float | None
    yield_rate: float
    fail_rate: float
    scenarios: int
    per_scenario: dict[str, float] = field(default_factory=dict)
    profile: str = "fast"
    condition: str = "lora"


def cohort(sample: Sample | LoraResult) -> tuple[str, str, str]:
    return sample.subject, sample.profile, sample.condition


def op_of(lora_id: str, subject: str, epoch: int, strength: float, profile: str, condition: str) -> str:
    return f"{lora_id or f'{subject}:base'}@ep{epoch}@s{float(strength):g}@{subject}/{profile}/{condition}"


def operating_point(sample: Sample | LoraResult) -> str:
    return op_of(sample.lora_id, sample.subject, sample.epoch, sample.strength,
                 sample.profile, sample.condition)


def ranking_weights(
    samples: Iterable[Sample], weights: dict[str, float] | None = None
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Use one axis set for every scored image in an experiment cohort."""
    base = DEFAULT_WEIGHTS if weights is None else weights
    common: dict[tuple[str, str, str], dict[str, float]] = {}
    provenance: dict[tuple, dict | None] = {}
    for sample in samples:
        available = {axis: weight for axis, weight in base.items()
                     if weight > 0 and getattr(sample, axis) is not None}
        if available:
            key = cohort(sample)
            axes = common[key] = {axis: weight for axis, weight in common.get(key, base).items()
                                  if axis in available}
            for axis in list(axes):
                signature = sample.score_provenance.get(axis)
                comparison_key = (*key, axis, sample.scenario if axis == "adherence" else None)
                if provenance.setdefault(comparison_key, signature) != signature:
                    del axes[axis]
    return common


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return math.fsum(items) / len(items) if items else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[int(position)]
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def weighted(values: dict[str, float], weights: dict[str, float]) -> float | None:
    total = 0.0
    weight_sum = 0.0
    for axis, weight in weights.items():
        value = values.get(axis)
        if value is None:
            continue
        total += weight * value
        weight_sum += weight
    if weight_sum == 0:
        return None
    return total / weight_sum


def image_utility(sample: Sample, weights: dict[str, float] | None = None) -> float | None:
    return weighted(
        {"identity": sample.identity, "adherence": sample.adherence, "quality": sample.quality},
        DEFAULT_WEIGHTS if weights is None else weights,
    )


def is_critical(sample: Sample) -> bool:
    return sample.critical or has_critical(dict.fromkeys(sample.defects, 3))


def is_pass(sample: Sample, thresholds: dict[str, float] | None = None) -> bool:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if is_critical(sample):
        return False
    # severity 1 (blur, expression) is tolerable, anything visible is not
    if any(CATALOG.get(key, 0) >= 2 for key in sample.defects):
        return False
    judged = False
    if sample.identity is not None:
        judged = True
        if sample.identity < thresholds["pass_identity"]:
            return False
    if sample.adherence is not None:
        judged = True
        if sample.adherence < thresholds["pass_adherence"]:
            return False
    if sample.quality is not None:
        judged = True
        if sample.quality < thresholds["pass_quality"]:
            return False
    return judged


def is_fail(sample: Sample, thresholds: dict[str, float] | None = None) -> bool:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if is_critical(sample):
        return True
    return sample.identity is not None and sample.identity < thresholds["fail_identity"]


def cells(
    samples: Iterable[Sample], weights: dict[str, float] | None = None
) -> dict[tuple[str, int], list[float]]:
    out: dict[tuple[str, int], list[float]] = {}
    for sample in samples:
        utility = image_utility(sample, weights)
        if utility is None:
            continue
        out.setdefault((sample.scenario, sample.seed), []).append(utility)
    return out


def scenario_scores(
    samples: Iterable[Sample], weights: dict[str, float] | None = None
) -> dict[str, float]:
    per: dict[str, list[float]] = {}
    for (scenario, _seed), values in cells(samples, weights).items():
        per.setdefault(scenario, []).append(mean(values))
    return {scenario: mean(values) for scenario, values in per.items()}


def stability(samples: Iterable[Sample], weights: dict[str, float] | None = None) -> float | None:
    """Seed-to-seed consistency, averaged over scenarios.

    The spread is taken across seed means inside a scenario: a LoRA that only
    works on two of four seeds is unstable even if its average looks fine.
    """

    per_scenario: dict[str, list[float]] = {}
    for (scenario, _seed), values in cells(samples, weights).items():
        per_scenario.setdefault(scenario, []).append(mean(values))

    spreads = []
    for values in per_scenario.values():
        if len(values) < 2:
            continue
        avg = mean(values)
        variance = math.fsum((v - avg) ** 2 for v in values) / (len(values) - 1)
        spreads.append(math.sqrt(variance))
    if not spreads:
        return None
    return max(0.0, 1.0 - mean(min(sd / 0.5, 1.0) for sd in spreads))


def cluster_bootstrap_interval(
    samples: list[Sample],
    *,
    weights: dict[str, float] | None = None,
    n: int = 2000,
    seed: int = 7,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Two-level bootstrap: scenarios first, then seeds inside each scenario."""

    cell_map = cells(samples, weights)
    if not cell_map:
        return (0.0, 0.0)

    by_scenario: dict[str, list[list[float]]] = {}
    for (scenario, _seed), values in cell_map.items():
        by_scenario.setdefault(scenario, []).append(values)
    return _two_level_bootstrap(by_scenario, n=n, seed=seed, alpha=alpha)


def _two_level_bootstrap(
    by_scenario: dict[str, list[list[float]]], *, n: int, seed: int, alpha: float
) -> tuple[float, float]:
    scenario_names = sorted(by_scenario)
    seed_means = {name: [mean(values) for values in group]
                  for name, group in by_scenario.items()}
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n):
        chosen = [rng.choice(scenario_names) for _ in scenario_names]
        per_draw = []
        for name in chosen:
            group = seed_means[name]
            per_draw.append(mean(rng.choices(group, k=len(group))))
        draws.append(mean(per_draw))

    return (percentile(draws, alpha / 2), percentile(draws, 1 - alpha / 2))


def paired_difference(
    a: list[Sample],
    b: list[Sample],
    *,
    weights: dict[str, float] | None = None,
    n: int = 2000,
    seed: int = 7,
    alpha: float = 0.05,
) -> dict | None:
    """A minus B over the (scenario, seed) cells both have rendered.

    The grid uses the same seeds for every LoRA, so cell-wise differences
    cancel the seed and scenario difficulty that dominates unpaired means.
    The interval comes from the same two-level bootstrap as the ranking.
    """

    base = DEFAULT_WEIGHTS if weights is None else weights

    def cell_means(samples: list[Sample]) -> dict[tuple, dict[str, tuple[float, dict | None]]]:
        out: dict[tuple, dict[str, list[tuple[float, dict | None]]]] = {}
        for sample in samples:
            cell = out.setdefault((*cohort(sample), sample.render_context, sample.scenario, sample.seed), {})
            for axis, weight in base.items():
                value = getattr(sample, axis)
                if weight > 0 and value is not None:
                    cell.setdefault(axis, []).append((value, sample.score_provenance.get(axis)))
        return {key: {axis: (mean(v for v, _ in values), values[0][1])
                      for axis, values in cell.items()
                      if all(provenance == values[0][1] for _, provenance in values)}
                for key, cell in out.items()}

    left, right = cell_means(a), cell_means(b)
    by_scenario: dict[str, list[list[float]]] = {}
    axis_pairs = dict.fromkeys(base, 0)
    diffs = []
    for key in sorted(left.keys() & right.keys(), key=str):
        shared = {axis: base[axis] for axis in left[key]
                  if axis in right[key] and left[key][axis][1] == right[key][axis][1]}
        if not shared:
            continue
        diff = weighted({axis: left[key][axis][0] for axis in shared}, shared) - weighted(
            {axis: right[key][axis][0] for axis in shared}, shared,
        )
        diffs.append(diff)
        by_scenario.setdefault(key[-2], []).append([diff])
        for axis in shared:
            axis_pairs[axis] += 1
    if not diffs:
        return None
    per_scenario = {name: mean(v[0] for v in group) for name, group in by_scenario.items()}
    low, high = _two_level_bootstrap(by_scenario, n=n, seed=seed, alpha=alpha)
    return {
        "pairs": len(diffs),
        "axis_pairs": axis_pairs,
        "scenarios": len(per_scenario),
        "mean_diff": mean(per_scenario.values()),
        "lcb": low,
        "ucb": high,
        "wins": sum(1 for d in diffs if d > 1e-9),
        "losses": sum(1 for d in diffs if d < -1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
        "per_scenario": per_scenario,
        "verdict": ("a" if low > 0 else "b" if high < 0 else "none")
        if len(diffs) > 1 else "none",
    }


def analyse_lora(
    samples: list[Sample],
    *,
    weights: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
    bootstrap: int = 2000,
    seed: int = 7,
) -> LoraResult | None:
    usable = [s for s in samples if image_utility(s, weights) is not None]
    if not usable:
        return None

    per_scenario = scenario_scores(usable, weights)
    ordered = sorted(per_scenario.values())
    overall = mean(ordered)
    robustness = percentile(ordered, 0.20)
    low, high = cluster_bootstrap_interval(usable, weights=weights, n=bootstrap, seed=seed)

    first = usable[0]
    return LoraResult(
        lora_id=first.lora_id,
        subject=first.subject,
        epoch=first.epoch,
        strength=first.strength,
        n=len(usable),
        mean=overall,
        lcb=low,
        ucb=high,
        robustness=robustness,
        stability=stability(usable, weights),
        yield_rate=mean(1.0 if is_pass(s, thresholds) else 0.0 for s in usable),
        fail_rate=mean(1.0 if is_fail(s, thresholds) else 0.0 for s in usable),
        scenarios=len(per_scenario),
        per_scenario=per_scenario,
        profile=first.profile,
        condition=first.condition,
    )


def analyse_all(
    samples: list[Sample],
    *,
    weights: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
    bootstrap: int = 2000,
    seed: int = 7,
) -> list[LoraResult]:
    common_weights = ranking_weights(samples, weights)
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        key = operating_point(sample)
        grouped.setdefault(key, []).append(sample)

    results = []
    for index, key in enumerate(sorted(grouped)):
        group = grouped[key]
        result = analyse_lora(
            group,
            weights=common_weights.get(cohort(group[0]), {}),
            thresholds=thresholds,
            bootstrap=bootstrap,
            seed=seed + index,
        )
        if result is not None:
            results.append(result)
    results.sort(key=lambda r: (cohort(r), -r.lcb, -r.mean))
    return results


def pareto_front(points: dict[str, tuple[float, float]]) -> list[str]:
    """Non-dominated points, maximising both coordinates."""

    frontier = []
    for name, (x, y) in points.items():
        dominated = any(
            (ox >= x and oy >= y) and (ox > x or oy > y)
            for other, (ox, oy) in points.items()
            if other != name
        )
        if not dominated:
            frontier.append(name)
    return sorted(frontier, key=lambda name: points[name][0], reverse=True)


def rank_stability(
    components: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
    *,
    draws: int = 1000,
    concentration: float = 40.0,
    seed: int = 11,
) -> dict[str, dict[float, float]]:
    """Rank distribution under Dirichlet-perturbed weights."""

    base = dict(weights or DEFAULT_WEIGHTS)
    names = sorted(components)
    if not names:
        return {}

    rng = random.Random(seed)
    counts: dict[str, dict[float, float]] = {name: {} for name in names}

    for _ in range(draws):
        alphas = [max(base.get(axis, 0.0), 1e-9) * concentration for axis in AXES]
        raw = [rng.gammavariate(a, 1.0) for a in alphas]
        total = sum(raw)
        perturbed = {axis: value / total for axis, value in zip(AXES, raw, strict=True)}

        scored = []
        for name in names:
            value = weighted(components[name], perturbed)
            if value is not None:
                scored.append((name, value))
        scored.sort(key=lambda item: -item[1])

        position = 0
        while position < len(scored):
            end = position
            while end + 1 < len(scored) and math.isclose(
                scored[end + 1][1], scored[position][1], rel_tol=1e-12, abs_tol=1e-12
            ):
                end += 1
            rank = (position + end) / 2 + 1
            for index in range(position, end + 1):
                entry = counts[scored[index][0]]
                entry[rank] = entry.get(rank, 0.0) + 1.0
            position = end + 1

    return {
        name: {float(rank): count / draws for rank, count in sorted(ranks.items())}
        for name, ranks in counts.items()
    }
