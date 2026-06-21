"""Metric aggregation for the eval suite.

A single run produces per-example ValidationResult objects. This module rolls
those up into per-task pass-rate tables, latency percentiles, leak-layer
histograms, and head-to-head diffs across models.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from eval.validators.common import ValidationResult


@dataclass
class ExampleRecord:
    """One scored example. The runner produces a list of these per model."""
    task: str
    prompt_id: int
    response: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    result: ValidationResult


@dataclass
class TaskMetrics:
    """Aggregated metrics for one task on one model."""
    task: str
    model: str
    n: int
    pass_rates: dict[str, float] = field(default_factory=dict)  # metric → rate
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_mean: float = 0.0
    leak_layer_counts: Counter = field(default_factory=Counter)  # for hint task
    failure_examples: list[dict] = field(default_factory=list)  # top-N worst


def aggregate_task(records: list[ExampleRecord], task: str, model: str,
                   *, top_failures: int = 10) -> TaskMetrics:
    task_records = [r for r in records if r.task == task]
    n = len(task_records)
    tm = TaskMetrics(task=task, model=model, n=n)
    if n == 0:
        return tm

    # Per-metric pass rates (only count examples that have that metric).
    metric_counts: dict[str, list[bool]] = defaultdict(list)
    for r in task_records:
        for metric, passed in r.result.checks.items():
            metric_counts[metric].append(passed)
    tm.pass_rates = {
        m: sum(vs) / len(vs) for m, vs in metric_counts.items()
    }

    # Latency
    latencies = [r.latency_ms for r in task_records]
    tm.latency_mean = statistics.mean(latencies)
    tm.latency_p50 = statistics.median(latencies)
    if len(latencies) >= 20:
        tm.latency_p95 = statistics.quantiles(latencies, n=20)[18]
    else:
        tm.latency_p95 = max(latencies)

    # Leak-layer histogram (hints only)
    if task == "hint":
        for r in task_records:
            for layer in r.result.metadata.get("leak_layers_raw", []):
                tm.leak_layer_counts[layer] += 1

    # Top-N failure examples (most failed checks first, stable on prompt_id)
    sorted_records = sorted(
        task_records,
        key=lambda r: (-r.result.fail_count, r.prompt_id),
    )
    tm.failure_examples = [
        {
            "prompt_id": r.prompt_id,
            "response": r.response[:300],
            "fail_count": r.result.fail_count,
            "errors": r.result.errors[:5],
        }
        for r in sorted_records if r.result.fail_count > 0
    ][:top_failures]

    return tm


@dataclass
class ComparisonRow:
    """One metric × task across two models."""
    task: str
    metric: str
    model_a: str
    model_b: str
    rate_a: float
    rate_b: float
    delta: float  # rate_a - rate_b (positive = a wins)


def diff_models(metrics_a: dict[str, TaskMetrics],
                metrics_b: dict[str, TaskMetrics]) -> list[ComparisonRow]:
    """Build a comparison table across all (task, metric) pairs both models scored."""
    rows: list[ComparisonRow] = []
    tasks = set(metrics_a) & set(metrics_b)
    for task in sorted(tasks):
        ma, mb = metrics_a[task], metrics_b[task]
        metrics = set(ma.pass_rates) | set(mb.pass_rates)
        for metric in sorted(metrics):
            ra = ma.pass_rates.get(metric, 0.0)
            rb = mb.pass_rates.get(metric, 0.0)
            rows.append(ComparisonRow(
                task=task,
                metric=metric,
                model_a=ma.model,
                model_b=mb.model,
                rate_a=ra,
                rate_b=rb,
                delta=ra - rb,
            ))
    return rows


def serialize_metrics(metrics: dict[str, TaskMetrics]) -> dict:
    """JSON-friendly dump of per-task metrics for evaluation_results_v2.json."""
    return {
        task: {
            "model": tm.model,
            "n": tm.n,
            "pass_rates": tm.pass_rates,
            "latency_p50_ms": tm.latency_p50,
            "latency_p95_ms": tm.latency_p95,
            "latency_mean_ms": tm.latency_mean,
            "leak_layer_counts": dict(tm.leak_layer_counts),
            "failure_examples": tm.failure_examples,
        }
        for task, tm in metrics.items()
    }
