"""Markdown + JSON report writers.

Outputs:
    EVALUATION_REPORT_v2.md  — human-readable, with the headline leak-layer
                                breakdown that answers "is the model giving
                                away the answer?"
    evaluation_results_v2.json — machine-readable, full per-example data.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from eval.metrics import ComparisonRow, TaskMetrics, serialize_metrics


def _fmt_pct(x: float) -> str:
    return f"{x*100:.1f}%"


def _fmt_delta(x: float) -> str:
    sign = "+" if x >= 0 else ""
    return f"{sign}{x*100:.1f}pp"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_markdown(
    out_path: Path,
    metrics_by_model: dict[str, dict[str, TaskMetrics]],
    comparison: list[ComparisonRow] | None = None,
    *,
    detector_capabilities: dict | None = None,
    detector_validation: dict | None = None,
    threshold_results: dict | None = None,
) -> None:
    """Write the human-readable report.

    metrics_by_model: { model_name: { task: TaskMetrics } }
    comparison: list of ComparisonRow (optional, only when --compare)
    threshold_results: { metric: {threshold, observed, status} } for gating
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"# Cloze-Reader Evaluation Report v2")
    lines.append(f"_Generated {datetime.now(UTC).isoformat(timespec='seconds')}_")
    lines.append("")

    # ===== Headline =====
    lines.append("## Headline")
    lines.append("")
    primary = next(iter(metrics_by_model))
    primary_metrics = metrics_by_model[primary]
    if "hint" in primary_metrics:
        hm = primary_metrics["hint"]
        cheap = hm.pass_rates.get("no_leak_cheap", 0.0)
        full = hm.pass_rates.get("no_leak", 0.0)
        gap = (cheap - full) * 100
        lines.append(
            f"**Hint leakage** (model `{primary}`): "
            f"cheap-detector pass rate {_fmt_pct(cheap)} "
            f"vs full-detector pass rate {_fmt_pct(full)}. "
            f"Gap: **{gap:.1f}pp** of leaks were invisible to the old "
            f"word-boundary metric."
        )
        lines.append("")

    # ===== Per-model headline tables =====
    for model, metrics in metrics_by_model.items():
        lines.append(f"## Model: `{model}`")
        lines.append("")
        if not metrics:
            lines.append("_No data._")
            continue

        # Pick the main metrics per task for the headline table
        task_metric_pairs = [
            ("word_selection", ["json_valid", "constraints_pass", "no_proper_nouns",
                                "no_stopwords", "count_ok"]),
            ("batch_selection", ["json_valid", "schema_ok", "constraints_pass",
                                 "no_cross_contamination"]),
            ("hint", ["non_empty", "no_giveaway_phrase", "word_count_ok",
                      "hint_type_appropriate", "no_leak", "no_leak_cheap"]),
            ("contextualization", ["non_empty", "word_count_ok", "no_dashes",
                                   "single_sentence", "no_preamble", "on_topic"]),
        ]

        for task, wanted in task_metric_pairs:
            if task not in metrics:
                continue
            tm = metrics[task]
            lines.append(f"### {task}  (n={tm.n})")
            lines.append("")
            rows = []
            for m in wanted:
                if m in tm.pass_rates:
                    rows.append([m, _fmt_pct(tm.pass_rates[m])])
            # Any extra metrics not in `wanted`
            for m, v in sorted(tm.pass_rates.items()):
                if m not in wanted:
                    rows.append([m, _fmt_pct(v)])
            lines.append(_md_table(["metric", "pass rate"], rows))
            lines.append("")
            lines.append(
                f"**Latency** — p50 {tm.latency_p50:.0f}ms, "
                f"p95 {tm.latency_p95:.0f}ms, "
                f"mean {tm.latency_mean:.0f}ms"
            )
            lines.append("")

        # Leak-layer histogram for hints
        if "hint" in metrics and metrics["hint"].leak_layer_counts:
            lines.append(f"### Hint leak-layer histogram (`{model}`)")
            lines.append("")
            lines.append(
                "Each row counts how often a given detector layer fired "
                "across all hint responses. Multiple layers can fire on the "
                "same response, so totals exceed 100%."
            )
            lines.append("")
            tm = metrics["hint"]
            rows = [
                [layer, str(count), _fmt_pct(count / max(tm.n, 1))]
                for layer, count in sorted(
                    tm.leak_layer_counts.items(), key=lambda kv: -kv[1]
                )
            ]
            lines.append(_md_table(["layer", "fires", "rate"], rows))
            lines.append("")

        # Top failures per task
        for task, tm in metrics.items():
            if not tm.failure_examples:
                continue
            lines.append(f"### Top failures — {task} (`{model}`)")
            lines.append("")
            for ex in tm.failure_examples[:5]:
                lines.append(f"- **prompt {ex['prompt_id']}** "
                             f"({ex['fail_count']} fails)")
                lines.append(f"  - response: `{ex['response'][:140]}`")
                for err in ex["errors"][:3]:
                    lines.append(f"  - {err}")
            lines.append("")

    # ===== Comparison =====
    if comparison:
        lines.append("## Head-to-head comparison")
        lines.append("")
        rows = []
        for r in comparison:
            rows.append([
                r.task,
                r.metric,
                _fmt_pct(r.rate_a),
                _fmt_pct(r.rate_b),
                _fmt_delta(r.delta),
            ])
        # Headers using the first row's model names
        first = comparison[0]
        headers = ["task", "metric", first.model_a, first.model_b, "Δ (a−b)"]
        lines.append(_md_table(headers, rows))
        lines.append("")

    # ===== Detector capabilities =====
    if detector_capabilities:
        lines.append("## Leak detector capabilities")
        lines.append("")
        rows = [[k, "✅" if v else "—"] for k, v in detector_capabilities.items()]
        lines.append(_md_table(["layer", "active"], rows))
        lines.append("")

    if detector_validation:
        lines.append("## Detector validation (gold set)")
        lines.append("")
        for k, v in detector_validation.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    # ===== Threshold gate =====
    if threshold_results:
        lines.append("## Deploy thresholds")
        lines.append("")
        rows = []
        for metric, info in threshold_results.items():
            status = "✅ PASS" if info.get("passed") else "❌ FAIL"
            rows.append([
                metric,
                str(info.get("threshold", "")),
                _fmt_pct(info.get("observed", 0.0)) if isinstance(info.get("observed"), float) else str(info.get("observed")),
                status,
            ])
        lines.append(_md_table(["metric", "threshold", "observed", "status"], rows))
        lines.append("")

    out_path.write_text("\n".join(lines))


def write_json(
    out_path: Path,
    metrics_by_model: dict[str, dict[str, TaskMetrics]],
    *,
    detector_capabilities: dict | None = None,
    detector_validation: dict | None = None,
    threshold_results: dict | None = None,
    extra: dict | None = None,
) -> None:
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {
            model: serialize_metrics(metrics)
            for model, metrics in metrics_by_model.items()
        },
    }
    if detector_capabilities is not None:
        payload["detector_capabilities"] = detector_capabilities
    if detector_validation is not None:
        payload["detector_validation"] = detector_validation
    if threshold_results is not None:
        payload["threshold_results"] = threshold_results
    if extra is not None:
        payload["extra"] = extra
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
