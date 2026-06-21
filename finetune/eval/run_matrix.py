"""4-cell A/B/C/D eval: (adapter v1 | v2) x (prompt v1 | v2).

Attributes metric deltas to either the prompt change, the continued-PEFT
adapter change, or their interaction. Mirrors the existing runner's
fixture/validator/threshold pipeline; differs only in that it sweeps
two adapter endpoints and two prompt styles in one pass.

Usage:
    python -m eval.run_matrix \
        --v1-url http://127.0.0.1:1234/v1/chat/completions \
        --v2-url http://127.0.0.1:1235/v1/chat/completions \
        --n-passages 17

Both endpoints expect the existing inference_server.py shape (OpenAI-compat).
Run two copies of inference_server.py on different ports, each pointed at
its own adapter dir (Unsloth auto-resolves the base from adapter_config.json,
no merge step needed):

    python inference_server.py --model cloze_reader_lora_v1 --port 1234 &
    python inference_server.py --model cloze_reader_lora    --port 1235 &

The new system prompt is selected via eval.datasets.set_prompt_style() and
sent in the request body — it does NOT depend on any Modelfile SYSTEM since
the matrix targets bf16 endpoints, not Ollama.

Outputs:
    EVALUATION_REPORT_matrix.md   per-cell metrics + interaction analysis
    evaluation_results_matrix.json full per-row data
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from eval import datasets as ds
from eval.leak_detection import detector_capabilities
from eval.metrics import aggregate_task
from eval.models import ChatModel
from eval.runner import run_model

OUT_DIR = Path(__file__).parent.parent

# Cells in the 2x2 matrix: (cell_id, adapter_label, prompt_style)
# Cell labeling matches the report we'll generate downstream.
CELLS = [
    ("v1_p1", "v1", "v1"),  # baseline: old adapter, old prompt
    ("v1_p2", "v1", "v2"),  # prompt-only effect: old adapter, refined prompt
    ("v2_p1", "v2", "v1"),  # adapter-only effect: new adapter, old prompt
    ("v2_p2", "v2", "v2"),  # combined: new adapter, refined prompt (ship candidate)
]


def _build_endpoint(url: str, label: str) -> ChatModel:
    """Wrap an OpenAI-compat URL as a ChatModel with a stable per-cell name."""
    # Endpoint ignores `model` field for inference_server.py; tag is for logs.
    return ChatModel(url=url, model="cloze-reader", name=f"cloze-reader-{label}")


def _aggregate_all(records, model_name: str) -> dict:
    return {
        task: aggregate_task(records, task, model_name)
        for task in ("word_selection", "batch_selection", "hint", "contextualization")
        if any(r.task == task for r in records)
    }


def _flatten_pass_rates(metrics: dict) -> dict[str, float]:
    """Flatten {task: TaskMetrics} → {"task.metric": rate}."""
    flat: dict[str, float] = {}
    for task, tm in metrics.items():
        for metric, rate in tm.pass_rates.items():
            flat[f"{task}.{metric}"] = rate
    return flat


def _diff(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """b - a per metric, rounded to 3dp; only includes keys present in both."""
    return {k: round(b[k] - a[k], 3) for k in a if k in b}


def _interaction(baseline, prompt_only, adapter_only, combined) -> dict[str, float]:
    """Interaction = combined - baseline - (prompt_only - baseline) - (adapter_only - baseline)
                   = combined + baseline - prompt_only - adapter_only.

    Negative interaction means the prompt and adapter changes fight each other
    (e.g. training-data prompt mismatch surfaces only when both are applied).
    Positive means they synergize.
    """
    out: dict[str, float] = {}
    for k in baseline:
        if k in prompt_only and k in adapter_only and k in combined:
            out[k] = round(combined[k] + baseline[k] - prompt_only[k] - adapter_only[k], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1-url", required=True, help="OpenAI-compat URL for v1 adapter")
    ap.add_argument("--v2-url", required=True, help="OpenAI-compat URL for v2 adapter")
    ap.add_argument("--n-passages", type=int, default=17,
                    help="Holdout passage count (17 matches EVALUATION_REPORT_v2.md fixture).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adversarial", action="store_true",
                    help="Also include the 50 adversarial passages.")
    ap.add_argument("--report", default="EVALUATION_REPORT_matrix.md")
    ap.add_argument("--json", default="evaluation_results_matrix.json")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Load fixtures once. We rebuild prompts per-cell so the prompt style applies.
    print(f"Loading {args.n_passages} holdout passages (seed={args.seed})...")
    passages = ds.load_holdout_passages(n=args.n_passages)
    if args.adversarial:
        adv = ds.load_adversarial_passages()
        passages.extend(adv)
        print(f"  +{len(adv)} adversarial passages")
    print(f"Total: {len(passages)} passages")
    print(f"Detector caps: {detector_capabilities()}")

    endpoints = {
        "v1": _build_endpoint(args.v1_url, "v1"),
        "v2": _build_endpoint(args.v2_url, "v2"),
    }

    cell_results: dict[str, dict] = {}
    started = time.time()

    for cell_id, adapter, prompt_style in CELLS:
        print(f"\n=== Cell {cell_id}: adapter={adapter}, prompt={prompt_style} ===")
        # Re-build prompts with the active style. This mutates global state in
        # eval.datasets, which is fine since we run cells sequentially.
        ds.set_prompt_style(prompt_style)
        prompts = ds.build_test_prompts(passages, seed=args.seed)
        print(f"  built {len(prompts)} prompts")

        endpoint = endpoints[adapter]
        # Re-tag the endpoint name per cell so aggregation buckets correctly.
        endpoint.name = f"cell-{cell_id}"
        t0 = time.perf_counter()
        records = run_model(endpoint, prompts, verbose=args.verbose)
        elapsed = time.perf_counter() - t0
        print(f"  cell {cell_id}: {elapsed:.1f}s, {len(records)} responses")

        metrics = _aggregate_all(records, endpoint.name)
        cell_results[cell_id] = {
            "adapter": adapter,
            "prompt_style": prompt_style,
            "metrics": metrics,
            "pass_rates": _flatten_pass_rates(metrics),
            "n_records": len(records),
            "records": [r.to_dict() if hasattr(r, "to_dict") else _record_to_dict(r) for r in records],
        }

    for ep in endpoints.values():
        ep.close()

    # Attribution analysis
    pr = {cid: cell_results[cid]["pass_rates"] for cid, _, _ in CELLS}
    deltas = {
        "prompt_only_effect (v1_p2 - v1_p1)": _diff(pr["v1_p1"], pr["v1_p2"]),
        "adapter_only_effect (v2_p1 - v1_p1)": _diff(pr["v1_p1"], pr["v2_p1"]),
        "combined_effect (v2_p2 - v1_p1)": _diff(pr["v1_p1"], pr["v2_p2"]),
        "interaction": _interaction(pr["v1_p1"], pr["v1_p2"], pr["v2_p1"], pr["v2_p2"]),
    }

    elapsed = time.time() - started
    summary = {
        "elapsed_sec": round(elapsed, 1),
        "n_passages": len(passages),
        "seed": args.seed,
        "detector_capabilities": detector_capabilities(),
        "cells": {cid: {
            "adapter": cr["adapter"],
            "prompt_style": cr["prompt_style"],
            "pass_rates": cr["pass_rates"],
            "n_records": cr["n_records"],
        } for cid, cr in cell_results.items()},
        "deltas": deltas,
    }

    json_path = OUT_DIR / args.json
    json_path.write_text(json.dumps({
        "summary": summary,
        "rows": {cid: cr["records"] for cid, cr in cell_results.items()},
    }, indent=2, default=str))

    md_path = OUT_DIR / args.report
    md_path.write_text(_render_markdown(summary))

    _print_console_summary(summary)
    print(f"\nReport: {md_path}")
    print(f"JSON:   {json_path}")
    return 0


def _record_to_dict(r) -> dict:
    return {
        "task": r.task,
        "prompt_id": r.prompt_id,
        "response": r.response,
        "latency_ms": r.latency_ms,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "passed": r.result.all_passed,
        "fail_count": r.result.fail_count,
        "errors": list(r.result.errors),
    }


def _render_markdown(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Cloze-Reader Evaluation — 4-cell Matrix\n")
    lines.append(f"_n_passages={summary['n_passages']}, elapsed={summary['elapsed_sec']}s_\n")
    lines.append("\n## Cells\n")
    lines.append("| cell | adapter | prompt |\n|---|---|---|")
    for cid, c in summary["cells"].items():
        lines.append(f"| `{cid}` | {c['adapter']} | {c['prompt_style']} |")

    # Per-metric table across all 4 cells
    metrics_keys = sorted({k for c in summary["cells"].values() for k in c["pass_rates"]})
    lines.append("\n## Pass rates by cell\n")
    lines.append("| metric | v1_p1 (baseline) | v1_p2 (prompt-only) | v2_p1 (adapter-only) | v2_p2 (combined) |")
    lines.append("|---|---:|---:|---:|---:|")
    for k in metrics_keys:
        row = [k]
        for cid in ("v1_p1", "v1_p2", "v2_p1", "v2_p2"):
            v = summary["cells"][cid]["pass_rates"].get(k)
            row.append(f"{v:.1%}" if v is not None else "—")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n## Attribution\n")
    lines.append("Each delta column is in *percentage points* relative to the v1_p1 baseline.\n")
    lines.append("| metric | prompt-only Δpp | adapter-only Δpp | combined Δpp | interaction Δpp |")
    lines.append("|---|---:|---:|---:|---:|")
    p_only = summary["deltas"]["prompt_only_effect (v1_p2 - v1_p1)"]
    a_only = summary["deltas"]["adapter_only_effect (v2_p1 - v1_p1)"]
    comb = summary["deltas"]["combined_effect (v2_p2 - v1_p1)"]
    inter = summary["deltas"]["interaction"]
    for k in metrics_keys:
        def _fmt(d):
            v = d.get(k)
            if v is None:
                return "—"
            sign = "+" if v > 0 else ""
            return f"{sign}{v*100:.1f}"
        lines.append(f"| {k} | {_fmt(p_only)} | {_fmt(a_only)} | {_fmt(comb)} | {_fmt(inter)} |")

    lines.append("\n## How to read this\n")
    lines.append(
        "- **prompt-only Δpp**: change from refining the system prompt against the v1 adapter. "
        "Large positives here mean the prompt was the bottleneck, not the model.\n"
        "- **adapter-only Δpp**: change from continued PEFT against the v1 prompt. "
        "Large positives mean the new training data taught a real capability; "
        "negatives flag catastrophic forgetting.\n"
        "- **combined Δpp**: total v2_p2 vs v1_p1. The shipping candidate's headline number.\n"
        "- **interaction Δpp**: combined - prompt_only - adapter_only. "
        "Negative = the two changes fight each other (often a training/inference prompt mismatch). "
        "Positive = they synergize.\n"
    )
    return "\n".join(lines) + "\n"


def _print_console_summary(summary: dict) -> None:
    print("\n" + "=" * 72)
    print(" 4-CELL MATRIX SUMMARY")
    print("=" * 72)
    failing_keys = [
        "word_selection.count_ok",
        "word_selection.constraints_pass",
        "batch_selection.constraints_pass",
        "hint.no_leak",
        "hint.no_leak_cheap",
        "hint.word_count_ok",
        "contextualization.no_preamble",
    ]
    print("\nKey metrics from EVALUATION_REPORT_v2.md (failing rows):\n")
    print(f"{'metric':<45} {'v1_p1':>8} {'v1_p2':>8} {'v2_p1':>8} {'v2_p2':>8}")
    for k in failing_keys:
        row_vals = [summary["cells"][cid]["pass_rates"].get(k) for cid in ("v1_p1","v1_p2","v2_p1","v2_p2")]
        cells = "  ".join(f"{v*100:>6.1f}%" if v is not None else "    —" for v in row_vals)
        print(f"  {k:<43} {cells}")


if __name__ == "__main__":
    sys.exit(main())
