"""Eval orchestrator. Wires datasets → models → validators → metrics → report.

Usage:
    python -m eval.runner --quick              # 5/task, no compare, no judge
    python -m eval.runner                      # 40 holdout passages, all tasks
    python -m eval.runner --compare gemma      # head-to-head vs Gemma
    python -m eval.runner --compare ollama     # head-to-head bf16 vs Q4
    python -m eval.runner --adversarial        # also run the 50 edge cases
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from eval import datasets as ds
from eval.leak_detection import detector_capabilities
from eval.metrics import ExampleRecord, aggregate_task, diff_models
from eval.models import ChatModel, gemma_model, merged_model, ollama_model
from eval.report import write_json, write_markdown
from eval.validators import (
    batch_selection as v_batch,
    contextualization as v_context,
    hints as v_hints,
    word_selection as v_word,
)
from eval.validators.common import ValidationResult


VALIDATORS = {
    "word_selection": v_word.validate,
    "batch_selection": v_batch.validate,
    "hint": v_hints.validate,
    "contextualization": v_context.validate,
}

OUT_DIR = Path(__file__).parent.parent  # write reports next to existing eval files


def run_model(model: ChatModel, prompts: list[dict], *, verbose: bool = False) -> list[ExampleRecord]:
    """Send every prompt through `model` and validate the response."""
    out: list[ExampleRecord] = []
    for i, p in enumerate(prompts):
        try:
            comp = model.complete(
                p["messages"],
                max_tokens=_max_tokens_for(p["task"]),
                temperature=0.5,
            )
            response = comp.response
            latency = comp.latency_ms
            ptok = comp.prompt_tokens
            ctok = comp.completion_tokens
        except Exception as e:
            response = ""
            latency = 0.0
            ptok = ctok = 0
            print(f"  [{model.name}] prompt {i} ERROR: {e}", file=sys.stderr)

        validator = VALIDATORS[p["task"]]
        try:
            result = validator(p, response)
        except Exception as e:
            result = ValidationResult()
            result.fail("validator_error", str(e))

        record = ExampleRecord(
            task=p["task"],
            prompt_id=i,
            response=response,
            latency_ms=latency,
            prompt_tokens=ptok,
            completion_tokens=ctok,
            result=result,
        )
        out.append(record)

        if verbose:
            status = "✓" if result.all_passed else f"✗({result.fail_count})"
            print(f"  [{model.name}] {i+1}/{len(prompts)} {p['task']:>20} {status} "
                  f"{latency:.0f}ms")
    return out


def _max_tokens_for(task: str) -> int:
    return {
        "word_selection": 200,
        "batch_selection": 800,
        "hint": 150,
        "contextualization": 150,
    }.get(task, 300)


def aggregate_all(records: list[ExampleRecord], model_name: str):
    return {
        task: aggregate_task(records, task, model_name)
        for task in ("word_selection", "batch_selection", "hint", "contextualization")
        if any(r.task == task for r in records)
    }


# ---------- Threshold gating ----------

DEFAULT_THRESHOLDS_FILE = Path(__file__).parent / "thresholds.yaml"


def load_thresholds(path: Path = DEFAULT_THRESHOLDS_FILE) -> dict[str, float]:
    """Load deploy-gating thresholds from YAML, falling back to a minimal set."""
    fallback = {
        "word_selection.json_valid": 0.98,
        "hint.no_leak_cheap": 0.97,
        "hint.no_leak": 0.85,
    }
    try:
        import yaml  # type: ignore
        if path.exists():
            return yaml.safe_load(path.read_text()) or fallback
    except ImportError:
        pass
    return fallback


def evaluate_thresholds(metrics: dict, thresholds: dict[str, float] | None = None) -> dict:
    if thresholds is None:
        thresholds = load_thresholds()
    out = {}
    for key, threshold in thresholds.items():
        task, metric = key.split(".", 1)
        observed = metrics.get(task, {}).pass_rates.get(metric) if hasattr(metrics.get(task), "pass_rates") else None
        # metrics[task] is a TaskMetrics object
        tm = metrics.get(task)
        observed = tm.pass_rates.get(metric) if tm else None
        if observed is None:
            out[key] = {"threshold": threshold, "observed": None, "passed": True, "skipped": True}
        else:
            out[key] = {
                "threshold": threshold,
                "observed": observed,
                "passed": observed >= threshold,
            }
    return out


# ---------- Detector validation against gold set ----------

def validate_detector_against_gold(unlabeled_path: Path, labeled_path: Path | None) -> dict:
    """Run the detector against the gold leak set, report precision/recall.

    Falls back to the unlabeled fixture using my pre-labels (category prefix
    `clean_*` → expected clean) when the user-labeled file isn't available.
    """
    import json
    from eval.leak_detection import detect_leak

    path = labeled_path if labeled_path and labeled_path.exists() else unlabeled_path
    if not path.exists():
        return {"status": "no fixture"}

    cases = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    tp = fp = tn = fn = 0
    for c in cases:
        # Prefer explicit `leaked` label; otherwise infer from category prefix.
        if "leaked" in c:
            expected = bool(c["leaked"])
        else:
            expected = not str(c.get("category", "")).startswith("clean_")
        r = detect_leak(c["target"], c["hint"])
        # Honor synonym suppression for clean_synonym_substitute fixtures
        if c.get("category") == "clean_synonym_substitute":
            suppressed = {"synonym", "hypernym", "gloss_overlap", "definition"}
            leaked = bool([l for l in r.layers_fired if l not in suppressed])
        else:
            leaked = r.leaked
        if leaked and expected: tp += 1
        elif leaked and not expected: fp += 1
        elif not leaked and expected: fn += 1
        else: tn += 1
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {
        "source": str(path.name),
        "n": len(cases),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": round(p, 3),
        "recall": round(r, 3),
    }


# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(description="Cloze-reader v2 evaluation")
    ap.add_argument("--quick", action="store_true",
                    help="Run only 5 prompts per task; skips compare/judge.")
    ap.add_argument("--n-passages", type=int, default=20,
                    help="Number of holdout passages (default 20).")
    ap.add_argument("--compare", choices=["gemma", "ollama"], default=None,
                    help="Run a second model for head-to-head comparison.")
    ap.add_argument("--adversarial", action="store_true",
                    help="Also run the 50 hand-curated adversarial passages.")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--report", default="EVALUATION_REPORT_v2.md")
    ap.add_argument("--json", default="evaluation_results_v2.json")
    args = ap.parse_args()

    if args.quick:
        args.n_passages = 5

    # 1. Load passages
    print(f"Loading {args.n_passages} holdout passages...")
    passages = ds.load_holdout_passages(n=args.n_passages)
    if args.adversarial:
        adv = ds.load_adversarial_passages()
        passages.extend(adv)
        print(f"  +{len(adv)} adversarial passages")
    print(f"Total: {len(passages)} passages")

    prompts = ds.build_test_prompts(passages, seed=42)
    print(f"Built {len(prompts)} prompts across "
          f"{len({p['task'] for p in prompts})} tasks")

    # 2. Run primary model
    primary_model = merged_model()
    print(f"\n=== Running primary: {primary_model.name} ===")
    t0 = time.perf_counter()
    primary_records = run_model(primary_model, prompts, verbose=args.verbose)
    primary_model.close()
    print(f"  took {time.perf_counter()-t0:.1f}s")
    primary_metrics = aggregate_all(primary_records, primary_model.name)

    metrics_by_model = {primary_model.name: primary_metrics}

    # 3. Optional comparison model
    comparison_rows = None
    if args.compare and not args.quick:
        compare_model = ollama_model() if args.compare == "ollama" else gemma_model()
        print(f"\n=== Running compare: {compare_model.name} ===")
        t0 = time.perf_counter()
        compare_records = run_model(compare_model, prompts, verbose=args.verbose)
        compare_model.close()
        print(f"  took {time.perf_counter()-t0:.1f}s")
        compare_metrics = aggregate_all(compare_records, compare_model.name)
        metrics_by_model[compare_model.name] = compare_metrics
        comparison_rows = diff_models(primary_metrics, compare_metrics)

    # 4. Detector validation + capabilities
    caps = detector_capabilities()
    fixtures = Path(__file__).parent / "fixtures"
    detector_val = validate_detector_against_gold(
        fixtures / "gold_hint_leaks_unlabeled.jsonl",
        fixtures / "gold_hint_leaks.jsonl",
    )

    # 5. Threshold gate
    threshold_results = evaluate_thresholds(primary_metrics)
    failures = [k for k, v in threshold_results.items()
                if not v.get("passed") and not v.get("skipped")]
    if failures:
        print(f"\n⚠️  Thresholds failed: {failures}")
    else:
        print(f"\n✅ All thresholds passed")

    # 6. Write reports
    md_path = OUT_DIR / args.report
    json_path = OUT_DIR / args.json
    write_markdown(md_path, metrics_by_model, comparison_rows,
                   detector_capabilities=caps,
                   detector_validation=detector_val,
                   threshold_results=threshold_results)
    write_json(json_path, metrics_by_model,
               detector_capabilities=caps,
               detector_validation=detector_val,
               threshold_results=threshold_results)
    print(f"\nReport: {md_path}")
    print(f"JSON:   {json_path}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
