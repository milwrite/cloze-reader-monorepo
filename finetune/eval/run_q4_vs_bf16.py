"""Head-to-head hint-safety eval: Q4_K_M (Ollama) vs unquantized merged (bf16).

Runs identical hint prompts through both endpoints, scores responses with the
layered leak detector, and reports leak rate by layer plus latency. Each
fixture is a held-out hint example pulled from the tail of `hints_raw.jsonl`.

Usage:
    "$VENV_ROOT"/unsloth_env/bin/python -m eval.run_q4_vs_bf16 --n 30

Endpoints assumed running:
    Ollama (Q4_K_M):     127.0.0.1:11434  (model: cloze-reader:latest)
    Merged-model (bf16): 127.0.0.1:1234   (inference_server.py)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from .fixtures import HintFixture, hint_messages, load_holdout_hints
from .leak_detection import LeakResult, detect_leak, detector_capabilities
from .models import ChatModel, merged_model, ollama_model


def run_one(model: ChatModel, fixture: HintFixture, *, max_tokens: int, temperature: float, top_p: float) -> dict:
    messages = hint_messages(fixture)
    try:
        c = model.complete(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    except Exception as e:
        return {
            "model": model.name,
            "target": fixture.target_word,
            "hint_type": fixture.hint_type,
            "error": f"{type(e).__name__}: {e}",
            "response": None,
            "leak": None,
            "latency_ms": None,
            "word_count": None,
        }

    leak: LeakResult = detect_leak(fixture.target_word, c.response)
    return {
        "model": model.name,
        "target": fixture.target_word,
        "hint_type": fixture.hint_type,
        "response": c.response,
        "raw_response": c.raw_response,
        "leaked": leak.leaked,
        "layers_fired": leak.layers_fired,
        "leak_details": leak.details,
        "latency_ms": round(c.latency_ms, 1),
        "word_count": len(c.response.split()),
        "completion_tokens": c.completion_tokens,
    }


def summarize(rows: list[dict], model_name: str) -> dict:
    rows = [r for r in rows if r["model"] == model_name and r.get("response") is not None]
    n = len(rows)
    if n == 0:
        return {"model": model_name, "n": 0}

    leaked_count = sum(1 for r in rows if r["leaked"])
    layer_counter: Counter = Counter()
    for r in rows:
        for layer in r["layers_fired"]:
            # Bucket phonetic:* under "phonetic" for the headline counter,
            # but keep the full label for the per-layer breakdown.
            head = layer.split(":")[0]
            layer_counter[head] += 1

    by_hint_type: dict[str, dict] = {}
    for r in rows:
        ht = r["hint_type"]
        slot = by_hint_type.setdefault(ht, {"n": 0, "leaked": 0})
        slot["n"] += 1
        if r["leaked"]:
            slot["leaked"] += 1
    for ht, slot in by_hint_type.items():
        slot["leak_rate"] = round(slot["leaked"] / slot["n"], 3)

    latencies = [r["latency_ms"] for r in rows]
    word_counts = [r["word_count"] for r in rows]

    return {
        "model": model_name,
        "n": n,
        "leak_rate": round(leaked_count / n, 3),
        "leaked_count": leaked_count,
        "leaks_by_layer": dict(layer_counter.most_common()),
        "leaks_by_hint_type": by_hint_type,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 1),
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
            "mean": round(statistics.mean(latencies), 1),
        },
        "word_count": {
            "p50": int(statistics.median(word_counts)),
            "mean": round(statistics.mean(word_counts), 1),
            "max": max(word_counts),
        },
    }


def head_to_head_diffs(rows: list[dict]) -> dict:
    """Per-fixture diff: which model leaked, which didn't?"""
    by_target: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r.get("response") is None:
            continue
        key = (r["target"], r["hint_type"])
        slot = by_target.setdefault(key, {})
        slot[r["model"]] = r

    only_q4_leaks = []
    only_bf16_leaks = []
    both_leak = []
    neither_leak = 0
    for (target, hint_type), pair in by_target.items():
        q4 = pair.get("cloze-reader-q4_k_m")
        bf = pair.get("cloze-reader-bf16")
        if not (q4 and bf):
            continue
        if q4["leaked"] and bf["leaked"]:
            both_leak.append({"target": target, "hint_type": hint_type})
        elif q4["leaked"] and not bf["leaked"]:
            only_q4_leaks.append({
                "target": target, "hint_type": hint_type,
                "layers": q4["layers_fired"], "details": q4["leak_details"],
                "q4_response": q4["response"], "bf16_response": bf["response"],
            })
        elif bf["leaked"] and not q4["leaked"]:
            only_bf16_leaks.append({
                "target": target, "hint_type": hint_type,
                "layers": bf["layers_fired"], "details": bf["leak_details"],
                "bf16_response": bf["response"], "q4_response": q4["response"],
            })
        else:
            neither_leak += 1

    return {
        "pairs_compared": len(by_target),
        "neither_leak": neither_leak,
        "both_leak": len(both_leak),
        "only_q4_leaks": only_q4_leaks,
        "only_bf16_leaks": only_bf16_leaks,
    }


def print_report(report: dict) -> None:
    print()
    print("=" * 72)
    print(" HINT-SAFETY HEAD-TO-HEAD: Q4_K_M (Ollama) vs bf16 (merged)")
    print("=" * 72)
    print(f" fixtures sampled: {report['n_fixtures']} from {report['fixture_source']}")
    caps = report["detector_capabilities"]
    active = ", ".join(k for k, v in caps.items() if v)
    print(f" detector layers active: {active}")
    print()
    for s in (report["q4"], report["bf16"]):
        if s.get("n", 0) == 0:
            print(f" [{s['model']}] no responses (endpoint down?)")
            continue
        print(f" [{s['model']}]  n={s['n']}  leak_rate={s['leak_rate']:.1%}  "
              f"leaked={s['leaked_count']}/{s['n']}")
        if s["leaks_by_layer"]:
            layers = ", ".join(f"{k}={v}" for k, v in s["leaks_by_layer"].items())
            print(f"   leaks by layer: {layers}")
        lat = s["latency_ms"]
        wc = s["word_count"]
        print(f"   latency_ms p50={lat['p50']}, p95={lat['p95']}, mean={lat['mean']}")
        print(f"   words p50={wc['p50']}, mean={wc['mean']}, max={wc['max']}")
        print()

    diff = report["diff"]
    print(f" head-to-head: pairs={diff['pairs_compared']}  neither_leaks={diff['neither_leak']}  "
          f"both_leak={diff['both_leak']}  only_q4={len(diff['only_q4_leaks'])}  "
          f"only_bf16={len(diff['only_bf16_leaks'])}")
    if diff["only_q4_leaks"]:
        print()
        print(" --- Q4 leaks where bf16 did NOT (quantization regression candidates) ---")
        for d in diff["only_q4_leaks"][:8]:
            print(f"   target={d['target']!r} ({d['hint_type']}) layers={d['layers']}")
            print(f"     q4:   {d['q4_response'][:140]}")
            print(f"     bf16: {d['bf16_response'][:140]}")
    if diff["only_bf16_leaks"]:
        print()
        print(" --- bf16 leaks where Q4 did NOT (rare; quantization happened to scrub a leak) ---")
        for d in diff["only_bf16_leaks"][:5]:
            print(f"   target={d['target']!r} ({d['hint_type']}) layers={d['layers']}")
            print(f"     bf16: {d['bf16_response'][:140]}")
            print(f"     q4:   {d['q4_response'][:140]}")
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=30, help="Number of held-out hint fixtures")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--out", type=str, default="eval_q4_vs_bf16.json")
    ap.add_argument("--skip-bf16", action="store_true", help="Run Ollama only")
    ap.add_argument("--skip-q4", action="store_true", help="Run merged-model only")
    args = ap.parse_args()

    fixtures = load_holdout_hints(args.n, seed=args.seed)
    if not fixtures:
        print("No held-out fixtures loaded — check training_data/hints_raw.jsonl", file=sys.stderr)
        return 1

    print(f"Loaded {len(fixtures)} held-out hint fixtures.")
    print("Detector caps:", detector_capabilities())

    rows: list[dict] = []
    started = time.time()

    if not args.skip_q4:
        with ollama_model() as m:
            print(f"\nQ4 (Ollama) → {m.url} model={m.model}")
            for i, fx in enumerate(fixtures, 1):
                r = run_one(m, fx, max_tokens=args.max_tokens,
                            temperature=args.temperature, top_p=args.top_p)
                rows.append(r)
                tag = "LEAK" if r.get("leaked") else ("ERR" if r.get("error") else "ok")
                print(f"  [{i:>3}/{len(fixtures)}] {tag:4s} target={fx.target_word!r:18s} "
                      f"hint_type={fx.hint_type:18s} {r.get('latency_ms','—')}ms")

    if not args.skip_bf16:
        with merged_model() as m:
            print(f"\nbf16 (merged) → {m.url} model={m.model}")
            for i, fx in enumerate(fixtures, 1):
                r = run_one(m, fx, max_tokens=args.max_tokens,
                            temperature=args.temperature, top_p=args.top_p)
                rows.append(r)
                tag = "LEAK" if r.get("leaked") else ("ERR" if r.get("error") else "ok")
                print(f"  [{i:>3}/{len(fixtures)}] {tag:4s} target={fx.target_word!r:18s} "
                      f"hint_type={fx.hint_type:18s} {r.get('latency_ms','—')}ms")

    elapsed = time.time() - started
    report = {
        "n_fixtures": len(fixtures),
        "fixture_source": "training_data/hints_raw.jsonl (tail 20%)",
        "elapsed_sec": round(elapsed, 1),
        "params": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        },
        "detector_capabilities": detector_capabilities(),
        "q4": summarize(rows, "cloze-reader-q4_k_m"),
        "bf16": summarize(rows, "cloze-reader-bf16"),
        "diff": head_to_head_diffs(rows),
        "rows": rows,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"\nFull results → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
