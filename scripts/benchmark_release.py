"""Measure first decisions using the installed release and its scoring helpers."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from needle_tr import create_agent
from needle_tr.benchmark import _args_match, _parse_agent_response, load_test_cases
from needle_tr.models import MODELS, verified

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
DATA = ROOT / "v1.3.0"


def score(rows):
    times = [row["ms"] for row in rows]
    return {
        "n": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "exact": sum(row["exact"] for row in rows),
        "valid": sum(row["valid"] for row in rows),
        "abstained": sum(row["correct"] and row["expected"] is None for row in rows),
        "negative": sum(row["expected"] is None for row in rows),
        "median_ms": round(median(times), 2),
        "p95_ms": round(quantiles(times, n=100, method="inclusive")[94], 2),
    }


def run(name, target, weights, output):
    if not verified(weights, MODELS[name]):
        raise ValueError(f"Unexpected weights for {name}")
    agent = create_agent(weights=str(weights.resolve()), shortcuts=target == "agent")
    agent.run("Bugün dışarı çıkıyorum.", max_steps=0)
    report = {
        "weights": name, "target": target, "sha256": MODELS[name].sha256,
        "python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
        "needle-tr": version("needle-tr"), "cactus-needle": version("cactus-needle"),
    }
    groups = {
        "reference": load_test_cases(use_builtin_suite=True) + load_test_cases(ROOT / "generalization.jsonl"),
        "turkish": load_test_cases(DATA / "turkish.jsonl"),
    }
    for group, cases in groups.items():
        rows = []
        for iteration in range(3):
            for idx, case in enumerate(cases):
                start = perf_counter()
                raw = agent.run(case["query"], max_steps=0)
                elapsed = (perf_counter() - start) * 1000
                tool, args, valid = _parse_agent_response(raw)
                correct = valid and tool == case["expected_tool"]
                rows.append(dict(round=iteration + 1, case=idx + 1, expected=case["expected_tool"],
                                 predicted=tool, arguments=args, valid=valid, correct=correct,
                                 exact=correct and _args_match(case["expected_args"], args),
                                 ms=round(elapsed, 3)))
            print(name, target, group, iteration + 1, score(rows[-len(cases):]), flush=True)
        report[group] = {"summary": score(rows), "cases": cases, "predictions": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}-{target}.json").write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("target", choices=("model", "agent"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scratch/benchmark"))
    args = parser.parse_args()
    run(args.name, args.target, args.weights, args.output)
