"""Measure first-turn model predictions on both Turkish evaluation sets."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from needle_tr.benchmark import run_benchmark


def evaluate(weights, output):
    weights = weights.resolve(strict=True)
    os.environ["NEEDLE_TR_WEIGHTS"] = str(weights)
    report = {
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "cactus-needle": version("cactus-needle"),
    }
    for group, dataset in [("suite", None), ("generalization", Path("benchmarks/generalization.jsonl"))]:
        summary = run_benchmark(target="model", dataset_path=dataset)
        if not summary.valid_format_count:
            raise RuntimeError("No valid predictions. Check model and runtime.")
        rows = []
        for result in summary.details:
            row = asdict(result)
            row.pop("raw_response")
            row.pop("latency_ms")
            rows.append(row)
        report[group] = {
            "total": summary.total_tests,
            "tool_correct": summary.tool_correct_count,
            "args_correct": summary.args_correct_count,
            "valid": summary.valid_format_count,
            "details": rows,
        }
        print(group, summary.tool_correct_count, summary.args_correct_count, summary.total_tests)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.weights, args.output)
