import json
from collections import Counter
from pathlib import Path

from needle_tr.benchmark import DEFAULT_BENCHMARK_DATA, load_test_cases
from scripts.turkish_curriculum import examples


def test_turkish_curriculum():
    rows = examples()
    assert rows == examples()
    assert len({r["query"].casefold() for r in rows}) == len(rows) == 240
    distribution = Counter()
    for row in rows:
        if not row["answers"]:
            distribution["no_tool"] += 1
            continue
        call, = row["answers"]
        distribution[call["name"]] += 1
        schema = next(t for t in row["tools"] if t["name"] == call["name"])
        assert set(schema["parameters"]["required"]) <= call["arguments"].keys()
        assert call["arguments"].keys() <= schema["parameters"]["properties"].keys()
        assert all(v in row["query"] for v in call["arguments"].values())
    assert len(distribution) == 5 and set(distribution.values()) == {48}


def test_both_evaluations_are_disjoint_from_training():
    new = load_test_cases(Path("benchmarks/generalization.jsonl"))
    queries = {r["query"].casefold() for r in new + DEFAULT_BENCHMARK_DATA}
    assert len(new) == 40 and len(queries) == 90
    assert sum(r["expected_tool"] is None for r in new) == 8
    legacy = [json.loads(line) for line in Path("data/needle_train.jsonl").read_text().splitlines()]
    assert queries.isdisjoint(r["query"].casefold() for r in examples() + legacy)


def test_needle_native_empty_call():
    from needle_tr.benchmark import _parse_agent_response

    call = {"success": True, "type": "call", "results": []}
    assert _parse_agent_response(dict(call, function_calls=[])) == (None, {}, True)
    for fields in [{}, {"function_calls": None}, {"function_calls": [], "success": False},
                   {"function_calls": [], "suppressed_calls": [{"name": "set_alarm"}]}]:
        assert _parse_agent_response(dict(call, **fields)) == (None, {}, False)
