import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import needle_tr
from needle_tr import benchmark, cli, dataset_generator
from needle_tr.tools import calculate


def test_disjoint_evaluation_and_generation():
    cases = benchmark.DEFAULT_BENCHMARK_DATA
    queries = {c["query"].casefold() for c in cases}
    assert len(queries) == len(cases) == 50
    assert sum(c["expected_tool"] is None for c in cases) == 10
    legacy = Path("data/needle_train.jsonl").read_text().splitlines()
    assert queries.isdisjoint(json.loads(line)["query"].casefold() for line in legacy)
    generated = dataset_generator.generate_synthetic_samples(500)
    keys = {row["query"].casefold() for row in generated}
    assert len(keys) == 500
    assert keys.isdisjoint(queries)


def test_benchmark_negative_and_errors(tmp_path, monkeypatch):
    path = tmp_path / "examples.jsonl"
    path.write_text('{"query":"Merhaba","answers":[]}\n' * 3)
    run = Mock(side_effect=[
        {"success": True, "function_calls": []},
        {"success": True, "function_calls": [{"name": "calculate", "arguments": {}}]},
        RuntimeError("failure"),
    ])
    monkeypatch.setattr(needle_tr.agent, "run", run)
    summary = benchmark.run_benchmark(dataset_path=path)
    assert summary.tool_correct_count == summary.args_correct_count == 1
    assert summary.valid_format_count == 2
    assert summary.per_tool_stats["no_tool"]["total"] == 3
    benchmark.generate_benchmark_svg(summary, tmp_path / "report.svg")
    readme = tmp_path / "README.md"
    readme.write_text("<!-- BENCHMARK_TR_START --><!-- BENCHMARK_TR_END -->")
    benchmark.update_readme_benchmark(summary, readme_path=readme)
    assert "%66.7" in readme.read_text()


@pytest.mark.parametrize("args", [{"city": ""}, {"city": "Ank"}, {"city": "Ankara", "x": 1}])
def test_strict_arguments(args):
    assert not benchmark._args_match({"city": "Ankara"}, args)


def test_invalid_input_never_switches_to_builtin(tmp_path):
    path = tmp_path / "bad.jsonl"
    with pytest.raises(FileNotFoundError):
        benchmark.load_test_cases(path)
    path.write_text("broken")
    with pytest.raises(ValueError):
        benchmark.load_test_cases(path)


def test_shortcuts():
    agent = needle_tr._TurkishAgentProxy(None)
    assert agent.run("Ankara için güncel hava bilgisini getirir misin?")["results"][0]["city"] == "Ankara"
    assert agent.run("Hava durumu Ankara nasıl?")["results"][0]["city"] == "Ankara"


@pytest.mark.parametrize("expr", ["2 ** 20000", "1e500", "True", "'x' * 4", "1" * 300, "(-2)**0.5"])
def test_limited_arithmetic(expr):
    assert calculate(expr)["result"] is None


def test_ollama_rewrite(monkeypatch, tmp_path):
    def respond(request, timeout):
        assert request.full_url == "http://localhost:11434/api/generate"
        prompt = json.loads(request.data)["prompt"]
        query = "Lütfen " + prompt.split("Komut: ")[-1]
        return io.BytesIO(json.dumps({"response": json.dumps({"query": query})}).encode())

    monkeypatch.setattr(dataset_generator.urllib.request, "urlopen", respond)
    dataset_generator.build_dataset(str(tmp_path), use_ollama=True)
    rows = [json.loads(line) for line in (tmp_path / "data.jsonl").read_text().splitlines()]
    assert any(row["query"].startswith("Lütfen ") for row in rows)
    assert len({r["query"].casefold() for r in rows}) == len(rows) == 120


def test_failed_cli_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["needle-tr", "train", "--dry-run", "--data", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_training_output_and_failure(monkeypatch, tmp_path):
    from needle_tr.trainer import TrainingConfig, run_training

    paths = dataset_generator.build_dataset(str(tmp_path))
    cfg = TrainingConfig(data_path=paths["train_file"], output_dir=str(tmp_path), auto_build=False)
    module = Mock()
    monkeypatch.setitem(sys.modules, "needle.model.finetune", module)
    assert run_training(cfg)
    assert module.finetune_local.call_args.args[0].checkpoint_dir == str(tmp_path.resolve())
    module.finetune_local.side_effect = RuntimeError("failed training")
    assert not run_training(cfg)
