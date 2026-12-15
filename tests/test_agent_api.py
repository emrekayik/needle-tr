from __future__ import annotations

from unittest.mock import Mock

import needle
import pytest

from needle_tr import Agent, create_agent, tool
from needle_tr.tools import ACTIVE_TOOLS, get_tools_schema


@tool
def stok(urun: str, miktar: int = 1):
    """Stok miktarını sorgular."""
    return urun, miktar


@tool(name="kur", description="Döviz kurunu getirir.", triggers=["döviz", "kur"])
def exchange(currency: str):
    return currency


def test_decorated_function_preserves_python_api_and_schema():
    assert stok("Kalem") == ("Kalem", 1)
    schema, = get_tools_schema([stok])
    assert schema["name"] == "stok"
    assert schema["description"] == stok.__doc__
    assert schema["parameters"]["properties"]["miktar"]["type"] == "integer"
    assert schema["parameters"]["required"] == ["urun"]
    assert stok not in ACTIVE_TOOLS


def test_custom_metadata_and_runtime_registration():
    schema, = get_tools_schema([exchange])
    assert schema["name"] == "kur"
    assert schema["description"] == "Döviz kurunu getirir."
    assert schema["triggers"] == ["döviz", "kur"]
    schema["triggers"].clear()
    assert get_tools_schema([exchange])[0]["triggers"] == ["döviz", "kur"]
    exported = get_tools_schema([exchange], format="openai")[0]["function"]
    assert exported["name"] == "kur" and "triggers" not in exported
    # Resolve tools with the real Needle registry without loading weights.
    registry = Mock()
    registry._functions = {}
    assert needle.Needle._resolve(registry, [exchange]) == get_tools_schema([exchange])
    assert registry._functions["kur"]("USD") == "USD"


def test_agent_scoping_and_preview(monkeypatch):
    backend = Mock()
    calls = [{"name": "stok", "arguments": {"urun": "Kalem"}}]
    backend.run.return_value = {"function_calls": calls}
    constructor = Mock(return_value=backend)
    monkeypatch.setattr(needle, "Needle", constructor)
    tools = [stok]
    agent = Agent(tools=tools, weights="mock", stateless=False)
    tools.clear()
    constructor.assert_called_once_with(tools=[stok], weights="mock", stateless=False)
    assert agent.schemas() == get_tools_schema([stok])
    assert agent.preview("iki artı iki kaç") == calls
    backend.run.assert_called_once_with("iki artı iki kaç", max_steps=0)
    assert agent.run("Kalem", strict=True) == backend.run.return_value
    backend.run.assert_called_with("Kalem", strict=True)
    assert create_agent(tools=[exchange], weights="mock") is backend


def test_default_agent_previews_normalized_calls(monkeypatch):
    backend = Mock()
    monkeypatch.setattr(needle, "Needle", Mock(return_value=backend))
    agent = Agent(weights="mock")
    assert agent.preview("altı çarpı yedi kaç") == [
        {"name": "calculate", "arguments": {"expression": "6 * 7"}}
    ]
    assert agent.run("altı çarpı yedi kaç")["results"][0]["result"] == 42
    backend.run.assert_not_called()


def test_duplicate_alias_rejected_before_model_load():
    @tool(name="kur")
    def other():
        return 1

    with pytest.raises(ValueError, match="kur"):
        Agent(tools=[exchange, other])


@pytest.mark.parametrize("kwargs", [{"name": " "}, {"description": ""}, {"triggers": "döviz"}])
def test_invalid_metadata(kwargs):
    with pytest.raises(ValueError):
        tool(**kwargs)(lambda: None)


def test_incompatible_signatures():
    async def async_fn():
        pass

    def positional(value, /):
        return value

    for fn in [async_fn, positional]:
        with pytest.raises(TypeError):
            tool(fn)
