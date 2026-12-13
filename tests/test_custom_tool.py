from unittest.mock import Mock

import pytest

from examples.stok_sorgula import sorgula, stok_sorgula
from needle_tr.tools import get_tools_schema


def test_stock_and_schema():
    schema, = get_tools_schema([stok_sorgula])
    assert schema["name"] == "stok_sorgula"
    assert schema["parameters"]["required"] == ["urun"]
    assert schema["parameters"]["properties"]["urun"]["type"] == "string"
    assert stok_sorgula(" SİLGİ ")["adet"] == 5
    assert stok_sorgula("Defter")["adet"] == 0
    assert "hata" in stok_sorgula("Cetvel")


CALL = {"name": "stok_sorgula", "arguments": {"urun": "Kalem"}}


def test_stock_preview():
    agent = Mock()
    agent.run.return_value = {"success": True, "function_calls": [CALL]}
    assert sorgula(agent, "Stok sorgula: Kalem") == {"urun": "kalem", "adet": 12}
    agent.run.assert_called_once_with("Stok sorgula: Kalem", max_steps=0)


@pytest.mark.parametrize("calls", [
    [], [CALL, CALL], [None], [dict(CALL, name="other")],
    [dict(CALL, arguments={"urun": "Kalem", "adet": 1})],
    [dict(CALL, arguments={"urun": ""})],
    [dict(CALL, arguments={"urun": 10})],
])
def test_invalid_stock_calls(calls):
    agent = Mock()
    agent.run.return_value = {"success": True, "function_calls": calls}
    with pytest.raises(ValueError):
        sorgula(agent, "Stok sorgula: Kalem")
