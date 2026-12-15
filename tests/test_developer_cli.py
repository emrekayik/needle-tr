import io
import runpy
import sys
from importlib import metadata
from unittest.mock import Mock

import pytest

import needle_tr
from needle_tr import cli, developer_cli


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["needle-tr", *args])
    cli.main()


def test_new_project_and_registration(monkeypatch, tmp_path):
    root = tmp_path / "new project"
    invoke(monkeypatch, "init", str(root))
    invoke(monkeypatch, "add-tool", "fiyat_sorgula", "--directory", str(root))
    monkeypatch.syspath_prepend(str(root))
    agent = Mock()
    agent.return_value.preview.return_value = []
    monkeypatch.setattr(needle_tr, "Agent", agent)
    monkeypatch.setattr(sys, "argv", ["app.py", "Stok sorgula: Kalem"])
    previous = set(sys.modules)
    try:
        runpy.run_path(str(root / "app.py"), run_name="__main__")
        added, stock = agent.call_args.kwargs["tools"]
        assert added("test") == {"metin": "test"}
        assert stock("kalem") == {"urun": "kalem", "adet": 12}
        agent.return_value.preview.assert_called_once_with("Stok sorgula: Kalem")
    finally:
        for key in set(sys.modules) - previous:
            if key == "araclar" or key.startswith("araclar."):
                sys.modules.pop(key)


def test_no_overwrites(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("existing")
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "init")
    assert not (tmp_path / "app.py").exists()
    assert requirements.read_text() == "existing"
    invoke(monkeypatch, "init", "demo")
    monkeypatch.chdir(tmp_path / "demo")
    invoke(monkeypatch, "add-tool", "fiyat")
    tool = tmp_path / "demo/araclar/fiyat.py"
    tool.write_text("edited")
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "add-tool", "fiyat")
    assert tool.read_text() == "edited"


@pytest.mark.parametrize("name", ["../x", "class", "123", "__init__", "bir-iki"])
def test_reject_invalid_name(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    invoke(monkeypatch, "init")
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "add-tool", name)
    assert sorted(p.name for p in (tmp_path / "araclar").iterdir()) == ["__init__.py", "stok_sorgula.py"]


def test_chat_preview_and_eof(monkeypatch, capsys):
    agent = Mock()
    agent.return_value.schemas.return_value = [{"name": "hesap"}]
    agent.return_value.preview.return_value = [{"name": "hesap"}]
    monkeypatch.setattr(developer_cli, "Agent", agent)
    monkeypatch.setattr(sys, "stdin", io.StringIO("/tools\n\naltı artı üç kaç\n"))
    invoke(monkeypatch, "chat", "--preview")
    agent.return_value.preview.assert_called_once_with("altı artı üç kaç")
    agent.return_value.run.assert_not_called()
    assert "hesap" in capsys.readouterr().out


def test_chat_run(monkeypatch, capsys):
    agent = Mock()
    agent.return_value.run.return_value = {"results": [{"result": 42}]}
    monkeypatch.setattr(developer_cli, "Agent", agent)
    monkeypatch.setattr(sys, "stdin", io.StringIO("6 * 7 hesapla\n/exit\nsonra\n"))
    invoke(monkeypatch, "chat")
    agent.return_value.run.assert_called_once_with("6 * 7 hesapla")
    assert "42" in capsys.readouterr().out


def test_doctor_offline(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("NEEDLE_TR_HOME", str(tmp_path))
    monkeypatch.delenv("NEEDLE_TR_WEIGHTS", raising=False)
    monkeypatch.setattr(developer_cli.models, "local_weights", lambda: None)
    invoke(monkeypatch, "doctor")
    assert "Yerel ağırlık bulunamadı" in capsys.readouterr().out
    monkeypatch.setenv("NEEDLE_TR_WEIGHTS", str(tmp_path / "missing.cact"))
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "doctor")
    assert "NEEDLE_TR_WEIGHTS" in capsys.readouterr().err


def test_versions(monkeypatch, capsys):
    invoke(monkeypatch, "version")
    version = capsys.readouterr().out
    assert metadata.version("needle-tr") in version
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, "--version")
    assert exc.value.code == 0
    assert capsys.readouterr().out == version
