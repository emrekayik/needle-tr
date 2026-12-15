import hashlib
import sys
from pathlib import Path
from unittest.mock import Mock

import huggingface_hub
import pytest

from needle_tr import cli, get_weights_path, models


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setenv("NEEDLE_TR_HOME", str(tmp_path))
    monkeypatch.delenv("NEEDLE_TR_WEIGHTS", raising=False)
    for name, model in models.MODELS.items():
        monkeypatch.setitem(models.MODELS, name, models.Model(
            model.filename, model.revision, len(name), hashlib.sha256(name.encode()).hexdigest()
        ))

    def download(*, repo_id, filename, revision, local_dir):
        assert repo_id == "emrekayik/needle-tr"
        name = next(key for key, value in models.MODELS.items() if value.filename == filename)
        assert revision == models.MODELS[name].revision
        path = Path(local_dir) / filename
        path.write_text(name)
        return str(path)

    mock = Mock(side_effect=download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", mock)
    return mock


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["needle-tr", "models", *args])
    cli.main()


def test_lifecycle(hub, monkeypatch, capsys):
    initial = models.local_weights()
    command(monkeypatch, "list")
    command(monkeypatch, "info", "lite")
    assert models.MODELS["lite"].sha256 in capsys.readouterr().out
    hub.assert_not_called()
    command(monkeypatch, "pull", "lite")
    command(monkeypatch, "pull", "lite")
    assert hub.call_count == 1
    assert models.selected() == "auto"
    command(monkeypatch, "use", "lite")
    assert get_weights_path() == str(models.model_path("lite"))
    command(monkeypatch, "info")
    assert str(models.model_path("lite")) in capsys.readouterr().out
    command(monkeypatch, "pull", "standard")
    command(monkeypatch, "use", "standard")
    command(monkeypatch, "remove", "lite")
    assert models.selected() == "standard"
    assert not models.model_path("lite").exists()
    command(monkeypatch, "remove", "standard")
    assert models.selected() == "auto"
    assert models.local_weights() == initial


def test_override_and_reset(hub, monkeypatch, tmp_path):
    custom = tmp_path / "custom.cact"
    custom.write_bytes(b"custom")
    models.pull("lite")
    models.use("lite")
    monkeypatch.setenv("NEEDLE_TR_WEIGHTS", str(custom))
    assert get_weights_path() == str(custom)
    command(monkeypatch, "use", "auto")
    assert models.selected() == "auto"
    assert models.model_path("lite").exists()
    models.remove("lite")
    assert custom.read_bytes() == b"custom"


def test_bad_download_and_missing_selection(hub, monkeypatch):
    path = models.pull("lite")
    models.use("lite")
    with pytest.raises(SystemExit, match="pull standard"):
        command(monkeypatch, "use", "standard")
    assert models.selected() == "lite"
    path.write_bytes(b"xxxx")
    with pytest.raises(ValueError, match="pull lite"):
        get_weights_path()
    hub.side_effect = lambda **kwargs: str(path)
    with pytest.raises(SystemExit, match="SHA-256"):
        command(monkeypatch, "pull", "lite")
    assert path.read_bytes() == b"xxxx"
    hub.side_effect = OSError("offline")
    with pytest.raises(SystemExit, match="offline"):
        command(monkeypatch, "pull", "lite")
    assert path.read_bytes() == b"xxxx"
    models.remove("lite")
    assert models.selected() == "auto"


def test_unknown_options_never_remove_files(hub, monkeypatch):
    path = models.pull("lite")
    for args in [("remove", "lite", "--dry-run"), ("remove", "../lite"), ("remove", "auto")]:
        with pytest.raises(SystemExit):
            command(monkeypatch, *args)
        assert path.exists()
