"""Versioned Needle-TR weights managed independently of project checkpoints."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "emrekayik/needle-tr"


@dataclass(frozen=True)
class Model:
    filename: str
    revision: str
    size: int
    sha256: str


MODELS = {
    "standard": Model(
        "needle3-tr.cact", "v1.2.0", 63437076,
        "9029186908d0272be018964d898efcbd8fb7e6ef341ad6ffc01028eaad169806",
    ),
    "lite": Model(
        "needle3-tr-lite.cact", "lite-v1.2.0", 54498260,
        "4a47946e2278649bb6e74a434e688e08b93fa09cdbae74710a514eaf95e61aad",
    ),
}


def directory() -> Path:
    home = os.getenv("NEEDLE_TR_HOME") or "~/.cache/needle-tr"
    return Path(home).expanduser().resolve() / "models"


def model_path(name: str) -> Path:
    return directory() / MODELS[name].revision / MODELS[name].filename


def selected() -> str:
    config = directory() / "selected"
    try:
        name = config.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "auto"
    if name not in MODELS:
        raise ValueError("Geçersiz model seçimi. 'needle-tr models use auto' ile sıfırlayın.")
    return name


def verified(path: Path, model: Model) -> bool:
    if not path.is_file() or path.stat().st_size != model.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == model.sha256


def require_model(name: str) -> Path:
    path = model_path(name)
    if not verified(path, MODELS[name]):
        raise ValueError(f"{name} eksik veya bozuk. 'needle-tr models pull {name}' çalıştırın.")
    return path


def pull(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    model = MODELS[name]
    path = model_path(name)
    if verified(path, model):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the same filesystem. A failed download never replaces a local file.
    with TemporaryDirectory(dir=path.parent) as tmp:
        try:
            downloaded = hf_hub_download(
                repo_id=REPO, filename=model.filename, revision=model.revision, local_dir=tmp
            )
        except Exception as exc:
            raise RuntimeError(f"{name} indirilemedi: {exc}") from exc
        source = Path(downloaded)
        if not verified(source, model):
            raise ValueError(f"{name} boyut veya SHA-256 doğrulaması başarısız.")
        source.replace(path)
    return path


def use(name: str) -> None:
    config = directory() / "selected"
    if name == "auto":
        config.unlink(missing_ok=True)
        return
    require_model(name)
    with TemporaryDirectory(dir=directory()) as tmp:
        staged = Path(tmp) / "selected"
        staged.write_text(name + "\n", encoding="utf-8")
        staged.replace(config)


def remove(name: str) -> None:
    path = model_path(name)
    if not path.exists() and not path.is_symlink():
        raise ValueError(f"{name} kurulu değil.")
    active = selected() == name
    path.unlink()
    if active:
        use("auto")


def local_weights() -> Path | None:
    override = os.getenv("NEEDLE_TR_WEIGHTS")
    if override and Path(override).expanduser().is_file():
        return Path(override).expanduser().resolve()
    name = selected()
    if name != "auto":
        return require_model(name)
    candidates = [
        Path("models/needle3-tr.cact"),
        Path("needle3-tr.cact"),
        Path(__file__).parent / "needle3-tr.cact",
        Path(__file__).resolve().parents[2] / "models" / "needle3-tr.cact",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if os.getenv("NEEDLE_HF_REPO", REPO) == REPO and model_path("standard").exists():
        return require_model("standard")
    return None


def describe(name: str) -> str:
    model = MODELS[name]
    path = model_path(name)
    status = "kurulu" if verified(path, model) else ("bozuk" if path.exists() else "kurulu değil")
    return f"{name:<9} {model.revision:<13} {model.size / 1e6:.1f} MB  {status}"
