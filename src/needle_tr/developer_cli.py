"""Project scaffolding, interactive queries and offline diagnostics."""

from __future__ import annotations

import json
import keyword
import os
import platform
from importlib import metadata
from pathlib import Path

from . import Agent, models

_APP = '''"""Run this project to preview a tool call without executing it."""
import json
import sys
from importlib import import_module
from pathlib import Path

from needle_tr import Agent


def main():
    tools = []
    for path in sorted(Path(__file__).with_name("araclar").glob("*.py")):
        if not path.name.startswith("_"):
            module = import_module(f"araclar.{path.stem}")
            tools.append(getattr(module, path.stem))

    agent = Agent(tools=tools)
    query = " ".join(sys.argv[1:]) or input("Sorgu> ")
    print(json.dumps(agent.preview(query), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''

_STOCK = '''from needle_tr import tool


@tool
def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    stok = {"kalem": 12, "defter": 0}
    return {"urun": urun, "adet": stok.get(urun.strip().lower())}
'''

_TEMPLATE = '''from needle_tr import tool


@tool
def {name}(metin: str) -> dict:
    """Verilen metni geri döndürür."""
    # Açıklamayı, parametreleri ve gövdeyi kendi işleminize göre değiştirin.
    return {{"metin": metin}}
'''


def _create_files(root, files):
    for relative in files:
        target = root / relative
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Mevcut dosya korunuyor: {target}")
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(content)


def init(args):
    root = args.directory.expanduser()
    if (root / "araclar").is_symlink():
        raise ValueError("araclar dizini sembolik bağlantı olamaz.")
    _create_files(root, {
        "app.py": _APP,
        "araclar/__init__.py": "",
        "araclar/stok_sorgula.py": _STOCK,
        "requirements.txt": "needle-tr>=1.3.0,<2\n",
    })
    print(f"Proje oluşturuldu: {root.resolve()}")
    print('Proje dizininde çalıştırın: python app.py "Stok sorgula: Kalem"')


def add_tool(args):
    name = args.name
    if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
        raise ValueError("Geçerli bir Python fonksiyon adı seçin (ör. fiyat_sorgula).")
    directory = args.directory.expanduser() / "araclar"
    if directory.is_symlink() or not (directory / "__init__.py").is_file():
        raise ValueError("Proje bulunamadı. Önce 'needle-tr init' çalıştırın.")
    _create_files(directory, {f"{name}.py": _TEMPLATE.format(name=name)})
    print(f"Araç şablonu oluşturuldu: {directory / (name + '.py')}")


def chat(args):
    if args.weights and not args.weights.is_file():
        raise FileNotFoundError(f"Ağırlık dosyası bulunamadı: {args.weights}")
    agent = Agent(weights=str(args.weights) if args.weights else None)
    print("Her sorgu bağımsızdır. /tools araçları gösterir, /exit çıkış yapar.")
    try:
        while True:
            query = input("needle> ").strip()
            if query in ("/exit", "/quit"):
                break
            if not query:
                continue
            if query == "/tools":
                print(", ".join(schema["name"] for schema in agent.schemas()))
                continue
            if args.preview:
                result = agent.preview(query)
            else:
                response = agent.run(query)
                result = response.get("error") or response.get("results", response)
            print(json.dumps(result, ensure_ascii=False))
    except (EOFError, KeyboardInterrupt):
        print()


def doctor(args):
    print(f"Python {platform.python_version()} • {platform.system()} {platform.machine()}")
    errors = []
    for package in ("needle-tr", "cactus-needle", "huggingface-hub"):
        try:
            print(f"{package} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            errors.append(f"{package} kurulu değil")
    override = os.getenv("NEEDLE_TR_WEIGHTS")
    if override and not Path(override).expanduser().is_file():
        errors.append(f"NEEDLE_TR_WEIGHTS dosyası bulunamadı: {override}")
    print(f"Model dizini: {models.directory()}")
    for name in models.MODELS:
        print(models.describe(name))
    print(f"Seçim: {models.selected()}")
    weights = models.local_weights()
    if weights:
        print(f"Etkin dosya: {weights}")
        if not weights.stat().st_size:
            errors.append("Ağırlık dosyası boş")
    else:
        print("Yerel ağırlık bulunamadı. İlk kullanımda Hugging Face kontrol edilir.")
    if errors:
        raise ValueError("\n".join(errors))


def version_text():
    try:
        return "needle-tr " + metadata.version("needle-tr")
    except metadata.PackageNotFoundError:
        return "needle-tr (kaynak kodu)"


def version(args):
    print(version_text())


def register(parser, subparsers):
    parser.add_argument("--version", action="version", version=version_text())
    subparsers.add_parser("version", help="Kurulu paket sürümünü göster").set_defaults(func=version)
    subparsers.add_parser("doctor", help="Kurulumu çevrimdışı denetle").set_defaults(func=doctor)
    project = subparsers.add_parser("init", help="Örnek araç içeren proje oluştur")
    project.add_argument("directory", nargs="?", type=Path, default=Path("."))
    project.set_defaults(func=init)
    tool = subparsers.add_parser("add-tool", help="Projeye araç şablonu ekle")
    tool.add_argument("name", help="Python fonksiyon adı")
    tool.add_argument("--directory", type=Path, default=Path("."), help="Proje dizini")
    tool.set_defaults(func=add_tool)
    shell = subparsers.add_parser("chat", help="Yerleşik araçları etkileşimli kullan")
    shell.add_argument("--weights", type=Path, help="Yerel .cact dosyası")
    shell.add_argument("--preview", action="store_true", help="Çalıştırmadan çağrıları göster")
    shell.set_defaults(func=chat)
