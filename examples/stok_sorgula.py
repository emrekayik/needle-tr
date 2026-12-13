"""Tek bir özel aracı tanımlama, inceleme ve çalıştırma örneği."""

import argparse
import json

from needle_tr import create_agent
from needle_tr.tools import get_tools_schema

STOK = {"kalem": 12, "defter": 0, "silgi": 5}


def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    if not isinstance(urun, str) or not urun.strip():
        raise ValueError("Ürün adı gerekli.")
    ad = urun.strip().replace("İ", "i").replace("I", "ı").lower()
    if ad not in STOK:
        return {"urun": ad, "hata": "Ürün katalogda yok."}
    return {"urun": ad, "adet": STOK[ad]}


def sorgula(ajan, soru: str) -> dict:
    # İlk tahmini incele. Bu aşamada hiçbir Python aracı çalışmaz.
    yanit = ajan.run(soru, max_steps=0)
    cagrilar = yanit.get("function_calls")
    if not yanit.get("success") or not isinstance(cagrilar, list) or len(cagrilar) != 1:
        raise ValueError("Tek bir ürün belirtin. Örneğin 'Stok sorgula: Kalem'.")
    cagri = cagrilar[0]
    if not isinstance(cagri, dict) or cagri.get("name") != "stok_sorgula":
        raise ValueError("Beklenmeyen araç.")
    args = cagri.get("arguments")
    if not isinstance(args, dict) or set(args) != {"urun"}:
        raise ValueError("Yalnızca urun parametresi bekleniyor.")
    return stok_sorgula(**args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("soru", nargs="?", default="Stok sorgula: Kalem")
    parser.add_argument("--schema", action="store_true", help="Modeli yüklemeden araç şemasını yazdır")
    parser.add_argument("--weights", help="Yerel .cact dosyası")
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(get_tools_schema([stok_sorgula]), ensure_ascii=False, indent=2))
        return
    ajan = create_agent(tools=[stok_sorgula], weights=args.weights)
    try:
        sonuc = sorgula(ajan, args.soru)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(sonuc, ensure_ascii=False))


if __name__ == "__main__":
    main()
