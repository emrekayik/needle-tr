"""Build balanced Turkish single-turn training examples without test prompts."""
import argparse
import json
import random
from pathlib import Path

from needle_tr.tools import get_needle_tools_schema


def examples(with_reasoning=True):
    rng = random.Random(71)
    tools = get_needle_tools_schema()
    rows = []

    def add(query, name=None, **args):
        calls = [{"name": name, "arguments": args}] if name else []
        example = dict(query=query, tools=tools, answers=calls)
        if with_reasoning:
            example["reasoning"] = (
                "; ".join(f"'{v}' -> {k}" for k, v in args.items())
                if name else "No tool needed."
            )
        rows.append(example)

    cities = "Antalya Konya İzmir Sinop Bolu Yozgat Edirne Balıkesir Ordu Muğla Adana Samsun".split()
    for i in range(48):
        city = cities[(i * 5 + 5 * (i // 12)) % 12]
        query = [
            "{} için bugün yağış bekleniyor mu?", "{} hava tahmini nedir?",
            "Şimdi {} kaç derece?", "{} için sıcaklığı göster.",
            "{} tarafında yağmur yağıyor mu?", "Bugün {} nasıl, hava soğuk mu?",
            "Hava nasıl acaba, {} için bak.", "{} şehrinin hava durumunu öğren.",
            "{} için anlık hava raporu verir misin?", "{} civarı güneşli mi?",
            "Şu an {} için hava nasıl?", "{} sıcaklık değerini getir."
        ][i % 12].format(city)
        add(query, "get_weather", city=city)

    for i in range(48):
        name, suffix = [("Berk", "e"), ("Aylin", "e"), ("Kerem", "e"), ("Arda", "ya"),
                        ("Naz", "a"), ("Ayşe", "ye"), ("Burak", "a"), ("Cem", "e")][i % 8]
        message = ["Kapı açık", "Geç kalacağım", "Market kapalı", "Yemek hazır",
                   "Beni ara", "Yarın görüşelim", "Otobüse bindim", "Geldik",
                   "Neredesin?", "Tamamdır", "İş bitti", "Biraz geciktim"][(i * 5 + 5 * (i // 12)) % 12]
        query = [
            "{}'{} mesaj yolla: {}", "{}'{} '{}' diye yaz.", "{}'{} '{}' mesajını ilet.",
            "{}'{} yazabilir misin: {}", "{}'{} '{}' de.", "{}'{} haber ver: {}",
            "{}'{} '{}' diye mesaj atar mısın?", "{}'{} '{}' yaz.",
            "{}'{} şu mesajı gönder: {}", "{}'{} '{}' ilet lütfen.",
            "{}'{} '{}' diye haber yolla.", "{}'{} mesaj gönder: {}"
        ][i % 12].format(name, suffix, message)
        add(query, "send_message", recipient=name, message=message)

    for i in range(48):
        time = f"{rng.randrange(24):02}:{rng.randrange(60):02}"
        if i % 8 == 7:
            label = rng.choice(["İlaç", "Ders", "Koşu", "Yemek"])
            add(f"{time} için {label} adlı alarmı kur.", "set_alarm", time=time, label=label)
            continue
        query = [
            "Alarmı {} olarak ayarla.", "Saat {} olunca uyandır.", "{} için alarm ekler misin?",
            "Alarm koy, saat {}.", "{} için bir alarm ayarla.", "Uyandırma saati {} olsun.",
            "{} alarm kur lütfen.", "Saati {} olan bir alarm kur.", "{} için alarm istiyorum.",
            "Beni uyandır, saat {}.", "Saat {} için alarm çalsın.", "Alarm kurar mısın, {}?"
        ][i % 12].format(time)
        add(query, "set_alarm", time=time)

    for i in range(48):
        a, b = rng.randrange(10, 400), rng.randrange(2, 39)
        expr = f"{a} {rng.choice('+-*/')} {b}"
        if i % 7 == 0:
            expr = f"({expr}) * 3"
        query = ["{} sonucu kaçtır?", "{} işlemini hesapla.", "{} kaç eder acaba?",
                 "Hesapla: {}", "{} kaç yapar?", "{} sonucunu bulur musun?",
                 "{} işleminin değeri nedir?", "Bana {} hesapla.", "{} ne yapıyor?",
                 "İşlem şu: {}", "{} kaçtır?", "{} sonucunu göster."][i % 12].format(expr)
        add(query, "calculate", expression=expr)

    for query in [
        "Merhaba arkadaşım", "Selam, nasılsın?", "İyi geceler.", "Sağ ol, teşekkürler!",
        "Neler yapabilirsin?", "Günün güzel geçsin.", "Kendini tanıtır mısın?", "Hoşça kal!",
        "Bir masal uydur.", "Kısa bir şiir yaz.", "Komik bir şeyler anlat.", "Bana bir soru sor.",
        "Hangi kitapları seversin?", "Film tavsiye et.", "Beni biraz neşelendir.", "Sence müzik nedir?",
        "İzmir hangi bölgededir?", "Bolu'nun nüfusu kaçtır?", "Konya ne zaman kuruldu?", "Adana'da neler yenir?",
        "Hava kelimesini İngilizceye çevir.", "Hava basıncı nedir?", "Yağmur nasıl oluşur?", "Hava durumuna bakma.",
        "Alarm istemiyorum.", "Şimdi alarm ayarlama.", "Saat 07:00 için alarm kurmanı istemem.", "Alarm kurmayı bırak.",
        "Alarm sesi nasıl oluşur?", "Alarm ne demek?", "Saatin icadını anlat.", "Alarmım zaten kurulu.",
        "Mesaj atma.", "Ayşe'ye hiçbir şey yazma.", "Bu mesajı iletmeni istemiyorum.", "Kimseye mesaj yollama.",
        "Mesaj ne anlama gelir?", "Bir mesaj taslağı hazırla.", "Kısa mesajın tarihi nedir?", "Mesaj yazmayı öğret.",
        "Sakın hesaplama.", "Bu işlemi çözme.", "Çarpma nasıl öğrenilir?", "Hesap makinesini kim buldu?",
        "Matematik nedir?", "Ders çalışma önerin var mı?", "Bir sayı tahmin et.", "Toplama işlemini anlat."
    ]:
        add(query)
    rng.shuffle(rows)
    assert len({r["query"].casefold() for r in rows}) == len(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    path = Path("models/tr-v2" if args.plain else "models/tr-v3") / "train.jsonl"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in examples(not args.plain)), encoding="utf-8")
