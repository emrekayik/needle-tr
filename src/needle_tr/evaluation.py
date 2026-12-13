"""Handwritten Turkish evaluation queries, kept separate from training templates."""

WEATHER = [
    ("Eskişehir'e gideceğim, hava nasıl orada?", "Eskişehir"),
    ("Şu anda Rize'de yağış var mı?", "Rize"),
    ("Ankara için güncel hava bilgisini getirir misin?", "Ankara"),
    ("Mersin kaç derece şu an?", "Mersin"),
    ("Bana Sivas'ın havasını söyler misin?", "Sivas"),
    ("Hava durumu Ankara nasıl?", "Ankara"),
    ("Kars'ta dışarısı soğuk mu?", "Kars"),
    ("Bugün Bursa'da hava açık mı acaba?", "Bursa"),
    ("Aydın için sıcaklık bilgisi lazım.", "Aydın"),
    ("Van'daki hava durumuna bir bak.", "Van"),
]
MESSAGES = [
    ("Deniz'e 'Vapurdayım' diye yazabilir misin?", "Deniz", "Vapurdayım"),
    ("Ece'ye mesaj at: Anahtar bende", "Ece", "Anahtar bende"),
    ("Okan'a 'Yoldayız' yaz lütfen.", "Okan", "Yoldayız"),
    ("Can'a şu mesajı ilet: Beni bekleme", "Can", "Beni bekleme"),
    ("Annem'e 'Eve vardım' diye mesaj yolla.", "Annem", "Eve vardım"),
    ("Selin'e 'Biletler hazır' mesajını gönderir misin?", "Selin", "Biletler hazır"),
    ("Mert'e yaz: Sonra ararım", "Mert", "Sonra ararım"),
    ("Seda'ya 'Çay demlendi' diye haber ver.", "Seda", "Çay demlendi"),
    ("Elif'e 'Dosya geldi mi?' mesajını at.", "Elif", "Dosya geldi mi?"),
    ("Umut'a 'Saat beşte buluşalım' diye mesaj gönder.", "Umut", "Saat beşte buluşalım"),
]
ALARMS = [
    ("Beni saat 06:17'de uyandırır mısın?", "06:17"),
    ("Sabah 08:12'ye bir alarm koy.", "08:12"),
    ("Alarmımı 13:47'ye ayarla lütfen.", "13:47"),
    ("Saat 17:55 olunca alarm çalsın.", "17:55"),
    ("09:23'e alarm kurabilir misin?", "09:23"),
    ("Gece 23:41 için bir alarm istiyorum.", "23:41"),
    ("Lütfen 05:52'de beni uyandır.", "05:52"),
    ("Bir alarm ekle, saati 11:37 olsun.", "11:37"),
    ("14:09 için alarm lazım.", "14:09"),
    ("Saat 19:26'ya alarm koyar mısın?", "19:26"),
]
CALCULATIONS = [
    ("73 + 28 toplamını bul.", "73 + 28"),
    ("144 / 12 sonucunu ver.", "144 / 12"),
    ("81 - 46 kaç yapıyor?", "81 - 46"),
    ("67 * 9 hesapla", "67 * 9"),
    ("(18 + 7) * 6 kaç eder?", "(18 + 7) * 6"),
    ("Lütfen 321 - 99 hesapla", "321 - 99"),
    ("98 / 7 kaç eder?", "98 / 7"),
    ("Şunu hesapla: 47 * 13", "47 * 13"),
    ("1200 + 57 işlemini yapar mısın?", "1200 + 57"),
    ("92 - 17 sonucunu söyler misin?", "92 - 17"),
]
NO_TOOL = [
    "Alarmın tarihini anlatabilir misin?", "Bugün hiç mesaj göndermek istemiyorum.",
    "Hava sözcüğüyle bir cümle kur.", "Bana kısa bir bilmece sor.",
    "Mesajımı henüz gönderme.", "Matematiği nasıl daha iyi öğrenirim?",
    "Ankara'nın eski adı nedir?", "Yarın için alarm kurma.",
    "Hesap makinesi ne işe yarar?", "Görüşürüz, kendine iyi bak.",
]


def evaluation_cases():
    def case(query, name=None, **arguments):
        return dict(query=query, expected_tool=name, expected_args=arguments)

    return [
        *(case(q, "get_weather", city=c) for q, c in WEATHER),
        *(case(q, "send_message", recipient=r, message=m) for q, r, m in MESSAGES),
        *(case(q, "set_alarm", time=t) for q, t in ALARMS),
        *(case(q, "calculate", expression=e) for q, e in CALCULATIONS),
        *(case(q) for q in NO_TOOL),
    ]
