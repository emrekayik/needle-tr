from unittest.mock import Mock

import pytest

import needle_tr
from needle_tr import _TurkishAgentProxy, parse_turkish_command


@pytest.mark.parametrize("query,expected", [
    ("yarin sabah yedi bucuga alarm kursana", {"time": "07:30", "label": "Yarın"}),
    ("YARIN SABAH YEDİ BUÇUĞA ALARM KUR!", {"time": "07:30", "label": "Yarın"}),
    ("BuGün akşam altıya alarm kur", {"time": "18:00", "label": "Bugün"}),
    ("saat dörde alarm kurar mısın?", {"time": "04:00"}),
    ("saat yirmi bire alarm kur", {"time": "21:00"}),
    ("Lütfen 09.45’e bir alarm ayarla", {"time": "09:45"}),
    ("öğleden sonra iki buçuk için alarm kur", {"time": "14:30"}),
    ("saat 00:00 için alarm kur", {"time": "00:00"}),
])
def test_alarm(query, expected):
    assert parse_turkish_command(query) == {"name": "set_alarm", "arguments": expected}


@pytest.mark.parametrize("query,result", [
    ("iki yüz ellinin yüzde on sekizi kaç?", 45),
    ("iki yuz ellinin yuzde on sekizi kac", 45),
    ("yüzün yüzde beşi kaç", 5),
    ("250'nin yüzde 20'si kaç", 50),
    ("yüzün yüzde dördü ne kadar", 4),
    ("yüzün yüzde altısı kaç", 6),
    ("YİRMİ ÜÇ ARTI ON DÖRT KAÇ EDER?", 37),
    ("otuz iki eksi kırk kaç yapar", -8),
    ("dokuz yüz doksan dokuz çarpı 2 hesapla", 1998),
    ("kırk iki bölü yedi kaç", 6),
])
def test_calculation(query, result):
    assert _TurkishAgentProxy(None).run(query)["results"][0]["result"] == result


@pytest.mark.parametrize("query", [
    "Ayşe'ye 'yarın yedi buçuğa alarm kur' yaz",
    "Ece'ye mesaj at: iki artı iki kaç?",
    "Saat 07:00 için alarm kurma", "25:00 için alarm kur", "23:60 alarm kur",
    "sabah 15:00 için alarm kur", "iki üç artı dört kaç", "bir artı iki çarpı üç kaç",
    "Hava durumu nasıl?", "   Merhaba!  ", "on beş dakika sonra alarm kur",
])
def test_pass_through(query):
    delegate = Mock()
    assert parse_turkish_command(query) is None
    _TurkishAgentProxy(delegate).run(query, max_steps=0)
    delegate.run.assert_called_once_with(query, max_steps=0)


def test_preview_does_not_execute(monkeypatch):
    alarm = Mock()
    monkeypatch.setattr(needle_tr, "set_alarm", alarm)
    response = _TurkishAgentProxy(None).run("akşam yediye alarm kur", max_steps=0)
    assert response["results"] == []
    assert response["function_calls"] == [{"name": "set_alarm", "arguments": {"time": "19:00"}}]
    alarm.assert_not_called()


def test_raw_model_and_custom_tools_skip_rules(monkeypatch):
    import needle
    model = Mock()
    monkeypatch.setattr(needle, "Needle", Mock(return_value=model))
    assert needle_tr.create_agent(shortcuts=False, weights="test") is model
    assert needle_tr.create_agent(tools=[needle_tr.calculate], weights="test") is model
