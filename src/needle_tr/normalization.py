"""Parse complete Turkish requests for the built-in calculator and alarm."""

import re

_FOLD = str.maketrans("çğıöşü", "cgiosu")
_ONES = "sifir bir iki uc dort bes alti yedi sekiz dokuz".split()
_TENS = "on yirmi otuz kirk elli altmis yetmis seksen doksan".split()
_OPERATORS = {"arti": "+", "eksi": "-", "carpi": "*", "bolu": "/"}


def _number(text: str) -> int | None:
    """Read one non-negative integer. Written numbers stop at 999."""
    if re.fullmatch(r"[0-9]{1,9}", text):
        return int(text)
    words = text.split()
    if words == ["sifir"]:
        return 0
    value = 0
    if words[:1] == ["yuz"]:
        value, words = 100, words[1:]
    elif len(words) >= 2 and words[0] in _ONES[2:] and words[1] == "yuz":
        value, words = 100 * _ONES.index(words[0]), words[2:]
    if words and words[0] in _TENS:
        value += 10 * (_TENS.index(words.pop(0)) + 1)
    if words and words[0] in _ONES[1:]:
        value += _ONES.index(words.pop(0))
    return value if value and not words else None


def _calculation(text: str) -> str | None:
    match = re.fullmatch(r"(.+?) (?:kac(?: eder| yapar)?|hesapla|ne kadar)", text)
    if not match:
        return None
    body = match[1]
    if " yuzde " in body:
        left, right = body.split(" yuzde ", 1)
        # ellinin, yüzün, kırkın, dördün, 250'nin
        left = re.sub(r"'?n?[iu]n$", "", left)
        left = re.sub(r"dord$", "dort", left)
        base = _number(left)
        percent = _number(right)
        for suffix in (r"'?[iu]$", r"'?s[iu]$"):
            if percent is None:
                stem = re.sub(suffix, "", right)
                percent = _number(re.sub(r"dord$", "dort", stem))
        if base is not None and percent is not None:
            return f"{base} * {percent} / 100"
    match = re.fullmatch(r"(.+?) (arti|eksi|carpi|bolu) (.+)", body)
    if match:
        a, b = _number(match[1]), _number(match[3])
        if a is not None and b is not None:
            return f"{a} {_OPERATORS[match[2]]} {b}"
    return None


def _alarm(text: str) -> dict | None:
    match = re.fullmatch(
        r"(?:(bugun|yarin) )?(?:(sabah|aksam|ogle(?:den sonra)?) )?"
        r"(?:saat )?(.+?)(?: icin)? (?:bir )?alarm (?:kur|kursana|kurar misin|ayarla)",
        text,
    )
    if not match:
        return None
    day, period, clock = match.groups()
    clock = re.sub(r"'?y?[ae]$", "", clock)
    clock = re.sub(r"dord$", "dort", clock)
    numeric = re.fullmatch(r"([0-9]{1,2})[:.]([0-9]{2})", clock)
    if numeric:
        hour, minute = map(int, numeric.groups())
    else:
        half = clock.endswith((" bucuk", " bucug"))
        hour = _number(clock.rsplit(" ", 1)[0] if half else clock)
        minute = 30 if half else 0
    if hour is None or hour > 23 or minute > 59:
        return None
    if period == "sabah" and hour >= 12:
        return None
    if period in ("aksam", "ogle", "ogleden sonra"):
        if hour == 0 or (7 <= hour <= 11 and period != "aksam"):
            return None
        if hour < 12:
            hour += 12
    result = {"time": f"{hour:02d}:{minute:02d}"}
    if day:
        # The built-in alarm is a simulation with no date field.
        result["label"] = {"bugun": "Bugün", "yarin": "Yarın"}[day]
    return result


def parse_turkish_command(query: str) -> dict | None:
    """Return a proposed built-in call, leaving unsupported input untouched."""
    if len(query) > 256:
        return None
    text = " ".join(query.lower().replace("i\u0307", "i").translate(_FOLD).split())
    text = text.replace("’", "'").removeprefix("lutfen ").rstrip("?.!")
    if " alarm " in text:
        args = _alarm(text)
        if args:
            return {"name": "set_alarm", "arguments": args}
    expression = _calculation(text)
    if expression:
        return {"name": "calculate", "arguments": {"expression": expression}}
    return None
