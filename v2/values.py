"""Render spoken US English values while retaining surrounding text."""

import calendar
import re

_SMALL = """zero one two three four five six seven eight nine ten eleven twelve
thirteen fourteen fifteen sixteen seventeen eighteen nineteen""".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBERS = {word: n for n, word in enumerate(_SMALL)}
for value, tens in enumerate(_TENS, 2):
    _NUMBERS[tens] = value * 10
    for unit in range(1, 10):
        _NUMBERS[f"{tens} {_SMALL[unit]}"] = value * 10 + unit

_DAYS = {word: n for word, n in _NUMBERS.items() if 1 <= n <= 31}
_ORDINALS = """first second third fourth fifth sixth seventh eighth ninth tenth
eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth
nineteenth twentieth""".split()
_DAYS.update({word: n for n, word in enumerate(_ORDINALS, 1)})
_DAYS.update({f"twenty {word}": n for n, word in enumerate(_ORDINALS[:9], 21)})
_DAYS.update({"thirtieth": 30, "thirty first": 31})
_MONTHS = "January February March April May June July August September October November December".split()

_DIGITS = {**dict(zip(_SMALL, range(10))), "oh": 0}
_SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_MONTH = {name.lower(): i for i, name in enumerate(_MONTHS, 1)}
_PART = set(_SMALL + _TENS) | _SCALES.keys() | {"hundred", "point", "oh", "double", "triple"}
_COUNTS = set("copies messages contacts emails members accounts participants attendees requests packages tasks documents reports books products boxes devices people users customers orders sales items tickets files records employees students votes views downloads visitors pages units times".split())
_IDS = set("id pin code number extension zip passcode account serial reference confirmation ticket order".split())
_UNITS = {
    "miles per hour": "mph", "kilometers per hour": "km/h",
    "degree fahrenheit": "°F", "degrees fahrenheit": "°F",
    "degree celsius": "°C", "degrees celsius": "°C",
}
for symbol, names in {
    "kg": "kilogram kilograms kilos", "g": "gram grams", "mg": "milligram milligrams",
    "km": "kilometer kilometers", "m": "meter meters", "cm": "centimeter centimeters",
    "mm": "millimeter millimeters", "ft": "foot feet", "in": "inch inches",
    "lb": "pound pounds", "oz": "ounce ounces", "mi": "mile miles",
    "L": "liter liters", "mL": "milliliter milliliters",
    "GB": "gigabyte gigabytes", "MB": "megabyte megabytes",
}.items():
    _UNITS.update(dict.fromkeys(names.split(), symbol))

_TOKEN = re.compile(r"[ap]\.m\b|\w+|[^\s]", re.I)


def _lookup(w, i, table):
    pair = w[i] + " " + w[i + 1]
    if pair in table:
        return table[pair], i + 2
    if w[i] in table:
        return table[w[i]], i + 1
    return None, i


def _integer(w, i):
    total = 0
    limit = 10**15
    end = i
    while True:
        n, j = _lookup(w, i, _NUMBERS)
        if n is None or (not n and total):
            return (total or None), end
        if 1 <= n <= 9 and w[j] == "hundred":
            n *= 100
            j += 1
            rest, k = _lookup(w, j + (w[j] == "and"), _NUMBERS)
            if rest:
                n += rest
                j = k
        scale = _SCALES.get(w[j])
        if not scale or scale >= limit or not n:
            return total + n, j
        total += n * scale
        limit = scale
        end = j + 1
        i = end + (w[end] == "and")


def _year(w, i):
    high, j = _lookup(w, i, _NUMBERS)
    if high in (17, 18, 19, 20):
        low, k = _lookup(w, j + (w[j] == "oh"), _NUMBERS)
        if low and (low < 10) == (w[j] == "oh"):
            return high * 100 + low, k
        if w[j] == "hundred":
            return high * 100, j + 1
    n, j = _integer(w, i)
    if n and 1000 <= n < 3000:
        return n, j
    return None, i


def _date(w, i):
    month = _MONTH[w[i]]
    day, j = _lookup(w, i + 1 + (w[i + 1] == "the"), _DAYS)
    if not day:
        return None
    year, k = _year(w, j + (w[j] == ","))
    if day > calendar.monthrange(year or 2000, month)[1]:
        return None
    if w[j + (w[j] == ",")].isdigit() or (not year and w[j] in _DAYS):
        return None
    date = f"{_MONTHS[month - 1]} {day}"
    return (f"{date}, {year}", k) if year else (date, j)


def _time(w, i):
    hour = _NUMBERS.get(w[i])
    if not hour or hour > 12:
        return None
    j = i + 1
    leading = w[j] in ("oh", "zero")
    minute, k = _lookup(w, j + leading, _NUMBERS)
    if minute is not None:
        if minute >= 60 or (minute < 10) != leading:
            return None
        j = k
    period = w[j]
    if period in ("a", "p") and w[j + 1] == "m":
        period += "m"
        j += 1
    if period in ("am", "pm", "a.m", "p.m"):
        return f"{hour}:{minute or 0:02} {period if '.' in period else period.upper()}", j + 1
    if minute is not None and w[i-1] in ("at", "until", "by", "to", "from", "around"):
        if period in ("today", "tomorrow", "tonight", "on", "sharp", "this", "pacific", "eastern"):
            return f"{hour}:{minute:02}", j
    return None


def _identifier(w, i):
    digits = ""
    j = i
    while True:
        repeat = {"double": 2, "triple": 3}.get(w[j], 1)
        if repeat > 1:
            j += 1
        if w[j] not in _DIGITS:
            if repeat > 1:
                return None
            break
        digits += str(_DIGITS[w[j]]) * repeat
        j += 1
    cue = i - 1
    if w[cue] in ("is", ":", "was"):
        cue -= 1
    if w[cue - 1:cue + 1] == ["ending", "in"]:
        cue -= 2
    if len(digits) >= 2 and w[cue] in _IDS:
        return digits, j
    return None


def _quantity(w, i):
    signed = w[i] in ("minus", "negative")
    start = i + signed
    n, j = _integer(w, start)
    if n is None and w[j] != "point":
        return None
    value = f"{n or 0:,}"
    decimal = w[j] == "point"
    if decimal:
        j += 1
        if w[j] not in _DIGITS:
            return None
        value += "."
        while w[j] in _DIGITS:
            value += str(_DIGITS[w[j]])
            j += 1
    sign = "-" if signed else ""
    unit = w[j]
    if unit == "percent":
        return sign + value + "%", j + 1
    if w[j:j + 2] == ["per", "cent"]:
        return sign + value + "%", j + 2
    if decimal and unit in _SCALES:
        value += " " + unit
        j += 1
        unit = w[j]
    if unit in ("dollar", "dollars", "cent", "cents", "euro", "euros"):
        if unit.endswith("s") == (n == 1 and not decimal):
            return None
        if unit.startswith("cent"):
            return sign + value + "¢", j + 1
        j += 1
        cents, k = _integer(w, j + (w[j] == "and"))
        if cents is not None and w[k] in ("cent", "cents"):
            if decimal or cents >= 100 or (w[k] == "cent") != (cents == 1):
                return None
            value += f".{cents:02}"
            j = k + 1
        return sign + ("€" if unit.startswith("euro") else "$") + value, j
    for size in (3, 2, 1):
        symbol = _UNITS.get(" ".join(w[j:j + size]))
        if symbol:
            return sign + value + " " + symbol, j + size
    if unit in ("am", "pm", "a.m", "p.m") or w[j:j + 2] in (["a", "m"], ["p", "m"]):
        return None
    if w[i-1] in ("room", "order", "ticket", "flight", "extension", "gate", "platform", "version"):
        return sign + value.replace(",", ""), j
    if signed or decimal or n >= 100 or (n >= 10 and unit in _COUNTS):
        return sign + value, j
    return None


def _candidate(w, i):
    prev = w[i - 1]
    word = w[i]
    if prev in _PART or prev.isdigit() or prev in ("-", "+", "$", "between", "minus", "negative", "plus"):
        return None
    if prev in ("and", "to", "through", "or") and w[i - 2] in _PART:
        return None
    if prev == "and" and w[i - 2] in ("dollar", "dollars"):
        _, end = _integer(w, i)
        if w[end] in ("cent", "cents"):
            return None
    if prev in ("to", "through", "or") and w[i - 2] in ("dollars", "percent", "cents"):
        return None
    if word in _MONTH:
        if word == "may" and w[i + 1] == "one" and prev not in ("on", "by", "until") and w[i + 2]:
            return None
        return _date(w, i)
    if word not in _PART and word not in ("negative", "minus"):
        return None
    result = _identifier(w, i) or _time(w, i)
    if result:
        return result
    if prev in ("in", "since", "during", "year", "from", "until", "by"):
        year, end = _year(w, i)
        if year and w[end] not in _UNITS and w[end] not in _COUNTS and w[end] not in ("dollars", "percent", "cents"):
            return str(year), end
    return _quantity(w, i)


def _continues(w, end):
    if w[end] in _PART or w[end].isdigit():
        return True
    if w[end] in ("to", "through", "or", "-"):
        return w[end + 1] in _PART
    return w[end] == "and" and w[end + 1] in _PART and w[end - 1] in _PART


def normalize(text: str) -> str:
    tokens = list(_TOKEN.finditer(text))
    w = [token[0].lower() for token in tokens] + [""] * 6
    # Keep compound numbers together without treating arbitrary hyphens as spaces.
    for i in reversed(range(1, len(tokens) - 1)):
        if w[i] == "-" and w[i - 1] in _TENS and w[i + 1] in _DAYS:
            del tokens[i]
            del w[i]
    out = []
    cursor = i = 0
    while i < len(tokens):
        result = _candidate(w, i)
        if result:
            value, end = result
            if not _continues(w, end):
                out.extend((text[cursor:tokens[i].start()], value))
                cursor = tokens[end - 1].end()
                i = end
                continue
        i += 1
    return "".join(out) + text[cursor:]
