"""Render a small subset of spoken English numbers in context."""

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


def _choices(words):
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


_number = _choices(_NUMBERS)
_hour = _choices(_SMALL[1:13])
_minutes = {word: n for word, n in _NUMBERS.items() if 10 <= n < 60}
_minutes.update({f"oh {word}": n for n, word in enumerate(_SMALL[1:10], 1)})
_expression = re.compile(
    rf"\b(?:"
    rf"(?P<month>{_choices(_MONTHS)}) (?:the )?(?P<day>{_choices(_DAYS)})"
    rf"|(?P<hour>{_hour})(?: (?P<minute>{_choices(_minutes)}))? (?P<period>[ap]\.?m)"
    rf"|(?P<amount>{_number}) (?P<unit>percent|cents?|dollars?)"
    rf"(?: and (?P<change>{_number}) (?P<coins>cents?))?"
    rf")\b", re.I,
)

# A match can be just the tail of a longer number or one end of a range.
_part = rf"(?:{_choices(_SMALL + _TENS + _ORDINALS)}|hundred|thousand|million|billion|trillion|point|oh|half|quarter|\d+)"
_before = re.compile(
    rf"(?:\b(?:minus|negative|plus|between|{_part})\s+"
    rf"|\b(?:{_part}|dollars?|euros?|pounds?|cents?|percent|[ap]\.?m)\s+(?:and|to|through|or)\s+"
    rf"|[-+–—−$]\s*)$", re.I,
)
_after = re.compile(
    rf"^(?:\s*[-–—]|\s+(?:to|through|or)\s+(?:{_part}|{_choices(_MONTHS)})\b)", re.I,
)
_more = re.compile(rf"^,?\s+(?:and\s+)?{_part}\b", re.I)


def _render(match):
    original = match[0]
    before = match.string[:match.start()]
    after = match.string[match.end():]
    if _before.search(before) or _after.match(after):
        return original
    if match["month"]:
        if match["month"] == "may":
            return original
        month = match["month"].title()
        day = _DAYS[match["day"].lower()]
        if _more.match(after) or day > calendar.monthrange(2000, _MONTHS.index(month) + 1)[1]:
            return original
        return f"{month} {day}"
    if match["hour"]:
        hour = _NUMBERS[match["hour"].lower()]
        minute = _minutes.get((match["minute"] or "").lower(), 0)
        period = match["period"] if "." in match["period"] else match["period"].upper()
        return f"{hour}:{minute:02} {period}"

    amount = _NUMBERS[match["amount"].lower()]
    unit = match["unit"].lower()
    if unit == "percent":
        return original if match["change"] else f"{amount}%"
    if unit.endswith("s") == (amount == 1) or _more.match(after):
        return original
    if unit.startswith("cent"):
        return original if match["change"] else f"{amount}¢"
    if not match["change"]:
        return f"${amount}"
    cents = _NUMBERS[match["change"].lower()]
    if match["coins"].lower().endswith("s") == (cents == 1):
        return original
    return f"${amount}.{cents:02}"


def normalize(text: str) -> str:
    return _expression.sub(_render, text)
