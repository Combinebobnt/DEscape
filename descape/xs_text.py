"""Non-ASCII characters in XS source text.

Qt-free. AoE2:DE's XS parser failed on a UTF-8 character inside a string
literal of a script file (2026-12-11), so a script holding one may not run
at all. This finds the first such character in code and strings, and
separately in comments, without parsing XS: it only tells `//` and `/* */`
comments apart from string literals. A backslash escapes the next character
inside a string; that XS has escapes is assumed, not measured (the stock
xs folder uses none).

A leading byte-order mark is not a hit: has_bom() reports it. The stock
Constants.xs and Effects.xs carry none (checked 2026-12-14), so the game
accepting one is unmeasured.
"""

from __future__ import annotations

import bisect
import unicodedata
from dataclasses import dataclass

BOM = "\ufeff"


@dataclass(frozen=True)
class NonAscii:
    char: str  # the first offending character
    line: int  # 1-based
    column: int  # 1-based, in characters
    count: int  # offending characters in the same class
    in_comment: bool


def _text(text: str | bytes) -> str:
    return text.decode("latin-1") if isinstance(text, bytes) else text


def has_bom(text: str | bytes) -> bool:
    return _text(text).startswith(BOM)


def _regions(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, is_comment) for each string literal (quotes included) and comment, in order.
    An unclosed string or block comment runs to the end; a string spans line breaks."""
    regions = []
    i, n = (1 if text.startswith(BOM) else 0), len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n and text[j + 1] not in "\r\n":
                    j += 2
                    continue
                j += 1
                if text[j - 1] == '"':
                    break
            regions.append((i, j, False))
        elif c == "/" and text.startswith("//", i):
            j = i + 2
            while j < n and text[j] not in "\r\n":
                j += 1
            regions.append((i, j, True))
        elif c == "/" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            j = n if end < 0 else end + 2
            regions.append((i, j, True))
        else:
            i += 1
            continue
        i = j
    return regions


def code_mask(text: str | bytes, *, strings: bool = True) -> str:
    """`text` with every comment, and every string literal unless `strings` is
    False, blanked to spaces; line breaks and length kept, so offsets still match."""
    text = _text(text)
    chars = list(text)
    for start, end, is_comment in _regions(text):
        if is_comment or strings:
            for k in range(start, end):
                if chars[k] not in "\r\n":
                    chars[k] = " "
    return "".join(chars)


def non_ascii(text: str | bytes) -> tuple[NonAscii, ...]:
    """At most two: the code/string hit first, then the comment hit. Never raises."""
    text = _text(text)
    comments = [(start, end) for start, end, is_comment in _regions(text) if is_comment]
    starts = [start for start, _ in comments]
    first: dict[bool, tuple[str, int, int]] = {}
    counts = {False: 0, True: 0}
    line, column = 1, 0
    i, n = (1 if text.startswith(BOM) else 0), len(text)
    while i < n:
        c = text[i]
        if c == "\r" or c == "\n":
            if c == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 1
            line, column = line + 1, 0
        else:
            column += 1
            if ord(c) > 127:
                k = bisect.bisect_right(starts, i) - 1
                in_comment = k >= 0 and i < comments[k][1]
                counts[in_comment] += 1
                first.setdefault(in_comment, (c, line, column))
        i += 1
    return tuple(NonAscii(*first[in_comment], counts[in_comment], in_comment) for in_comment in (False, True) if in_comment in first)


def _shown(char: str) -> str:
    code = f"U+{ord(char):04X}"
    if char.isprintable() and unicodedata.category(char) not in ("Mn", "Mc", "Me"):
        return f"'{char}' ({code})"
    return code


def describe(hit: NonAscii) -> str:
    """`'é' (U+00E9) at line 3, column 24, and 2 more`; the code point alone
    for a control, an invisible or a combining character."""
    more = f", and {hit.count - 1} more" if hit.count > 1 else ""
    return f"{_shown(hit.char)} at line {hit.line}, column {hit.column}{more}"
