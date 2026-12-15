"""descape/xs_text.py: finding non-ASCII characters in XS source."""

from __future__ import annotations

import pytest

from descape import xs_text


def test_ascii_only_and_empty_are_clean():
    assert xs_text.non_ascii('void main() { xsChatData("hi"); }') == ()
    assert xs_text.non_ascii("") == ()


def test_string_literal_hit_has_line_and_column():
    text = 'void main()\n{\n   xsChatData("XS loaded: essai_é");\n}'
    (hit,) = xs_text.non_ascii(text)
    assert (hit.char, hit.line, hit.column, hit.count, hit.in_comment) == ("é", 3, 33, 1, False)


@pytest.mark.parametrize("newline", ["\r", "\n", "\r\n"])
def test_line_endings_give_the_same_line(newline):
    (hit,) = xs_text.non_ascii(newline.join(["a", "b", 'x = "é";']))
    assert (hit.line, hit.column) == (3, 6)


@pytest.mark.parametrize(
    "text",
    ["int a = 1; // café", "/* café\n still */ int a = 1;"],
)
def test_comment_hits_are_in_comment(text):
    (hit,) = xs_text.non_ascii(text)
    assert hit.in_comment


def test_line_comment_ends_at_newline():
    (hit,) = xs_text.non_ascii("// note\nint é = 1;")
    assert not hit.in_comment


def test_slashes_inside_a_string_are_not_a_comment():
    (hit,) = xs_text.non_ascii('s = "http://x"; t = "é";')
    assert not hit.in_comment


def test_both_classes_give_code_first_with_counts_per_class():
    code, comment = xs_text.non_ascii('// ààà\ns = "éé";')
    assert (code.in_comment, code.char, code.count) == (False, "é", 2)
    assert (comment.in_comment, comment.char, comment.count) == (True, "à", 3)


@pytest.mark.parametrize("text", ['s = "unterminated é', "/* unterminated é", '"', "/", "/*", 's = "\\'])
def test_unterminated_never_raises(text):
    xs_text.non_ascii(text)


def test_bytes_with_a_lone_windows_1252_byte():
    (hit,) = xs_text.non_ascii(b's = "caf\xe9";')
    assert (hit.char, hit.column) == ("é", 9)


def test_leading_bom_is_reported_and_not_a_hit():
    text = "\ufeffvoid main() {}"
    assert xs_text.has_bom(text)
    assert xs_text.non_ascii(text) == ()
    assert not xs_text.has_bom("void main() {}")


def test_escaped_quote_does_not_end_the_string():
    # Were \" the string's end, the // after it would open a comment.
    (hit,) = xs_text.non_ascii('s = "a\\" // é";')
    assert not hit.in_comment


@pytest.mark.parametrize("char", ["\u0093", "\u200b", "\u0301"])
def test_describe_prints_code_point_only_for_invisible_characters(char):
    hit = xs_text.NonAscii(char, 1, 2, 1, False)
    assert xs_text.describe(hit) == f"U+{ord(char):04X} at line 1, column 2"


def test_describe_shows_a_printable_character_and_the_rest():
    hit = xs_text.NonAscii("é", 3, 24, 3, False)
    assert xs_text.describe(hit) == "'é' (U+00E9) at line 3, column 24, and 2 more"
