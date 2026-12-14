"""Layout learning, rendering and validation of the Markdown submission."""
from __future__ import annotations

import pytest

from cityqa.submission import (
    DEFAULT_LAYOUT, Layout, LayoutError, UNKNOWN_SOURCE, learn_layout, parse_id_line, render, validate, write,
)
from cityqa.types import Answer, Evidence

EV = "### Evidence\n\n- SRC_x | p. 1 | claim\n"


def sample(ids, id_fmt="## {q}", body="Answer text here.\n\n", ev=EV, head=""):
    return head + "\n".join(f"{id_fmt.format(q=q)}\n\n{body}{ev}" for q in ids)


# ---------- learn_layout variants ----------

def test_q1_never_matches_inside_q10():
    txt = sample(["Q_10", "Q_1", "Q_100"])
    lay = learn_layout(txt, ["Q_1", "Q_10", "Q_100"])
    assert lay.id_heading == "## {qid}"
    # Line "## Q_100" must resolve to the longest id, not Q_1 or Q_10.
    assert parse_id_line("## Q_100", lay, {"Q_1", "Q_10", "Q_100"}) == "Q_100"
    assert parse_id_line("## Q_10", lay, {"Q_1", "Q_10", "Q_100"}) == "Q_10"


def test_known_id_inside_other_id_is_ignored():
    # Only Q_1 is known; the sample line holds Q_10, which is a different token.
    lay = learn_layout(sample(["Q_10", "Q_11"]), ["Q_1"])
    assert lay.id_heading == "## {qid}"
    assert parse_id_line("## Q_10", lay, {"Q_1"}) == "Q_10"   # generic fallback, not a false Q_1


def test_hash_with_id_label():
    lay = learn_layout(sample(["Q_001", "Q_002"], "## ID: {q}"), ["Q_001", "Q_002"])
    assert lay.id_heading == "## ID: {qid}"


def test_same_level_subheadings_are_not_ids():
    txt = sample(["Q_001", "Q_002"], "### {q}", body="### Answer\n\nanswer\n\n")
    lay = learn_layout(txt, ["Q_001", "Q_002"])
    assert lay.id_heading == "### {qid}"
    assert lay.answer_heading == "### Answer" and lay.evidence_heading == "### Evidence"


def test_bold_id_lines():
    lay = learn_layout(sample(["Q_001", "Q_002"], "**{q}**", body="the answer\n\n"), ["Q_001", "Q_002"])
    assert lay.id_heading == "**{qid}**" and lay.answer_heading is None


def test_plain_id_colon_lines_and_answer_label():
    txt = sample(["Q_001", "Q_002"], "ID: {q}", body="**Answer:** foo\n\n")
    lay = learn_layout(txt, None)   # generic ID regex, no known ids
    assert lay.id_heading == "ID: {qid}" and lay.answer_prefix == "**Answer:** "
    out = render([Answer("Q_001", "bar", [Evidence("S", "p", "c")])], lay)
    assert "ID: Q_001" in out and "**Answer:** bar" in out


def test_preamble_and_answer_directly_after_id():
    lay = learn_layout("# Title\n\nIntro text.\n\n" + sample(["Q_001", "Q_002"]), ["Q_001", "Q_002"])
    assert lay.preamble == "# Title\n\nIntro text." and lay.answer_heading is None


@pytest.mark.parametrize("fmt,body", [("## {q}", "Answer text here.\n\n"), ("### {q}", "### Answer\n\nx\n\n"),
                                     ("**{q}**", "x\n\n"), ("ID: {q}", "Answer: x\n\n")])
def test_roundtrip_render_validate(tmp_path, fmt, body):
    ids = ["Q_1", "Q_10", "Q_2"]
    lay = learn_layout(sample(ids, fmt, body), ids)
    answers = [Answer(q, f"answer for {q}", [Evidence("SRC_a", "p. 1", "claim")]) for q in ids]
    p = tmp_path / "s.md"
    write(p, answers, lay)
    assert validate(p, ids, lay) == []


def test_markdown_table_sample_raises():
    table = "| ID | Answer | Evidence |\n|---|---|---|\n| Q_001 | text | - SRC_x |\n| Q_002 | text | - SRC_x |\n"
    with pytest.raises(LayoutError, match="table"):
        learn_layout(table, ["Q_001", "Q_002"])


def test_unrecognised_sample_raises():
    with pytest.raises(LayoutError):
        learn_layout("just some prose without identifiers\n", ["Q_001"])


def test_round_trip_self_check_rejects_inconsistent_sample():
    txt = "## Q_001\n\nx\n\n### Evidence\n\n- a | b | c\n\n**Q_002**\n\nx\n\n### Evidence\n\n- a | b | c\n"
    with pytest.raises(LayoutError, match="does not reproduce"):
        learn_layout(txt, ["Q_001", "Q_002"])


# ---------- validate ----------

def test_validate_does_not_parse_evidence_heading_as_id(tmp_path):
    # Layout whose id heading is also '###': '### Evidence' and '### Answer' must not become IDs.
    lay = Layout(id_heading="### {qid}", answer_heading="### Answer", evidence_heading="### Evidence")
    p = tmp_path / "s.md"
    write(p, [Answer("Q_001", "a", [Evidence("S", "p", "c")]), Answer("Q_002", "b", [Evidence("S", "p", "c")])], lay)
    assert validate(p, ["Q_001", "Q_002"], lay) == []
    assert parse_id_line("### Evidence", lay) is None and parse_id_line("### Answer", lay) is None
    assert parse_id_line("### Answer 7", lay) is None   # any answer/evidence heading is a sub-heading


def test_validate_flags_placeholder_answer(tmp_path):
    lay = DEFAULT_LAYOUT
    p = tmp_path / "s.md"
    p.write_text(sample(["Q_001"]), encoding="utf-8")
    probs = validate(p, ["Q_001"], lay)
    assert any("placeholder" in x for x in probs)


def test_answer_cannot_forge_id_line_in_other_layouts(tmp_path):
    lay = Layout(id_heading="**{qid}**", answer_heading=None)
    p = tmp_path / "s.md"
    write(p, [Answer("Q_001", "first\n**Q_002**\n### Evidence\nmore", [Evidence("S", "p", "c")])], lay)
    assert validate(p, ["Q_001"], lay) == []


# ---------- evidence rendering ----------

def test_pipes_escaped_and_no_none_source():
    out = render([Answer("Q_001", "a", [Evidence("S|1", "p. 1 | tab", "a | b\nc")]), Answer("Q_002", "b", [])],
                 DEFAULT_LAYOUT, {"Q_002": "SRC_fb"})
    assert "- S/1 | p. 1 / tab | a / b c" in out
    assert "- SRC_fb | n/a |" in out and "NONE" not in out


def test_fallback_default_unknown_source():
    out = render([Answer("Q_001", "a", [])])
    assert f"- {UNKNOWN_SOURCE} |" in out and "NONE" not in out
    out2 = render([Answer("Q_001", "a", [Evidence("none", "p", "c")])], DEFAULT_LAYOUT, "SRC_z")
    assert "- SRC_z | p | c" in out2


def test_write_is_utf8_lf_no_bom(tmp_path):
    p = tmp_path / "s.md"
    write(p, [Answer("Q_001", "Рівне \u2013 ok", [Evidence("S", "p", "c")])])
    raw = p.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw and not list(tmp_path.glob("*.tmp"))
