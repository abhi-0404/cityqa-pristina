"""Checkpoint resume: a saved answer is reused only when the question ID and the question text both match."""
import json

from cityqa.pipeline import Question
from cityqa.run import answer_to_record, load_checkpoint, question_hash
from cityqa.types import Answer


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _rec(qid, text, q):
    return answer_to_record(Answer(qid, text, [], "table", 1, 10), question_hash(q) if q else None)


def test_hash_ignores_case_and_whitespace_but_not_wording():
    a = Question("ID_1", "How many  buses run on Line 5?", [])
    b = Question("ID_1", " how many buses run on line 5? ", [])
    c = Question("ID_1", "How many buses run on Line 6?", [])
    assert question_hash(a) == question_hash(b)
    assert question_hash(a) != question_hash(c)


def test_same_id_same_text_is_reused(tmp_path):
    q = Question("ID_0001", "How many stops are there?", [])
    ckpt = tmp_path / "answers_Test.jsonl"
    _write(ckpt, [_rec("ID_0001", "42", q)])
    done = load_checkpoint(ckpt, {"ID_0001": question_hash(q)})
    assert done["ID_0001"].text == "42"


def test_same_id_new_text_is_not_reused(tmp_path):
    old = Question("ID_0001", "How many stops are there?", [])
    new = Question("ID_0001", "What is the budget of the park?", [])
    ckpt = tmp_path / "answers_Test.jsonl"
    _write(ckpt, [_rec("ID_0001", "42", old)])
    assert load_checkpoint(ckpt, {"ID_0001": question_hash(new)}) == {}


def test_record_without_hash_is_not_reused(tmp_path):
    q = Question("ID_0001", "How many stops are there?", [])
    ckpt = tmp_path / "answers_Test.jsonl"
    _write(ckpt, [_rec("ID_0001", "42", None)])   # an older run: no qhash field
    assert "qhash" not in json.loads(ckpt.read_text(encoding="utf-8"))
    assert load_checkpoint(ckpt, {"ID_0001": question_hash(q)}) == {}


def test_only_matching_questions_resume_in_a_mixed_file(tmp_path):
    q1 = Question("ID_1", "First question?", [])
    q2 = Question("ID_2", "Second question?", [])
    q2_changed = Question("ID_2", "A different second question?", [])
    ckpt = tmp_path / "answers_Test.jsonl"
    _write(ckpt, [_rec("ID_1", "a1", q1), _rec("ID_2", "a2", q2)])
    done = load_checkpoint(ckpt, {"ID_1": question_hash(q1), "ID_2": question_hash(q2_changed)})
    assert set(done) == {"ID_1"}
    assert load_checkpoint(ckpt, {"ID_1": question_hash(q1)}).keys() == {"ID_1"}   # unknown ID is dropped
