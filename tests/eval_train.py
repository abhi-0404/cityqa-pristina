"""Local approximation of the competition score on Train.csv.

The real judge is an LLM; we cannot use a second generative model, so this is
a strict, deterministic proxy:
  correctness = 1   if every number in the reference appears in our answer (1% tolerance)
                    and, for non-numeric references, token F1 >= 0.6
              = 0.5 if some reference numbers match, or token F1 in [0.3, 0.6)
              = 0   otherwise (abstentions only score when the reference abstains)
  evidence    = 1 if we cite a source id that the reference evidence cites, 0.5 if
                we cite any of the question's sources, else 0
  score       = 0.8 * c + 0.2 * c * e

Usage:
    python tests/eval_train.py --pred submissions/train_pred.md --train data/raw/Train.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cityqa.numbers import parse_number  # noqa: E402

NUM = re.compile(r"-?\d[\d.,\s  ]*\d|-?\d")
ABSTAIN_RE = re.compile(r"(do not contain|not (stated|available|provided|specified|enough)|insufficient|cannot be determined)", re.I)


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text):
        v = parse_number(m)
        if v is not None:
            out.append(v)
    return out


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def f1(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def correctness(pred: str, ref: str, question: str = "") -> float:
    ref_abs, pred_abs = bool(ABSTAIN_RE.search(ref)), bool(ABSTAIN_RE.search(pred))
    if ref_abs or pred_abs:
        return 1.0 if ref_abs and pred_abs else 0.0
    # Numbers that only restate the question ("route 4", "in 2019") are not part of the answer.
    qn = numbers(question)
    rn = [r for r in numbers(ref) if not any(abs(r - q) < 1e-9 for q in qn)]
    pn = numbers(pred)
    if rn:
        hit = sum(any(abs(p - r) <= max(1e-9, 0.01 * abs(r)) for p in pn) for r in rn)
        if hit == len(rn):
            return 1.0
        return 0.5 if hit else 0.0
    s = f1(pred, ref)
    return 1.0 if s >= 0.6 else 0.5 if s >= 0.3 else 0.0


def parse_pred(md: str) -> dict[str, tuple[str, set[str]]]:
    blocks: dict[str, tuple[str, set[str]]] = {}
    for part in re.split(r"(?m)^#{1,3} (?!Evidence|Answer)", md)[1:]:
        head, _, body = part.partition("\n")
        qid = head.strip()
        ans, _, ev = body.partition("### Evidence")
        ans = ans.replace("### Answer", "").strip()
        blocks[qid] = (ans, set(re.findall(r"SRC_[0-9A-Za-z]+", ev)))
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=Path("data/raw/Train.csv"))
    ap.add_argument("--show", type=int, default=15, help="print this many worst cases")
    args = ap.parse_args()

    with args.train.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    low = {c.lower(): c for c in cols}
    id_c = low.get("id") or cols[0]
    ans_c = next((c for c in cols if "answer" in c.lower()), None)
    ev_c = next((c for c in cols if "evidence" in c.lower()), None)
    q_c = next((c for c in cols if "question" in c.lower()), None)
    dom_c = next((c for c in cols if "domain" in c.lower()), None)
    if not ans_c:
        print("No answer column in", cols)
        return 1

    pred = parse_pred(args.pred.read_text(encoding="utf-8"))
    per_dom: dict[str, list[float]] = defaultdict(list)
    worst = []
    for r in rows:
        qid = r[id_c].strip()
        p_ans, p_src = pred.get(qid, ("", set()))
        c = correctness(p_ans, r[ans_c], r.get(q_c, "") if q_c else "")
        ref_src = set(re.findall(r"SRC_[0-9A-Za-z]+", r.get(ev_c, "") or "")) if ev_c else set()
        e = 1.0 if p_src & ref_src else (0.5 if p_src else 0.0)
        s = 0.8 * c + 0.2 * c * e
        per_dom[(r.get(dom_c) or "all") if dom_c else "all"].append(s)
        worst.append((s, qid, (r.get(q_c) or "")[:120], r[ans_c][:160], p_ans[:160]))

    doms = {d: sum(v) / len(v) for d, v in per_dom.items()}
    total = sum(doms.values()) / len(doms)
    print(f"proxy score {total:.3f} over {len(rows)} questions")
    for d, v in sorted(doms.items()):
        print(f"  {d}: {v:.3f} (n={len(per_dom[d])})")
    for s, qid, q, ref, p in sorted(worst)[: args.show]:
        print(f"\n[{s:.2f}] {qid}: {q}\n   ref : {ref}\n   pred: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
