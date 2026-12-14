"""Per-language and per-type breakdown of the held-out Zindi-style fixture, using the eval_train.py scoring unchanged.

    uv run --offline --frozen python tests/heldout_breakdown.py --pred submissions/heldout_pred.md
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_train import correctness, parse_pred  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--pred", type=Path, default=ROOT / "submissions" / "heldout_pred.md")
ap.add_argument("--train", type=Path, default=ROOT / "tests" / "fixtures" / "heldout" / "Train.csv")
ap.add_argument("--meta", type=Path, default=ROOT / "tests" / "fixtures" / "heldout_meta.csv")
args = ap.parse_args()

pred = parse_pred(args.pred.read_text(encoding="utf-8"))
meta = {r["ID"]: r for r in csv.DictReader(args.meta.open(encoding="utf-8"))}
by_lang, by_type, by_dom, allv = defaultdict(list), defaultdict(list), defaultdict(list), []
for r in csv.DictReader(args.train.open(encoding="utf-8")):
    qid = r["ID"]
    p_ans, p_src = pred.get(qid, ("", set()))
    c = correctness(p_ans, r["Answer"], r["Question"])
    ref_src = set(re.findall(r"SRC_[0-9A-Za-z]+", r["Evidence"]))
    e = 1.0 if p_src & ref_src else (0.5 if p_src else 0.0)
    s = 0.8 * c + 0.2 * c * e
    m = meta[qid]
    kind = m["type"].split("_")[0]
    for d, k in ((by_lang, m["lang"]), (by_type, kind), (by_dom, r["Domain"]), (None, None)):
        if d is not None:
            d[k].append(s)
    allv.append(s)
    if s < 1.0:
        print(f"[{s:.2f}] c={c} e={e} {qid} {m['lang']} {m['type']}\n  Q  : {r['Question']}\n  ref: {r['Answer']}\n  got: {' '.join(p_ans.split())[:300]}\n  src: pred {sorted(p_src)} ref {sorted(ref_src)}")
print(f"overall {sum(allv) / len(allv):.3f} over {len(allv)}")
for title, d in (("language", by_lang), ("type", by_type), ("domain", by_dom)):
    print(f"by {title}: " + ", ".join(f"{k} {sum(v) / len(v):.3f} (n={len(v)})" for k, v in sorted(d.items())))
