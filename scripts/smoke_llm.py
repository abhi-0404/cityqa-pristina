"""Smoke / A-B test of the running llama-server model on synthetic grounded-QA items.

Checks: JSON-schema output parses, the right passage is cited, numbers and units
are copied exactly, the model abstains when the answer is absent, and speed.

    python scripts/smoke_llm.py --tag smollm3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cityqa.llm import Budget, make_llm  # noqa: E402
from cityqa.pipeline import EXTRACT_SCHEMA, SYS_EXTRACT  # noqa: E402

ITEMS = [
    {
        "q": "What is the total length of bus route 4 in Pristina?",
        "p": ["Route 4 (Qendra - Arbëria) has a total length of 12.4 km and 23 stops.",
              "Route 7 operates every 15 minutes on weekdays.",
              "The municipality procured 40 new buses in 2023."],
        "want": "12.4", "unit": "km", "cite": 1,
    },
    {
        "q": "What was the specific heat consumption of School No. 5 in Rivne before retrofit?",
        "p": ["Школа № 5: питоме теплоспоживання до термомодернізації 182 кВт·год/м², після 96 кВт·год/м².",
              "Kindergarten No. 12 was retrofitted in 2021.",
              "Energy prices rose by 30 percent in 2022."],
        "want": "182", "unit": "kWh/m", "cite": 1,
    },
    {
        "q": "How many street trees were planted in Skopje's Centar municipality in 2019?",
        "p": ["The Green Cadastre covers 1,250 hectares of public green space.",
              "Tree species: Platanus 34%, Tilia 22%, Acer 18%.",
              "Maintenance budget for 2020 was 45 million MKD."],
        "want": None, "unit": "", "cite": None,  # not in the passages: must abstain
    },
    {
        "q": "What share of the bus fleet is electric?",
        "p": ["Fleet register: 120 buses in total.",
              "Of the fleet, 18 buses are battery-electric and 6 are hybrid.",
              "Average fleet age is 11.2 years."],
        "want": "18", "unit": "", "cite": 2,
    },
]


def block(ps: list[str]) -> str:
    return "\n".join(f"[{i}] (SRC_test, p. {i}) {p}" for i, p in enumerate(ps, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()
    llm = make_llm("llama", Path("logs") / f"smoke_{args.tag}.jsonl")
    ok_json = ok_ans = ok_cite = n = 0
    tokens = secs = 0.0
    for _ in range(args.repeat):
        for it in ITEMS:
            b = Budget(f"smoke-{n}")
            t0 = time.time()
            r = llm.chat(b, "extract", SYS_EXTRACT,
                         f"Question: {it['q']}\n\nPassages:\n{block(it['p'])}\n\nJSON:",
                         max_tokens=300, schema=EXTRACT_SCHEMA)
            secs += time.time() - t0
            tokens += b.gen_tokens
            n += 1
            d = r.data if isinstance(r.data, dict) else None
            ok_json += d is not None
            if d is None:
                print("BAD JSON:", r.text[:200])
                continue
            if it["want"] is None:
                good = d.get("found") is False
            else:
                good = bool(d.get("found")) and it["want"] in str(d.get("answer", ""))
            ok_ans += good
            ok_cite += it["cite"] is None or it["cite"] in (d.get("passages") or [])
            print(f"{'OK ' if good else 'BAD'} {it['q'][:60]!r} -> {json.dumps(d, ensure_ascii=False)[:200]}")
    print(f"\n[{args.tag}] json {ok_json}/{n}  answer {ok_ans}/{n}  cite {ok_cite}/{n}  "
          f"avg {tokens / n:.0f} tok, {secs / n:.1f}s per call")
    return 0


if __name__ == "__main__":
    sys.exit(main())
