"""Score the held-out Pristina set with the unchanged harness: points tests/pristina_eval.py at demo/pristina/heldout.csv.
    uv run --offline --frozen python tests/run_pristina_heldout.py --planner [--out data/pristina_heldout] [--reuse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pristina_eval  # noqa: E402

pristina_eval.EVAL = pristina_eval.ROOT / "demo" / "pristina" / "heldout.csv"
if "--out" not in sys.argv:
    sys.argv += ["--out", str(pristina_eval.ROOT / "data" / "pristina_heldout")]
sys.exit(pristina_eval.main())
