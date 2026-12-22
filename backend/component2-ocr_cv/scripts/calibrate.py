"""Fit the confidence calibration from a benchmark run (Objective 2.5, Gap 7).

Why: the confidence shown to the user, to Component 1 and to Component 4 must match the accuracy
measured on real documents. This learns the mapping on the DEV documents and checks it on the
held-out TEST documents, so the reported improvement is not measured on the data it was fitted on.

Usage (from backend/component2-ocr_cv):
    python scripts/benchmark.py                 # writes outputs/benchmark/per_field.csv
    python scripts/calibrate.py                 # fits on dev, reports ECE before/after on dev and test
    python scripts/calibrate.py --fit-on all    # small dataset: fit on every document (say so in the report)
    python scripts/calibrate.py --dry-run       # report only, do not save
Writes entity_extraction/calibration.json (numbers only, no document values).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entity_extraction.calibration import CALIBRATION_FILE, MIN_FIELDS, Calibrator  # noqa: E402
from scripts.metrics import expected_calibration_error  # noqa: E402

COMPONENT = Path(__file__).resolve().parents[1]
PREDICTED = ("correct", "wrong", "extra")      # fields that were output and therefore have a confidence


def load_pairs(per_field: Path, engine: str, mode: str, split: str) -> List[Tuple[float, bool]]:
    pairs = []
    with per_field.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["engine"] != engine or r["mode"] != mode or r["status"] not in PREDICTED:
                continue
            if split != "all" and r.get("split", "") != split:
                continue
            raw = r.get("raw_confidence") or r.get("confidence")
            if raw in ("", None):
                continue
            pairs.append((float(raw), r["status"] == "correct"))
    return pairs


def trusted_wrong(pairs, threshold: float = 0.95) -> int:
    return sum(c >= threshold and not ok for c, ok in pairs)


def report(name: str, pairs, cal: Calibrator) -> Optional[Tuple[float, float]]:
    """Prints ECE before -> after; returns (before, after), or None when there is nothing to check."""
    if not pairs:
        print(f"  {name:5s} no predicted fields")
        return None
    after = [(cal(c), ok) for c, ok in pairs]
    e0, e1 = expected_calibration_error(pairs), expected_calibration_error(after)
    print(f"  {name:5s} fields={len(pairs):3d}  ECE {e0:.4f} -> {e1:.4f}   "
          f"trusted-but-wrong {trusted_wrong(pairs)} -> {trusted_wrong(after)}")
    return e0, e1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-field", type=Path, default=COMPONENT / "outputs" / "benchmark" / "per_field.csv")
    ap.add_argument("--engine", default="tesseract")
    ap.add_argument("--mode", default="pre")
    ap.add_argument("--fit-on", choices=["dev", "all"], default="dev")
    ap.add_argument("--out", type=Path, default=CALIBRATION_FILE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="save even if held-out ECE gets worse")
    args = ap.parse_args(argv)

    if not args.per_field.exists():
        print(f"{args.per_field} not found. Run scripts/benchmark.py first.")
        return 1
    fit_pairs = load_pairs(args.per_field, args.engine, args.mode, args.fit_on)
    if len(fit_pairs) < MIN_FIELDS:
        print(f"Only {len(fit_pairs)} predicted fields in split '{args.fit_on}' for {args.engine}/{args.mode}; "
              f"need {MIN_FIELDS}. Add documents, or use --fit-on all and say so in the report.")
        return 1
    cal = Calibrator.fit(fit_pairs, fitted_on=f"{args.engine}/{args.mode}, split={args.fit_on}")
    print(f"Fitted on {len(fit_pairs)} fields ({cal.fitted_on}); {len(cal.points)} calibration points")
    for raw, c in cal.points:
        print(f"    raw {raw:.3f} -> {c:.3f}")
    print("Check (ECE: 0 = perfectly honest; trusted-but-wrong must not rise):")
    report("dev", load_pairs(args.per_field, args.engine, args.mode, "dev"), cal)
    test = report("test", load_pairs(args.per_field, args.engine, args.mode, "test"), cal)
    if args.fit_on == "all":
        print("  NOTE: fitted on all documents, so the test numbers are not held-out.")
    if args.dry_run:
        print("Dry run: nothing saved.")
        return 0
    if args.fit_on == "dev" and test and test[1] > test[0] and not args.force:
        print("NOT SAVED: calibration makes the held-out test confidence less honest (higher ECE),\n"
              "so the raw confidence is kept. Add documents and fit again (or --force to save anyway).")
        if args.out.exists():
            print(f"An older calibration is still at {args.out}: delete it to keep the raw confidence.")
        return 2
    cal.save(args.out)
    print(f"Saved {args.out}. The pipeline uses it from the next run; re-run benchmark.py to see the effect.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
