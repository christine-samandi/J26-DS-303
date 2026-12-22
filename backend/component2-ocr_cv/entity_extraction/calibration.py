"""Confidence calibration: make "90% sure" mean "right about 90% of the time" (Gap 7, Objective 2.5).

Why this module exists:
- field_confidence() combines OCR confidence with the fiscal checks, but the result is still a
  hand-set score. The benchmark measures how honest it is (Expected Calibration Error, ECE); this
  module LEARNS a correction from the benchmark, so the number shown to the user, to Component 1
  and to Component 4 (drift monitoring) matches the accuracy actually measured on real documents.
- The cascade (escalate when a tax field is below 0.90) and the review flag (below 0.95) are only
  meaningful if the confidence is calibrated.

Method (own adaptation for a small dataset):
  1. Isotonic regression (pool-adjacent-violators): sort fields by raw confidence and merge
     neighbouring groups until accuracy never decreases as confidence increases.
  2. Bins of at least MIN_BIN fields, then prior smoothing: with ~100 fields a group of 3 fields is not a reliable accuracy, so each
     group's accuracy is pulled towards its own raw confidence: (correct + k*raw) / (n + k).
  3. Piecewise-linear interpolation between the groups gives a smooth, monotone mapping.
Safety rule (the tax assistant must never trust a wrong value): calibration may LOWER any
confidence, but it never lifts a field that was below the review threshold up to "trusted".

The mapping is fitted by scripts/calibrate.py on the DEV split and saved as calibration.json next
to this file (numbers only, no document values). Without that file the confidence is unchanged.
Set C2_CALIBRATION=off to switch it off. The benchmark always records the raw score as well
(per_field.csv, raw_confidence), so refitting never needs it switched off.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from api.schema import REVIEW_THRESHOLD

CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
PRIOR_STRENGTH = 5.0      # k: how many "pseudo-fields" at the raw confidence each group starts with
MIN_FIELDS = 20           # fewer fields than this cannot support a calibration curve
MIN_BIN = 8               # each calibration point must rest on at least this many fields
BELOW_REVIEW_CAP = round(REVIEW_THRESHOLD - 0.001, 3)


@dataclass
class Calibrator:
    points: List[Tuple[float, float]]               # (raw confidence, calibrated confidence), increasing
    n_fields: int = 0
    prior_strength: float = PRIOR_STRENGTH
    fitted_on: str = ""
    method: str = "isotonic (PAV) + prior smoothing"
    notes: dict = field(default_factory=dict)

    # ---------- fitting ----------
    @classmethod
    def fit(cls, pairs: Sequence[Tuple[float, bool]], prior_strength: float = PRIOR_STRENGTH,
            fitted_on: str = "") -> "Calibrator":
        """pairs: (raw confidence, was_correct) for every predicted field."""
        pairs = [(min(1.0, max(0.0, float(c))), bool(ok)) for c, ok in pairs if c is not None]
        if len(pairs) < MIN_FIELDS:
            raise ValueError(f"need at least {MIN_FIELDS} predicted fields to calibrate, got {len(pairs)}")
        pairs.sort(key=lambda p: p[0])
        groups: dict = {}                                    # equal raw scores start as one group
        for c, ok in pairs:
            g = groups.setdefault(c, [0.0, 0.0, 0.0])
            g[0] += float(ok)
            g[1] += 1.0
            g[2] += c
        binned: List[List[float]] = []                       # neighbouring scores pooled to >= MIN_BIN fields
        for c in sorted(groups):
            if binned and binned[-1][1] < MIN_BIN:
                for i in range(3):
                    binned[-1][i] += groups[c][i]
            else:
                binned.append(list(groups[c]))
        if len(binned) > 1 and binned[-1][1] < MIN_BIN:      # a small last bin joins the one before it
            last = binned.pop()
            for i in range(3):
                binned[-1][i] += last[i]
        blocks: List[List[float]] = []                       # [sum_correct, n, sum_raw]
        for g in binned:
            blocks.append(g)
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                y, n, x = blocks.pop()
                blocks[-1][0] += y
                blocks[-1][1] += n
                blocks[-1][2] += x
        points, last = [], 0.0
        for y, n, x in blocks:
            raw = x / n
            cal = (y + prior_strength * raw) / (n + prior_strength)
            last = max(last, cal)                            # smoothing must not break monotonicity
            points.append((round(raw, 4), round(last, 4)))
        return cls(points=points, n_fields=len(pairs), prior_strength=prior_strength, fitted_on=fitted_on)

    # ---------- applying ----------
    def __call__(self, raw: float) -> float:
        raw = min(1.0, max(0.0, float(raw)))
        pts = list(self.points)
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, 0.0))
        if pts[-1][0] < 1.0:
            pts.append((1.0, pts[-1][1]))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= raw <= x1:
                cal = y0 if x1 == x0 else y0 + (y1 - y0) * (raw - x0) / (x1 - x0)
                break
        else:
            cal = pts[-1][1]
        if raw < REVIEW_THRESHOLD:
            cal = min(cal, BELOW_REVIEW_CAP)                 # safety rule: never upgrade to trusted
        return round(min(cal, 0.99), 3)

    # ---------- storage ----------
    def to_json(self) -> dict:
        return {"version": 1, "method": self.method, "fitted_on": self.fitted_on, "n_fields": self.n_fields,
                "prior_strength": self.prior_strength, "points": [list(p) for p in self.points],
                "notes": self.notes}

    @classmethod
    def from_json(cls, d: dict) -> "Calibrator":
        return cls(points=[tuple(p) for p in d["points"]], n_fields=d.get("n_fields", 0),
                   prior_strength=d.get("prior_strength", PRIOR_STRENGTH), fitted_on=d.get("fitted_on", ""),
                   method=d.get("method", ""), notes=d.get("notes", {}))

    def save(self, path: Path = CALIBRATION_FILE) -> None:
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")


_cache: dict = {}


def load_calibrator(path: Path = CALIBRATION_FILE) -> Optional[Calibrator]:
    """The saved calibrator, or None when switched off or not fitted yet."""
    if os.environ.get("C2_CALIBRATION", "on").lower() in ("off", "0", "false", "no"):
        return None
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime)
    if key not in _cache:
        _cache.clear()
        _cache[key] = Calibrator.from_json(json.loads(path.read_text(encoding="utf-8")))
    return _cache[key]


def calibrate_output(out, report: Optional[dict] = None, calibrator: Optional[Calibrator] = None):
    """Apply the calibrator to every extracted field of an OCROutput and record raw vs calibrated
    confidences in the explanation report. Returns the (new) OCROutput."""
    cal = calibrator if calibrator is not None else load_calibrator()
    if report is not None:
        report["calibration"] = {"applied": cal is not None, "fields": {}}
    if cal is None or not out.extracted_fields:
        return out
    fields = []
    for f in out.extracted_fields:
        new = cal(f.confidence)
        if report is not None:
            report["calibration"]["fields"][f.field_name] = {"raw": f.confidence, "calibrated": new}
        fields.append(f.model_copy(update={"confidence": new,
                                           "needs_review": f.needs_review or new < REVIEW_THRESHOLD}))
    confs = [f.confidence for f in fields] + [x.confidence for x in (out.line_items or [])]
    overall = round(sum(confs) / len(confs), 3) if confs else 0.0
    if report is not None:
        report["calibration"].update(method=cal.method, fitted_on=cal.fitted_on, n_fields=cal.n_fields)
    return out.model_copy(update={"extracted_fields": fields, "overall_confidence": overall,
                                  "needs_review": out.needs_review or any(f.needs_review for f in fields)})
