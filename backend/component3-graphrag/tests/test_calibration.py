"""Calibration arithmetic: bins, ECE, Brier and the per-level table."""

import pytest

from evaluation.calibration import calibration


def _r(score, correct, level, rank=1):
    return {"qid": "q", "rank": rank, "rule_id": "R", "expected": "k", "score": score,
            "level": level, "correct": correct}  # fmt: skip


def test_perfectly_calibrated_results_have_no_error():
    rows = [_r(0.95, True, "high")] * 19 + [_r(0.95, False, "high")]  # 95% right at 0.95
    cal = calibration(rows)
    assert cal["bins"] == [{"bin": "0.9-1.0", "count": 20, "mean_confidence": 0.95,
                            "share_correct": 0.95}]  # fmt: skip
    assert cal["ece"] == pytest.approx(0.0)
    assert cal["brier"] == pytest.approx((19 * 0.05**2 + 0.95**2) / 20)


def test_overconfidence_shows_as_the_gap_weighted_by_bin_size():
    rows = [_r(0.9, False, "high")] * 2 + [_r(0.6, True, "medium", rank=2)] * 2
    cal = calibration(rows)
    assert [b["bin"] for b in cal["bins"]] == ["0.6-0.7", "0.9-1.0"]
    assert cal["ece"] == pytest.approx(0.5 * 0.4 + 0.5 * 0.9)
    assert cal["levels"]["high"] == {"decision": "Pass", "count": 2, "share_correct": 0.0}
    assert cal["levels"]["low"]["share_correct"] is None
    assert (cal["top1_results"], cal["top1_correct"]) == (2, 0)


def test_a_score_of_one_falls_in_the_last_bin():
    assert calibration([_r(1.0, True, "high")])["bins"][0]["bin"] == "0.9-1.0"
