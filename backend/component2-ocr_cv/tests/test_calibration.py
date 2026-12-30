"""Why: the calibrated confidence decides what the user must check and when the cascade escalates,
so the fitting must be monotone, must improve honesty (ECE) on over-confident scores, and must
never turn a flagged field into a trusted one (the tax assistant may not trust a wrong value)."""
import csv

import pytest

from api.schema import REVIEW_THRESHOLD, ExtractedField, OCROutput
from entity_extraction.calibration import Calibrator, calibrate_output, load_calibrator
from scripts.calibrate import main as calibrate_main
from scripts.metrics import expected_calibration_error


def overconfident_pairs():
    """Raw score 0.9 but only 60% right; raw 0.98 and always right."""
    return [(0.90, i % 5 < 3) for i in range(30)] + [(0.98, True) for _ in range(30)]


def field(name, conf):
    return ExtractedField(field_name=name, value=1.0, confidence=conf, bbox=[0, 0, 1, 1],
                          needs_review=conf < REVIEW_THRESHOLD)


def test_fit_is_monotone_and_needs_enough_data():
    cal = Calibrator.fit(overconfident_pairs())
    ys = [y for _, y in cal.points]
    assert ys == sorted(ys)
    assert cal(0.5) <= cal(0.9) <= cal(0.98)
    with pytest.raises(ValueError):
        Calibrator.fit([(0.9, True)] * 5)


def test_calibration_lowers_overconfidence_and_improves_ece():
    pairs = overconfident_pairs()
    cal = Calibrator.fit(pairs)
    assert cal(0.90) < 0.80                       # 60% right -> confidence pulled down towards 0.6
    after = [(cal(c), ok) for c, ok in pairs]
    assert expected_calibration_error(after) < expected_calibration_error(pairs)


def test_safety_rule_never_upgrades_a_flagged_field():
    cal = Calibrator.fit([(0.80, True)] * 40)     # always right at 0.8: plain isotonic would say ~1.0
    assert cal(0.80) < REVIEW_THRESHOLD
    assert cal(0.99) <= 0.99


def test_calibrate_output_updates_fields_overall_and_report():
    cal = Calibrator.fit(overconfident_pairs())
    out = OCROutput(doc_id="d", document_type="payslip", languages=["en"],
                    extracted_fields=[field("gross_income", 0.98), field("apit", 0.90)],
                    overall_confidence=0.94, needs_review=True)
    report = {}
    new = calibrate_output(out, report, calibrator=cal)
    assert report["calibration"]["applied"]
    assert report["calibration"]["fields"]["apit"]["raw"] == 0.90
    apit = next(f for f in new.extracted_fields if f.field_name == "apit")
    assert apit.confidence == cal(0.90) and apit.needs_review
    assert new.overall_confidence == pytest.approx(sum(f.confidence for f in new.extracted_fields) / 2, abs=1e-3)
    assert out.extracted_fields[1].confidence == 0.90     # the original object is not changed


def test_no_calibration_file_means_no_change(tmp_path, monkeypatch):
    assert load_calibrator(tmp_path / "missing.json") is None
    monkeypatch.setenv("C2_CALIBRATION", "off")
    assert load_calibrator() is None
    out = OCROutput(doc_id="d", document_type="payslip", languages=["en"],
                    extracted_fields=[field("apit", 0.9)], overall_confidence=0.9, needs_review=True)
    report = {}
    assert calibrate_output(out, report) is out and report["calibration"]["applied"] is False


def test_save_and_load_roundtrip(tmp_path):
    cal = Calibrator.fit(overconfident_pairs(), fitted_on="test")
    p = tmp_path / "cal.json"
    cal.save(p)
    again = load_calibrator(p)
    assert again is not None and again(0.9) == cal(0.9) and again.fitted_on == "test"


def test_calibrate_script_fits_on_dev_and_saves(tmp_path):
    per_field = tmp_path / "per_field.csv"
    cols = ["engine", "mode", "split", "status", "confidence", "raw_confidence"]
    with per_field.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c, ok in overconfident_pairs():
            w.writerow({"engine": "tesseract", "mode": "pre", "split": "dev",
                        "status": "correct" if ok else "wrong", "confidence": c, "raw_confidence": c})
        w.writerow({"engine": "tesseract", "mode": "pre", "split": "test", "status": "missed",
                    "confidence": "", "raw_confidence": ""})
    out = tmp_path / "calibration.json"
    assert calibrate_main(["--per-field", str(per_field), "--out", str(out)]) == 0
    assert out.exists()
    assert calibrate_main(["--per-field", str(per_field), "--fit-on", "dev", "--engine", "paddle",
                           "--out", str(out)]) == 1      # no paddle rows: refuses instead of fitting on nothing


def test_small_groups_are_pooled_into_bins():
    pairs = [(0.50 + i / 100, i % 2 == 0) for i in range(40)]      # 40 different scores, one field each
    cal = Calibrator.fit(pairs)
    assert len(cal.points) <= 40 // 8


def test_calibrate_script_refuses_when_test_gets_worse(tmp_path):
    per_field = tmp_path / "per_field.csv"
    cols = ["engine", "mode", "split", "status", "confidence", "raw_confidence"]
    with per_field.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c, ok in overconfident_pairs():                           # dev: 0.90 is only 60% right
            w.writerow({"engine": "tesseract", "mode": "pre", "split": "dev",
                        "status": "correct" if ok else "wrong", "confidence": c, "raw_confidence": c})
        for _ in range(20):                                           # test: 0.90 is always right
            w.writerow({"engine": "tesseract", "mode": "pre", "split": "test",
                        "status": "correct", "confidence": 0.9, "raw_confidence": 0.9})
    out = tmp_path / "calibration.json"
    assert calibrate_main(["--per-field", str(per_field), "--out", str(out)]) == 2
    assert not out.exists()
    assert calibrate_main(["--per-field", str(per_field), "--out", str(out), "--force"]) == 0
    assert out.exists()
