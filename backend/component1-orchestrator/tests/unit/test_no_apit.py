"""No-APIT case: the employer deducted nothing, so the full tax is payable."""

from decimal import Decimal as D

from tax_calculation_agent.engine import calculate
from tax_calculation_agent.ruleset import load_seed_rules

RULES = load_seed_rules("2025/26")


def step_ids(result):
    return [s.step_id for s in result.steps]


def test_salary_with_no_apit_pays_full_tax():
    r = calculate(D(3000000), D(0), RULES)
    assert r.total_tax == D(96000)
    assert r.tax_payable == D(96000)
    assert r.refund == D(0)
    assert "S6_PAYABLE" in step_ids(r)
    assert "S6_REFUND" not in step_ids(r)


def test_no_apit_matches_apit_case_plus_apit():
    with_apit = calculate(D(3000000), D(50000), RULES)
    no_apit = calculate(D(3000000), D(0), RULES)
    assert no_apit.tax_payable == with_apit.tax_payable + D(50000)


def test_income_below_relief_and_no_apit_owes_nothing():
    r = calculate(D(1500000), D(0), RULES)
    assert r.total_tax == D(0)
    assert r.tax_payable == D(0)
    assert r.refund == D(0)
