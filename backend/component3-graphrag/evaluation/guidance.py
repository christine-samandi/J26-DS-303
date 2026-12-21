"""IRD notices: how well items are linked to rules, and do the notices agree with the Acts?

    python -m data_collection.notices      # once: split the downloaded notices into items
    python -m evaluation.guidance          # -> data/evaluation/guidance_scores.json

1. Linking: knowledge_graph.guidance's links against the hand-checked ground_truth/
   notice_links.csv (precision, recall; a link is right only with the right rule version).
   The linker's patterns were written while reading these same notices, so this checks that it
   works; it is not an independent test.
2. Agreement: for every linked version with a value, is that value stated in the notice item?
   The values come from the Acts (knowledge_graph.versions), the notice is IRD's separate
   statement of them, so agreement is an independent check of what C3 read from the law.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from c3_common.config import COMPONENT_DIR, get_settings
from data_collection.notices import load_notices
from knowledge_graph.guidance import guidance_rows


def _money(n) -> str:
    return f"{int(n):,}"


def _rate(r) -> str:
    return f"{float(r):g}"


def _stated(pattern: str, text: str) -> bool:
    return re.search(pattern, " ".join(text.split()), re.I) is not None


# A year split by a mid-year change (2019/20 at 1 January 2020) is stated pro rata: 9 months of
# the old value and 3 months of the new ("Rs. 525,000 [700,000 x 9/12]").
SHARES = ((1, "agrees"), (9 / 12, "agrees (9/12 of the year)"),
          (3 / 12, "agrees (3/12 of the year)"))  # fmt: skip


def value_check(version: dict, text: str) -> tuple[str, str]:
    """('agrees' | 'not stated' | 'no value', what was looked for) for one linked version."""
    kind, value = version.get("value_kind"), version.get("value")
    if kind == "bands" or isinstance(value, list):
        bands = value or []
        shown = ", ".join(f"{_money(up - lo) if up else 'balance'} at {_rate(rate)}%"
                          for lo, up, rate in bands)  # fmt: skip
        for share, verdict in SHARES:
            if all(_stated((rf"\b{re.escape(_money((up - lo) * share))}\D{{0,12}}"
                            rf"{re.escape(_rate(rate))}\b" if up
                            else rf"balance\D{{0,6}}{re.escape(_rate(rate))}\b"), text)
                   for lo, up, rate in bands):  # fmt: skip
                return verdict, shown
        return "not stated", shown
    if kind in ("amount", "cap") and value is not None:
        for share, verdict in SHARES:
            if _stated(rf"\b{re.escape(_money(value * share))}\b", text):
                return verdict, f"Rs. {_money(value)}"
        return "not stated", f"Rs. {_money(value)}"
    if kind in ("rate", "withholding") and value is not None:
        want = rf"\b{re.escape(_rate(value))}\s*%"
        found = _stated(want, text)
        if version.get("threshold"):
            found = found and _stated(rf"\b{re.escape(_money(version['threshold']))}\b", text)
            return ("agrees" if found else "not stated",
                    f"{_rate(value)}% above Rs. {_money(version['threshold'])}")  # fmt: skip
        return ("agrees" if found else "not stated", f"{_rate(value)}%")
    if version.get("threshold"):
        return ("agrees" if _stated(rf"\b{re.escape(_money(version['threshold']))}\b", text)
                else "not stated", f"Rs. {_money(version['threshold'])}")  # fmt: skip
    return ("no value", "-")


def gold_links(path: Path) -> set[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as f:
        return {(r["document_id"], r["item"], r["rule_id"]) for r in csv.DictReader(f)}


def evaluate(notices: list[dict], versions: list[dict], gold: set[tuple[str, str, str]]) -> dict:
    rows = guidance_rows(notices, versions)
    found = {(r["document_id"], r["item"], r["rule_id"]) for r in rows}
    right = found & gold
    by_id = {v["rule_id"]: v for v in versions}
    checks = []
    for r in rows:
        verdict, looked_for = value_check(by_id[r["rule_id"]], f"{r['heading'] or ''} {r['text']}")
        checks.append({"notice": r["reference"], "item": r["item"], "rule_id": r["rule_id"],
                       "value": looked_for, "verdict": verdict})  # fmt: skip
    with_value = [c for c in checks if c["verdict"] != "no value"]
    exact = [c for c in with_value if c["verdict"] == "agrees"]
    return {
        "notices": len(notices), "items": sum(len(n["items"]) for n in notices),
        "links_found": len(found), "links_expected": len(gold), "links_right": len(right),
        "precision": round(len(right) / len(found), 4) if found else None,
        "recall": round(len(right) / len(gold), 4) if gold else None,
        "wrong_links": sorted("/".join(x) for x in found - gold),
        "missed_links": sorted("/".join(x) for x in gold - found),
        "values_checked": len(with_value),
        "values_agree": sum(c["verdict"].startswith("agrees") for c in with_value),
        "values_agree_exactly": len(exact),
        "value_checks": checks,
    }  # fmt: skip


def _versions() -> list[dict]:
    from entity_recognition.chunking import load_chunks
    from knowledge_graph.versions import build_versions

    built = build_versions(load_chunks(get_settings().processed_dir))
    return [v.to_dict() for vs in built.values() for v in vs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the IRD notice links and values.")
    parser.add_argument("--out", type=Path, default=COMPONENT_DIR / "data" / "evaluation")
    args = parser.parse_args(argv)
    notices = load_notices()
    if not notices:
        print("No parsed notices. Run: python -m data_collection.notices")
        return 1
    result = evaluate(notices, _versions(), gold_links(COMPONENT_DIR / "ground_truth" /
                                                       "notice_links.csv"))  # fmt: skip
    print(f"{result['notices']} notices, {result['items']} items")
    print(f"links: {result['links_right']}/{result['links_found']} right (precision "
          f"{result['precision']:.2f}), {result['links_right']}/{result['links_expected']} "
          f"found (recall {result['recall']:.2f})")  # fmt: skip
    for w in result["wrong_links"]:
        print(f"  wrong:  {w}")
    for m in result["missed_links"]:
        print(f"  missed: {m}")
    print(f"\nvalues stated in the notice: {result['values_agree']}/{result['values_checked']} "
          f"({result['values_agree_exactly']} exactly, the rest pro rata for a split year)")
    for c in result["value_checks"]:
        if c["verdict"] != "no value":
            print(f"  {c['notice']:18} item {c['item']:>2}  {c['rule_id']:38} {c['value']:45} "
                  f"{c['verdict']}")  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "guidance_scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nWritten to {args.out / 'guidance_scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
