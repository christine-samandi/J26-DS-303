"""IRD notices to taxpayers: split each notice into its numbered items.

    python -m data_collection.notices        # raw_regulatory_docs -> data/processed/notices/

A notice explains, in plain words, what an amendment Act changed ("1. Personal Relief",
"2. Revision of Income Tax Rates", ...). It is guidance, not law: C3's rules and values still
come from the Acts. Each numbered item becomes one item here (item "0" is any text before the
first numbered item); knowledge_graph.guidance links items to the rule versions they explain.
Worked examples after an "Illustrations" heading are left out.

Items are written to data/processed/notices/, apart from the Act chunks, so they never enter
the text index that rules are retrieved with.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from c3_common.config import get_settings
from data_collection.manifest import read_manifest
from data_collection.sources import load_registry

REFERENCE = re.compile(r"\b((?:SEC/)?PN/[A-Z]+/\d{4}[-/]\s?\d{2}(?:\s*\(Revised\))?)")
DATE = re.compile(r"\b(\d{2})[./](\d{2})[./](\d{4})\b")
ITEM = re.compile(r"^(\d{1,2})\.\s*([A-Z(“\"].*)?$")
END = re.compile(r"^(Commissioner[- ]General of Inland Revenue|Illustrations)\s*$")
# banner and page furniture printed on every page (not part of any item)
FURNITURE = re.compile(
    r"^(`|\d{1,2}|INLAND REVENUE DEPARTMENT|Notice to (the )?(Taxpayers|Individuals)"
    r"|Amendments to the Inland Revenue Act, No\. 24 of 2017"
    r"|Changes to the Inland Revenue Act, No\. 24 of 2017 as"
    r"|passed in Parliament on .*|Instructions on the 4th Installment Payment"
    r"|for the Year of Assessment \d{4}/\d{4})\s*$"
)


def _continues(heading: str) -> bool:
    """A heading the PDF wrapped: it ends mid-phrase or leaves a bracket open."""
    return (heading.count("(") > heading.count(")")
            or re.search(r"\b(and|or|of|to|the|from|for|in|on|with|as)$|[-–(,]$", heading)
            is not None)  # fmt: skip


def _lines(pages: list[str]) -> list[tuple[int, str]]:
    """(page, line) with blank lines and page furniture removed."""
    out = []
    for number, text in enumerate(pages, 1):
        for line in text.splitlines():
            line = " ".join(line.split())
            if line and not FURNITURE.match(line):
                out.append((number, line))
    return out


def notice_items(pages: list[str], document_id: str) -> dict:
    """The notice's reference, date and numbered items, from the text of its pages."""
    lines = _lines(pages)
    head = " ".join(line for _, line in lines[:4])
    ref = REFERENCE.search(head)
    day = DATE.search(head)
    items: list[dict] = []
    current = {"item": "0", "heading": None, "page_start": 1, "lines": []}
    expected, i = 1, 0
    while i < len(lines):
        page, line = lines[i]
        if END.match(line):
            break
        m = ITEM.match(line)
        if m and int(m[1]) == expected:  # numbered items run 1, 2, 3...: no false starts
            heading = m[2]
            if heading is None and i + 1 < len(lines):  # "1." alone, heading on the next line
                i += 1
                heading = lines[i][1]
            for _ in range(2):  # a heading wraps over at most three lines
                if _continues(heading) and i + 1 < len(lines) and not ITEM.match(lines[i + 1][1]):
                    i += 1
                    heading = f"{heading} {lines[i][1]}"
            items.append(current)
            current = {"item": m[1], "heading": heading.strip(), "page_start": page,
                       "lines": []}  # fmt: skip
            expected += 1
        elif not (ref and ref[1] in line) and not (day and line == day[0]):
            current["lines"].append(line)
        current["page_end"] = page
        i += 1
    items.append(current)
    slug = document_id.removeprefix("DOC-")
    out = []
    for it in items:
        text = " ".join(it.pop("lines")).strip()
        if not text and it["item"] == "0":
            continue
        out.append(it | {"chunk_id": f"CHUNK-{slug}-N{int(it['item']):03d}", "text": text,
                         "page_end": it.get("page_end", it["page_start"])})  # fmt: skip
    return {
        "document_id": document_id,
        "reference": ref[1].replace(" ", "") if ref else None,
        "date": datetime.strptime("/".join(day.groups()), "%d/%m/%Y").date().isoformat()
        if day else None,
        "items": out,
    }  # fmt: skip


def read_text_pages(pdf_path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text", sort=True) for page in doc]  # reading order


def parse_notices(raw_dir: Path, out_dir: Path) -> list[dict]:
    registry = load_registry()
    manifest = read_manifest(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed = []
    for doc in registry.documents:
        if doc.document_type != "notice" or doc.document_id not in manifest:
            continue
        notice = notice_items(read_text_pages(raw_dir / doc.filename), doc.document_id)
        notice |= {"title": doc.title, "url": doc.url, "document_type": doc.document_type,
                   "registry_date": doc.certified_date.isoformat()}  # fmt: skip
        if notice["date"] != notice["registry_date"]:
            notice["warning"] = f"date on the notice {notice['date']} differs from the registry"
        (out_dir / f"{doc.document_id}.json").write_text(
            json.dumps(notice, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        parsed.append(notice)
    return parsed


def load_notices(processed_dir: Path | None = None) -> list[dict]:
    """Every parsed notice (empty when none have been parsed)."""
    folder = Path(processed_dir or get_settings().processed_dir) / "notices"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("DOC-*.json"))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split IRD notices into numbered items.")
    parser.parse_args(argv)
    settings = get_settings()
    notices = parse_notices(settings.raw_docs_dir, settings.processed_dir / "notices")
    if not notices:
        print("No notices downloaded. Run: python -m data_collection.download")
        return 1
    for n in notices:
        print(f"{n['document_id']:28} {n['reference']:20} {n['date']}  {len(n['items'])} items"
              + (f"  WARNING: {n['warning']}" if n.get("warning") else ""))  # fmt: skip
    print(f"\nWritten to {settings.processed_dir / 'notices'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
