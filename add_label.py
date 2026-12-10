"""Add one labelled job ad without Excel.

Usage:  python add_label.py
It picks the next id (a01, a02, ...), opens Notepad for the ad text,
then asks for each label field and appends a row to data/labels.csv.
"""
import csv
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "data" / "labels.csv"
PRIVATE = ROOT / "data" / "private"
COLUMNS = ["id", "url", "source", "date_found", "title", "company", "location",
           "salary_aed_month", "required_skills", "decision", "notes"]


def existing_rows() -> list[dict]:
    if not LABELS.exists():
        return []
    with LABELS.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def next_id(rows: list[dict]) -> str:
    """First saved ad without a label, otherwise the next free id."""
    labelled = {r["id"] for r in rows}
    saved = sorted(p.stem for p in PRIVATE.glob("a*.txt")) if PRIVATE.exists() else []
    for stem in saved:
        if stem not in labelled:
            return stem
    used = labelled | set(saved)
    n = 1
    while f"a{n:02d}" in used:
        n += 1
    return f"a{n:02d}"


def ask(prompt: str, required: bool = True, check=None) -> str:
    while True:
        value = input(f"{prompt}: ").strip()
        if not value and not required:
            return ""
        if value and (check is None or check(value)):
            return value
        print("  Please try again.")


def main() -> None:
    rows = existing_rows()
    suggested = next_id(rows)
    ad_id = input(f"Ad id [{suggested}] (press Enter to accept, or type an existing file's id): ").strip() or suggested
    if any(r["id"] == ad_id for r in rows):
        sys.exit(f"FAIL - {ad_id} is already in data/labels.csv.")

    PRIVATE.mkdir(parents=True, exist_ok=True)
    ad_file = PRIVATE / f"{ad_id}.txt"
    if not ad_file.exists():
        ad_file.touch()
        print(f"Paste the full ad into Notepad, press Ctrl+S, then close Notepad.")
        if sys.platform == "win32":
            subprocess.run(["notepad.exe", str(ad_file)])
        else:
            input(f"Paste the ad into {ad_file}, then press Enter.")
    if not ad_file.read_text(encoding="utf-8", errors="ignore").strip():
        sys.exit(f"FAIL - {ad_file.name} is empty. Paste the ad and run this again.")

    is_number = lambda v: re.fullmatch(r"\d+(\.\d+)?", v) is not None  # noqa: E731
    row = {
        "id": ad_id,
        "url": ask("Ad URL"),
        "source": ask("Source (Indeed, NaukriGulf, LinkedIn...)"),
        "date_found": date.today().isoformat(),
        "title": ask("Job title (as in the ad)"),
        "company": ask("Company"),
        "location": ask("Location, city first (e.g. Dubai, UAE)"),
        "salary_aed_month": ask("Top of salary range in AED per month, numbers only (Enter if not listed)",
                                required=False, check=is_number),
        "required_skills": ask("Required skills, separated by ;"),
        "decision": ask("Your decision: Apply or Skip", check=lambda v: v.capitalize() in ("Apply", "Skip")).capitalize(),
        "notes": ask("Notes (optional)", required=False),
    }
    new_file = not LABELS.exists() or LABELS.stat().st_size == 0
    with LABELS.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"OK - {ad_id} saved. {len(rows) + 1} ads labelled so far.")
    print(f"Try it:  python run.py data\\private\\{ad_id}.txt --dry-run")


if __name__ == "__main__":
    main()
