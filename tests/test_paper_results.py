"""results/paper/TABLES.md and summary.csv match the result files they are computed from."""

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_tables_are_up_to_date():
    subprocess.run([sys.executable, ROOT / "scripts/analysis/paper_results.py", "--check"], check=True)


def test_every_result_file_has_a_source():
    paper = ROOT / "results/paper"
    with (paper / "sources.csv").open() as f:
        listed = {row["file"] for row in csv.DictReader(f)}
    found = {str(p.relative_to(paper)) for p in paper.rglob("*") if p.is_file() and p.parent != paper}
    assert found - {f for f in found if f.endswith(".DS_Store")} == listed
