#!/usr/bin/env python3
"""Export markdown report to a simple PDF."""

import textwrap
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "report" / "project_report.md"
PDF_PATH = ROOT / "report" / "project_report.pdf"


def sanitize(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def write_wrapped(pdf: FPDF, text: str, height: int = 5) -> None:
    width = pdf.w - pdf.l_margin - pdf.r_margin
    for chunk in textwrap.wrap(text, width=100) or [""]:
        pdf.multi_cell(width, height, chunk)


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    for raw in MD_PATH.read_text().splitlines():
        line = sanitize(raw)
        if not line.strip():
            pdf.ln(3)
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 14)
            write_wrapped(pdf, line[2:], 7)
            pdf.set_font("Helvetica", size=10)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 12)
            write_wrapped(pdf, line[3:], 6)
            pdf.set_font("Helvetica", size=10)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            write_wrapped(pdf, line[4:], 5)
            pdf.set_font("Helvetica", size=10)
        elif line.startswith("|"):
            pdf.set_font("Courier", size=8)
            write_wrapped(pdf, line, 4)
            pdf.set_font("Helvetica", size=10)
        else:
            write_wrapped(pdf, line, 5)

    pdf.output(str(PDF_PATH))
    print(f"Wrote {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
