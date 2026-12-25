"""Generate a formatted Word (.docx) B.Tech Project Report for PlantGuard AI."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


def build_docx() -> Path:
    reports_dir = Path(__file__).resolve().parent
    md_path = reports_dir / "PROJECT_REPORT.md"
    out_path = reports_dir / "PROJECT_REPORT.docx"

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    in_table = False
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        # Skip markdown separator row (e.g. | :--- | :---: |)
        cleaned = [r for r in table_rows if not all(set(c.strip()) <= set(":-") for c in r)]
        if cleaned:
            tbl = doc.add_table(rows=len(cleaned), cols=len(cleaned[0]))
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(cleaned):
                for c_idx, val in enumerate(row):
                    cell = tbl.cell(r_idx, c_idx)
                    cell.text = val.replace("**", "").replace("`", "")
                    if r_idx == 0:
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.bold = True
            doc.add_paragraph()
        table_rows = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            cols = [c.strip() for c in stripped.strip("|").split("|")]
            table_rows.append(cols)
            continue
        elif in_table:
            in_table = False
            flush_table()

        if not stripped:
            continue
        if stripped == "---":
            doc.add_page_break()
            continue

        if stripped.startswith("# "):
            p = doc.add_heading(stripped[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("- "):
            doc.add_paragraph(stripped[2:].replace("**", "").replace("`", ""), style="List Bullet")
        else:
            p = doc.add_paragraph(stripped.replace("**", "").replace("`", ""))
            if stripped in {
                "A PROJECT REPORT",
                "RAYAT BAHRA UNIVERSITY",
                "MOHALI, PUNJAB",
                "DIPANSHU",
                "2301003514",
                "BACHELOR OF TECHNOLOGY",
                "COMPUTER SCIENCE AND ENGINEERING",
                "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING",
                "RAYAT BAHRA UNIVERSITY, MOHALI, PUNJAB",
            }:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.bold = True

        # Embed key figures right after their respective chapters
        if stripped.startswith("### 6.2 Held-Out Test Evaluation"):
            curves = reports_dir / "training_curves.png"
            cm = reports_dir / "confusion_matrix.png"
            if curves.exists():
                doc.add_picture(str(curves), width=Inches(5.8))
                cap = doc.add_paragraph("Figure 6.1: Training vs Validation Accuracy and Loss Curves")
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if cm.exists():
                doc.add_picture(str(cm), width=Inches(5.2))
                cap2 = doc.add_paragraph("Figure 6.2: Test Confusion Matrix (108 Test Images)")
                cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if in_table:
        flush_table()

    doc.save(out_path)
    print(f"Saved Word report to {out_path}")
    return out_path


if __name__ == "__main__":
    build_docx()
