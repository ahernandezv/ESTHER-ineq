"""Publication-ready exporters: Markdown, LaTeX (`booktabs`), HTML, Excel (`.xlsx`), and Word (`.docx`)."""

from __future__ import annotations

import html
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def _format_cell(val: object, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return str(bool(val))
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    if isinstance(val, (float, np.floating)):
        if abs(float(val)) >= 1e5:
            return f"{float(val):,.1f}"
        return f"{float(val):.{digits}f}"
    return str(val)


def dataframe_to_markdown(
    df: pd.DataFrame,
    title: str | None = None,
    footnote: str | None = None,
    digits: int = 4,
) -> str:
    """Format a DataFrame into clean GitHub-Flavored Markdown without requiring `tabulate`."""
    cols = [str(c) for c in df.columns]
    rows = [[_format_cell(v, digits=digits) for v in row] for row in df.itertuples(index=False)]

    widths = [len(c) for c in cols]
    for r in rows:
        for j, cell in enumerate(r):
            widths[j] = max(widths[j], len(cell))

    header = "| " + " | ".join(c.ljust(widths[j]) for j, c in enumerate(cols)) + " |"
    sep = "| " + " | ".join("-" * max(widths[j], 3) for j in range(len(cols))) + " |"
    body = [
        "| " + " | ".join(r[j].ljust(widths[j]) for j in range(len(cols))) + " |"
        for r in rows
    ]

    parts: list[str] = []
    if title:
        parts.append(f"### {title}\n")
    parts.append("\n".join([header, sep, *body]))
    if footnote:
        parts.append(f"\n\n*{footnote}*")
    return "\n".join(parts)


def _latex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = text
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def dataframe_to_latex(
    df: pd.DataFrame,
    caption: str | None = None,
    label: str | None = None,
    footnote: str | None = None,
    digits: int = 4,
) -> str:
    """Render a publication-grade LaTeX `booktabs` table."""
    cols = [_latex_escape(str(c)) for c in df.columns]
    align = []
    for c in df.columns:
        align.append("r" if pd.api.types.is_numeric_dtype(df[c]) else "l")
    col_spec = "".join(align)

    lines = [r"\begin{table}[htbp]", r"\centering"]
    if caption:
        lines.append(rf"\caption{{{_latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    lines.append(" & ".join(cols) + r" \\")
    lines.append(r"\midrule")

    for row in df.itertuples(index=False):
        cells = [_latex_escape(_format_cell(v, digits=digits)) for v in row]
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if footnote:
        lines.append(rf"\par\smallskip\footnotesize\emph{{{_latex_escape(footnote)}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def dataframe_to_html(
    df: pd.DataFrame,
    title: str | None = None,
    footnote: str | None = None,
    digits: int = 4,
) -> str:
    """Render a clean academic HTML table suitable for Jupyter, Quarto, and web reports."""
    style = (
        "border-collapse:collapse;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
        "font-size:13px;color:#1e293b;margin:8px 0;"
    )
    parts = ['<div class="esther-ineq-table">']
    if title:
        parts.append(
            f'<div style="font-weight:600;font-size:14px;margin-bottom:6px;color:#0f172a;">'
            f"{html.escape(title)}</div>"
        )
    parts.append(f'<table style="{style}">')
    parts.append("<thead><tr style='border-top:2px solid #0f172a;border-bottom:1.5px solid #334155;'>")
    for c in df.columns:
        ta = "right" if pd.api.types.is_numeric_dtype(df[c]) else "left"
        parts.append(
            f'<th style="padding:6px 10px;text-align:{ta};font-weight:600;background:#f8fafc;">'
            f"{html.escape(str(c))}</th>"
        )
    parts.append("</tr></thead><tbody>")

    for idx, row in enumerate(df.itertuples(index=False)):
        bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        parts.append(f'<tr style="background:{bg};border-bottom:1px solid #e2e8f0;">')
        for c, v in zip(df.columns, row):
            ta = "right" if pd.api.types.is_numeric_dtype(df[c]) else "left"
            parts.append(
                f'<td style="padding:5px 10px;text-align:{ta};">'
                f"{html.escape(_format_cell(v, digits=digits))}</td>"
            )
        parts.append("</tr>")

    parts.append("</tbody></table>")
    if footnote:
        parts.append(
            f'<div style="font-size:11.5px;color:#475569;margin-top:6px;white-space:pre-line;">'
            f"{html.escape(footnote)}</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def dataframe_to_excel(
    df: pd.DataFrame,
    path: str | Path,
    sheet_name: str = "ESTHER_Ineq",
    title: str | None = None,
    footnote: str | None = None,
) -> Path:
    """Export formatted table and STROBE-Equity footnote to `.xlsx` via `openpyxl`."""
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    except ImportError as exc:
        raise ImportError(
            "Excel export requires `openpyxl`. Install via `pip install \"esther-ineq[office]\"`."
        ) from exc

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]

    cur_row = 1
    if title:
        ws.cell(row=cur_row, column=1, value=title).font = Font(bold=True, size=12)
        cur_row += 2

    thin = Side(style="thin", color="CBD5E1")
    top_thick = Side(style="medium", color="0F172A")
    bot_thick = Side(style="medium", color="0F172A")
    header_fill = PatternFill("solid", fgColor="F1F5F9")

    for j, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=cur_row, column=j, value=str(col_name))
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.border = Border(top=top_thick, bottom=thin)

    cur_row += 1
    n_rows = len(df)
    for i, row in enumerate(df.itertuples(index=False)):
        is_last = i == n_rows - 1
        for j, val in enumerate(row, start=1):
            clean_val = None if (isinstance(val, float) and np.isnan(val)) else val
            if isinstance(clean_val, np.generic):
                clean_val = clean_val.item()
            c = ws.cell(row=cur_row, column=j, value=clean_val)
            if isinstance(clean_val, float):
                c.number_format = "0.0000"
            if is_last:
                c.border = Border(bottom=bot_thick)
        cur_row += 1

    if footnote:
        cur_row += 1
        fn_cell = ws.cell(row=cur_row, column=1, value=footnote)
        fn_cell.font = Font(italic=True, size=9, color="475569")
        fn_cell.alignment = Alignment(wrap_text=True)

    for col_cells in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
        ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 3, 12), 48)

    wb.save(out_path)
    return out_path


def dataframe_to_word(
    df: pd.DataFrame,
    path: str | Path,
    title: str | None = None,
    footnote: str | None = None,
    digits: int = 4,
) -> Path:
    """Export publication table and STROBE-Equity note to `.docx`.

    Uses `python-docx` if installed; otherwise falls back to a self-contained
    OpenXML `.docx` generator so `.to_word()` works with zero extra dependencies.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import docx  # type: ignore

        doc = docx.Document()
        if title:
            doc.add_heading(title, level=2)
        table = doc.add_table(rows=1, cols=len(df.columns))
        hdr_cells = table.rows[0].cells
        for j, col_name in enumerate(df.columns):
            hdr_cells[j].text = str(col_name)
        for row in df.itertuples(index=False):
            row_cells = table.add_row().cells
            for j, val in enumerate(row):
                row_cells[j].text = _format_cell(val, digits=digits)
        if footnote:
            p = doc.add_paragraph(footnote)
            for run in p.runs:
                run.italic = True
        doc.save(out_path)
        return out_path
    except ImportError:
        return _write_minimal_openxml_docx(df, out_path, title=title, footnote=footnote, digits=digits)


def _write_minimal_openxml_docx(
    df: pd.DataFrame,
    out_path: Path,
    title: str | None,
    footnote: str | None,
    digits: int,
) -> Path:
    """Self-contained standard-compliant OpenXML `.docx` writer using Python `zipfile`."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    body_parts: list[str] = []
    if title:
        body_parts.append(
            f"<w:p><w:r><w:rPr><w:b/><w:sz w:val='26'/></w:rPr>"
            f"<w:t>{html.escape(title)}</w:t></w:r></w:p>"
        )

    # Table XML with top/bottom borders (academic three-line style)
    tbl_pr = (
        "<w:tblPr><w:tblBorders>"
        "<w:top w:val='single' w:sz='12' w:space='0' w:color='0F172A'/>"
        "<w:bottom w:val='single' w:sz='12' w:space='0' w:color='0F172A'/>"
        "<w:insideH w:val='single' w:sz='4' w:space='0' w:color='CBD5E1'/>"
        "</w:tblBorders></w:tblPr>"
    )
    rows_xml: list[str] = []

    hdr_cells = "".join(
        f"<w:tc><w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{html.escape(str(c))}</w:t></w:r></w:p></w:tc>"
        for c in df.columns
    )
    rows_xml.append(f"<w:tr>{hdr_cells}</w:tr>")

    for row in df.itertuples(index=False):
        cells_xml = "".join(
            f"<w:tc><w:p><w:r><w:t>{html.escape(_format_cell(v, digits=digits))}</w:t></w:r></w:p></w:tc>"
            for v in row
        )
        rows_xml.append(f"<w:tr>{cells_xml}</w:tr>")

    body_parts.append(f"<w:tbl>{tbl_pr}{''.join(rows_xml)}</w:tbl>")

    if footnote:
        for line in footnote.splitlines():
            body_parts.append(
                f"<w:p><w:r><w:rPr><w:i/><w:sz w:val='18'/></w:rPr>"
                f"<w:t>{html.escape(line)}</w:t></w:r></w:p>"
            )

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)

    return out_path
