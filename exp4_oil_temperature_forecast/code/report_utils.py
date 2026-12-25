"""Helpers for building an editable Chinese academic report with python-docx."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Iterable, Sequence

from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x22, 0x2A, 0x35)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT_GRAY = RGBColor(0x7F, 0x7F, 0x7F)
ORANGE = RGBColor(0xB8, 0x5C, 0x2E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_rfonts(rpr, ascii_font: str | None = None, east_font: str | None = None) -> None:
    """Set ascii/hAnsi and East-Asian fonts on a run properties element."""
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    if ascii_font:
        rfonts.set(qn("w:ascii"), ascii_font)
        rfonts.set(qn("w:hAnsi"), ascii_font)
        rfonts.set(qn("w:cs"), ascii_font)
    if east_font:
        rfonts.set(qn("w:eastAsia"), east_font)


def style_fonts(style, ascii_font: str, east_font: str, size: float | None = None) -> None:
    style.font.name = ascii_font
    if size is not None:
        style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    set_rfonts(rpr, ascii_font, east_font)


def ensure_styles(doc) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    style_fonts(normal, "Times New Roman", "宋体", 10.5)
    for name, size in [("Heading 1", 16), ("Heading 2", 13.5), ("Heading 3", 11.5)]:
        try:
            st = styles[name]
        except KeyError:
            continue
        style_fonts(st, "Arial", "微软雅黑", size)
        st.font.color.rgb = NAVY if name != "Heading 3" else RGBColor(0x33, 0x33, 0x33)
        st.font.bold = name == "Heading 3"
        st.paragraph_format.keep_with_next = True
    try:
        st = styles["FrontTitle"]
        style_fonts(st, "Arial", "微软雅黑")
    except KeyError:
        pass

    def new_or_get(name: str, base="Normal"):
        try:
            return styles[name]
        except KeyError:
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = styles[base]
            return st

    body = new_or_get("报告正文")
    style_fonts(body, "Times New Roman", "宋体", 12)
    body.font.color.rgb = DARK
    pf = body.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Pt(24)
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.widow_control = True

    cap = new_or_get("图注表注")
    style_fonts(cap, "Times New Roman", "宋体", 10.5)
    cap.font.color.rgb = DARK
    cp = cap.paragraph_format
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.first_line_indent = Pt(0)
    cp.line_spacing = 1.15
    cp.space_before = Pt(3)
    cp.space_after = Pt(9)
    cp.keep_together = True

    note = new_or_get("表下注释")
    style_fonts(note, "Times New Roman", "宋体", 9)
    note.font.color.rgb = GRAY
    npf = note.paragraph_format
    npf.first_line_indent = Pt(0)
    npf.line_spacing = 1.1
    npf.space_before = Pt(1)
    npf.space_after = Pt(8)

    cell = new_or_get("表格文字")
    style_fonts(cell, "Times New Roman", "宋体", 9.5)
    cell.font.color.rgb = DARK
    cpf = cell.paragraph_format
    cpf.first_line_indent = Pt(0)
    cpf.line_spacing = 1.05
    cpf.space_before = Pt(1)
    cpf.space_after = Pt(1)

    formula = new_or_get("公式")
    style_fonts(formula, "Cambria Math", "宋体", 11.5)
    formula.font.color.rgb = DARK
    fpf = formula.paragraph_format
    fpf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fpf.first_line_indent = Pt(0)
    fpf.line_spacing = 1.2
    fpf.space_before = Pt(4)
    fpf.space_after = Pt(6)
    fpf.keep_together = True

    code = new_or_get("代码块")
    style_fonts(code, "Consolas", "等线", 9)
    code.font.color.rgb = DARK
    kpf = code.paragraph_format
    kpf.first_line_indent = Pt(0)
    kpf.line_spacing = 1.05
    kpf.space_before = Pt(1)
    kpf.space_after = Pt(1)


def add_text_runs(par, text: str, *, ascii_font="Times New Roman", east_font="宋体", size=12, color=DARK, bold=False) -> None:
    """Add text, interpreting $...$ as simple math with _{...} and ^{...}."""
    segments = re.split(r"(\$[^$]+\$)", text)
    for seg in segments:
        if not seg:
            continue
        is_math = seg.startswith("$") and seg.endswith("$") and len(seg) >= 2
        content = seg[1:-1] if is_math else seg
        # Support both explicit groups (_{i,h}, ^{1008}) and one-character
        # scripts (x_t, l^2, B_F, w^T).
        token = re.compile(
            r"(_\{[^{}]*\}|_[A-Za-z0-9]|\^\{[^{}]*\}|\^[A-Za-z0-9+\-])"
        )
        for part in token.split(content):
            if not part:
                continue
            r = par.add_run()
            r.bold = bold
            r.font.color.rgb = color
            r.font.size = Pt(size)
            if is_math:
                r.font.name = "Cambria Math"
                set_rfonts(r._element.get_or_add_rPr(), "Cambria Math", east_font)
                r.italic = False
                if part.startswith("_{") and part.endswith("}"):
                    r.text = part[2:-1]
                    r.font.subscript = True
                elif part.startswith("_") and len(part) == 2:
                    r.text = part[1]
                    r.font.subscript = True
                elif part.startswith("^{") and part.endswith("}"):
                    r.text = part[2:-1]
                    r.font.superscript = True
                elif part.startswith("^") and len(part) == 2:
                    r.text = part[1]
                    r.font.superscript = True
                else:
                    r.text = part
            else:
                r.text = part
                r.font.name = ascii_font
                set_rfonts(r._element.get_or_add_rPr(), ascii_font, east_font)


def body(doc, text: str, *, no_indent=False, size=12, align=None, space_after=None, keep_with_next=False):
    p = doc.add_paragraph(style="报告正文")
    add_text_runs(p, text, size=size)
    if no_indent:
        p.paragraph_format.first_line_indent = Pt(0)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep_with_next:
        p.paragraph_format.keep_with_next = True
    return p


def formula(doc, text: str, *, number: str | None = None):
    """Centered display formula; optional equation number at the right tab."""
    p = doc.add_paragraph(style="公式")
    # Use an inner plain text run sequence from add_text_runs at paragraph level.
    add_text_runs(p, text, ascii_font="Cambria Math", east_font="宋体", size=11.5, color=DARK)
    return p


def heading(doc, text: str, level: int = 1):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    # Make East Asian font explicit on the run as well (renderer safety).
    r.font.name = "Arial"
    set_rfonts(r._element.get_or_add_rPr(), "Arial", "微软雅黑")
    r.font.color.rgb = NAVY if level < 3 else RGBColor(0x33, 0x33, 0x33)
    r.font.size = Pt({1: 16, 2: 13.5, 3: 11.5}.get(level, 11))
    r.bold = level >= 2
    p.paragraph_format.keep_with_next = True
    return p


def caption(doc, text: str):
    p = doc.add_paragraph(style="图注表注")
    # Caption label is bold; remaining text normal.
    m = re.match(r"^((?:图|表)\s*4-\d+)\s*(.*)$", text)
    if m:
        r = p.add_run(m.group(1) + "　")
        r.bold = True
        r.font.color.rgb = NAVY
        r.font.name = "Times New Roman"
        set_rfonts(r._element.get_or_add_rPr(), "Times New Roman", "宋体")
        r.font.size = Pt(10.5)
        r2 = p.add_run(m.group(2))
        r2.font.color.rgb = DARK
        r2.font.size = Pt(10.5)
        r2.font.name = "Times New Roman"
        set_rfonts(r2._element.get_or_add_rPr(), "Times New Roman", "宋体")
    else:
        add_text_runs(p, text, size=10.5)
    return p


def _set_cell_shading(cell, fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    # CT_TcPr order: tcW, gridSpan, ... , tcBorders, shd, ... , tcMar.
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    mar = tcPr.find(qn("w:tcMar"))
    if mar is not None:
        mar.addprevious(shd)
    else:
        tcPr.append(shd)


def _set_cell_margins(cell, top=55, bottom=55, left=85, right=85) -> None:
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    mar = tcPr.find(qn("w:tcMar"))
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tcPr.append(mar)
    for tag, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)


def _table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for key, sz, color in [
        ("top", "10", "1F4E79"),
        ("bottom", "10", "1F4E79"),
        ("insideH", "4", "C9D6E3"),
    ]:
        el = OxmlElement(f"w:{key}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    for key in ["left", "right", "insideV"]:
        el = OxmlElement(f"w:{key}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def table(doc, headers: Sequence[str], rows: Sequence[Sequence[str]], widths_cm: Sequence[float], *, font_size=9.5, first_col_left=False, align_cols: Sequence[str] | None = None, highlight_last=False):
    """Add a compact three-line-style table with navy header and alternating rows."""
    ncol = len(headers)
    assert len(widths_cm) == ncol
    t = doc.add_table(rows=1 + len(rows), cols=ncol)
    # Keep the preceding table caption on the same page as the table.
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    _table_borders(t)
    # Fixed layout prevents Word/LibreOffice from re-distributing widths.
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for j, w in enumerate(widths_cm):
        t.columns[j].width = Cm(w)
    for i, trow in enumerate(t.rows):
        for j, cell in enumerate(trow.cells):
            cell.width = Cm(widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell)
            # Remove default paragraph spacing/style.
            p = cell.paragraphs[0]
            p.style = doc.styles["表格文字"]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            # Ask Word/LibreOffice not to split a short table across pages.
            # The last row is allowed to end the chain.
            if i < len(t.rows) - 1:
                p.paragraph_format.keep_with_next = True
            text = headers[j] if i == 0 else str(rows[i - 1][j])
            al = "center"
            if align_cols and j < len(align_cols):
                al = align_cols[j]
            elif i > 0 and first_col_left and j == 0:
                al = "left"
            elif i > 0 and j == 0 and not first_col_left:
                al = "left"
            p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER, "right": WD_ALIGN_PARAGRAPH.RIGHT}.get(al, WD_ALIGN_PARAGRAPH.CENTER)
            if i == 0:
                _set_cell_shading(cell, "1F4E79")
                add_text_runs(
                    p, text, ascii_font="Arial", east_font="微软雅黑",
                    size=font_size, color=WHITE, bold=True,
                )
            else:
                if highlight_last and i == len(rows):
                    _set_cell_shading(cell, "E8F1EF")
                elif i % 2 == 0:
                    _set_cell_shading(cell, "F2F6FA")
                add_text_runs(
                    p, text, size=font_size, color=DARK,
                    bold=bool(highlight_last and i == len(rows)),
                )
        # Avoid row splitting across pages.
        trPr = trow._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if i == 0:
            # Repeat header row when a table crosses a page.
            hdr = OxmlElement("w:tblHeader")
            trPr.append(hdr)
    return t


def add_note(doc, text: str):
    p = doc.add_paragraph(style="表下注释")
    add_text_runs(p, text, size=9, color=GRAY)
    return p


def add_picture(doc, path: Path, width_cm: float, cap: str | None = None, *, space_before=5, space_after=2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = cap is not None
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    if cap:
        caption(doc, cap)
    return p


def add_page_field(par, *, size=10, color=GRAY):
    """Append a PAGE field to a paragraph."""
    run = par.add_run()
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.name = "Times New Roman"
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(txt)
    run._r.append(fld_end)


def toc_line(doc, text: str, page, level: int):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0 if level == 1 else 0.9)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(9 if level == 1 else 2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.6), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5 if level == 1 else 10.5)
    r.font.color.rgb = NAVY if level == 1 else RGBColor(0x40, 0x40, 0x40)
    r.bold = level == 1
    set_rfonts(r._element.get_or_add_rPr(), "Times New Roman", "宋体")
    r2 = p.add_run("\t" + str(page))
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11 if level == 1 else 10.5)
    r2.font.color.rgb = NAVY if level == 1 else RGBColor(0x40, 0x40, 0x40)
    return p
