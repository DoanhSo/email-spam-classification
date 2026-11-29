"""Build the Word & PDF report matching the course sample PDF layout:
cover (framed) + MỤC LỤC + LỜI CẢM ƠN (own page) + chapters I–IV + KẾT LUẬN + TÀI LIỆU THAM KHẢO.

Usage: python reports/bao-cao/build_docx.py [--allow-missing-figures] [--output PATH] [--export-pdf]
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "BaoCao_Nhom12_SpamEmail.docx"
DEFAULT_PDF = HERE / "BaoCao_Nhom12_SpamEmail.pdf"
FONT = "Times New Roman"
LOGO = HERE / "figures" / "logo-dhtl.png"
COVER_TOP = [("TRƯỜNG ĐẠI HỌC THỦY LỢI", 14, True), ("KHOA CÔNG NGHỆ THÔNG TIN", 14, True)]
TEAM = [
    "Giảng viên: Trần Mạnh Tuấn",
    "Nhóm sinh viên thực hiện: Nhóm 12 – Lớp 65CNTT",
    "1. Nguyễn Quốc Doanh – 2351060429",
    "2. Nguyễn Thái Dương – 2351060435",
    "3. Lê Hữu Hiệu – 2351060446",
    "4. Thân Đức Minh – 2351060467",
]
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
CENTERED_H1 = {"LỜI CẢM ƠN", "KẾT LUẬN", "TÀI LIỆU THAM KHẢO"}
PAGE_BREAK_BEFORE_H1 = {"I. Mô tả bài toán", "KẾT LUẬN"}


def _set_font(style, size: float, bold: bool | None = None) -> None:
    style.font.name, style.font.size = FONT, Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(key), FONT)
    for key in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(key), None)


def _field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    run.font.name, run.font.size = FONT, Pt(12)
    for kind, text in (("begin", None), (None, instruction), ("separate", None), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def _header_bottom_rule(paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "000000")
    pBdr.append(bottom)
    pPr.append(pBdr)


def make_reference(path: Path) -> None:
    path.write_bytes(_default_reference())
    document = Document(path)
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin, section.right_margin = Cm(3), Cm(2)
    section.top_margin, section.bottom_margin = Cm(2), Cm(2)
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if name in [s.name for s in document.styles]:
            style = document.styles[name]
            _set_font(style, 13)
            style.paragraph_format.line_spacing = 1.3
            style.paragraph_format.space_after = Pt(4)
            if name != "Compact":
                style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for level, size in ((1, 15), (2, 14), (3, 13), (4, 13)):
        style = document.styles[f"Heading {level}"]
        _set_font(style, size, True)
        style.font.italic = level in (3, 4)
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(10), Pt(4)
    by_name = {style.name: style for style in document.styles}
    if "Source Code" in by_name:
        code = by_name["Source Code"]
        code.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        code.paragraph_format.line_spacing = 1.08
        code.paragraph_format.space_before = Pt(2)
        code.paragraph_format.space_after = Pt(2)
        code.font.name = "Consolas"
        code.font.size = Pt(9.5)
    if "Verbatim Char" in by_name:
        vchar = by_name["Verbatim Char"]
        vchar.font.name = "Consolas"
        vchar.font.size = Pt(9.5)
    for name in ("Image Caption", "Table Caption", "Caption"):
        if name in by_name:
            _set_font(by_name[name], 12, False)
            by_name[name].font.italic = True
            by_name[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Match sample PDF running headers & right-aligned page numbers
    document.settings.odd_and_even_pages_header_footer = True
    odd_hp = section.header.paragraphs[0]
    odd_hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    odd_run = odd_hp.add_run("Nhóm 12")
    odd_run.font.name, odd_run.font.size, odd_run.font.italic = FONT, Pt(12), True
    _header_bottom_rule(odd_hp)

    even_hp = section.even_page_header.paragraphs[0]
    even_hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    even_run = even_hp.add_run("Khai phá dữ liệu")
    even_run.font.name, even_run.font.size, even_run.font.italic = FONT, Pt(12), True
    _header_bottom_rule(even_hp)

    for footer in (section.footer, section.even_page_footer):
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _field(fp, "PAGE")
    document.save(path)


def _default_reference() -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "reference.docx"
        pypandoc.convert_text("x", "docx", format="md", outputfile=str(target))
        return target.read_bytes()


def prepare_markdown(content_dir: Path, allow_missing_figures: bool) -> str:
    parts, missing = [], []
    for path in sorted(content_dir.glob("*.md")):
        def replace(match: re.Match) -> str:
            caption, target = match.group(1), match.group(2)
            resolved = (HERE / target).resolve()
            if resolved.is_file():
                return f"![{caption}]({resolved.as_posix()})"
            missing.append(target)
            return f"**[Chèn {caption}]**"
        parts.append(IMAGE.sub(replace, path.read_text(encoding="utf-8")))
    if missing and not allow_missing_figures:
        raise FileNotFoundError("Missing figures: " + ", ".join(missing))
    return "\n\n".join(parts)


def _style_table(table) -> None:
    properties = table._tbl.tblPr
    layout = properties.find(qn("w:tblLayout"))
    if layout is not None:
        properties.remove(layout)
    autofit = OxmlElement("w:tblLayout")
    autofit.set(qn("w:type"), "autofit")
    properties.append(autofit)

    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        for key, value in (("w:val", "single"), ("w:sz", "4"), ("w:space", "0"), ("w:color", "000000")):
            element.set(qn(key), value)
        borders.append(element)
    properties.append(borders)

    n_cols = len(table.columns)
    font_pt = 9.5 if n_cols >= 7 else 10.5

    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx, cell in enumerate(row.cells):
            if r_idx == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "EDF2F7")
                tcPr.append(shd)
            for cell_paragraph in cell.paragraphs:
                cell_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if (r_idx == 0 or n_cols >= 7) else WD_ALIGN_PARAGRAPH.LEFT
                if n_cols >= 7 and c_idx == 0 and r_idx > 0:
                    cell_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                cell_paragraph.paragraph_format.line_spacing = 1.15
                cell_paragraph.paragraph_format.space_before = Pt(2)
                cell_paragraph.paragraph_format.space_after = Pt(2)
                for run in list(cell_paragraph.runs):
                    if ";;" in run.text:
                        parts = [seg.strip() for seg in run.text.split(";;")]
                        run.text = parts[0]
                        for extra in parts[1:]:
                            run.add_break()
                            tail_run = cell_paragraph.add_run(extra)
                            tail_run.font.name = FONT
                            tail_run.font.size = Pt(font_pt)
                            tail_run.font.bold = False
                for run in cell_paragraph.runs:
                    run.font.size = Pt(font_pt)
                    if r_idx == 0:
                        run.font.bold = True


def _cover_section(paragraph) -> None:
    """End the cover in its own section: framed page matching sample PDF, no header/footer."""
    sect = OxmlElement("w:sectPr")
    size = OxmlElement("w:pgSz")
    for key, value in (("w:w", "11906"), ("w:h", "16838")):
        size.set(qn(key), value)
    margin = OxmlElement("w:pgMar")
    for key, value in (("top", 1134), ("right", 1134), ("bottom", 1134), ("left", 1701),
                       ("header", 567), ("footer", 567), ("gutter", 0)):
        margin.set(qn(f"w:{key}"), str(value))
    borders = OxmlElement("w:pgBorders")
    borders.set(qn("w:offsetFrom"), "page")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        for key, value in (("val", "double"), ("sz", "12"), ("space", "24"), ("color", "1B365D")):
            element.set(qn(f"w:{key}"), value)
        borders.append(element)
    for element in (size, margin, borders):
        sect.append(element)
    paragraph._p.get_or_add_pPr().append(sect)


def polish(path: Path) -> None:
    document = Document(path)
    body = document.element.body
    first = body[0]

    # Format chapter Heading 1 alignments & page breaks, and enforce crisp 9pt Consolas on code blocks
    for p in document.paragraphs:
        text = p.text.strip()
        if p.style.name == "Heading 1":
            if text in CENTERED_H1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if text in PAGE_BREAK_BEFORE_H1:
                p.paragraph_format.page_break_before = True
        elif p.style.name == "Source Code":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            for run in p.runs:
                run.font.name = "Consolas"
                run.font.size = Pt(9.5)

    inserted = []

    def paragraph(text="", size=13, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, page_break=False):
        p = document.add_paragraph()
        p.alignment = align
        if text:
            run = p.add_run(text)
            run.font.size, run.font.bold, run.font.name = Pt(size), bold, FONT
        if page_break:
            p.add_run().add_break(WD_BREAK.PAGE)
        inserted.append(p._p)
        return p

    for text, size, bold in COVER_TOP:
        paragraph(text, size, bold)
    paragraph()
    logo = paragraph()
    logo.add_run().add_picture(str(LOGO), width=Cm(5.3))
    paragraph()
    paragraph("KHAI PHÁ DỮ LIỆU", 14, True)
    paragraph()
    de_tai = paragraph("Đề tài:", 14, True, WD_ALIGN_PARAGRAPH.LEFT)
    de_tai.runs[0].font.italic = True
    paragraph("Hệ thống phát hiện email spam/rác bằng phương pháp phân lớp", 14, True)
    for _ in range(3):
        paragraph()
    for line in TEAM:
        p = paragraph(line, 13, False, WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.left_indent = Cm(5.5)
        p.paragraph_format.space_after = Pt(8)
    for _ in range(5):
        paragraph()
    last = paragraph("HÀ NỘI, 2026", 14, True)
    _cover_section(last)
    paragraph("MỤC LỤC", 15, True)
    toc = paragraph(align=WD_ALIGN_PARAGRAPH.LEFT)
    _field(toc, 'TOC \\o "1-4" \\h \\z \\u')
    paragraph(page_break=True)

    for element in inserted:
        first.addprevious(element)
    for table in document.tables:
        _style_table(table)
    document.sections[-1].different_first_page_header_footer = False
    # Start content section numbering at page 2 (matching sample PDF MỤC LỤC = page 2)
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:start"), "2")
    document.sections[-1]._sectPr.append(pgNumType)
    document.save(path)


def update_toc_and_export_pdf(docx_path: Path, pdf_path: Path) -> None:
    """Use Microsoft Word COM automation on Windows to update TOC page numbers and export PDF."""
    docx_abs = str(docx_path.resolve())
    pdf_abs = str(pdf_path.resolve())
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
    $doc = $word.Documents.Open('{docx_abs}')
    foreach ($tbl in $doc.Tables) {{
        $tbl.AllowAutoFit = $true
        $tbl.AutoFitBehavior(1)
        $tbl.AutoFitBehavior(2)
    }}
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) {{ $toc.Update() }}
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $doc.ExportAsFixedFormat('{pdf_abs}', 17)
    $doc.Close(0)
}} finally {{
    $word.Quit()
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)


def build(
    output: Path = DEFAULT_OUTPUT,
    allow_missing_figures: bool = False,
    content_dir: Path = HERE / "content",
    export_pdf: bool = False,
    pdf_output: Path | None = None,
) -> Path:
    markdown = prepare_markdown(Path(content_dir), allow_missing_figures)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "reference.docx"
        make_reference(reference)
        pypandoc.convert_text(markdown, "docx", format="markdown", outputfile=str(output),
                              extra_args=["--reference-doc", str(reference)])
    polish(output)
    if export_pdf:
        target_pdf = Path(pdf_output) if pdf_output else output.with_suffix(".pdf")
        update_toc_and_export_pdf(output, target_pdf)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing-figures", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--export-pdf", action="store_true")
    args = parser.parse_args()
    print(build(args.output, args.allow_missing_figures, export_pdf=args.export_pdf))
