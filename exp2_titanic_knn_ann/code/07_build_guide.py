"""07 把 Markdown 版指导报告转成 PDF（复用 Edge 打印，风格与实验报告一致）。

运行：python code/07_build_guide.py
产物：report/指导报告.html、指导报告_分工与操作指南.pdf
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "指导报告_分工与操作指南.md"
REPORT_DIR = ROOT / "report"
REPORT_DIR.mkdir(exist_ok=True)


def find_browser() -> str | None:
    cands = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in cands:
        if Path(c).exists():
            return c
    for name in ("msedge", "chrome", "chromium"):
        p = shutil.which(name)
        if p:
            return p
    return None


CSS = r"""
@page { size: A4; margin: 18mm 17mm 16mm 17mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Times New Roman", "SimSun", "宋体", serif; font-size: 10.3pt;
       line-height: 1.7; color: #1b1b1b; margin: 0; }
h1 { font-family: "SimHei", "黑体", sans-serif; font-size: 19pt; text-align: center;
     margin: 0 0 4mm; font-weight: normal; }
h2 { font-family: "SimHei", "黑体", sans-serif; font-size: 13pt; margin: 9mm 0 3mm;
     padding-left: 3mm; border-left: 2.4pt solid #3B6EA5; page-break-after: avoid; }
h3 { font-family: "SimHei", "黑体", sans-serif; font-size: 11pt; margin: 6mm 0 2mm;
     page-break-after: avoid; }
p { margin: 0 0 2.6mm; text-align: justify; }
ul, ol { margin: 0 0 3mm; padding-left: 6mm; }
li { margin-bottom: 1.2mm; }
blockquote { margin: 0 0 4mm; padding: 3mm 4mm; background: #f4f7fa;
             border-left: 2.4pt solid #9db4cc; color: #33475b; font-size: 9.6pt; }
blockquote p { margin: 0 0 1mm; }
table { width: 100%; border-collapse: collapse; font-size: 8.8pt; margin: 3mm 0 4mm;
        page-break-inside: avoid; }
th { background: #edf1f5; border: 0.6pt solid #93a0ad; padding: 2.2mm 2mm;
     font-family: "SimHei", "黑体", sans-serif; font-weight: normal; }
td { border: 0.6pt solid #b3bcc6; padding: 1.8mm 2mm; vertical-align: top; }
tr:nth-child(even) td { background: #fafbfc; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt;
       background: #f2f4f7; padding: 0.4mm 1mm; border-radius: 1mm; }
pre { background: #f7f8fa; border: 0.6pt solid #d9dde3; padding: 3mm 3.5mm;
      font-size: 8.4pt; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
      margin: 2mm 0 4mm; }
pre code { background: none; padding: 0; font-size: 8.4pt; }
hr { border: none; border-top: 0.6pt solid #ccd3da; margin: 7mm 0; }
strong { font-family: "SimHei", "黑体", sans-serif; font-weight: normal; }
"""


def normalize(md_text: str) -> str:
    """去掉代码围栏的缩进（否则会被当成缩进代码块，把语言名当正文），并美化复选框。"""
    out, in_fence = [], False
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(stripped)
        elif in_fence:
            out.append(line[3:] if line.startswith("   ") else line)
        else:
            out.append(line)
    return "\n".join(out).replace("- [ ]", "- ☐")


def main() -> None:
    text = normalize(MD_PATH.read_text(encoding="utf-8"))
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html_doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        "<title>指导报告：分工与操作指南</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    html_path = REPORT_DIR / "指导报告.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"已生成 {html_path}")

    browser = find_browser()
    if not browser:
        raise SystemExit("未找到 Edge/Chrome，无法生成 PDF")

    pdf_path = ROOT / "指导报告_分工与操作指南.pdf"
    if pdf_path.exists():
        pdf_path.unlink()

    tmp = Path(tempfile.mkdtemp(prefix="dsh_guide_"))
    cmd = [
        browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}", f"--user-data-dir={tmp / 'profile'}",
        "--virtual-time-budget=15000", html_path.as_uri(),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    for _ in range(20):
        if pdf_path.exists() and pdf_path.stat().st_size > 5000:
            break
        import time
        time.sleep(1)

    if not pdf_path.exists():
        raise SystemExit("PDF 生成失败")

    try:
        import pymupdf
        doc = pymupdf.open(str(pdf_path))
        total = len(doc)
        for i in range(total):
            page = doc[i]
            w, h = page.rect.width, page.rect.height
            page.insert_text((w / 2 - 16, h - 24), f"- {i + 1} -", fontsize=8.5,
                             fontname="helv", color=(0.42, 0.42, 0.42))
        tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
        doc.save(str(tmp_pdf))
        doc.close()
        tmp_pdf.replace(pdf_path)
        print(f"PDF 生成成功：{total} 页，{pdf_path.stat().st_size / 1024:.0f} KB")
    except Exception as exc:
        print(f"PDF 已生成，页码后处理跳过：{exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
