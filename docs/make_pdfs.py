"""Make PDF copies of everything needed for the final evaluation, in one folder: Final_Submission/

  1_Milestone2_Progress_Report.pdf      the 2-page progress report (Word -> PDF)
  2_Research_Paper.pdf                  technical paper, IEEE format, at most 6 pages (docs/make_research_paper.py)
  3_Model_Architecture_Block_Diagram.pdf  results/figures/diag_block.png
  4_Dataset_Description.pdf             data/README.md: every dataset with source and download link
  5_Dataset_Statistics.pdf              results/dataset_statistics.md: classes, languages, splits
  6_README_GitHub_Overview.pdf          README.md: run instructions, final prediction, results
  7_Base_Paper_Luo_Card_Jurafsky_2020.pdf

Generative AI helped draft the documents (allowed by the course guidelines); docs/PAPER_FACT_CHECK.md lists every fact
the team verified against results/.

Run on Windows with Word and Edge or Chrome installed:
  python src/make_diagrams.py ; python src/dataset_statistics.py ; python docs/make_milestone2_report.py ; python docs/make_research_paper.py ; python docs/make_pdfs.py
"""
import shutil
import subprocess
from pathlib import Path

import markdown
import win32com.client  # pywin32

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "Final_Submission"
BROWSERS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
EDGE = next((b for b in BROWSERS if b.exists()), BROWSERS[0])

CSS = """
body { font-family: 'Segoe UI', 'Nirmala UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       color: #1d1d1f; max-width: 100%; margin: 0; }
h1 { font-size: 19pt; color: #123c3a; border-bottom: 2px solid #1f6f6a; padding-bottom: 4px; }
h2 { font-size: 14pt; color: #123c3a; margin-top: 20px; border-bottom: 1px solid #d0d7d6; padding-bottom: 2px; }
h3 { font-size: 12pt; color: #1f6f6a; }
table { border-collapse: collapse; margin: 8px 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #b9c3c2; padding: 3px 6px; vertical-align: top; }
th { background: #e6efee; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f1f3f3; padding: 0 2px; }
pre { background: #f1f3f3; padding: 8px; font-size: 8.5pt; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; }
img { max-width: 100%; max-height: 110mm; display: block; margin: 0 auto; }
blockquote { border-left: 3px solid #1f6f6a; margin-left: 0; padding-left: 10px; color: #444; }
a { color: #1f6f6a; text-decoration: none; }
@page { size: A4; margin: 16mm 15mm; }
"""


def word_to_pdf(word, src: Path, dst: Path):
    doc = word.Documents.Open(str(src), False, True)
    doc.ExportAsFixedFormat(str(dst), 17)  # 17 = wdExportFormatPDF
    doc.Close(False)


def md_to_pdf(src: Path, dst: Path, title: str):
    body = markdown.markdown(src.read_text(encoding="utf8"), extensions=["tables", "fenced_code", "sane_lists"])
    # relative links/images (results/figures/...) resolve from the folder of the Markdown file
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<base href='{src.parent.as_uri()}/'><style>{CSS}</style></head><body>{body}</body></html>")
    tmp = OUT / f"_{dst.stem}.html"
    tmp.write_text(html, encoding="utf8")
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={dst}", tmp.as_uri()], check=True, timeout=120)
    tmp.unlink()


def main():
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.pdf"):  # this folder only holds files made by this script
        old.unlink()
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        word_to_pdf(word, DOCS / "Milestone2_Progress_Report.docx", OUT / "1_Milestone2_Progress_Report.pdf")
        word_to_pdf(word, DOCS / "Research_Paper.docx", OUT / "2_Research_Paper.pdf")
    finally:
        word.Quit()
    shutil.copy(OUT / "1_Milestone2_Progress_Report.pdf", DOCS / "Milestone2_Progress_Report.pdf")
    shutil.copy(OUT / "2_Research_Paper.pdf", DOCS / "Research_Paper.pdf")
    from PIL import Image
    Image.open(ROOT / "results" / "figures" / "diag_block.png").convert("RGB").save(
        OUT / "3_Model_Architecture_Block_Diagram.pdf", resolution=200)
    md_to_pdf(ROOT / "data" / "README.md", OUT / "4_Dataset_Description.pdf", "Datasets")
    md_to_pdf(ROOT / "results" / "dataset_statistics.md", OUT / "5_Dataset_Statistics.pdf", "Dataset statistics")
    md_to_pdf(ROOT / "README.md", OUT / "6_README_GitHub_Overview.pdf", "README")
    shutil.copy(DOCS / "Base_Paper_Luo_Card_Jurafsky_2020.pdf", OUT / "7_Base_Paper_Luo_Card_Jurafsky_2020.pdf")
    for p in sorted(OUT.glob("*.pdf")):
        print(f"{p.name:45s} {p.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()
