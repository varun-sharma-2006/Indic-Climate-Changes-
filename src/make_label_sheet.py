"""Make the labelling sheet for real YouTube comments: 100 Hindi + 100 Bengali + 100 romanised comments.

Comments in English letters are split into English vs romanised Hindi/Bengali with a simple rule:
the share of very common English words (the, is, and, ...) in the comment.

Each comment gets an id and empty columns for two annotators and the LLM judge, so we can report
agreement (Cohen's kappa) between the two of us and between us and the LLM.

Usage:  python src/make_label_sheet.py --per_group 100
Input:  data/youtube/comments_to_label.csv   (from src/collect_youtube.py)
Output: data/youtube/label_sheet.csv          (git-ignored: these are other people's comments)
        data/youtube/label_sheet.xlsx         same comments in Excel, with a Favour / Against / None dropdown
                                              in each label cell (use --excel_only to rebuild it from the CSV)
"""
import argparse
import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from config import DATA_DIR, LABELS

LABEL_COLS = ["Annotator 1 (Varun) label", "Annotator 2 (Yashika) label", "Final label (agreed)"]
LANG_NAMES = {"hi": "Hindi", "bn": "Bengali", "roman": "Romanised Hindi/Bengali"}

EN_WORDS = set("""the a an is are was were be been it this that these those and or but of to in on for with
as at by from you your we our they their he she his her i my me not no do does did have has had will would can
could should what which who how why when there here so very just about all more most only also than then""".split())


def script_lang(text, guess):
    if guess != "latin":
        return guess
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return "other"
    share = sum(w in EN_WORDS for w in words) / len(words)
    return "en" if share >= 0.25 else "roman"


def write_excel(sheet, path):
    """One row per comment; the three label columns only accept Favour / Against / None (dropdown)."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Label these"
    header = ["ID", "Language", "Comment"] + LABEL_COLS + ["Notes (optional)"]
    ws.append(header)
    for r in sheet.itertuples():
        ws.append([r.id, LANG_NAMES.get(r.lang, r.lang), r.text, "", "", "", ""])
    widths = [8, 22, 80, 22, 22, 22, 30]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3A5F")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    yellow = PatternFill("solid", fgColor="FFF7D6")
    for row in ws.iter_rows(min_row=2):
        row[2].alignment = Alignment(wrap_text=True, vertical="top")
        for c in row[3:6]:
            c.fill = yellow
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Use the dropdown",
                        error="Choose Favour, Against or None.")
    ws.add_data_validation(dv)
    dv.add(f"D2:F{ws.max_row}")
    ws.freeze_panes = "D2"

    guide = wb.create_sheet("How to label")
    for line in [
        ["Claim: \"Climate change and global warming is a serious concern\""],
        [""],
        ["Favour", "Agrees climate change / global warming is real, serious, harmful, or that action is needed (e.g. 'we must plant trees')."],
        ["Against", "Denies, mocks or downplays it: hoax, exaggerated, 'it is hot every year', sarcasm against it."],
        ["None", "No stance on the claim: praise for the video, politics only, unrelated, questions, greetings."],
        [""],
        ["Rules", "Stance is not sentiment: 'I am not happy' with nothing about climate is None."],
        ["", "Each annotator labels alone, without looking at the other column or at the LLM's labels."],
        ["", "After both are done, discuss disagreements and fill 'Final label (agreed)'."],
    ]:
        guide.append(line)
    guide.column_dimensions["A"].width = 12
    guide.column_dimensions["B"].width = 110
    for c in guide["A"]:
        c.font = Font(bold=True)
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_group", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--excel_only", action="store_true", help="rebuild the Excel file from the existing CSV")
    args = ap.parse_args()
    if args.excel_only:
        sheet = pd.read_csv(DATA_DIR / "youtube" / "label_sheet.csv", keep_default_na=False)
        write_excel(sheet, DATA_DIR / "youtube" / "label_sheet.xlsx")
        print(f"Saved -> {DATA_DIR / 'youtube' / 'label_sheet.xlsx'}")
        return

    src = DATA_DIR / "youtube" / "comments_to_label.csv"
    df = pd.read_csv(src, keep_default_na=False)
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[~df["text"].str.startswith("@")]  # replies addressed to another user rarely make sense alone
    df["lang"] = [script_lang(t, g) for t, g in zip(df["text"], df["lang_guess"])]
    print("comments by script:", df["lang"].value_counts().to_dict())

    parts = []
    for lang in ("hi", "bn", "roman"):
        g = df[df["lang"] == lang]
        parts.append(g.sample(min(len(g), args.per_group), random_state=args.seed))
    sheet = pd.concat(parts, ignore_index=True)
    sheet.insert(0, "id", [f"yt{i:03d}" for i in range(len(sheet))])
    sheet = sheet[["id", "lang", "text", "video_id", "comment_id"]]
    for col in ("annotator_1", "annotator_2", "label"):
        sheet[col] = ""
    out = DATA_DIR / "youtube" / "label_sheet.csv"
    sheet.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Hindi/Bengali correctly
    print(f"Saved {len(sheet)} comments -> {out}")
    write_excel(sheet, out.with_suffix(".xlsx"))
    print(sheet["lang"].value_counts().to_dict())


if __name__ == "__main__":
    main()
