"""Make the labelling sheet for real YouTube comments: 100 Hindi + 100 Bengali + 100 romanised comments.

Comments in English letters are split into English vs romanised Hindi/Bengali with a simple rule:
the share of very common English words (the, is, and, ...) in the comment.

Each comment gets an id and empty columns for two annotators and the LLM judge, so we can report
agreement (Cohen's kappa) between the two of us and between us and the LLM.

Usage:  python src/make_label_sheet.py --per_group 100
Input:  data/youtube/comments_to_label.csv   (from src/collect_youtube.py)
Output: data/youtube/label_sheet.csv          (git-ignored: these are other people's comments)
"""
import argparse
import re

import pandas as pd

from config import DATA_DIR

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_group", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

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
    print(sheet["lang"].value_counts().to_dict())


if __name__ == "__main__":
    main()
