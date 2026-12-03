"""Export our human-labelled gold test set of real YouTube comments to data/gold/ (shared in the repository).

Usage:  python src/export_gold.py
Input:  data/youtube/label_sheet.csv (comments), label_sheet.xlsx (our labels), label_sheet_gemini_labels.csv
Output: data/gold/youtube_gold_300.csv with columns
          id, language, text, video_id, annotator_1, annotator_2, gold_label, gemini_label
No user names, channel names or comment ids are included: only the public comment text and the video it came from.
"""
import pandas as pd

from config import DATA_DIR, LABELS

YT, OUT = DATA_DIR / "youtube", DATA_DIR / "gold"
LANG = {"hi": "Hindi", "bn": "Bengali", "roman": "Romanised Hindi/Bengali"}


def main():
    sheet = pd.read_csv(YT / "label_sheet.csv", keep_default_na=False)
    x = pd.read_excel(YT / "label_sheet.xlsx", sheet_name="Label these", dtype=str, keep_default_na=False)
    col = lambda start: next(c for c in x.columns if c.startswith(start))  # noqa: E731
    x = x.rename(columns={"ID": "id", col("Annotator 1"): "annotator_1", col("Annotator 2"): "annotator_2",
                          col("Final label"): "gold_label"})
    for c in ("annotator_1", "annotator_2", "gold_label"):
        x[c] = x[c].str.strip().str.capitalize()
    g = pd.read_csv(YT / "label_sheet_gemini_labels.csv", keep_default_na=False)[["id", "llm_label"]]
    df = (sheet[["id", "lang", "text", "video_id"]]
          .merge(x[["id", "annotator_1", "annotator_2", "gold_label"]], on="id")
          .merge(g.rename(columns={"llm_label": "gemini_label"}), on="id", how="left"))
    df["language"] = df.pop("lang").map(LANG)
    df = df[["id", "language", "text", "video_id", "annotator_1", "annotator_2", "gold_label", "gemini_label"]]
    bad = ~df["gold_label"].isin(LABELS)
    if bad.any():
        raise SystemExit(f"{bad.sum()} comments have no gold label yet")
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "youtube_gold_300.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} comments -> {OUT / 'youtube_gold_300.csv'}")
    print(pd.crosstab(df["language"], df["gold_label"]).to_string())


if __name__ == "__main__":
    main()
