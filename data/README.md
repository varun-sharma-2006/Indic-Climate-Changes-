# Datasets (download)

Every file below is a UTF-8 CSV that opens in Excel. Labels are always **Favour / Against / None**, towards the claim
*"Climate change and global warming is a serious concern."*
To download a single file, open its link and click **Download raw file** (↓) at the top right. To get everything, use the green **Code → Download ZIP** button on the repository page.

| File | What it is | Rows | Columns |
|---|---|---|---|
| [gold/youtube_gold_300.csv](gold/youtube_gold_300.csv) | **Our gold test set:** real Hindi / Bengali / romanised YouTube comments, labelled by two of us (κ = 0.74). Gemini's labels are included for comparison | 300 (100 + 100 + 100) | id, language, text, video_id, annotator_1, annotator_2, gold_label, gemini_label |
| [processed/english.csv](processed/english.csv) | Main benchmark in English: GWSD news sentences + ClimateStance tweets, with labels mapped to our 3 classes | 5,630 (train 4,536 / val 539 / test 555) | id, source, split, text, label |
| [processed/hindi.csv](processed/hindi.csv) | Same sentences translated to Hindi (NLLB-200), same ids and splits | 5,630 | id, source, split, label, text |
| [processed/bengali.csv](processed/bengali.csv) | Same sentences translated to Bengali (NLLB-200), same ids and splits | 5,630 | id, source, split, label, text |
| [challenge/challenge_hi_bn.csv](challenge/challenge_hi_bn.csv) | 64 hand-written Hindi/Bengali comments with sarcasm, negation, romanised text (evaluation only) | 64 | id, text, label, lang, source, phenomenon |
| [extra/semeval_hi.csv](extra/semeval_hi.csv), [extra/semeval_bn.csv](extra/semeval_bn.csv) | SemEval-2016 climate tweets translated to Hindi / Bengali | 564 each | text, label, split, id, source, lang |
| [synthetic/youtube_style_comments.csv](synthetic/youtube_style_comments.csv) | 184 comment-style training examples written with an AI assistant and checked by us (training only) | 184 | text, label, lang, phenomenon |

## Gold test set: how it was made
1. `src/collect_youtube.py`: 881 comments from 47 Hindi/Bengali climate videos (YouTube Data API v3). Only the comment text and the video id are kept: no user names, channel names or comment ids.
2. `src/make_label_sheet.py`: replies (starting with @) were dropped, and comments sorted by script (Devanagari, Bengali, Latin; Latin split into English vs romanised Hindi/Bengali). A random 100 per group was sampled.
3. Two annotators (Varun, Yashika) labelled all 300 **independently**, then agreed a final label for every disagreement → `gold_label`.
4. `src/llm_judge.py`: Gemini labelled the same comments separately → `gemini_label`.

| | Favour | Against | None |
|---|---|---|---|
| Hindi | 51 | 2 | 47 |
| Bengali | 27 | 2 | 71 |
| Romanised | 19 | 8 | 73 |
| **Total** | **97** | **12** | **191** |

Agreement: annotator 1 vs 2, Cohen's κ = 0.744 (87.3% identical). Gemini vs gold, κ = 0.798 (90.3%).
Our final model (MuRIL Robust 2) on this gold set: Macro F1 0.587 ([results/youtube_eval.md](../results/youtube_eval.md)).

## Not included
Kaggle climate tweets (Kaggle licence) and the raw downloads are not redistributed; `src/download_data.py` and `src/extra_data.py` rebuild them.
