"""Builds docs/Milestone2_Progress_Report.docx: the two-page Milestone 2 progress report (datasets with sources and
links, models and methodology, results, deployment), from the files in results/.

Usage:  python docs/make_milestone2_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs"))
from config import LABELS, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from make_progress_report import add_table, bullet, caption, heading, load, para, seed_stats, summary_box  # noqa: E402

OUT = ROOT / "docs" / "Milestone2_Progress_Report.docx"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x5B, 0x66)
REPORT_DATE = "3 December 2026"
REPO = "github.com/varun-sharma-2006/Indic-Climate-Changes-"


def main():
    links = json.loads((ROOT / "docs" / "links.json").read_text(encoding="utf8"))
    en = pd.read_csv(PROCESSED_DIR / "english.csv", keep_default_na=False)
    gold = pd.read_csv(ROOT / "data" / "gold" / "youtube_gold_300.csv", keep_default_na=False)
    yt = json.loads((RESULTS_DIR / "youtube_eval.json").read_text(encoding="utf8"))
    k12 = yt["agreement"]["annotator_1 vs annotator_2"]["kappa"]
    kg = yt["agreement"]["gemini vs final"]["kappa"]
    m = {t: load(t) for t in ("bert_en", "tfidf_lr_tt", "mbert_tt", "xlmr_tt", "muril_tt", "llm_qwen1.5b_fewshot",
                              "muril_robust2", "muril_tt_noweights", "muril_tt_oversample", "muril_tt_undersample")}
    f1 = lambda t, l: m[t]["results"][l]["macro_f1"]  # noqa: E731
    n_seeds, seeds = seed_stats()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.6)
    sec.top_margin = sec.bottom_margin = Cm(1.2)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(9.5)

    # ---- title block
    for text, size, bold, color in [("Detecting Stance in Media on Global Warming for Indic Languages", 14, True, NAVY),
                                    ("Milestone 2 Progress Report", 10.5, True, None)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.bold, r.font.size = bold, Pt(size)
        if color:
            r.font.color.rgb = color
    for line in ["Varun Sharma (S24CSEU0170) · Yashika Garg (S24CSEU0235) · Priyanshu Raj (S24CSEU1142) · Advay Sinha (S24CSEU2059)",
                 f"Guide: Dr. Supriya Chanda · Bennett University · {REPORT_DATE} · Code and data: {REPO}"
                 + (f" · Live demo: {links['website']}" if links["website"] else "")]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        r.font.size, r.font.color.rgb = Pt(8.5), GREY
    doc.paragraphs[-1].paragraph_format.space_after = Pt(5)

    summary_box(doc, [
        ("Task. ", "Classify Hindi and Bengali comments as Favour / Against / None towards the claim “Climate change and global "
                   "warming is a serious concern”; metric: Macro F1."),
        ("Approach. ", "Translate English climate-stance datasets into Hindi and Bengali (translate-train) and fine-tune the "
                       "Indian-language transformer MuRIL; compare with classical models, other transformers and prompted LLMs."),
        ("Status. ", f"Macro F1 {f1('muril_tt', 'hi'):.2f} (Hindi) / {f1('muril_tt', 'bn'):.2f} (Bengali) vs "
                     f"{f1('bert_en', 'hi'):.2f} / {f1('bert_en', 'bn'):.2f} for the base paper’s English BERT; "
                     f"{yt['models']['muril_robust2']['all']['macro_f1']:.3f} on our own 300 human-labelled real YouTube comments. "
                     "Prediction script for input.csv → output_<group_id>.csv and a web interface are ready."),
    ])

    # ---- 1. datasets
    heading(doc, "1. Dataset Sources and Description")
    para(doc, "No labelled Hindi/Bengali climate-stance data is public, so we use English datasets labelled for our claim, map their "
              "labels to Favour / Against / None, and translate them into Hindi and Bengali with NLLB-200 (600M). External data and "
              "our own data are listed separately below; all files except the Kaggle tweets are in our repository (data/README.md).")
    caption(doc, "Table 1. Datasets, sources and links.")
    add_table(doc, ["Dataset", "Description", "Size", "Link", "Used for"], [
        ["GWSD (base paper)", "English news sentences on global warming, agree / neutral / disagree", "2,050",
         "github.com/yiweiluo/GWStance", "Train/val/test"],
        ["ClimateStance", "Climate tweets with favour / against / ambiguous stance", "3,580",
         "huggingface.co/datasets/eci-io/climate-evaluation", "Train/val/test"],
        ["SemEval-2016 Task 6 (external)", "Tweets, target “climate change is a real concern”", "564",
         "huggingface.co/datasets/cardiffnlp/tweet_eval", "Robustness"],
        ["Kaggle Climate Tweets (external)", "Belief in climate change tweets; balanced sample", "6,000",
         "kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset", "Robustness"],
        ["Comment-style examples (ours)", "Generated with Generative AI (Claude), checked by us", "184",
         "data/synthetic/ in our repository", "Training only"],
        ["Challenge set (ours)", "Hand-written by us: sarcasm, negation, romanised", "64", "data/challenge/", "Evaluation only"],
        ["YouTube gold set (ours)", "Real comments via YouTube Data API v3 (not scraped), labelled by 2 of us", "300",
         "data/gold/youtube_gold_300.csv", "Evaluation only"],
    ], [3.6, 5.6, 1.0, 5.3, 2.3], center_from=2, size=7.5)

    rows = []
    for split in ["train", "val", "test"]:
        g = en[en["split"] == split]
        c = g["label"].value_counts()
        rows.append(["Validation" if split == "val" else split.capitalize(), f"{len(g):,}", *[f"{c.get(l, 0):,}" for l in LABELS],
                     f"{len(g) * 3:,}"])
    tot = en["label"].value_counts()
    rows.append(["Total", f"{len(en):,}", *[f"{tot[l]:,}" for l in LABELS], f"{len(en) * 3:,}"])
    caption(doc, f"Table 2. Main benchmark (GWSD + ClimateStance): the same split in English, Hindi and Bengali "
                 f"(plus romanised Hindi/Bengali copies for training). Against is only {100 * tot['Against'] / len(en):.0f}%.")
    add_table(doc, ["Split", "Per language", "Favour", "Against", "None", "En + Hi + Bn"], rows,
              [2.8, 2.6, 2.3, 2.3, 2.3, 2.6], bold_rows=(3,), size=8)
    ct = pd.crosstab(gold["language"], gold["gold_label"]).reindex(columns=LABELS, fill_value=0)
    lang_txt = "; ".join(f"{lang.split(' ')[0]} {int(ct.loc[lang, 'Favour'])}/{int(ct.loc[lang, 'Against'])}/{int(ct.loc[lang, 'None'])}"
                         for lang in ct.index)
    bullet(doc, f"881 comments from 47 Hindi/Bengali climate videos; 100 Hindi + 100 Bengali + 100 romanised sampled. Two annotators "
                f"labelled independently with written guidelines (Favour: agrees climate change is real/serious or action is "
                f"needed; Against: denies, mocks or downplays it, incl. sarcasm; None: no stance, e.g. praise for the video), then "
                f"agreed a final label: {int(ct['Favour'].sum())} Favour / {int(ct['Against'].sum())} Against / "
                f"{int(ct['None'].sum())} None (Favour/Against/None by language: {lang_txt}). Cohen’s κ between annotators "
                f"{k12:.2f}; Gemini as an LLM judge vs our labels κ = {kg:.2f}. Only comment text and video id are kept.",
           "Our annotated YouTube data: ")

    # ---- 2. methodology
    heading(doc, "2. Models and Methodology")
    bullet(doc, "Unicode normalisation, URLs removed, @mentions → @user, hashtags split, emojis → words, repeated letters "
                "shortened; the same function is used in training, prediction and the web app.", "Preprocessing: ")
    bullet(doc, "every English sentence translated with NLLB-200 (facebook/nllb-200-distilled-600M); faulty translations that repeat "
                "a word (0.4%) detected and re-translated; romanised copies added. A sentence and its translations share one "
                "split, so there is no train/test leakage.", "Translate-train: ")
    bullet(doc, "TF-IDF + Logistic Regression / Linear SVM; English BERT (base-paper setting); mBERT, XLM-R and MuRIL "
                "(google/muril-base-cased) trained on English only (zero-shot) or on English + Hindi + Bengali; Qwen2.5-0.5B/1.5B "
                "prompted zero- and few-shot; probability-averaging ensembles.", "Models compared: ")
    bullet(doc, "MuRIL encoder (12 layers, 768-d) → mean pooling over tokens → dropout + linear layer → softmax over 3 classes, "
                "trained on translate-train data and then on SemEval, Kaggle tweets, romanised text and comment-style examples. "
                "AdamW (lr 3e-5), batch 16, 128 tokens, fp16, class-weighted cross-entropy, best epoch by validation Macro F1, "
                "on a 4 GB RTX 2050 GPU.", "Final model (MuRIL Robust): ")
    bullet(doc, "class weights vs oversampling vs undersampling vs SMOTE; zero- vs few-shot LLMs; 3 random seeds; LIME and "
                "word-importance explanations; error analysis by language and class.", "Additional experiments: ")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(ROOT / "results" / "figures" / "diag_block.png"), width=Cm(17.4))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run("Figure 1. Block diagram of the final model, with the real output for a Hindi comment "
                  "(PP preprocessing, TK tokenizer, ME MuRIL encoder, MP mean pooling, CL classifier, SM softmax).")
    r.italic, r.font.size, r.font.color.rgb = True, Pt(7.5), GREY

    # ---- 3. results
    heading(doc, "3. Results")
    rows = []
    for tag, name in [("bert_en", "English BERT (base paper)"), ("tfidf_lr_tt", "TF-IDF + LR (translate-train)"),
                      ("llm_qwen1.5b_fewshot", "Qwen2.5-1.5B LLM, 1 example/label"), ("mbert_tt", "mBERT (translate-train)"),
                      ("xlmr_tt", "XLM-R (translate-train)"), ("muril_tt", "MuRIL (translate-train)"),
                      ("muril_robust2", "MuRIL Robust (final model)")]:
        r = m[tag]["results"]
        ytm = yt["models"].get(tag)
        rows.append([name, *[f"{r[l]['macro_f1']:.3f}" for l in ("en", "hi", "bn")], f"{ytm['all']['macro_f1']:.3f}" if ytm else "–"])
    caption(doc, "Table 3. Macro F1 on the 555-example test set of each language and on our 300 real YouTube comments.")
    add_table(doc, ["Model", "English", "Hindi", "Bengali", "Real YouTube (300)"], rows, [6.2, 2.3, 2.3, 2.3, 3.3],
              bold_rows=(6,), highlight_rows=(0, 5, 6), size=8)
    bullet(doc, f"Translate-train is essential and MuRIL is the best single model (stable over {n_seeds} seeds: "
                f"{seeds['hi'][0]:.3f} ± {seeds['hi'][1]:.3f} Hindi, {seeds['bn'][0]:.3f} ± {seeds['bn'][1]:.3f} Bengali). The final "
                "model is slightly lower on formal translated text but much better on informal comments (hand-written challenge "
                "set 0.66 → 0.77, romanised test 0.52 → 0.62).", "Findings: ")
    bullet(doc, f"class weights {f1('muril_tt', 'hi'):.3f}/{f1('muril_tt', 'bn'):.3f} (Hi/Bn) beat no balancing "
                f"{f1('muril_tt_noweights', 'hi'):.3f}/{f1('muril_tt_noweights', 'bn'):.3f}, oversampling "
                f"{f1('muril_tt_oversample', 'hi'):.3f}/{f1('muril_tt_oversample', 'bn'):.3f} and undersampling "
                f"{f1('muril_tt_undersample', 'hi'):.3f}/{f1('muril_tt_undersample', 'bn'):.3f}; small prompted LLMs stay below "
                "0.43, far behind fine-tuning.", "Imbalance and LLMs: ")

    # ---- 4. deployment
    heading(doc, "4. Deployment, Final Prediction and Next Steps")
    bullet(doc, "the web interface is on Vercel and calls our Flask model API, served from our machine through a free Cloudflare "
                "https tunnel (free Hugging Face Docker Spaces now need a paid plan): live prediction with "
                "step-by-step explanation, CSV upload, and a phone app for labelling.", "Deployment: ")
    bullet(doc, "python src/predict_final.py --input input.csv --group_id <id> writes output_<id>.csv with the columns Id, label "
                "(IDs unchanged and in the same order); the web interface produces the same file.", "Final prediction: ")
    bullet(doc, "improve Against and sarcasm on real comments with more LLM-assisted, human-checked labels; prepare the technical "
                "paper.", "Next steps: ")

    p = para(doc, "As allowed by the guidelines, we used Generative AI (Claude) to help with code, to generate the 184 comment-style "
                  "training examples (disclosed above) and to draft this report, and Gemini as an LLM judge. All experiments and "
                  "annotations were done by the team, and every number here was checked against our results files.",
             "Use of AI tools: ", size=8)
    p.runs[0].font.size = Pt(8)
    for ref in ["[1] Luo, Card, Jurafsky. Detecting Stance in Media on Global Warming. Findings of EMNLP 2020.",
                "[2] Vaid, Pant, Shrivastava. Towards Fine-grained Classification of Climate Change related Social Media Text. ACL SRW 2022.",
                "[3] Mohammad et al. SemEval-2016 Task 6: Detecting Stance in Tweets. SemEval 2016.",
                "[4] Khanuja et al. MuRIL: Multilingual Representations for Indian Languages. arXiv:2103.10730.",
                "[5] Conneau et al. Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). ACL 2020.",
                "[6] NLLB Team. No Language Left Behind. arXiv:2207.04672."]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ref)
        r.font.size, r.font.color.rgb = Pt(7.5), GREY
    doc.save(OUT)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
