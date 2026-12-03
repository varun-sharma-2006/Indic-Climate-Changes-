"""Builds docs/Research_Paper.docx: our work as an IEEE-style two-column research paper, from the files in results/.

Usage:  python src/make_diagrams.py ; python docs/make_research_paper.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs"))
from config import FIG_DIR, LABELS, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from make_progress_report import seed_stats, shade  # noqa: E402
from make_project_report import BALANCE_ROWS, LLM_ROWS, load  # noqa: E402

OUT = ROOT / "docs" / "Research_Paper.docx"
FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


class N:
    fig = tab = sec = 0


def columns(section, n):
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), "425")  # 0.75 cm between columns
    sect_pr.append(cols)


def new_section(doc, n_cols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    columns(s, n_cols)
    return s


def run(p, text, size=10, bold=False, italic=False):
    r = p.add_run(text)
    r.font.name, r.font.size, r.bold, r.italic = FONT, Pt(size), bold, italic
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return r


def para(doc, text, lead=None, indent=True, size=10, italic_lead=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.first_line_indent = Cm(0.35) if indent else None
    if lead:
        run(p, lead, size, bold=not italic_lead, italic=italic_lead)
    run(p, text, size)
    return p


def section_title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    if text in ("References", "Acknowledgment"):
        r = run(p, text.upper(), 10)
    else:
        r = run(p, f"{ROMAN[N.sec]}. {text.upper()}", 10)
        N.sec += 1
    r.font.small_caps = True


def sub(doc, letter, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run(p, f"{letter}. {text}", 10, italic=True)


def item(doc, text, lead=""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    run(p, "•  ")
    if lead:
        run(p, lead, italic=True)
    run(p, text)


def figure(doc, name, text, width):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(FIG_DIR / name), width=Cm(width))
    N.fig += 1
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER if width > 10 else WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.space_after = Pt(6)
    run(c, f"Fig. {N.fig}. ", 8)
    run(c, text, 8)


def wide_figure(doc, name, text):
    new_section(doc, 1)
    figure(doc, name, text, 17.4)
    new_section(doc, 2)


def table(doc, title, header, rows, widths, bold_rows=()):
    N.tab += 1
    for line, caps in ((f"TABLE {ROMAN[N.tab - 1]}", False), (title, True)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0 if not caps else 2)
        p.paragraph_format.space_before = Pt(4 if not caps else 0)
        p.paragraph_format.keep_with_next = True
        r = run(p, line, 8)
        r.font.small_caps = caps
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = 1
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        run(c.paragraphs[0], h, 7.5, bold=True)
        shade(c, "E8ECF1")
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            run(cells[i].paragraphs[0], str(v), 7.5, bold=k in bold_rows)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = True
                if i:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    tags = ["bert_en", "tfidf_lr_en", "tfidf_lr_tt", "mbert_en", "mbert_tt", "xlmr_en", "xlmr_tt", "muril_en", "muril_tt",
            "ensemble_tt", "muril_tt_rom", "muril_robust2", "llm_qwen1.5b_fewshot"]
    m = {t: load(t) for t in tags + [t for t, _, _ in LLM_ROWS] + [t for t, _ in BALANCE_ROWS]}
    f1 = lambda t, l: m[t]["results"][l]["macro_f1"]  # noqa: E731
    yt = json.loads((RESULTS_DIR / "youtube_eval.json").read_text(encoding="utf8"))
    ag = yt["agreement"]
    k12, kg = ag["annotator_1 vs annotator_2"]["kappa"], ag["gemini vs final"]["kappa"]
    fy = yt["models"]["muril_robust2"]
    gold = pd.read_csv(ROOT / "data" / "gold" / "youtube_gold_300.csv", keep_default_na=False)
    gd = gold["gold_label"].value_counts()
    en = pd.read_csv(PROCESSED_DIR / "english.csv", keep_default_na=False)
    against_pct = 100 * (en["label"] == "Against").mean()
    n_seeds, seeds = seed_stats()

    doc = Document()
    s0 = doc.sections[0]
    s0.page_width, s0.page_height = Cm(21), Cm(29.7)
    s0.left_margin = s0.right_margin = Cm(1.65)
    s0.top_margin, s0.bottom_margin = Cm(1.9), Cm(2.4)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    # ---- title block (one column)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run(p, "Detecting Stance in Media on Global Warming for Indic Languages: "
           "Translate-Train Transformers, LLM Judges and a Real YouTube Gold Set", 20)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run(p, "Varun Sharma, Yashika Garg, Priyanshu Raj, Advay Sinha", 11)
    for line in ["School of Computer Science Engineering and Technology, Bennett University, Greater Noida, India",
                 "Guide: Dr. Supriya Chanda  ·  Code and data: github.com/varun-sharma-2006/Indic-Climate-Changes-"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run(p, line, 9, italic=True)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(10)
    new_section(doc, 2)

    # ---- abstract
    p = para(doc, "Stance on climate change has been studied primarily in English, using data from the United States and other developed "
                  "nations. "
                  "However, many people who are concerned about this issue reside within developing countries such as India. Many of "
                  "these individuals express their thoughts regarding climate change on social media sites where they use both formal "
                  "and informal languages. They also use sarcasm when expressing their opinions. In this study we examine how people "
                  "from India express their views on climate change. Specifically, we classify each comment as either “favouring”, "
                  "“against” or “neutral/no opinion” concerning the statement “Climate change and global warming is a serious "
                  "concern.” Since there is no labelled Hindi/Bengali training data available, we used machine translation to create "
                  "Hindi/Bengali versions of two English stance datasets. We then fine-tuned multiple language models (translate-train) "
                  "based on the translated data. Using MuRIL with mean pooling, we were able to increase our Macro F1 score on "
                  f"Hindi/Bengali comments from {f1('bert_en', 'hi'):.2f}/{f1('bert_en', 'bn'):.2f} (the English BERT model used by the "
                  f"authors of the original study) to {f1('muril_tt', 'hi'):.2f}/{f1('muril_tt', 'bn'):.2f}. Additionally, we found that "
                  "using a class-weighted loss function outperformed both over-sampling and under-sampling techniques. Additionally, "
                  "data synthesis (such as SMOTE) along with small LLMs (0.5B–1.5B) lag behind fine-tuned models. We present a gold "
                  "standard corpus comprising 300 Hindi, Bengali and romanised comments from YouTube labelled by two human annotators "
                  f"(Cohen’s κ = {k12:.2f}). A large LLM also concurs with the annotations (κ = {kg:.2f}) and our model achieves a Macro "
                  f"F1 of {fy['all']['macro_f1']:.3f}. Our system is made available as a freely accessible web application which "
                  "includes a phone annotation tool.",
             "Abstract—", indent=False, size=9)
    p.runs[0].italic = True
    para(doc, "stance detection; climate change; Hindi; Bengali; cross-lingual transfer; MuRIL; LLM as judge; class imbalance.",
         "Index Terms—", indent=False, size=9, italic_lead=True)

    # ---- I
    section_title(doc, "Introduction")
    para(doc, "Text stance aims to determine if it is in favour, against or neutral to a given statement. It is used for climate change "
              "to analyse public perception of science and policy. Luo et al. [1] proposed the Global Warming Stance Dataset (GWSD), "
              "comprising English news sentences and trained BERT [6]. However, there is no annotated climate data for Hindi and "
              "Bengali, both of which are among the most commonly spoken Indian languages. In addition, genuine comments often "
              "include code-mixing, romanisation, emoticons and sarcasm.")
    para(doc, "This work investigates the possibility of applying stance analysis to Hindi and Bengali and assesses performance on "
              "authentic comments. Our key contributions are:")
    for text in ["A ‘translate-train’ Hindi and Bengali benchmark derived from GWSD and ClimateStance. We compare classical, "
                 "multi-lingual transformers and LLMs with the base paper.",
                 "An experiment to compare different methods for handling class imbalance, alongside zero- and few-shot small LLMs.",
                 f"A newly released dataset of 300 authentic YouTube comments (κ = {k12:.2f}). We also assess Gemini as an LLM evaluator.",
                 "Open source and live prediction, explanation and mobile annotation tools."]:
        item(doc, text)

    # ---- II
    section_title(doc, "Related Work")
    para(doc, "There are existing datasets for labelling climate stances such as GWSD [1], ClimateStance [2] and SemEval-2016 Task 6 "
              "[3] (all with similar aims to ours). Multi-lingual encoders, such as mBERT [6], XLM-R [5] and MuRIL [4] (with "
              "pre-training on 16 Indian languages and English, including transliteration) can be used for cross-lingual learning. "
              "NLLB-200 [7] is a machine translation system for low-resource languages and so allows ‘translate-train’ to be "
              "performed. Large language models (LLMs) can be instruction fine-tuned (for example, Qwen2.5 [11]) and then perform "
              "zero-shot classification. LLMs can also be used as judges (LLM-as-a-judge [10]). Human verification is still required "
              "to compute chance-corrected inter-annotator reliability [12]. Class imbalance can often be mitigated by employing "
              "class-weighted loss functions and/or resampling and SMOTE [9]. LIME [8] can then be employed to understand why "
              "particular model outputs occur.")

    # ---- III
    section_title(doc, "Data")
    sub(doc, "A", "Core dataset and translate-train")
    para(doc, "Data from GWSD (2,050 news sentences) and ClimateStance (3,580 tweets) was merged. Sentence labels were relabelled to "
              "Favour, Against or None (agree corresponds to Favour; disagree to Against and neutral/ambiguous to None). An 80/10/10 "
              "split was formed based on sentence ids. All sentences were translated into Hindi and Bengali using NLLB-200 (600M) "
              "and then romanised. Since the same sentence ids are used in all languages, there is no contamination of test data "
              "within differently linguistically trained data (confirmed via unit testing). Approximately 0.4% of translations were "
              "found to be repetitive (the same word repeated in a loop) and were subsequently re-translated with repetition "
              "blocking activated.")
    sub(doc, "B", "Additional data")
    para(doc, "As well as our core dataset, additional data (see Table I) was also employed. As with our core data, both SemEval-2016 "
              "and Kaggle tweets were translated and romanised. This data was only used for additional fine-tuning of our final "
              "model. Furthermore, the out-of-sample data served as additional test data. Pre-trained models such as NLLB-200, "
              "mBERT, XLM-R, MuRIL and Qwen2.5 can be accessed on Hugging Face.")
    table(doc, "External data and how it was used", ["Dataset (source)", "Purpose", "Use"], [
        ["GWSD (github.com/yiweiluo/GWStance)", "primary benchmark", "train/val/test, translated"],
        ["ClimateStance (HF eci-io/climate-evaluation)", "primary benchmark", "train/val/test, translated"],
        ["SemEval-2016 T6 (HF cardiffnlp/tweet_eval)", "tweets, same claim", "395 train / 169 test"],
        ["Kaggle climate tweets (edqian)", "more Against, informal", "5,400 train / 600 test"],
        ["Gemini 3.5 Flash-Lite (Google API)", "LLM judge", "labels compared with humans"],
    ], [4.3, 2.3, 2.2])
    sub(doc, "C", "Our own datasets")
    para(doc, "We created three datasets. (i) 184 comment-style training examples in Hindi, Bengali, romanised and English were "
              "generated with a Generative AI assistant (Claude) and every example was checked and corrected by us; they are used for "
              "training only. (ii) A challenge set of 64 comments with sarcasm, negation, implicit stance and romanised text was "
              "written by hand by us, for evaluation only. (iii) Real comments were collected with the official YouTube Data API v3 "
              f"(not web scraping): 881 comments from 47 Hindi/Bengali climate videos. After removing replies (starting with “@”) and "
              "grouping comments by script (Devanagari, Bengali, Latin; Latin split into English vs romanised by the share of common "
              f"English words), we sampled 100 Hindi, 100 Bengali and 100 romanised comments from {gold['video_id'].nunique()} videos "
              "(Fig. 1). Only the comment text and the video id are kept.")
    sub(doc, "D", "Annotation scheme")
    para(doc, "Favour: the comment agrees that climate change or global warming is real, serious or harmful, or that action is needed. "
              "Against: it denies, mocks or downplays it (hoax, exaggerated, “it is hot every year anyway”), including sarcasm. None: "
              "no stance on the claim (praise for the video, politics only, unrelated text, questions, greetings). Guidelines: stance "
              "is not sentiment; sarcasm is labelled by its intended meaning. Two authors labelled all 300 comments independently in a "
              "spreadsheet with fixed label choices, without seeing each other’s labels or the LLM’s, and then discussed every "
              f"disagreement to reach a final gold label. Agreement was κ = {k12:.2f}. AI assistance: Gemini labelled the same "
              f"comments separately (κ = {kg:.2f} against the gold labels); its labels were only compared with ours and never used "
              "as gold labels.")
    wide_figure(doc, "diag_gold_set.png", "Construction of the real-comment gold set and validation of the LLM judge.")
    sub(doc, "E", "Dataset statistics")
    rows = []
    for split in ("train", "val", "test"):
        g = en[en["split"] == split]
        c = g["label"].value_counts()
        rows.append(["Validation" if split == "val" else split.capitalize(), *[f"{c.get(l, 0):,}" for l in LABELS], f"{len(g):,}"])
    tot = en["label"].value_counts()
    rows.append(["Total", *[f"{tot[l]:,}" for l in LABELS], f"{len(en):,}"])
    table(doc, "Primary benchmark per split (identical in every language version)", ["Split", "Favour", "Against", "None", "Total"],
          rows, [2.2, 1.6, 1.6, 1.6, 1.6], bold_rows=(3,))
    syn = pd.read_csv(ROOT / "data" / "synthetic" / "youtube_style_comments.csv", keep_default_na=False)
    ch = pd.read_csv(ROOT / "data" / "challenge" / "challenge_hi_bn.csv", keep_default_na=False)
    cnt = lambda d, col="label": [f"{(d[col] == l).sum():,}" for l in LABELS] + [f"{len(d):,}"]  # noqa: E731
    rows = [["GWSD (each language)", *cnt(en[en["source"] == "GWSD"])],
            ["ClimateStance (each language)", *cnt(en[en["source"] == "ClimateStance"])],
            ["Benchmark, all 5 versions*", *[f"{5 * tot[l]:,}" for l in LABELS], f"{5 * len(en):,}"],
            ["Comment-style (GenAI)", *cnt(syn)], ["Challenge set (ours)", *cnt(ch)]]
    for lang in ("Hindi", "Bengali", "Romanised Hindi/Bengali"):
        rows.append([f"YouTube gold: {lang.split(' ')[0]}", *cnt(gold[gold["language"] == lang], "gold_label")])
    rows.append(["YouTube gold: total", *cnt(gold, "gold_label")])
    table(doc, "Samples per class, source and language", ["Data", "Favour", "Against", "None", "Total"], rows,
          [3.6, 1.3, 1.3, 1.3, 1.3], bold_rows=(9,))
    para(doc, f"*English, Hindi, Bengali, romanised Hindi and romanised Bengali. Against is only {against_pct:.0f}% of the benchmark, "
              "while real comments are mostly None. Average length: English 24.9, Hindi 28.3 and Bengali 21.0 words per text; real "
              "comments are shorter (Hindi 23.2, Bengali 15.3, romanised 11.6). Full statistics: results/dataset_statistics.md.",
         indent=False, size=8)

    # ---- IV
    section_title(doc, "Method")
    sub(doc, "A", "Preprocessing")
    para(doc, "Normalisation (Unicode NFC), de-URL-ing and transformations from: (i) @mentions to @user, (ii) hashtags, and (iii) "
              "emojis to text; plus shortening of repeated characters. Identical pre-processing normalisation is applied both in "
              "training and in deployment.")
    sub(doc, "B", "Models")
    para(doc, "TF-IDF word 1–2 and character 2–5-grams, logistic regression and linear SVM. Single language (English-only, as in base "
              "paper) English BERT; and multi-language models mBERT, XLM-R and MuRIL (both zero-shot transfer and translate-train: "
              "English and Hindi/Bengali). Probability ensembles are formed. Qwen2.5-0.5B/1.5B-Instruct was prompted with 0, 1 or 3 "
              "exemplar items per class and model performance was assessed via the logit scores of the first output token.")
    sub(doc, "C", "Final model")
    para(doc, "Our final model (Fig. 2) is MuRIL, with mean token vector aggregation, dropout and a linear layer. Initially, with "
              "MuRIL’s [CLS] vector the model predicted only Favour (Macro F1 0.26) due to near-identical [CLS] embeddings being "
              "produced for different inputs. This was overcome via mean pooling. Following this, the translate-train model is "
              "further trained (for 2 extra epochs at learning rate 2·10⁻⁵) using romanised versions of the data, external tweets "
              "(Section III-B) and our comment-like examples.")
    wide_figure(doc, "diag_block.png", "Block diagram of the final model with the real output for a Hindi comment. PP: preprocessing, "
                "TK: tokenizer, ME: MuRIL encoder, MP: mean pooling, CL: dropout + linear classifier, SM: softmax.")
    sub(doc, "D", "Class distribution")
    para(doc, "Class-weighted cross-entropy (reciprocal of class frequency), no re-balancing, and random over/under-sampling are used "
              "for fine-tuning of MuRIL. SMOTE is also used with logistic regression on both frozen MuRIL and TF-IDF features.")
    sub(doc, "E", "LLM assessor")
    para(doc, "Gemini 3.5 Flash-Lite is supplied with the list of labels and responds with a JSON object restricted to the 3 labels. "
              "Human evaluation is performed to assess consistency between Gemini and human assessment. This is then used for "
              "annotation.")

    # ---- V
    section_title(doc, "Experimental Method")
    para(doc, "Model trained with AdamW, learning rate 3·10⁻⁵, batch size 16, max 128 tokens. Trained for at most 6 epochs, using "
              "fp16 and fixed word embeddings. Training is performed on a 4 GB NVIDIA RTX 2050 GPU. The epoch with best Macro F1 on "
              "the validation set is retained. Macro F1 is the principal evaluation measure, and inter-rater agreement is assessed "
              f"using Cohen’s κ. The primary model is re-run for {n_seeds} different random seeds.")

    # ---- VI
    section_title(doc, "Results")
    sub(doc, "A", "Primary experiment")
    rows = []
    for tag, name in [("bert_en", "BERT, En only [1]"), ("tfidf_lr_en", "TF-IDF+LR, En only"), ("mbert_en", "mBERT, En only"),
                      ("xlmr_en", "XLM-R, En only"), ("muril_en", "MuRIL, En only"), ("llm_qwen1.5b_fewshot", "Qwen2.5-1.5B, 1-shot"),
                      ("tfidf_lr_tt", "TF-IDF+LR, TT"), ("mbert_tt", "mBERT, TT"), ("xlmr_tt", "XLM-R, TT"),
                      ("muril_tt", "MuRIL, TT"), ("ensemble_tt", "Ensemble, TT"), ("muril_robust2", "MuRIL Robust (final)")]:
        if m.get(tag):
            rows.append([name, *[f"{f1(tag, l):.3f}" for l in ("en", "hi", "bn")]])
    table(doc, "Macro F1 on the test sets (TT = translate-train)", ["Model", "En", "Hi", "Bn"], rows, [4.0, 1.4, 1.4, 1.4],
          bold_rows=(9,))
    t_main = ROMAN[N.tab - 1]
    para(doc, f"As in the base paper, the basic model achieves {m['bert_en']['results']['en']['accuracy'] * 100:.0f}% English "
              f"accuracy (as in [1]). However, it fails to generalise to Hindi and Bengali (Table {t_main}). All models benefit from "
              f"translate-train. Of individual models, MuRIL performs best. It attains {seeds['hi'][0]:.3f} ± {seeds['hi'][1]:.3f} "
              f"(Hindi) and {seeds['bn'][0]:.3f} ± {seeds['bn'][1]:.3f} (Bengali) across {n_seeds} seeds. Although the robust model "
              "loses 0.03 in F1 on formal Hindi, it shows significant improvement on comment-like data. Challenge set: 0.658 → "
              "0.773; held-out Kaggle tweets: 0.48 → 0.66; romanised test sets: 0.52 → 0.62 (Hindi).")
    sub(doc, "B", "Class imbalance")
    rows = [[name, f"{f1(t, 'hi'):.3f}", f"{f1(t, 'bn'):.3f}", f"{m[t]['results']['hi']['per_class_f1']['Against']:.3f}"]
            for t, name in BALANCE_ROWS if m.get(t)]
    table(doc, "Imbalance strategies for fine-tuned MuRIL", ["Strategy", "Hi", "Bn", "Against Hi"], rows,
          [3.9, 1.4, 1.4, 1.5], bold_rows=(0,))
    t_bal = ROMAN[N.tab - 1]
    sm = load("tfidf_smote", RESULTS_DIR / "metrics_imbalance")
    cw = load("tfidf_class_weights", RESULTS_DIR / "metrics_imbalance")
    para(doc, f"Class weighting is optimal or equal-optimal in both languages (Table {t_bal}). Oversampling involves continual "
              "repetition of under-represented examples, which leads to their memorisation (over-fitting). Undersampling removes "
              f"much data. Even for TF-IDF features, SMOTE ({sm['results']['hi']['macro_f1']:.3f} Hindi) under-performs class "
              f"weighting ({cw['results']['hi']['macro_f1']:.3f}).")
    sub(doc, "C", "Zero-shot and few-shot LLMs")
    rows = [[f"{name.split(' ')[0].replace('Qwen2.5-', '')} {shots}", *[f"{f1(t, l):.3f}" for l in ("en", "hi", "bn")]]
            for t, name, shots in LLM_ROWS if m.get(t)]
    table(doc, "Prompted Qwen2.5 without training", ["Model / examples", "En", "Hi", "Bn"], rows, [4.0, 1.4, 1.4, 1.4])
    t_llm = ROMAN[N.tab - 1]
    para(doc, "For the 0.5B model, performance is close to random. Whilst one training example per class proves beneficial for Hindi "
              "and Bengali, a third example is detrimental. Extended prompts negatively affect smaller models "
              f"(Table {t_llm}). All perform much worse than fine-tuned MuRIL.")
    sub(doc, "D", "Authentic YouTube comments")
    rows = [[name, f"{ag[k]['accuracy']:.3f}", f"{ag[k]['kappa']:.3f}"] for name, k in
            [("Annotator 1 vs 2", "annotator_1 vs annotator_2"), ("Gemini vs annotator 1", "gemini vs annotator_1"),
             ("Gemini vs annotator 2", "gemini vs annotator_2"), ("Gemini vs gold", "gemini vs final")]]
    table(doc, "Agreement on the 300 real comments", ["Pair", "Accuracy", "κ"], rows, [4.6, 1.8, 1.8], bold_rows=(3,))
    t_agr = ROMAN[N.tab - 1]
    rows = []
    for name, t in (("MuRIL, TT", "muril_tt"), ("MuRIL Robust (final)", "muril_robust2")):
        r = yt["models"][t]
        rows.append([name, f"{r['all']['macro_f1']:.3f}", f"{r['hi']['macro_f1']:.3f}", f"{r['bn']['macro_f1']:.3f}",
                     f"{r['roman']['macro_f1']:.3f}"])
    table(doc, "Macro F1 on the real-comment gold set", ["Model", "All", "Hi", "Bn", "Rom."], rows, [3.3, 1.3, 1.3, 1.3, 1.3],
          bold_rows=(1,))
    t_gold = ROMAN[N.tab - 1]
    para(doc, f"Inter-rater reliability is good (κ = {k12:.2f}). The LLM agrees with the gold-standard labels about as well as the "
              f"two humans agree with each other (κ = {kg:.2f}, Table {t_agr}). This validates the use of an LLM for annotation, with "
              "human verification. Authentic comments are more difficult to analyse than translations. The final model has a Macro "
              f"F1 score of {fy['all']['macro_f1']:.3f} (Table {t_gold}). Romanised comments see the greatest improvement. Against "
              f"is still the poorest class (F1 {fy['all']['per_class_f1']['Against']:.2f}). It is uncommon "
              f"({gd.get('Against', 0)}/300) and typically has a sarcastic tone.")

    # ---- VII
    section_title(doc, "System and Deployment")
    para(doc, "Fig. 3 displays the system. An offline training phase is followed by deployment of the 916 MB model using a Flask API "
              "running on our machine and published through a free Cloudflare https tunnel (free Hugging Face Docker Spaces now "
              "require a paid plan). The static Vercel website enables real-time predictions, with progressive breakdown "
              "(data-cleaning, tokenisation, probabilities and key words). CSV files can also be classified in batches. Finally, "
              "there is a mobile app for annotation where the annotated file is stored locally. For final assessment, "
              "src/predict_final.py (or the batch classification page) analyses input.csv (columns Id, text) and outputs "
              "output_<group_id>.csv (columns Id, label). All Ids are preserved and ordered as in the input file.")
    wide_figure(doc, "diag_architecture.png", "System architecture: offline training (A) and the deployed web system (B).")

    # ---- VIII
    section_title(doc, "Limitations and Ethics")
    para(doc, "Although translated corpora are relatively ‘clean’, they can introduce additional translation-specific errors. The "
              "genuine gold corpus is limited in size and also has few Against samples, so its per-class scores have high variance. "
              "Our annotators are not subject matter experts. Furthermore, only comment content and video ids are shared, and no "
              "personal information is disclosed.")
    para(doc, "As permitted by the course guidelines, we used Generative AI tools as assistants: Claude (Anthropic) to help write and "
              "debug code, generate the 184 comment-style training examples (Section III-C) and draft and structure this paper, and "
              "Gemini as an LLM judge (Section III-D). All experiments were run by the team, and every claim, number and table in this "
              "paper was checked against our code outputs (results/ in the repository) by the authors.", "Use of Generative AI: ")

    # ---- IX
    section_title(doc, "Conclusion")
    para(doc, "We utilise MuRIL with translate-train and apply it to Hindi and Bengali for climate stance classification. Class "
              "weighting is the superior method for managing class distribution. Small prompt-based LLMs are not competitive. "
              "However, a large LLM can successfully act as an annotator after being verified by human assessors. Future research "
              "will involve labelling further authentic comments (with human verification, supported by LLMs), transliteration of "
              "romanised text back to native script and parameter-efficient fine-tuning of multi-lingual LLMs.")
    section_title(doc, "Acknowledgment")
    para(doc, "We are grateful to our mentor, Dr. Supriya Chanda at Bennett University, for her insights into both experimental and "
              "assessment processes.")

    section_title(doc, "References")
    for i, ref in enumerate([
        "Y. Luo, D. Card, and D. Jurafsky, “Detecting stance in media on global warming,” in Findings of EMNLP, 2020.",
        "P. Vaid, M. Pant, and M. Shrivastava, “Towards fine-grained classification of climate change related social media text,” in Proc. ACL Student Research Workshop, 2022.",
        "S. Mohammad, S. Kiritchenko, P. Sobhani, X. Zhu, and C. Cherry, “SemEval-2016 Task 6: Detecting stance in tweets,” in Proc. SemEval, 2016.",
        "S. Khanuja et al., “MuRIL: Multilingual representations for Indian languages,” arXiv:2103.10730, 2021.",
        "A. Conneau et al., “Unsupervised cross-lingual representation learning at scale,” in Proc. ACL, 2020.",
        "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in Proc. NAACL, 2019.",
        "NLLB Team, “No language left behind: Scaling human-centered machine translation,” arXiv:2207.04672, 2022.",
        "M. T. Ribeiro, S. Singh, and C. Guestrin, “‘Why should I trust you?’: Explaining the predictions of any classifier,” in Proc. KDD, 2016.",
        "N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” JAIR, vol. 16, 2002.",
        "L. Zheng et al., “Judging LLM-as-a-judge with MT-Bench and Chatbot Arena,” in NeurIPS Datasets and Benchmarks, 2023.",
        "Qwen Team, “Qwen2.5 technical report,” arXiv:2412.15115, 2024.",
        "J. Cohen, “A coefficient of agreement for nominal scales,” Educational and Psychological Measurement, vol. 20, no. 1, 1960.",
    ], 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        run(p, f"[{i}]  {ref}", 8)

    doc.save(OUT)
    print(f"Saved -> {OUT}  ({N.fig} figures, {N.tab} tables)")


if __name__ == "__main__":
    main()
