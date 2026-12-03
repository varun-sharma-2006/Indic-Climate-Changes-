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
    p = para(doc, "Stance detection on climate change has been studied almost only in English, while Indian audiences discuss the "
                  "topic in Hindi and Bengali, often in informal, romanised and sarcastic comments. We classify comments as Favour, "
                  "Against or None towards the claim “Climate change and global warming is a serious concern”. Without any labelled "
                  "Hindi/Bengali training data, we translate two English stance datasets with NLLB-200 and fine-tune multilingual "
                  "transformers (translate-train). MuRIL with mean pooling raises Macro F1 from "
                  f"{f1('bert_en', 'hi'):.2f}/{f1('bert_en', 'bn'):.2f} (the English BERT of the base paper) to "
                  f"{f1('muril_tt', 'hi'):.2f}/{f1('muril_tt', 'bn'):.2f} on Hindi/Bengali. A class-weighted loss outperforms over-, "
                  "under-sampling and SMOTE, and small prompted LLMs (0.5B–1.5B) remain far behind fine-tuned models. We release a gold "
                  "set of 300 real YouTube comments in Hindi, Bengali and romanised script labelled by two annotators "
                  f"(Cohen’s κ = {k12:.2f}); a large LLM judge agrees with it at κ = {kg:.2f}, and our final model reaches Macro F1 "
                  f"{fy['all']['macro_f1']:.3f}. The system is deployed as a free web application with a phone labelling interface.",
             "Abstract—", indent=False, size=9)
    p.runs[0].italic = True
    para(doc, "stance detection, climate change, Hindi, Bengali, cross-lingual transfer, MuRIL, LLM-as-a-judge, class imbalance.",
         "Index Terms—", indent=False, size=9, italic_lead=True)

    # ---- I
    section_title(doc, "Introduction")
    para(doc, "Stance detection identifies whether a text supports, opposes or is neutral towards a target claim. For climate change "
              "it measures how the public receives scientific findings and policy. Luo et al. [1] introduced the Global Warming Stance "
              "Dataset (GWSD) of English news sentences and fine-tuned BERT [6]. Hindi and Bengali, spoken by more than 800 million "
              "people, have no labelled climate-stance data, and real user comments add code-mixing, romanisation, emojis and sarcasm.")
    para(doc, "We study whether stance knowledge can be transferred to these languages and how well the result works on real comments. "
              "Our contributions are:")
    for text in ["a translate-train benchmark for Hindi and Bengali built from GWSD and ClimateStance, and a comparison of classical, "
                 "multilingual transformer and LLM approaches against the base paper;",
                 "a controlled comparison of class-imbalance strategies and of zero- vs few-shot small LLMs;",
                 f"a public gold set of 300 real YouTube comments (κ = {k12:.2f}) and a validation of Gemini as an LLM judge;",
                 "an open-source, deployed system for prediction, explanation and mobile annotation."]:
        item(doc, text)

    # ---- II
    section_title(doc, "Related Work")
    para(doc, "Climate stance datasets include GWSD [1] (news), ClimateStance [2] (tweets) and the climate target of SemEval-2016 "
              "Task 6 [3], whose target matches our claim. Multilingual encoders such as mBERT [6], XLM-R [5] and MuRIL [4], the "
              "latter pre-trained on 17 Indian languages including transliterated text, enable cross-lingual transfer; NLLB-200 [7] "
              "provides machine translation for low-resource languages, which makes translate-train possible. Instruction-tuned "
              "LLMs such as Qwen2.5 [11] can classify without training, and strong LLMs are used as annotators (LLM-as-a-judge [10]), "
              "which requires validation against humans with chance-corrected agreement [12]. Class imbalance is commonly handled by "
              "loss weighting, resampling or SMOTE [9]; LIME [8] explains individual predictions.")

    # ---- III
    section_title(doc, "Data")
    sub(doc, "A", "Translate-train benchmark")
    para(doc, f"We merge GWSD (2,050 sentences) and ClimateStance (3,580 tweets), map their labels to Favour / Against / None, and split "
              f"80/10/10 by sentence id ({len(en):,} examples; test set 555). Against is only {against_pct:.0f}% of the data. Every "
              "sentence is translated into Hindi and Bengali with NLLB-200 (600M); a sentence and its translations share one split, "
              "which prevents cross-lingual leakage. About 0.4% of translations degenerated into repeated words and were re-translated "
              "with repetition blocking. We also generate romanised copies.")
    sub(doc, "B", "Robustness data")
    para(doc, "For comment-style input we add SemEval-2016 climate tweets (564), a class-balanced sample of 6,000 Kaggle climate tweets "
              "and 184 comment-style examples, all translated and romanised, and a hand-written challenge set of 64 Hindi/Bengali "
              "comments with sarcasm, negation and implicit stance (evaluation only).")
    sub(doc, "C", "Real YouTube gold set")
    para(doc, "Using the YouTube Data API we collected 881 comments from 47 Hindi/Bengali climate videos, removed replies, detected the "
              "script and sampled 100 Hindi, 100 Bengali and 100 romanised comments (Fig. 1). Two authors labelled all 300 independently "
              f"and resolved disagreements, giving {gd.get('Favour', 0)} Favour, {gd.get('Against', 0)} Against and {gd.get('None', 0)} None. "
              "Only comment text and video id are released.")
    wide_figure(doc, "diag_gold_set.png", "Construction of the real-comment gold set and validation of the LLM judge.")

    # ---- IV
    section_title(doc, "Method")
    sub(doc, "A", "Preprocessing")
    para(doc, "Unicode NFKC normalisation, URL removal, @mentions → @user, hashtag segmentation, emoji-to-text conversion and "
              "shortening of repeated characters; the same function is used in training and deployment.")
    sub(doc, "B", "Models")
    para(doc, "TF-IDF (word 1–2 and character 2–5-grams) with logistic regression and linear SVM; English BERT trained on English only "
              "(base-paper setting); mBERT, XLM-R and MuRIL trained on English only (zero-shot transfer) or on English, Hindi and "
              "Bengali (translate-train); probability-averaging ensembles; and Qwen2.5-0.5B/1.5B-Instruct prompted with 0, 1 or 3 "
              "examples per label, scored by the logits of the first answer token.")
    sub(doc, "C", "Final model")
    para(doc, "Our final model (Fig. 2) is MuRIL with mean pooling over token vectors, dropout and a linear layer. With the [CLS] vector "
              "MuRIL collapsed to predicting Favour (Macro F1 0.26), as its [CLS] embeddings were nearly identical across inputs; mean "
              "pooling solved this. The translate-train model is further trained on the robustness data of Section III-B.")
    wide_figure(doc, "diag_model.png", "Architecture of the final model.")
    sub(doc, "D", "Class imbalance")
    para(doc, "We compare a class-weighted cross-entropy loss (inverse class frequency), no balancing, random oversampling and random "
              "undersampling for fine-tuned MuRIL, and additionally SMOTE for logistic regression on TF-IDF and frozen MuRIL features.")
    sub(doc, "E", "LLM judge")
    para(doc, "Gemini 3.5 Flash-Lite receives the label definitions and returns a JSON object constrained to the three labels. We "
              "measure its agreement with the human labels before using it for further annotation.")

    # ---- V
    section_title(doc, "Experimental Setup")
    para(doc, "AdamW, learning rate 3·10⁻⁵, batch size 16, maximum 128 tokens, up to 6 epochs, fp16 and frozen word embeddings on a "
              "4 GB NVIDIA RTX 2050 GPU. The epoch with the best validation Macro F1 is kept. The main metric is Macro F1 over the "
              f"three classes; agreement is measured with Cohen’s κ. We repeat the main model with {n_seeds} random seeds.")

    # ---- VI
    section_title(doc, "Results")
    sub(doc, "A", "Main benchmark")
    rows = []
    for tag, name in [("bert_en", "BERT, En only [1]"), ("tfidf_lr_en", "TF-IDF+LR, En only"), ("mbert_en", "mBERT, En only"),
                      ("xlmr_en", "XLM-R, En only"), ("muril_en", "MuRIL, En only"), ("llm_qwen1.5b_fewshot", "Qwen2.5-1.5B, 1-shot"),
                      ("tfidf_lr_tt", "TF-IDF+LR, TT"), ("mbert_tt", "mBERT, TT"), ("xlmr_tt", "XLM-R, TT"),
                      ("muril_tt", "MuRIL, TT"), ("ensemble_tt", "Ensemble, TT"), ("muril_robust2", "MuRIL Robust (final)")]:
        if m.get(tag):
            rows.append([name, *[f"{f1(tag, l):.3f}" for l in ("en", "hi", "bn")]])
    table(doc, "Macro F1 on the test sets (TT = translate-train)", ["Model", "En", "Hi", "Bn"], rows, [4.0, 1.4, 1.4, 1.4],
          bold_rows=(9,))
    para(doc, f"The base-paper model reaches {m['bert_en']['results']['en']['accuracy'] * 100:.0f}% accuracy in English, matching [1], "
              "but does not transfer to Hindi and Bengali (Table I). Translate-train improves every model; MuRIL is the best single "
              f"model, and over {n_seeds} seeds it gives {seeds['hi'][0]:.3f} ± {seeds['hi'][1]:.3f} (Hindi) and "
              f"{seeds['bn'][0]:.3f} ± {seeds['bn'][1]:.3f} (Bengali). The final robust model trades 0.03 F1 on formal Hindi for large "
              "gains on comment-style data: challenge set 0.658 → 0.773, held-out Kaggle tweets 0.48 → 0.66, romanised test sets "
              "0.52 → 0.62 (Hindi).")
    sub(doc, "B", "Class imbalance")
    rows = [[name, f"{f1(t, 'hi'):.3f}", f"{f1(t, 'bn'):.3f}", f"{m[t]['results']['hi']['per_class_f1']['Against']:.3f}"]
            for t, name in BALANCE_ROWS if m.get(t)]
    table(doc, "Imbalance strategies for fine-tuned MuRIL", ["Strategy", "Hi", "Bn", "Against Hi"], rows,
          [3.9, 1.4, 1.4, 1.5], bold_rows=(0,))
    sm = load("tfidf_smote", RESULTS_DIR / "metrics_imbalance")
    cw = load("tfidf_class_weights", RESULTS_DIR / "metrics_imbalance")
    para(doc, "Class weighting is best or equal-best in both languages (Table II) at no extra cost. Oversampling repeats the few Against "
              "examples until they are memorised and undersampling discards most of the data. With TF-IDF features, SMOTE "
              f"({sm['results']['hi']['macro_f1']:.3f} Hindi) is also below class weights ({cw['results']['hi']['macro_f1']:.3f}).")
    sub(doc, "C", "Zero-shot vs few-shot LLMs")
    rows = [[f"{name.split(' ')[0].replace('Qwen2.5-', '')} {shots}", *[f"{f1(t, l):.3f}" for l in ("en", "hi", "bn")]]
            for t, name, shots in LLM_ROWS if m.get(t)]
    table(doc, "Prompted Qwen2.5 without training", ["Model / examples", "En", "Hi", "Bn"], rows, [4.0, 1.4, 1.4, 1.4])
    para(doc, "The 0.5B model is near chance. For 1.5B, one example per label helps Hindi and Bengali, but three examples hurt: longer "
              "prompts degrade small models (Table III). All are far below fine-tuned MuRIL.")
    sub(doc, "D", "Real YouTube comments")
    rows = [[name, f"{ag[k]['accuracy']:.3f}", f"{ag[k]['kappa']:.3f}"] for name, k in
            [("Annotator 1 vs 2", "annotator_1 vs annotator_2"), ("Gemini vs annotator 1", "gemini vs annotator_1"),
             ("Gemini vs annotator 2", "gemini vs annotator_2"), ("Gemini vs gold", "gemini vs final")]]
    table(doc, "Agreement on the 300 real comments", ["Pair", "Accuracy", "κ"], rows, [4.6, 1.8, 1.8], bold_rows=(3,))
    rows = []
    for name, t in (("MuRIL, TT", "muril_tt"), ("MuRIL Robust (final)", "muril_robust2")):
        r = yt["models"][t]
        rows.append([name, f"{r['all']['macro_f1']:.3f}", f"{r['hi']['macro_f1']:.3f}", f"{r['bn']['macro_f1']:.3f}",
                     f"{r['roman']['macro_f1']:.3f}"])
    table(doc, "Macro F1 on the real-comment gold set", ["Model", "All", "Hi", "Bn", "Rom."], rows, [3.3, 1.3, 1.3, 1.3, 1.3],
          bold_rows=(1,))
    para(doc, f"Human agreement is substantial (κ = {k12:.2f}) and the LLM judge agrees with the gold labels about as well as the two "
              f"humans agree with each other (κ = {kg:.2f}, Table IV), supporting LLM-assisted annotation with human checks. Real "
              f"comments are harder than translated text: the final model reaches {fy['all']['macro_f1']:.3f} Macro F1 (Table V), "
              f"with the largest gain on romanised comments. Against remains the weakest class (F1 "
              f"{fy['all']['per_class_f1']['Against']:.2f}): it is rare ({gd.get('Against', 0)}/300) and usually sarcastic.")

    # ---- VII
    section_title(doc, "System and Deployment")
    para(doc, "Fig. 3 shows the system. Training runs offline; the 916 MB model is served by a Flask API in a Docker container on a "
              "free Hugging Face Space, and the static website on Vercel provides live prediction with a step-by-step explanation "
              "(cleaning, tokens, probabilities, word importance), batch classification of CSV files in the required “ID, Predicted "
              "Label” format, and a mobile labelling interface that keeps the annotated file on the device.")
    wide_figure(doc, "diag_architecture.png", "System architecture: offline training (A) and the deployed web system (B).")

    # ---- VIII
    section_title(doc, "Limitations and Ethics")
    para(doc, "Translated test sets are cleaner than real text and may carry translation artefacts; the real gold set is small and has "
              "few Against examples, so its per-class scores have high variance. Our annotators are students, not domain experts. We "
              "release only comment text and video ids, no user identities. An AI assistant helped write code and draft the 184 "
              "comment-style training examples, which were checked by the authors; all experiments were run and verified by the team.")

    # ---- IX
    section_title(doc, "Conclusion")
    para(doc, "Translate-train with MuRIL transfers climate-stance detection to Hindi and Bengali without labelled target data. Class "
              "weighting is the most effective imbalance strategy, small prompted LLMs are not competitive, and a large LLM is a "
              "reliable judge once validated against humans. Future work will use LLM-assisted, human-checked labels of more real "
              "comments, transliteration of romanised text, and parameter-efficient fine-tuning of multilingual LLMs.")
    section_title(doc, "Acknowledgment")
    para(doc, "We thank our guide, Dr. Supriya Chanda, Bennett University, for feedback on the experiments and the evaluation design.")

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
