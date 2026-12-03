"""Builds docs/Project_Report.docx: the full project report with diagrams, from the files in results/.

Usage:  python src/make_diagrams.py ; python docs/make_project_report.py
Live links (website, model API) are read from docs/links.json once the app is deployed.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs"))
from config import FIG_DIR, LABELS, METRICS_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from make_progress_report import ROBUST_ROWS, add_table, seed_stats, shade  # noqa: E402

OUT = ROOT / "docs" / "Project_Report.docx"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x5B, 0x66)
REPORT_DATE = "December 2026"
REPO = "https://github.com/varun-sharma-2006/Indic-Climate-Changes-"
TEAM = [("Varun Sharma", "S24CSEU0170"), ("Yashika Garg", "S24CSEU0235"),
        ("Priyanshu Raj", "S24CSEU1142"), ("Advay Sinha", "S24CSEU2059")]

MAIN_ROWS = [
    ("tfidf_lr_en", "TF-IDF + Logistic Regression", "English only"),
    ("bert_en", "English BERT (base paper setting)", "English only"),
    ("mbert_en", "mBERT", "English only (zero-shot)"),
    ("xlmr_en", "XLM-R", "English only (zero-shot)"),
    ("muril_en", "MuRIL", "English only (zero-shot)"),
    ("llm_qwen1.5b_fewshot", "Qwen2.5-1.5B LLM (1 example / label)", "No training"),
    ("tfidf_lr_tt", "TF-IDF + Logistic Regression", "Translate-train"),
    ("tfidf_svm_tt", "TF-IDF + Linear SVM", "Translate-train"),
    ("mbert_tt", "mBERT", "Translate-train"),
    ("xlmr_tt", "XLM-R", "Translate-train"),
    ("muril_tt", "MuRIL (mean pooling)", "Translate-train"),
    ("ensemble_tt", "Ensemble (mBERT + XLM-R + MuRIL)", "Translate-train"),
    ("muril_tt_rom", "MuRIL + romanised data", "Translate-train + romanised"),
    ("muril_robust2", "MuRIL Robust 2 (final model)", "+ romanised, SemEval, Kaggle, comments"),
]
BALANCE_ROWS = [("muril_tt", "Class-weighted loss (used)"), ("muril_tt_noweights", "No balancing"),
                ("muril_tt_oversample", "Random oversampling"), ("muril_tt_undersample", "Random undersampling")]
LLM_ROWS = [("llm_qwen0.5b_0shot", "Qwen2.5-0.5B (SLM)", "zero-shot"), ("llm_qwen0.5b_1shot", "Qwen2.5-0.5B (SLM)", "1 per label"),
            ("llm_qwen0.5b_3shot", "Qwen2.5-0.5B (SLM)", "3 per label"), ("llm_qwen1.5b_0shot", "Qwen2.5-1.5B", "zero-shot"),
            ("llm_qwen1.5b_fewshot", "Qwen2.5-1.5B", "1 per label"), ("llm_qwen1.5b_3shot", "Qwen2.5-1.5B", "3 per label")]


def load(tag, folder=METRICS_DIR):
    p = folder / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


# ---------------------------------------------------------------- formatting helpers
class Counter:
    def __init__(self):
        self.fig = self.tab = 0


N = Counter()


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15 if level == 1 else 12)
    r.font.color.rgb = NAVY
    if level == 1:
        p_pr = p._p.get_or_add_pPr()
        bdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "9DB1CC")):
            bottom.set(qn(k), v)
        bdr.append(bottom)
        p_pr.append(bdr)


def para(doc, text, lead=None, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.alignment = align
    if lead:
        p.add_run(lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def bullet(doc, text, lead=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if lead:
        p.add_run(lead).bold = True
    p.add_run(text)


def caption(doc, text, kind):
    if kind == "Figure":
        N.fig += 1
        n = N.fig
    else:
        N.tab += 1
        n = N.tab
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(8 if kind == "Figure" else 3)
    p.paragraph_format.keep_with_next = kind == "Table"
    r = p.add_run(f"{kind} {n}. ")
    r.bold = True
    r.font.size = Pt(9)
    r2 = p.add_run(text)
    r2.italic = True
    r2.font.size = Pt(9)
    r2.font.color.rgb = GREY
    return n


def figure(doc, name, text, width=16.5):
    path = FIG_DIR / name
    if not path.exists():
        print("missing figure", name)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(path), width=Cm(width))
    caption(doc, text, "Figure")


def table(doc, text, header, rows, widths, **kw):
    caption(doc, text, "Table")
    add_table(doc, header, rows, widths, size=kw.pop("size", 9), **kw)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def page_numbers(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size = Pt(9)
    run.font.color.rgb = GREY


# ---------------------------------------------------------------- report
def main():
    links = json.loads((ROOT / "docs" / "links.json").read_text(encoding="utf8"))
    m = {t: load(t) for t, _, _ in MAIN_ROWS + LLM_ROWS} | {t: load(t) for t, _ in BALANCE_ROWS}
    f1 = lambda t, l: m[t]["results"][l]["macro_f1"]  # noqa: E731
    yt = json.loads((RESULTS_DIR / "youtube_eval.json").read_text(encoding="utf8"))
    gold = pd.read_csv(ROOT / "data" / "gold" / "youtube_gold_300.csv", keep_default_na=False)
    en = pd.read_csv(PROCESSED_DIR / "english.csv", keep_default_na=False)
    n_seeds, seeds = seed_stats()
    n_tests = sum(len(re.findall(r"^def test_", p.read_text(encoding="utf8"), re.M)) for p in (ROOT / "tests").glob("test_*.py"))
    ag = yt["agreement"]
    k12, kg = ag["annotator_1 vs annotator_2"], ag["gemini vs final"]
    final_yt = yt["models"]["muril_robust2"]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    page_numbers(sec)

    # ---------------- title page
    for _ in range(3):
        doc.add_paragraph()
    for text, size, bold, color in [
        ("BENNETT UNIVERSITY", 13, True, GREY), ("School of Computer Science Engineering and Technology", 11, False, GREY),
        ("", 11, False, GREY), ("Detecting Stance in Media on Global Warming", 24, True, NAVY),
        ("for Indic Languages", 24, True, NAVY), ("", 11, False, GREY),
        ("Project Report", 15, True, None),
        ("Stance detection (Favour / Against / None) on Hindi and Bengali comments", 11.5, False, GREY),
        ("towards the claim “Climate change and global warming is a serious concern”", 11.5, False, GREY)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(text)
        r.bold, r.font.size = bold, Pt(size)
        if color:
            r.font.color.rgb = color
    doc.add_paragraph()
    t = doc.add_table(rows=0, cols=2)
    t.alignment = 1
    for name, enr in [("Submitted by", "")] + TEAM + [("", ""), ("Under the guidance of", ""), ("Dr. Supriya Chanda", "")]:
        c = t.add_row().cells
        c[0].text, c[1].text = name, enr
        for cell in c:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in cell.paragraphs[0].runs:
                r.font.size = Pt(11)
                r.bold = name in ("Submitted by", "Under the guidance of")
        c[0].width, c[1].width = Cm(7), Cm(5)
    doc.add_paragraph()
    for line in [REPORT_DATE, f"Code and data: {REPO}",
                 f"Live demo: {links['website'] or 'link added after deployment'}"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(line)
        r.font.size = Pt(10)
        r.font.color.rgb = GREY
    page_break(doc)

    # ---------------- abstract + contents
    heading(doc, "Abstract")
    para(doc, "Public opinion on climate change in India is increasingly expressed in Hindi and Bengali on platforms such as "
              "YouTube, but stance-detection research and datasets are almost entirely in English. We build a system that "
              "classifies a comment as Favour, Against or None towards the claim “Climate change and global warming is a "
              "serious concern”. Starting from the English base paper (Luo, Card and Jurafsky, 2020), we translate two English "
              "stance datasets into Hindi and Bengali with NLLB-200 (translate-train), add romanised and comment-style data, and "
              "compare classical models, multilingual transformers and prompted LLMs. MuRIL with mean pooling raises Macro F1 "
              f"on Hindi / Bengali from {f1('bert_en', 'hi'):.2f} / {f1('bert_en', 'bn'):.2f} (base-paper BERT) to "
              f"{f1('muril_tt', 'hi'):.2f} / {f1('muril_tt', 'bn'):.2f}, stable over {n_seeds} random seeds. We compare class-imbalance "
              "strategies (class weights, oversampling, undersampling, SMOTE) and zero- vs few-shot small LLMs. To test on real data "
              "we collected YouTube comments, and two of us labelled 300 of them (100 Hindi, 100 Bengali, 100 romanised; Cohen’s κ = "
              f"{k12['kappa']:.2f}); an LLM judge (Gemini) agrees with our final labels at κ = {kg['kappa']:.2f}. Our final model reaches "
              f"Macro F1 {final_yt['all']['macro_f1']:.3f} on these real comments. The model is deployed as a web application "
              "(prediction, explanation, batch files and a phone labelling app) on free hosting.")
    para(doc, "Keywords: stance detection, climate change, Hindi, Bengali, cross-lingual transfer, MuRIL, translate-train, "
              "LLM-as-a-judge, class imbalance.", italic=True, size=10)

    heading(doc, "Contents")
    for line in ["1. Introduction", "2. Background and Related Work", "3. Datasets", "4. System Architecture",
                 "5. Methodology", "6. Real YouTube Comments: Gold Set and LLM-as-a-Judge", "7. Results and Analysis",
                 "8. Deployment and User Interface", "9. Testing and Reproducibility", "10. Challenges and Solutions",
                 "11. Conclusion and Future Work", "12. Team Contributions", "References"]:
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Cm(0.5)
    page_break(doc)

    # ---------------- 1. introduction
    heading(doc, "1. Introduction")
    para(doc, "Stance detection decides whether a text supports, opposes or says nothing about a given claim. For climate change "
              "this tells researchers and communicators how the public reacts to news, policies and scientific findings. The base "
              "paper of our project, “Detecting Stance in Media on Global Warming” (Luo et al., 2020), built the Global Warming "
              "Stance Dataset (GWSD) of English news sentences and trained an English BERT model. Indian audiences, however, mostly "
              "discuss climate in Hindi and Bengali, often in informal comments, mixed with English, written in English letters "
              "(romanised), with emojis and sarcasm. No labelled climate-stance data exists for these languages.")
    para(doc, "Our objectives:")
    for lead, text in [
        ("Transfer to Indian languages: ", "build Hindi and Bengali training data and models that work without hand-labelled Hindi/Bengali training data."),
        ("Fair comparison: ", "reproduce the base paper and compare classical, multilingual transformer and LLM approaches with Macro F1."),
        ("Robustness: ", "handle class imbalance, informal comments, romanised text and sarcasm."),
        ("Real-world evaluation: ", "label real YouTube comments ourselves (two annotators, Cohen’s κ) and test an LLM as a judge."),
        ("Usable system: ", "a deployed web application for prediction, explanation, batch files and labelling on a phone."),
    ]:
        bullet(doc, text, lead)

    # ---------------- 2. background
    heading(doc, "2. Background and Related Work")
    for lead, text in [
        ("Base paper. ", "Luo et al. (2020) annotated 2,050 English news sentences about global warming as agree / neutral / disagree "
         "and fine-tuned BERT (about 75% accuracy). It does not cover any Indian language."),
        ("Climate stance on social media. ", "ClimateStance (Vaid et al., 2022) labels 3,580 climate tweets; SemEval-2016 Task 6 "
         "(Mohammad et al., 2016) contains a “climate change is a real concern” target, the same claim as ours."),
        ("Multilingual models. ", "mBERT and XLM-R (Conneau et al., 2020) are pre-trained on about 100 languages; MuRIL (Khanuja et al., "
         "2021) is pre-trained on 17 Indian languages including romanised text, which suits our task."),
        ("Machine translation. ", "NLLB-200 (NLLB Team, 2022) translates between 200 languages, including Hindi and Bengali, "
         "and makes translate-train possible: training on machine-translated copies of English data."),
        ("LLMs. ", "Instruction-tuned LLMs can classify without training (zero-/few-shot), and large LLMs are increasingly used as "
         "annotators (“LLM-as-a-judge”, Zheng et al., 2023), which must be validated against human labels."),
        ("Explainability. ", "LIME (Ribeiro et al., 2016) shows which words drive a prediction."),
    ]:
        para(doc, text, lead)

    # ---------------- 3. datasets
    heading(doc, "3. Datasets")
    para(doc, "We map every dataset to the same three labels (Favour, Against, None) for our claim. The two main English datasets are "
              "translated into Hindi and Bengali; a sentence and its translations keep one id and one split, so no test sentence "
              "appears in training in another language (checked by unit tests).")
    table(doc, "Datasets used. All files except the Kaggle tweets are in the repository (data/README.md has download links).",
          ["Dataset", "Source", "Text type", "Size", "Used for"], [
              ["GWSD (base paper)", "Luo et al. 2020", "News sentences", "2,050", "Train / val / test"],
              ["ClimateStance", "Vaid et al. 2022", "Tweets", "3,580", "Train / val / test"],
              ["SemEval-2016 Task 6 (climate)", "Mohammad et al. 2016", "Tweets", "564", "Robustness: train + test"],
              ["Kaggle Climate Change Tweets", "Kaggle (balanced sample)", "Tweets", "6,000", "Robustness: train + test"],
              ["Comment-style examples", "Ours (AI-assisted, checked)", "Comments", "184", "Training only"],
              ["Challenge set", "Ours, hand-written", "Comments", "64", "Evaluation only"],
              ["YouTube gold set", "Ours, 2 annotators", "Real comments", "300", "Evaluation only (gold)"],
          ], [4.4, 4.2, 2.6, 1.4, 4.0], center_from=2)
    rows = []
    for split in ["train", "val", "test"]:
        g = en[en["split"] == split]
        c = g["label"].value_counts()
        rows.append(["Validation" if split == "val" else split.capitalize(), f"{len(g):,}", *[f"{c.get(l, 0):,}" for l in LABELS],
                     f"{len(g) * 3:,}"])
    tot = en["label"].value_counts()
    rows.append(["Total", f"{len(en):,}", *[f"{tot[l]:,}" for l in LABELS], f"{len(en) * 3:,}"])
    table(doc, f"Main benchmark (GWSD + ClimateStance) per split, identical in English, Hindi and Bengali. Against is only "
               f"{100 * tot['Against'] / len(en):.0f}% of the data.",
          ["Split", "English", "Favour", "Against", "None", "En + Hi + Bn"], rows, [2.8, 2.4, 2.4, 2.4, 2.4, 2.8], bold_rows=(3,))
    ct = pd.crosstab(gold["language"], gold["gold_label"]).reindex(columns=LABELS, fill_value=0)
    table(doc, "Our gold test set of real YouTube comments (data/gold/youtube_gold_300.csv). Real comments are mostly None.",
          ["Language", "Favour", "Against", "None", "Total"],
          [[lang, *[int(ct.loc[lang, l]) for l in LABELS], int(ct.loc[lang].sum())] for lang in ct.index]
          + [["Total", *[int(ct[l].sum()) for l in LABELS], len(gold)]], [5.5, 2.5, 2.5, 2.5, 2.5], bold_rows=(3,))
    figure(doc, "class_distribution.png", "Class distribution of the datasets.", width=13)

    # ---------------- 4. architecture
    heading(doc, "4. System Architecture")
    para(doc, "The system has an offline part, where data is prepared and the model is trained on our laptop GPU, and an online "
              "part, where the trained model serves predictions to a website. Figure 2 shows both.")
    figure(doc, "diag_architecture.png", "System architecture: offline training (A) and the deployed web system (B).", width=16.5)
    table(doc, "Components of the deployed system.", ["Component", "Technology", "Role"], [
        ["Website", "HTML/JavaScript on Vercel (free)", "Prediction demo, results, batch CSV upload, labelling app"],
        ["Labelling app", "label.html + SheetJS in the browser", "Label comments on a phone; the file never leaves the device"],
        ["Model API", "Flask on our laptop (CPU) behind a free Cloudflare https tunnel", "/api/predict, /api/batch, /api/info"],
        ["Model", "MuRIL + mean pooling + linear layer (PyTorch)", "Favour / Against / None probabilities"],
        ["Training pipeline", "Python scripts in src/, NVIDIA RTX 2050 (4 GB)", "Data, translation, training, evaluation"],
        ["Evaluation tools", "eval_youtube.py, llm_judge.py (Gemini API)", "Human agreement, LLM judge, model scores"],
    ], [3.2, 6.0, 7.4], center_from=9)

    # ---------------- 5. methodology
    heading(doc, "5. Methodology")
    figure(doc, "diag_pipeline.png", "Project pipeline, from data collection to deployment.", width=12.5)
    heading(doc, "5.1 Preprocessing", 2)
    para(doc, "The same cleaning is used in training and in the web app: Unicode normalisation (NFKC), HTML entities decoded, URLs "
              "removed, @mentions replaced by @user, hashtags split into words (#ClimateHoax → climate hoax), emojis converted to "
              "words (they often carry the stance, e.g. 😂 after a claim signals mockery), and letters repeated more than twice "
              "shortened (sooooo → soo). The web demo shows every step for any comment.")
    heading(doc, "5.2 Translate-train and romanisation", 2)
    para(doc, "Every English sentence is translated into Hindi and Bengali with NLLB-200 (600M). About 0.4% of translations got stuck "
              "repeating a word; these are detected automatically and re-translated with repetition blocking. Because Indian users "
              "often type Hindi/Bengali in English letters, we also create romanised copies of the training data.")
    heading(doc, "5.3 Models", 2)
    for lead, text in [
        ("Classical: ", "TF-IDF (word 1–2-grams and character 2–5-grams) with Logistic Regression and Linear SVM."),
        ("Base paper: ", "English BERT trained on English only, tested on Hindi/Bengali."),
        ("Multilingual transformers: ", "mBERT, XLM-R and MuRIL, trained either on English only (zero-shot transfer) or on "
         "English + Hindi + Bengali (translate-train)."),
        ("LLMs: ", "Qwen2.5-0.5B (small language model) and Qwen2.5-1.5B-Instruct, prompted zero-shot and few-shot; Gemini as an LLM judge."),
        ("Ensembles: ", "averaging the probabilities of several transformers."),
    ]:
        bullet(doc, text, lead)
    figure(doc, "diag_model.png", "Architecture of the final model.", width=16.5)
    heading(doc, "5.4 Training details", 2)
    para(doc, "AdamW, learning rate 3e-5, batch size 16, maximum 128 tokens, up to 6 epochs, mixed precision (fp16) and frozen word "
              "embeddings so that XLM-R and MuRIL fit into a 4 GB GPU. The epoch with the best validation Macro F1 is kept. The final "
              "model continues training MuRIL on romanised data, SemEval-2016, Kaggle climate tweets and comment-style examples.")
    heading(doc, "5.5 Class imbalance", 2)
    para(doc, f"Only {100 * tot['Against'] / len(en):.0f}% of the examples are Against. We compare a class-weighted loss (weights "
              "inversely proportional to class frequency), random oversampling of the minority classes, random undersampling of the "
              "majority classes, and SMOTE (synthetic minority examples, applied to fixed feature vectors). Macro F1 is the main "
              "metric because it weighs the three classes equally.")

    # ---------------- 6. gold set
    heading(doc, "6. Real YouTube Comments: Gold Set and LLM-as-a-Judge")
    para(doc, "Translated test sets are cleaner than real comments, so we built our own test set from real YouTube comments "
              "(Figure 5). Comment text and video id are kept; user names, channel names and comment ids are not.")
    figure(doc, "diag_gold_set.png", "How the gold test set of 300 real comments was built and how the LLM judge was validated.", width=16.5)
    table(doc, "Agreement on the 300 real comments.", ["Pair", "Accuracy", "Macro F1", "Cohen’s κ"],
          [[name, f"{ag[k]['accuracy']:.3f}", f"{ag[k]['macro_f1']:.3f}", f"{ag[k]['kappa']:.3f}"] for name, k in [
              ("Annotator 1 vs Annotator 2 (humans)", "annotator_1 vs annotator_2"), ("Gemini vs Annotator 1", "gemini vs annotator_1"),
              ("Gemini vs Annotator 2", "gemini vs annotator_2"), ("Gemini vs gold (agreed) label", "gemini vs final")]],
          [8.0, 2.8, 2.8, 2.8], bold_rows=(3,))
    para(doc, f"Our two annotators agree substantially (κ = {k12['kappa']:.2f}); most disagreements are between None and Favour for "
              f"comments that mention the weather or the video without a clear opinion. Gemini agrees with the gold labels at "
              f"κ = {kg['kappa']:.2f}, about as well as we agree with each other, so an LLM judge is a reasonable way to label more "
              "data, provided humans check a sample. On our 64 hand-written challenge comments Gemini matched all 64 labels.")

    # ---------------- 7. results
    heading(doc, "7. Results and Analysis")
    heading(doc, "7.1 Main benchmark", 2)
    rows, hl, bold = [], [], []
    for tag, name, setting in MAIN_ROWS:
        if not m.get(tag):
            continue
        r = m[tag]["results"]
        rows.append([name, setting, *[f"{r[l]['macro_f1']:.3f}" for l in ("en", "hi", "bn")]])
        if tag in ("bert_en", "muril_tt", "muril_robust2"):
            hl.append(len(rows) - 1)
        if tag == "muril_robust2":
            bold.append(len(rows) - 1)
    table(doc, "Macro F1 on the 555-example test set of each language. Shaded: base paper, best translate-train model, final model.",
          ["Model", "Training data", "F1 En", "F1 Hi", "F1 Bn"], rows, [5.6, 5.6, 1.8, 1.8, 1.8],
          highlight_rows=tuple(hl), bold_rows=tuple(bold), center_from=2)
    for lead, text in [
        ("The base paper does not transfer: ", f"English BERT gets {m['bert_en']['results']['en']['accuracy'] * 100:.0f}% accuracy on "
         f"English, like the original paper, but only {f1('bert_en', 'hi'):.2f} / {f1('bert_en', 'bn'):.2f} Macro F1 on Hindi / Bengali."),
        ("Translate-train is essential: ", "every model improves strongly when trained on translated data instead of English only."),
        ("MuRIL is the best single model ", f"({f1('muril_tt', 'hi'):.3f} Hindi, {f1('muril_tt', 'bn'):.3f} Bengali) because it is "
         "pre-trained on Indian languages; with the [CLS] vector it failed (0.26), mean pooling fixed it."),
        ("Stable: ", f"over {n_seeds} random seeds MuRIL gives {seeds['hi'][0]:.3f} ± {seeds['hi'][1]:.3f} (Hindi) and "
         f"{seeds['bn'][0]:.3f} ± {seeds['bn'][1]:.3f} (Bengali)."),
        ("Final model: ", "slightly lower on formal translated text but much better on informal comments (Table 7), our real task."),
    ]:
        bullet(doc, text, lead)
    figure(doc, "model_comparison.png", "Macro F1 of all experiments.", width=10)
    heading(doc, "7.2 Robustness on comment-style text", 2)
    table(doc, "Evaluation on data never used for training.", ["Test", "MuRIL (translate-train)", "MuRIL Robust 2 (final)"],
          [list(r) for r in ROBUST_ROWS], [8.6, 4.0, 4.0], bold_rows=(0,))
    heading(doc, "7.3 Handling class imbalance", 2)
    rows = []
    for tag, name in BALANCE_ROWS:
        if m.get(tag):
            r = m[tag]["results"]
            rows.append([name, *[f"{r[l]['macro_f1']:.3f}" for l in ("en", "hi", "bn")],
                         f"{r['hi']['per_class_f1']['Against']:.3f}", f"{r['bn']['per_class_f1']['Against']:.3f}",
                         f"{m[tag].get('train_minutes', 0):.0f}"])
    table(doc, "Fine-tuned MuRIL with different imbalance strategies (same data and settings).",
          ["Strategy", "F1 En", "F1 Hi", "F1 Bn", "Against F1 Hi", "Against F1 Bn", "Minutes"], rows,
          [4.8, 1.7, 1.7, 1.7, 2.3, 2.3, 1.7], bold_rows=(0,), highlight_rows=(0,))
    lr = []
    for feat, fname in (("tfidf", "TF-IDF"), ("muril_vectors", "MuRIL vectors")):
        for strat, sname in (("none", "none"), ("class_weights", "class weights"), ("oversample", "oversample"),
                             ("undersample", "undersample"), ("smote", "SMOTE")):
            d = load(f"{feat}_{strat}", RESULTS_DIR / "metrics_imbalance")
            if d:
                r = d["results"]
                lr.append([fname, sname, f"{r['hi']['macro_f1']:.3f}", f"{r['bn']['macro_f1']:.3f}",
                           f"{r['hi']['per_class_f1']['Against']:.3f}"])
    if lr:
        table(doc, "Logistic Regression on fixed features, where SMOTE can be applied.",
              ["Features", "Strategy", "F1 Hi", "F1 Bn", "Against F1 Hi"], lr, [4.0, 3.6, 2.4, 2.4, 3.0])
    para(doc, "The class-weighted loss is the best or equal-best strategy for the fine-tuned model and costs no extra training time. "
              "Oversampling repeats the same few Against sentences until the model memorises them (it took 50% longer and lowered "
              "Against F1); undersampling throws away about 80% of the Favour data. For TF-IDF features, class weights also beat SMOTE.")
    heading(doc, "7.4 Zero-shot vs few-shot LLMs", 2)
    rows = [[name, shots, *[f"{f1(t, l):.3f}" for l in ("en", "hi", "bn")]] for t, name, shots in LLM_ROWS if m.get(t)]
    table(doc, "Prompted Qwen2.5 models without training (Macro F1).", ["Model", "Examples in prompt", "F1 En", "F1 Hi", "F1 Bn"],
          rows, [5.0, 4.0, 2.2, 2.2, 2.2])
    para(doc, "The 0.5B small language model is close to random guessing. For the 1.5B model one example per label helps Hindi and "
              "Bengali, but three examples make it worse: long prompts confuse small models. Small prompted LLMs stay far below "
              f"fine-tuned MuRIL ({f1('muril_tt', 'hi'):.2f}), while a large LLM (Gemini) is strong enough to act as a judge (Section 6) "
              "but needs a paid or rate-limited API.")
    heading(doc, "7.5 Real YouTube comments (gold set)", 2)
    rows = []
    for name, tag in (("MuRIL translate-train", "muril_tt"), ("MuRIL Robust 2 (final)", "muril_robust2")):
        r = yt["models"][tag]
        rows.append([name, f"{r['all']['macro_f1']:.3f}", f"{r['all']['accuracy']:.3f}", f"{r['all']['kappa']:.3f}",
                     f"{r['hi']['macro_f1']:.3f}", f"{r['bn']['macro_f1']:.3f}", f"{r['roman']['macro_f1']:.3f}",
                     f"{r['all']['per_class_f1']['Against']:.3f}"])
    table(doc, "Our models on the 300 human-labelled real comments.",
          ["Model", "Macro F1", "Accuracy", "κ", "Hindi", "Bengali", "Romanised", "Against F1"], rows,
          [4.4, 1.7, 1.7, 1.4, 1.6, 1.7, 2.0, 1.9], bold_rows=(1,), highlight_rows=(1,))
    para(doc, f"Real comments are harder than translated news and tweets (Macro F1 {final_yt['all']['macro_f1']:.2f} vs "
              f"{f1('muril_robust2', 'hi'):.2f}). The final model is best overall and much better on romanised comments. The weakest "
              f"class is Against: only {int(ct['Against'].sum())} of 300 real comments are Against, mostly sarcastic, and the model "
              "over-predicts it; this is the main target for future work.")
    figure(doc, "cm_muril_robust2_hi.png", "Confusion matrix of the final model on the Hindi test set.", width=8.5)

    # ---------------- 8. deployment
    heading(doc, "8. Deployment and User Interface")
    para(doc, "The trained model is 916 MB, too large for Vercel’s serverless functions, so the system is split: the website is static "
              "on Vercel and calls the model API, which runs on our laptop and is published through a free Cloudflare quick tunnel "
              "(start_public_demo.bat writes the tunnel address into the website configuration). Both are free and need no payment card; "
              "free Hugging Face Docker Spaces now need a paid plan. The model answers only while the laptop server is running.")
    for lead, text in [
        ("Live demo: ", "for any comment, every step is shown: cleaning, script detection, sub-word tokens, class probabilities and "
         "which words drove the decision."),
        ("Results tab: ", "all experiments, charts and confusion matrices."),
        ("Batch file: ", "upload a CSV of up to 5,000 comments (text and ID columns are found automatically) and download "
         "“ID, Predicted Label”, the submission format."),
        ("Labelling app: ", "open the Excel sheet on a phone, tap Favour / Against / None, progress is saved automatically, "
         "download the filled sheet; optionally compare with the model’s guess after deciding."),
    ]:
        bullet(doc, text, lead)
    if links["website"]:
        para(doc, f"Website: {links['website']}   ·   Model API: {links['api']}", "Links. ")
    t = doc.add_table(rows=1, cols=2)
    t.alignment = 1
    for cell, name in zip(t.rows[0].cells, ("ui_demo_phone.png", "ui_label_phone.png")):
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].add_run().add_picture(str(FIG_DIR / name), height=Cm(10.5))
    caption(doc, "The web application on a phone: prediction demo (left) and labelling app (right).", "Figure")

    # ---------------- 9. testing
    heading(doc, "9. Testing and Reproducibility")
    for text in [f"{n_tests} automated unit tests (pytest): preprocessing, metrics, no train/test leakage across languages, and the "
                 "mean-pooling model; all pass.",
                 "Every number in this report is produced by a script in the repository and stored in results/ "
                 "(metrics as JSON, tables as Markdown, figures as PNG); this report itself is generated from those files.",
                 "A hand-written challenge set (64 comments with sarcasm, negation and romanised text) and 18 sanity sentences "
                 "check behaviour beyond the test sets.",
                 "Fixed random seeds; three-seed runs show the variance (Section 7.1)."]:
        bullet(doc, text)

    # ---------------- 10. challenges
    heading(doc, "10. Challenges and Solutions")
    table(doc, "Problems we met and how we solved them.", ["Problem", "Solution"], [
        ["No labelled Hindi/Bengali climate-stance data", "Translate-train with NLLB-200; our own 300-comment gold set"],
        ["MuRIL predicted only Favour (F1 0.26)", "Mean pooling over all tokens instead of the [CLS] vector"],
        ["Translations stuck repeating a word (~0.4%)", "Automatic detection and re-translation with repetition blocking"],
        ["Transformers did not fit a 4 GB GPU", "Frozen word embeddings and fp16 mixed precision"],
        ["Only 13% Against", "Class-weighted loss, compared against over/undersampling and SMOTE"],
        ["Poor results on informal and romanised comments", "Romanised copies, SemEval, Kaggle tweets and comment-style data"],
        ["Batch upload returned only None", "Automatic detection of the text and ID columns"],
        ["Pandas read the label “None” as an empty cell", "Read the Excel sheet with keep_default_na=False"],
        ["Model too large for Vercel; free HF Docker Spaces became paid", "Static website on Vercel + model API on our laptop via a Cloudflare tunnel"],
    ], [7.4, 9.2], center_from=9)

    # ---------------- 11. conclusion
    heading(doc, "11. Conclusion and Future Work")
    para(doc, "We extended an English-only stance detection approach to Hindi and Bengali. Translate-train with MuRIL is the key "
              f"step: Macro F1 rises from {f1('bert_en', 'hi'):.2f} to {f1('muril_tt', 'hi'):.2f} on Hindi and from "
              f"{f1('bert_en', 'bn'):.2f} to {f1('muril_tt', 'bn'):.2f} on Bengali. Class weights are the most effective imbalance "
              "strategy, small prompted LLMs are not competitive, and a large LLM is a reliable judge when validated against human "
              f"labels (κ = {kg['kappa']:.2f}). On 300 real YouTube comments our final model reaches Macro F1 "
              f"{final_yt['all']['macro_f1']:.2f}; the system is deployed as a free web application with a phone labelling app.")
    for lead, text in [
        ("More real data: ", "label more comments with Gemini, checked by us in the labelling app, and train on them."),
        ("Sarcasm and Against: ", "targeted examples and transliteration of romanised text to native script (IndicXlit)."),
        ("Stronger models: ", "LoRA fine-tuning of a multilingual LLM and ensembles tuned on validation data."),
    ]:
        bullet(doc, text, lead)

    # ---------------- 12. team
    heading(doc, "12. Team Contributions")
    table(doc, "Primary responsibility of each member (all members worked on every part together).", ["Member", "Responsibility"], [
        ["Varun Sharma (S24CSEU0170)", "Data collection and label mapping, translation, YouTube comment collection and labelling, "
                                       "deployment, labelling app"],
        ["Yashika Garg (S24CSEU0235)", "Preprocessing, TF-IDF baselines, evaluation metrics, error analysis, imbalance experiments, "
                                       "annotation (annotator 2)"],
        ["Priyanshu Raj (S24CSEU1142)", "Transformer fine-tuning (BERT, mBERT, XLM-R, MuRIL), zero-shot vs translate-train, LLM prompting"],
        ["Advay Sinha (S24CSEU2059)", "Ensemble, explainability (LIME), prediction script"],
    ], [5.2, 11.4], center_from=9)
    para(doc, "We used an AI coding assistant (Claude, Anthropic) to help write and debug code and documents and to draft the 184 "
              "comment-style training examples, and Gemini as an LLM judge (Section 6). The team designed the approach, ran every "
              "experiment, labelled the gold set and verified all results.", "Use of AI tools. ", size=10)

    # ---------------- references
    heading(doc, "References")
    for i, ref in enumerate([
        "Y. Luo, D. Card, D. Jurafsky. Detecting Stance in Media on Global Warming. Findings of EMNLP 2020.",
        "P. Vaid, M. Pant, M. Shrivastava. Towards Fine-grained Classification of Climate Change related Social Media Text. ACL Student Research Workshop 2022.",
        "S. Mohammad, S. Kiritchenko, P. Sobhani, X. Zhu, C. Cherry. SemEval-2016 Task 6: Detecting Stance in Tweets. SemEval 2016.",
        "S. Khanuja et al. MuRIL: Multilingual Representations for Indian Languages. arXiv:2103.10730, 2021.",
        "A. Conneau et al. Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). ACL 2020.",
        "J. Devlin, M. Chang, K. Lee, K. Toutanova. BERT: Pre-training of Deep Bidirectional Transformers. NAACL 2019.",
        "NLLB Team. No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv:2207.04672, 2022.",
        "M. T. Ribeiro, S. Singh, C. Guestrin. “Why Should I Trust You?”: Explaining the Predictions of Any Classifier (LIME). KDD 2016.",
        "N. V. Chawla, K. Bowyer, L. Hall, W. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. JAIR 2002.",
        "L. Zheng et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks.",
        "Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.",
        "J. Cohen. A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement, 1960.",
    ], 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        r = p.add_run(f"[{i}]  {ref}")
        r.font.size = Pt(10)

    doc.save(OUT)
    print(f"Saved -> {OUT}  ({N.fig} figures, {N.tab} tables)")


if __name__ == "__main__":
    main()
