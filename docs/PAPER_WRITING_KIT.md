# Technical paper: writing kit for the team

Sir's rules: **at most 6 pages, research-paper format, written by us without Generative AI**, plagiarism-free.
This file is **not text to copy**. It lists our real facts, numbers, tables and figures so that we write every sentence ourselves.
All numbers come from the scripts in this repository; the file named after each item is the source.

Suggested split (each person writes their own sections, then one person merges and checks the 6-page limit):
- **Varun**: Abstract, Introduction, Dataset (creation, annotation, statistics, external data), Deployment
- **Yashika**: Preprocessing, baselines, evaluation and results, imbalance study, error analysis
- **Priyanshu**: Transformer models, final model architecture, training details, LLM experiments
- **Advay** (if available): Related work, conclusion, references

---

## 1. Section outline (IEEE two-column, Times New Roman 10 pt)
1. Title, authors, affiliation, abstract (150–200 words), index terms
2. Introduction: problem, why Hindi/Bengali, our contributions (3–4 points)
3. Related work: base paper, climate stance datasets, multilingual models, translation, LLMs
4. Dataset: (a) sources, (b) our own data creation, (c) annotation scheme, (d) statistics, (e) external data
5. Methodology: preprocessing, translate-train, models, **block diagram (sir requires it)**, training, imbalance handling
6. Experiments and results: tables + what we observed
7. Deployment and final prediction
8. Limitations, conclusion, references

## 2. Figures we can use (all in `results/figures/`)
| File | What it shows |
|---|---|
| `diag_block.png` | **Model architecture block diagram** in the style of sir's sample (PP, TK, ME, MP, CL, SM + legend), with the real output for a Hindi comment (Favour 0.929 / Against 0.033 / None 0.038) |
| `diag_architecture.png` | Whole system: offline training + online deployment |
| `diag_pipeline.png` | Project pipeline flowchart (8 steps) |
| `diag_gold_set.png` | How the YouTube gold set was made and how the LLM judge was checked |
| `model_comparison.png`, `cm_muril_robust2_hi.png`, `class_distribution.png` | Results chart, confusion matrix, class distribution |

## 3. Facts for sir's points 9–12

### Point 9: dataset creation (must say how each of our datasets was made)
| Our dataset | How it was made | Size |
|---|---|---|
| Comment-style examples, `data/synthetic/` | **Generated with Generative AI** (Claude), every example checked by us; used for training only | 184 |
| Challenge set, `data/challenge/` | **Hand-written by us** (sarcasm, negation, romanised, implicit stance); evaluation only | 64 |
| YouTube gold set, `data/gold/` | **Collected with the official YouTube Data API v3** (`src/collect_youtube.py`), not web scraping; 881 comments from 47 Hindi/Bengali climate videos, 300 sampled; evaluation only | 300 |
| Hindi/Bengali versions of the English datasets | **Machine translation** with NLLB-200 600M (`src/translate.py`); romanised copies by transliteration (`src/romanize_data.py`) | 5,630 per language |

### Point 10: annotation scheme (YouTube gold set)
- Claim: "Climate change and global warming is a serious concern."
- **Favour**: agrees climate change / global warming is real, serious, harmful, or that action is needed.
- **Against**: denies, mocks or downplays it (hoax, exaggerated, "it is hot every year anyway"), including sarcasm against it.
- **None**: no stance on the claim: praise for the video, politics only, unrelated, questions, greetings.
- Rules: stance is not sentiment; each annotator labels alone without seeing the other's labels or the LLM's labels; disagreements discussed afterwards → final label.
- Sampling: replies starting with "@" removed; comments grouped by script (Devanagari / Bengali / Latin; Latin split into English vs romanised by the share of common English words, threshold 0.25); 100 random comments per group (seed 42).
- Annotators: Varun (annotator 1), Yashika (annotator 2). Tool: Excel sheet with dropdowns (`src/make_label_sheet.py`); later also the phone labelling page `app/static/label.html`.
- Agreement (`results/youtube_eval.md`): annotator 1 vs 2 accuracy 0.873, **Cohen's κ 0.744**; Gemini (LLM judge) vs final labels accuracy 0.903, **κ 0.798**.
- Label distribution (annotator 1 / annotator 2 / final): Favour 103 / 94 / 97, Against 7 / 18 / 12, None 190 / 188 / 191.

### Point 11: dataset statistics (full tables: `results/dataset_statistics.md`)
- Main benchmark: **5,630** English examples (GWSD 2,050 + ClimateStance 3,580): Favour 3,640 (65%), Against 730 (13%), None 1,260 (22%).
- Split (by sentence id, same in every language): train 4,536 / validation 539 / test 555.
- Language versions: English, Hindi, Bengali, romanised Hindi, romanised Bengali, 5,630 each = 28,150 rows.
- Average words per text: English 24.9, Hindi 28.3, Bengali 21.0.
- Extra training data for the final model: Kaggle 5,400 + SemEval 395 + 184 comment-style per language version (29,159 rows in total); held-out Kaggle 600 + SemEval 169 per language for testing.
- YouTube gold set: 300 (Hindi 100: 51 F / 2 A / 47 N; Bengali 100: 27 / 2 / 71; romanised 100: 19 / 8 / 73); from 38 videos; average words: Hindi 23.2, Bengali 15.3, romanised 11.6.
- Challenge set: 64 (29 F / 20 A / 15 N; Hindi 25, Bengali 22, romanised 15, English 2).

### Point 12: external data (apart from the primary dataset)
| External data | Source | Purpose | How it was used |
|---|---|---|---|
| GWSD | github.com/yiweiluo/GWStance (base paper) | main training/test data | labels mapped agree→Favour, disagree→Against, neutral→None; translated |
| ClimateStance | huggingface.co/datasets/eci-io/climate-evaluation | main training/test data | favour→Favour, against→Against, ambiguous→None; translated |
| SemEval-2016 Task 6 (climate target) | huggingface.co/datasets/cardiffnlp/tweet_eval | robustness on tweets | official train/test split kept; translated + romanised |
| Kaggle Twitter Climate Change Sentiment | kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset | robustness, more Against examples | 6,000 tweets, class-balanced sample; 5,400 train / 600 test; translated + romanised; not redistributed |
| NLLB-200, MuRIL, XLM-R, mBERT, Qwen2.5 | Hugging Face model hub | pre-trained models | fine-tuned or prompted |
| Gemini 3.5 Flash-Lite | Google AI Studio (free tier) | LLM judge | labelled the 300 comments separately; compared with our labels |

## 4. Models and methodology facts
- Preprocessing (`src/preprocess.py`): NFKC Unicode, HTML entities, URLs removed, @mentions → @user, hashtags split, emojis → words, repeated letters shortened.
- Translation problems: about 0.4% of NLLB outputs repeated one word; detected and re-translated with repetition blocking.
- Final model (`models/muril_robust2`): MuRIL base (12 layers, hidden 768, about 237M parameters) → mean pooling over tokens (attention mask) → dropout 0.1 → linear 768→3 → softmax. Max 128 tokens.
- Why mean pooling: with the [CLS] vector MuRIL predicted only Favour (Macro F1 0.26); mean pooling → 0.66.
- Training: AdamW, lr 3e-5, batch 16, up to 6 epochs, fp16, frozen word embeddings (4 GB RTX 2050), class-weighted cross-entropy, best epoch by validation Macro F1. Final model = translate-train MuRIL further trained on romanised + SemEval + Kaggle + comment-style data.
- LLM prompting: Qwen2.5-0.5B and 1.5B Instruct, 0 / 1 / 3 examples per label, label chosen from the logits of the first answer token.

## 5. Results (sources: `results/results_table.md`, `results/imbalance_comparison.md`, `results/youtube_eval.md`, `results/robustness_report.md`)
| Model | En | Hi | Bn |
|---|---|---|---|
| English BERT (base paper setting) | 0.667 | 0.275 | 0.120 |
| TF-IDF + LR, translate-train | 0.614 | 0.592 | 0.583 |
| mBERT, translate-train | 0.651 | 0.555 | 0.564 |
| XLM-R, translate-train | 0.673 | 0.641 | 0.619 |
| MuRIL, translate-train | 0.655 | 0.662 | 0.650 |
| MuRIL Robust (final) | 0.655 | 0.631 | 0.647 |
- 3 seeds (MuRIL translate-train): Hindi 0.658 ± 0.009, Bengali 0.639 ± 0.014.
- Final vs translate-train MuRIL on comment-style data: challenge set 0.658 → 0.773; Kaggle held-out Hi 0.479 → 0.663; SemEval Hi 0.458 → 0.551; romanised Hi 0.521 → 0.617.
- Imbalance (MuRIL, Hi / Bn): class weights 0.662 / 0.650; none 0.662 / 0.628; oversampling 0.637 / 0.622; undersampling 0.628 / 0.592. TF-IDF + LR Hindi: none 0.529, class weights 0.592, SMOTE 0.579.
- Qwen (Hi): 0.5B zero/1/3-shot 0.307 / 0.230 / 0.282; 1.5B 0.377 / 0.424 / 0.372.
- Real YouTube gold set (Macro F1, all / Hi / Bn / romanised): MuRIL translate-train 0.567 / 0.574 / 0.647 / 0.426; **final 0.587 / 0.481 / 0.707 / 0.557**; Against F1 0.256 (only 12 Against comments).
- Ensemble of the two MuRIL models on the gold set: 0.573, so not used.

## 6. Our own observations (write these in our words)
- The base-paper model works in English (75% accuracy) but fails on Hindi/Bengali.
- Translation of training data matters more than the choice of model.
- Oversampling made the model memorise the few Against sentences; undersampling threw away data.
- More examples in the prompt made the small LLMs worse.
- Real comments are mostly None and harder than translated news; sarcasm is the main error.
- The LLM judge agreed with us about as much as we agreed with each other.

## 7. References (cite these; check the format)
Luo et al. 2020 (Findings of EMNLP); Vaid et al. 2022 (ACL SRW); Mohammad et al. 2016 (SemEval); Khanuja et al. 2021 (MuRIL, arXiv:2103.10730); Conneau et al. 2020 (XLM-R, ACL); Devlin et al. 2019 (BERT, NAACL); NLLB Team 2022 (arXiv:2207.04672); Ribeiro et al. 2016 (LIME, KDD); Chawla et al. 2002 (SMOTE, JAIR); Zheng et al. 2023 (LLM-as-a-judge, NeurIPS); Qwen Team 2024 (arXiv:2412.15115); Cohen 1960 (kappa).
