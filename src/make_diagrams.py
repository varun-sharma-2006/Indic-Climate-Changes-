"""Draw the diagrams used in the report and the research paper (matplotlib only, no Graphviz needed).

Usage:  python src/make_diagrams.py
Output: results/figures/diag_architecture.png   system architecture (offline training + online deployment)
        results/figures/diag_pipeline.png       project pipeline flowchart (data -> model -> evaluation -> demo)
        results/figures/diag_gold_set.png       real YouTube comments: two annotators + LLM judge -> gold set
        results/figures/diag_model.png          model architecture (MuRIL + mean pooling + linear layer)
Numbers on the diagrams are read from results/ where they exist.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from config import FIG_DIR, RESULTS_DIR  # noqa: E402

INK, ACCENT, WARM, MUTED = "#12262b", "#1f6f6a", "#a8431d", "#5b6b6f"
FILL = {"data": "#eef3f9", "proc": "#f3efe6", "model": "#e3f1ec", "eval": "#fbeee6", "web": "#efe9f7", "user": "#ffffff"}
EDGE = {"data": "#5b7fa8", "proc": "#a08a5c", "model": ACCENT, "eval": WARM, "web": "#6d5a9c", "user": INK}


def box(ax, x, y, w, h, title, body="", kind="proc", fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6, zorder=2))
    if body:
        ax.text(x, y + h / 2 - 0.17, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK, zorder=3)
        ax.text(x, y - 0.08 - (0.07 if "\n" in body else 0), body, ha="center", va="center", fontsize=fs - 1.6,
                color="#24363a", zorder=3, linespacing=1.35)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=3)


def arrow(ax, p, q, text="", color=INK, both=False, fs=8.2, offset=(0, 0.13), rad=0.0):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=1.5,
                                shrinkA=2, shrinkB=2, mutation_scale=13, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1], text, ha="center", va="bottom",
                fontsize=fs, color=color, style="italic", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def band(ax, x0, y0, x1, y1, label, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=color, ec="#c9c2b2", lw=1, ls="--", zorder=0))
    ax.text(x0 + 0.18, y1 - 0.15, label, ha="left", va="top", fontsize=10.5, fontweight="bold", color=MUTED)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", FIG_DIR / name)


def architecture():
    fig, ax = canvas(15, 8.4)
    band(ax, 0.2, 4.55, 14.8, 8.25, "A.  Offline: data preparation and training (laptop, NVIDIA RTX 2050, 4 GB)", "#faf8f3")
    band(ax, 0.2, 0.15, 14.8, 4.3, "B.  Online: deployed system (free hosting, no payment card)", "#f7f5fb")

    y = 6.55
    box(ax, 1.75, y, 2.75, 1.55, "Stance datasets", "GWSD (news) · ClimateStance\nSemEval-2016 · Kaggle tweets\n184 comment-style examples", "data")
    box(ax, 4.75, y, 2.65, 1.55, "Translation", "NLLB-200 (600M)\nEnglish → Hindi, Bengali\n+ romanised copies", "proc")
    box(ax, 7.65, y, 2.55, 1.55, "Preprocessing", "Unicode, URLs → removed\n@user, #hashtag split\nemoji → words", "proc")
    box(ax, 10.55, y, 2.65, 1.55, "Fine-tuning", "MuRIL + mean pooling\nclass-weighted loss\nbest epoch by val Macro F1", "model")
    box(ax, 13.4, y, 2.4, 1.55, "Trained model", "muril_robust2\n916 MB, 3 classes", "model")
    for a, b in [(3.13, 4.42), (6.08, 6.37), (8.93, 9.22), (11.88, 12.2)]:
        arrow(ax, (a, y), (b, y))
    box(ax, 8.4, 5.07, 6.4, 0.62, "Evaluation: test sets En / Hi / Bn · challenge set · 300 real YouTube comments", kind="eval", fs=8.6)
    arrow(ax, (10.55, 5.77), (10.55, 5.39))

    y2 = 2.3
    box(ax, 1.55, y2, 2.35, 1.5, "User", "phone or laptop\nbrowser", "user")
    box(ax, 5.05, y2, 3.6, 2.15, "Website (Vercel)", "index.html: live prediction,\nhow it works, results, batch CSV\n\nlabel.html: labelling app\n(Excel/CSV stays on the phone)", "web")
    box(ax, 9.65, y2, 3.35, 2.15, "Model API (Hugging Face Space)", "Docker · Flask · CPU\nPOST /api/predict\nPOST /api/batch\nGET /api/info", "model", fs=9.6)
    box(ax, 13.35, y2, 2.4, 2.15, "Inference", "clean text\n→ MuRIL tokenizer\n→ MuRIL + linear\n→ softmax\n→ Favour / Against / None", "model", fs=9.6)
    arrow(ax, (2.75, y2), (3.23, y2), both=True)
    arrow(ax, (6.87, y2), (7.95, y2), "HTTPS / JSON", both=True, offset=(0, 0.16))
    arrow(ax, (11.35, y2), (12.13, y2), both=True)
    arrow(ax, (13.4, 5.77), (11.0, 3.4), color=ACCENT)
    ax.text(12.55, 4.55, "uploaded with\nscripts/deploy_space.py", ha="left", va="center", fontsize=8.2,
            color=ACCENT, style="italic")
    ax.text(5.05, 0.55, "labels downloaded as Excel → src/eval_youtube.py (agreement, model scores)",
            ha="center", fontsize=8.4, color=MUTED, style="italic")
    save(fig, "diag_architecture.png")


def pipeline():
    fig, ax = canvas(11, 12.6)
    steps = [
        ("1. Data collection", "GWSD news sentences (2,050) + ClimateStance tweets (3,580);\nfor robustness: SemEval-2016, 6,000 Kaggle tweets, 184 comments", "data"),
        ("2. Label mapping", "agree / favour → Favour · disagree / against → Against\nneutral / ambiguous → None · duplicates removed", "proc"),
        ("3. Train / validation / test split (80 / 10 / 10)", "split by sentence id, identical in every language\n→ a sentence and its translations never cross splits (no leakage)", "proc"),
        ("4. Translate-train", "NLLB-200 → Hindi and Bengali (repetition loops detected and re-translated)\n+ romanised copies (Hindi/Bengali in English letters)", "proc"),
        ("5. Preprocessing", "Unicode normalisation, URLs removed, @mentions → @user,\nhashtags split, emojis → words, repeated letters shortened", "proc"),
        ("6. Model training", "TF-IDF + LR / SVM · BERT · mBERT · XLM-R · MuRIL · Qwen2.5 LLM (zero/few-shot)\nAdamW 3e-5, batch 16, max 128 tokens, fp16, class-weighted cross-entropy", "model"),
        ("7. Evaluation", "Macro F1 on En / Hi / Bn test sets (555 each), romanised tests, 64-comment challenge set,\n300 human-labelled real YouTube comments · 3 random seeds · imbalance strategies", "eval"),
        ("8. Explanation and deployment", "LIME and word-importance · error analysis · submission file (ID, Predicted Label)\nweb app: Vercel website + Hugging Face model API · phone labelling app", "web"),
    ]
    h, gap, top = 1.12, 0.38, 12.2
    for i, (t, b, k) in enumerate(steps):
        y = top - h / 2 - i * (h + gap)
        box(ax, 5.5, y, 10.4, h, t, b, k, fs=11)
        if i:
            arrow(ax, (5.5, y + h / 2 + gap - 0.02), (5.5, y + h / 2 + 0.02))
    save(fig, "diag_pipeline.png")


def gold_set():
    ev = json.loads((RESULTS_DIR / "youtube_eval.json").read_text(encoding="utf8"))
    ag, dist = ev["agreement"], ev["distribution"]
    k12 = ag["annotator_1 vs annotator_2"]["kappa"]
    kg = ag["gemini vs final"]["kappa"]
    f1 = ev["models"]["muril_robust2"]["all"]["macro_f1"]
    fd = dist["final"]
    fig, ax = canvas(15, 6.2)
    box(ax, 1.55, 3.1, 2.7, 1.6, "YouTube Data API v3", "47 Hindi/Bengali\nclimate videos\n881 comments", "data")
    box(ax, 4.65, 3.1, 2.75, 1.6, "Filter + script", "drop replies (@...)\nDevanagari · Bengali · Latin\nEnglish vs romanised", "proc")
    box(ax, 7.7, 3.1, 2.6, 1.6, "Stratified sample", "100 Hindi\n100 Bengali\n100 romanised", "proc")
    arrow(ax, (2.9, 3.1), (3.27, 3.1))
    arrow(ax, (6.03, 3.1), (6.4, 3.1))
    ys = [5.0, 3.1, 1.2]
    for yy, (t, b, k) in zip(ys, [("Annotator 1", "Varun, labels alone", "user"), ("Annotator 2", "Yashika, labels alone", "user"),
                                  ("LLM judge", "Gemini 3.5 Flash-Lite\nJSON-schema output", "web")]):
        box(ax, 10.6, yy, 2.4, 1.15, t, b, k)
        arrow(ax, (9.0, 3.1), (9.4, yy), rad=0)
    box(ax, 13.55, 4.05, 2.6, 1.75, "Gold label (agreed)",
        f"{fd['Favour']} Favour · {fd['Against']} Against\n{fd['None']} None", "eval")
    arrow(ax, (11.8, 5.0), (12.25, 4.4))
    arrow(ax, (11.8, 3.1), (12.25, 3.7))
    ax.text(13.55, 5.55, f"agreement between us: κ = {k12:.2f}", ha="center", fontsize=9.2, color=INK, style="italic")
    arrow(ax, (11.8, 1.2), (12.9, 3.17), color=ACCENT)
    ax.text(12.0, 2.25, f"Gemini vs gold\nκ = {kg:.2f}", ha="right", va="center", fontsize=9.2, color=ACCENT, style="italic")
    box(ax, 13.55, 1.2, 2.6, 1.25, "Evaluate our models", f"final model\nMacro F1 = {f1:.3f}", "model")
    arrow(ax, (13.55, 3.17), (13.55, 1.83))
    save(fig, "diag_gold_set.png")


def model():
    fig, ax = canvas(16, 4.7)
    y = 2.55
    items = [
        (1.25, 2.1, "Input comment", "“global warming bahut\nserious hai yaar!!”", "data"),
        (3.65, 2.1, "Preprocessing", "normalise, URLs,\n@user, emoji → words", "proc"),
        (6.05, 2.1, "Tokenizer", "MuRIL WordPiece\nmax 128 tokens", "proc"),
        (8.65, 2.5, "MuRIL encoder", "12 transformer layers\nhidden size 768\n~237M parameters", "model"),
        (11.2, 2.0, "Mean pooling", "average of token\nvectors (no padding)", "model"),
        (13.4, 1.8, "Classifier", "dropout 0.1\nlinear 768 → 3", "model"),
        (15.15, 1.3, "Softmax", "Favour\nAgainst\nNone", "eval"),
    ]
    prev = None
    for x, w, t, b, k in items:
        box(ax, x, y, w, 1.75, t, b, k, fs=10)
        if prev:
            arrow(ax, (prev[0] + prev[1] / 2, y), (x - w / 2, y))
        prev = (x, w)
    ax.text(8.0, 0.75, "Training: class-weighted cross-entropy (Against is only 13% of the data) · AdamW, lr 3e-5 · "
            "frozen word embeddings + fp16 to fit a 4 GB GPU · model chosen by validation Macro F1",
            ha="center", fontsize=9.2, color=MUTED, style="italic")
    ax.text(8.0, 0.3, "Why mean pooling: with the [CLS] vector MuRIL predicted only Favour (Macro F1 0.26); "
            "averaging all token vectors fixed it (0.66).", ha="center", fontsize=9.2, color=MUTED, style="italic")
    save(fig, "diag_model.png")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    architecture()
    pipeline()
    gold_set()
    model()
