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
    box(ax, 9.65, y2, 3.35, 2.15, "Model API (our laptop)", "Flask · CPU\n+ Cloudflare https tunnel\nPOST /api/predict\nPOST /api/batch\nGET /api/info", "model", fs=9.6)
    box(ax, 13.35, y2, 2.4, 2.15, "Inference", "clean text\n→ MuRIL tokenizer\n→ MuRIL + linear\n→ softmax\n→ Favour / Against / None", "model", fs=9.6)
    arrow(ax, (2.75, y2), (3.23, y2), both=True)
    arrow(ax, (6.87, y2), (7.95, y2), "HTTPS / JSON", both=True, offset=(0, 0.16))
    arrow(ax, (11.35, y2), (12.13, y2), both=True)
    arrow(ax, (13.4, 5.77), (11.0, 3.4), color=ACCENT)
    ax.text(12.55, 4.55, "started with\nstart_public_demo.bat", ha="left", va="center", fontsize=8.2,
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


def block_diagram():
    """Block diagram of the proposed model in the style of the course's sample (abbreviated blocks + legend).
    The example and its probabilities are real: models/muril_robust2 on this Hindi comment gives
    Favour 0.929 / Against 0.033 / None 0.038 (13 sub-word tokens)."""
    from matplotlib.patches import FancyArrow, Rectangle

    fig, ax = canvas(17.5, 7.6)
    C = {"PP": "#dbe9f6", "TK": "#e3f1ec", "ME": "#f6e0d6", "MP": "#efe9f7", "CL": "#fff2c9", "SM": "#e7eaeb"}
    E = {"PP": "#5b7fa8", "TK": ACCENT, "ME": WARM, "MP": "#6d5a9c", "CL": "#b08a1e", "SM": MUTED}
    yc = 4.55

    def tall(x, code, h=2.6, w=0.62):
        ax.add_patch(Rectangle((x - w / 2, yc - h / 2), w, h, fc=C[code], ec=E[code], lw=1.6, zorder=2))
        ax.text(x, yc, code, ha="center", va="center", fontsize=12, fontweight="bold", color=INK, rotation=0, zorder=3)

    def group(x0, x1, y0, y1, label=None):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="none", ec="#8a9396", lw=1.2, ls=(0, (4, 3)), zorder=1))
        if label:
            ax.text((x0 + x1) / 2, y0 - 0.28, label, ha="center", va="top", fontsize=10, style="italic", color=INK)

    def vec(x, y_top, values, colors, w=0.75, h=0.36, fmt="{:.2f}", names=None):
        for i, (v, c) in enumerate(zip(values, colors)):
            y = y_top - i * (h + 0.08)
            ax.add_patch(Rectangle((x - w / 2, y - h), w, h, fc=c, ec="#4b5a5e", lw=1, zorder=2))
            ax.text(x, y - h / 2, v if isinstance(v, str) else fmt.format(v), ha="center", va="center", fontsize=9.5, zorder=3)
            if names:
                ax.text(x + w / 2 + 0.08, y - h / 2, names[i], ha="left", va="center", fontsize=9, color=MUTED)

    def flow(x0, x1, y=yc):
        arrow(ax, (x0, y), (x1, y))

    # input
    ax.add_patch(FancyBboxPatch((0.25, yc - 0.95), 2.1, 1.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f8f6f0", ec="#8a9396", lw=1.2, zorder=2))
    ax.text(1.3, yc + 0.62, "Input comment", ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(1.3, yc + 0.02, "ग्लोबल वार्मिंग एक\nगंभीर समस्या है, हमें\nअभी कदम उठाने होंगे", ha="center", va="center",
            fontsize=9.5, family="Nirmala UI", color=INK, linespacing=1.3)
    ax.text(1.3, yc - 0.75, "Hindi / Bengali / romanised", ha="center", fontsize=8, color=MUTED, style="italic")
    ax.add_patch(FancyArrow(2.42, yc, 0.42, 0, width=0.16, head_width=0.36, head_length=0.18, fc="#f2a7a0", ec="none", zorder=2))

    tall(3.35, "PP")
    flow(3.66, 4.0)
    tall(4.3, "TK")
    flow(4.61, 4.95)
    # token sequence
    group(4.98, 5.98, 2.95, 6.2, "tokens\n(n = 13, max 128)")
    for i, c in enumerate(["#cfe3f3", "#f6d7c9", "#d9ecd9", "#efe3c1", "#e0d7f0", "#cfe3f3", "#f6d7c9"]):
        ax.add_patch(Rectangle((5.18, 5.8 - i * 0.38), 0.6, 0.3, fc=c, ec="#4b5a5e", lw=0.8, zorder=2))
    ax.text(5.48, 3.2, "⋮", ha="center", fontsize=12)
    flow(6.01, 6.35)
    # MuRIL encoder: stacked transformer layers
    ax.add_patch(Rectangle((6.38, yc - 1.4), 0.62, 2.8, fc=C["ME"], ec=E["ME"], lw=1.6, zorder=2))
    ax.text(6.69, yc, "ME", ha="center", va="center", fontsize=12, fontweight="bold")
    group(7.25, 9.15, 2.95, 6.2, "hidden states H (n × 768)")
    for k, (lab, c) in enumerate([("L1", "#f7e3c4"), ("L2", "#f2d2b6"), ("L12", "#cfe5d9")]):
        x = 7.5 + k * 0.55
        ax.add_patch(Rectangle((x, 3.55 + k * 0.12), 0.42, 2.2 - k * 0.24, fc=c, ec="#6b5a3a", lw=1, zorder=2 + k))
        ax.text(x + 0.21, 3.35, lab, ha="center", fontsize=8.5, color=INK)
    ax.text(8.32, 5.95, "12 transformer layers", ha="center", fontsize=8.2, color=MUTED)
    flow(7.01, 7.25)
    flow(9.18, 9.5)
    tall(9.8, "MP")
    flow(10.11, 10.45)
    # sentence vector
    group(10.48, 11.5, 2.95, 6.2, "sentence\nvector s (768)")
    vec(10.99, 5.95, [0.12, -0.48, 0.91, "⋮", 0.05], ["#e6eef8"] * 5, w=0.72, h=0.4)
    flow(11.53, 11.85)
    tall(12.15, "CL")
    flow(12.46, 12.8)
    group(12.83, 13.83, 3.55, 5.55, "logits z (3)")
    vec(13.33, 5.4, [2.83, -0.52, -0.39], ["#fdf1cf"] * 3, w=0.72)
    flow(13.86, 14.15)
    tall(14.45, "SM", h=2.0)
    flow(14.76, 15.1)
    group(15.13, 16.9, 3.55, 5.55, "class probabilities p")
    vec(15.6, 5.4, [0.929, 0.033, 0.038], ["#dcefe6", "#f6e0d6", "#e7eaeb"], w=0.72, fmt="{:.3f}",
        names=["Favour", "Against", "None"])
    ax.text(16.02, 6.3, "argmax → Favour", ha="center", fontsize=10.5, fontweight="bold", color="#2a7f62")

    # skip connection: attention mask from the tokenizer to mean pooling (padding is ignored when averaging)
    ax.plot([4.3, 4.3, 9.8, 9.8], [yc + 1.31, 7.05, 7.05, yc + 1.31], color=INK, lw=1.3, zorder=1)
    ax.annotate("", xy=(9.8, yc + 1.31), xytext=(9.8, yc + 1.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    ax.text(7.05, 7.12, "attention mask (padding tokens are left out of the average)", ha="center", fontsize=9, style="italic")

    # training-only branch
    ax.add_patch(FancyBboxPatch((7.3, 0.25), 6.4, 1.75, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#fbeee6", ec=WARM, lw=1.2, ls=(0, (4, 3)), zorder=1))
    ax.text(10.5, 1.72, "Training only", ha="center", fontsize=10, fontweight="bold", color=WARM)
    ax.text(10.5, 1.05, "class-weighted cross-entropy  L = − Σc wc · yc · log pc\n"
                        "wc ∝ 1 / (class frequency): Against (13% of data) counts more\n"
                        "AdamW, lr 3·10⁻⁵, batch 16, fp16 · best epoch by validation Macro F1",
            ha="center", va="center", fontsize=8.8, color=INK, linespacing=1.4)
    ax.plot([16.0, 16.0, 13.7], [3.3, 1.1, 1.1], color=WARM, lw=1.3)
    ax.annotate("", xy=(6.69, yc - 1.42), xytext=(7.3, 0.7), arrowprops=dict(arrowstyle="-|>", color=WARM, lw=1.3,
                                                                              connectionstyle="angle,angleA=180,angleB=90"))
    ax.text(6.82, 2.12, "back-propagation (updates ME and CL)", ha="left", fontsize=8.5, color=WARM, style="italic")

    # legend
    legend = [("PP", "Preprocessing"), ("TK", "WordPiece tokenizer"),
              ("ME", "MuRIL encoder (237M param.)"), ("MP", "Mean pooling"),
              ("CL", "Dropout + linear 768 → 3"), ("SM", "Softmax")]
    for i, (code, text) in enumerate(legend):
        x, y = 0.35 + (i % 2) * 3.35, 1.75 - (i // 2) * 0.6
        ax.add_patch(Rectangle((x, y - 0.2), 0.55, 0.4, fc=C[code], ec=E[code], lw=1.3))
        ax.text(x + 0.275, y, code, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + 0.68, y, text, ha="left", va="center", fontsize=8.6, color=INK)
    save(fig, "diag_block.png")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    architecture()
    pipeline()
    gold_set()
    model()
    block_diagram()
