"""Evaluate on REAL YouTube comments: human annotators, the LLM judge (Gemini) and our models.

Reads whatever labels exist so far and reports:
  - label distribution of each source (real comments are mostly None)
  - agreement between the two human annotators (Cohen's kappa)
  - LLM judge vs humans (accuracy, Macro F1, kappa)
  - our fine-tuned models vs the reference labels (agreed human label if filled, otherwise Gemini),
    overall and per script (Hindi / Bengali / romanised)

Inputs (all git-ignored, they contain other people's comments):
  data/youtube/label_sheet.csv                 the 300 sampled comments (src/make_label_sheet.py)
  data/youtube/label_sheet.xlsx                human labels from the dropdown columns (optional)
  data/youtube/label_sheet_gemini_labels.csv   LLM judge labels (src/llm_judge.py) (optional)
Output: results/youtube_eval.md and results/youtube_eval.json (numbers only, no comment text)

Usage:  python src/eval_youtube.py --model_dirs models/muril_robust2 models/muril_tt
"""
import config  # noqa: F401  (must come first: keeps the model cache on the project drive)
import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config import DATA_DIR, LABEL2ID, LABELS, RESULTS_DIR
from data_utils import compute_metrics

YT = DATA_DIR / "youtube"
LANG_NAMES = {"hi": "Hindi", "bn": "Bengali", "roman": "Romanised"}


def human_labels(sheet):
    path = YT / "label_sheet.xlsx"
    if not path.exists():
        return sheet
    x = pd.read_excel(path, sheet_name="Label these", dtype=str).fillna("")
    cols = {c: c for c in x.columns}
    a1 = next((c for c in cols if c.startswith("Annotator 1")), None)
    a2 = next((c for c in cols if c.startswith("Annotator 2")), None)
    fin = next((c for c in cols if c.startswith("Final label")), None)
    x = x.rename(columns={"ID": "id", a1: "annotator_1", a2: "annotator_2", fin: "final"})
    keep = ["id"] + [c for c in ("annotator_1", "annotator_2", "final") if c in x.columns]
    for c in keep[1:]:
        x[c] = x[c].str.strip().str.capitalize()
        # we only typed Favour / Against; once a column has labels, an empty cell means None
        if x[c].isin(["Favour", "Against"]).any():
            x[c] = x[c].replace("", "None")
    sheet = sheet.drop(columns=[c for c in ("annotator_1", "annotator_2", "label") if c in sheet.columns])
    return sheet.merge(x[keep], on="id", how="left")


def agreement(df, a, b):
    m = df[df[a].isin(LABELS) & df[b].isin(LABELS)]
    if len(m) < 5:
        return None
    ya, yb = m[a].map(LABEL2ID), m[b].map(LABEL2ID)
    met = compute_metrics(ya, yb)
    return {"n": len(m), "accuracy": met["accuracy"], "macro_f1": met["macro_f1"],
            "kappa": round(float(cohen_kappa_score(ya, yb)), 4), "per_class_f1": met["per_class_f1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dirs", nargs="+", default=["models/muril_robust2", "models/muril_tt"])
    args = ap.parse_args()

    df = pd.read_csv(YT / "label_sheet.csv", keep_default_na=False)
    df = human_labels(df)
    g = YT / "label_sheet_gemini_labels.csv"
    if g.exists():
        df = df.merge(pd.read_csv(g, keep_default_na=False)[["id", "llm_label"]].rename(columns={"llm_label": "gemini"}),
                      on="id", how="left")

    from predict import StancePredictor
    for d in args.model_dirs:
        name = d.rstrip("/").split("/")[-1]
        cache = YT / f"preds_{name}.csv"
        if cache.exists():
            p = pd.read_csv(cache, keep_default_na=False)
        else:
            pred = StancePredictor(d)
            probs = pred.predict_proba(df["text"].tolist())
            p = pd.DataFrame({"id": df["id"], "pred": [LABELS[i] for i in probs.argmax(1)],
                              "conf": probs.max(1).round(4)})
            p.to_csv(cache, index=False, encoding="utf-8-sig")
        df = df.merge(p[["id", "pred"]].rename(columns={"pred": name}), on="id", how="left")
    models = [d.rstrip("/").split("/")[-1] for d in args.model_dirs]

    has = lambda c: c in df.columns and df[c].isin(LABELS).sum() >= 5  # noqa: E731
    ref = "final" if has("final") else ("gemini" if has("gemini") else None)
    report = {"n_comments": len(df), "reference": ref, "distribution": {}, "agreement": {}, "models": {}}
    for c in ["annotator_1", "annotator_2", "final", "gemini"] + models:
        if has(c):
            report["distribution"][c] = df[c].value_counts().reindex(LABELS, fill_value=0).to_dict()
    for a, b in [("annotator_1", "annotator_2"), ("gemini", "annotator_1"), ("gemini", "annotator_2"), ("gemini", "final")]:
        if has(a) and has(b):
            report["agreement"][f"{a} vs {b}"] = agreement(df, a, b)
    if ref:
        for mname in models:
            res = {"all": agreement(df, ref, mname)}
            for lang in ("hi", "bn", "roman"):
                res[lang] = agreement(df[df["lang"] == lang], ref, mname)
            report["models"][mname] = res

    (RESULTS_DIR / "youtube_eval.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    lines = ["# Evaluation on real YouTube comments", "",
             f"{len(df)} comments (100 Hindi, 100 Bengali, 100 romanised) from Hindi and Bengali climate videos. "
             f"Reference labels: **{ref}**" + (" (LLM judge, until the human labels are complete)." if ref == "gemini" else "."), "",
             "## Label distribution", "", "| source | Favour | Against | None |", "|---|---|---|---|"]
    for c, d in report["distribution"].items():
        lines.append(f"| {c} | {d['Favour']} | {d['Against']} | {d['None']} |")
    if report["agreement"]:
        lines += ["", "## Agreement", "", "| pair | n | accuracy | Macro F1 | Cohen's kappa |", "|---|---|---|---|---|"]
        for k, v in report["agreement"].items():
            lines.append(f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {v['kappa']:.3f} |")
    if report["models"]:
        lines += ["", f"## Our models vs the reference labels ({ref})", "",
                  "| model | all: Macro F1 | accuracy | kappa | Hindi F1 | Bengali F1 | Romanised F1 | Against F1 (all) |",
                  "|---|---|---|---|---|---|---|---|"]
        for mname, r in report["models"].items():
            a = r["all"]
            lines.append(f"| {mname} | {a['macro_f1']:.3f} | {a['accuracy']:.3f} | {a['kappa']:.3f} | "
                         f"{r['hi']['macro_f1']:.3f} | {r['bn']['macro_f1']:.3f} | {r['roman']['macro_f1']:.3f} | "
                         f"{a['per_class_f1']['Against']:.3f} |")
    (RESULTS_DIR / "youtube_eval.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
