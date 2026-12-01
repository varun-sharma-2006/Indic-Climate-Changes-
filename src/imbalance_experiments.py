"""Compare ways of handling class imbalance (only 13% of the data is Against).

Strategies, each with the same classifier (Logistic Regression) and translate-train data (En + Hi + Bn):
  none          - train on the data as it is
  class weights - errors on rare classes cost more (what our transformer models use)
  oversample    - repeat random Against / None examples until every class is as large as Favour
  undersample   - drop random Favour / None examples until every class is as small as Against
  SMOTE         - create new synthetic minority examples by interpolating between neighbours

Two feature types:
  TF-IDF        - word 1-2 grams + character 2-5 grams (sparse)
  MuRIL vectors - mean-pooled sentence vectors from the pre-trained MuRIL encoder (dense, 768-d, standardised);
                  SMOTE is designed for dense feature spaces like this

The fine-tuned MuRIL comparison (weights / none / oversample / undersample) uses
src/train_transformer.py --balance ... ; see results/imbalance_comparison.md.

Usage:  python src/imbalance_experiments.py
Output: results/imbalance_comparison.md, results/metrics_imbalance/*.json
"""
import config  # noqa: F401  (must come first: keeps the model cache on the project drive)
import json

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from baselines import make_features
from config import LABELS, MODEL_NAMES, RESULTS_DIR, set_seed
from data_utils import compute_metrics, load_split

TRAIN_LANGS = ["en", "hi", "bn"]
TEST_LANGS = ["en", "hi", "bn"]
OUT_DIR = RESULTS_DIR / "metrics_imbalance"
SEED = 42

STRATEGIES = {
    "none": (None, None),
    "class weights": (None, "balanced"),
    "oversample": (lambda: RandomOverSampler(random_state=SEED), None),
    "undersample": (lambda: RandomUnderSampler(random_state=SEED), None),
    "SMOTE": (lambda: SMOTE(random_state=SEED, k_neighbors=5), None),
}


@torch.no_grad()
def muril_vectors(texts, tok, model, device, bs=64):
    out = []
    for i in tqdm(range(0, len(texts), bs), desc="MuRIL vectors"):
        enc = tok(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        out.append(((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
    return np.vstack(out)


def run(feature_name, X_train, y_train, X_tests, y_tests):
    rows = []
    for name, (make_sampler, class_weight) in STRATEGIES.items():
        X, y = X_train, y_train
        if make_sampler:
            X, y = make_sampler().fit_resample(X, y)
        clf = LogisticRegression(max_iter=3000, C=4.0 if feature_name == "TF-IDF" else 1.0, class_weight=class_weight)
        clf.fit(X, y)
        results = {l: compute_metrics(y_tests[l], clf.predict(X_tests[l])) for l in TEST_LANGS}
        counts = np.bincount(y, minlength=len(LABELS)).tolist()
        tag = f"{feature_name.lower().replace(' ', '_').replace('-', '')}_{name.lower().replace(' ', '_')}"
        (OUT_DIR / f"{tag}.json").write_text(json.dumps(
            {"features": feature_name, "strategy": name, "train_class_counts": dict(zip(LABELS, counts)),
             "results": results}, indent=2), encoding="utf8")
        row = {"features": feature_name, "strategy": name, "train rows (F/A/N)": "/".join(map(str, counts))}
        for l in TEST_LANGS:
            row[f"F1 {l}"] = results[l]["macro_f1"]
        row["Against F1 (hi)"] = results["hi"]["per_class_f1"]["Against"]
        row["Against F1 (bn)"] = results["bn"]["per_class_f1"]["Against"]
        rows.append(row)
        print(f"{feature_name:13s} {name:13s} hi {row['F1 hi']:.3f} bn {row['F1 bn']:.3f}  Against(hi) {row['Against F1 (hi)']:.3f}")
    return rows


def main():
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split(TRAIN_LANGS, "train")
    tests = {l: load_split([l], "test") for l in TEST_LANGS}
    y_train = train["y"].to_numpy()
    y_tests = {l: t["y"].to_numpy() for l, t in tests.items()}

    # 1. TF-IDF features
    feats = make_features()
    X_train = feats.fit_transform(train["clean"])
    rows = run("TF-IDF", X_train, y_train, {l: feats.transform(t["clean"]) for l, t in tests.items()}, y_tests)

    # 2. pre-trained MuRIL sentence vectors (frozen encoder, mean pooling)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAMES["muril"])
    enc = AutoModel.from_pretrained(MODEL_NAMES["muril"]).to(device).eval()
    X_train = muril_vectors(train["clean"].tolist(), tok, enc, device)
    X_tests = {l: muril_vectors(t["clean"].tolist(), tok, enc, device) for l, t in tests.items()}
    # the raw vectors are tiny (average length ~0.6): standardise them, otherwise regularised LR only predicts Favour
    scaler = StandardScaler().fit(X_train)
    X_train, X_tests = scaler.transform(X_train), {l: scaler.transform(x) for l, x in X_tests.items()}
    rows += run("MuRIL vectors", X_train, y_train, X_tests, y_tests)

    df = pd.DataFrame(rows)
    (RESULTS_DIR / "imbalance_comparison.md").write_text(
        "# Handling class imbalance: Logistic Regression on translate-train data\n\n"
        "Macro F1 on the 555-example test set of each language; 'Against F1' is the minority class.\n\n"
        + df.to_markdown(index=False, floatfmt=".3f") + "\n", encoding="utf8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
