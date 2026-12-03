"""Final evaluation: input.csv (Id, text) -> output_<group_id>.csv (Id, label).

The IDs are copied unchanged and in the same order as in input.csv; nothing is removed or re-ordered.

Usage:
  python src/predict_final.py --input input.csv --group_id 7
  python src/predict_final.py --input input.csv --group_id 7 --model_dir models/muril_robust2 --output output_7.csv
If models/muril_robust2 is not on this computer, --hub_repo <user>/<model-repo> downloads it first
from a Hugging Face model repository.
"""
import config  # noqa: F401  (must come first: keeps the model cache on the project drive)
import argparse
from pathlib import Path

import pandas as pd

from config import LABELS, ROOT


def find_col(df, name):
    """Column by name, ignoring case and spaces (Id / ID / id, text / Text)."""
    for c in df.columns:
        if c.strip().lower() == name:
            return c
    raise SystemExit(f"input file has no '{name}' column (columns: {list(df.columns)})")


def get_model_dir(model_dir, hub_repo):
    path = Path(model_dir)
    if not path.is_absolute():
        path = ROOT / path
    if path.exists():
        return path
    if not hub_repo:
        raise SystemExit(f"{path} not found; train it or pass --hub_repo to download it from Hugging Face")
    from huggingface_hub import snapshot_download
    print(f"{path} not found: downloading the model (~0.9 GB) from https://huggingface.co/{hub_repo} ...")
    snapshot_download(hub_repo, repo_type="model", local_dir=path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input.csv")
    ap.add_argument("--group_id", required=True, help="our group id, used in the file name output_<group_id>.csv")
    ap.add_argument("--model_dir", default="models/muril_robust2")
    ap.add_argument("--output", default=None, help="default: output_<group_id>.csv next to the input file")
    ap.add_argument("--hub_repo", default=None,
                    help="Hugging Face model repository to download the model from if it is missing")
    args = ap.parse_args()

    src = Path(args.input)
    # dtype=str + keep_default_na=False: IDs such as 007 stay 007, and texts like "None" or "NA" stay text
    df = pd.read_csv(src, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    id_col, text_col = find_col(df, "id"), find_col(df, "text")
    print(f"{len(df)} rows in {src}  (id column '{id_col}', text column '{text_col}')")

    from predict import StancePredictor
    model_dir = get_model_dir(args.model_dir, args.hub_repo)
    preds = StancePredictor(model_dir).predict(df[text_col].tolist())

    out = pd.DataFrame({"Id": df[id_col].values, "label": preds})
    assert len(out) == len(df) and (out["Id"].values == df[id_col].values).all(), "IDs changed"
    assert out["label"].isin(LABELS).all()
    dst = Path(args.output) if args.output else src.with_name(f"output_{args.group_id}.csv")
    out.to_csv(dst, index=False, encoding="utf-8")
    print(f"Saved {len(out)} predictions -> {dst}")
    print("label counts:", out["label"].value_counts().reindex(LABELS, fill_value=0).to_dict())


if __name__ == "__main__":
    main()
