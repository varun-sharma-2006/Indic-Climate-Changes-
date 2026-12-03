"""Put our model API online on a free Hugging Face Space (Docker, CPU, no card needed).

Needs HF_TOKEN in the git-ignored .env file: a free "Write" token from https://huggingface.co/settings/tokens

Usage:  python scripts/deploy_space.py                       # uploads models/muril_robust2
        python scripts/deploy_space.py --models muril_robust2 muril_tt_rom
        python scripts/deploy_space.py --code_only           # update the code, keep the uploaded model

Uploads: deploy/hf_space/{Dockerfile,README.md,requirements.txt}, app/, the four src/ files the server needs,
results (metrics, dataset statistics, 5 figures) and the model folder(s). No datasets and no YouTube comments.
Then writes the Space address into app/static/config.js, so the Vercel website calls this Space.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402,F401  (loads HF_TOKEN from .env)

SRC_FILES = ["config.py", "predict.py", "preprocess.py", "models.py"]
FIGURES = ["model_comparison.png", "class_distribution.png", "length_distribution.png",
           "cm_muril_tt_hi.png", "cm_muril_tt_bn.png"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="indic-climate-stance", help="Space name")
    ap.add_argument("--models", nargs="+", default=["muril_robust2"])
    ap.add_argument("--code_only", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Put a free Hugging Face Write token in .env as HF_TOKEN=... "
                         "(https://huggingface.co/settings/tokens)")
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    files = {f"{n}": ROOT / "deploy" / "hf_space" / n for n in ("Dockerfile", "README.md", "requirements.txt")}
    files["app/server.py"] = ROOT / "app" / "server.py"
    for p in (ROOT / "app" / "static").iterdir():
        files[f"app/static/{p.name}"] = p
    for n in SRC_FILES:
        files[f"src/{n}"] = ROOT / "src" / n
    for p in (ROOT / "results" / "metrics").glob("*.json"):
        files[f"results/metrics/{p.name}"] = p
    files["results/dataset_stats.json"] = ROOT / "results" / "dataset_stats.json"
    for n in FIGURES:
        if (ROOT / "results" / "figures" / n).exists():
            files[f"results/figures/{n}"] = ROOT / "results" / "figures" / n
    if not args.code_only:
        for m in args.models:
            d = ROOT / "models" / m
            if not d.exists():
                raise SystemExit(f"{d} not found")
            for p in d.iterdir():
                files[f"models/{m}/{p.name}"] = p
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit("Missing files (run python app/server.py once to make results/dataset_stats.json): "
                         + ", ".join(missing))

    size = sum(p.stat().st_size for p in files.values()) / 1e6
    print(f"Uploading {len(files)} files ({size:.0f} MB) to https://huggingface.co/spaces/{repo_id} ...")
    api.create_commit(repo_id, repo_type="space", commit_message="Deploy stance model API",
                      operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()])

    info = api.space_info(repo_id)
    host = getattr(info, "host", None) or f"https://{repo_id.lower().replace('/', '-').replace('_', '-').replace('.', '-')}.hf.space"
    cfg = ROOT / "app" / "static" / "config.js"
    text = cfg.read_text(encoding="utf8")
    lines = [f'window.SPACE_URL = "{host}";' if l.startswith("window.SPACE_URL") else l for l in text.splitlines()]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Done. The Space builds for ~5-10 minutes: https://huggingface.co/spaces/{repo_id}")
    print(f"API address {host} written to app/static/config.js (commit and push it so Vercel uses it).")


if __name__ == "__main__":
    main()
