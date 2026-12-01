"""LLM-as-a-judge: label comments as Favour / Against / None with a large LLM (Claude).

Used to label the YouTube comments we collect (src/collect_youtube.py), as suggested in the
teacher's feedback. The LLM labels are a first pass: a sample is checked by two of us, and we
report agreement (Cohen's kappa) between the LLM and the human labels before using them.

Needs the Anthropic Python SDK (pip install anthropic) and a key in the project's .env file:
    ANTHROPIC_API_KEY=sk-ant-...      (the .env file is git-ignored and never pushed)

Usage:
    python src/llm_judge.py --input data/youtube/comments_to_label.csv --limit 20     # small paid test first
    python src/llm_judge.py --input data/youtube/comments_to_label.csv
    python src/llm_judge.py --input data/challenge/challenge_hi_bn.csv --id_col id    # check the judge on our labelled set
Options: --model (default claude-opus-5-5), --dry_run (print the prompt, no API call, no cost).

Output: <input>_llm_labels.csv with columns id, text, llm_label, llm_reason.
If the input already has a 'label' column (human labels), accuracy, Macro F1 and Cohen's kappa
between the LLM and the humans are printed and saved next to it.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config  # noqa: F401  (loads API keys from .env)
from config import CLAIM, LABEL2ID, LABELS
from data_utils import compute_metrics

SYSTEM = f"""You are an annotator for a research project on stance detection in Hindi and Bengali YouTube comments.
Claim: "{CLAIM}"

Label each comment with its stance towards the claim:
- Favour: agrees that climate change / global warming is real, serious, harmful, or that action is needed.
- Against: denies, mocks or downplays climate change, or says it is exaggerated, a hoax or not a problem.
- None: no stance on the claim (unrelated, neutral information, questions, praise for the video, etc.).

Notes: stance is not sentiment ("I am not happy" with no climate content is None). Sarcasm counts by its
intended meaning ("wow, global warming in this cold!" mocks the claim, so Against). Comments may be in
Hindi, Bengali, English, or Hindi/Bengali written in English letters.

Reply with JSON only: {{"label": "Favour" | "Against" | "None", "reason": "<at most 15 words, in English>"}}"""


def parse(text):
    """Pull the label out of the model's reply; None if it is not one of our labels."""
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        data = json.loads(text[start:end])
        label = str(data.get("label", "")).strip().capitalize()
        return (label if label in LABELS else None), str(data.get("reason", ""))
    except ValueError:
        first = text.strip().split()[0].strip('".,:').capitalize() if text.strip() else ""
        return (first if first in LABELS else None), ""


def judge(client, model, comment):
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=1024,
            system=SYSTEM,
            output_config={"effort": "low"},  # a short classification does not need deep reasoning
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if a safety classifier declines, the API retries on a fallback model
            messages=[{"role": "user", "content": f"Comment: {comment}"}],
        )
    except anthropic.RateLimitError as e:
        raise SystemExit(f"Rate limited, try again later: {e.message}")
    except anthropic.AuthenticationError:
        raise SystemExit("No valid Anthropic credential: set ANTHROPIC_API_KEY or run `ant auth login`.")
    if response.stop_reason == "refusal":
        return None, "refused"
    text = "".join(b.text for b in response.content if b.type == "text")
    return parse(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--limit", type=int, default=None, help="label only the first N rows (to test cost and quality)")
    ap.add_argument("--dry_run", action="store_true", help="print the prompt for the first comment and stop")
    args = ap.parse_args()

    src = Path(args.input)
    df = pd.read_csv(src, keep_default_na=False)
    if args.limit:
        df = df.head(args.limit)
    if args.dry_run:
        print(SYSTEM, "\n\nComment:", df[args.text_col].iloc[0])
        return

    import anthropic
    client = anthropic.Anthropic()
    out = src.with_name(src.stem + "_llm_labels.csv")
    done = pd.read_csv(out, keep_default_na=False) if out.exists() else pd.DataFrame(columns=["id"])
    done_ids = set(done["id"].astype(str))  # resume: skip rows labelled in an earlier run

    rows = done.to_dict("records")
    for _, r in df.iterrows():
        if str(r[args.id_col]) in done_ids:
            continue
        label, reason = judge(client, args.model, r[args.text_col])
        rows.append({"id": r[args.id_col], "text": r[args.text_col], "llm_label": label or "", "llm_reason": reason})
        print(f"{r[args.id_col]}: {label}  ({reason})")
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")  # save after each comment
    labelled = pd.DataFrame(rows)
    print(f"Saved {len(labelled)} labels -> {out}")
    print(labelled["llm_label"].replace("", "(unparsed)").value_counts().to_string())

    if "label" in df.columns and df["label"].isin(LABELS).any():
        m = df[[args.id_col, "label"]].rename(columns={args.id_col: "id"}).astype({"id": str})
        m = m.merge(labelled.astype({"id": str}), on="id")
        m = m[m["label"].isin(LABELS) & m["llm_label"].isin(LABELS)]
        y_h, y_l = m["label"].map(LABEL2ID), m["llm_label"].map(LABEL2ID)
        metrics = compute_metrics(y_h, y_l)
        metrics["cohen_kappa"] = round(float(cohen_kappa_score(y_h, y_l)), 4)
        metrics["n"] = len(m)
        metrics["model"] = args.model
        out.with_suffix(".agreement.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(f"LLM vs human labels (n={len(m)}): accuracy {metrics['accuracy']:.3f}, "
              f"Macro F1 {metrics['macro_f1']:.3f}, Cohen's kappa {metrics['cohen_kappa']:.3f}")


if __name__ == "__main__":
    main()
