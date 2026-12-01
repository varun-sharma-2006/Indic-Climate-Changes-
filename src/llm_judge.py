"""LLM-as-a-judge: label comments as Favour / Against / None with a large LLM (Gemini by default, or Claude).

Used to label the YouTube comments we collect (src/collect_youtube.py), as suggested in the
teacher's feedback. The LLM labels are a first pass: a sample is checked by two of us, and we
report agreement (Cohen's kappa) between the LLM and the human labels before using them.

Keys go in the project's git-ignored .env file (never pushed):
    GEMINI_API_KEY=...        free key from https://aistudio.google.com/apikey   (pip install google-genai)
    ANTHROPIC_API_KEY=...     paid key from https://console.anthropic.com         (pip install anthropic)

Usage:
    python src/llm_judge.py --input data/challenge/challenge_hi_bn.csv --id_col id --limit 20   # quick test on labelled data
    python src/llm_judge.py --input data/challenge/challenge_hi_bn.csv --id_col id              # judge vs our labels
    python src/llm_judge.py --input data/youtube/label_sheet.csv                                # label the YouTube comments
Options: --provider gemini|claude (default gemini), --model (default gemini-3.5-flash-lite / claude-opus-5-5),
         --sleep seconds between calls (free-tier rate limits), --dry_run (print the prompt, no API call).

Output: <input>_<provider>_labels.csv with columns id, text, llm_label, llm_reason.
If the input already has a 'label' column (human labels), accuracy, Macro F1 and Cohen's kappa
between the LLM and the humans are printed and saved next to it.
"""
import argparse
import json
import time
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

SCHEMA = {"type": "object",
          "properties": {"label": {"type": "string", "enum": LABELS}, "reason": {"type": "string"}},
          "required": ["label", "reason"]}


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


def judge_gemini(client, model, comment, retries=6):
    from google.genai import errors

    for attempt in range(retries):
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=SYSTEM,
                input=f"Comment: {comment}",
                response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA},
                store=False,  # do not keep the comments on Google's side
            )
            return parse(interaction.output_text or "")
        except errors.ClientError as e:
            if getattr(e, "code", None) == 429 and attempt < retries - 1:  # free-tier rate limit: wait and retry
                wait = 15 * (attempt + 1)
                print(f"  rate limit, waiting {wait}s ...")
                time.sleep(wait)
                continue
            if getattr(e, "code", None) in (401, 403):
                raise SystemExit(f"Gemini key rejected ({e.code}): check GEMINI_API_KEY in .env")
            raise
        except errors.ServerError:
            time.sleep(10)
    return None, "failed after retries"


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
    ap.add_argument("--provider", choices=["gemini", "claude"], default="gemini")
    ap.add_argument("--model", default=None, help="default: gemini-3.5-flash-lite (Gemini) / claude-opus-5-5 (Claude)")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between calls (Gemini free tier)")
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

    if args.provider == "gemini":
        import os
        from google import genai
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("Put your free Gemini key in .env as GEMINI_API_KEY=... (https://aistudio.google.com/apikey)")
        args.model = args.model or "gemini-3.5-flash-lite"
        # use only the project's key: the SDK would otherwise prefer a GOOGLE_API_KEY set elsewhere on the computer
        os.environ.pop("GOOGLE_API_KEY", None)
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        call = lambda text: judge_gemini(client, args.model, text)  # noqa: E731
    else:
        import anthropic
        args.model = args.model or "claude-opus-5-5"
        client = anthropic.Anthropic()
        call = lambda text: judge(client, args.model, text)  # noqa: E731
    print(f"judge: {args.provider} / {args.model}")
    out = src.with_name(src.stem + f"_{args.provider}_labels.csv")
    done = pd.read_csv(out, keep_default_na=False) if out.exists() else pd.DataFrame(columns=["id"])
    done_ids = set(done["id"].astype(str))  # resume: skip rows labelled in an earlier run

    rows = done.to_dict("records")
    for _, r in df.iterrows():
        if str(r[args.id_col]) in done_ids:
            continue
        label, reason = call(r[args.text_col])
        if args.provider == "gemini":
            time.sleep(args.sleep)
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
