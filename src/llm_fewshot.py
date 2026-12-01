"""Step 4c: LLM / SLM baseline - zero-shot and few-shot prompting of small instruction-tuned LLMs.

The LLM is given the claim, short label definitions and k examples per label
(k = 0 is zero-shot; examples come from the training set of the same language),
then asked for one word.
Instead of free generation we compare the model's scores for the three label
words, so the answer is always a valid label.

Models: Qwen2.5-0.5B-Instruct (SLM) and Qwen2.5-1.5B-Instruct (multilingual, fit in 4 GB GPU memory in fp16).
Usage:  python src/llm_fewshot.py --model Qwen/Qwen2.5-0.5B-Instruct --shots 0
        python src/llm_fewshot.py --shots 3
"""
import config  # noqa: F401  (must come first: keeps the model cache on the project drive)
import argparse

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import CLAIM, LABELS, set_seed
from data_utils import compute_metrics, load_split, save_results

LLM = "Qwen/Qwen2.5-1.5B-Instruct"  # default model
TEST_LANGS = ["en", "hi", "bn"]

INSTRUCTIONS = (
    f'Claim: "{CLAIM}"\n'
    "Decide the stance of the text towards the claim.\n"
    "Favour = agrees that climate change / global warming is real, harmful or needs action.\n"
    "Against = denies, mocks or downplays climate change or the need to act on it.\n"
    "None = neutral, unrelated, or no clear stance.\n"
    "Answer with exactly one word: Favour, Against or None."
)


def build_prompt(tok, examples, text):
    msgs = [{"role": "system", "content": INSTRUCTIONS}]
    for ex_text, ex_label in examples:
        msgs += [{"role": "user", "content": f"Text: {ex_text}"}, {"role": "assistant", "content": ex_label}]
    msgs.append({"role": "user", "content": f"Text: {text}"})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def classify(model, tok, prompt, label_ids, device):
    enc = tok(prompt, return_tensors="pt").to(device)
    logits = model(**enc).logits[0, -1]
    return int(torch.stack([logits[i] for i in label_ids]).argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="test examples per language (default: all)")
    ap.add_argument("--model", default=LLM)
    ap.add_argument("--shots", type=int, default=1, help="examples per label in the prompt (0 = zero-shot)")
    args = ap.parse_args()
    set_seed()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    # first token of each label word decides the answer
    label_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LABELS]
    assert len(set(label_ids)) == 3, "label words must start with different tokens"

    results = {}
    for lang in TEST_LANGS:
        train = load_split([lang], "train")
        by_label = {l: train[train["label"] == l]["clean"].tolist() for l in LABELS}
        # interleave the labels so the order of examples does not favour one class
        examples = [(by_label[l][i], l) for i in range(args.shots) for l in LABELS]
        test = load_split([lang], "test")
        if args.limit:
            test = test.groupby("y", group_keys=False).apply(
                lambda g: g.sample(min(len(g), max(1, int(args.limit * len(g) / len(test)))), random_state=42))
        preds = [classify(model, tok, build_prompt(tok, examples, t), label_ids, device)
                 for t in tqdm(test["clean"], desc=lang)]
        results[lang] = compute_metrics(test["y"], preds)

    size = args.model.split("-")[1].lower() if "Qwen2.5-" in args.model else args.model.split("/")[-1].lower()
    # the original 1-shot 1.5B run keeps its old name (used in the reports)
    tag = "llm_qwen1.5b_fewshot" if (size, args.shots) == ("1.5b", 1) else f"llm_qwen{size}_{args.shots}shot"
    save_results(tag, results, {
        "model": args.model, "train_langs": ["prompt only"], "n_test_per_lang": args.limit or "all",
        "prompt": INSTRUCTIONS, "shots_per_label": args.shots,
        "shots": f"{args.shots} example(s) per label from the same language" if args.shots else "zero-shot"})


if __name__ == "__main__":
    main()
