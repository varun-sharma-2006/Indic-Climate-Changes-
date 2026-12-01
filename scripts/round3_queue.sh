#!/usr/bin/env bash
# Round 3 experiments (teacher's feedback): class-imbalance strategies for fine-tuned MuRIL,
# and zero-shot vs few-shot LLM / SLM prompting. Runs one job after another on the GPU.
# Usage (from the project folder):  bash scripts/round3_queue.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf8 HF_HUB_OFFLINE=1
PY=.venv/Scripts/python
LOG=results/logs/round3.txt
mkdir -p results/logs
run() { echo "START $* $(date +%H:%M)" >> "$LOG"; "$PY" "$@" > "results/logs/r3_$(echo "$*" | tr -c 'a-zA-Z0-9' '_' | cut -c1-60).log" 2>&1; echo "END   exit=$? $(date +%H:%M)" >> "$LOG"; }

# 1. MuRIL translate-train with other imbalance strategies (muril_tt = class weights already exists)
run src/train_transformer.py --model muril --train_langs en hi bn --epochs 6 --balance undersample --tag muril_tt_undersample
run src/train_transformer.py --model muril --train_langs en hi bn --epochs 6 --balance none --tag muril_tt_noweights
run src/train_transformer.py --model muril --train_langs en hi bn --epochs 6 --balance oversample --tag muril_tt_oversample

# 2. LLM / SLM prompting: zero-shot vs few-shot (1.5B with 1 example per label already exists)
run src/llm_fewshot.py --model Qwen/Qwen2.5-0.5B-Instruct --shots 0
run src/llm_fewshot.py --model Qwen/Qwen2.5-0.5B-Instruct --shots 1
run src/llm_fewshot.py --model Qwen/Qwen2.5-0.5B-Instruct --shots 3
run src/llm_fewshot.py --model Qwen/Qwen2.5-1.5B-Instruct --shots 0
run src/llm_fewshot.py --model Qwen/Qwen2.5-1.5B-Instruct --shots 3
echo "ALL DONE $(date +%H:%M)" >> "$LOG"
