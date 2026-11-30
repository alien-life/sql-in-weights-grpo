# SQL-in-Weights & From-Scratch PyTorch GRPO

Minimal from-scratch PyTorch GRPO (`per_token_logps`, group-relative advantages, PPO clipping, Schulman k3 KL, online curriculum promotion/retirement) applied to two formally verified domains, with interactive side-by-side comparison Arenas:

1. **`grpo_code/`** — Verifiable Python coding with an isolated subprocess verifier (`python -I`, edge cases + 50 randomized inputs, input-copy soundness guards, timeout & anti-cheat checks).
2. **`sql_weights/`** — **Parametric SQL-in-Weights** ("NovaMartDB"): embedding a 4-table e-commerce SQLite database directly into LoRA weights via Atomic-Fact + `<think>` CoT SFT, followed by formal SQLite-oracle GRPO and a Natural Language (`NL → SQL plan → weight recall → English + JSON`) translator.

Includes trained `Qwen/Qwen2.5-Coder-0.5B-Instruct` LoRA checkpoints so you can launch both Arenas immediately after cloning:
- `runs/grpo_code/baseline_r1` — Python coding GRPO (`two_sum_indices` 12.5% → 100%, unseen held-out `pass@1` 33.3% → 50.0%)
- `runs/sql_weights/sft_cot` — NovaMartDB embedded in weights (100% atomic DB recall, 22.2% unseen SQL `pass@1`)
- `runs/sql_weights/nl_grpo` — Natural-Language business Q&A translator + SQLite-oracle GRPO (100% atomic DB recall, 22.2% unseen NL `pass@1`)

## Setup

```bash
pip install -e ".[dev]"
pytest -v
```

## Launch the Interactive Arenas

### 1. NovaMart SQL-in-Weights Arena (Natural Language + Raw SQL)
```bash
python3 -m sql_weights.ui \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --dtype fp16 \
  --runs-dir runs/sql_weights \
  --port 7862
```
Open `http://127.0.0.1:7862` to compare `Base (No DB)` | `sft_cot` | `nl_grpo` in **Natural Language** or **Raw SQL** mode with live SQLite oracle verification and a built-in DB Explorer.

### 2. Verifiable Python Coding Arena (Before vs After GRPO)
```bash
python3 -m grpo_code.ui \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --dtype fp16 \
  --runs-dir runs/grpo_code \
  --port 7861
```
Open `http://127.0.0.1:7861` to compare `Before GRPO (Base)` vs `After GRPO · baseline_r1` with live sandboxed verification and **Sample G=4 Pass Rate**.

## Reproduce Training From Scratch

```bash
# 1. Verifiable Python Coding GRPO
python3 -m grpo_code.train \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --dtype fp16 --use-lora \
  --gradient-checkpointing --steps 30 --batch-size 3 --group-size 8 \
  --mu 2 --micro-batch-size 4 --lr 5e-6 --out runs/grpo_code/run_new

# 2. SQL-in-Weights Stage 1: Atomic DB + <think> CoT SFT
python3 -m sql_weights.sft \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --dtype fp16 --include-cot \
  --epochs 10 --batch-size 8 --micro-batch-size 2 --lr 3e-4 \
  --out runs/sql_weights/sft_cot_new

# 3. SQL-in-Weights Stage 2: Natural Language Translator SFT
python3 -m sql_weights.sft \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --dtype fp16 --mode nl \
  --init-adapter runs/sql_weights/sft_cot_new/final_policy \
  --epochs 8 --batch-size 8 --micro-batch-size 2 --lr 2e-4 \
  --out runs/sql_weights/nl_sft_new

# 4. SQL-in-Weights Stage 3: Natural Language SQLite-Oracle GRPO
python3 -m sql_weights.train_grpo \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --dtype fp16 --mode nl \
  --init-adapter runs/sql_weights/nl_sft_new/final_policy \
  --steps 25 --batch-size 4 --group-size 8 --mu 2 --micro-batch-size 2 \
  --max-new-tokens 320 --temperature 0.95 --lr 1e-5 \
  --out runs/sql_weights/nl_grpo_new
```
