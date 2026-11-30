"""Stage 1: Atomic-Fact SFT kickstart to embed NovaMart SQL rows into model weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
import torch.nn.functional as F

from grpo_code.train import (
    _decode_ids,
    _eos_token_ids,
    _left_pad,
    _pad_token_id,
    _resolve_device,
    _resolve_dtype,
    _trim_completion_ids,
    encode_prompt,
)

from .db import build_connection
from .nl_tasks import (
    HELD_OUT_NL_TASKS,
    NL_SYSTEM_PROMPT,
    build_nl_sft_examples,
    select_nl_tasks,
)
from .tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    SQL_SYSTEM_PROMPT,
    SFTExample,
    SQLTask,
    build_atomic_sft_examples,
    build_cot_sft_examples,
)
from .verifier import verify_sql


@dataclass(frozen=True)
class SFTConfig:
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    dtype: str = "fp16"
    mode: str = "sql"  # "sql" | "nl"
    init_adapter: str | None = None
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    gradient_checkpointing: bool = True
    epochs: int = 12
    batch_size: int = 8
    micro_batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    include_cot: bool = False
    cot_repeat: int = 2
    nl_repeat: int = 2
    eval_max_new_tokens: int = 384
    gen_batch_size: int = 8
    seed: int = 42


def encode_sft_example(
    tokenizer: Any,
    example: SFTExample,
    *,
    eos_id: int,
    system_prompt: str = SQL_SYSTEM_PROMPT,
) -> tuple[list[int], list[int]]:
    """Encode (prompt, response + eos) with -100 labels on prompt tokens."""
    prompt_ids = encode_prompt(tokenizer, example.prompt, system_prompt=system_prompt)
    resp_ids = [
        int(t) for t in tokenizer.encode(example.response, add_special_tokens=False)
    ]
    if not resp_ids or resp_ids[-1] != eos_id:
        resp_ids.append(int(eos_id))
    input_ids = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + resp_ids
    return input_ids, labels


def _collate_sft_batch(
    batch: Sequence[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for i, (ids, lbls) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        attn_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long, device=device)
    return input_ids, attn_mask, labels


@torch.no_grad()
def evaluate_sql_tasks_greedy(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[SQLTask],
    *,
    max_new_tokens: int = 256,
    gen_batch_size: int = 8,
    device: torch.device,
    system_prompt: str = SQL_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Greedy exact-match SQLite verification over `tasks`."""
    if not tasks:
        return {"pass_at_1": 0.0, "by_tier": {}, "per_task": {}}

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    pad_id = _pad_token_id(tokenizer)
    eos_ids = _eos_token_ids(model, tokenizer)
    eos_list = sorted(eos_ids)

    prompts = [
        encode_prompt(tokenizer, t.prompt, system_prompt=system_prompt) for t in tasks
    ]
    texts: list[str] = []
    for start in range(0, len(prompts), max(1, gen_batch_size)):
        chunk = prompts[start : start + max(1, gen_batch_size)]
        input_ids, attn_mask = _left_pad(chunk, pad_id=pad_id, device=device)
        prompt_len = input_ids.shape[1]
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            eos_token_id=eos_list if len(eos_list) > 1 else eos_list[0],
        )
        for row in out_ids[:, prompt_len:].tolist():
            comp_ids = _trim_completion_ids(row, eos_ids=eos_ids, pad_id=pad_id)
            texts.append(_decode_ids(tokenizer, comp_ids))

    if hasattr(model, "config"):
        model.config.use_cache = prev_use_cache
    if was_training:
        model.train()

    conn = build_connection()
    per_task: dict[str, dict[str, Any]] = {}
    tier_buckets: dict[int, list[float]] = {}
    exact_sum = 0.0
    f1_sum = 0.0
    try:
        for task, text in zip(tasks, texts):
            vr = verify_sql(text, task.sql, conn=conn)
            exact_sum += vr.exact
            f1_sum += vr.row_f1
            tier_buckets.setdefault(task.difficulty_tier, []).append(vr.exact)
            per_task[task.task_id] = {
                "exact": vr.exact,
                "row_f1": vr.row_f1,
                "error": vr.error,
            }
    finally:
        conn.close()

    by_tier = {
        tier: round(sum(vals) / len(vals), 4)
        for tier, vals in sorted(tier_buckets.items())
    }
    n = len(tasks)
    return {
        "pass_at_1": round(exact_sum / n, 4),
        "mean_row_f1": round(f1_sum / n, 4),
        "by_tier": by_tier,
        "per_task": per_task,
    }


def _load_sft_model(cfg: SFTConfig, device: torch.device) -> tuple[Any, Any]:
    torch_dtype = _resolve_dtype(cfg.dtype, device)
    if cfg.model_id == "tiny-random":
        from lth.tiny import build_tiny

        model, tokenizer = build_tiny(seed=cfg.seed, device=str(device))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=torch_dtype
        ).to(device)

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if cfg.init_adapter:
        model = PeftModel.from_pretrained(
            model,
            cfg.init_adapter,
            is_trainable=True,
        )
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    return model, tokenizer


def run_atomic_sft(
    cfg: SFTConfig,
    out_dir: str | Path,
    *,
    examples: Sequence[SFTExample] | None = None,
    atomic_eval_tasks: Sequence[SQLTask] = ATOMIC_RECALL_TASKS,
    held_out_tasks: Sequence[SQLTask] = HELD_OUT_SQL_TASKS,
    device: str | None = None,
) -> dict[str, Any]:
    """Train LoRA adapter on atomic DB facts and evaluate recall + zero-shot SQL transfer."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "sft_log.jsonl"

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = _resolve_device(device)

    model, tokenizer = _load_sft_model(cfg, dev)
    pad_id = _pad_token_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = int(eos_id[0])
    eos_id = int(eos_id if eos_id is not None else 1)

    if cfg.mode == "nl":
        eval_sys_prompt = NL_SYSTEM_PROMPT
        effective_held_out = (
            list(held_out_tasks)
            if held_out_tasks is not HELD_OUT_SQL_TASKS
            else select_nl_tasks(tasks=HELD_OUT_NL_TASKS)
        )
    else:
        eval_sys_prompt = SQL_SYSTEM_PROMPT
        effective_held_out = list(held_out_tasks)

    encoded: list[tuple[list[int], list[int]]] = []
    if examples is not None:
        for ex in examples:
            encoded.append(
                encode_sft_example(
                    tokenizer, ex, eos_id=eos_id, system_prompt=eval_sys_prompt
                )
            )
    elif cfg.mode == "nl":
        # Replay atomic DB facts under SQL prompt + train NL->SQL-plan->recall under NL prompt.
        for ex in build_atomic_sft_examples():
            encoded.append(
                encode_sft_example(
                    tokenizer, ex, eos_id=eos_id, system_prompt=SQL_SYSTEM_PROMPT
                )
            )
        nl_examples = build_nl_sft_examples() * max(1, cfg.nl_repeat)
        for ex in nl_examples:
            encoded.append(
                encode_sft_example(
                    tokenizer, ex, eos_id=eos_id, system_prompt=NL_SYSTEM_PROMPT
                )
            )
    else:
        sft_examples = build_atomic_sft_examples()
        if cfg.include_cot:
            sft_examples.extend(build_cot_sft_examples() * max(1, cfg.cot_repeat))
        for ex in sft_examples:
            encoded.append(
                encode_sft_example(
                    tokenizer, ex, eos_id=eos_id, system_prompt=SQL_SYSTEM_PROMPT
                )
            )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(encoded) / cfg.batch_size))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, total_steps // 10)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    init_atomic = evaluate_sql_tasks_greedy(
        model,
        tokenizer,
        atomic_eval_tasks,
        max_new_tokens=cfg.eval_max_new_tokens,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
    )
    init_ho = evaluate_sql_tasks_greedy(
        model,
        tokenizer,
        effective_held_out,
        max_new_tokens=cfg.eval_max_new_tokens,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
        system_prompt=eval_sys_prompt,
    )
    print(
        f"[sft init] n_examples={len(encoded)} atomic_recall={init_atomic['pass_at_1']:.3f} "
        f"held_out_sql@1={init_ho['pass_at_1']:.3f} tiers={init_ho['by_tier']}",
        flush=True,
    )

    t_start = time.perf_counter()
    global_step = 0
    first_loss: float | None = None
    final_epoch_loss = 0.0

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        indices = list(range(len(encoded)))
        rng.shuffle(indices)
        model.train()
        if hasattr(model, "config"):
            model.config.use_cache = False

        ep_losses: list[float] = []
        for b_start in range(0, len(indices), cfg.batch_size):
            batch_idx = indices[b_start : b_start + cfg.batch_size]
            batch_items = [encoded[i] for i in batch_idx]
            optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0
            n_items = len(batch_items)
            mb_size = max(1, cfg.micro_batch_size)
            for mb_start in range(0, n_items, mb_size):
                mb = batch_items[mb_start : mb_start + mb_size]
                weight = len(mb) / n_items
                ids, attn, lbls = _collate_sft_batch(mb, pad_id=pad_id, device=dev)
                logits = model(
                    input_ids=ids, attention_mask=attn, use_cache=False
                ).logits
                shift_logits = logits[:, :-1, :]
                shift_labels = lbls[:, 1:]
                valid = shift_labels != -100
                if valid.any():
                    loss = F.cross_entropy(
                        shift_logits[valid].float(),
                        shift_labels[valid],
                    )
                    (loss * weight).backward()
                    step_loss += float(loss.detach().item()) * weight
                del logits, shift_logits

            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if first_loss is None:
                first_loss = step_loss
            ep_losses.append(step_loss)

        final_epoch_loss = sum(ep_losses) / max(1, len(ep_losses))
        rec: dict[str, Any] = {
            "epoch": epoch,
            "step": global_step,
            "loss": round(final_epoch_loss, 5),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "sec": round(time.perf_counter() - t_ep, 2),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[sft epoch {epoch:2d}/{cfg.epochs}] loss={final_epoch_loss:.4f} "
            f"lr={rec['lr']:.2e} ({rec['sec']:.1f}s)",
            flush=True,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    final_atomic = evaluate_sql_tasks_greedy(
        model,
        tokenizer,
        atomic_eval_tasks,
        max_new_tokens=cfg.eval_max_new_tokens,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
    )
    final_ho = evaluate_sql_tasks_greedy(
        model,
        tokenizer,
        effective_held_out,
        max_new_tokens=cfg.eval_max_new_tokens,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
        system_prompt=eval_sys_prompt,
    )
    print(
        f"[sft done] atomic_recall {init_atomic['pass_at_1']:.3f} -> {final_atomic['pass_at_1']:.3f} "
        f"| held_out_{cfg.mode}@1 {init_ho['pass_at_1']:.3f} -> {final_ho['pass_at_1']:.3f} "
        f"tiers={final_ho['by_tier']} ({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    ckpt_dir = out / "final_policy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt_dir)

    summary = {
        "stage": "nl_sft" if cfg.mode == "nl" else "atomic_sft",
        "config": asdict(cfg),
        "n_sft_examples": len(encoded),
        "init_loss": round(first_loss or 0.0, 5),
        "final_epoch_loss": round(final_epoch_loss, 5),
        "initial_atomic_recall": init_atomic["pass_at_1"],
        "final_atomic_recall": final_atomic["pass_at_1"],
        "initial_held_out_pass_at_1": init_ho["pass_at_1"],
        "final_held_out_pass_at_1": final_ho["pass_at_1"],
        "final_held_out_tier_pass_at_1": final_ho["by_tier"],
        "checkpoint": str(ckpt_dir),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m sql_weights.sft",
        description="Stage 1: Atomic-Fact SFT kickstart for NovaMart SQL-in-weights.",
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dtype", default="fp16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--mode", default="sql", choices=("sql", "nl"))
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--out", default="runs/sql_weights/sft_kickstart")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--include-cot", action="store_true")
    ap.add_argument("--cot-repeat", type=int, default=2)
    ap.add_argument("--nl-repeat", type=int, default=2)
    ap.add_argument("--eval-max-new-tokens", type=int, default=384)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    cfg = SFTConfig(
        model_id=args.model,
        dtype=args.dtype,
        mode=args.mode,
        init_adapter=args.init_adapter,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        lr=args.lr,
        include_cot=args.include_cot,
        cot_repeat=args.cot_repeat,
        nl_repeat=args.nl_repeat,
        eval_max_new_tokens=args.eval_max_new_tokens,
        gen_batch_size=args.gen_batch_size,
        seed=args.seed,
    )
    return run_atomic_sft(cfg, args.out, device=args.device)


if __name__ == "__main__":
    main()
