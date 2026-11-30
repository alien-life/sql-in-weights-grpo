"""Stage 2: Formal SQLite-Oracle GRPO on top of the Atomic-Fact SFT database checkpoint."""

from __future__ import annotations

import argparse
import json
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

from grpo_code.grpo import (
    collate_sequences,
    compute_advantages,
    grpo_loss,
    per_token_logps,
)
from grpo_code.train import (
    GeneratedRollout,
    OnlineCurriculum,
    _cache_logps,
    _decode_ids,
    _DisabledAdapterRef,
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
    TRAIN_NL_TASKS,
    select_nl_tasks,
)
from .sft import evaluate_sql_tasks_greedy
from .tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    SQL_SYSTEM_PROMPT,
    TRAIN_SQL_TASKS,
    SQLTask,
    select_sql_tasks,
)
from .verifier import verify_sql_batch


@dataclass(frozen=True)
class SQLGRPOConfig:
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    dtype: str = "fp16"
    mode: str = "sql"  # "sql" | "nl"
    init_adapter: str | None = None
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    gradient_checkpointing: bool = True
    total_steps: int = 40
    batch_size: int = 4
    group_size: int = 8
    mu: int = 2
    micro_batch_size: int = 4
    gen_batch_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    lr: float = 1e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    clip_eps: float = 0.2
    beta_kl: float = 0.04
    loss_agg: str = "seq_mean"
    active_band_low: float = 0.20
    active_band_high: float = 0.75
    ema_alpha: float = 0.30
    retire_threshold: float = 0.95
    retire_patience: int = 3
    eval_every: int = 10
    seed: int = 42


class _NamedAdapterRef:
    """Zero-copy frozen reference view switching PEFT to a frozen post-SFT 'ref' adapter."""

    def __init__(
        self,
        peft_model: Any,
        ref_adapter_name: str = "ref",
        active_adapter_name: str = "default",
    ) -> None:
        self._peft_model = peft_model
        self._ref_name = ref_adapter_name
        self._active_name = active_adapter_name
        self.config = getattr(peft_model, "config", None)
        self.training = False

    def eval(self) -> _NamedAdapterRef:
        self.training = False
        return self

    def train(self, mode: bool = True) -> _NamedAdapterRef:
        self.training = False
        return self

    def parameters(self):
        return (p for p in self._peft_model.parameters() if not p.requires_grad)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        was_training = self._peft_model.training
        self._peft_model.eval()
        self._peft_model.set_adapter(self._ref_name)
        try:
            return self._peft_model(*args, **kwargs)
        finally:
            self._peft_model.set_adapter(self._active_name)
            if was_training:
                self._peft_model.train()


def load_sql_grpo_models(
    cfg: SQLGRPOConfig,
    device: torch.device,
) -> tuple[Any, Any, Any]:
    """Load policy (initialized from SFT adapter if provided) + frozen post-SFT ref adapter."""
    torch_dtype = _resolve_dtype(cfg.dtype, device)
    if cfg.model_id == "tiny-random":
        from lth.tiny import build_tiny

        base, tokenizer = build_tiny(seed=cfg.seed, device=str(device))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=torch_dtype
        ).to(device)

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if cfg.init_adapter:
        policy = PeftModel.from_pretrained(
            base,
            cfg.init_adapter,
            adapter_name="default",
            is_trainable=True,
        )
        # Keep an exact frozen copy of the post-SFT adapter as KL reference so GRPO
        # preserves embedded database facts instead of pulling back to the empty base model.
        policy.load_adapter(cfg.init_adapter, adapter_name="ref", is_trainable=False)
        policy.set_adapter("default")
        for name, p in policy.named_parameters():
            if ".default." in name:
                p.requires_grad_(True)
                if p.dtype != torch.float32:
                    p.data = p.data.float()
            else:
                p.requires_grad_(False)
        ref_model: Any = _NamedAdapterRef(policy, "ref", "default")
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
        policy = get_peft_model(base, lora_cfg)
        for p in policy.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        ref_model = _DisabledAdapterRef(policy)

    if cfg.gradient_checkpointing and hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()
        if hasattr(policy, "enable_input_require_grads"):
            policy.enable_input_require_grads()

    return policy, ref_model, tokenizer


@torch.no_grad()
def generate_sql_rollouts(
    policy: Any,
    tokenizer: Any,
    tasks: Sequence[SQLTask],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    gen_batch_size: int,
    device: torch.device,
    system_prompt: str = SQL_SYSTEM_PROMPT,
) -> list[list[GeneratedRollout]]:
    was_training = policy.training
    prev_use_cache = getattr(policy.config, "use_cache", True)
    policy.eval()
    if hasattr(policy, "config"):
        policy.config.use_cache = True

    pad_id = _pad_token_id(tokenizer)
    eos_ids = _eos_token_ids(policy, tokenizer)
    eos_list = sorted(eos_ids)

    prompt_rows = [
        encode_prompt(tokenizer, t.prompt, system_prompt=system_prompt) for t in tasks
    ]
    flat_prompts: list[list[int]] = []
    for p_ids in prompt_rows:
        for _ in range(group_size):
            flat_prompts.append(p_ids)

    flat_rollouts: list[GeneratedRollout] = []
    for start in range(0, len(flat_prompts), max(1, gen_batch_size)):
        chunk = flat_prompts[start : start + max(1, gen_batch_size)]
        input_ids, attn_mask = _left_pad(chunk, pad_id=pad_id, device=device)
        prompt_len = input_ids.shape[1]

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": eos_list if len(eos_list) > 1 else eos_list[0],
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        generated = policy.generate(**gen_kwargs)
        for p_ids, raw_comp in zip(chunk, generated[:, prompt_len:].tolist()):
            comp_ids = _trim_completion_ids(raw_comp, eos_ids=eos_ids, pad_id=pad_id)
            text = _decode_ids(tokenizer, comp_ids)
            flat_rollouts.append(
                GeneratedRollout(
                    prompt_ids=list(p_ids),
                    completion_ids=comp_ids,
                    text=text,
                )
            )

    if hasattr(policy, "config"):
        policy.config.use_cache = prev_use_cache
    if was_training:
        policy.train()

    return [
        flat_rollouts[i * group_size : (i + 1) * group_size] for i in range(len(tasks))
    ]


@torch.no_grad()
def evaluate_sql_sampled_pass_rate(
    policy: Any,
    tokenizer: Any,
    tasks: Sequence[SQLTask],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    gen_batch_size: int,
    device: torch.device,
    conn: Any,
    system_prompt: str = SQL_SYSTEM_PROMPT,
) -> tuple[dict[str, float], dict[int, float], float]:
    if not tasks:
        return {}, {}, 0.0
    grouped = generate_sql_rollouts(
        policy,
        tokenizer,
        tasks,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        gen_batch_size=gen_batch_size,
        device=device,
        system_prompt=system_prompt,
    )
    flat_texts: list[str] = []
    flat_sqls: list[str] = []
    for task, rollouts in zip(tasks, grouped):
        for ro in rollouts:
            flat_texts.append(ro.text)
            flat_sqls.append(task.sql)
    scores = verify_sql_batch(flat_texts, flat_sqls, conn=conn)

    per_task: dict[str, float] = {}
    tier_buckets: dict[int, list[float]] = {}
    for t_idx, task in enumerate(tasks):
        t_scores = scores[t_idx * group_size : (t_idx + 1) * group_size]
        rate = sum(t_scores) / max(1, len(t_scores))
        per_task[task.task_id] = round(rate, 4)
        tier_buckets.setdefault(task.difficulty_tier, []).append(rate)

    per_tier = {
        tier: round(sum(vals) / len(vals), 4)
        for tier, vals in sorted(tier_buckets.items())
    }
    overall = round(sum(scores) / max(1, len(scores)), 4)
    return per_task, per_tier, overall


def train_sql_grpo(
    cfg: SQLGRPOConfig,
    out_dir: str | Path,
    *,
    train_tasks: Sequence[SQLTask] = TRAIN_SQL_TASKS,
    held_out_tasks: Sequence[SQLTask] = HELD_OUT_SQL_TASKS,
    atomic_eval_tasks: Sequence[SQLTask] = ATOMIC_RECALL_TASKS,
    device: str | None = None,
) -> dict[str, Any]:
    """Run calibration, SQLite-oracle GRPO with online curriculum, and retention eval."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = _resolve_device(device)
    conn = build_connection()
    sys_prompt = NL_SYSTEM_PROMPT if cfg.mode == "nl" else SQL_SYSTEM_PROMPT
    active_train_tasks = (
        select_nl_tasks(tasks=TRAIN_NL_TASKS)
        if (cfg.mode == "nl" and train_tasks is TRAIN_SQL_TASKS)
        else list(train_tasks)
    )
    active_held_out = (
        select_nl_tasks(tasks=HELD_OUT_NL_TASKS)
        if (cfg.mode == "nl" and held_out_tasks is HELD_OUT_SQL_TASKS)
        else list(held_out_tasks)
    )

    try:
        policy, ref_model, tokenizer = load_sql_grpo_models(cfg, dev)
        pad_id = _pad_token_id(tokenizer)

        trainable_params = [p for p in policy.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        # 1. Calibration across training query pool
        calib_per_task, calib_per_tier, calib_mean = evaluate_sql_sampled_pass_rate(
            policy,
            tokenizer,
            active_train_tasks,
            group_size=cfg.group_size,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            gen_batch_size=cfg.gen_batch_size,
            device=dev,
            conn=conn,
            system_prompt=sys_prompt,
        )
        curriculum = OnlineCurriculum(
            active_train_tasks,  # type: ignore[arg-type]
            band_low=cfg.active_band_low,
            band_high=cfg.active_band_high,
            ema_alpha=cfg.ema_alpha,
            retire_threshold=cfg.retire_threshold,
            retire_patience=cfg.retire_patience,
        )
        curriculum.initialize_from_calibration(calib_per_task)

        init_ho = evaluate_sql_tasks_greedy(
            policy,
            tokenizer,
            active_held_out,
            max_new_tokens=cfg.max_new_tokens,
            gen_batch_size=cfg.gen_batch_size,
            device=dev,
            system_prompt=sys_prompt,
        )
        init_atomic = evaluate_sql_tasks_greedy(
            policy,
            tokenizer,
            atomic_eval_tasks,
            max_new_tokens=cfg.max_new_tokens,
            gen_batch_size=cfg.gen_batch_size,
            device=dev,
            system_prompt=SQL_SYSTEM_PROMPT,
        )

        calib_record = {
            "type": "calibration",
            "step": 0,
            "train_pass_rate": calib_mean,
            "tier_pass_rate": calib_per_tier,
            "per_task_pass_rate": calib_per_task,
            "held_out_pass_at_1": init_ho["pass_at_1"],
            "held_out_tier_pass_at_1": init_ho["by_tier"],
            "atomic_recall": init_atomic["pass_at_1"],
            "active_tasks": len(curriculum.active_tasks()),
            "pending_hard_tasks": len(curriculum.pending_hard_tasks()),
            "retired_tasks": len(curriculum.retired_tasks()),
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(calib_record) + "\n")
        print(
            f"[sql-grpo calib] train_pass={calib_mean:.3f} tiers={calib_per_tier} "
            f"atomic_recall={init_atomic['pass_at_1']:.3f} "
            f"held_out@1={init_ho['pass_at_1']:.3f} "
            f"active={len(curriculum.active_tasks())} pending={len(curriculum.pending_hard_tasks())}",
            flush=True,
        )

        last_ho = init_ho
        last_atomic = init_atomic

        # 2. Online SQLite-oracle GRPO loop
        for step in range(1, cfg.total_steps + 1):
            t0 = time.perf_counter()
            batch_tasks: list[SQLTask] = curriculum.sample_batch(cfg.batch_size, rng)  # type: ignore[assignment]

            grouped_rollouts = generate_sql_rollouts(
                policy,
                tokenizer,
                batch_tasks,
                group_size=cfg.group_size,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                do_sample=True,
                gen_batch_size=cfg.gen_batch_size,
                device=dev,
                system_prompt=sys_prompt,
            )

            flat_texts: list[str] = []
            flat_sqls: list[str] = []
            all_comp_lens: list[int] = []
            for task, r_list in zip(batch_tasks, grouped_rollouts):
                for ro in r_list:
                    flat_texts.append(ro.text)
                    flat_sqls.append(task.sql)
                    all_comp_lens.append(len(ro.completion_ids))

            flat_rewards = verify_sql_batch(flat_texts, flat_sqls, conn=conn)
            rewards = torch.tensor(flat_rewards, dtype=torch.float32).view(
                len(batch_tasks), cfg.group_size
            )

            for p_idx, task in enumerate(batch_tasks):
                curriculum.update_pass_rate(
                    task.task_id, float(rewards[p_idx].mean().item())
                )

            advantages, active_mask = compute_advantages(rewards)
            silent_group_frac = float((~active_mask).float().mean().item())

            active_prompt_ids: list[list[int]] = []
            active_comp_ids: list[list[int]] = []
            active_advs: list[float] = []
            for p_idx in range(len(batch_tasks)):
                if not bool(active_mask[p_idx].item()):
                    continue
                for g_idx, ro in enumerate(grouped_rollouts[p_idx]):
                    if len(ro.completion_ids) == 0:
                        continue
                    active_prompt_ids.append(ro.prompt_ids)
                    active_comp_ids.append(ro.completion_ids)
                    active_advs.append(float(advantages[p_idx, g_idx].item()))

            mean_loss = 0.0
            mean_pg_loss = 0.0
            mean_kl = 0.0
            mean_clip_frac = 0.0
            mean_ratio = 1.0

            if active_prompt_ids:
                input_ids, attn_mask, comp_mask = collate_sequences(
                    active_prompt_ids,
                    active_comp_ids,
                    pad_token_id=pad_id,
                )
                adv_tensor = torch.tensor(active_advs, dtype=torch.float32)

                old_logps = _cache_logps(
                    policy,
                    input_ids,
                    attn_mask,
                    comp_mask,
                    micro_batch_size=cfg.micro_batch_size,
                    device=dev,
                )
                ref_logps = _cache_logps(
                    ref_model,
                    input_ids,
                    attn_mask,
                    comp_mask,
                    micro_batch_size=cfg.micro_batch_size,
                    device=dev,
                )

                policy.train()
                n_active = input_ids.shape[0]
                mb_size = max(1, cfg.micro_batch_size)
                for _inner in range(cfg.mu):
                    optimizer.zero_grad(set_to_none=True)
                    inner_loss = 0.0
                    inner_pg = 0.0
                    inner_kl = 0.0
                    inner_clip = 0.0
                    inner_ratio = 0.0
                    for start in range(0, n_active, mb_size):
                        end = min(n_active, start + mb_size)
                        weight = (end - start) / n_active

                        mb_ids = input_ids[start:end].to(dev)
                        mb_attn = attn_mask[start:end].to(dev)
                        mb_mask = comp_mask[start:end].to(dev)
                        mb_old = old_logps[start:end].to(dev)
                        mb_ref = ref_logps[start:end].to(dev)
                        mb_adv = adv_tensor[start:end].to(dev)

                        cur_logps, _ = per_token_logps(
                            policy,
                            mb_ids,
                            mb_attn,
                            completion_mask=mb_mask,
                        )
                        loss, info = grpo_loss(
                            cur_logps,
                            mb_old,
                            mb_ref,
                            mb_adv,
                            mb_mask,
                            clip_eps=cfg.clip_eps,
                            beta_kl=cfg.beta_kl,
                            loss_agg=cfg.loss_agg,
                        )
                        (loss * weight).backward()
                        inner_loss += info["loss"] * weight
                        inner_pg += info["pg_loss"] * weight
                        inner_kl += info["kl"] * weight
                        inner_clip += info["clip_frac"] * weight
                        inner_ratio += info["ratio_mean"] * weight

                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                    optimizer.step()
                    mean_loss = inner_loss
                    mean_pg_loss = inner_pg
                    mean_kl = inner_kl
                    mean_clip_frac = inner_clip
                    mean_ratio = inner_ratio

                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            promoted: list[str] = []
            retired: list[str] = []
            did_eval = (step % cfg.eval_every == 0) or (step == cfg.total_steps)
            if did_eval:
                pending_tasks: list[SQLTask] = [
                    s.task
                    for s in curriculum.pending_hard_tasks()  # type: ignore[misc]
                ]
                pending_rates: dict[str, float] = {}
                if pending_tasks:
                    pending_rates, _, _ = evaluate_sql_sampled_pass_rate(
                        policy,
                        tokenizer,
                        pending_tasks,
                        group_size=cfg.group_size,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        gen_batch_size=cfg.gen_batch_size,
                        device=dev,
                        conn=conn,
                        system_prompt=sys_prompt,
                    )
                changes = curriculum.promote_and_retire(pending_rates)
                promoted = changes["promoted"]
                retired = changes["retired"]

                last_ho = evaluate_sql_tasks_greedy(
                    policy,
                    tokenizer,
                    active_held_out,
                    max_new_tokens=cfg.max_new_tokens,
                    gen_batch_size=cfg.gen_batch_size,
                    device=dev,
                    system_prompt=sys_prompt,
                )
                last_atomic = evaluate_sql_tasks_greedy(
                    policy,
                    tokenizer,
                    atomic_eval_tasks,
                    max_new_tokens=cfg.max_new_tokens,
                    gen_batch_size=cfg.gen_batch_size,
                    device=dev,
                    system_prompt=SQL_SYSTEM_PROMPT,
                )

            dt = time.perf_counter() - t0
            step_record: dict[str, Any] = {
                "type": "step",
                "step": step,
                "batch_pass_rate": round(float(rewards.mean().item()), 4),
                "tier_pass_rate": curriculum.tier_pass_rates(),
                "silent_group_frac": round(silent_group_frac, 4),
                "active_completions": len(active_prompt_ids),
                "mean_kl": round(mean_kl, 6),
                "mean_completion_len": round(
                    sum(all_comp_lens) / max(1, len(all_comp_lens)), 2
                ),
                "loss": round(mean_loss, 6),
                "pg_loss": round(mean_pg_loss, 6),
                "clip_frac": round(mean_clip_frac, 4),
                "ratio_mean": round(mean_ratio, 4),
                "active_tasks": len(curriculum.active_tasks()),
                "pending_hard_tasks": len(curriculum.pending_hard_tasks()),
                "retired_tasks": len(curriculum.retired_tasks()),
                "promoted": promoted,
                "retired": retired,
                "sec": round(dt, 2),
            }
            if did_eval:
                step_record["held_out_pass_at_1"] = last_ho["pass_at_1"]
                step_record["held_out_tier_pass_at_1"] = last_ho["by_tier"]
                step_record["atomic_recall"] = last_atomic["pass_at_1"]

            with open(metrics_path, "a") as f:
                f.write(json.dumps(step_record) + "\n")

            eval_str = (
                f" atomic={last_atomic['pass_at_1']:.3f} held_out@1={last_ho['pass_at_1']:.3f}"
                if did_eval
                else ""
            )
            promo_str = f" +{promoted}" if promoted else ""
            retire_str = f" -{retired}" if retired else ""
            print(
                f"[sql-grpo {step:3d}/{cfg.total_steps}] "
                f"pass={step_record['batch_pass_rate']:.3f} "
                f"tiers={step_record['tier_pass_rate']} "
                f"silent={silent_group_frac:.2f} "
                f"kl={mean_kl:.4f} "
                f"len={step_record['mean_completion_len']:.1f}"
                f"{eval_str}{promo_str}{retire_str} ({dt:.1f}s)",
                flush=True,
            )

        # Save only the trained "default" adapter cleanly at ckpt_dir root
        ckpt_dir = out / "final_policy"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        policy.set_adapter("default")
        try:
            policy.save_pretrained(ckpt_dir, selected_adapters=["default"])
        except TypeError:
            policy.save_pretrained(ckpt_dir)
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(ckpt_dir)

        summary = {
            "stage": "nl_grpo" if cfg.mode == "nl" else "sql_grpo",
            "config": asdict(cfg),
            "initial_atomic_recall": init_atomic["pass_at_1"],
            "final_atomic_recall": last_atomic["pass_at_1"],
            "initial_held_out_pass_at_1": init_ho["pass_at_1"],
            "final_held_out_pass_at_1": last_ho["pass_at_1"],
            "final_held_out_tier_pass_at_1": last_ho["by_tier"],
            "final_tier_pass_rate": curriculum.tier_pass_rates(),
            "curriculum": curriculum.snapshot(),
            "checkpoint": str(ckpt_dir),
            "metrics_path": str(metrics_path),
            "steps_completed": cfg.total_steps,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m sql_weights.train_grpo",
        description="Stage 2: Formal SQLite-Oracle GRPO for NovaMart SQL-in-weights.",
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dtype", default="fp16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--mode", default="sql", choices=("sql", "nl"))
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--out", default="runs/sql_weights/grpo_r1")
    ap.add_argument("--tiers", default="1,2,3")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    if args.mode == "nl":
        train_pool = select_nl_tasks(tiers, TRAIN_NL_TASKS)
        held_out_pool = select_nl_tasks(tiers, HELD_OUT_NL_TASKS)
    else:
        train_pool = select_sql_tasks(tiers, TRAIN_SQL_TASKS)
        held_out_pool = select_sql_tasks(tiers, HELD_OUT_SQL_TASKS)
    cfg = SQLGRPOConfig(
        model_id=args.model,
        dtype=args.dtype,
        mode=args.mode,
        init_adapter=args.init_adapter,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        total_steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        mu=args.mu,
        micro_batch_size=args.micro_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lr=args.lr,
        beta_kl=args.beta_kl,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    return train_sql_grpo(
        cfg,
        args.out,
        train_tasks=train_pool,
        held_out_tasks=held_out_pool,
        device=args.device,
    )


if __name__ == "__main__":
    main()
