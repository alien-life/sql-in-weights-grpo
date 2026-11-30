"""Minimal from-scratch PyTorch GRPO training loop with online curriculum filtering."""

from __future__ import annotations

import argparse
import copy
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

from .grpo import collate_sequences, compute_advantages, grpo_loss, per_token_logps
from .tasks import (
    HELD_OUT_TASKS,
    SYSTEM_PROMPT,
    TRAIN_TASKS,
    CodingTask,
    select_tasks,
)
from .verifier import verify_batch


@dataclass(frozen=True)
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    dtype: str = "bf16"  # "bf16" | "fp16" | "fp32"
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    gradient_checkpointing: bool = False
    total_steps: int = 100
    batch_size: int = 4  # prompts per step
    group_size: int = 8  # G rollouts per prompt
    mu: int = 2  # inner GRPO gradient steps per cached batch (2-4)
    micro_batch_size: int = 4
    gen_batch_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    lr: float = 2e-6  # 1e-6 to 5e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    clip_eps: float = 0.2
    beta_kl: float = 0.04
    loss_agg: str = "seq_mean"
    active_band_low: float = 0.25
    active_band_high: float = 0.70
    ema_alpha: float = 0.30
    retire_threshold: float = 0.95
    retire_patience: int = 3
    eval_every: int = 10  # K steps: curriculum promotion + held-out pass@1
    verify_timeout: float = 2.0
    verify_workers: int | None = None
    seed: int = 42


@dataclass
class GeneratedRollout:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str


@dataclass
class TaskState:
    task: CodingTask
    pass_rate: float = 0.0
    status: str = "active"  # "active" | "pending_hard" | "retired"
    near_perfect_streak: int = 0
    updates: int = 0


class OnlineCurriculum:
    """Tracks rolling pass-rate estimates p_hat(q), active-band sampling, promotion & retirement."""

    def __init__(
        self,
        tasks: Sequence[CodingTask],
        *,
        band_low: float = 0.25,
        band_high: float = 0.70,
        ema_alpha: float = 0.30,
        retire_threshold: float = 0.95,
        retire_patience: int = 3,
    ) -> None:
        if not tasks:
            raise ValueError("OnlineCurriculum requires at least one task")
        self.band_low = float(band_low)
        self.band_high = float(band_high)
        self.ema_alpha = float(ema_alpha)
        self.retire_threshold = float(retire_threshold)
        self.retire_patience = int(retire_patience)
        self.states: dict[str, TaskState] = {
            t.task_id: TaskState(task=t) for t in tasks
        }

    def initialize_from_calibration(self, initial_pass_rates: dict[str, float]) -> None:
        """Partition tasks into active vs pending_hard based on calibrated pass rates."""
        for task_id, state in self.states.items():
            p = float(initial_pass_rates.get(task_id, 0.0))
            state.pass_rate = p
            state.status = "active" if p > 0.0 else "pending_hard"
            state.near_perfect_streak = 0
            state.updates = 1

        # Fallback: if no task had p > 0 at calibration, activate the lowest tier.
        if not self.active_tasks():
            min_tier = min(s.task.difficulty_tier for s in self.states.values())
            for state in self.states.values():
                if state.task.difficulty_tier == min_tier:
                    state.status = "active"

    def active_tasks(self) -> list[TaskState]:
        return [s for s in self.states.values() if s.status == "active"]

    def pending_hard_tasks(self) -> list[TaskState]:
        return [s for s in self.states.values() if s.status == "pending_hard"]

    def retired_tasks(self) -> list[TaskState]:
        return [s for s in self.states.values() if s.status == "retired"]

    def sample_batch(self, batch_size: int, rng: random.Random) -> list[CodingTask]:
        """Sample prompts in [0.25, 0.70], falling back to (0, 1), then all active."""
        active = self.active_tasks()
        if not active:
            active = [s for s in self.states.values() if s.status != "retired"]
        if not active:
            active = list(self.states.values())

        in_band = [s for s in active if self.band_low <= s.pass_rate <= self.band_high]
        if in_band:
            pool = in_band
        else:
            partial = [s for s in active if 0.0 < s.pass_rate < 1.0]
            pool = partial if partial else active

        if len(pool) >= batch_size:
            chosen = rng.sample(pool, batch_size)
        else:
            chosen = [rng.choice(pool) for _ in range(batch_size)]
        return [s.task for s in chosen]

    def update_pass_rate(self, task_id: str, group_pass_rate: float) -> float:
        """Update rolling EMA pass-rate estimate p_hat(q) after a rollout group."""
        state = self.states[task_id]
        r = float(group_pass_rate)
        if state.updates == 0:
            state.pass_rate = r
        else:
            state.pass_rate = (
                1.0 - self.ema_alpha
            ) * state.pass_rate + self.ema_alpha * r
        state.updates += 1

        if state.pass_rate >= self.retire_threshold and r >= self.retire_threshold:
            state.near_perfect_streak += 1
        else:
            state.near_perfect_streak = 0
        return state.pass_rate

    def promote_and_retire(
        self, pending_eval_rates: dict[str, float] | None = None
    ) -> dict[str, list[str]]:
        """Admit pending harder tasks with pass rate > 0% and retire near-100% tasks."""
        promoted: list[str] = []
        retired: list[str] = []

        if pending_eval_rates:
            for task_id, rate in pending_eval_rates.items():
                state = self.states.get(task_id)
                if state is None or state.status != "pending_hard":
                    continue
                state.pass_rate = float(rate)
                if state.pass_rate > 0.0:
                    state.status = "active"
                    state.near_perfect_streak = 0
                    promoted.append(task_id)

        # Retire tasks staying near 100%, keeping at least one active task in the pool.
        active_list = self.active_tasks()
        retirable = [
            s
            for s in active_list
            if s.pass_rate >= self.retire_threshold
            and s.near_perfect_streak >= self.retire_patience
        ]
        remaining_active = len(active_list)
        for state in retirable:
            if remaining_active <= 1:
                break
            state.status = "retired"
            remaining_active -= 1
            retired.append(state.task.task_id)

        return {"promoted": promoted, "retired": retired}

    def tier_pass_rates(self) -> dict[int, float]:
        """Return mean estimated pass rate p_hat(q) per difficulty tier."""
        buckets: dict[int, list[float]] = {}
        for state in self.states.values():
            buckets.setdefault(state.task.difficulty_tier, []).append(state.pass_rate)
        return {
            tier: round(sum(vals) / len(vals), 4)
            for tier, vals in sorted(buckets.items())
        }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            tid: {
                "tier": s.task.difficulty_tier,
                "pass_rate": round(s.pass_rate, 4),
                "status": s.status,
                "near_perfect_streak": s.near_perfect_streak,
                "updates": s.updates,
            }
            for tid, s in self.states.items()
        }


def _resolve_device(device: str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}")
    return mapping[dtype_name]


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for src in (getattr(model, "generation_config", None), tokenizer):
        val = getattr(src, "eos_token_id", None)
        if isinstance(val, int):
            ids.add(val)
        elif val:
            ids.update(int(v) for v in val)
    if not ids:
        ids.add(int(getattr(tokenizer, "eos_token_id", 1)))
    return ids


def _pad_token_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        return eos_id
    if eos_id:
        return int(eos_id[0])
    return 0


def format_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Format a coding prompt using the tokenizer chat template if available."""
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{system_prompt}\n\n{user_prompt}\n\nResponse:\n"


def encode_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[int]:
    text = format_prompt(tokenizer, user_prompt, system_prompt=system_prompt)
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _left_pad(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        ids[i, max_len - n :] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, max_len - n :] = 1
    return ids, mask


def _trim_completion_ids(
    raw_ids: Sequence[int],
    eos_ids: set[int],
    pad_id: int,
) -> list[int]:
    """Keep generated tokens up to and including the first EOS token; drop trailing pads."""
    out: list[int] = []
    for tok in raw_ids:
        t = int(tok)
        if t in eos_ids:
            out.append(t)
            break
        if t == pad_id and pad_id not in eos_ids:
            break
        out.append(t)
    return out


def _decode_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode token IDs without triggering transformers' TF tensor probe on plain lists."""
    if not token_ids:
        return ""
    ids_arg: Any = torch.tensor(token_ids, dtype=torch.long)
    return tokenizer.decode(ids_arg, skip_special_tokens=True)


class _DisabledAdapterRef:
    """Zero-copy frozen reference view of a LoRA policy via `disable_adapter()`."""

    def __init__(self, peft_model: Any) -> None:
        self._peft_model = peft_model
        self.config = getattr(peft_model, "config", None)
        self.training = False

    def eval(self) -> _DisabledAdapterRef:
        self.training = False
        return self

    def train(self, mode: bool = True) -> _DisabledAdapterRef:
        self.training = False
        return self

    def parameters(self):
        return (p for p in self._peft_model.parameters() if not p.requires_grad)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        was_training = self._peft_model.training
        self._peft_model.eval()
        try:
            with self._peft_model.disable_adapter():
                return self._peft_model(*args, **kwargs)
        finally:
            if was_training:
                self._peft_model.train()


def load_models(
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[Any, Any, Any]:
    """Load trainable `policy`, frozen `ref_model` (requires_grad_(False)), and `tokenizer`."""
    torch_dtype = _resolve_dtype(cfg.dtype, device)

    if cfg.model_id == "tiny-random":
        from lth.tiny import build_tiny

        policy, tokenizer = build_tiny(seed=cfg.seed, device=str(device))
        ref_model: Any = None if cfg.use_lora else copy.deepcopy(policy).to(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        policy = AutoModelForCausalLM.from_pretrained(
            cfg.model_id, torch_dtype=torch_dtype
        ).to(device)
        ref_model = (
            None
            if cfg.use_lora
            else AutoModelForCausalLM.from_pretrained(
                cfg.model_id, torch_dtype=torch_dtype
            ).to(device)
        )

    if cfg.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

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
        policy = get_peft_model(policy, lora_cfg)
        # Keep trainable LoRA weights in fp32 so small lr (1e-6..5e-6) never underflows in fp16.
        for p in policy.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        ref_model = _DisabledAdapterRef(policy)
    else:
        ref_model.requires_grad_(False)
        ref_model.eval()

    if cfg.gradient_checkpointing and hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()
        if hasattr(policy, "enable_input_require_grads"):
            policy.enable_input_require_grads()

    return policy, ref_model, tokenizer


@torch.no_grad()
def generate_grouped_rollouts(
    policy: Any,
    tokenizer: Any,
    tasks: Sequence[CodingTask],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    gen_batch_size: int,
    device: torch.device,
) -> list[list[GeneratedRollout]]:
    """Generate `group_size` completions per task with torch.no_grad()."""
    was_training = policy.training
    prev_use_cache = getattr(policy.config, "use_cache", True)
    policy.eval()
    if hasattr(policy, "config"):
        policy.config.use_cache = True

    pad_id = _pad_token_id(tokenizer)
    eos_ids = _eos_token_ids(policy, tokenizer)
    eos_list = sorted(eos_ids)

    prompt_id_rows = [encode_prompt(tokenizer, t.prompt) for t in tasks]
    flat_prompts: list[list[int]] = []
    for p_ids in prompt_id_rows:
        for _ in range(group_size):
            flat_prompts.append(p_ids)

    flat_rollouts: list[GeneratedRollout] = []
    for start in range(0, len(flat_prompts), max(1, gen_batch_size)):
        chunk = flat_prompts[start : start + max(1, gen_batch_size)]
        input_ids, attn_mask = _left_pad(chunk, pad_id=pad_id, device=device)
        prompt_padded_len = input_ids.shape[1]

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
        comp_slice = generated[:, prompt_padded_len:].tolist()
        for p_ids, raw_comp in zip(chunk, comp_slice):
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

    grouped: list[list[GeneratedRollout]] = []
    for i in range(len(tasks)):
        grouped.append(flat_rollouts[i * group_size : (i + 1) * group_size])
    return grouped


@torch.no_grad()
def evaluate_tasks_pass_rate(
    policy: Any,
    tokenizer: Any,
    tasks: Sequence[CodingTask],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    gen_batch_size: int,
    device: torch.device,
    seed_offset: int,
    verify_timeout: float = 2.0,
    verify_workers: int | None = None,
) -> tuple[dict[str, float], dict[int, float], float]:
    """Run rollouts on `tasks`, score in parallel, return (per_task, per_tier, mean)."""
    if not tasks:
        return {}, {}, 0.0

    grouped = generate_grouped_rollouts(
        policy,
        tokenizer,
        tasks,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        gen_batch_size=gen_batch_size,
        device=device,
    )

    flat_texts: list[str] = []
    flat_refs: list[str] = []
    flat_seeds: list[int] = []
    for t_idx, (task, rollouts) in enumerate(zip(tasks, grouped)):
        for r_idx, ro in enumerate(rollouts):
            flat_texts.append(ro.text)
            flat_refs.append(task.ref_code)
            flat_seeds.append(seed_offset + t_idx * 1009 + r_idx)

    scores = verify_batch(
        flat_texts,
        flat_refs,
        flat_seeds,
        max_workers=verify_workers,
        timeout=verify_timeout,
    )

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


@torch.no_grad()
def _cache_logps(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    micro_batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute detached per-token log-probs in micro-batches."""
    was_training = model.training
    model.eval()
    chunks: list[torch.Tensor] = []
    n = input_ids.shape[0]
    for start in range(0, n, max(1, micro_batch_size)):
        end = min(n, start + max(1, micro_batch_size))
        lp, _ = per_token_logps(
            model,
            input_ids[start:end].to(device),
            attention_mask[start:end].to(device),
            completion_mask=completion_mask[start:end].to(device),
        )
        chunks.append(lp.detach().cpu())
    if was_training:
        model.train()
    return torch.cat(chunks, dim=0)


def train_grpo(
    cfg: TrainConfig,
    out_dir: str | Path,
    *,
    train_tasks: Sequence[CodingTask] = TRAIN_TASKS,
    held_out_tasks: Sequence[CodingTask] = HELD_OUT_TASKS,
    device: str | None = None,
) -> dict[str, Any]:
    """Run calibration, online-curriculum GRPO training, promotion, and diagnostics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = _resolve_device(device)

    policy, ref_model, tokenizer = load_models(cfg, dev)
    pad_id = _pad_token_id(tokenizer)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # 1. Initial calibration: G rollouts (temperature=0.8) across the training pool.
    calib_per_task, calib_per_tier, calib_mean = evaluate_tasks_pass_rate(
        policy,
        tokenizer,
        train_tasks,
        group_size=cfg.group_size,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        do_sample=True,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
        seed_offset=cfg.seed * 10000,
        verify_timeout=cfg.verify_timeout,
        verify_workers=cfg.verify_workers,
    )
    curriculum = OnlineCurriculum(
        train_tasks,
        band_low=cfg.active_band_low,
        band_high=cfg.active_band_high,
        ema_alpha=cfg.ema_alpha,
        retire_threshold=cfg.retire_threshold,
        retire_patience=cfg.retire_patience,
    )
    curriculum.initialize_from_calibration(calib_per_task)

    # Initial held-out unseen-task pass@1 (greedy).
    _, init_ho_tier, init_ho_pass1 = evaluate_tasks_pass_rate(
        policy,
        tokenizer,
        held_out_tasks,
        group_size=1,
        max_new_tokens=cfg.max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,
        gen_batch_size=cfg.gen_batch_size,
        device=dev,
        seed_offset=cfg.seed * 10000 + 5000,
        verify_timeout=cfg.verify_timeout,
        verify_workers=cfg.verify_workers,
    )

    calib_record: dict[str, Any] = {
        "type": "calibration",
        "step": 0,
        "train_pass_rate": calib_mean,
        "tier_pass_rate": calib_per_tier,
        "per_task_pass_rate": calib_per_task,
        "held_out_pass_at_1": init_ho_pass1,
        "held_out_tier_pass_at_1": init_ho_tier,
        "active_tasks": len(curriculum.active_tasks()),
        "pending_hard_tasks": len(curriculum.pending_hard_tasks()),
        "retired_tasks": len(curriculum.retired_tasks()),
    }
    with open(metrics_path, "a") as f:
        f.write(json.dumps(calib_record) + "\n")
    print(
        f"[calib] train_pass={calib_mean:.3f} tiers={calib_per_tier} "
        f"held_out_pass@1={init_ho_pass1:.3f} "
        f"active={len(curriculum.active_tasks())} pending={len(curriculum.pending_hard_tasks())}",
        flush=True,
    )

    last_ho_pass1 = init_ho_pass1
    last_ho_tier = init_ho_tier
    history: list[dict[str, Any]] = [calib_record]

    # 2. Online GRPO training loop.
    for step in range(1, cfg.total_steps + 1):
        t0 = time.perf_counter()
        batch_tasks = curriculum.sample_batch(cfg.batch_size, rng)

        # Generate G completions per prompt under torch.no_grad().
        grouped_rollouts = generate_grouped_rollouts(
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
        )

        # Score every completion in parallel using verify_code(...) outside autograd.
        flat_texts: list[str] = []
        flat_refs: list[str] = []
        flat_seeds: list[int] = []
        all_comp_lens: list[int] = []
        for p_idx, (task, r_list) in enumerate(zip(batch_tasks, grouped_rollouts)):
            for g_idx, ro in enumerate(r_list):
                flat_texts.append(ro.text)
                flat_refs.append(task.ref_code)
                flat_seeds.append(cfg.seed * 100000 + step * 1000 + p_idx * 31 + g_idx)
                all_comp_lens.append(len(ro.completion_ids))

        flat_rewards = verify_batch(
            flat_texts,
            flat_refs,
            flat_seeds,
            max_workers=cfg.verify_workers,
            timeout=cfg.verify_timeout,
        )
        rewards = torch.tensor(flat_rewards, dtype=torch.float32).view(
            len(batch_tasks), cfg.group_size
        )

        # Update rolling pass-rate estimate p_hat(q) for each sampled prompt.
        for p_idx, task in enumerate(batch_tasks):
            curriculum.update_pass_rate(
                task.task_id, float(rewards[p_idx].mean().item())
            )

        # Compute group-relative advantages and skip silent (all-0 / all-1) groups.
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

            # Cache old_logps and ref_logps under torch.no_grad().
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

            # Run mu gradient steps on the cached batch.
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

        # Periodic curriculum promotion/retirement & held-out unseen-task pass@1.
        promoted: list[str] = []
        retired: list[str] = []
        did_eval = (step % cfg.eval_every == 0) or (step == cfg.total_steps)
        if did_eval:
            pending_tasks = [s.task for s in curriculum.pending_hard_tasks()]
            pending_rates: dict[str, float] = {}
            if pending_tasks:
                pending_rates, _, _ = evaluate_tasks_pass_rate(
                    policy,
                    tokenizer,
                    pending_tasks,
                    group_size=cfg.group_size,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    do_sample=True,
                    gen_batch_size=cfg.gen_batch_size,
                    device=dev,
                    seed_offset=cfg.seed * 100000 + step * 7919,
                    verify_timeout=cfg.verify_timeout,
                    verify_workers=cfg.verify_workers,
                )
            changes = curriculum.promote_and_retire(pending_rates)
            promoted = changes["promoted"]
            retired = changes["retired"]

            _, last_ho_tier, last_ho_pass1 = evaluate_tasks_pass_rate(
                policy,
                tokenizer,
                held_out_tasks,
                group_size=1,
                max_new_tokens=cfg.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                do_sample=False,
                gen_batch_size=cfg.gen_batch_size,
                device=dev,
                seed_offset=cfg.seed * 100000 + step * 3571,
                verify_timeout=cfg.verify_timeout,
                verify_workers=cfg.verify_workers,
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
            step_record["held_out_pass_at_1"] = last_ho_pass1
            step_record["held_out_tier_pass_at_1"] = last_ho_tier

        with open(metrics_path, "a") as f:
            f.write(json.dumps(step_record) + "\n")
        history.append(step_record)

        ho_str = f" held_out@1={last_ho_pass1:.3f}" if did_eval else ""
        promo_str = f" +{promoted}" if promoted else ""
        retire_str = f" -{retired}" if retired else ""
        print(
            f"[step {step:3d}/{cfg.total_steps}] "
            f"pass={step_record['batch_pass_rate']:.3f} "
            f"tiers={step_record['tier_pass_rate']} "
            f"silent={silent_group_frac:.2f} "
            f"kl={mean_kl:.4f} "
            f"len={step_record['mean_completion_len']:.1f}"
            f"{ho_str}{promo_str}{retire_str} ({dt:.1f}s)",
            flush=True,
        )

    # 3. Save final policy checkpoint and summary.
    ckpt_dir = out / "final_policy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(policy, "save_pretrained"):
        policy.save_pretrained(ckpt_dir)
    else:
        torch.save(policy.state_dict(), ckpt_dir / "model.pt")
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt_dir)

    summary = {
        "config": asdict(cfg),
        "initial_held_out_pass_at_1": init_ho_pass1,
        "final_held_out_pass_at_1": last_ho_pass1,
        "final_held_out_tier_pass_at_1": last_ho_tier,
        "final_tier_pass_rate": curriculum.tier_pass_rates(),
        "curriculum": curriculum.snapshot(),
        "checkpoint": str(ckpt_dir),
        "metrics_path": str(metrics_path),
        "steps_completed": cfg.total_steps,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m grpo_code.train",
        description="Minimal from-scratch PyTorch GRPO for verifiable Python coding.",
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--out", default="runs/grpo_code/run1")
    ap.add_argument(
        "--tiers", default="1,2,3", help="Comma-separated difficulty tiers."
    )
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--verify-timeout", type=float, default=2.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    train_pool = select_tasks(tiers, TRAIN_TASKS)
    held_out_pool = select_tasks(tiers, HELD_OUT_TASKS)
    cfg = TrainConfig(
        model_id=args.model,
        dtype=args.dtype,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.gradient_checkpointing,
        total_steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        mu=args.mu,
        micro_batch_size=args.micro_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lr=args.lr,
        grad_clip=args.grad_clip,
        clip_eps=args.clip_eps,
        beta_kl=args.beta_kl,
        eval_every=args.eval_every,
        verify_timeout=args.verify_timeout,
        seed=args.seed,
    )
    return train_grpo(
        cfg,
        args.out,
        train_tasks=train_pool,
        held_out_tasks=held_out_pool,
        device=args.device,
    )


if __name__ == "__main__":
    main()
