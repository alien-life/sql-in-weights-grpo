"""From-scratch PyTorch GRPO primitives: per-token log-probs, advantages, clipping, KL."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F


def collate_sequences(
    prompt_ids_list: Sequence[Sequence[int]],
    completion_ids_list: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad (prompt + completion) pairs and build an exact shifted completion mask.

    Returns:
        input_ids:       (B, T)   int64
        attention_mask:  (B, T)   int64  (1 on prompt+completion, 0 on padding)
        completion_mask: (B, T-1) float32 (1.0 strictly on completion target tokens)
    """
    if len(prompt_ids_list) != len(completion_ids_list):
        raise ValueError(
            "prompt_ids_list and completion_ids_list must have same length"
        )
    if not prompt_ids_list:
        raise ValueError("Cannot collate an empty batch")

    full_seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    comp_lens: list[int] = []
    for p_ids, c_ids in zip(prompt_ids_list, completion_ids_list):
        if len(p_ids) < 1:
            raise ValueError("Every prompt must have at least 1 token")
        p_list = [int(t) for t in p_ids]
        c_list = [int(t) for t in c_ids]
        full_seqs.append(p_list + c_list)
        prompt_lens.append(len(p_list))
        comp_lens.append(len(c_list))

    bsz = len(full_seqs)
    max_len = max(max(len(s) for s in full_seqs), 2)

    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    completion_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)

    for i, (seq, p_len, c_len) in enumerate(zip(full_seqs, prompt_lens, comp_lens)):
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1
        if c_len > 0:
            # Shifted index t predicts input_ids[i, t + 1].
            # Completion occupies [p_len, p_len + c_len), so shifted positions are
            # [p_len - 1, p_len + c_len - 1).
            completion_mask[i, p_len - 1 : p_len + c_len - 1] = 1.0

    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        completion_mask = completion_mask.to(device)
    return input_ids, attention_mask, completion_mask


def build_completion_mask(
    attention_mask: torch.Tensor,
    prompt_lens: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Build shifted (B, T-1) completion mask for right-padded sequences."""
    bsz, seq_len = attention_mask.shape
    if seq_len < 2:
        return torch.zeros((bsz, 0), dtype=torch.float32, device=attention_mask.device)
    if not isinstance(prompt_lens, torch.Tensor):
        p_lens = torch.tensor(
            list(prompt_lens), dtype=torch.long, device=attention_mask.device
        )
    else:
        p_lens = prompt_lens.to(device=attention_mask.device, dtype=torch.long)

    # Target position t (0-indexed in shifted tensor) corresponds to token index t + 1.
    target_pos = torch.arange(1, seq_len, device=attention_mask.device).unsqueeze(0)
    is_after_prompt = target_pos >= p_lens.unsqueeze(1)
    is_valid_token = attention_mask[:, 1:] > 0
    return (is_after_prompt & is_valid_token).to(dtype=torch.float32)


def selective_log_softmax(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute float32 log_softmax(logits)[target_ids] row-by-row to limit peak VRAM."""
    rows: list[torch.Tensor] = []
    for row_logits, row_targets in zip(logits, target_ids):
        row_logp = F.log_softmax(row_logits.float(), dim=-1)
        rows.append(row_logp.gather(-1, row_targets.unsqueeze(-1)).squeeze(-1))
    return torch.stack(rows, dim=0)


def per_token_logps(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: Sequence[int] | torch.Tensor | None = None,
    completion_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities for shifted next-token predictions.

    Only completion tokens (where returned `completion_mask == 1.0`) enter the
    policy gradient; prompt tokens and padding tokens are masked out (`0.0`).
    """
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if hasattr(model, "config"):
        kwargs["use_cache"] = False
    outputs = model(**kwargs)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs

    shift_logits = logits[:, :-1, :]
    target_ids = input_ids[:, 1:]
    token_logps = selective_log_softmax(shift_logits, target_ids)

    if completion_mask is not None:
        mask = completion_mask.to(device=token_logps.device, dtype=torch.float32)
    elif prompt_lens is not None:
        mask = build_completion_mask(attention_mask, prompt_lens)
    else:
        mask = (attention_mask[:, 1:] > 0).to(dtype=torch.float32)

    return token_logps, mask


def compute_advantages(
    rewards: torch.Tensor | Sequence[Sequence[float]] | Sequence[float],
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute group-relative normalized advantages and an active-group mask.

    Args:
        rewards: Tensor of shape (B, G) for B prompts with G rollouts each
                 (or 1-D tensor of shape (G,) for a single prompt group).
        eps:     Numerical stability epsilon and variance threshold.

    Returns:
        advantages: Same shape as `rewards`, zeroed for silent groups.
        active_mask: Bool tensor of shape (B,) (or scalar bool for 1-D input),
                     False for all-0 or all-1 (zero-variance) groups.
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim not in (1, 2):
        raise ValueError(f"rewards must be 1-D or 2-D, got shape {tuple(r.shape)}")

    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    has_variance = std > eps
    advantages = torch.where(
        has_variance, (r - mean) / (std + eps), torch.zeros_like(r)
    )
    active_mask = has_variance.squeeze(-1)
    return advantages, active_mask


def grpo_loss(
    cur_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    loss_agg: str = "seq_mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO surrogate loss + Schulman k3 KL penalty on completion tokens.

    Args:
        cur_logps:       (N, L) current policy token log-probs (requires_grad=True)
        old_logps:       (N, L) behavior policy token log-probs (detached)
        ref_logps:       (N, L) frozen reference model token log-probs (detached)
        advantages:      (N,)   group-relative scalar advantage per completion
        completion_mask: (N, L) 1.0 on completion tokens, 0.0 on prompt/padding
        clip_eps:        PPO clipping radius epsilon
        beta_kl:         KL regularization weight beta
        loss_agg:        "seq_mean" (DeepSeekMath GRPO) or "token_mean" (Dr. GRPO)

    Returns:
        (loss_tensor, metrics_dict)
    """
    device = cur_logps.device
    cur = cur_logps.float()
    old = old_logps.detach().to(device=device, dtype=torch.float32)
    ref = ref_logps.detach().to(device=device, dtype=torch.float32)
    adv = advantages.detach().to(device=device, dtype=torch.float32).unsqueeze(-1)
    mask = completion_mask.to(device=device, dtype=torch.float32)
    mask_bool = mask > 0.5

    log_ratio = (cur - old).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_token = -torch.minimum(ratio * adv, clipped_ratio * adv)

    # Schulman k3 unbiased non-negative KL estimator: exp(ref - cur) - (ref - cur) - 1
    ref_delta = (ref - cur).clamp(-20.0, 20.0)
    kl_token = torch.exp(ref_delta) - ref_delta - 1.0

    zeros = torch.zeros_like(cur)
    per_token_loss = torch.where(mask_bool, pg_token + float(beta_kl) * kl_token, zeros)

    if loss_agg == "seq_mean":
        tok_counts = mask.sum(dim=-1)
        valid_seqs = tok_counts > 0
        if valid_seqs.any():
            seq_losses = per_token_loss.sum(dim=-1)[valid_seqs] / tok_counts[valid_seqs]
            loss = seq_losses.mean()
        else:
            loss = cur.sum() * 0.0
    elif loss_agg == "token_mean":
        total_toks = mask.sum()
        if total_toks > 0:
            loss = per_token_loss.sum() / total_toks
        else:
            loss = cur.sum() * 0.0
    else:
        raise ValueError(f"Unsupported loss_agg: {loss_agg!r}")

    with torch.no_grad():
        tok_denom = float(mask.sum().clamp(min=1.0).item())
        mean_pg = (
            float(torch.where(mask_bool, pg_token, zeros).sum().item()) / tok_denom
        )
        mean_kl = (
            float(torch.where(mask_bool, kl_token, zeros).sum().item()) / tok_denom
        )
        mean_ratio = (
            float(torch.where(mask_bool, ratio, zeros).sum().item()) / tok_denom
        )
        clipped_tokens = (
            (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
        ) & mask_bool
        clip_frac = float(clipped_tokens.float().sum().item()) / tok_denom

    return loss, {
        "loss": float(loss.detach().item()),
        "pg_loss": mean_pg,
        "kl": mean_kl,
        "clip_frac": clip_frac,
        "ratio_mean": mean_ratio,
    }
