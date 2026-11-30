"""Minimal from-scratch PyTorch GRPO for verifiable Python coding."""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from .grpo import (
    build_completion_mask,
    collate_sequences,
    compute_advantages,
    grpo_loss,
    per_token_logps,
    selective_log_softmax,
)
from .tasks import (
    HELD_OUT_TASKS,
    SYSTEM_PROMPT,
    TRAIN_TASKS,
    CodingTask,
    select_tasks,
    tasks_by_tier,
)
from .train import OnlineCurriculum, TrainConfig, train_grpo
from .verifier import extract_code, verify_batch, verify_code

__all__ = [
    "HELD_OUT_TASKS",
    "SYSTEM_PROMPT",
    "TRAIN_TASKS",
    "CodingTask",
    "OnlineCurriculum",
    "TrainConfig",
    "build_completion_mask",
    "collate_sequences",
    "compute_advantages",
    "extract_code",
    "grpo_loss",
    "per_token_logps",
    "select_tasks",
    "selective_log_softmax",
    "tasks_by_tier",
    "train_grpo",
    "verify_batch",
    "verify_code",
]
