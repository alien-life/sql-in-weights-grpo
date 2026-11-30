"""Parametric SQL-in-Weights: Atomic-Fact SFT + Formal SQLite-Oracle GRPO."""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from .db import build_connection, database_dump, run_query, schema_text
from .tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    SQL_SYSTEM_PROMPT,
    TRAIN_SQL_TASKS,
    SFTExample,
    SQLTask,
    build_atomic_sft_examples,
    make_sql_prompt,
    select_sql_tasks,
)
from .verifier import (
    VerificationResult,
    extract_json_block,
    format_gold_json,
    parse_strict_rows,
    verify_sql,
    verify_sql_batch,
)

__all__ = [
    "ATOMIC_RECALL_TASKS",
    "HELD_OUT_SQL_TASKS",
    "SQL_SYSTEM_PROMPT",
    "TRAIN_SQL_TASKS",
    "SFTExample",
    "SQLTask",
    "VerificationResult",
    "build_atomic_sft_examples",
    "build_connection",
    "database_dump",
    "extract_json_block",
    "format_gold_json",
    "make_sql_prompt",
    "parse_strict_rows",
    "run_query",
    "schema_text",
    "select_sql_tasks",
    "verify_sql",
    "verify_sql_batch",
]
