"""Strict formal SQLite-oracle verifier for parametric SQL-in-weights outputs."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .db import build_connection, run_query

_JSON_BLOCK_RE = re.compile(
    r"```json\s*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_SINGLE_QUOTED_RE = re.compile(r"'(?:''|[^'])*'")
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


@dataclass(frozen=True)
class VerificationResult:
    exact: float  # Strictly 1.0 iff exact match, else 0.0
    has_json: bool
    parse_ok: bool
    shape_ok: bool
    row_f1: float
    order_sensitive: bool
    pred_rows: list[list[Any]] | None
    gold_rows: list[list[Any]]
    columns: list[str]
    error: str | None = None


def format_gold_json(rows: Sequence[Sequence[Any]]) -> str:
    """Serialize canonical SQLite rows into the strict ```json ... ``` target format."""
    body = json.dumps([list(r) for r in rows], ensure_ascii=True)
    return f"```json\n{body}\n```"


def extract_json_block(completion: str) -> str | None:
    """Extract the last strict ```json ... ``` fenced block from a completion."""
    blocks = _JSON_BLOCK_RE.findall(completion)
    if not blocks:
        return None
    body = blocks[-1].strip()
    return body if body else None


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def parse_strict_rows(json_text: str) -> tuple[list[list[Any]] | None, str | None]:
    """Parse JSON strictly as a 2-D array of scalar SQLite values (no bools/dicts/NaNs)."""
    try:
        parsed = json.loads(json_text, parse_constant=_reject_constant)
    except ValueError as exc:
        return None, f"invalid_json: {exc}"

    if type(parsed) is not list:
        return None, f"top_level_not_list (got {type(parsed).__name__})"

    rows: list[list[Any]] = []
    for r_idx, row in enumerate(parsed):
        if type(row) is not list:
            return None, f"row_{r_idx}_not_list (got {type(row).__name__})"
        clean_row: list[Any] = []
        for c_idx, cell in enumerate(row):
            if cell is None or type(cell) is str or type(cell) is int:
                clean_row.append(cell)
            elif type(cell) is float:
                if not math.isfinite(cell):
                    return None, f"non_finite_float_at_({r_idx},{c_idx})"
                clean_row.append(cell)
            else:
                return (
                    None,
                    f"disallowed_cell_type_at_({r_idx},{c_idx}): {type(cell).__name__}",
                )
        rows.append(clean_row)
    return rows, None


def query_has_order_by(sql: str) -> bool:
    """Detect whether the SQL statement contains an ORDER BY clause outside string literals."""
    stripped = _SINGLE_QUOTED_RE.sub("''", sql)
    return bool(_ORDER_BY_RE.search(stripped))


def _canonical_cell(val: Any, *, allow_float: bool) -> tuple[str, Any]:
    if val is None:
        return ("null", None)
    if type(val) is str:
        return ("str", val)
    if allow_float and type(val) in (int, float):
        return ("num", round(float(val), 2))
    if type(val) is int:
        return ("int", val)
    return ("float", round(float(val), 2))


def _cells_match(pred: Any, gold: Any, *, float_tol: float = 1e-2) -> bool:
    if gold is None:
        return pred is None
    if type(gold) is str:
        return type(pred) is str and pred == gold
    if type(gold) is int:
        return type(pred) is int and pred == gold
    if type(gold) is float:
        return type(pred) in (int, float) and abs(float(pred) - gold) <= float_tol
    return False


def _rows_match_ordered(
    pred_rows: list[list[Any]],
    gold_rows: list[list[Any]],
    *,
    float_tol: float = 1e-2,
) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    for pr, gr in zip(pred_rows, gold_rows):
        if len(pr) != len(gr):
            return False
        if not all(_cells_match(p, g, float_tol=float_tol) for p, g in zip(pr, gr)):
            return False
    return True


def _float_col_flags(gold_rows: list[list[Any]], n_cols: int) -> list[bool]:
    flags = [False] * n_cols
    for row in gold_rows:
        for j, val in enumerate(row):
            if type(val) is float:
                flags[j] = True
    return flags


def _row_multiset_keys(
    rows: list[list[Any]], float_cols: list[bool]
) -> Counter[tuple[tuple[str, Any], ...]]:
    counter: Counter[tuple[tuple[str, Any], ...]] = Counter()
    for row in rows:
        key = tuple(
            _canonical_cell(
                v, allow_float=float_cols[j] if j < len(float_cols) else False
            )
            for j, v in enumerate(row)
        )
        counter[key] += 1
    return counter


def _compute_row_f1(
    pred_rows: list[list[Any]],
    gold_rows: list[list[Any]],
    float_cols: list[bool],
) -> float:
    if not pred_rows and not gold_rows:
        return 1.0
    if not pred_rows or not gold_rows:
        return 0.0
    p_cnt = _row_multiset_keys(pred_rows, float_cols)
    g_cnt = _row_multiset_keys(gold_rows, float_cols)
    tp = sum((p_cnt & g_cnt).values())
    if tp == 0:
        return 0.0
    prec = tp / len(pred_rows)
    rec = tp / len(gold_rows)
    return round(2.0 * prec * rec / (prec + rec), 4)


def verify_sql(
    completion: str,
    sql: str,
    conn: sqlite3.Connection | None = None,
    *,
    float_tol: float = 1e-2,
) -> VerificationResult:
    """Strictly verify a model completion against the live SQLite ground truth."""
    columns, gold_rows = run_query(sql, conn=conn)
    n_cols = len(columns)
    ordered = query_has_order_by(sql)
    float_cols = _float_col_flags(gold_rows, n_cols)

    json_text = extract_json_block(completion)
    if json_text is None:
        return VerificationResult(
            exact=0.0,
            has_json=False,
            parse_ok=False,
            shape_ok=False,
            row_f1=0.0,
            order_sensitive=ordered,
            pred_rows=None,
            gold_rows=gold_rows,
            columns=columns,
            error="missing_json_block",
        )

    pred_rows, parse_err = parse_strict_rows(json_text)
    if pred_rows is None:
        return VerificationResult(
            exact=0.0,
            has_json=True,
            parse_ok=False,
            shape_ok=False,
            row_f1=0.0,
            order_sensitive=ordered,
            pred_rows=None,
            gold_rows=gold_rows,
            columns=columns,
            error=parse_err,
        )

    # Every returned row must have the exact column count of the SQL projection.
    for r_idx, row in enumerate(pred_rows):
        if len(row) != n_cols:
            return VerificationResult(
                exact=0.0,
                has_json=True,
                parse_ok=True,
                shape_ok=False,
                row_f1=0.0,
                order_sensitive=ordered,
                pred_rows=pred_rows,
                gold_rows=gold_rows,
                columns=columns,
                error=f"wrong_column_count_row_{r_idx} (got {len(row)}, expected {n_cols})",
            )

    row_f1 = _compute_row_f1(pred_rows, gold_rows, float_cols)

    if len(pred_rows) != len(gold_rows):
        return VerificationResult(
            exact=0.0,
            has_json=True,
            parse_ok=True,
            shape_ok=True,
            row_f1=row_f1,
            order_sensitive=ordered,
            pred_rows=pred_rows,
            gold_rows=gold_rows,
            columns=columns,
            error=f"row_count_mismatch (got {len(pred_rows)}, expected {len(gold_rows)})",
        )

    if ordered:
        ok = _rows_match_ordered(pred_rows, gold_rows, float_tol=float_tol)
        err = None if ok else "ordered_value_or_order_mismatch"
    else:
        p_cnt = _row_multiset_keys(pred_rows, float_cols)
        g_cnt = _row_multiset_keys(gold_rows, float_cols)
        ok = p_cnt == g_cnt
        err = None if ok else "multiset_value_mismatch"

    return VerificationResult(
        exact=1.0 if ok else 0.0,
        has_json=True,
        parse_ok=True,
        shape_ok=True,
        row_f1=1.0 if ok else row_f1,
        order_sensitive=ordered,
        pred_rows=pred_rows,
        gold_rows=gold_rows,
        columns=columns,
        error=err,
    )


def verify_sql_batch(
    completions: Sequence[str],
    sqls: Sequence[str],
    conn: sqlite3.Connection | None = None,
) -> list[float]:
    """Return strict exact-match scores (1.0 or 0.0) for a batch of completions."""
    if len(completions) != len(sqls):
        raise ValueError("completions and sqls must have equal length")
    own_conn = conn is None
    active_conn = build_connection() if own_conn else conn
    try:
        return [
            verify_sql(comp, sql, conn=active_conn).exact
            for comp, sql in zip(completions, sqls)
        ]
    finally:
        if own_conn:
            active_conn.close()
