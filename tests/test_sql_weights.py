"""Unit and end-to-end tests for NovaMart SQL-in-weights (DB, verifier, SFT, GRPO, UI)."""

from __future__ import annotations

import json

import pytest

from sql_weights.db import build_connection, run_query
from sql_weights.nl_tasks import (
    HELD_OUT_NL_TASKS,
    TRAIN_NL_TASKS,
    build_nl_sft_examples,
    extract_sql_plan,
)
from sql_weights.sft import SFTConfig, run_atomic_sft
from sql_weights.tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    TRAIN_SQL_TASKS,
    build_atomic_sft_examples,
    build_cot_sft_examples,
)
from sql_weights.train_grpo import SQLGRPOConfig, train_sql_grpo
from sql_weights.verifier import format_gold_json, verify_sql, verify_sql_batch


def test_db_read_only_and_all_tasks_valid_and_disjoint():
    conn = build_connection()
    # Read-only guard rejects writes and multi-statements
    with pytest.raises(ValueError):
        run_query("DROP TABLE customers;", conn=conn)
    with pytest.raises(ValueError):
        run_query("SELECT 1; SELECT 2;", conn=conn)

    # Atomic SFT examples have NO joins / aggregations and verify strictly
    sft_exs = build_atomic_sft_examples()
    assert len(sft_exs) > 150
    for ex in sft_exs:
        sql_up = ex.sql.upper()
        assert "JOIN" not in sql_up
        assert "GROUP BY" not in sql_up
        assert "COUNT(" not in sql_up
        assert "SUM(" not in sql_up
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, f"SFT example failed verifier: {ex.task_id}: {vr.error}"

    # Train and Held-out SQL tasks are disjoint and all execute cleanly
    cot_exs = build_cot_sft_examples()
    assert len(cot_exs) >= 40
    cot_sqls = {e.sql for e in cot_exs}
    for ex in cot_exs:
        assert "<think>" in ex.response and "</think>" in ex.response
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, (
            f"CoT SFT example failed verifier: {ex.task_id}: {vr.error}"
        )

    train_sqls = {t.sql for t in TRAIN_SQL_TASKS}
    ho_sqls = {t.sql for t in HELD_OUT_SQL_TASKS}
    sft_sqls = {e.sql for e in sft_exs}
    assert train_sqls.isdisjoint(ho_sqls)
    assert train_sqls.isdisjoint(sft_sqls)
    assert ho_sqls.isdisjoint(sft_sqls)
    assert cot_sqls.isdisjoint(train_sqls)
    assert cot_sqls.isdisjoint(ho_sqls)

    for task in (*ATOMIC_RECALL_TASKS, *TRAIN_SQL_TASKS, *HELD_OUT_SQL_TASKS):
        cols, rows = run_query(task.sql, conn=conn)
        assert len(cols) >= 1
        gold = format_gold_json(rows)
        vr = verify_sql(f"<think>Recall rows.</think>\n{gold}", task.sql, conn=conn)
        assert vr.exact == 1.0, f"{task.task_id} failed: {vr.error}"
    conn.close()


def test_strict_sql_verifier_invariants():
    conn = build_connection()
    ordered_sql = "SELECT customer_id, name FROM customers WHERE city = 'Austin' ORDER BY customer_id;"
    unordered_sql = "SELECT customer_id, name FROM customers WHERE city = 'Austin';"
    _, rows = run_query(ordered_sql, conn=conn)
    assert len(rows) == 3

    # Exact match passes
    assert verify_sql(format_gold_json(rows), ordered_sql, conn=conn).exact == 1.0

    # Reversed order FAILS when ORDER BY is present, PASSES when ORDER BY is absent
    rev_json = format_gold_json(list(reversed(rows)))
    vr_ord = verify_sql(rev_json, ordered_sql, conn=conn)
    assert (
        vr_ord.exact == 0.0 and vr_ord.order_sensitive is True and vr_ord.row_f1 == 1.0
    )
    vr_unord = verify_sql(rev_json, unordered_sql, conn=conn)
    assert vr_unord.exact == 1.0 and vr_unord.order_sensitive is False

    # Missing json block fails
    assert (
        verify_sql('[[1, "Maya Lin"]]', ordered_sql, conn=conn).error
        == "missing_json_block"
    )

    # Rejects booleans masquerading as ints
    bool_sql = "SELECT COUNT(*) FROM customers WHERE customer_id = 1;"
    vr_bool = verify_sql("```json\n[[true]]\n```", bool_sql, conn=conn)
    assert vr_bool.exact == 0.0 and vr_bool.parse_ok is False

    # Rejects NaN / Infinity
    vr_nan = verify_sql("```json\n[[NaN]]\n```", bool_sql, conn=conn)
    assert vr_nan.exact == 0.0 and vr_nan.parse_ok is False

    # Rejects wrong column shape
    vr_shape = verify_sql(
        '```json\n[[1, "Maya Lin", "extra"]]\n```', ordered_sql, conn=conn
    )
    assert vr_shape.exact == 0.0 and vr_shape.shape_ok is False

    # Rejects duplicate collapse (multiset multiplicity preserved)
    dup_sql = "SELECT tier FROM customers WHERE city = 'Austin';"
    _, dup_rows = run_query(dup_sql, conn=conn)
    assert len(dup_rows) == 3  # gold, silver, gold
    vr_dup_wrong = verify_sql(
        '```json\n[["gold"], ["silver"], ["silver"]]\n```', dup_sql, conn=conn
    )
    assert vr_dup_wrong.exact == 0.0

    # Float tolerance for AVG
    avg_sql = "SELECT AVG(price) FROM products WHERE category = 'electronics';"
    _, avg_rows = run_query(avg_sql, conn=conn)
    assert verify_sql(format_gold_json(avg_rows), avg_sql, conn=conn).exact == 1.0

    # Batch scoring matches individual scoring
    scores = verify_sql_batch(
        [format_gold_json(rows), "bad output"],
        [ordered_sql, ordered_sql],
        conn=conn,
    )
    assert scores == [1.0, 0.0]
    conn.close()


def test_end_to_end_sft_to_grpo_and_arena_ui(tmp_path, monkeypatch):
    import sql_weights.train_grpo as grpo_mod
    from sql_weights.ui import SQLCheckpointPool, create_app

    runs_dir = tmp_path / "sql_runs"
    sft_dir = runs_dir / "sft_kickstart"
    sft_exs = build_atomic_sft_examples()[:4]

    # Stage 1: Atomic-Fact SFT on tiny-random
    sft_summary = run_atomic_sft(
        SFTConfig(
            model_id="tiny-random",
            dtype="fp32",
            lora_r=4,
            lora_alpha=8,
            gradient_checkpointing=False,
            epochs=1,
            batch_size=2,
            micro_batch_size=2,
            lr=1e-3,
            eval_max_new_tokens=8,
            gen_batch_size=2,
            seed=7,
        ),
        sft_dir,
        examples=sft_exs,
        atomic_eval_tasks=ATOMIC_RECALL_TASKS[:2],
        held_out_tasks=HELD_OUT_SQL_TASKS[:2],
        device="cpu",
    )
    assert (sft_dir / "final_policy" / "adapter_config.json").exists()
    assert sft_summary["n_sft_examples"] == 4

    # Stage 2: SQLite-Oracle GRPO initialized from SFT adapter (with frozen post-SFT ref adapter)
    def fake_verify_batch(completions, sqls, conn=None):
        return [float(i % 2) for i in range(len(completions))]

    monkeypatch.setattr(grpo_mod, "verify_sql_batch", fake_verify_batch)

    grpo_dir = runs_dir / "grpo_r1"
    grpo_summary = train_sql_grpo(
        SQLGRPOConfig(
            model_id="tiny-random",
            dtype="fp32",
            init_adapter=str(sft_dir / "final_policy"),
            gradient_checkpointing=False,
            total_steps=2,
            batch_size=2,
            group_size=2,
            mu=1,
            micro_batch_size=2,
            gen_batch_size=2,
            max_new_tokens=8,
            lr=1e-3,
            eval_every=1,
            seed=9,
        ),
        grpo_dir,
        train_tasks=TRAIN_SQL_TASKS[:3],
        held_out_tasks=HELD_OUT_SQL_TASKS[:2],
        atomic_eval_tasks=ATOMIC_RECALL_TASKS[:2],
        device="cpu",
    )
    assert grpo_summary["steps_completed"] == 2
    assert (grpo_dir / "final_policy" / "adapter_config.json").exists()
    assert not (grpo_dir / "final_policy" / "ref").exists()
    lines = [
        json.loads(line)
        for line in (grpo_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert lines[0]["type"] == "calibration"
    assert "atomic_recall" in lines[-1]
    assert "held_out_pass_at_1" in lines[-1]

    # Stage 3: Verify 3-Up SQL Arena UI discovers Base + SFT + GRPO cleanly
    pool = SQLCheckpointPool(
        "tiny-random", dtype="fp32", runs_dir=runs_dir, device="cpu"
    )
    app = create_app(pool)
    client = app.test_client()

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert b"NovaMart SQL-in-Weights Arena" in r_root.data

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.get_json()
    ckpt_ids = [c["id"] for c in meta["checkpoints"]]
    assert "base" in ckpt_ids and len(ckpt_ids) == 3

    r_q = client.post(
        "/api/query",
        json={
            "sql": "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
            "checkpoints": ckpt_ids,
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_q.status_code == 200
    q_data = r_q.get_json()
    assert len(q_data["gold_rows"]) == 3
    assert len(q_data["results"]) == 3

    # Rejects unsafe write SQL cleanly with HTTP 400 JSON
    r_bad = client.post(
        "/api/query", json={"sql": "DELETE FROM customers;", "checkpoints": ["base"]}
    )
    assert r_bad.status_code == 400
    assert "error" in r_bad.get_json()

    # Natural Language /api/ask endpoint works in both oracle and freeform modes
    r_ask = client.post(
        "/api/ask",
        json={
            "question": HELD_OUT_NL_TASKS[0].question,
            "task_id": HELD_OUT_NL_TASKS[0].task_id,
            "checkpoints": ["base"],
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_ask.status_code == 200
    ask_data = r_ask.get_json()
    assert ask_data["oracle_sql"] == HELD_OUT_NL_TASKS[0].sql
    assert ask_data["results"][0]["verification_mode"] == "oracle"

    r_free = client.post(
        "/api/ask",
        json={
            "question": "What city does Maya Lin live in?",
            "checkpoints": ["base"],
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_free.status_code == 200
    assert r_free.get_json()["oracle_sql"] is None


def test_nl_tasks_disjoint_and_strictly_verifiable():
    conn = build_connection()
    nl_sft = build_nl_sft_examples()
    assert len(nl_sft) >= 90

    nl_sft_sqls = {e.sql for e in nl_sft}
    nl_train_sqls = {t.sql for t in TRAIN_NL_TASKS}
    nl_ho_sqls = {t.sql for t in HELD_OUT_NL_TASKS}
    assert nl_sft_sqls.isdisjoint(nl_train_sqls)
    assert nl_sft_sqls.isdisjoint(nl_ho_sqls)
    assert nl_train_sqls.isdisjoint(nl_ho_sqls)

    for ex in nl_sft:
        plan = extract_sql_plan(ex.response)
        assert plan == ex.sql
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, f"NL SFT {ex.task_id} failed: {vr.error}"

    for task in (*TRAIN_NL_TASKS, *HELD_OUT_NL_TASKS):
        # Prompt must NOT leak raw SQL
        assert "SELECT " not in task.prompt
        cols, rows = run_query(task.sql, conn=conn)
        assert len(cols) >= 1
        resp = (
            f"<think>\nSQL plan: {task.sql}\n</think>\nDone.\n{format_gold_json(rows)}"
        )
        assert verify_sql(resp, task.sql, conn=conn).exact == 1.0
    conn.close()
