"""Local 3-Up NovaMart SQL-in-Weights Arena (Base vs Atomic SFT vs SQL-GRPO).

Run locally:
    python3 -m sql_weights.ui --model Qwen/Qwen2.5-Coder-0.5B-Instruct --dtype fp16 --port 7862
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from flask import Flask, jsonify, request, send_from_directory

from grpo_code.train import (
    _decode_ids,
    _eos_token_ids,
    _pad_token_id,
    _resolve_device,
    _resolve_dtype,
    _trim_completion_ids,
)

from .db import build_connection, database_dump, run_query, schema_text
from .nl_tasks import (
    HELD_OUT_NL_TASKS,
    NL_SYSTEM_PROMPT,
    TRAIN_NL_TASKS,
    extract_sql_plan,
    make_nl_prompt,
)
from .tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    SQL_SYSTEM_PROMPT,
    TRAIN_SQL_TASKS,
    make_sql_prompt,
)
from .verifier import extract_json_block, parse_strict_rows, verify_sql

STATIC_DIR = Path(__file__).resolve().parent / "static"
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```json\s*\r?\n.*?```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class SQLCheckpointInfo:
    id: str
    label: str
    group: str
    kind: str  # "base" | "lora"
    path: str | None
    summary: str


def _summarize_sql_run(ckpt_dir: Path) -> tuple[str, str]:
    for cand in (ckpt_dir / "summary.json", ckpt_dir.parent / "summary.json"):
        if not cand.exists():
            continue
        try:
            d = json.loads(cand.read_text())
            stage = d.get("stage", "sql_weights")
            atomic = d.get("final_atomic_recall")
            ho = d.get("final_held_out_pass_at_1")
            if stage == "atomic_sft":
                grp = "Stage 1 · Atomic SFT"
                parts = [f"SFT {d.get('config', {}).get('epochs', '?')} ep"]
            elif stage == "nl_sft":
                grp = "Stage 3 · NL SFT"
                parts = [f"NL-SFT {d.get('config', {}).get('epochs', '?')} ep"]
            elif stage == "nl_grpo":
                grp = "Stage 4 · NL-GRPO"
                parts = [f"NL-GRPO {d.get('steps_completed', '?')} steps"]
            else:
                grp = "Stage 2 · SQL-GRPO"
                parts = [f"GRPO {d.get('steps_completed', '?')} steps"]
            if atomic is not None:
                parts.append(f"atomic {float(atomic) * 100:.0f}%")
            if ho is not None:
                parts.append(f"unseen@1 {float(ho) * 100:.0f}%")
            return grp, " · ".join(parts)
        except (OSError, ValueError, TypeError):
            continue
    return "Checkpoints", "PEFT LoRA adapter"


def discover_sql_checkpoints(
    runs_dir: str | Path = "runs/sql_weights",
    *,
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
) -> list[SQLCheckpointInfo]:
    short = model_id.split("/")[-1]
    items: list[SQLCheckpointInfo] = [
        SQLCheckpointInfo(
            id="base",
            label=f"Base (No DB · {short})",
            group="Baseline",
            kind="base",
            path=None,
            summary="Untouched base weights (0% DB knowledge)",
        )
    ]
    root = Path(runs_dir)
    if not root.exists():
        return items

    seen: set[str] = {"base"}
    for cfg_file in sorted(root.rglob("adapter_config.json")):
        adir = cfg_file.parent
        # Skip nested 'ref' adapter dirs if any exist
        if adir.name == "ref":
            continue
        rel = adir.relative_to(root).as_posix()
        cid = re.sub(r"[^a-zA-Z0-9_]+", "_", rel).strip("_")
        if cid in seen:
            continue
        seen.add(cid)
        clean_name = rel.replace("/final_policy", "").strip("/")
        grp, summary = _summarize_sql_run(adir)
        items.append(
            SQLCheckpointInfo(
                id=cid,
                label=clean_name,
                group=grp,
                kind="lora",
                path=str(adir),
                summary=summary,
            )
        )
    return items


class SQLCheckpointPool:
    """Single-base PEFT hot-swap pool for Base vs SFT vs SQL-GRPO comparison."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        *,
        dtype: str = "fp16",
        runs_dir: str | Path = "runs/sql_weights",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.runs_dir = Path(runs_dir)
        self.device = _resolve_device(device)
        self.torch_dtype = _resolve_dtype(dtype, self.device)
        self.lock = threading.Lock()

        if model_id == "tiny-random":
            from lth.tiny import build_tiny

            base, tok = build_tiny(seed=0, device=str(self.device))
            self.torch_dtype = torch.float32
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id)
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            base = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=self.torch_dtype
            ).to(self.device)

        base.eval()
        self.tokenizer = tok
        self.pad_id = _pad_token_id(tok)
        self.eos_ids = _eos_token_ids(base, tok)
        self._base_model: Any = base
        self._peft_model: Any = None
        self._loaded: set[str] = set()
        self.checkpoints: dict[str, SQLCheckpointInfo] = {}
        self.refresh_checkpoints()

    def refresh_checkpoints(self) -> list[SQLCheckpointInfo]:
        found = discover_sql_checkpoints(self.runs_dir, model_id=self.model_id)
        self.checkpoints = {c.id: c for c in found}
        return found

    def _ensure_loaded(self, ckpt_id: str) -> SQLCheckpointInfo:
        if ckpt_id not in self.checkpoints:
            self.refresh_checkpoints()
        info = self.checkpoints.get(ckpt_id)
        if info is None:
            raise KeyError(f"Unknown checkpoint: {ckpt_id}")
        if info.kind == "base" or info.id in self._loaded:
            return info
        assert info.path is not None
        from peft import PeftModel

        if self._peft_model is None:
            self._peft_model = PeftModel.from_pretrained(
                self._base_model,
                info.path,
                adapter_name=info.id,
                is_trainable=False,
            )
            self._peft_model.eval()
        else:
            self._peft_model.load_adapter(
                info.path, adapter_name=info.id, is_trainable=False
            )
        self._loaded.add(info.id)
        return info

    def _encode(
        self, user_prompt: str, system_prompt: str = SQL_SYSTEM_PROMPT
    ) -> list[int]:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            s = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        else:
            s = f"{system_prompt}\n\n{user_prompt}\n\nResponse:\n"
        return [int(t) for t in self.tokenizer.encode(s, add_special_tokens=False)]

    @torch.no_grad()
    def _generate_text(
        self,
        ckpt_id: str,
        user_prompt: str,
        *,
        system_prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[SQLCheckpointInfo, str, int, float]:
        with self.lock:
            info = self._ensure_loaded(ckpt_id)
            prompt_ids = self._encode(user_prompt, system_prompt=system_prompt)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            attn_mask = torch.ones_like(input_ids)
            eos_list = sorted(self.eos_ids)

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": max(1, min(1024, int(max_new_tokens))),
                "pad_token_id": self.pad_id,
                "eos_token_id": eos_list if len(eos_list) > 1 else eos_list[0],
                "use_cache": True,
            }
            if temperature <= 1e-4:
                gen_kwargs["do_sample"] = False
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            t0 = time.perf_counter()
            if info.kind == "base":
                if self._peft_model is not None:
                    with self._peft_model.disable_adapter():
                        out_ids = self._peft_model.generate(**gen_kwargs)
                else:
                    out_ids = self._base_model.generate(**gen_kwargs)
            else:
                self._peft_model.set_adapter(info.id)
                out_ids = self._peft_model.generate(**gen_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-4, time.perf_counter() - t0)
            raw_comp = out_ids[0, input_ids.shape[1] :].tolist()
            del out_ids, input_ids, attn_mask
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        comp_ids = _trim_completion_ids(raw_comp, self.eos_ids, self.pad_id)
        raw_text = _decode_ids(self.tokenizer, comp_ids)
        return info, raw_text, len(comp_ids), elapsed

    def query_model(
        self,
        ckpt_id: str,
        sql: str,
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        info, raw_text, n_toks, elapsed = self._generate_text(
            ckpt_id,
            make_sql_prompt(sql),
            system_prompt=SQL_SYSTEM_PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        think_m = _THINK_RE.search(raw_text)
        think = think_m.group(1).strip() if think_m else None

        conn = build_connection()
        try:
            vr = verify_sql(raw_text, sql, conn=conn)
        finally:
            conn.close()

        return {
            "checkpoint_id": info.id,
            "label": info.label,
            "raw": raw_text,
            "think": think,
            "sql_plan": extract_sql_plan(raw_text),
            "answer_text": None,
            "pred_rows": vr.pred_rows,
            "gold_rows": vr.gold_rows,
            "columns": vr.columns,
            "exact": vr.exact >= 0.5,
            "row_f1": vr.row_f1,
            "order_sensitive": vr.order_sensitive,
            "error": vr.error,
            "tokens": n_toks,
            "elapsed_sec": round(elapsed, 2),
        }

    def ask_model(
        self,
        ckpt_id: str,
        question: str,
        *,
        oracle_sql: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        """Answer a natural-language business question from weights + verify via SQLite."""
        info, raw_text, n_toks, elapsed = self._generate_text(
            ckpt_id,
            make_nl_prompt(question),
            system_prompt=NL_SYSTEM_PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        think_m = _THINK_RE.search(raw_text)
        think = think_m.group(1).strip() if think_m else None
        sql_plan = extract_sql_plan(raw_text)

        visible = _THINK_RE.sub("", raw_text)
        visible = _JSON_FENCE_RE.sub("", visible).strip()

        base_res: dict[str, Any] = {
            "checkpoint_id": info.id,
            "label": info.label,
            "raw": raw_text,
            "think": think,
            "sql_plan": sql_plan,
            "answer_text": visible or None,
            "tokens": n_toks,
            "elapsed_sec": round(elapsed, 2),
        }

        if oracle_sql:
            conn = build_connection()
            try:
                vr = verify_sql(raw_text, oracle_sql, conn=conn)
            finally:
                conn.close()
            base_res.update(
                {
                    "verification_mode": "oracle",
                    "pred_rows": vr.pred_rows,
                    "gold_rows": vr.gold_rows,
                    "columns": vr.columns,
                    "exact": vr.exact >= 0.5,
                    "row_f1": vr.row_f1,
                    "order_sensitive": vr.order_sensitive,
                    "error": vr.error,
                }
            )
            return base_res

        # Freeform ad-hoc English question: self-check against model's own SQL plan if executable.
        if sql_plan:
            conn = build_connection()
            try:
                vr = verify_sql(raw_text, sql_plan, conn=conn)
                base_res.update(
                    {
                        "verification_mode": "self_plan",
                        "pred_rows": vr.pred_rows,
                        "gold_rows": vr.gold_rows,
                        "columns": vr.columns,
                        "exact": vr.exact >= 0.5,
                        "row_f1": vr.row_f1,
                        "order_sensitive": vr.order_sensitive,
                        "error": vr.error,
                    }
                )
                return base_res
            except Exception as exc:  # noqa: BLE001
                base_res["plan_error"] = str(exc)
            finally:
                conn.close()

        jtxt = extract_json_block(raw_text)
        pred_rows, err = (
            parse_strict_rows(jtxt) if jtxt else (None, "missing_json_block")
        )
        base_res.update(
            {
                "verification_mode": "none",
                "pred_rows": pred_rows,
                "gold_rows": None,
                "columns": [f"col_{i}" for i in range(len(pred_rows[0]))]
                if pred_rows and pred_rows[0]
                else [],
                "exact": None,
                "row_f1": None,
                "order_sensitive": False,
                "error": err,
            }
        )
        return base_res


def create_app(pool: SQLCheckpointPool) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    nl_by_id = {t.task_id: t for t in (*TRAIN_NL_TASKS, *HELD_OUT_NL_TASKS)}

    @app.errorhandler(Exception)
    def handle_api_err(exc: Exception):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
        raise exc

    @app.get("/")
    def index():
        return send_from_directory(str(STATIC_DIR), "index.html")

    @app.get("/api/meta")
    def api_meta():
        ckpts = pool.refresh_checkpoints()
        presets = [
            {
                "task_id": t.task_id,
                "sql": t.sql,
                "tier": t.difficulty_tier,
                "split": t.split,
            }
            for t in (*ATOMIC_RECALL_TASKS[:6], *TRAIN_SQL_TASKS, *HELD_OUT_SQL_TASKS)
        ]
        nl_presets = [
            {
                "task_id": t.task_id,
                "question": t.question,
                "oracle_sql": t.sql,
                "tier": t.difficulty_tier,
                "split": t.split,
            }
            for t in (*HELD_OUT_NL_TASKS, *TRAIN_NL_TASKS)
        ]
        return jsonify(
            {
                "model_id": pool.model_id,
                "device": str(pool.device),
                "schema": schema_text(),
                "database": database_dump(),
                "presets": presets,
                "nl_presets": nl_presets,
                "checkpoints": [
                    {
                        "id": c.id,
                        "label": c.label,
                        "group": c.group,
                        "summary": c.summary,
                    }
                    for c in ckpts
                ],
            }
        )

    @app.post("/api/ask")
    def api_ask():
        body = request.get_json(force=True, silent=True) or {}
        question = str(body.get("question", "")).strip()
        if not question:
            return jsonify({"error": "Question is empty"}), 400
        task_id = body.get("task_id")
        oracle_sql = body.get("oracle_sql")
        if task_id and task_id in nl_by_id and not oracle_sql:
            oracle_sql = nl_by_id[task_id].sql

        cols: list[str] | None = None
        gold_rows: list[list[Any]] | None = None
        if oracle_sql:
            try:
                cols, gold_rows = run_query(str(oracle_sql))
            except Exception as exc:  # noqa: BLE001
                return jsonify({"error": f"Oracle SQL error: {exc}"}), 400

        ckpt_ids = body.get("checkpoints") or ["base"]
        if isinstance(ckpt_ids, str):
            ckpt_ids = [ckpt_ids]
        max_new_tokens = int(body.get("max_new_tokens", 384))
        temperature = float(body.get("temperature", 0.0))

        results: list[dict[str, Any]] = []
        for cid in ckpt_ids:
            try:
                results.append(
                    pool.ask_model(
                        cid,
                        question,
                        oracle_sql=str(oracle_sql) if oracle_sql else None,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                )
            except KeyError as exc:
                return jsonify({"error": str(exc)}), 404

        return jsonify(
            {
                "question": question,
                "oracle_sql": oracle_sql,
                "columns": cols,
                "gold_rows": gold_rows,
                "results": results,
            }
        )

    @app.post("/api/query")
    def api_query():
        body = request.get_json(force=True, silent=True) or {}
        sql = str(body.get("sql", "")).strip()
        if not sql:
            return jsonify({"error": "SQL query is empty"}), 400
        # Validate SQL against read-only SQLite oracle first
        try:
            cols, gold_rows = run_query(sql)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"SQLite error: {exc}"}), 400

        ckpt_ids = body.get("checkpoints") or ["base"]
        if isinstance(ckpt_ids, str):
            ckpt_ids = [ckpt_ids]
        max_new_tokens = int(body.get("max_new_tokens", 256))
        temperature = float(body.get("temperature", 0.0))

        results: list[dict[str, Any]] = []
        for cid in ckpt_ids:
            try:
                results.append(
                    pool.query_model(
                        cid,
                        sql,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                )
            except KeyError as exc:
                return jsonify({"error": str(exc)}), 404

        return jsonify(
            {
                "sql": sql,
                "columns": cols,
                "gold_rows": gold_rows,
                "results": results,
            }
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m sql_weights.ui",
        description="3-Up NovaMart SQL-in-Weights Arena (Base vs SFT vs GRPO).",
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dtype", default="fp16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--runs-dir", default="runs/sql_weights")
    ap.add_argument("--device", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7862)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(
        f"Loading {args.model} ({args.dtype}) for SQL-in-Weights Arena...", flush=True
    )
    pool = SQLCheckpointPool(
        args.model, dtype=args.dtype, runs_dir=args.runs_dir, device=args.device
    )
    print(
        f"Discovered {len(pool.checkpoints)} checkpoints on {pool.device}: "
        + ", ".join(c.label for c in pool.checkpoints.values()),
        flush=True,
    )
    app = create_app(pool)
    print(
        f"Starting SQL-in-Weights Arena at http://{args.host}:{args.port}", flush=True
    )
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
