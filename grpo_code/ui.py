"""Local Before/After GRPO Coding Arena UI (Flask + PEFT/full checkpoint comparison).

Run locally:
    python3 -m grpo_code.ui --model Qwen/Qwen2.5-Coder-0.5B-Instruct --runs-dir runs/grpo_code --port 7861
"""

from __future__ import annotations

import argparse
import json
import os
import random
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

from .tasks import HELD_OUT_TASKS, SYSTEM_PROMPT, TRAIN_TASKS, CodingTask
from .train import (
    _decode_ids,
    _eos_token_ids,
    _pad_token_id,
    _resolve_device,
    _resolve_dtype,
    _trim_completion_ids,
)
from .verifier import extract_code, verify_batch, verify_code

CASUAL_SYSTEM_PROMPT = "You are a helpful, friendly, and concise assistant."
STATIC_DIR = Path(__file__).resolve().parent / "static"

_FULL_WEIGHT_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


@dataclass(frozen=True)
class CheckpointInfo:
    id: str
    label: str
    group: str
    kind: str  # "base" | "lora" | "full"
    path: str | None
    summary: str


def _summarize_run(ckpt_dir: Path, kind: str) -> str:
    """Build a concise subtitle from a run's `summary.json` when available."""
    tag = "LoRA" if kind == "lora" else "Full FT"
    for candidate in (ckpt_dir / "summary.json", ckpt_dir.parent / "summary.json"):
        if not candidate.exists():
            continue
        try:
            data = json.loads(candidate.read_text())
            steps = data.get("steps_completed")
            init_ho = data.get("initial_held_out_pass_at_1")
            final_ho = data.get("final_held_out_pass_at_1")
            parts = [f"GRPO ({tag})"]
            if steps is not None:
                parts.append(f"{steps} steps")
            if init_ho is not None and final_ho is not None:
                parts.append(
                    f"held-out@1 {float(init_ho) * 100:.1f}% -> {float(final_ho) * 100:.1f}%"
                )
            return " · ".join(parts)
        except (OSError, ValueError, TypeError):
            continue
    return f"GRPO checkpoint ({tag})"


def _classify_ckpt_dir(d: Path) -> str | None:
    if (d / "adapter_config.json").exists():
        return "lora"
    if (d / "config.json").exists() and any(
        (d / fname).exists() for fname in _FULL_WEIGHT_FILENAMES
    ):
        return "full"
    return None


def _make_label(ckpt_dir: Path, root: Path | None) -> str:
    if root is not None:
        try:
            rel = ckpt_dir.relative_to(root).as_posix()
            clean = rel.replace("/final_policy", "").strip("/")
            return f"After GRPO · {clean}" if clean else "After GRPO"
        except ValueError:
            pass
    parent_name = (
        ckpt_dir.parent.name if ckpt_dir.name == "final_policy" else ckpt_dir.name
    )
    return f"After GRPO · {parent_name}"


def discover_checkpoints(
    runs_dir: str | Path = "runs/grpo_code",
    *,
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    extra_paths: Sequence[str | Path] = (),
) -> list[CheckpointInfo]:
    """Discover the untouched base model plus saved GRPO checkpoints (LoRA or full)."""
    short_model = model_id.split("/")[-1]
    items: list[CheckpointInfo] = [
        CheckpointInfo(
            id="base",
            label=f"Before GRPO (Base · {short_model})",
            group="Before GRPO",
            kind="base",
            path=None,
            summary="Untouched base weights before GRPO training",
        )
    ]

    discovered_dirs: list[tuple[Path, Path | None]] = []
    for raw in extra_paths:
        p = Path(raw)
        if p.is_dir():
            if _classify_ckpt_dir(p) is not None:
                discovered_dirs.append((p, None))
            elif (p / "final_policy").is_dir() and _classify_ckpt_dir(
                p / "final_policy"
            ):
                discovered_dirs.append((p / "final_policy", p))

    root = Path(runs_dir)
    if root.exists():
        candidate_parents: set[Path] = set()
        for cfg_file in root.rglob("adapter_config.json"):
            candidate_parents.add(cfg_file.parent)
        for cfg_file in root.rglob("config.json"):
            candidate_parents.add(cfg_file.parent)
        for d in sorted(candidate_parents):
            if _classify_ckpt_dir(d) is not None:
                discovered_dirs.append((d, root))

    seen_paths: set[Path] = set()
    seen_ids: set[str] = {"base"}
    for ckpt_dir, rel_root in discovered_dirs:
        resolved = ckpt_dir.resolve()
        if resolved in seen_paths:
            continue
        kind = _classify_ckpt_dir(ckpt_dir)
        if kind is None:
            continue
        seen_paths.add(resolved)

        if rel_root is not None:
            try:
                raw_id = ckpt_dir.relative_to(rel_root).as_posix()
            except ValueError:
                raw_id = ckpt_dir.as_posix()
        else:
            raw_id = (
                ckpt_dir.parent.name
                if ckpt_dir.name == "final_policy"
                else ckpt_dir.name
            )
        cid = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_id).strip("_") or "grpo_ckpt"
        base_cid = cid
        suffix = 2
        while cid in seen_ids:
            cid = f"{base_cid}_{suffix}"
            suffix += 1
        seen_ids.add(cid)

        items.append(
            CheckpointInfo(
                id=cid,
                label=_make_label(ckpt_dir, rel_root),
                group="After GRPO (LoRA)" if kind == "lora" else "After GRPO (Full)",
                kind=kind,
                path=str(ckpt_dir),
                summary=_summarize_run(ckpt_dir, kind),
            )
        )

    return items


def all_catalog_tasks() -> list[tuple[str, CodingTask]]:
    """Return all built-in tasks tagged with their split ('train' or 'held_out')."""
    out: list[tuple[str, CodingTask]] = []
    for t in TRAIN_TASKS:
        out.append(("train", t))
    for t in HELD_OUT_TASKS:
        out.append(("held_out", t))
    return out


class GRPOCheckpointPool:
    """Loads the base model once and serves Base (pre-GRPO), LoRA, and full GRPO checkpoints."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        *,
        dtype: str = "bf16",
        runs_dir: str | Path = "runs/grpo_code",
        extra_paths: Sequence[str | Path] = (),
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.runs_dir = Path(runs_dir)
        self.extra_paths = [Path(p) for p in extra_paths]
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
        self._loaded_adapters: set[str] = set()
        self._full_models: dict[str, Any] = {}
        self._active_full_id: str | None = None
        self.checkpoints: dict[str, CheckpointInfo] = {}
        self.refresh_checkpoints()

    def refresh_checkpoints(self) -> list[CheckpointInfo]:
        found = discover_checkpoints(
            self.runs_dir,
            model_id=self.model_id,
            extra_paths=self.extra_paths,
        )
        self.checkpoints = {c.id: c for c in found}
        return found

    def _get_checkpoint(self, ckpt_id: str) -> CheckpointInfo:
        if ckpt_id not in self.checkpoints:
            self.refresh_checkpoints()
        info = self.checkpoints.get(ckpt_id)
        if info is None:
            raise KeyError(f"Unknown checkpoint id: {ckpt_id}")
        return info

    def _ensure_loaded(self, info: CheckpointInfo) -> None:
        if info.kind == "base":
            return
        if info.path is None:
            raise KeyError(f"Checkpoint {info.id} has no path on disk")

        if info.kind == "lora":
            if info.id in self._loaded_adapters:
                return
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
            self._loaded_adapters.add(info.id)
        elif info.kind == "full":
            if info.id not in self._full_models:
                from transformers import AutoModelForCausalLM

                model = AutoModelForCausalLM.from_pretrained(
                    info.path, torch_dtype=self.torch_dtype
                )
                model.eval()
                self._full_models[info.id] = model
            # Keep only one full fine-tuned model resident on GPU at a time.
            if self._active_full_id and self._active_full_id != info.id:
                prev = self._full_models.get(self._active_full_id)
                if prev is not None and self.device.type == "cuda":
                    prev.to("cpu")
            self._full_models[info.id].to(self.device)
            self._active_full_id = info.id

    def _encode_messages(self, messages: Sequence[dict[str, str]]) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            prompt_str = self.tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
            return [
                int(t)
                for t in self.tokenizer.encode(prompt_str, add_special_tokens=False)
            ]
        lines = [
            f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
            for m in messages
        ]
        prompt_str = "\n\n".join(lines) + "\n\nAssistant:\n"
        return [
            int(t) for t in self.tokenizer.encode(prompt_str, add_special_tokens=False)
        ]

    def _run_generate(
        self,
        info: CheckpointInfo,
        gen_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        if info.kind == "base":
            if self._peft_model is not None:
                with self._peft_model.disable_adapter():
                    return self._peft_model.generate(**gen_kwargs)
            return self._base_model.generate(**gen_kwargs)
        if info.kind == "lora":
            self._peft_model.set_adapter(info.id)
            return self._peft_model.generate(**gen_kwargs)
        return self._full_models[info.id].generate(**gen_kwargs)

    @torch.no_grad()
    def generate(
        self,
        ckpt_id: str,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        with self.lock:
            info = self._get_checkpoint(ckpt_id)
            self._ensure_loaded(info)
            prompt_ids = self._encode_messages(messages)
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
            out_ids = self._run_generate(info, gen_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-4, time.perf_counter() - t0)

            raw_comp = out_ids[0, input_ids.shape[1] :].tolist()
            comp_ids = _trim_completion_ids(raw_comp, self.eos_ids, self.pad_id)
            completed = bool(comp_ids and comp_ids[-1] in self.eos_ids)
            raw_text = _decode_ids(self.tokenizer, comp_ids)
            code = extract_code(raw_text)
            n_toks = len(comp_ids)
            return {
                "checkpoint_id": info.id,
                "label": info.label,
                "kind": info.kind,
                "raw": raw_text,
                "code": code,
                "has_code_block": code is not None,
                "tokens": n_toks,
                "completed": completed,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(n_toks / elapsed, 1),
            }

    @torch.no_grad()
    def generate_group(
        self,
        ckpt_id: str,
        task: CodingTask,
        *,
        num_samples: int = 4,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.95,
        system_prompt: str = SYSTEM_PROMPT,
        seed: int = 42,
        verify_timeout: float = 2.0,
    ) -> dict[str, Any]:
        """Generate G rollouts for `task` and score them in parallel with `verify_batch`."""
        n = max(1, min(16, int(num_samples)))
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task.prompt})

        with self.lock:
            info = self._get_checkpoint(ckpt_id)
            self._ensure_loaded(info)
            prompt_ids = self._encode_messages(messages)
            input_ids = torch.tensor(
                [prompt_ids] * n, dtype=torch.long, device=self.device
            )
            attn_mask = torch.ones_like(input_ids)
            eos_list = sorted(self.eos_ids)

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": max(1, min(1024, int(max_new_tokens))),
                "pad_token_id": self.pad_id,
                "eos_token_id": eos_list if len(eos_list) > 1 else eos_list[0],
                "use_cache": True,
                "do_sample": temperature > 1e-4,
            }
            if temperature > 1e-4:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            t0 = time.perf_counter()
            out_ids = self._run_generate(info, gen_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            gen_elapsed = max(1e-4, time.perf_counter() - t0)
            out_rows = out_ids[:, len(prompt_ids) :].tolist()
            del out_ids, input_ids, attn_mask
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        texts: list[str] = []
        codes: list[str | None] = []
        tok_counts: list[int] = []
        for row in out_rows:
            comp_ids = _trim_completion_ids(row, self.eos_ids, self.pad_id)
            raw_text = _decode_ids(self.tokenizer, comp_ids)
            texts.append(raw_text)
            codes.append(extract_code(raw_text))
            tok_counts.append(len(comp_ids))

        t_ver = time.perf_counter()
        scores = verify_batch(
            texts,
            [task.ref_code] * n,
            [int(seed) + i for i in range(n)],
            timeout=verify_timeout,
        )
        verify_ms = round((time.perf_counter() - t_ver) * 1000.0, 1)
        passed = sum(1 for s in scores if s >= 0.5)

        return {
            "checkpoint_id": info.id,
            "label": info.label,
            "task_id": task.task_id,
            "passed": passed,
            "total": n,
            "pass_rate": round(passed / n, 4),
            "gen_sec": round(gen_elapsed, 2),
            "verify_ms": verify_ms,
            "samples": [
                {
                    "index": i,
                    "passed": scores[i] >= 0.5,
                    "score": scores[i],
                    "has_code_block": codes[i] is not None,
                    "code": codes[i],
                    "raw": texts[i],
                    "tokens": tok_counts[i],
                }
                for i in range(n)
            ],
        }


def create_app(pool: GRPOCheckpointPool) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    catalog = all_catalog_tasks()
    tasks_by_id: dict[str, tuple[str, CodingTask]] = {
        task.task_id: (split, task) for split, task in catalog
    }

    @app.errorhandler(Exception)
    def handle_api_exception(exc: Exception):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
        raise exc

    @app.get("/")
    def index():
        return send_from_directory(str(STATIC_DIR), "index.html")

    @app.get("/api/checkpoints")
    def api_checkpoints():
        ckpts = pool.refresh_checkpoints()
        return jsonify(
            {
                "model_id": pool.model_id,
                "device": str(pool.device),
                "system_presets": {
                    "coding": SYSTEM_PROMPT,
                    "casual": CASUAL_SYSTEM_PROMPT,
                },
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "split": split,
                        "difficulty_tier": t.difficulty_tier,
                    }
                    for split, t in catalog
                ],
                "checkpoints": [
                    {
                        "id": c.id,
                        "label": c.label,
                        "group": c.group,
                        "kind": c.kind,
                        "summary": c.summary,
                    }
                    for c in ckpts
                ],
            }
        )

    @app.post("/api/task")
    def api_task():
        body = request.get_json(force=True, silent=True) or {}
        task_id = body.get("task_id")
        if task_id not in tasks_by_id:
            return jsonify({"error": f"Unknown task_id: {task_id}"}), 400
        split, task = tasks_by_id[task_id]
        return jsonify(
            {
                "task_id": task.task_id,
                "split": split,
                "difficulty_tier": task.difficulty_tier,
                "prompt": task.prompt,
                "ref_code": task.ref_code,
            }
        )

    @app.post("/api/chat")
    def api_chat():
        body = request.get_json(force=True, silent=True) or {}
        ckpt_ids = body.get("checkpoints") or ["base"]
        if isinstance(ckpt_ids, str):
            ckpt_ids = [ckpt_ids]
        system_prompt = body.get("system_prompt", SYSTEM_PROMPT)
        shared_messages = body.get("messages")
        histories = body.get("histories") or {}
        max_new_tokens = int(body.get("max_new_tokens", 256))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        task_id = body.get("task_id")
        seed = int(body.get("seed") or random.randint(1, 999999))

        task_entry = tasks_by_id.get(task_id) if task_id else None
        results: list[dict[str, Any]] = []
        for cid in ckpt_ids:
            msgs = histories.get(cid, shared_messages) or []
            full_msgs: list[dict[str, str]] = []
            if system_prompt:
                full_msgs.append({"role": "system", "content": system_prompt})
            full_msgs.extend(msgs)
            try:
                res = pool.generate(
                    cid,
                    full_msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            except KeyError as exc:
                return jsonify({"error": str(exc)}), 404

            if task_entry is not None:
                split, task = task_entry
                t_ver = time.perf_counter()
                score = verify_code(res["raw"], task.ref_code, seed=seed)
                verify_ms = round((time.perf_counter() - t_ver) * 1000.0, 1)
                res["grade"] = {
                    "task_id": task.task_id,
                    "split": split,
                    "difficulty_tier": task.difficulty_tier,
                    "passed": score >= 0.5,
                    "score": score,
                    "has_code_block": res["has_code_block"],
                    "verify_ms": verify_ms,
                    "seed": seed,
                    "ref_code": task.ref_code,
                }
            results.append(res)

        return jsonify({"results": results})

    @app.post("/api/eval_group")
    def api_eval_group():
        body = request.get_json(force=True, silent=True) or {}
        task_id = body.get("task_id")
        if task_id not in tasks_by_id:
            return jsonify({"error": f"Unknown task_id: {task_id}"}), 400
        _, task = tasks_by_id[task_id]
        ckpt_ids = body.get("checkpoints") or ["base"]
        if isinstance(ckpt_ids, str):
            ckpt_ids = [ckpt_ids]
        num_samples = int(body.get("num_samples", 4))
        max_new_tokens = int(body.get("max_new_tokens", 256))
        temperature = float(body.get("temperature", 0.8))
        top_p = float(body.get("top_p", 0.95))
        system_prompt = body.get("system_prompt", SYSTEM_PROMPT)
        seed = int(body.get("seed") or random.randint(1, 999999))

        results: list[dict[str, Any]] = []
        for cid in ckpt_ids:
            try:
                res = pool.generate_group(
                    cid,
                    task,
                    num_samples=num_samples,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    system_prompt=system_prompt,
                    seed=seed,
                )
            except KeyError as exc:
                return jsonify({"error": str(exc)}), 404
            results.append(res)

        return jsonify({"results": results, "ref_code": task.ref_code})

    return app


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m grpo_code.ui",
        description="Interactive Before/After GRPO Python Coding Checkpoint Arena.",
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--runs-dir", default="runs/grpo_code")
    ap.add_argument(
        "--after",
        action="append",
        default=[],
        help="Optional explicit path(s) to post-GRPO checkpoint directory (LoRA or full).",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(f"Loading {args.model} ({args.dtype}) for GRPO Coding Arena...", flush=True)
    pool = GRPOCheckpointPool(
        args.model,
        dtype=args.dtype,
        runs_dir=args.runs_dir,
        extra_paths=args.after,
        device=args.device,
    )
    print(
        f"Discovered {len(pool.checkpoints)} checkpoints on {pool.device}: "
        + ", ".join(c.label for c in pool.checkpoints.values()),
        flush=True,
    )
    app = create_app(pool)
    print(f"Starting GRPO Coding Arena at http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
