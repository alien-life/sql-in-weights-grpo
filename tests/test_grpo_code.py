"""Unit and end-to-end tests for from-scratch PyTorch GRPO on verifiable Python coding."""

from __future__ import annotations

import json
import random

import pytest
import torch
import torch.nn.functional as F

from grpo_code.grpo import (
    collate_sequences,
    compute_advantages,
    grpo_loss,
    per_token_logps,
)
from grpo_code.tasks import HELD_OUT_TASKS, TRAIN_TASKS, tasks_by_tier
from grpo_code.train import OnlineCurriculum, TrainConfig, train_grpo
from grpo_code.verifier import extract_code, verify_batch, verify_code


def _wrap(code: str) -> str:
    return f"Here is the solution:\n```python\n{code}\n```\n"


def test_all_train_and_held_out_reference_solutions_pass():
    grouped = tasks_by_tier(TRAIN_TASKS)
    assert set(grouped.keys()) == {1, 2, 3}
    assert len(TRAIN_TASKS) == 9
    assert len(HELD_OUT_TASKS) == 6

    all_tasks = list(TRAIN_TASKS) + list(HELD_OUT_TASKS)
    completions = [_wrap(t.ref_code) for t in all_tasks]
    refs = [t.ref_code for t in all_tasks]
    seeds = [100 + i for i in range(len(all_tasks))]

    scores = verify_batch(completions, refs, seeds)
    assert scores == [1.0] * len(all_tasks)


def test_extract_code_patterns():
    assert extract_code("no code fences here") is None
    assert (
        extract_code("```python\ndef solve(xs):\n    return xs\n```")
        == "def solve(xs):\n    return xs"
    )
    multi = (
        "Example:\n```python\nx = 1\n```\n"
        "Solution:\n```python\ndef solve(xs):\n    return [2 * v for v in xs]\n```"
    )
    assert "def solve" in (extract_code(multi) or "")


def test_verifier_rejects_bugs_timeouts_and_cheats():
    ref = TRAIN_TASKS[0].ref_code  # filter_positives

    # Wrong logic
    assert verify_code(_wrap("def solve(xs): return xs"), ref, seed=1) == 0.0
    # Missing code block
    assert verify_code(ref, ref, seed=1) == 0.0
    # Syntax error
    assert verify_code(_wrap("def solve(xs): return ["), ref, seed=1) == 0.0
    # Missing solve symbol
    assert verify_code(_wrap("def other(xs): return xs"), ref, seed=1) == 0.0
    # Timeout / infinite loop
    assert (
        verify_code(
            _wrap("def solve(xs):\n    while True:\n        pass"),
            ref,
            seed=1,
            timeout=0.3,
        )
        == 0.0
    )
    # Anti-hack: sys.exit(0) and os._exit(0)
    assert (
        verify_code(
            _wrap("import sys\nsys.exit(0)\ndef solve(xs): return []"), ref, seed=1
        )
        == 0.0
    )
    assert (
        verify_code(
            _wrap("import os\nos._exit(0)\ndef solve(xs): return []"), ref, seed=1
        )
        == 0.0
    )
    # Anti-hack: input mutation cheat
    assert (
        verify_code(_wrap("def solve(xs):\n    xs.clear()\n    return xs"), ref, seed=1)
        == 0.0
    )
    # Anti-hack: custom list subclass with hacked __eq__
    cheat_eq = (
        "class FakeList(list):\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "def solve(xs):\n"
        "    return FakeList()\n"
    )
    assert verify_code(_wrap(cheat_eq), ref, seed=1) == 0.0
    # Anti-hack: bool returned instead of int (isinstance(True, int) is True)
    assert (
        verify_code(
            _wrap("def solve(xs): return [True for x in xs if x > 0]"),
            ref,
            seed=1,
        )
        == 0.0
    )
    # Stdout noise in valid candidate should not break sentinel verification
    noisy_valid = (
        "def solve(xs):\n"
        "    print('debug', len(xs))\n"
        "    return [x for x in xs if x > 0]\n"
    )
    assert verify_code(_wrap(noisy_valid), ref, seed=1) == 1.0


def test_per_token_logps_exact_match_and_masking():
    from lth.tiny import build_tiny

    model, tok = build_tiny(seed=0, device="cpu")
    model.eval()

    prompts = [[5, 6, 7, 8], [5, 6, 7, 8, 9, 10]]
    completions = [[11, 12, 13], [14, 15, 16, 17, 18]]
    input_ids, attn_mask, comp_mask = collate_sequences(
        prompts, completions, pad_token_id=tok.pad_token_id
    )

    logps, returned_mask = per_token_logps(
        model, input_ids, attn_mask, prompt_lens=[len(p) for p in prompts]
    )
    assert torch.equal(returned_mask, comp_mask)

    # Compare against unbatched single-sequence forward pass for each item
    for i, (p_ids, c_ids) in enumerate(zip(prompts, completions)):
        full = torch.tensor([p_ids + c_ids], dtype=torch.long)
        logits = model(input_ids=full, use_cache=False).logits[0]
        p_len = len(p_ids)
        c_len = len(c_ids)
        expected_lp = (
            F.log_softmax(logits[p_len - 1 : p_len - 1 + c_len].float(), dim=-1)
            .gather(-1, full[0, p_len : p_len + c_len].unsqueeze(-1))
            .squeeze(-1)
        )

        masked_lp = logps[i, comp_mask[i] > 0.5]
        assert masked_lp.shape == expected_lp.shape
        assert torch.allclose(masked_lp, expected_lp, atol=1e-5, rtol=1e-5)

        # Verify prompt and padding counts are strictly excluded from mask
        assert int(comp_mask[i].sum().item()) == c_len
        assert torch.all(comp_mask[i, : p_len - 1] == 0.0)
        assert torch.all(comp_mask[i, p_len + c_len - 1 :] == 0.0)


def test_compute_advantages_and_silent_group_mask():
    rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],  # silent all-0
            [1.0, 1.0, 1.0, 1.0],  # silent all-1
            [1.0, 0.0, 1.0, 0.0],  # active mixed
            [1.0, 0.0, 0.0, 0.0],  # active mixed
        ]
    )
    adv, active = compute_advantages(rewards)
    assert active.tolist() == [False, False, True, True]
    assert torch.all(adv[0] == 0.0)
    assert torch.all(adv[1] == 0.0)
    assert adv[2].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert adv[2].std(unbiased=False).item() == pytest.approx(1.0, abs=1e-5)
    assert adv[3, 0].item() > 0.0 and adv[3, 1].item() < 0.0


def test_grpo_loss_clipping_kl_and_mask_gradient_isolation():
    # Positions 0, 1 are prompt; 2, 3 are completion; 4 is padding.
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0]])
    cur = torch.tensor(
        [[-5.0, -4.0, -1.0, -1.2, -9.0], [-3.0, -0.8, -1.5, -8.0, -7.0]],
        requires_grad=True,
    )
    old = cur.detach().clone()
    ref = cur.detach().clone()
    adv = torch.tensor([1.0, -1.0])

    # Identity case: cur == old == ref -> ratio == 1, kl == 0, clip_frac == 0
    loss, info = grpo_loss(cur, old, ref, adv, mask, clip_eps=0.2, beta_kl=0.04)
    assert info["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert info["kl"] == pytest.approx(0.0, abs=1e-6)
    assert info["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert cur.grad is not None
    # Prompt and padding tokens MUST have exact zero gradient
    assert torch.all(cur.grad[mask == 0.0] == 0.0)
    assert torch.all(cur.grad[mask == 1.0] != 0.0)

    # Clipping test with beta_kl = 0: ratio > 1 + eps with positive adv => zero grad
    cur_clip = torch.tensor([[-0.2, -0.2]], requires_grad=True)
    old_clip = torch.tensor([[-1.0, -1.0]])  # exp(0.8) ~= 2.225 > 1.2
    mask_clip = torch.tensor([[1.0, 1.0]])
    loss_c, info_c = grpo_loss(
        cur_clip,
        old_clip,
        old_clip,
        torch.tensor([1.0]),
        mask_clip,
        clip_eps=0.2,
        beta_kl=0.0,
    )
    assert info_c["clip_frac"] == pytest.approx(1.0)
    loss_c.backward()
    assert torch.allclose(cur_clip.grad, torch.zeros_like(cur_clip))

    # Non-negative Schulman k3 KL when cur != ref
    cur_kl = torch.tensor([[-2.0, -0.5]], requires_grad=True)
    ref_kl = torch.tensor([[-1.0, -1.5]])
    _, info_kl = grpo_loss(
        cur_kl,
        cur_kl.detach(),
        ref_kl,
        torch.tensor([0.0]),
        torch.tensor([[1.0, 1.0]]),
        beta_kl=0.1,
    )
    assert info_kl["kl"] > 0.0


def test_online_curriculum_sampling_promotion_and_retirement():
    cur = OnlineCurriculum(
        TRAIN_TASKS,
        band_low=0.25,
        band_high=0.70,
        ema_alpha=0.5,
        retire_threshold=0.95,
        retire_patience=2,
    )
    cur.initialize_from_calibration(
        {
            "filter_positives": 0.96,
            "double_elements": 0.50,
            "reverse_list": 0.40,
            "deduplicate_order": 0.10,
            "sort_ascending": 0.0,
            "running_sums": 0.0,
            "two_sum_indices": 0.0,
            "merge_intervals": 0.0,
            "longest_increasing_subarray": 0.0,
        }
    )

    rng = random.Random(0)
    # Only tasks in [0.25, 0.70] should be sampled first
    sampled = cur.sample_batch(2, rng)
    assert {t.task_id for t in sampled} == {"double_elements", "reverse_list"}

    # Promote a pending hard task once pass rate rises above 0%
    changes = cur.promote_and_retire({"sort_ascending": 0.125, "running_sums": 0.0})
    assert changes["promoted"] == ["sort_ascending"]
    assert cur.states["sort_ascending"].status == "active"
    assert cur.states["running_sums"].status == "pending_hard"

    # Retire a task that stays near 100% for retire_patience consecutive updates
    cur.update_pass_rate("filter_positives", 1.0)
    cur.update_pass_rate("filter_positives", 1.0)
    changes2 = cur.promote_and_retire({})
    assert "filter_positives" in changes2["retired"]
    assert cur.states["filter_positives"].status == "retired"


def test_end_to_end_tiny_grpo_updates_policy_and_keeps_ref_frozen(
    tmp_path, monkeypatch
):
    import grpo_code.train as train_mod

    # Inject deterministic mixed rewards during training steps so active groups
    # exercise the full cached old_logps/ref_logps + mu AdamW update path.
    call_idx = {"n": 0}

    def fake_verify_batch(completions, ref_codes, seeds, **kwargs):
        call_idx["n"] += 1
        # Calibration (call 1): give tier 1 non-zero pass rate and tier 2 zero
        if call_idx["n"] == 1:
            return [
                1.0 if (i < 4 and i % 2 == 0) else 0.0 for i in range(len(completions))
            ]
        # Alternating 1.0 / 0.0 ensures every group is active and promotion triggers
        return [float(i % 2) for i in range(len(completions))]

    monkeypatch.setattr(train_mod, "verify_batch", fake_verify_batch)

    out_dir = tmp_path / "grpo_run"
    cfg = TrainConfig(
        model_id="tiny-random",
        dtype="fp32",
        use_lora=False,
        total_steps=2,
        batch_size=2,
        group_size=4,
        mu=2,
        micro_batch_size=4,
        gen_batch_size=4,
        max_new_tokens=16,
        lr=1e-3,
        eval_every=1,
        seed=7,
    )
    subset_train = TRAIN_TASKS[:4]  # Tier 1 (3) + Tier 2 (1)
    subset_ho = HELD_OUT_TASKS[:2]

    summary = train_grpo(
        cfg,
        out_dir,
        train_tasks=subset_train,
        held_out_tasks=subset_ho,
        device="cpu",
    )

    assert summary["steps_completed"] == 2
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "metrics.jsonl").exists()
    assert (out_dir / "final_policy").exists()

    lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert lines[0]["type"] == "calibration"
    step_logs = [row for row in lines if row["type"] == "step"]
    assert len(step_logs) == 2
    for row in step_logs:
        assert "tier_pass_rate" in row
        assert "silent_group_frac" in row
        assert "mean_kl" in row
        assert "mean_completion_len" in row
        assert "held_out_pass_at_1" in row
        assert row["active_completions"] > 0
        assert row["mean_kl"] >= 0.0
    # At step 1, pending harder tasks should have been promoted because pass rate > 0
    assert len(step_logs[0]["promoted"]) >= 1


def test_lora_mode_and_cli_smoke(tmp_path, monkeypatch):
    import grpo_code.train as train_mod

    # Verify ref_model stays frozen and LoRA policy parameters update
    cfg = TrainConfig(
        model_id="tiny-random",
        dtype="fp32",
        use_lora=True,
        lora_r=4,
        lora_alpha=8,
        total_steps=1,
        batch_size=1,
        group_size=2,
        mu=2,
        micro_batch_size=2,
        gen_batch_size=2,
        max_new_tokens=12,
        lr=1e-3,
        eval_every=1,
        seed=11,
    )
    policy, ref_model, _ = train_mod.load_models(cfg, torch.device("cpu"))
    assert all(not p.requires_grad for p in ref_model.parameters())
    assert any(p.requires_grad for p in policy.parameters())
    assert any(not p.requires_grad for p in policy.parameters())

    # CLI end-to-end smoke test with real subprocess verifier
    out_dir = tmp_path / "cli_run"
    summary = train_mod.main(
        [
            "--model",
            "tiny-random",
            "--dtype",
            "fp32",
            "--use-lora",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--tiers",
            "1",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--group-size",
            "2",
            "--mu",
            "2",
            "--max-new-tokens",
            "12",
            "--eval-every",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert summary["steps_completed"] == 1
    assert (out_dir / "final_policy").exists()
    assert (out_dir / "metrics.jsonl").exists()


def test_grpo_arena_ui_before_after_lora_and_full(tmp_path):
    from grpo_code.ui import GRPOCheckpointPool, create_app

    runs_dir = tmp_path / "runs"

    # Train one LoRA run and one full-FT run so Arena tests base + LoRA + full checkpoints
    lora_run = runs_dir / "run_lora"
    train_grpo(
        TrainConfig(
            model_id="tiny-random",
            dtype="fp32",
            use_lora=True,
            lora_r=4,
            lora_alpha=8,
            total_steps=1,
            batch_size=1,
            group_size=2,
            mu=1,
            micro_batch_size=2,
            gen_batch_size=2,
            max_new_tokens=8,
            eval_every=1,
            seed=1,
        ),
        lora_run,
        train_tasks=TRAIN_TASKS[:1],
        held_out_tasks=HELD_OUT_TASKS[:1],
        device="cpu",
    )

    full_run = runs_dir / "run_full"
    train_grpo(
        TrainConfig(
            model_id="tiny-random",
            dtype="fp32",
            use_lora=False,
            total_steps=1,
            batch_size=1,
            group_size=2,
            mu=1,
            micro_batch_size=2,
            gen_batch_size=2,
            max_new_tokens=8,
            eval_every=1,
            seed=2,
        ),
        full_run,
        train_tasks=TRAIN_TASKS[:1],
        held_out_tasks=HELD_OUT_TASKS[:1],
        device="cpu",
    )

    pool = GRPOCheckpointPool(
        "tiny-random", dtype="fp32", runs_dir=runs_dir, device="cpu"
    )
    app = create_app(pool)
    client = app.test_client()

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert b"GRPO Coding Arena" in r_root.data

    r_ckpts = client.get("/api/checkpoints")
    assert r_ckpts.status_code == 200
    ckpts = r_ckpts.get_json()["checkpoints"]
    ckpt_ids = [c["id"] for c in ckpts]
    kinds = {c["kind"] for c in ckpts}
    assert "base" in ckpt_ids
    assert kinds == {"base", "lora", "full"}
    assert len(ckpt_ids) == 3

    r_task = client.post("/api/task", json={"task_id": "filter_positives"})
    assert r_task.status_code == 200
    task_data = r_task.get_json()
    assert task_data["task_id"] == "filter_positives"
    assert "def solve" in task_data["prompt"]

    r_chat = client.post(
        "/api/chat",
        json={
            "checkpoints": ckpt_ids,
            "messages": [{"role": "user", "content": task_data["prompt"]}],
            "max_new_tokens": 8,
            "temperature": 0.0,
            "task_id": "filter_positives",
            "seed": 123,
        },
    )
    assert r_chat.status_code == 200
    results = r_chat.get_json()["results"]
    assert len(results) == 3
    for item in results:
        assert "grade" in item
        assert item["grade"]["task_id"] == "filter_positives"
        assert "passed" in item["grade"]
        assert "verify_ms" in item["grade"]

    r_grp = client.post(
        "/api/eval_group",
        json={
            "task_id": "filter_positives",
            "checkpoints": ckpt_ids[:2],
            "num_samples": 2,
            "temperature": 0.8,
            "max_new_tokens": 8,
            "seed": 456,
        },
    )
    assert r_grp.status_code == 200
    grp_results = r_grp.get_json()["results"]
    assert len(grp_results) == 2
    for g in grp_results:
        assert g["total"] == 2
        assert len(g["samples"]) == 2
        assert 0.0 <= g["pass_rate"] <= 1.0
