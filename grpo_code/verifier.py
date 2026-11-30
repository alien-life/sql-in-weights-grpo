"""Sandboxed subprocess verifier for `def solve(xs: list[int]) -> list[int]` tasks."""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

_PY_BLOCK_RE = re.compile(
    r"```(?:python|py)\s*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_ANY_BLOCK_RE = re.compile(
    r"```[^\n]*\r?\n(.*?)```",
    re.DOTALL,
)

# Executed strictly inside an isolated child process (`python -I -c ...`).
_HARNESS = r"""
import contextlib
import io
import json
import os
import random
import sys


def _build_test_inputs(seed: int) -> list[list[int]]:
    edge_cases: list[list[int]] = [
        [],
        [0],
        [1],
        [-1],
        [0, 0, 0],
        [1, 1, 2, 2, 1],
        [-5, -1, -5, 0, 3, -2],
        [5, 4, 3, 2, 1],
        [1, 2, 3, 4, 5],
        [-10, 10, -10, 10],
        [42, -42, 0, 7, 7, -3],
        [4, 2, 2, 3, 1],
    ]
    rng = random.Random(seed)
    random_cases: list[list[int]] = []
    for i in range(50):
        mode = i % 5
        if mode == 0:
            # Small value domain with frequent duplicates / sum hits
            n = rng.randint(0, 14)
            lo, hi = -5, 5
        elif mode == 1:
            # Medium value domain, even length (covers interval pairs well)
            n = rng.randint(1, 10) * 2
            lo, hi = -15, 15
        elif mode == 2:
            # Mostly negative / mixed values
            n = rng.randint(1, 18)
            lo, hi = -30, 10
        elif mode == 3:
            # Wide range
            n = rng.randint(1, 20)
            lo, hi = -200, 200
        else:
            # Tight range including zeros
            n = rng.randint(2, 16)
            lo, hi = -3, 3
        random_cases.append([rng.randint(lo, hi) for _ in range(n)])
    return edge_cases + random_cases


def _main() -> None:
    payload = json.loads(sys.stdin.read())
    ref_code = payload["ref_code"]
    cand_code = payload["candidate_code"]
    seed = int(payload["seed"])
    sentinel = payload["sentinel"]

    # 1. Materialize inputs and reference expected outputs BEFORE executing candidate code.
    test_inputs = _build_test_inputs(seed)
    ref_ns: dict[str, object] = {}
    exec(compile(ref_code, "<reference>", "exec"), ref_ns)
    ref_solve = ref_ns["solve"]
    expected_outputs = [ref_solve(list(xs)) for xs in test_inputs]

    # 2. Execute candidate code in a separate namespace with stdout silenced.
    cand_ns: dict[str, object] = {}
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink):
            exec(compile(cand_code, "<candidate>", "exec"), cand_ns)
            cand_solve = cand_ns.get("solve")
            if not callable(cand_solve):
                os._exit(2)
            for xs, expected in zip(test_inputs, expected_outputs):
                actual = cand_solve(list(xs))
                if type(actual) is not list or len(actual) != len(expected):
                    os._exit(3)
                for a, e in zip(actual, expected):
                    if type(a) is not int or a != e:
                        os._exit(4)
    except BaseException:
        os._exit(1)

    sys.stdout.write(sentinel + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    _main()
"""


def extract_code(completion: str) -> str | None:
    """Extract a Python code block from a model completion via regex."""
    blocks = _PY_BLOCK_RE.findall(completion)
    if not blocks:
        blocks = _ANY_BLOCK_RE.findall(completion)
    if not blocks:
        return None
    for block in reversed(blocks):
        if "def solve" in block:
            code = block.strip()
            return code if code else None
    code = blocks[-1].strip()
    return code if code else None


def verify_code(
    completion: str,
    ref_code: str,
    seed: int = 0,
    *,
    timeout: float = 2.0,
) -> float:
    """Verify candidate completion against `ref_code` in an isolated subprocess.

    Returns 1.0 iff the isolated subprocess exits with returncode == 0 (and
    confirms all edge cases + 50 randomized inputs passed), else 0.0.
    """
    candidate_code = extract_code(completion)
    if not candidate_code:
        return 0.0

    sentinel = f"__PASS_{secrets.token_hex(8)}__"
    payload = json.dumps(
        {
            "ref_code": ref_code,
            "candidate_code": candidate_code,
            "seed": int(seed),
            "sentinel": sentinel,
        }
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _HARNESS],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0.0

    if proc.returncode == 0 and proc.stdout.strip() == sentinel:
        return 1.0
    return 0.0


def verify_batch(
    completions: Sequence[str],
    ref_codes: Sequence[str],
    seeds: Sequence[int],
    *,
    max_workers: int | None = None,
    timeout: float = 2.0,
) -> list[float]:
    """Score a batch of completions in parallel using subprocess workers."""
    n = len(completions)
    if n == 0:
        return []
    if len(ref_codes) != n or len(seeds) != n:
        raise ValueError("completions, ref_codes, and seeds must have equal length")

    workers = max_workers or min(n, max(1, os.cpu_count() or 4))
    if workers == 1 or n == 1:
        return [
            verify_code(c, r, s, timeout=timeout)
            for c, r, s in zip(completions, ref_codes, seeds)
        ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(verify_code, c, r, s, timeout=timeout)
            for c, r, s in zip(completions, ref_codes, seeds)
        ]
        return [f.result() for f in futures]
