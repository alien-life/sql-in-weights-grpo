"""Verifiable Python coding tasks organized into a 3-tier difficulty ladder."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are a concise, accurate Python programmer. "
    "Write only valid, self-contained Python 3 code inside a ```python ... ``` block."
)


def make_prompt(specification: str) -> str:
    """Wrap a task specification in a consistent prompt requesting `def solve`."""
    return (
        "Implement the Python function `def solve(xs: list[int]) -> list[int]:` "
        "inside a ```python ... ``` code block.\n\n"
        f"Specification:\n{specification}\n\n"
        "Requirements:\n"
        "- Do not mutate the input list `xs`.\n"
        "- Return a standard Python `list[int]`.\n"
        "- Put your complete implementation inside a ```python ... ``` block."
    )


@dataclass(frozen=True)
class CodingTask:
    """A single verifiable coding task: (task_id, prompt, ref_code, difficulty_tier)."""

    task_id: str
    prompt: str
    ref_code: str
    difficulty_tier: int

    def as_tuple(self) -> tuple[str, str, str, int]:
        return (self.task_id, self.prompt, self.ref_code, self.difficulty_tier)


TRAIN_TASKS: tuple[CodingTask, ...] = (
    # ---- Tier 1: basic list transformations ----
    CodingTask(
        task_id="filter_positives",
        prompt=make_prompt(
            "Return a new list containing only the strictly positive integers "
            "(x > 0) from `xs`, preserving their original order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    return [x for x in xs if x > 0]\n"
        ),
        difficulty_tier=1,
    ),
    CodingTask(
        task_id="double_elements",
        prompt=make_prompt(
            "Return a new list where each integer in `xs` is multiplied by 2, "
            "preserving the original order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n    return [2 * x for x in xs]\n"
        ),
        difficulty_tier=1,
    ),
    CodingTask(
        task_id="reverse_list",
        prompt=make_prompt(
            "Return a new list containing the elements of `xs` in reverse order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n    return list(reversed(xs))\n"
        ),
        difficulty_tier=1,
    ),
    # ---- Tier 2: stateful / ordering list operations ----
    CodingTask(
        task_id="deduplicate_order",
        prompt=make_prompt(
            "Return a new list with duplicate values removed from `xs`, keeping "
            "only the first occurrence of each integer in its original order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    seen: set[int] = set()\n"
            "    out: list[int] = []\n"
            "    for x in xs:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        difficulty_tier=2,
    ),
    CodingTask(
        task_id="sort_ascending",
        prompt=make_prompt(
            "Return a new list containing the elements of `xs` sorted in "
            "ascending (non-decreasing) order."
        ),
        ref_code=("def solve(xs: list[int]) -> list[int]:\n    return sorted(xs)\n"),
        difficulty_tier=2,
    ),
    CodingTask(
        task_id="running_sums",
        prompt=make_prompt(
            "Return a new list of running (prefix) sums of `xs`, where the i-th "
            "output element equals `xs[0] + xs[1] + ... + xs[i]`. "
            "For an empty list, return `[]`."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    out: list[int] = []\n"
            "    total = 0\n"
            "    for x in xs:\n"
            "        total += x\n"
            "        out.append(total)\n"
            "    return out\n"
        ),
        difficulty_tier=2,
    ),
    # ---- Tier 3: algorithmic array problems ----
    CodingTask(
        task_id="two_sum_indices",
        prompt=make_prompt(
            "Treat `xs[0]` as `target` and `nums = xs[1:]`. If `len(xs) < 3`, "
            "return `[]`. Otherwise find two indices `0 <= i < j < len(nums)` "
            "such that `nums[i] + nums[j] == target` and return `[i, j]`. "
            "If multiple valid pairs exist, return the lexicographically smallest "
            "`[i, j]` (smallest `i`, then smallest `j`). If no such pair exists, "
            "return `[]`."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    if len(xs) < 3:\n"
            "        return []\n"
            "    target = xs[0]\n"
            "    nums = xs[1:]\n"
            "    n = len(nums)\n"
            "    for i in range(n):\n"
            "        need = target - nums[i]\n"
            "        for j in range(i + 1, n):\n"
            "            if nums[j] == need:\n"
            "                return [i, j]\n"
            "    return []\n"
        ),
        difficulty_tier=3,
    ),
    CodingTask(
        task_id="merge_intervals",
        prompt=make_prompt(
            "Interpret `xs` as closed intervals given by consecutive pairs "
            "`(xs[0], xs[1]), (xs[2], xs[3]), ...`, ignoring the final element "
            "if `len(xs)` is odd. Normalize each pair as `(min(a, b), max(a, b))`, "
            "sort the intervals by start then end, merge any overlapping or "
            "touching intervals (`next_start <= current_end`), and return the "
            "merged intervals flattened as `[s0, e0, s1, e1, ...]`. "
            "If `len(xs) < 2`, return `[]`."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    n = len(xs) // 2\n"
            "    if n == 0:\n"
            "        return []\n"
            "    intervals = sorted(\n"
            "        (min(xs[2 * i], xs[2 * i + 1]), max(xs[2 * i], xs[2 * i + 1]))\n"
            "        for i in range(n)\n"
            "    )\n"
            "    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]\n"
            "    for start, end in intervals[1:]:\n"
            "        if start <= merged[-1][1]:\n"
            "            if end > merged[-1][1]:\n"
            "                merged[-1][1] = end\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    out: list[int] = []\n"
            "    for start, end in merged:\n"
            "        out.append(start)\n"
            "        out.append(end)\n"
            "    return out\n"
        ),
        difficulty_tier=3,
    ),
    CodingTask(
        task_id="longest_increasing_subarray",
        prompt=make_prompt(
            "Return the longest strictly increasing contiguous subarray of `xs` "
            "(every consecutive pair satisfies `a < b`). If multiple contiguous "
            "subarrays tie for the maximum length, return the one that starts "
            "earliest. For an empty list, return `[]`."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    if not xs:\n"
            "        return []\n"
            "    best_start = 0\n"
            "    best_len = 1\n"
            "    cur_start = 0\n"
            "    for i in range(1, len(xs)):\n"
            "        if xs[i] > xs[i - 1]:\n"
            "            cur_len = i - cur_start + 1\n"
            "            if cur_len > best_len:\n"
            "                best_len = cur_len\n"
            "                best_start = cur_start\n"
            "        else:\n"
            "            cur_start = i\n"
            "    return xs[best_start : best_start + best_len]\n"
        ),
        difficulty_tier=3,
    ),
)

HELD_OUT_TASKS: tuple[CodingTask, ...] = (
    # ---- Held-out Tier 1 ----
    CodingTask(
        task_id="ho_filter_evens",
        prompt=make_prompt(
            "Return a new list containing only the even integers (`x % 2 == 0`) "
            "from `xs`, preserving their original order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    return [x for x in xs if x % 2 == 0]\n"
        ),
        difficulty_tier=1,
    ),
    CodingTask(
        task_id="ho_square_elements",
        prompt=make_prompt(
            "Return a new list where each integer in `xs` is replaced by its "
            "square (`x * x`), preserving the original order."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n    return [x * x for x in xs]\n"
        ),
        difficulty_tier=1,
    ),
    # ---- Held-out Tier 2 ----
    CodingTask(
        task_id="ho_move_zeros_end",
        prompt=make_prompt(
            "Return a new list containing all non-zero elements of `xs` in their "
            "original relative order, followed by all `0` elements from `xs` at "
            "the end."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    non_zeros = [x for x in xs if x != 0]\n"
            "    zeros = [0] * (len(xs) - len(non_zeros))\n"
            "    return non_zeros + zeros\n"
        ),
        difficulty_tier=2,
    ),
    CodingTask(
        task_id="ho_remove_adjacent_dups",
        prompt=make_prompt(
            "Return a new list where consecutive identical elements in `xs` are "
            "collapsed into a single occurrence (for example, `[1, 1, 2, 1, 1]` "
            "becomes `[1, 2, 1]`)."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    out: list[int] = []\n"
            "    for x in xs:\n"
            "        if not out or out[-1] != x:\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        difficulty_tier=2,
    ),
    # ---- Held-out Tier 3 ----
    CodingTask(
        task_id="ho_next_greater",
        prompt=make_prompt(
            "Return a list of the same length as `xs` where index `i` contains "
            "the first element strictly to the right of `i` that is strictly "
            "greater than `xs[i]`, or `-1` if no such element exists."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    out = [-1] * len(xs)\n"
            "    stack: list[int] = []\n"
            "    for i, x in enumerate(xs):\n"
            "        while stack and xs[stack[-1]] < x:\n"
            "            out[stack.pop()] = x\n"
            "        stack.append(i)\n"
            "    return out\n"
        ),
        difficulty_tier=3,
    ),
    CodingTask(
        task_id="ho_leaders",
        prompt=make_prompt(
            "Return a new list of all leader elements in `xs` in their original "
            "left-to-right order. An element is a leader if it is strictly greater "
            "than every element to its right (the last element is always a leader)."
        ),
        ref_code=(
            "def solve(xs: list[int]) -> list[int]:\n"
            "    if not xs:\n"
            "        return []\n"
            "    out: list[int] = []\n"
            "    max_right = None\n"
            "    for x in reversed(xs):\n"
            "        if max_right is None or x > max_right:\n"
            "            out.append(x)\n"
            "            max_right = x\n"
            "    out.reverse()\n"
            "    return out\n"
        ),
        difficulty_tier=3,
    ),
)


def tasks_by_tier(
    tasks: Iterable[CodingTask] = TRAIN_TASKS,
) -> dict[int, list[CodingTask]]:
    """Group tasks by difficulty tier."""
    grouped: dict[int, list[CodingTask]] = {}
    for task in tasks:
        grouped.setdefault(task.difficulty_tier, []).append(task)
    return dict(sorted(grouped.items()))


def select_tasks(
    tiers: Sequence[int] | None = None,
    tasks: Sequence[CodingTask] = TRAIN_TASKS,
) -> list[CodingTask]:
    """Filter a task pool to the requested difficulty tiers."""
    if tiers is None:
        return list(tasks)
    allowed = set(tiers)
    return [t for t in tasks if t.difficulty_tier in allowed]
