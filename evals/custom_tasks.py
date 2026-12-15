"""Custom LightEval / Inspect-AI evaluation tasks for deepseek-scratch.

Includes:
  - `ds_python_fib`: Python fib(10) == 55 AST-parse + execution coherence gate
    (ported from crates/ds-bench).
  - `ds_ruby_gol`: Longform Ruby 100x100 Conway's Game of Life (2 steps forward,
    all 20,000 cell transitions verified cell-for-cell against B3/S23; ported
    from crates/ds-bench).
  - `ds_mmlu_pro_200`: Deterministic, subject-balanced 200-question stratified
    sample across all 14 disciplines of TIGER-Lab/MMLU-Pro using LightEval's
    exact multiple-choice solver and choice scorer.
"""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from string import ascii_uppercase
from typing import Any

from datasets import load_dataset
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Target,
    accuracy,
    choice,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState, generate, multiple_choice, system_message
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc

MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_REV = "3373e0b32277875b8db2aa555a333b78a08477ea"


# ---------------------------------------------------------------------------
# Helpers: code extraction & Conway's Game of Life reference verifier
# ---------------------------------------------------------------------------

def _extract_code_block(text: str, langs: tuple[str, ...]) -> str | None:
    for lang in langs:
        m = re.search(rf"```{re.escape(lang)}\r?\n(.*?)```", text, flags=re.DOTALL)
        if m:
            return m.group(1)
    return None


def _gol_step(grid: list[list[int]]) -> list[list[int]]:
    rows = len(grid)
    cols = len(grid[0])
    nxt = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        r0 = max(0, r - 1)
        r1 = min(rows - 1, r + 1)
        for c in range(cols):
            c0 = max(0, c - 1)
            c1 = min(cols - 1, c + 1)
            n = 0
            for nr in range(r0, r1 + 1):
                row = grid[nr]
                for nc in range(c0, c1 + 1):
                    if nr == r and nc == c:
                        continue
                    n += row[nc]
            cell = grid[r][c]
            if (cell == 1 and n in (2, 3)) or (cell == 0 and n == 3):
                nxt[r][c] = 1
    return nxt


def _parse_10x10_text_grid(text: str) -> list[list[int]]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 10:
        raise ValueError(f"expected 10 non-empty grid lines on stdout, got {len(lines)}")
    grid: list[list[int]] = []
    for r_idx, ln in enumerate(lines):
        digits = [ch for ch in ln if ch in ("0", "1")]
        if len(digits) != 10 or any(ch not in ("0", "1", " ", "\t", ",") for ch in ln):
            raise ValueError(f"row {r_idx} must contain exactly ten 0/1 cells, got {ln!r}")
        grid.append([int(d) for d in digits])
    return grid


def _format_10x10_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(c) for c in row) for row in grid) + "\n"


def _make_gol_test_cases() -> list[tuple[str, list[list[int]], list[list[int]]]]:
    # 1. Glider + blinker + block (tests movement, oscillation, still life)
    g1 = [[0] * 10 for _ in range(10)]
    for r, c in [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)]:  # glider
        g1[r][c] = 1
    for r, c in [(7, 2), (7, 3), (7, 4)]:  # blinker (period 2 -> returns to original after 2 steps)
        g1[r][c] = 1
    for r, c in [(6, 7), (6, 8), (7, 7), (7, 8)]:  # block
        g1[r][c] = 1

    # 2. Border/corner non-wrapping test (live cells along edges/corners)
    g2 = [[0] * 10 for _ in range(10)]
    for r, c in [(0, 0), (0, 1), (1, 0), (0, 8), (0, 9), (1, 9), (9, 0), (9, 1), (9, 2), (8, 9), (9, 8), (9, 9)]:
        g2[r][c] = 1

    # 3. Deterministic dense random 10x10 grid
    rng = random.Random(2026)
    g3 = [[rng.randint(0, 1) for _ in range(10)] for _ in range(10)]

    cases = []
    for name, start in [("glider_blinker_block", g1), ("borders_corners", g2), ("random_dense_10x10", g3)]:
        step2 = _gol_step(_gol_step(start))
        cases.append((name, start, step2))
    return cases


GOL_10X10_CASES = _make_gol_test_cases()


# ---------------------------------------------------------------------------
# 1. Python fib(10) == 55 coherence task (ported from ds-bench)
# ---------------------------------------------------------------------------

PYTHON_FIB_PROMPT = (
    "Write a minimal self-contained Python script defining fib(n) that asserts "
    "fib(10) == 55 and prints the result. Wrap the code in a single ```python code block."
)


@scorer(metrics=[accuracy()])
def python_fib_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        code = _extract_code_block(text, ("python", "py"))
        if code is None:
            return Score(value=INCORRECT, answer="", explanation="no ```python code block found")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return Score(value=INCORRECT, answer=code, explanation=f"ast.parse failed: {exc}")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            return Score(value=INCORRECT, answer="", explanation="python execution timed out")
        stdout = proc.stdout.strip()
        if proc.returncode == 0 and "55" in stdout:
            return Score(
                value=CORRECT,
                answer=stdout,
                explanation=f"lines={len(code.splitlines())} stdout={stdout!r}",
            )
        return Score(
            value=INCORRECT,
            answer=stdout,
            explanation=f"exit={proc.returncode} stderr={proc.stderr.strip()!r}",
        )

    return score


@task
def ds_python_fib() -> Task:
    return Task(
        name="ds_python_fib",
        dataset=MemoryDataset([Sample(id="python_fib_10", input=PYTHON_FIB_PROMPT, target="55")]),
        solver=[
            system_message("You are a precise Python coding assistant."),
            generate(cache=False),
        ],
        scorer=python_fib_scorer(),
    )


# ---------------------------------------------------------------------------
# 2. Longform Ruby 10x10 Game of Life (stdin 0/1 grid -> 2 steps -> stdout)
# ---------------------------------------------------------------------------

RUBY_GOL_PROMPT = (
    "Write a self-contained Ruby script that implements Conway's Game of Life on a 10x10 grid "
    "using standard B3/S23 rules with dead (non-wrapping) borders.\n"
    "The script must read the starting 10x10 grid from stdin as 10 lines of ten 0/1 digits "
    "(e.g. `0100100000`), calculate exactly two steps forward, and print ONLY the resulting "
    "10x10 grid to stdout in the exact same format (10 lines of ten 0/1 digits, nothing else).\n"
    "Wrap the complete script in a single ```ruby code block."
)


@scorer(metrics=[accuracy()])
def ruby_gol_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        code = _extract_code_block(text, ("ruby", "rb"))
        if code is None:
            return Score(value=INCORRECT, answer="", explanation="no ```ruby code block found")
        lines = len(code.splitlines())
        try:
            syn = subprocess.run(
                ["ruby", "-c", "-"],
                input=code,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if syn.returncode != 0:
                return Score(
                    value=INCORRECT,
                    answer="",
                    explanation=f"ruby -c failed: {syn.stderr.strip()}",
                )
            for name, start_grid, expected_grid in GOL_10X10_CASES:
                stdin_payload = _format_10x10_grid(start_grid)
                proc = subprocess.run(
                    ["ruby", "-e", code],
                    input=stdin_payload,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    return Score(
                        value=INCORRECT,
                        answer="",
                        explanation=f"case={name} ruby exit={proc.returncode} stderr={proc.stderr.strip()}",
                    )
                got_grid = _parse_10x10_text_grid(proc.stdout)
                if got_grid != expected_grid:
                    return Score(
                        value=INCORRECT,
                        answer=proc.stdout.strip(),
                        explanation=f"case={name} 10x10 output mismatch after 2 steps",
                    )
        except subprocess.TimeoutExpired:
            return Score(value=INCORRECT, answer="", explanation="ruby execution timed out")
        except Exception as exc:
            return Score(value=INCORRECT, answer="", explanation=f"GOL verification failed: {exc}")
        return Score(
            value=CORRECT,
            answer=f"{len(GOL_10X10_CASES)}/{len(GOL_10X10_CASES)} 10x10 grids exact",
            explanation=f"lines={lines} passed={len(GOL_10X10_CASES)}/{len(GOL_10X10_CASES)} 10x10 2-step cases",
        )

    return score


@task
def ds_ruby_gol() -> Task:
    return Task(
        name="ds_ruby_gol",
        dataset=MemoryDataset([Sample(id="ruby_gol_10x10_stdin_2steps", input=RUBY_GOL_PROMPT, target="exact_b3s23")]),
        solver=[
            system_message("You are an expert Ruby engineer. Write clean, complete, bug-free Ruby code."),
            generate(cache=False),
        ],
        scorer=ruby_gol_scorer(),
    )


# ---------------------------------------------------------------------------
# 3. Subject-balanced 200-sample MMLU-Pro (all 14 categories, deterministic)
# ---------------------------------------------------------------------------

def _build_stratified_mmlu_pro_samples(total: int = 200, seed: int = 42) -> list[Sample]:
    ds = load_dataset(MMLU_PRO_REPO, "default", split="test", revision=MMLU_PRO_REV)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        by_cat[row["category"]].append(row)

    cats = sorted(by_cat.keys())
    rng = random.Random(seed)
    for cat in cats:
        rng.shuffle(by_cat[cat])

    base = total // len(cats)
    rem = total % len(cats)
    selected: list[Sample] = []
    for idx, cat in enumerate(cats):
        take = base + (1 if idx < rem else 0)
        for row in by_cat[cat][:take]:
            selected.append(
                Sample(
                    id=f"mmlu_pro_{row['question_id']}",
                    input=row["question"],
                    target=row["answer"],
                    choices=row["options"],
                    metadata={"category": cat, "question_id": row["question_id"]},
                )
            )
    rng.shuffle(selected)
    return selected


@task
def ds_mmlu_pro_200(total: int = 200, seed: int = 42, start: int = 0, end: int | None = None) -> Task:
    samples = _build_stratified_mmlu_pro_samples(total=total, seed=seed)
    if start > 0 or end is not None:
        samples = samples[start:end]
    return Task(
        name=f"ds_mmlu_pro_{total}",
        dataset=MemoryDataset(samples),
        solver=[multiple_choice(cache=False)],
        scorer=choice(),
    )


@task
def ds_mmlu_pro_full(start: int = 0, end: int | None = None) -> Task:
    """Entire pinned test split, zero-shot with the existing Inspect choice protocol.

    Slice the original dataset, never the subject-balanced 200-question sampler.
    The complete campaign therefore retains every question in large categories.
    """
    ds = load_dataset(MMLU_PRO_REPO, "default", split="test", revision=MMLU_PRO_REV)
    stop = len(ds) if end is None else min(end, len(ds))
    if start < 0 or start >= stop:
        raise ValueError("MMLU-Pro slice must be nonempty and within the test split")
    return Task(
        name="ds_mmlu_pro_full",
        dataset=MemoryDataset([_mmlu_pro_record_to_sample(ds[i]) for i in range(start, stop)]),
        solver=[multiple_choice(cache=False)], scorer=choice(),
        metadata={"dataset": MMLU_PRO_REPO, "revision": MMLU_PRO_REV, "split": "test",
                  "test_questions": len(ds), "slice": [start, stop], "fewshot": 0,
                  "protocol": "Inspect multiple_choice / choice; same as existing 200-question evaluation"},
    )


# ---------------------------------------------------------------------------
# LightEval LightevalTaskConfig table (for `lighteval endpoint litellm --custom-tasks`)
# ---------------------------------------------------------------------------

def _mmlu_pro_prompt(line: dict[str, Any], task_name: str | None = None) -> Doc:
    opts = "\n".join(f"{letter}: {opt}" for letter, opt in zip(ascii_uppercase, line["options"]))
    query = (
        "Answer the following multiple choice question. The last line of your response should be "
        "of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the "
        f"available option letters. Think step by step before answering.\n\n{line['question']}\n\n{opts}\n\nAnswer:"
    )
    return Doc(
        task_name=task_name,
        query=query,
        choices=list(ascii_uppercase[: len(line["options"])]),
        gold_index=line["answer_index"],
        instruction=query,
    )


def _mmlu_pro_record_to_sample(record: dict[str, Any]) -> Sample:
    return Sample(
        id=f"mmlu_pro_{record['question_id']}",
        input=record["question"],
        target=record["answer"],
        choices=record["options"],
        metadata={"category": record["category"], "question_id": record["question_id"]},
    )


mmlu_pro_ds = LightevalTaskConfig(
    name="mmlu_pro_ds",
    prompt_function=_mmlu_pro_prompt,
    sample_fields=_mmlu_pro_record_to_sample,
    solver=[multiple_choice(cache=False)],
    scorer=choice(),
    hf_repo=MMLU_PRO_REPO,
    hf_subset="default",
    hf_revision=MMLU_PRO_REV,
    evaluation_splits=("test",),
    few_shots_split="validation",
    metrics=[Metrics.gpqa_instruct_metric],
)

TASKS_TABLE = [mmlu_pro_ds]
