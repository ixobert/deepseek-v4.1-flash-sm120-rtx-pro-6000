"""Deadline-aware ReAct scaffold; never changes task files or verifier results."""

from __future__ import annotations

import hashlib
from pathlib import Path

from inspect_ai.agent import AgentPrompt, as_solver, react
from inspect_ai.model import CompactionEdit
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash, python, update_plan
from inspect_ai.util import sample_limits

AGENT_VERSION = "inspect-react-deadline-v1"
TOOL_TIMEOUT = 30


def agent_setup(time_limit: int) -> dict:
    return {
        "version": AGENT_VERSION,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "time_limit_seconds": time_limit,
        "finalization_reserve_seconds": min(60, time_limit / 3),
        "tool_timeout_seconds": min(TOOL_TIMEOUT, time_limit),
        "clock": "inspect sample wall-clock remaining",
        "reserve_policy": "agent instructions and live reminders; hard sample deadline unchanged",
        "automatic_cleanup": False,
    }


def budget_message(remaining: float, reserve: float) -> str:
    remaining = max(0, remaining)
    if remaining <= reserve:
        return (
            f"FINALIZATION PHASE: {remaining:.0f} seconds remain before hard cancellation. "
            "Stop exploring alternatives or extending the requirements. Preserve the best working result, "
            "perform only essential checks, and finish the requested final state. Remove only your own "
            "unneeded scratch/build artifacts from deliverable locations; preserve pre-existing task assets. "
            "Call {submit} now if complete. Do not start a long installation, build, or speculative rewrite."
        )
    return (
        f"Time remaining: {remaining:.0f} seconds; reserve the last {reserve:.0f} seconds for final checks, "
        "cleanup of your own temporary artifacts, and submission. Deliver a working result early. "
        "Once the requested behavior works, call {submit}; do not add unrequested features."
    )


@solver
def deadline_react(time_limit: int) -> Solver:
    """Retain Harbor's tools/compaction, adding generic budget/final-state guidance."""
    setup = agent_setup(time_limit)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        reserve = setup["finalization_reserve_seconds"]

        async def on_continue(agent_state):
            remaining = sample_limits().time.remaining
            return budget_message(remaining if remaining is not None else time_limit, reserve)

        prompt = AgentPrompt(instructions=(
            f"This is a time-bounded terminal task. You have at most {time_limit} seconds of wall-clock "
            f"time for reasoning AND tools. Reserve the last {reserve:.0f} seconds for finalization. "
            "Implement the requested deliverable early, run representative checks, and submit promptly. "
            "Avoid lengthy abstract deliberation, unnecessary environment probes, and unrequested enhancements. "
            "Respect the requested final filesystem state. Put scratch files and compilation outputs outside "
            "deliverable directories where practical; otherwise remove only your own expendable artifacts "
            "before submitting. Never delete pre-existing task data to make a check pass. "
            "Use short bounded commands; each execution tool has a 30-second timeout. "
            "Live budget reminders follow each turn. If time is short, preserve the best available result "
            "rather than starting over. You cannot rely on another turn after the hard deadline."
        ))
        # Construct per sample: no mutable clock/phase state can leak between trials.
        agent = react(
            prompt=prompt,
            tools=[bash(timeout=setup["tool_timeout_seconds"]), python(timeout=setup["tool_timeout_seconds"]), update_plan()],
            compaction=CompactionEdit(), on_continue=on_continue,
        )
        return await as_solver(agent)(state, generate)

    return solve
