"""Offline checks for generic deadline/finalization guidance, not benchmark hints."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terminal_agent import agent_setup, budget_message, deadline_react


class BudgetTests(unittest.TestCase):
    def test_phase_transition_and_nonnegative_clock(self):
        self.assertNotIn("FINALIZATION PHASE", budget_message(61, 60))
        self.assertIn("FINALIZATION PHASE", budget_message(60, 60))
        self.assertIn("0 seconds", budget_message(-5, 60))
        self.assertIn("{submit}", budget_message(10, 60))

    def test_reserve_scales_for_short_tasks_without_token_cap(self):
        self.assertEqual(agent_setup(180)["finalization_reserve_seconds"], 60)
        self.assertEqual(agent_setup(30)["finalization_reserve_seconds"], 10)
        self.assertEqual(agent_setup(20)["tool_timeout_seconds"], 20)
        self.assertNotIn("max_tokens", agent_setup(180))
        self.assertFalse(agent_setup(180)["automatic_cleanup"])
        self.assertEqual(len(agent_setup(180)["source_sha256"]), 64)


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_reminders_use_live_sample_clock_and_never_edit_artifacts(self):
        state = SimpleNamespace(messages=["unchanged benchmark instruction"])

        def as_solver(agent):
            async def run(s, generate):
                return s
            return run

        with patch("terminal_agent.react") as react, patch("terminal_agent.as_solver", side_effect=as_solver):
            result = await deadline_react(180)(state, None)
        self.assertIs(result, state)
        self.assertEqual(state.messages, ["unchanged benchmark instruction"])
        kwargs = react.call_args.kwargs
        instructions = kwargs["prompt"].instructions
        for benchmark_hint in ("polyglot", "main.rs", "Fibonacci", "/tests"):
            self.assertNotIn(benchmark_hint, instructions)
        self.assertIn("pre-existing", instructions)
        self.assertEqual(len(kwargs["tools"]), 3)
        self.assertIsNotNone(kwargs["compaction"])
        with patch("terminal_agent.sample_limits", return_value=SimpleNamespace(time=SimpleNamespace(remaining=150))):
            self.assertIn("150 seconds", await kwargs["on_continue"](None))
        with patch("terminal_agent.sample_limits", return_value=SimpleNamespace(time=SimpleNamespace(remaining=42))):
            self.assertIn("FINALIZATION PHASE: 42 seconds", await kwargs["on_continue"](None))


if __name__ == "__main__":
    unittest.main()
