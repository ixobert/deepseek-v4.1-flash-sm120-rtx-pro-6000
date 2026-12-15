#!/usr/bin/env bash
# Compatibility entrypoint: Terminal-Bench now uses the shared evals/ runner.
# Selected-task capped evaluation with Inspect ReAct, NOT a Terminus-2 suite score.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--inside-cycle" ]]; then
  exec ./scripts/run_test_cycle.sh --command bash "$0" --inside-cycle "$@"
fi
shift

# Do not forward unrelated host credentials into benchmark infrastructure.
unset HF_TOKEN AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN \
  AZURE_OPENAI_API_KEY GOOGLE_API_KEY GITHUB_TOKEN ANTHROPIC_API_KEY SHOPIFY_API_KEY || true
export OPENAI_API_KEY=local DO_NOT_TRACK=1
args=(--tasks ds_terminal_bench --reasoning-effort high)
if [[ -n "${DS_BENCH_BASE_URL:-}" ]]; then args+=(--base-url "$DS_BENCH_BASE_URL"); fi
if [[ -n "${DS_BENCH_TASK_PATH:-}" ]]; then args+=(--terminal-path "$DS_BENCH_TASK_PATH"); fi
# Sync explicitly with `uv sync --project evals --extra terminal` before running.
# Never mutate a shared environment from inside a capped benchmark cycle.
exec ./evals/.venv/bin/python evals/run.py "${args[@]}" "$@"
