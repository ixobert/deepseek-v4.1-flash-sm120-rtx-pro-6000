Read-only DeepSeek autoresearch results tab showing C=1/4/6/8 progress against historical baselines, receipt history, quality/context/KV status, and blockers.

## Actions (read-only)

- `results/summary` (`args: null`): Scans `results/baseline-*.json`, `results/cycle-*.json`, and `results/latest.md` under the project root, classifying receipts into `full_model`, `baseline`, `probe`, `agent_eval`, `verification`, `failed`, `malformed`, and `unknown`.
- `results/detail` (`args: "<filename>.json"`): Returns the formatted JSON (or raw text + parse error) of one receipt in `results/`. Rejects path traversal and non-JSON filenames.

This extension performs only read-only filesystem access: no benchmark execution, no GPU allocations, no service changes, and no composer submission.
