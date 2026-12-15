# Ultimate worktrees

Fresh coordinator, isolated worker, and lander checkouts run
`sh -e .ultimate/worktree-setup.sh` automatically. Settings reload without a restart.

- Fetch Cargo dependencies with the pinned Rust toolchain. Cargo's per-user cache
  is reused; each worktree keeps its own `target/` to avoid build contention.
- Copy the source checkout's `Cargo.lock` when available (it is currently ignored
  by this repository), then use `cargo fetch --locked`.
- Create `models/deepseek-4.1-flash-1017` as a symlink to the source checkout's
  resolved checkpoint directory. No weights are copied, modified, or loaded.
  A missing source link or invalid destination fails clearly; a valid existing
  worktree model link is preserved.

The setup is repeatable and starts no servers, builds, GPU tests, or inference
services. There is no `.env` or database to copy. No automatic dev port is assigned:
this project's CLI accepts explicit `--port`; choose an unused port when starting
an isolated server. Do not bind over or stop the live inference service.

All test/benchmark cycles must still use `./scripts/run_test_cycle.sh` and obey
AGENTS.md's 300-second cap and GPU safety rules. Setup does not authorize model
loading or reserve HBM. No landing checks or automatic push have been configured.
