# harnesses_exp benchmark core

Core runtime of NetAgentBench (multi-turn `run-task` path only), copied from
`~/python_projects/benchmark` on 2026-11-25 for the harness experiments.
Old tasks, results, experiments, the legacy single-turn CLI and the dagent harness were left behind.

- `src/benchmark/`: controller, session + MCP server, Containerlab provisioning, executor, evaluator, scoring, storage.
- `tasks/`: new tasks for this experiment (`schema.json` describes the format).
- `docs/`: task format guides for the included runtime.
