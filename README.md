# elt-bench-tinker

ELT-Bench as an RLVR environment on [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).
In one rollout the model reads an ELT-Bench task, makes sure the raw sources are
in the warehouse, writes SQL transformations, checks them, and calls `submit`.
The reward comes from the warehouse state at the end, graded the way ELT-Bench
grades it:

- Stage 1 (EL): every raw source table exists with the expected row count.
  If not, the reward is 0, as in the official evaluator.
- Stage 2 (T): the official evaluation SQL runs against each target model and
  ELT-Bench's own comparator (`evaluation/eva_stage2.py`) compares it with the
  ground truth. The reward is the fraction of ground-truth columns matched,
  averaged over models. `official_match` is 1 only when every model matches.

## Layout

```
elt_rl/
  task.py              # ELT-Bench task -> agent-visible files + grader-only data
  warehouse/base.py    # Warehouse interface (episode create/drop, agent SQL, grader SQL)
  warehouse/postgres.py
  warehouse/snowflake.py
  sandbox.py           # the agent's shell: one Docker container per episode
  tools.py             # bash / sql / submit
  reward.py            # stage 1 row counts + stage 2 official comparator
  env.py               # EnvGroupBuilder / RLDataset / RLDatasetBuilder
  airbyte.py           # small Airbyte API client for the official EL step
  scripted.py          # replays fixed tool calls through the real env (tests, acceptance 2)
sandbox/Dockerfile     # image for the agent's shell (psql, Python, Snowflake connector)
scripts/
  setup_airbyte.py         # registers ELT-Bench's REST API connector in Airbyte
  run_official_trains.py   # acceptance 2 on Snowflake
  check_snowflake.py       # Snowflake episode isolation smoke test
tests/                     # acceptance 1 on local Postgres
train.py                   # acceptance 3, RL with tinker-cookbook
```

To add a warehouse, implement `Warehouse` in `elt_rl/warehouse/base.py` and
register the backend in `make_warehouse` in `elt_rl/env.py`.

## Isolation

- The agent's shell is a Docker container that only has a copy of the task's
  agent-visible files (`data_model.yaml`, `schemas/`, `sources/`). Ground truth,
  evaluation SQL and host credentials never enter it. With Snowflake it uses
  Docker's default bridge network. Postgres uses `ELT_PG_NETWORK` when set
  and falls back to host networking for local tests.
- Each rollout gets its own warehouse namespace cloned from a per-task template,
  with its own throwaway login that can reach only that namespace. Grading uses
  the admin connection after the episode ends.
  - Postgres: one database and one role per episode. The template database does
    not accept connections.
  - Snowflake: a zero-copy `CLONE` of the template database per episode, owned
    by a new role and user. The admin user needs `SYSADMIN` and `USERADMIN`.

## Setup

Needs Python >= 3.11, Docker, and an ELT-Bench checkout.

```bash
git clone -b elt_bench++ https://github.com/uiuc-kang-lab/ELT-Bench.git
git -C ELT-Bench checkout fcf3129
uv venv && uv pip install -e '.[dev,snowflake]'
docker build -t elt-sandbox sandbox
cp .env.example .env   # fill in what you need
```

## Acceptance 1: local test, no credentials

Needs a Postgres 16 you can reach as an admin.

```bash
docker run -d --name elt-pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 postgres:16
ELT_PG_DSN=postgresql://postgres:postgres@localhost:5432/postgres pytest -v
```

It uses a small hand-made fixture with the schema of the official `trains`
task (`tests/fixtures/trains`) and scripted pipelines instead of a model.
Expected rewards are 1.0 for the correct pipeline, about 0.86 for a common
wrong one, 0 for doing nothing, and 0 for a correct transform on an incomplete
load.

## Acceptance 2: official `trains` task on Snowflake

Needs a Snowflake account set up with ELT-Bench's `setup/destination/setup.sql`,
an admin user with `SYSADMIN` and `USERADMIN` (`SYSADMIN` must be able to grant
usage on `AIRBYTE_WAREHOUSE`, which it can when it created the warehouse), and Airbyte (`abctl`) with
ELT-Bench's REST API source running. The data dir holds the official
`trains/sources/*.csv` and `trains/gt/trains.csv`.

```bash
set -a; source .env; set +a
python scripts/setup_airbyte.py          # once, prints the Airbyte ids for .env
python scripts/run_official_trains.py --data-dir /path/to/elt-data
```

Airbyte loads the sources into the template database once. A scripted
reference pipeline then runs through the real env on a fresh clone. The
October 25, 2026 run passed stage 1 and matched all seven columns in
stage 2 of ELT-Bench's unchanged `eva.py`. The environment returned 1.0.

## Acceptance 3: one RL step on Tinker

The default run uses `Qwen/Qwen3.5-4B` and two independent Postgres episodes
for `trains`. For model rollouts on Linux, run a dedicated Postgres 16
container on an internal Docker network with no published ports. Use a
random admin password distinct from the public test password in Acceptance 1.
Set `ELT_PG_NETWORK` to the network name in your local `.env`. For
`ELT_PG_DSN`, use the database container's bridge IP so both the trainer
and the sandbox can reach it. The sandbox receives only its episode login.

If the trainer runs locally and Docker runs over SSH, point `ELT_PG_DSN`
at the local end of the SSH tunnel. Set `ELT_PG_SANDBOX_HOST` to the
database container name and `ELT_PG_SANDBOX_PORT` to its internal port
(usually `5432`). Without these overrides, both use the DSN host and port.

Point `data_dir` to the directory
containing `trains/sources/cars.csv`, `trains/sources/train.csv`, and
`trains/gt/trains.csv`. Each agent loads the source CSVs and builds the
target table. This run does not require Snowflake or Airbyte.

First check the tokenizer, prompts, and episode setup without a Tinker key.

```bash
source .venv/bin/activate
set -a; source .env; set +a
python train.py data_dir=/path/to/elt-data dry_run=True
```

For a paid run, add `TINKER_API_KEY` to your local `.env` and reload it.

```bash
set -a; source .env; set +a
python train.py data_dir=/path/to/elt-data max_steps=1
```

Check the run logs under `<data_dir>/runs/` for the execution rewards and
a completed optimizer step. Equal rewards give every rollout zero advantage.
In that case, check the trajectories for failures before retrying with
`group_size=4`. Each retry incurs additional charges.

In a December 24, 2026 run on the official `trains` data in Postgres,
one rollout reached the 30-turn limit without loading `trains.cars` and
scored 0. The other submitted on turn 24 and matched all seven target
columns, scoring 1. Subtracting the group mean gave advantages of −0.5
and +0.5. Tinker completed one optimizer step and saved the final checkpoint.

To verify a run, compare `total_reward` in
`iteration_000000/train_rollout_summaries.jsonl` with the training step
in `metrics.jsonl` and the final batch number in `checkpoints.jsonl`.
