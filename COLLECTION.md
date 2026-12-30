# Experiment code and fresh collection

The paper's saved data can be [analyzed offline](README.md#reproduce-the-paper-offline). Use this guide only to inspect the execution environment or collect a new sample. A new sample can differ because of model sampling, serving changes and lab timing. A study plan can be checked against the archived assignments without contacting a model.

## Verify the original schedule

The [benchmark](benchmark) has its own [Poetry project](benchmark/pyproject.toml) and [lockfile](benchmark/poetry.lock). Start from a shell outside the analysis virtual environment. Use Python 3.13 and Poetry for the benchmark.

```bash
cd benchmark
poetry env use python3.13
poetry install --only main
poetry run python -B ../scripts/check_plans.py
cd ..
./study.sh study-a --plan --n 20
./study_a_plus.sh plan
```

The last two commands print JSON lines. [check_plans.py](scripts/check_plans.py) compares each generated assignment to the archived model, arm, block, order, task, seed, image and version hash. Study A uses seed 20261225 for 1,040 assignments. Study A+ uses seed 20261228 for six smoke and 240 main assignments. The [base hash](benchmark/scripts/study.py) includes the task, solutions, validation logs, lockfile, runtime and smoke scripts. The [harness hash](benchmark/scripts/harness_plan.py) and study-specific hashes add the experiment files. Study A+ also hashes [its locked protocol](STUDY_A_PLUS.md). Regenerating validation logs in place changes those hashes.

To run the relevant offline tests inside the benchmark environment, use the following commands. One calibration test skips when the private calibration database is absent.

```bash
cd benchmark
export PYTHONPATH="$PWD/src"
poetry run python -B scripts/test_harness.py
poetry run python -B scripts/test_a.py
poetry run python -B scripts/test_study_a_plus.py
poetry run python -B scripts/test_study_a_plus_runner.py
cd ..
```

## Trace one execution

1. [Study A](benchmark/scripts/study_a.py) and [Study A+](benchmark/scripts/study_a_plus.py) form the blocks. The [extension runner](benchmark/scripts/study_a_plus_runner.py) handles retries and the price amendment for Inkling Small. The [protocol for A](STUDY_A_PROTOCOL.md) and [protocol for A+](STUDY_A_PLUS.md) record the original designs. Their separate hypotheses and analysis families differ from the manuscript's pooled descriptive analysis.
2. [Task generation](benchmark/tasks/bgp_gao_rexford/make_task.py) defines the topology, initial configuration, public instructions, checks and controls. The [pilot runtime](benchmark/scripts/pilot.py) is also used by the main experiments. It provisions a fresh [Containerlab topology](benchmark/src/benchmark/infrastructure/containerlab.py) and overrides each node image with the pinned FRR digest.
3. [Request construction](benchmark/scripts/smoke_bgp.py), [the harness](benchmark/scripts/interventions.py) and [the loop](benchmark/scripts/harness_loop.py) implement the baseline and feature arms. The model proposes calls. The harness can refuse a batch before execution or reject a stop if it cannot confirm the sessions.
4. After the settling interval, the [evaluator](benchmark/src/benchmark/evaluator/property.py) checks all requirements. The [measurement code](benchmark/scripts/a_measure.py) and [auditor](benchmark/scripts/harness_audit.py) distinguish proposals, mediation, dispatch and observed outcomes. The [exporter](benchmark/scripts/study_a.py) saves both check vectors and episode metadata. These exports include the measured audit counts, but omit the private database and provider request records.

## Collect a new sample

Use a **separate working copy** with fresh output paths. The launchers write to `results/` and `.study/` under the directory holding the scripts. To avoid mixing new and released runs, copy only the experiment code and protocols. The following block creates a new directory beside this checkout and stops if that directory already exists.

```bash
(
  set -eu
  mkdir ../bgp-fresh
  cp -R benchmark study.sh study_a_plus.sh HARNESS_PROTOCOL.md STUDY_A_PROTOCOL.md STUDY_A_PLUS.md .gitignore ../bgp-fresh/
  cd ../bgp-fresh/benchmark
  poetry env use python3.13
  poetry install --only main
)
```

Use a Linux machine configured to provision disposable Containerlab topologies with Docker. Install the image by its recorded digest. The check commands contact the provider's metadata service and check the local environment. Review failures before attempting collection, since endpoint identifiers, pricing, limits or model availability can change.

```bash
cd ../bgp-fresh
docker pull frrouting/frr@sha256:990e83490108b686fd6df3b1cafa6bdbb2714acb00eedb9a89693946f46f45ce
./study.sh study-a --check --n 20
./study_a_plus.sh check
```

**The live commands below incur charges.** The launchers read a private `.env` file at the root of the fresh workspace. Put the OpenRouter key there as a single `OPENROUTER_API_KEY=value` entry, restrict permissions to the owner and keep the file outside version control. An exported environment variable alone does not satisfy the file-based loader. The original settings were a cumulative USD 35 cap for Study A, a minimum acceptable completion probability of 0.80, and a quality margin of 0.05. The extension uses its own USD 15 cap including smoke and retries. These are local spending controls. Review the current provider terms and prices before running.

```bash
./study.sh study-a --live --n 20 --budget 35 --p-star 0.80 --margin 0.05
./study.sh study-a --analysis > results/study_a/primary_analysis.json
./study_a_plus.sh smoke
```

Review the six smoke attempts as described in the locked protocol. Once the smoke checks pass, the extension's main collection and ledger analysis commands are as follows.

```bash
./study_a_plus.sh run
./study_a_plus.sh analysis
```

Retain new ledgers privately for local recovery. The release verification program checks the archived input digests, counts and observations. It deliberately rejects a new sample. To analyze a new complete panel with the same design, copy the analysis source directories into the fresh workspace and run their analysis programs directly. Before reusing the paper classifier, inspect its cutoffs and assumptions. A new sample can fall outside the four observed regimes.
