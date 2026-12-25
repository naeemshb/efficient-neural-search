# Reproducing the pipeline

This page describes how I produced the results. It is separate from verifying the saved results, which needs only NumPy and is described in the [README](../README.md#verify-the-saved-results).

## What a rerun needs

- An Apple-silicon Mac. I used an M3 Pro with 18 GB of memory, macOS 26.5.2 and Python 3.12.5. Training and teacher scoring run on MPS.
- [uv](https://docs.astral.sh/uv/) to install the locked environment.
- The BEIR SciFact archive and both model checkpoints. `prepare --download` fetches the archive and checks its sha256 against `configs/protocol.toml`. The models are downloaded from Hugging Face at the pinned revisions on first use. Read [DATA_AND_MODELS.md](DATA_AND_MODELS.md) for the licence terms before downloading.

## What a rerun will not give

- **The same numbers.** MPS training is seeded but not bitwise repeatable, so retrained students will differ slightly from mine, and every downstream number with them.
- **A second test evaluation under my frozen configuration.** The frozen fingerprints in `results/frozen/frozen_config.json` include the hashes of my trained weights. New weights will not match them, and the gated test commands refuse to run when a fingerprint differs or when a test summary already exists. A rerun in a fresh directory needs its own freeze.

Data, candidate lists, teacher scores, checkpoints and ONNX files are written under `data/` and `artifacts/`, which are not part of this repository.

## Steps

Environment and data:

```bash
uv sync --extra dev
uv run python -m efficient_search preflight
uv run python -m efficient_search prepare --download
```

Pilot on 50 development queries (optional):

```bash
uv run python -m efficient_search pilot
```

Milestone 1: teacher scores, six training runs, ONNX export, INT8, development evaluation, benchmark:

```bash
uv run python -m efficient_search score-teacher --split fit
uv run python -m efficient_search score-teacher --split dev
for seed in 42 43 44; do for arm in supervised distilled; do
  uv run python -m efficient_search train --arm $arm --seed $seed
done; done
uv run python -m efficient_search export --variant distilled
uv run python -m efficient_search quantize --precision int8
uv run python -m efficient_search evaluate --split dev
uv run python -m efficient_search benchmark --suite milestone1
uv run python -m efficient_search report
```

Milestone 2: low-rank students at total rank 768 (512 and 1,024 were run as development-only sensitivity budgets):

```bash
uv run python -m efficient_search compress --ranks uniform,adaptive --budget 768
uv run python -m efficient_search evaluate --split dev --milestone 2
uv run python -m efficient_search benchmark --suite milestone2
uv run python -m efficient_search report --milestone 2
```

Freeze, development dry run of the final evaluator, and the single test evaluation:

```bash
uv run python -m efficient_search evaluate --split dev --frozen
uv run python -m efficient_search freeze
uv run python -m efficient_search freeze --verify
uv run python -m efficient_search score-teacher --split test --confirm-single-test-run
uv run python -m efficient_search evaluate --split test --frozen --confirm-single-test-run
uv run python scripts/verify_results.py --split test
uv run python reports/make_final_tables.py
```

Approximate times on the M3 Pro: teacher scoring 145 ms per pair (about 15 minutes for the 6,000 test pairs), each training run under 3 minutes plus validation, each benchmark suite about 10 minutes. Close other applications and use mains power before a benchmark; my first Milestone 1 benchmark coincided with a macOS background job and had to be repeated.

## Tests

```bash
uv run pytest
```

runs the offline unit tests. Five further tests are marked `integration` and need the trained artifacts on the Mac:

```bash
uv run pytest -m integration
```
