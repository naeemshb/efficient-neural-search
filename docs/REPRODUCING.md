# Reproducing the SciFact reranking study

**To check the published numbers**, follow the [saved-results instructions](../README.md#verify-the-saved-results). The saved per-query metrics and timing logs are enough to verify the main ranking comparisons and latency summaries on CPU. No training or model downloads are needed for those checks.

**To repeat the experiment**, use the steps below. They download data and weights, train six students and benchmark inference. I used an Apple M3 Pro with 18 GB of memory, native arm64 Python 3.12 and PyTorch MPS. MPS training can produce slightly different weights even with the same seeds. A new run gets its own checkpoints, timing records and frozen configuration.

## 1. Create a separate working directory

Install [uv](https://docs.astral.sh/uv/) and use Git with sparse checkout support. Start a fresh Bash or Zsh session at the root of the published repository. Run the blocks in order in that same session. The shell exits on error to prevent later steps from writing to the wrong directory.

```bash
set -e
repo=$(git rev-parse --show-toplevel)
run_dir=$(mktemp -d "$HOME/scifact-run.XXXXXXXX")
git clone --no-local --sparse "$repo" "$run_dir"
cd "$run_dir"
git sparse-checkout set --cone configs reports scripts src tests
test ! -e results
test ! -e artifacts
pwd
```

The sparse clone includes the source and lockfile. It leaves the published results and rank manifests in the original checkout. Otherwise the evaluator would look for weights from the prior run, the report would reuse its proposal and the freeze would reject the existing test results.

```bash
uv sync --locked --python 3.12 --extra dev
source .venv/bin/activate
python -m pytest
python -m efficient_search preflight
```

Check for `arm64`, `mps_available: True` and `mps_forward_backward_ok: True` before continuing.

## 2. Populate the model cache and prepare SciFact

Read the [data and model terms](DATA_AND_MODELS.md) first. Both model loaders require local files. Download the weights, configs and tokenizers at the revisions in [protocol.toml](../configs/protocol.toml) while online. Keep the same Hugging Face cache throughout the run.

```bash
env -u HF_HUB_OFFLINE python - <<'PY'
import tomllib
from pathlib import Path
from huggingface_hub import snapshot_download

cfg = tomllib.loads(Path("configs/protocol.toml").read_text())
for role in ("teacher", "student"):
    spec = cfg[role]
    folder = snapshot_download(
        repo_id=spec["model"],
        revision=spec["revision"],
        allow_patterns=[
            "model.safetensors", "config.json", "generation_config.json",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "vocab.txt", "vocab.json", "merges.txt", "chat_template.jinja",
        ],
    )
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        if not (Path(folder) / name).is_file():
            raise FileNotFoundError(Path(folder) / name)
    print(role, spec["revision"], folder)
PY

python -m efficient_search prepare --download
```

Preparation checks the archive hash, removes duplicate training claims and builds BM25 top-20 lists. Expect 5,183 abstracts and 646 fitting, 161 development and 300 test queries. The [protocol](FROZEN_PROTOCOL.md) describes how preparation uses test data.

## 3. Train and benchmark the students

Run the pilot first. Its student stage writes `artifacts/pilot/student_pretrained_scores.json`, which the development evaluator reads to check the pretrained checkpoint. The scoring commands reuse cached teacher scores. For comparable timings, use mains power and close other heavy applications before both benchmarks.

```bash
python -m efficient_search pilot
python -m efficient_search score-teacher --split fit
python -m efficient_search score-teacher --split dev
for seed in 42 43 44
do
  for arm in supervised distilled
  do
    python -m efficient_search train --arm "$arm" --seed "$seed"
  done
done
python -m efficient_search export --variant distilled
python -m efficient_search quantize --precision int8
python -m efficient_search evaluate --split dev
python -m efficient_search benchmark --suite milestone1
python -m efficient_search report
```

## 4. Compare rank allocations

Build both allocations at each budget before evaluation. The primary comparison uses total rank 768. The two additional budgets, 512 and 1,024, are development-only sensitivity checks.

```bash
for budget in 768 512 1024
do
  python -m efficient_search compress --ranks uniform,adaptive --budget "$budget"
done
python -m efficient_search evaluate --split dev --milestone 2
python -m efficient_search benchmark --suite milestone2
python -m efficient_search report --milestone 2
python -m pytest -m integration
```

The report creates `results/frozen/proposed_frozen_config.json` for these weights. Review the selected checkpoints, ranks and comparison list before freezing.

## 5. Verify development results and freeze this run

The development dry run scores all 13 variants again and checks them against the two milestones from this run. Keep the code, protocol, lockfile and generated outputs unchanged from here through final evaluation.

```bash
python -m efficient_search evaluate --split dev --frozen
python scripts/verify_results.py --split dev
python -m efficient_search freeze
python -m efficient_search freeze --verify
```

Continue only if the development check passes, all fingerprints match, and the reported test state has zero cached test pairs and empty score and result file lists. If a check fails, inspect the mismatch before proceeding.

## 6. Evaluate the test split once

Run these commands once in the new clone after accepting its frozen configuration. Teacher scoring covers 6,000 pairs. The final evaluator uses those cached scores and writes the test scores before reading relevance judgments for evaluation.

```bash
python -m efficient_search score-teacher --split test --confirm-single-test-run
python -m efficient_search evaluate --split test --frozen --confirm-single-test-run
python scripts/verify_results.py --split test
python reports/make_final_tables.py
python reports/verify_latency.py
python reports/make_latency_figure.py
```

Read `tables.md` and `summary.json` under `results/final/test/`. With the local dataset and scores present, the verifier can also reconstruct metrics from raw scores. Keep the run directory private. Its generated reports can include claim text and local process names.
