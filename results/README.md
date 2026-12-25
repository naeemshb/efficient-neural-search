# Results

Every file here was written by the pipeline or generated from its saved outputs. Development and test results are in separate directories and are never pooled.

| Path | Contents |
|---|---|
| `final/test/` | The single official test evaluation: `summary.json`, `per_query.json`, generated `tables.md`, and the teacher scoring record |
| `final/dry_run_dev/` | The final evaluator run on the 161 development queries, with a check against the Milestone 1 and 2 values |
| `frozen/` | The frozen configuration and the earlier proposal |
| `manifests/` | Dataset, split, candidate and environment records (ids, counts and hashes; no text) |
| `milestone1/` | Development results for training, ONNX export parity, INT8 quantization and the latency benchmark |
| `milestone1/benchmark_first_attempt_background_load/` | A first benchmark attempt that coincided with a macOS background job, kept for the record and not used |
| `milestone2/` | Development results for the low-rank study at total ranks 512, 768 and 1,024 |
| `pilot/` | A 50-query feasibility pilot on development data |
| `../artifacts/lowrank/*/rank_manifest.json` | Ranks, retained energy and reconstruction error per factorized matrix |

## Public copies that differ from my local files

SciFact text is not redistributed, and two benchmark summaries recorded the names of unrelated processes running on my machine. I removed those fields from the public copies. No metric, timing or count was changed.

| File | Removed |
|---|---|
| `milestone1/dev_summary.json` | the `claim` text of the 10 error-analysis rows |
| `pilot/pilot_summary.json` | the `example` block: one claim, its relevant document id and 15 document titles |
| `milestone1/benchmark_summary.json` | `environment.top_cpu_processes_before` |
| `milestone2/benchmark_summary.json` | `environment.top_cpu_processes_before` |
| `milestone1/milestone1_report.md` | the claim-text column of the error analysis |
| `pilot/pilot_report.md` | the example ranked list |
| `milestone2/milestone2_report.md` | a pointer to a private write-up, replaced by a pointer to the research note |

The four JSON files are among the 66 result files fingerprinted in `frozen/frozen_config.json`. The fingerprints there are those of my unredacted local files, so `scripts/verify_results.py --frozen` reports a hash mismatch for these four in a public checkout. All other result files are byte-identical to the fingerprinted ones.

Not included: raw SciFact files, BM25 candidate lists, teacher and student scores, model checkpoints, ONNX files and run logs.
