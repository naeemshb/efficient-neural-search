# Frozen protocol

I froze the configuration on 24 December 2026, before any official test pair was scored, and then evaluated the test split once. This page summarizes what was frozen and how. The machine-readable record is [`results/frozen/frozen_config.json`](../results/frozen/frozen_config.json). Its `status` field describes the state at the moment of the freeze. The earlier proposal, [`proposed_frozen_config.json`](../results/frozen/proposed_frozen_config.json), is kept unchanged.

## What was frozen

| Item | Value |
|---|---|
| Code | the trees `src`, `configs`, `scripts` and the files `pyproject.toml` and `uv.lock`, identified by their Git object ids |
| Protocol file | `configs/protocol.toml`, sha256 `cf47f3b0…fcfd4de` |
| Source checkpoint | distilled, seed 42, epoch 3 |
| Training seeds | 42, 43 and 44 in both arms, planned before any result |
| Primary rank budget | total rank 768: uniform 192 × 4, adaptive 192, 176, 208, 192. Budgets 512 and 1,024 stay development-only. |
| Statistics | NDCG@10 primary; paired percentile bootstrap, 10,000 draws, seed 2026; grouped bootstrap as a sensitivity check |
| Fingerprints | sha256 of the data archive and extracted files, candidate lists, tokenizer files, the weight files, rank manifests and 66 saved result files |

**Checkpoint selection.** I named seed 42 as the source seed before any training result existed. Epoch 3 was not fixed in advance. It was selected by the predefined development criterion (highest development NDCG@10, the earlier epoch on a tie), and that criterion selected epoch 3 in all six runs. Rank allocations were computed from the weights alone.

**Commit IDs.** The frozen record and the result summaries refer to my local experiment history (code revision `12e88f7`). I published the [original snapshot](https://github.com/naeemshb/efficient-neural-search/commit/dfcdd482225868bfc25f22014c5bc88c4ae50593) separately. The local commit IDs do not resolve on GitHub. To compare the source in a checkout with `fingerprints.code.git_objects`, run the following command. The documentation and reporting utilities in `reports/` are outside these five frozen paths.

```bash
git rev-parse HEAD:src HEAD:configs HEAD:scripts HEAD:pyproject.toml HEAD:uv.lock
```

## The 13 variants

| # | Variant | Runtime |
|---:|---|---|
| 1 | BM25 | retrieval order, no reranking |
| 2 | Qwen3-Reranker-0.6B teacher | PyTorch MPS FP32, one pair at a time |
| 3 | MiniLM-L2 pretrained | PyTorch CPU FP32 |
| 4–6 | MiniLM-L2 supervised, seeds 42, 43, 44 | PyTorch CPU FP32 |
| 7–9 | MiniLM-L2 distilled, seeds 42, 43, 44 | PyTorch CPU FP32 |
| 10 | Distilled seed 42, ONNX FP32 | ONNX Runtime CPU |
| 11 | Distilled seed 42, ONNX dynamic INT8 | ONNX Runtime CPU |
| 12 | Distilled seed 42, uniform rank 192 | PyTorch CPU FP32, factorized layers |
| 13 | Distilled seed 42, adaptive ranks | PyTorch CPU FP32, factorized layers |

## The 10 planned comparisons

1. Distilled − supervised for seed 42 (primary for question 1), for seeds 43 and 44, and for the per-query mean over seeds.
2. ONNX INT8 − ONNX FP32 (question 2).
3. Adaptive − uniform at total rank 768 (question 3).
4. Qwen teacher − pretrained MiniLM, and Qwen teacher − distilled seed 42 (descriptive).
5. Uniform − dense and adaptive − dense (descriptive).

Also planned: retrieval Recall@20 and the share of queries with no relevant candidate, MRR@10 and Recall@10, metrics conditional on a relevant candidate, the grouped bootstrap, and the split by whether a test query shares a relevant document with a fitting query.

The evaluator estimates paired intervals for distilled seed 42 and supervised seed 42 against pretrained MiniLM on development data only. On test, the corresponding scores are descriptive.

## Same inputs for every variant

| Check | Result |
|---|---|
| Test queries | 300, equal to the official test query list |
| Candidates per query | 20 distinct documents in every list, 6,000 pairs per variant |
| Candidate lists | the original BM25 lists, fingerprint `dc559b22…7e3118f`, equal to the value recorded when they were built |
| Text read by the models | one shared text span per pair, fingerprint `50cf3697…8e51e38`; 1,465 pairs truncated at 512 tokens |
| Enforcement | the evaluator passes one list object and one text table to every variant, and fails unless each variant returns exactly one score per candidate for exactly those queries |

## Earlier contact with test data

Before the freeze, test data were read in the following ways, all during data preparation.

| What was read | Purpose | Uses test judgments? |
|---|---|---|
| Test judgment file: number of rows and query ids | inventory check (300 queries, 339 judgments) and the list of official test query ids | yes, counts and ids only |
| Test judgment file: relevant document ids | count of fitting and development queries that share a relevant document with a test query (203 of 646 and 67 of 161) | yes, as an integrity statistic |
| Test query text | duplicate-claim check, which removed two training queries (871 and 1291) identical to test claims | no |
| Test query text and corpus | BM25 top-20 candidate lists for the 300 test queries, built with the same fixed settings as the other splits | no |
| Test query and document text | tokenization at freeze time, to fix the exact text span of each pair | no |

After seeing the overlap count I decided to keep the overlapping fitting queries and to report the overlap as a sensitivity analysis. That is the only decision informed by a statistic derived from test judgments. It left the data, the models and the protocol unchanged.

No test performance metric, including Recall@20, was computed before the final evaluation, and none informed model selection. Test judgments were read by the evaluator only after all scores were written to disk.

## Checks before and after the test run

| Check | Result |
|---|---|
| Development dry run of the final evaluator | 182 saved Milestone 1 and 2 values reproduced, largest absolute difference 0 ([`reproduction_check.json`](../results/final/dry_run_dev/reproduction_check.json)) |
| Fingerprints immediately before the run | 122 checks, 0 failures, 109 files hashed |
| Test pairs in the teacher score cache before the run | 0 |
| Independent verifier on the test split, from raw scores | 11,974 checks, 0 failures, largest numeric difference 1.1e-16 |
| Fingerprints after the run | 122 checks, 0 failures |

The commands that score the test split refuse to run unless the frozen file exists, every fingerprint matches, the code has no uncommitted change, no test result exists yet and an explicit confirmation flag is given. After the evaluation I changed no model, rank, seed, threshold or analysis.

The checks in this table ran on my machine with the data, weights and raw scores present. What can be rerun from this repository alone is described in the [README](../README.md#verify-the-saved-results).
