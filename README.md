# Distillation and Compression for Neural Search

I tested three ways to make a neural reranker cheaper on SciFact: distilling Qwen3-Reranker-0.6B into a two-layer MiniLM cross-encoder, dynamic INT8 quantization of the ONNX export, and low-rank factorization of the feed-forward weights with randomized SVD.

**Short answer.** On the 300 official test queries, distillation showed no clear overall advantage over label-only training (primary seed 42: −0.0002 NDCG@10, paired 95% interval [−0.0074, +0.0071]). Dynamic INT8 cut ONNX Runtime median latency by 40.9% with no detected quality loss, although equivalence was not established and PyTorch CPU FP32 was faster than both ONNX variants on this machine. Uniform low-rank factorization cut median latency by 8.8% against its matched dense baseline, and an adaptive rank allocation showed no advantage over the uniform one at equal total rank.

The configuration was frozen before any test pair was scored, and the test split was evaluated once. Details are in the [research note](docs/RESEARCH_NOTE.md) and the [frozen protocol](docs/FROZEN_PROTOCOL.md).

## Setup

- **Data:** SciFact in the BEIR distribution. 5,183 abstracts, 300 official test queries. The 809 training queries were split into 646 fitting and 161 development queries after removing two that duplicate test claims.
- **Candidates:** BM25 top 20 for every query. Every reranker scores the same 20 abstracts.
- **Teacher:** `Qwen/Qwen3-Reranker-0.6B`. **Student:** `cross-encoder/ms-marco-MiniLM-L2-v2` (15.6 M parameters).
- **Training:** three epochs, seeds 42, 43 and 44, in two matched arms: labels only (supervised) and labels plus the teacher's soft scores (distilled).
- **Hardware:** one Apple M3 Pro laptop with 18 GB of memory.

## Test results

NDCG@10 on all 300 test queries. BM25 retrieved no relevant abstract in its top 20 for 45 of them. Those queries stay in the primary metric and score zero for every reranker.

| Variant | NDCG@10 |
|---|---:|
| BM25 (retrieval order) | 0.6519 |
| Qwen3-Reranker-0.6B teacher | 0.7354 |
| MiniLM-L2 pretrained | 0.6529 |
| MiniLM-L2 supervised, seeds 42 / 43 / 44 | 0.7023 / 0.6982 / 0.6960 |
| MiniLM-L2 distilled, seeds 42 / 43 / 44 | 0.7022 / 0.6989 / 0.7016 |
| Distilled seed 42, ONNX FP32 | 0.7022 |
| Distilled seed 42, ONNX dynamic INT8 | 0.7051 |
| Distilled seed 42, uniform rank 192 | 0.7007 |
| Distilled seed 42, adaptive ranks | 0.6991 |

| Planned comparison | NDCG@10 difference | Paired 95% interval |
|---|---:|---|
| Distilled − supervised, seed 42 (primary) | −0.0002 | [−0.0074, +0.0071] |
| Distilled − supervised, mean over three seeds | +0.0021 | [−0.0030, +0.0070] |
| ONNX INT8 − ONNX FP32 | +0.0029 | [−0.0037, +0.0095] |
| Adaptive − uniform, total rank 768 | −0.0016 | [−0.0082, +0.0047] |
| Qwen teacher − pretrained MiniLM | +0.0825 | [+0.0560, +0.1097] |

![Planned comparisons on development and test data](docs/figures/final_test_comparisons.png)

*Mean NDCG@10 difference and paired 95% bootstrap interval for the ten planned comparisons. Grey: 161 development queries. Blue: 300 official test queries. The two query sets are never pooled.*

Evidence:

- [All 13 rows](results/final/test/tables.md#all-queries-a-retrieval-miss-scores-zero) with MRR@10 and Recall@10.
- [All 10 planned comparisons](results/final/test/tables.md#planned-comparisons-absolute-ndcg10-difference), with intervals over queries and over groups of related claims.
- [`summary.json`](results/final/test/summary.json) and [per-query metrics](results/final/test/per_query.json).

### How to read these numbers

- **Distillation.** Seed 42 was named as the primary seed before training. Its difference is −0.0002 NDCG@10, while its MRR@10 difference is +0.0011, so the two metrics disagree in sign and both are close to zero. The three-seed mean is +0.0021 [−0.0030, +0.0070]. On development data the same comparison had been +0.0098 [+0.0014, +0.0198] for seed 42. The test split did not confirm it.
- **Checkpoint selection.** The development criterion (highest development NDCG@10, earlier epoch on a tie) selected epoch 3, the last epoch, in all six runs. No test performance metric informed any selection.
- **Equal NDCG is not the same as identical rankings.** Adaptive and uniform have equal NDCG@10 on 285 of 300 queries, yet 275 lists differ somewhere in their order. INT8 and FP32 have equal NDCG@10 on 270 queries while 296 lists are reordered.
- **Teacher.** The Qwen reranker is the one large, clearly supported difference: +0.0825 over the pretrained student and +0.0333 [+0.0110, +0.0555] over the distilled student.

### Overlap analysis

I planned one sensitivity analysis before the test evaluation: split the test queries by whether a relevant abstract is also a relevant abstract of a fitting query. The claims always differ.

| Test subset | Queries | Distilled − supervised, three-seed mean | 95% interval, unadjusted |
|---|---:|---:|---|
| Shares a relevant abstract with a fitting query | 148 | −0.0081 | [−0.0159, −0.0013] |
| Shares none | 152 | +0.0120 | [+0.0062, +0.0187] |

The intervals are not adjusted for the number of comparisons. This split cannot establish memorization or causation, and it does not show that a document was never seen during training: it only marks abstracts that were judged relevant for a fitting query. The primary result stays as stated above. [Full subset tables](results/final/test/tables.md#overlap-sensitivity-shares-a-relevant-document-with-a-fitting-query-148-queries).

## Performance

Latency was measured on the M3 Pro on a **development** workload: one query with its 20 candidates, 50 queries, three fresh-process runs per variant, 150 timed lists pooled. Tokenization is inside the timed path. Quality differences quoted next to them are from the **test** split.

| Variant | Median ms per list | p95 ms | Source |
|---|---:|---:|---|
| ONNX Runtime CPU, FP32 | 277.0 | 317.9 | [Milestone 1](results/milestone1/benchmark_summary.json) |
| ONNX Runtime CPU, dynamic INT8 | 163.7 | 187.9 | Milestone 1 |
| PyTorch CPU, FP32 (same session) | 129.1 | 146.1 | Milestone 1 |
| PyTorch CPU, FP32, dense (matched baseline) | 130.8 | 143.6 | [Milestone 2](results/milestone2/benchmark_summary.json) |
| PyTorch CPU, FP32, uniform rank 192 | 119.3 | 132.6 | Milestone 2 |
| PyTorch CPU, FP32, adaptive ranks | 120.0 | 136.9 | Milestone 2 |

- **INT8.** Dynamic INT8 reduced ONNX Runtime median latency from 277.0 to 163.7 ms (40.9%). PyTorch CPU FP32 measured 129.1 ms in the same session, so on this machine the unquantized PyTorch model was the fastest of the three. The test INT8 − FP32 difference is +0.0029 [−0.0037, +0.0095]. No loss was detected and equivalence was not established.
- **Low rank.** Uniform factorization reduced pooled median latency from 130.8 to 119.3 ms (8.8%). It removes 37.5% of the weights in the four targeted matrices, which is 5.67% of all parameters. Adaptive − uniform at equal total rank 768 is −0.0016 [−0.0082, +0.0047] on test: no adaptive advantage was demonstrated.
- Compare speed only within a runtime. Memory measurements overlapped across variants and are inconclusive.

![Quality against p95 latency](docs/figures/m2_quality_vs_p95.png)

*Development NDCG@10 against warm p95 latency per 20-document list. Left: all measured variants on a log scale; markers show the backend, and backends are not comparable with each other. Right: the three PyTorch CPU students on a linear scale, with the three separate runs as ticks. The vertical differences in the right panel are within the bootstrap intervals.*

## Verify the saved results

This needs Python 3.12 and NumPy. It runs on CPU in a few seconds and downloads nothing.

```bash
python -m pip install numpy
```

```bash
python scripts/verify_results.py --split test
```

The verifier does not import the project package. It recomputes every mean, every paired and grouped bootstrap interval and the better/worse counts from the per-query metrics, and compares them with `summary.json`. Expected output: `checks: 103; failures: 0` and `VERIFIED`. With `--split dev` it checks the development dry run (115 checks).

What this does and does not cover:

- It starts from per-query metrics. Recomputing those from raw scores needs the SciFact files and my local score files, which are not redistributed. On my machine the same script, starting from raw scores, passed 11,974 checks for the test split.
- `--frozen` rehashes data, weights and result files against [`frozen_config.json`](results/frozen/frozen_config.json). In a public checkout it reports `NOT VERIFIED`, as expected: the data and weight files are absent, and four result files are redacted copies (listed in [`results/README.md`](results/README.md)).
- The code is the frozen code. `git rev-parse HEAD:src HEAD:configs HEAD:scripts HEAD:pyproject.toml HEAD:uv.lock` prints the tree and blob ids recorded under `fingerprints.code.git_objects` in the frozen configuration.

The offline unit tests need the full environment:

```bash
uv sync --extra dev
```

```bash
uv run pytest
```

## Reproduce the pipeline

Retraining needs the BEIR archive, both model checkpoints from Hugging Face and an Apple-silicon Mac. The steps are in [docs/REPRODUCING.md](docs/REPRODUCING.md). MPS training is seeded but not bitwise repeatable, so a rerun will not reproduce these numbers exactly.

## Repository layout

| Path | Contents |
|---|---|
| [`docs/RESEARCH_NOTE.md`](docs/RESEARCH_NOTE.md) | Two-page note: method, results, limits |
| [`docs/FROZEN_PROTOCOL.md`](docs/FROZEN_PROTOCOL.md) | What was frozen, and every earlier contact with test data |
| [`docs/DATA_AND_MODELS.md`](docs/DATA_AND_MODELS.md) | Data and model attribution and licence notes |
| [`results/final/test/`](results/final/test/) | The single test evaluation |
| [`results/`](results/README.md) | Development results, benchmark timings, ONNX checks, manifests |
| `src/efficient_search/` | Pipeline code |
| `scripts/verify_results.py` | Independent verifier |
| `configs/protocol.toml` | Fixed protocol |

## Limits

- One dataset, one teacher, one student architecture, three seeds, three epochs. All six runs selected the last epoch, so both arms may be undertrained.
- 300 test queries, 45 of them retrieval misses. Intervals reflect query sampling only.
- A fixed BM25 top-20 shortlist. 24.4% of test pairs were truncated at the 512-token limit, identically for teacher and students.
- The low-rank study factorizes four matrices after training, without recovery fine-tuning.
- Latency figures come from one machine and a development workload.

## Data, models and licence

The SciFact licence statements disagree between sources, so I do not redistribute raw text, relevance judgments, candidate lists, scores or weights. See [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md) for sources and citations. I have not attached a licence to this repository's code yet.
