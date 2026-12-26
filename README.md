# Efficient neural reranking on Apple silicon

[![Tests and saved results](https://github.com/naeemshb/efficient-neural-search/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/naeemshb/efficient-neural-search/actions/workflows/checks.yml)

[Research note](docs/RESEARCH_NOTE.md) · [Test results](results/final/test/tables.md) · [Verify the numbers](#verify-the-saved-results) · [Source code](src/efficient_search/) · [Reproduce the study](docs/REPRODUCING.md)

On my M3 Pro, reranking 20 scientific abstracts took a median of **2.86 seconds** with Qwen3-Reranker-0.6B on MPS and **129 ms** with a 15.6M-parameter MiniLM student on the CPU. Qwen ranked the abstracts more accurately, leading the student by [0.0333 NDCG@10](results/final/test/tables.md#planned-comparisons-absolute-ndcg10-difference) on 300 SciFact test queries.

I wanted to know how much of MiniLM’s improvement came from learning to match Qwen’s scores. [Relevance labels alone](#what-changed-ranking-quality) accounted for most of it. Adding the teacher’s scores helped on the development set, but the test results were inconclusive.

The [timings](results/milestone1/milestone1_report.md#local-inference-benchmark-m3-pro-one-query-with-20-documents-warm-concurrency-one) reflect differences in model, device and batch size. Qwen scored one query–abstract pair at a time and MiniLM scored four. To measure the effect of compression, I compared each version of MiniLM with its own FP32 baseline.

## What made MiniLM faster?

**The fastest configuration took 119.3 ms per list.** I used randomized SVD to replace four MiniLM weight matrices with pairs of smaller matrices at rank 192. Median latency fell **8.8%** in PyTorch. Test NDCG@10 changed by −0.0014, with a paired 95% interval of [−0.0124, +0.0097].

![Median latency for 20 abstracts. ONNX Runtime fell from 277.0 to 163.7 ms with INT8. PyTorch fell from 130.8 to 119.3 ms with uniform rank 192.](docs/figures/latency.png)

Dynamic INT8 cut ONNX Runtime median latency by **40.9%**. PyTorch FP32 still finished 34.6 ms sooner than ONNX INT8. I measured the dense PyTorch model again in the second session to isolate the effect of factorization.

Both sessions used the same 50 development queries, three fresh processes per variant and one request at a time. Latency includes tokenization, scoring and sorting. It excludes retrieval and model loading. [ONNX session](results/milestone1/benchmark_summary.json) · [Low-rank session](results/milestone2/benchmark_summary.json) · [Benchmark code](src/efficient_search/benchmark.py)

## What changed ranking quality?

BM25 retrieved 20 candidates from 5,183 SciFact abstracts for each scientific claim. I fine-tuned the MiniLM cross-encoder twice per seed (42, 43, 44). One run used relevance labels alone. The other added a listwise loss from Qwen’s scores. I chose the distilled seed 42 model in advance for the teacher comparison and both compression studies, then selected the epoch by development NDCG@10.

| SciFact test, 300 queries | NDCG@10 |
|---|---:|
| BM25 | 0.6519 |
| Qwen teacher | 0.7354 |
| MiniLM before SciFact training | 0.6529 |
| Supervised MiniLM, three-seed mean | 0.6988 |
| Distilled MiniLM, three-seed mean | 0.7009 |

For seed 42, adding teacher scores improved development NDCG@10 by 0.0098. On test, the difference was −0.0002. The three-seed comparison also showed no clear advantage for distillation.

| Test comparison | Δ NDCG@10 | Paired 95% interval |
|---|---:|---:|
| Distilled − supervised, seed 42 | −0.0002 | [−0.0074, +0.0071] |
| Distilled − supervised, mean over seeds | +0.0021 | [−0.0030, +0.0070] |
| ONNX INT8 − ONNX FP32 | +0.0029 | [−0.0037, +0.0095] |
| Adaptive − uniform rank allocation | −0.0016 | [−0.0082, +0.0047] |
| Qwen teacher − distilled seed 42 | +0.0333 | [+0.0110, +0.0555] |

I froze the [evaluation plan](docs/FROZEN_PROTOCOL.md) before scoring the test pairs. All 13 variants used the same candidates. BM25 missed every relevant abstract for 45 queries, which scored zero. The intervals use 10,000 paired bootstrap draws over queries with the trained models held fixed.

![Paired 95% intervals for the ten comparisons on development and test queries](docs/figures/final_test_comparisons.png)

[All 13 variants, MRR and recall](results/final/test/tables.md#all-queries-a-retrieval-miss-scores-zero) · [Grouped intervals](results/final/test/tables.md#planned-comparisons-absolute-ndcg10-difference) · [Per-query metrics](results/final/test/per_query.json)

<details>
<summary>Individual training seeds and compressed students</summary>

| Student | Test NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| Supervised, seed 42 | 0.7023 | 0.6709 | 0.8223 |
| Supervised, seed 43 | 0.6982 | 0.6652 | 0.8189 |
| Supervised, seed 44 | 0.6960 | 0.6647 | 0.8123 |
| Distilled, seed 42 | 0.7022 | 0.6719 | 0.8189 |
| Distilled, seed 43 | 0.6989 | 0.6659 | 0.8223 |
| Distilled, seed 44 | 0.7016 | 0.6704 | 0.8223 |
| ONNX FP32 | 0.7022 | 0.6719 | 0.8189 |
| ONNX INT8 | 0.7051 | 0.6762 | 0.8156 |
| Uniform rank 192 | 0.7007 | 0.6683 | 0.8156 |
| Adaptive ranks | 0.6991 | 0.6661 | 0.8156 |

The last four rows use the distilled seed 42 checkpoint. Differences above use unrounded per-query metrics.

</details>

## What the averages hide

Uniform factorization changed the first result on **45 of 300 queries**. On query 100 the first relevant abstract dropped from rank 1 to 3. On query 183 it rose from 3 to 1. Those two changes cancel exactly in mean NDCG@10. [Inspect the two cases](docs/RESEARCH_NOTE.md#two-queries-with-opposite-outcomes)

- **Document overlap.** The three-seed distillation difference was −0.0081 on 148 queries sharing a relevant training abstract and +0.0120 on the other 152. This [planned sensitivity analysis](results/final/test/tables.md#overlap-sensitivity-shares-a-relevant-document-with-a-fitting-query-148-queries) used unadjusted intervals. It cannot establish why the groups differed.
- **Quantization.** I detected no loss in test NDCG@10. Recall@10 went from 0.8189 to 0.8156, and the first result changed for 20 queries. The study did not establish equivalence.
- **Rank allocation.** The adaptive rule moved 16 units of rank from one matrix to another. Both allocations removed 37.5% of the targeted weights, or 5.67% of all parameters. They tied on NDCG@10 for 285 queries, although 275 lists changed order. [Singular values and ranks](docs/figures/m2_ranks_and_spectra.png)

## Verify the saved results

From the repository root, use Python 3.12 and NumPy. The checks run on CPU without downloading model weights or scoring any queries.

```bash
python -m pip install numpy
python scripts/verify_results.py --split test
python scripts/verify_results.py --split dev
python reports/verify_latency.py
```

| Check | What it recomputes | Expected |
|---|---|---:|
| [Test](results/final/test/summary.json) | Overall means, ten NDCG comparisons, query and grouped intervals, win/loss/tie counts | 103 checks |
| [Development](results/final/dry_run_dev/summary.json) | The same checks with two extra comparisons | 115 checks |
| [Latency](reports/verify_latency.py) | Run order, median, p95, mean and throughput across seven configurations | 1,050 timings |

The public ranking checks start from saved per-query metrics. Rebuilding the rankings, retrieval coverage, conditional metrics and overlap analysis requires additional inputs. The full `--frozen` check also needs local model files and the [original unredacted records](results/README.md#public-copies-that-differ-from-my-local-files).

To redraw the [latency chart](reports/make_latency_figure.py) from the saved summaries, install Matplotlib and run `python reports/make_latency_figure.py`.

## Implementation

[Training loss](src/efficient_search/losses.py) · [ONNX export and quantization](src/efficient_search/export.py) · [Randomized SVD and rank allocation](src/efficient_search/compression.py) · [Evaluation](src/efficient_search/final.py) · [Tests](tests/)

The [research note](docs/RESEARCH_NOTE.md) covers the design, [training curves](docs/figures/m1_training_curves.png), [quality versus p95 latency](docs/figures/m2_quality_vs_p95.png) and limits of this single-dataset study. The [reproduction guide](docs/REPRODUCING.md) explains how to repeat the study from scratch.

## License

The original code in this repository is available under the [MIT License](LICENSE). See [Data and models](docs/DATA_AND_MODELS.md) for the separate terms and sources for SciFact, Qwen and MiniLM.
