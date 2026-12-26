# What does a smaller reranker gain from a stronger teacher?

Naeem Shahabi Sani · December 2026 · [Test tables](../results/final/test/tables.md) · [Protocol](FROZEN_PROTOCOL.md)

Qwen3-Reranker-0.6B had the best ranking quality on SciFact, but took about 2.9 seconds to score a list of 20 abstracts on my M3 Pro using MPS. Could a 15.6M-parameter MiniLM cross-encoder learn some of that advantage? I also tested how much CPU time I could save by quantizing the student or factoring its largest feed-forward layers.

## Separating fine-tuning from distillation

I removed two training claims that duplicated test claims. Of the remaining 807 claims, I used 646 for fitting and 161 for development. Claims sharing wording or relevant evidence stayed together within that split. At evaluation, BM25 (k1 = 1.5, b = 0.75) retrieved 20 candidates from 5,183 abstracts. All neural models scored the same text spans, subject to a 512-token limit.

I started each run from the same MS MARCO MiniLM-L2 checkpoint. Each fitting list held 10 abstracts, including all known positives. I treated the other candidates as negatives, although some could be relevant and unjudged. Each pair of runs shared its lists, shuffle order, optimizer and training budget.

- **Supervised.** The student minimized cross-entropy against a target that put equal mass on each judged positive.
- **Distilled.** I added the Qwen score distribution over the same list. The [loss](../src/efficient_search/losses.py) was `0.5 × label loss + 0.5 × T² × KL(teacher ‖ student)`, with temperature 2 for both distributions.

I used AdamW, a learning rate of 2 × 10⁻⁵, weight decay 0.01 and eight queries per update. I chose seed 42 in advance for the primary comparison and both compression methods. Seeds 43 and 44 measured training variability. The checkpoint rule selected the highest development NDCG@10, breaking ties in favor of the earlier epoch. All six runs selected epoch 3, the last one allowed.

![Development NDCG@10 and training label loss by epoch for all six runs](figures/m1_training_curves.png)

The curves were still rising when training ended. The development advantage of +0.0098 for distillation at seed 42 came from the same queries I used to select checkpoints.

## What held up on test

I froze the code, checkpoints, candidate lists and ten comparisons before scoring the 300 official test queries. BM25 Recall@20 was 0.8323. The 45 queries with no relevant candidate scored zero for every method.

| Method | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 | 0.6519 | 0.6186 | 0.7740 |
| Qwen teacher | 0.7354 | 0.7116 | 0.8289 |
| MiniLM before SciFact training | 0.6529 | 0.6162 | 0.7966 |
| Supervised, seed 42 | 0.7023 | 0.6709 | 0.8223 |
| Distilled, seed 42 | 0.7022 | 0.6719 | 0.8189 |
| Distilled, ONNX INT8 | 0.7051 | 0.6762 | 0.8156 |
| Uniform rank 192 | 0.7007 | 0.6683 | 0.8156 |
| Adaptive ranks | 0.6991 | 0.6661 | 0.8156 |

The teacher led the distilled student by 0.0333 NDCG@10 [0.0110, 0.0555]. Adding its scores to student training changed test NDCG@10 by −0.0002 [−0.0074, +0.0071] and MRR@10 by +0.0011 for seed 42. Across three seeds, the mean NDCG@10 difference was +0.0021 [−0.0030, +0.0070]. Each difference uses unrounded per-query metrics.

The intervals use 10,000 paired bootstrap draws over queries. They describe uncertainty for these fixed checkpoints. Resampling the 247 groups of related claims gave the same conclusions. [Full comparisons](../results/final/test/tables.md#planned-comparisons-absolute-ndcg10-difference)

### Did document overlap matter?

I split test claims by whether any relevant abstract was also labeled relevant for a fitting claim. I planned this analysis before scoring the test set. The following means average the three seeds.

| Test subset | Queries | Supervised | Distilled | Difference and 95% interval |
|---|---:|---:|---:|---:|
| Shared relevant abstract | 148 | 0.7424 | 0.7343 | −0.0081 [−0.0159, −0.0013] |
| No shared relevant abstract | 152 | 0.6564 | 0.6684 | +0.0120 [+0.0062, +0.0187] |

The direction changed across subsets for all three seeds. The subsets also differed in BM25 quality (0.6619 versus 0.6422), and an abstract could appear as a training distractor even if it was never labeled relevant. The intervals are unadjusted for multiple comparisons. I did not test the difference between subgroups directly or establish a mechanism such as memorization.

## Two ways to reduce latency

I timed the distilled seed 42 model on a MacBook Pro with an M3 Pro and 18 GB of memory. Each CPU run used four intra-op threads, one inter-op thread and batches of four pairs. After five warm-up requests, I timed 50 development queries, one at a time. I pooled three fresh-process runs per configuration. Each timing includes tokenization through sorting and excludes retrieval and model loading.

**Dynamic INT8.** I exported the model to ONNX opset 20. On 3,220 development pairs, the largest absolute logit error against PyTorch was 2.15 × 10⁻⁵ with no change in ranking. Dynamic quantization cut median latency in ONNX Runtime from 277.0 to 163.7 ms. PyTorch FP32 took 129.1 ms in the same session.

The [ONNX file](../results/milestone1/quantization.json) shrank by 17.7%, from 59.9 to 49.3 MiB. I quantized 14 weight matrices used by `MatMul` and `Gemm`. The [embedding tables stayed in FP32](../results/milestone1/milestone1_report.md#int8-quantization) and still occupied about 45.5 MiB. That left relatively little of the file to compress.

On test, INT8 changed NDCG@10 by +0.0029 [−0.0037, +0.0095] against ONNX FP32. I detected no loss in this metric. The interval leaves room for a small loss or gain. Recall@10 fell from 0.8189 to 0.8156 and 20 lists changed their top result.

**Randomized SVD.** I decomposed the four MiniLM feed-forward projections once per budget using `torch.svd_lowrank` with q = 304 and three power iterations. Each projection is 1,536 × 384 or its transpose. Every unit of rank costs 1,920 weights, so a total rank of 768 gives both allocations exactly 1,474,560 factor weights. This removes 37.5% of the four matrices and 5.67% of the entire model. I ran the factors directly without recovery training.

Exact SVD is practical at this size, so I used it to [check the first layer’s intermediate projection](../results/milestone2/compression_budget768.json#L12-L19). At rank 192, the relative Frobenius reconstruction error was 0.41899 with exact SVD and 0.41907 with randomized SVD. I measured how quickly MiniLM ran with the smaller factors in place. The one-time cost of computing those factors was outside the benchmark.

![Singular values, retained energy and rank allocations for four feed-forward matrices](figures/m2_ranks_and_spectra.png)

The [adaptive rule](../src/efficient_search/compression.py) starts each matrix at rank 64. Each step assigns 16 more dimensions to the matrix with the largest gain in retained energy relative to its own squared Frobenius norm. The spectra were similar enough that the allocation differed from uniform by one step (192, 176, 208, 192). Adaptive minus uniform was −0.0016 [−0.0082, +0.0047] on test.

### Two queries with opposite outcomes

Uniform rank 192 lowered median latency from 130.8 to 119.3 ms in the second session. Compared with dense PyTorch, mean test NDCG@10 changed by −0.0014 [−0.0124, +0.0097]. That small average hides 26 improvements, 25 declines and 249 ties.

| Test query | First relevant rank, dense → uniform | NDCG@10, dense → uniform | Recall@10 for both |
|---|---:|---:|---:|
| 100 | 1 → 3 | 1.0 → 0.5 | 1.0 |
| 183 | 3 → 1 | 0.5 → 1.0 | 1.0 |

These were the largest decline and gain in the [saved per-query results](../results/final/test/per_query.json). Both lists retained all relevant abstracts in the top ten. A reader who only opens the first result would experience a different outcome.

![Development NDCG@10 against warm p95 latency, with a detail view of the three PyTorch CPU variants](figures/m2_quality_vs_p95.png)

The right panel shows pooled p95 latency as dots and the three run values as ticks. All three paired 95% intervals for the development NDCG@10 differences between those models include zero.

## What I would choose

For this workload, I would start with dense PyTorch FP32. It beat both ONNX configurations in the same session and needs no custom layers. If saving another 11.5 ms per list justified the extra implementation work, I would try uniform rank 192 and check the top result on representative queries first.

This is an offline benchmark on one machine and one dataset. The fixed shortlist limits every reranker, 24.4% of test pairs needed truncation, and peak memory measurements were inconclusive. The [timing records](../results/README.md) include a separate first attempt affected by background load. I excluded that attempt from the reported measurements.

[Export parity](../results/milestone1/export_parity.json) · [Quantization](../results/milestone1/quantization.json) · [Rank manifests](../artifacts/lowrank/) · [Compression data](../results/milestone2/compression_budget768.json) · [Data and models](DATA_AND_MODELS.md)
