# Distillation and Compression for Neural Search: research note

Naeem Shahabi Sani, December 2026

## Questions

I asked three questions about a small cross-encoder reranker for scientific claim search, each with a comparison fixed before the test split was scored.

1. Does distilling a larger reranker into the student beat training on relevance labels alone?
2. Does dynamic INT8 quantization change ranking quality, and what does it save?
3. At an equal parameter budget, does an adaptive low-rank allocation beat a uniform one?

## Method

**Data and candidates.** SciFact in the BEIR distribution: 5,183 abstracts, 809 training queries and 300 official test queries. I removed two training queries whose claims duplicate test claims and split the rest into 646 fitting and 161 development queries, keeping claims that share wording or a relevant abstract on the same side. BM25 (k1 = 1.5, b = 0.75) retrieves 20 candidates per query. All rerankers score the same lists and the same text spans, truncated at 512 tokens.

**Models.** The teacher is Qwen3-Reranker-0.6B, scored one pair at a time on MPS. The student is `ms-marco-MiniLM-L2-v2`, a two-layer cross-encoder with 15.6 M parameters.

**Training.** Both arms start from the same weights and use the same lists of 10 candidates, shuffle order, AdamW settings (learning rate 2e-5, weight decay 0.01), 8 queries per update and 3 epochs. The supervised arm minimizes a listwise cross-entropy against the judged positives. The distilled arm minimizes `0.5 · label loss + 0.5 · T² · KL(teacher ‖ student)` with T = 2. I trained seeds 42, 43 and 44 in both arms and named seed 42 as the primary seed and the source for compression before training. The checkpoint rule was the highest development NDCG@10, with the earlier epoch on a tie. It selected epoch 3 in all six runs.

**Quantization.** The distilled seed 42 student was exported to ONNX (opset 20) and quantized with ONNX Runtime dynamic quantization: INT8 weights for `MatMul` and `Gemm`, activations quantized at run time. On 3,220 development pairs the FP32 export matched PyTorch within 2.1e-5 in logits, with no ranking change.

**Low rank.** I factorized the four feed-forward matrices of the student (intermediate and output projections of both layers) with randomized SVD (`torch.svd_lowrank`, q = 304, 3 power iterations). A rank-r factor pair of a 1536 × 384 matrix stores 1,920 · r weights, so any two allocations with the same total rank store the same number of weights. The uniform arm uses rank 192 everywhere. The adaptive arm starts every matrix at rank 64 and hands out increments of 16 greedily to the matrix whose next singular values recover the largest share of its own squared Frobenius norm. At total rank 768 both arms store 1,474,560 factor weights: 37.5% fewer than the four dense matrices and 5.67% fewer parameters in the whole model. No fine-tuning follows the factorization.

**Statistics.** NDCG@10 over all queries is the primary metric, and a query with no relevant candidate scores zero. Differences are paired per query, with percentile 95% intervals from 10,000 bootstrap draws. A second interval resamples groups of related claims.

**Protocol.** I froze the code revision, weights, inputs and the list of ten comparisons, then scored the test split once. [FROZEN_PROTOCOL.md](FROZEN_PROTOCOL.md) lists what was frozen and every earlier contact with test data.

## Results on the test split

BM25 Recall@20 is 0.8323, and 45 of 300 queries have no relevant abstract among the candidates.

| Variant | NDCG@10 | MRR@10 |
|---|---:|---:|
| BM25 order | 0.6519 | 0.6186 |
| Qwen teacher | 0.7354 | 0.7116 |
| MiniLM pretrained | 0.6529 | 0.6162 |
| Supervised, seed 42 | 0.7023 | 0.6709 |
| Distilled, seed 42 | 0.7022 | 0.6719 |
| ONNX INT8 | 0.7051 | 0.6762 |
| Uniform rank 192 | 0.7007 | 0.6683 |
| Adaptive ranks | 0.6991 | 0.6661 |

All 13 rows, the 10 comparisons and the grouped intervals are in [tables.md](../results/final/test/tables.md).

**Question 1: no clear overall advantage.** Distilled − supervised is −0.0002 [−0.0074, +0.0071] for seed 42 and +0.0021 [−0.0030, +0.0070] for the three-seed mean. For seed 42, MRR@10 rose by 0.0011 while NDCG@10 fell by 0.0002. On development data the seed 42 difference had been +0.0098 [+0.0014, +0.0198]. The development queries also selected the checkpoints and number only 161, and the test split did not confirm the advantage. The two arms are still different models: they agree on NDCG@10 for about 260 of 300 queries, but the top-ranked document differs in 27 to 32 lists per seed.

**Overlap analysis, reported separately.** The planned split by shared relevant abstracts gives a three-seed difference of −0.0081 [−0.0159, −0.0013] on the 148 queries that share a relevant abstract with a fitting query and +0.0120 [+0.0062, +0.0187] on the other 152. These intervals are unadjusted, and the subsets also differ in baseline difficulty (BM25 scores 0.6619 and 0.6422). The split cannot establish memorization or causation, and it does not show that a document was never seen during training. A direct test would retrain without the overlapping fitting queries, which I did not do.

**Question 2: no loss detected, equivalence not established.** INT8 − FP32 is +0.0029 [−0.0037, +0.0095]. Quantization reorders 296 of 300 lists and changes the top document in 20, while NDCG@10 is equal on 270 queries. On the development workload INT8 lowered ONNX Runtime median latency per 20-document list from 277.0 to 163.7 ms (40.9%) and the graph from 59.9 to 49.3 MiB. PyTorch CPU FP32 measured 129.1 ms in the same session, so quantization made the ONNX path faster but not faster than PyTorch on this machine.

**Question 3: no adaptive advantage demonstrated.** Adaptive − uniform is −0.0016 [−0.0082, +0.0047]. NDCG@10 is equal on 285 queries, although 275 lists differ somewhere in order. The adaptive rule moved a single increment of 16 (ranks 192, 176, 208, 192), because the four spectra decay slowly and almost in parallel. Against the dense student, uniform is −0.0014 [−0.0124, +0.0097] and adaptive −0.0031 [−0.0151, +0.0087]: neither a loss nor preservation is established. Uniform factorization lowered pooled median latency from 130.8 to 119.3 ms (8.8%) against the dense baseline measured in the same session.

**Teacher.** The teacher is better than the pretrained student by +0.0825 [+0.0560, +0.1097] and better than the distilled student by +0.0333 [+0.0110, +0.0555]. It takes about 2.9 s per list on MPS.

![Singular-value decay, retained energy and ranks per matrix](figures/m2_ranks_and_spectra.png)

*Left: singular values of the four factorized matrices from the randomized SVD. Middle: share of squared Frobenius norm retained at each rank, with dots at the adaptive ranks. Right: rank per matrix in the two arms. At rank 192 of a possible 384, each matrix keeps 81% to 86% of its energy.*

![Training curves](figures/m1_training_curves.png)

*Left: development NDCG@10 by epoch for the six training runs (epoch 0 is the pretrained student). Right: mean label loss on the fitting lists. Every run was still improving at the three-epoch limit, which was fixed in advance.*

## Limits

- One dataset, one teacher, one student architecture, three seeds. Both arms may be undertrained.
- Intervals reflect query sampling, not training variability beyond the three seeds.
- A fixed BM25 top-20 shortlist caps every reranker, and 24.4% of test pairs were truncated at 512 tokens.
- Latency was measured on one M3 Pro on a development workload. An earlier benchmark attempt coincided with a macOS background job and is kept separately in `results/milestone1/benchmark_first_attempt_background_load/`. Memory results are inconclusive.
- The factorized matrices are not close to low rank, and no recovery fine-tuning was tried.

## Evidence

- Test: [`summary.json`](../results/final/test/summary.json), [`per_query.json`](../results/final/test/per_query.json), [`tables.md`](../results/final/test/tables.md)
- Development: [Milestone 1 report](../results/milestone1/milestone1_report.md), [Milestone 2 report](../results/milestone2/milestone2_report.md)
- ONNX checks: [`export_parity.json`](../results/milestone1/export_parity.json), [`quantization.json`](../results/milestone1/quantization.json)
- Low rank: [`compression_budget768.json`](../results/milestone2/compression_budget768.json), [rank manifests](../artifacts/lowrank/)
- Data and models: [DATA_AND_MODELS.md](DATA_AND_MODELS.md)
