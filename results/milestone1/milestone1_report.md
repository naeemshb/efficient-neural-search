# Milestone 1 report: distillation and INT8 inference

*Public copy. This report was generated before the test evaluation and describes development data. The claim-text column of the error analysis is removed here because SciFact text is not redistributed; query ids are kept.*

All numbers are on the 161 development queries with the fixed BM25 top 20. The official test split has not been evaluated. Decisions here are development decisions, not final evidence.

## Ranking quality on development data (all queries; a retrieval miss scores zero)

| Method | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.6444 | 0.6100 | 0.7654 |
| Qwen3-Reranker-0.6B (teacher) | 0.7294 | 0.7068 | 0.8029 |
| MiniLM-L2, pretrained | 0.6459 | 0.6205 | 0.7530 |
| MiniLM-L2, supervised, seed 42 | 0.6920 | 0.6618 | 0.8060 |
| MiniLM-L2, supervised, seed 43 | 0.6944 | 0.6628 | 0.8060 |
| MiniLM-L2, supervised, seed 44 | 0.6953 | 0.6667 | 0.8060 |
| MiniLM-L2, distilled, seed 42 | 0.7019 | 0.6754 | 0.8060 |
| MiniLM-L2, distilled, seed 43 | 0.7076 | 0.6817 | 0.8122 |
| MiniLM-L2, distilled, seed 44 | 0.7015 | 0.6735 | 0.8122 |
| Distilled seed 42, ONNX FP32 | 0.7019 | 0.6754 | 0.8060 |
| Distilled seed 42, ONNX INT8 | 0.7026 | 0.6772 | 0.8060 |

Candidate retrieval: BM25 Recall@20 = 0.8122; 18.0% of queries have no relevant document in the shortlist, and those queries score zero for every reranker.

## Planned comparisons (absolute NDCG@10 differences)

| Comparison | Mean | Paired 95% interval over queries | Interval resampling dependence groups | Better / worse queries |
|---|---:|---|---|---:|
| ONNX INT8 - ONNX FP32 | +0.0008 | [-0.0066, +0.0079] | [-0.0064, +0.0078] | 11 / 8 |
| Qwen teacher - MiniLM pretrained | +0.0835 | [+0.0502, +0.1196] | [+0.0439, +0.1278] | 39 / 6 |
| Qwen teacher - distilled seed 42 (descriptive) | +0.0275 | [+0.0015, +0.0544] | [+0.0009, +0.0565] | 21 / 15 |
| distilled - supervised, per-query mean over seeds | +0.0097 | [+0.0018, +0.0191] | [+0.0009, +0.0196] | 22 / 12 |
| distilled - supervised, seed 42 | +0.0098 | [+0.0014, +0.0198] | [+0.0008, +0.0206] | 13 / 7 |
| distilled - supervised, seed 43 | +0.0131 | [+0.0040, +0.0243] | [+0.0036, +0.0246] | 14 / 5 |
| distilled - supervised, seed 44 | +0.0063 | [-0.0048, +0.0177] | [-0.0073, +0.0182] | 12 / 7 |
| distilled seed 42 - MiniLM pretrained | +0.0560 | [+0.0312, +0.0839] | [+0.0227, +0.0976] | 32 / 9 |
| supervised seed 42 - MiniLM pretrained | +0.0462 | [+0.0213, +0.0732] | [+0.0143, +0.0836] | 31 / 12 |

Intervals use 10,000 paired bootstrap draws with seed 2026. The grouped column resamples the 100 groups of claims that share evidence or wording. Intervals describe query variability only. Training variability is shown by the three seeds: distilled minus supervised per seed is +0.0098 (seed 42), +0.0131 (seed 43), +0.0063 (seed 44). An interval that spans zero leaves the direction uncertain.

## Secondary analysis: queries with at least one relevant candidate

132 of 161 queries. Kept separate from the primary outcome.

| Method | NDCG@10 | MRR@10 |
|---|---:|---:|
| BM25 (retrieval order) | 0.7860 | 0.7440 |
| Qwen3-Reranker-0.6B (teacher) | 0.8897 | 0.8620 |
| MiniLM-L2, pretrained | 0.7878 | 0.7569 |
| MiniLM-L2, supervised, seed 42 | 0.8441 | 0.8072 |
| MiniLM-L2, supervised, seed 43 | 0.8470 | 0.8084 |
| MiniLM-L2, supervised, seed 44 | 0.8480 | 0.8132 |
| MiniLM-L2, distilled, seed 42 | 0.8561 | 0.8238 |
| MiniLM-L2, distilled, seed 43 | 0.8630 | 0.8314 |
| MiniLM-L2, distilled, seed 44 | 0.8557 | 0.8215 |
| Distilled seed 42, ONNX FP32 | 0.8561 | 0.8238 |
| Distilled seed 42, ONNX INT8 | 0.8570 | 0.8259 |

## Training

| Run | Selected epoch | Dev NDCG@10 by epoch (0 = pretrained) | Train seconds | Validation seconds | Peak RSS MiB |
|---|---:|---|---:|---:|---:|
| MiniLM-L2, supervised, seed 42 | 3 | 0.6459, 0.6805, 0.6860, 0.6920 | 164.3 | 19.8 | 1354 |
| MiniLM-L2, supervised, seed 43 | 3 | 0.6459, 0.6794, 0.6903, 0.6944 | 164.0 | 19.9 | 1358 |
| MiniLM-L2, supervised, seed 44 | 3 | 0.6459, 0.6753, 0.6930, 0.6953 | 164.1 | 19.9 | 1351 |
| MiniLM-L2, distilled, seed 42 | 3 | 0.6459, 0.6901, 0.6938, 0.7019 | 164.9 | 19.9 | 1354 |
| MiniLM-L2, distilled, seed 43 | 3 | 0.6459, 0.6897, 0.7044, 0.7076 | 164.9 | 19.9 | 1357 |
| MiniLM-L2, distilled, seed 44 | 3 | 0.6459, 0.6898, 0.6987, 0.7015 | 164.6 | 19.9 | 1363 |

Both arms use the same initial weights, lists, text spans, labels, shuffle order, AdamW (lr 2e-05, weight decay 0.01), gradient norm cap 1.0, 8 queries per update, constant learning rate and 3 epochs on MPS in FP32. The distilled arm adds the soft loss with alpha 0.5 and T 2.0. MPS runs are seeded but not guaranteed bitwise repeatable. Training curves: `docs/figures/m1_training_curves.png`.

Teacher scoring: 6460 fit pairs and 3220 development pairs cached; this run scored 8520 pairs in 20.8 minutes. 129 fit positives come from outside the BM25 top 20. Truncation at 512 tokens: 25.1% of fit pairs, 23.5% of development pairs.

## ONNX export parity (distilled, seed 42)

- Exporter: torch.onnx.export(dynamo=True); opset {'ai.onnx': 20}; checker passed; dynamic batch and sequence axes.
- PyTorch CPU FP32 vs ONNX Runtime CPU FP32 on 3220 development pairs, batches of 6 with a final batch of 4: max absolute logit error 2.15e-05; allclose at atol = rtol = 1e-4: True; queries with any ranking change: 0; mean top-10 overlap 1.0000.

## INT8 quantization

- Settings: onnxruntime.quantization.quantize_dynamic, weights QInt8, per-channel False, operators ['MatMul', 'Gemm'], activations quantized at run time.
- Integer weight tensors: 14 (3,686,784 int8 elements). Operators after conversion: DynamicQuantizeLinear 10, MatMul 4, MatMulInteger 14.
- Remaining MatMul or Gemm nodes: 4 (0 with a constant weight). Embeddings, layer normalization and biases stay FP32.
- Graph size: FP32 59.9 MiB, INT8 49.3 MiB.

## Local inference benchmark (M3 Pro, one query with 20 documents, warm, concurrency one)

| Variant | Runtime and settings | p50 ms | p95 ms | Lists/s | Peak RSS MiB | Stored weights MiB |
|---|---|---:|---:|---:|---:|---:|
| distilled MiniLM seed 42, ONNX Runtime CPU, FP32 | onnxruntime cpu, float32, batch 4, 4 intra-op / 1 inter-op threads | 277.0 | 317.9 | 3.60 | 938 | 59.9 |
| distilled MiniLM seed 42, ONNX Runtime CPU, dynamic INT8 | onnxruntime cpu, int8 weights, dynamic activations, batch 4, 4 intra-op / 1 inter-op threads | 163.7 | 187.9 | 6.11 | 925 | 49.3 |
| Qwen3-Reranker-0.6B, PyTorch MPS, FP32 | pytorch mps, float32, batch 1 | 2856.3 | 3335.9 | 0.35 | 3953 | 1136.4 (safetensors, not measured here) |
| distilled MiniLM seed 42, PyTorch CPU, FP32 | pytorch cpu, float32, batch 4, 4 intra-op / 1 inter-op threads | 129.1 | 146.1 | 7.74 | 674 | 59.6 |

Three fresh-process runs per variant, 5 warm-up lists then 50 timed lists per run (150 pooled), model order rotated. Timed path: tokenization from raw text, inference, score transfer, sort. Power: Now drawing from 'AC Power'. Tokenizer and config files add 0.68 MiB. Compare speed and memory only within a runtime: the ONNX FP32 and INT8 rows are the matched pair. The teacher row is a different backend and model and is shown for scale only.

Per-run p50 / p95 ms: onnx_fp32: 261.3/286.2, 290.6/325.7, 290.3/316.7; onnx_int8: 160.0/179.2, 173.6/194.4, 163.3/180.1; teacher_mps: 2854.2/3333.7, 2859.9/3335.7, 2857.3/3335.4; torch_cpu_distilled: 129.1/146.1, 130.1/146.5, 129.1/144.6.

## Checks

- Original student: weights sha256 `88f11fa671e11c53…`, reloaded and rescored on 50 pilot queries with max absolute difference 0.0e+00 from the pilot scores.
- Selected checkpoints reloaded on CPU vs scores recorded on MPS during training, max absolute difference: distilled_seed42 9.1e-06, distilled_seed43 7.6e-06, distilled_seed44 7.6e-06, supervised_seed42 9.5e-06, supervised_seed43 5.7e-06, supervised_seed44 7.2e-06.
- ONNX scoring policy: batches of 4 pairs in candidate order, as in the benchmark; dynamic INT8 activation ranges depend on batch composition.

## Error analysis: distilled seed 42 against supervised seed 42

13 queries improved, 7 degraded, 141 unchanged.

**Largest improvements**

| Query | NDCG@10 change | First relevant rank: BM25 / supervised / distilled / Qwen |
|---|---:|---|
| 1058 | +0.369 | 1 / 2 / 1 / 1 |
| 390 | +0.369 | 3 / 2 / 1 / 2 |
| 305 | +0.369 | 1 / 2 / 1 / 1 |
| 726 | +0.226 | 2 / 2 / 1 / 1 |
| 858 | +0.131 | 4 / 3 / 2 / 1 |

**Largest degradations**

| Query | NDCG@10 change | First relevant rank: BM25 / supervised / distilled / Qwen |
|---|---:|---|
| 1387 | -0.167 | 14 / 3 / 7 / 9 |
| 79 | -0.131 | 2 / 2 / 3 / 2 |
| 90 | -0.044 | 7 / 4 / 5 / 2 |
| 383 | -0.044 | 13 / 4 / 5 / 4 |
| 89 | -0.041 | 7 / 4 / 5 / 2 |


## Notes and limits

- Every run selected the last epoch, so development NDCG@10 was still rising at the 3-epoch limit. The epoch limit was fixed in advance and was not extended.
- Development queries were used for checkpoint selection, so these numbers are optimistic for the trained students.
- The benchmark was run twice. The first attempt coincided with a macOS background job and is kept unchanged in `results/milestone1/benchmark_first_attempt_background_load/`; the table above is the rerun.
- ONNX Runtime FP32 and PyTorch CPU FP32 are different runtimes. Their gap is an observation about these two configurations, not an effect of compression.
- Seed 42 remains the source checkpoint for quantization and for the low-rank study regardless of which seed scored highest.
