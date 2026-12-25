### Retrieval (official test, 300 queries)

| Queries | BM25 Recall@20 | Queries with no relevant candidate | Queries with a relevant candidate |
|---:|---:|---:|---:|
| 300 | 0.8323 | 45 (15.0%) | 255 |

### All queries (a retrieval miss scores zero)

| Variant | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.6519 | 0.6186 | 0.7740 |
| Qwen3-Reranker-0.6B teacher | 0.7354 | 0.7116 | 0.8289 |
| MiniLM-L2 pretrained | 0.6529 | 0.6162 | 0.7966 |
| MiniLM-L2 supervised, seed 42 | 0.7023 | 0.6709 | 0.8223 |
| MiniLM-L2 supervised, seed 43 | 0.6982 | 0.6652 | 0.8189 |
| MiniLM-L2 supervised, seed 44 | 0.6960 | 0.6647 | 0.8123 |
| MiniLM-L2 distilled, seed 42 | 0.7022 | 0.6719 | 0.8189 |
| MiniLM-L2 distilled, seed 43 | 0.6989 | 0.6659 | 0.8223 |
| MiniLM-L2 distilled, seed 44 | 0.7016 | 0.6704 | 0.8223 |
| Distilled seed 42, ONNX FP32 | 0.7022 | 0.6719 | 0.8189 |
| Distilled seed 42, ONNX INT8 | 0.7051 | 0.6762 | 0.8156 |
| Distilled seed 42, uniform rank 192 | 0.7007 | 0.6683 | 0.8156 |
| Distilled seed 42, adaptive ranks | 0.6991 | 0.6661 | 0.8156 |

### Conditional on a relevant candidate (255 queries, secondary)

| Variant | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.7669 | 0.7278 | 0.9106 |
| Qwen3-Reranker-0.6B teacher | 0.8652 | 0.8372 | 0.9752 |
| MiniLM-L2 pretrained | 0.7682 | 0.7250 | 0.9372 |
| MiniLM-L2 supervised, seed 42 | 0.8263 | 0.7893 | 0.9674 |
| MiniLM-L2 supervised, seed 43 | 0.8214 | 0.7826 | 0.9635 |
| MiniLM-L2 supervised, seed 44 | 0.8188 | 0.7819 | 0.9556 |
| MiniLM-L2 distilled, seed 42 | 0.8261 | 0.7905 | 0.9635 |
| MiniLM-L2 distilled, seed 43 | 0.8223 | 0.7834 | 0.9674 |
| MiniLM-L2 distilled, seed 44 | 0.8254 | 0.7887 | 0.9674 |
| Distilled seed 42, ONNX FP32 | 0.8261 | 0.7905 | 0.9635 |
| Distilled seed 42, ONNX INT8 | 0.8295 | 0.7955 | 0.9595 |
| Distilled seed 42, uniform rank 192 | 0.8244 | 0.7863 | 0.9595 |
| Distilled seed 42, adaptive ranks | 0.8224 | 0.7837 | 0.9595 |

### Planned comparisons (absolute NDCG@10 difference)

| Comparison | Mean | 95% interval, queries | 95% interval, groups | Better / worse / identical | Top document changed |
|---|---:|---|---|---:|---:|
| distilled - supervised, seed 42 | −0.0002 | [−0.0074, +0.0071] | [−0.0078, +0.0072] | 19 / 20 / 261 | 32 |
| distilled - supervised, seed 43 | +0.0007 | [−0.0066, +0.0076] | [−0.0067, +0.0080] | 23 / 17 / 260 | 30 |
| distilled - supervised, seed 44 | +0.0056 | [−0.0012, +0.0127] | [−0.0012, +0.0127] | 22 / 19 / 259 | 27 |
| distilled - supervised, per-query mean over seeds | +0.0021 | [−0.0030, +0.0070] | [−0.0030, +0.0070] | 35 / 28 / 237 | n/a |
| ONNX INT8 - ONNX FP32 | +0.0029 | [−0.0037, +0.0095] | [−0.0034, +0.0093] | 19 / 11 / 270 | 20 |
| adaptive - uniform, total rank 768 | −0.0016 | [−0.0082, +0.0047] | [−0.0087, +0.0057] | 8 / 7 / 285 | 11 |
| Qwen teacher - MiniLM pretrained | +0.0825 | [+0.0560, +0.1097] | [+0.0514, +0.1151] | 77 / 23 / 200 | 106 |
| Qwen teacher - distilled seed 42 (descriptive) | +0.0333 | [+0.0110, +0.0555] | [+0.0086, +0.0595] | 51 / 32 / 217 | 99 |
| uniform - dense, total rank 768 (descriptive) | −0.0014 | [−0.0124, +0.0097] | [−0.0128, +0.0101] | 26 / 25 / 249 | 45 |
| adaptive - dense, total rank 768 (descriptive) | −0.0031 | [−0.0151, +0.0087] | [−0.0155, +0.0093] | 27 / 27 / 246 | 49 |

Groups: 247 dependence groups, largest 4 queries.

### Overlap sensitivity: Shares a relevant document with a fitting query (148 queries)

| Variant | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.6619 | 0.6354 | 0.7703 |
| Qwen3-Reranker-0.6B teacher | 0.7592 | 0.7381 | 0.8485 |
| MiniLM-L2 pretrained | 0.6557 | 0.6203 | 0.7979 |
| MiniLM-L2 supervised, seed 42 | 0.7490 | 0.7261 | 0.8418 |
| MiniLM-L2 supervised, seed 43 | 0.7423 | 0.7167 | 0.8418 |
| MiniLM-L2 supervised, seed 44 | 0.7359 | 0.7092 | 0.8350 |
| MiniLM-L2 distilled, seed 42 | 0.7362 | 0.7099 | 0.8418 |
| MiniLM-L2 distilled, seed 43 | 0.7333 | 0.7060 | 0.8418 |
| MiniLM-L2 distilled, seed 44 | 0.7333 | 0.7069 | 0.8418 |
| Distilled seed 42, ONNX FP32 | 0.7362 | 0.7099 | 0.8418 |
| Distilled seed 42, ONNX INT8 | 0.7364 | 0.7098 | 0.8418 |
| Distilled seed 42, uniform rank 192 | 0.7347 | 0.7068 | 0.8350 |
| Distilled seed 42, adaptive ranks | 0.7290 | 0.6990 | 0.8350 |

| Comparison | Mean | 95% interval, queries |
|---|---:|---|
| distilled - supervised, seed 42 | −0.0128 | [−0.0226, −0.0048] |
| distilled - supervised, seed 43 | −0.0090 | [−0.0216, +0.0014] |
| distilled - supervised, seed 44 | −0.0026 | [−0.0131, +0.0075] |
| distilled - supervised, per-query mean over seeds | −0.0081 | [−0.0159, −0.0013] |
| ONNX INT8 - ONNX FP32 | +0.0002 | [−0.0091, +0.0089] |
| adaptive - uniform, total rank 768 | −0.0058 | [−0.0162, +0.0036] |
| Qwen teacher - MiniLM pretrained | +0.1036 | [+0.0629, +0.1459] |
| Qwen teacher - distilled seed 42 (descriptive) | +0.0230 | [−0.0064, +0.0537] |
| uniform - dense, total rank 768 (descriptive) | −0.0015 | [−0.0164, +0.0135] |
| adaptive - dense, total rank 768 (descriptive) | −0.0073 | [−0.0240, +0.0088] |

### Overlap sensitivity: No relevant document shared with fitting queries (152 queries)

| Variant | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.6422 | 0.6023 | 0.7776 |
| Qwen3-Reranker-0.6B teacher | 0.7122 | 0.6859 | 0.8099 |
| MiniLM-L2 pretrained | 0.6503 | 0.6123 | 0.7954 |
| MiniLM-L2 supervised, seed 42 | 0.6569 | 0.6171 | 0.8033 |
| MiniLM-L2 supervised, seed 43 | 0.6553 | 0.6151 | 0.7967 |
| MiniLM-L2 supervised, seed 44 | 0.6572 | 0.6212 | 0.7901 |
| MiniLM-L2 distilled, seed 42 | 0.6690 | 0.6350 | 0.7967 |
| MiniLM-L2 distilled, seed 43 | 0.6655 | 0.6269 | 0.8033 |
| MiniLM-L2 distilled, seed 44 | 0.6707 | 0.6349 | 0.8033 |
| Distilled seed 42, ONNX FP32 | 0.6690 | 0.6350 | 0.7967 |
| Distilled seed 42, ONNX INT8 | 0.6746 | 0.6435 | 0.7901 |
| Distilled seed 42, uniform rank 192 | 0.6676 | 0.6309 | 0.7967 |
| Distilled seed 42, adaptive ranks | 0.6700 | 0.6341 | 0.7967 |

| Comparison | Mean | 95% interval, queries |
|---|---:|---|
| distilled - supervised, seed 42 | +0.0121 | [+0.0019, +0.0238] |
| distilled - supervised, seed 43 | +0.0102 | [+0.0032, +0.0187] |
| distilled - supervised, seed 44 | +0.0135 | [+0.0055, +0.0233] |
| distilled - supervised, per-query mean over seeds | +0.0120 | [+0.0062, +0.0187] |
| ONNX INT8 - ONNX FP32 | +0.0056 | [−0.0036, +0.0154] |
| adaptive - uniform, total rank 768 | +0.0024 | [−0.0056, +0.0106] |
| Qwen teacher - MiniLM pretrained | +0.0619 | [+0.0291, +0.0961] |
| Qwen teacher - distilled seed 42 (descriptive) | +0.0432 | [+0.0118, +0.0755] |
| uniform - dense, total rank 768 (descriptive) | −0.0014 | [−0.0178, +0.0144] |
| adaptive - dense, total rank 768 (descriptive) | +0.0010 | [−0.0167, +0.0181] |

### Development and test side by side (different query sets; not pooled)

| Variant | Development NDCG@10 (161 queries) | Test NDCG@10 (300 queries) |
|---|---:|---:|
| BM25 (retrieval order) | 0.6444 | 0.6519 |
| Qwen3-Reranker-0.6B teacher | 0.7294 | 0.7354 |
| MiniLM-L2 pretrained | 0.6459 | 0.6529 |
| MiniLM-L2 supervised, seed 42 | 0.6920 | 0.7023 |
| MiniLM-L2 supervised, seed 43 | 0.6944 | 0.6982 |
| MiniLM-L2 supervised, seed 44 | 0.6953 | 0.6960 |
| MiniLM-L2 distilled, seed 42 | 0.7019 | 0.7022 |
| MiniLM-L2 distilled, seed 43 | 0.7076 | 0.6989 |
| MiniLM-L2 distilled, seed 44 | 0.7015 | 0.7016 |
| Distilled seed 42, ONNX FP32 | 0.7019 | 0.7022 |
| Distilled seed 42, ONNX INT8 | 0.7026 | 0.7051 |
| Distilled seed 42, uniform rank 192 | 0.6995 | 0.7007 |
| Distilled seed 42, adaptive ranks | 0.6982 | 0.6991 |

| Comparison | Development mean and interval | Test mean and interval |
|---|---|---|
| distilled - supervised, seed 42 | +0.0098 [+0.0014, +0.0198] | −0.0002 [−0.0074, +0.0071] |
| distilled - supervised, seed 43 | +0.0131 [+0.0040, +0.0243] | +0.0007 [−0.0066, +0.0076] |
| distilled - supervised, seed 44 | +0.0063 [−0.0048, +0.0177] | +0.0056 [−0.0012, +0.0127] |
| distilled - supervised, per-query mean over seeds | +0.0097 [+0.0018, +0.0191] | +0.0021 [−0.0030, +0.0070] |
| ONNX INT8 - ONNX FP32 | +0.0008 [−0.0066, +0.0079] | +0.0029 [−0.0037, +0.0095] |
| adaptive - uniform, total rank 768 | −0.0013 [−0.0034, +0.0002] | −0.0016 [−0.0082, +0.0047] |
| Qwen teacher - MiniLM pretrained | +0.0835 [+0.0502, +0.1196] | +0.0825 [+0.0560, +0.1097] |
| Qwen teacher - distilled seed 42 (descriptive) | +0.0275 [+0.0015, +0.0544] | +0.0333 [+0.0110, +0.0555] |
| uniform - dense, total rank 768 (descriptive) | −0.0024 [−0.0193, +0.0142] | −0.0014 [−0.0124, +0.0097] |
| adaptive - dense, total rank 768 (descriptive) | −0.0037 [−0.0206, +0.0131] | −0.0031 [−0.0151, +0.0087] |
