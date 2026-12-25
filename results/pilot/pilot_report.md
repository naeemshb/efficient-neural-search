# Pilot report

*Public copy. The example ranked list is removed here because SciFact claim and title text is not redistributed.*

Feasibility check on 50 development queries x 20 BM25 candidates. The test split was not used. These numbers are not a final result.

## Ranking quality (all pilot queries; a retrieval miss scores zero)

| Method | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 (retrieval order) | 0.5827 | 0.5442 | 0.7067 |
| MiniLM-L2, pretrained | 0.5980 | 0.5676 | 0.7167 |
| Qwen3-Reranker-0.6B | 0.6854 | 0.6546 | 0.7733 |

BM25 Recall@20 on these queries is 0.7933; 20.0% of queries have no positive in the shortlist.

| NDCG@10 difference | Mean | Paired 95% bootstrap interval |
|---|---:|---|
| qwen_teacher - minilm_pretrained | +0.0874 | [+0.0301, +0.1486] |
| qwen_teacher - bm25 | +0.1028 | [+0.0545, +0.1570] |
| minilm_pretrained - bm25 | +0.0153 | [-0.0487, +0.0847] |

Conditional view, kept separate from the primary numbers: on the 40 queries with a retrieved positive, NDCG@10 is BM25 (retrieval order) 0.7284, MiniLM-L2, pretrained 0.7475, Qwen3-Reranker-0.6B 0.8568.

## Inputs and checks

- Shared 512-token ceiling: 256 of 1000 pairs truncated (25.6%); mean length 413 teacher tokens and 349 student tokens.
- Teacher token ids: yes=9693, no=2152. Largest score differences: last-position shortcut vs full logits 1.1e-05, single vs left-padded batch 2.1e-05, batch order 0.0e+00, repeat run 0.0e+00.
- Student: single vs batched 5.2e-06, CPU vs MPS 1.7e-05.

## Cost on this machine

| Model and backend | Per 20-document list | Per pair | Peak process RSS |
|---|---:|---:|---:|
| Qwen teacher, MPS FP32, batch 1 | 2.86 s (median) | 145 ms | 4037 MiB |
| MiniLM pretrained, PyTorch CPU FP32, batch 20 | 141 ms (p50) | 7.1 ms | 1093 MiB (both backends, one process) |
| MiniLM pretrained, MPS FP32, batch 20 | 41 ms (p50) | 2.0 ms | same process |

MPS allocator sample for the teacher (reported separately, not added to RSS): 3779 MiB. Timings cover tokenization, inference and score transfer, not model loading. These are pilot timings, not the benchmark protocol.

Training smoke test on 16 fitting queries (lists of 10, MPS, 8 queries per update): supervised 0.101 s per query, distilled 0.086 s per query, peak RSS 759 MiB. All losses were finite.

## Estimated remaining workload

- Teacher scoring: 14520 pairs (6300 fit, 2220 development, 6000 test) at 145 ms per pair, about 35 minutes.
- Student training, 3 epochs with validation: about 7 minutes for one matched pair, about 22 minutes for seeds 42, 43 and 44.
- Timing measurement: about 10 minutes (3 fresh-process runs x (5 warm-up + 50 timed) lists; one teacher variant and six student variants at the pretrained PyTorch CPU speed; process start-up and model load not included).
- Fitting lists: 646 lists; 129 positives come from outside the BM25 top 20; 0 lists are longer than 10.

Disk use (MiB): .venv 975, data 12, artifacts 1, results 0.
