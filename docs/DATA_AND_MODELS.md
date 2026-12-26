# Data and model attribution

Checked on 24 December 2026.

## Data

**SciFact**, in the BEIR distribution.

- Source used: the BEIR archive `scifact.zip` (sha256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`).
- Licence: **the published sources do not agree.** The statements below were read on 24 December 2026.

  | Source | What it states |
  |---|---|
  | SciFact repository, `LICENSE.md` | Claims and evidence annotations (`claims_*.jsonl`): CC BY 4.0. Abstracts (`corpus.jsonl`, taken from S2ORC): ODC-By 1.0. Code: Apache 2.0. |
  | `allenai/scifact` dataset card on Hugging Face | Metadata and licensing section: CC BY-NC 2.0. The same section links to the repository `LICENSE.md`. |
  | BEIR paper, Appendix E | SciFact: CC BY-NC 2.0. |
  | `BeIR/scifact` mirror on Hugging Face | Metadata label: CC BY-SA 4.0. |

  I have not resolved the discrepancy. The archive used here is the BEIR distribution, which repackages the SciFact claims and abstracts.
- How I handle it: until the discrepancy is resolved, the data are treated as requiring attribution and as limited to non-commercial use, and no raw data is redistributed. Raw corpus text, queries and relevance files are not committed or redistributed. Bulk teacher scores and model weights derived from the data are not committed or redistributed. Aggregate and per-query metrics are published. The reports and result files in this repository contain query and document ids, metrics and hashes, and no claim, title or abstract text.
- Citations: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020. Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS 2021 Datasets and Benchmarks.

## Models

| Role | Checkpoint | Revision | Licence on the model card |
|---|---|---|---|
| Teacher | `Qwen/Qwen3-Reranker-0.6B` | `e61197ed45024b0ed8a2d74b80b4d909f1255473` | Apache-2.0 |
| Student | `cross-encoder/ms-marco-MiniLM-L2-v2` | `1b5cd67b15209f24824c50370e0397743aa9b787` | Apache-2.0 |

The student was pretrained on MS MARCO, which has its own non-commercial terms. Fine-tuned and compressed student weights are not redistributed.

## This repository

The [MIT License](../LICENSE) covers the original code in this repository. The datasets and model checkpoints retain their own terms, as described above.

## Sources

- https://huggingface.co/datasets/allenai/scifact
- https://github.com/allenai/scifact
- https://github.com/allenai/scifact/blob/master/LICENSE.md
- https://arxiv.org/abs/2104.08663
- https://huggingface.co/datasets/BeIR/scifact
- https://github.com/beir-cellar/beir/wiki/Datasets-available
