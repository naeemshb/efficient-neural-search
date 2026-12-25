# Milestone 2 compact report (generated)

Development data only. Explanations are in `docs/RESEARCH_NOTE.md`.

| Variant | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| adaptive_budget1024 | 0.6977 | 0.6693 | 0.8060 |
| adaptive_budget512 | 0.6904 | 0.6602 | 0.8060 |
| adaptive_budget768 | 0.6982 | 0.6676 | 0.8060 |
| dense | 0.7019 | 0.6754 | 0.8060 |
| uniform_budget1024 | 0.7017 | 0.6728 | 0.8060 |
| uniform_budget512 | 0.6904 | 0.6602 | 0.8060 |
| uniform_budget768 | 0.6995 | 0.6685 | 0.8060 |

| Comparison | Mean | Interval (queries) | Interval (groups) | Better / worse | Lists reordered | Top-1 changed |
|---|---:|---|---|---:|---:|---:|
| adaptive - dense, budget 1024 | -0.0041 | [-0.0137, +0.0037] | [-0.0138, +0.0041] | 9 / 7 | 160 | 13 |
| adaptive - dense, budget 512 | -0.0115 | [-0.0297, +0.0063] | [-0.0375, +0.0169] | 15 / 25 | 161 | 32 |
| adaptive - dense, budget 768 | -0.0037 | [-0.0206, +0.0131] | [-0.0268, +0.0226] | 16 / 13 | 161 | 30 |
| adaptive - uniform, budget 1024 (optional sensitivity) | -0.0039 | [-0.0138, +0.0054] | [-0.0177, +0.0067] | 6 / 7 | 154 | 7 |
| adaptive - uniform, budget 512 (optional sensitivity) | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | 0 / 0 | 0 | 0 |
| adaptive - uniform, budget 768 (primary) | -0.0013 | [-0.0034, +0.0002] | [-0.0035, +0.0002] | 2 / 4 | 142 | 3 |
| uniform - dense, budget 1024 | -0.0002 | [-0.0113, +0.0106] | [-0.0115, +0.0109] | 11 / 10 | 161 | 17 |
| uniform - dense, budget 512 | -0.0115 | [-0.0297, +0.0063] | [-0.0375, +0.0169] | 15 / 25 | 161 | 32 |
| uniform - dense, budget 768 | -0.0024 | [-0.0193, +0.0142] | [-0.0252, +0.0238] | 16 / 11 | 161 | 31 |

| Matrix | Uniform rank | Energy | Rel. error | Adaptive rank | Energy | Rel. error |
|---|---:|---:|---:|---:|---:|---:|
| bert.encoder.layer.0.intermediate.dense | 192 | 0.8244 | 0.4191 | 192 | 0.8244 | 0.4191 |
| bert.encoder.layer.0.output.dense | 192 | 0.8558 | 0.3797 | 176 | 0.8297 | 0.4126 |
| bert.encoder.layer.1.intermediate.dense | 192 | 0.8123 | 0.4333 | 208 | 0.8400 | 0.4000 |
| bert.encoder.layer.1.output.dense | 192 | 0.8506 | 0.3865 | 192 | 0.8506 | 0.3865 |

| Variant | p50 ms | p95 ms | Lists/s | Peak RSS MiB | Parameters |
|---|---:|---:|---:|---:|---:|
| torch_cpu_adaptive | 120.0 | 136.9 | 8.34 | 670 | 14,731,009 |
| torch_cpu_dense | 130.8 | 143.6 | 7.70 | 687 | 15,615,745 |
| torch_cpu_uniform | 119.3 | 132.6 | 8.44 | 677 | 14,731,009 |

uniform: 56.20 MiB serialized (dense 59.57 MiB), targeted reduction 37.5000%, whole model 5.6657%.

adaptive: 56.20 MiB serialized (dense 59.57 MiB), targeted reduction 37.5000%, whole model 5.6657%.

Figures: `docs/figures/m2_ranks_and_spectra.png`, `docs/figures/m2_quality_vs_p95.png`. Proposed frozen configuration: `results/frozen/proposed_frozen_config.json` (commit 0e32b15).
