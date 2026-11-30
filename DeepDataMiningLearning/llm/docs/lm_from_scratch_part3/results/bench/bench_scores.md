| model | FineWeb bpb | ARC-Easy (acc_norm) | ARC-Challenge (acc_norm) | HellaSwag (acc_norm) | MMLU (acc, 0-shot) | GSM8K (5-shot, flexible EM) | IFEval (prompt strict) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 1.010 | 55.3 ± 2.9 | 27.7 ± 2.6 † | 43.7 ± 2.9 | 24.3 ± 0.4 † | 2.0 ± 1.4 † | — |
| SmolLM2-360M | 0.928 | 66.3 ± 2.7 | 36.3 ± 2.8 | 55.3 ± 2.9 | 26.2 ± 0.4 | 5.0 ± 2.2 | — |
| Qwen2.5-0.5B | 0.951 | — | — | — | — | 34.0 ± 4.7 | — |
| Qwen3-0.6B-Base | 0.953 | — | — | — | — | 52.0 ± 5.0 | — |
| Qwen3.5-0.8B-Base | 0.988 | — | — | — | — | 40.0 ± 4.9 | — |
| SmolLM2-360M-Instruct | 0.967 | 49.3 ± 2.9 | 34.3 ± 2.7 | 54.3 ± 2.9 | 24.2 ± 0.4 † | 2.0 ± 1.4 † | 33.8 ± 2.0 |
| Qwen2.5-0.5B-Instruct | 0.973 | — | — | — | — | 34.0 ± 4.7 | 26.1 ± 1.9 |
| Qwen3.5-0.8B | — | — | — | — | — | 45.0 ± 5.0 | — |
| *chance* | — | 25 | 25 | 25 | 25 | 0 | — |
| *n (questions)* | 570 kB | 300 | 300 | 300 | 10,908 | 100 | 541 |

† = within 2 standard errors of chance.
