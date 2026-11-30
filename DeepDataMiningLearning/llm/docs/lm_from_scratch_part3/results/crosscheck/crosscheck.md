| model | n | acc lm_eval | acc ours | acc_norm lm_eval | acc_norm ours | predictions that differ (acc / acc_norm) | max abs log-lik diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 300 | 0.6833 | 0.6833 | 0.6633 | 0.6633 | 0 / 0 | 8.77e-05 |
| Qwen2.5-0.5B | 300 | 0.5967 | 0.5967 | 0.5700 | 0.5700 | 0 / 0 | 8.01e-05 |

| model | acc_norm (chars) | acc_norm (tokens) | Δ | flips | right→wrong | wrong→right | wrong→wrong | chars/token: all choices | chosen by char rule | chosen by token rule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 0.6633 ± 0.027 | 0.6233 | -0.0400 | 76 (25.3%) | 35 | 23 | 18 | 5.67 | 7.02 | 4.50 |
| Qwen2.5-0.5B | 0.5700 ± 0.029 | 0.5533 | -0.0167 | 90 (30.0%) | 35 | 30 | 25 | 5.39 | 6.49 | 4.26 |
