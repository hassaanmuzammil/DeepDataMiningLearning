| model | full / linear layers | KV per token | context | KV cache (bf16) | linear-attn state | total cache | cache / weights |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B | 6 / 18 | 12 KiB | 32,768 | 0.38 GiB | 18.6 MiB | **0.39 GiB** | 0.11x |
| Qwen3.5-2B | 6 / 18 | 12 KiB | 262,144 | 3.00 GiB | 18.6 MiB | **3.02 GiB** | 0.86x |
| Qwen3.5-2B (all full attn) | 24 / 0 | 48 KiB | 32,768 | 1.50 GiB | 0.0 MiB | **1.50 GiB** | 0.43x |
| Qwen3.5-2B (all full attn) | 24 / 0 | 48 KiB | 262,144 | 12.00 GiB | 0.0 MiB | **12.00 GiB** | 3.42x |
| Qwen3-1.7B | 28 / 0 | 112 KiB | 32,768 | 3.50 GiB | 0.0 MiB | **3.50 GiB** | 1.09x |
| Qwen3-1.7B | 28 / 0 | 112 KiB | 262,144 | 28.00 GiB | 0.0 MiB | **28.00 GiB** | 8.74x |
| Qwen3.5-0.8B | 6 / 18 | 12 KiB | 32,768 | 0.38 GiB | 18.6 MiB | **0.39 GiB** | 0.28x |
| Qwen3.5-0.8B | 6 / 18 | 12 KiB | 262,144 | 3.00 GiB | 18.6 MiB | **3.02 GiB** | 2.15x |
| Qwen3-0.6B | 28 / 0 | 112 KiB | 32,768 | 3.50 GiB | 0.0 MiB | **3.50 GiB** | 3.15x |
| Qwen3-0.6B | 28 / 0 | 112 KiB | 262,144 | 28.00 GiB | 0.0 MiB | **28.00 GiB** | 25.22x |
