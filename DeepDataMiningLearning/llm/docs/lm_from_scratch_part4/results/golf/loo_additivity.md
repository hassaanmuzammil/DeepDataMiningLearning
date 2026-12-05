# Leave-one-out vs. single-technique effects

Effect = bpb(with the technique) − bpb(without it); negative = helps. Per seed, then averaged.

## In-stack metric: val_bpb (non-overlapping windows, before quantization)

Noise floor: single sweep 0.0024 (val_bpb), leave-one-out sweep 0.0019 (val_bpb).

| technique | single effect (val_bpb) | p | verdict | in-stack effect | per seed | p | verdict | in-stack / single |
|---|---:|---:|---|---:|---|---:|---|---:|
| `deeper8_int6` / `no_deeper8_int6` | -0.0112 ± 0.0032 | 0.027 | **helps** | -0.0173 ± 0.0016 | -0.0155 / -0.0185 / -0.0179 | 0.003 | **helps** | 1.55 |
| `xsa3` / `no_xsa` | -0.0073 ± 0.0022 | 0.028 | **helps** | -0.0029 ± 0.0033 | -0.0018 / -0.0004 / -0.0066 | 0.259 | consistent, < 2× noise | 0.40 |
| `leaky_relu2` / `no_leaky_relu2` | -0.0055 ± 0.0009 | 0.009 | **helps** | -0.0065 ± 0.0007 | -0.0056 / -0.0067 / -0.0070 | 0.004 | **helps** | 1.18 |
| `value_residual` / `no_value_residual` | -0.0045 ± 0.0015 | 0.035 | consistent, < 2× noise | -0.0090 ± 0.0033 | -0.0067 / -0.0075 / -0.0128 | 0.042 | **helps** | 2.02 |
| `canon4` / `no_canon` | -0.0042 ± 0.0011 | 0.022 | consistent, < 2× noise | +0.0005 ± 0.0034 | +0.0036 / +0.0010 / -0.0031 | 0.808 | no effect (mixed signs) | -0.13 |
| `depth_recur` / `no_depth_recur` | -0.0041 ± 0.0016 | 0.047 | consistent, < 2× noise | -0.0028 ± 0.0003 | -0.0032 / -0.0028 / -0.0025 | 0.005 | consistent, < 2× noise | 0.70 |
| `mtp1_w01` / `no_mtp` | -0.0040 ± 0.0035 | 0.185 | consistent, < 2× noise | -0.0009 ± 0.0036 | +0.0023 / -0.0001 / -0.0049 | 0.707 | no effect (mixed signs) | 0.23 |

- Σ single effects: **-0.0406** (per seed -0.0506 / -0.0389 / -0.0323)
- Σ in-stack (leave-one-out) effects: **-0.0389**
- measured total, stack − baseline (val_bpb, same seeds): **-0.0427** ± 0.0021 (per seed -0.0442 / -0.0403 / -0.0437, p = 0.00082)
- measured / Σ single = 1.05

## In-stack metric: final metric: quant_val_bpb (int-N + lzma round trip, sliding stride 64)

Noise floor: single sweep 0.0024 (val_bpb), leave-one-out sweep 0.0022 (quant_val_bpb).

| technique | single effect (val_bpb) | p | verdict | in-stack effect | per seed | p | verdict | in-stack / single |
|---|---:|---:|---|---:|---|---:|---|---:|
| `deeper8_int6` / `no_deeper8_int6` | -0.0112 ± 0.0032 | 0.027 | **helps** | -0.0161 ± 0.0017 | -0.0142 / -0.0170 / -0.0173 | 0.004 | **helps** | 1.44 |
| `xsa3` / `no_xsa` | -0.0073 ± 0.0022 | 0.028 | **helps** | -0.0023 ± 0.0041 | -0.0010 / +0.0010 / -0.0068 | 0.433 | no effect (mixed signs) | 0.31 |
| `leaky_relu2` / `no_leaky_relu2` | -0.0055 ± 0.0009 | 0.009 | **helps** | -0.0057 ± 0.0009 | -0.0046 / -0.0061 / -0.0063 | 0.009 | **helps** | 1.03 |
| `value_residual` / `no_value_residual` | -0.0045 ± 0.0015 | 0.035 | consistent, < 2× noise | -0.0110 ± 0.0042 | -0.0081 / -0.0091 / -0.0158 | 0.046 | **helps** | 2.46 |
| `canon4` / `no_canon` | -0.0042 ± 0.0011 | 0.022 | consistent, < 2× noise | +0.0006 ± 0.0036 | +0.0037 / +0.0014 / -0.0033 | 0.799 | no effect (mixed signs) | -0.14 |
| `depth_recur` / `no_depth_recur` | -0.0041 ± 0.0016 | 0.047 | consistent, < 2× noise | -0.0029 ± 0.0004 | -0.0034 / -0.0026 / -0.0028 | 0.007 | consistent, < 2× noise | 0.73 |
| `mtp1_w01` / `no_mtp` | -0.0040 ± 0.0035 | 0.185 | consistent, < 2× noise | -0.0005 ± 0.0044 | +0.0032 / +0.0006 / -0.0054 | 0.851 | no effect (mixed signs) | 0.14 |

