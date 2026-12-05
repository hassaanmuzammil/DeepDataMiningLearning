metric `quant_val_bpb` (lower is better); seeds [7, 42, 1337]; noise floor (median within-run seed std) = 0.0022

| run | mean ± std | per seed | non-emb params | tokens | train time | tok/s | peak MB |
|---|---:|---|---:|---:|---:|---:|---:|
| `stack` | 1.5453 ± 0.0033 | 1.5471 / 1.5473 / 1.5416 | 8.29M | 41.0M | 2.84 min | 0.24M | 2746 |
| `no_deeper8_int6` | 1.5615 ± 0.0027 | 1.5613 / 1.5643 / 1.5588 | 6.22M | 41.0M | 2.27 min | 0.30M | 2296 |
| `no_xsa` | 1.5476 ± 0.0011 | 1.5482 / 1.5463 / 1.5484 | 8.29M | 41.0M | 2.73 min | 0.25M | 2708 |
| `no_leaky_relu2` | 1.5510 ± 0.0029 | 1.5517 / 1.5534 / 1.5478 | 8.29M | 41.0M | 2.84 min | 0.24M | 2746 |
| `no_value_residual` | 1.5563 ± 0.0011 | 1.5552 / 1.5564 / 1.5574 | 8.29M | 41.0M | 2.78 min | 0.25M | 2715 |
| `no_canon` | 1.5447 ± 0.0013 | 1.5434 / 1.5460 / 1.5449 | 8.28M | 41.0M | 2.59 min | 0.26M | 2683 |
| `no_depth_recur` | 1.5483 ± 0.0034 | 1.5505 / 1.5499 / 1.5444 | 8.29M | 41.0M | 2.53 min | 0.27M | 2310 |
| `no_mtp` | 1.5459 ± 0.0017 | 1.5439 / 1.5467 / 1.5470 | 8.29M | 41.0M | 2.69 min | 0.25M | 2633 |

| comparison (B − A) | mean diff | per seed | paired p | resolved? |
|---|---:|---|---:|---|
| `no_deeper8_int6` − `stack` | +0.0161 | +0.0142 / +0.0170 / +0.0173 | 0.004 | yes |
| `no_xsa` − `stack` | +0.0023 | +0.0010 / -0.0010 / +0.0068 | 0.433 | not resolved |
| `no_leaky_relu2` − `stack` | +0.0057 | +0.0046 / +0.0061 / +0.0063 | 0.009 | yes |
| `no_value_residual` − `stack` | +0.0110 | +0.0081 / +0.0091 / +0.0158 | 0.046 | yes |
| `no_canon` − `stack` | -0.0006 | -0.0037 / -0.0014 / +0.0033 | 0.799 | not resolved |
| `no_depth_recur` − `stack` | +0.0029 | +0.0034 / +0.0026 / +0.0028 | 0.007 | not resolved |
| `no_mtp` − `stack` | +0.0005 | -0.0032 / -0.0006 / +0.0054 | 0.851 | not resolved |
