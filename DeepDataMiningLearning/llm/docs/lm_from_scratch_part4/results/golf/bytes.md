Artifact = compressed model + code bytes (baseline (L5): 26.1 kB code), (final stack: 26.1 kB code); budget 6.5 MB. Round-trip bpb is measured with non-overlapping windows (stride 0), so the gap is the cost of quantization alone.

| model | bits | compressor | model MB | artifact MB (max over seeds) | bits/param | round-trip bpb | quantization cost (bpb) | fits 6.5 MB |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| baseline (L5) | 8 | lzma | 6.091 | 6.120 | 7.38 | 1.6352 ± 0.0026 | +0.0001 ± 0.0000 | yes |
| final stack | 8 | zlib | 8.044 | 8.072 | 7.41 | 1.5924 ± 0.0027 | +0.0001 ± 0.0000 | no |
| final stack | 8 | lzma | 8.059 | 8.086 | 7.42 | 1.5924 ± 0.0027 | +0.0001 ± 0.0000 | no |
| final stack | 6 | zlib | 6.102 | 6.129 | 5.62 | 1.5934 ± 0.0028 | +0.0010 ± 0.0001 | yes |
| final stack | 6 | lzma | 5.926 | 5.959 | 5.46 | 1.5934 ± 0.0028 | +0.0010 ± 0.0001 | yes |
| final stack | 5 | zlib | 5.388 | 5.415 | 4.96 | 1.5970 ± 0.0027 | +0.0047 ± 0.0002 | yes |
| final stack | 5 | lzma | 4.955 | 5.008 | 4.57 | 1.5970 ± 0.0027 | +0.0047 ± 0.0002 | yes |
| final stack | 4 | zlib | 4.284 | 4.312 | 3.95 | 1.6123 ± 0.0026 | +0.0199 ± 0.0004 | yes |
| final stack | 4 | lzma | 3.996 | 4.034 | 3.68 | 1.6123 ± 0.0026 | +0.0199 ± 0.0004 | yes |
