# Qwen4 operator throughput on the M4 Max

Each cell shows **best / median / modeled reference** in GFLOP/s across the matched replays. The left pair of columns uses compact FP8 experts, the right pair uses expanded BF16. S indicates TileLang SME2 and T indicates PyTorch. A dash marks an omitted operator or an operation without counted floating-point arithmetic.

The model combines a measured compute reference with a theoretical bandwidth limit. For operations without a compute calibration, it shows only the bandwidth limit. Percentages above 100% are possible. See the [method and limitations](../DECODE.md), [interactive table](operators.html) and [timings and counts](operators.csv).

| Operator | Compact prefill | Compact decode | Expanded prefill | Expanded decode |
| --- | ---: | ---: | ---: | ---: |
| `attn_hyper_connection.block_inject_weight` | T 71.16 / 70.11 / 165.94 | T 3.62 / 3.55 / 165.94 | T 71.58 / 70.99 / 165.94 | T 3.23 / 3.22 / 165.94 |
| `attn_hyper_connection.hc_norm` | T 6.88 / 6.53 / 542.29 | T 2.26 / 2.17 / 455.09 | T 7.41 / 7.21 / 542.29 | T 1.87 / 1.87 / 455.09 |
| `attn_hyper_connection.input_mix_weight_down` | S 1122.26 / 1114.57 / 2005.78 | S 119.34 / 118.81 / 502.55 | S 1128.80 / 1126.74 / 2005.78 | S 119.48 / 119.36 / 502.55 |
| `attn_hyper_connection.input_mix_weight_up` | S 910.42 / 908.69 / 2005.78 | S 118.15 / 117.68 / 502.55 | S 920.25 / 913.64 / 2005.78 | S 119.61 / 119.45 / 502.55 |
| `embed_tokens` | T — | T — | T — | T — |
| `hyper_connection_mixer.hc_norm` | T 7.89 / 7.28 / 542.29 | T 2.25 / 2.17 / 455.09 | T 8.06 / 7.94 / 542.29 | T 1.96 / 1.94 / 455.09 |
| `hyper_connection_mixer.input_mix_weight_down` | S 1151.76 / 1117.77 / 2005.78 | S 118.86 / 118.85 / 502.55 | S 1184.67 / 1140.20 / 2005.78 | S 121.02 / 120.54 / 502.55 |
| `hyper_connection_mixer.input_mix_weight_up` | S 889.93 / 883.23 / 2005.78 | S 118.28 / 117.08 / 502.55 | S 926.92 / 904.32 / 2005.78 | S 119.63 / 119.38 / 502.55 |
| `linear_attn.conv_silu` | T 5.91 / 5.87 / 943.70 | S 1.80 / 1.77 / 121.33 | T 6.06 / 6.04 / 943.70 | S 1.84 / 1.83 / 121.33 |
| `linear_attn.gated_delta` | S 102.33 / 102.22 / 11879.43 | S 31.86 / 31.79 / 473.77 | S 102.48 / 102.45 / 11879.43 | S 31.86 / 31.81 / 473.77 |
| `linear_attn.in_proj_ab` | T 106.48 / 106.32 / 165.94 | T 11.63 / 11.34 / 165.94 | T 108.18 / 107.87 / 165.94 | T 11.68 / 11.66 / 165.94 |
| `linear_attn.in_proj_qkvz` | S 2324.29 / 2323.56 / 3916.92 | S 235.49 / 235.32 / 545.69 | S 2341.48 / 2330.77 / 3916.92 | S 233.48 / 233.17 / 545.69 |
| `linear_attn.norm` | T 2.67 / 2.59 / 456.29 | T 0.779 / 0.766 / 451.72 | T 2.72 / 2.69 / 456.29 | T 0.763 / 0.756 / 451.72 |
| `linear_attn.out_proj` | S 2016.44 / 1999.86 / 3916.92 | S 180.76 / 180.72 / 545.60 | S 2047.38 / 2018.51 / 3916.92 | S 180.12 / 180.03 / 545.60 |
| `lm_head` | S 276.03 / 263.10 / 545.73 | S 278.70 / 276.84 / 545.73 | S 279.04 / 277.22 / 545.73 | S 277.99 / 275.87 / 545.73 |
| `mlp.experts.down` | S 415.90 / 414.75 / 3451.46 | S 136.08 / 136.02 / 1082.22 | S 588.37 / 581.88 / 1899.10 | S 154.87 / 154.27 / 544.67 |
| `mlp.experts.gate_up` | S 411.61 / 411.55 / 3705.19 | S 158.52 / 158.41 / 1087.49 | S 653.93 / 653.41 / 1928.09 | S 191.64 / 190.52 / 545.20 |
| `mlp.gate` | T 149.81 / 149.64 / 165.94 | T 47.46 / 46.81 / 165.94 | T 150.29 / 150.00 / 165.94 | T 46.70 / 46.67 / 165.94 |
| `mlp.shared_expert.down_proj` | S 877.96 / 874.92 / 2005.78 | S 98.63 / 98.35 / 502.55 | S 883.68 / 882.95 / 2005.78 | S 100.16 / 99.27 / 502.55 |
| `mlp.shared_expert.gate_up` | S 1094.60 / 1066.19 / 2005.78 | S 115.93 / 115.42 / 502.55 | S 1098.69 / 1092.10 / 2005.78 | S 117.83 / 117.62 / 502.55 |
| `mlp.shared_expert_gate` | T 8.18 / 8.10 / 165.94 | T 1.90 / 1.82 / 165.94 | T 8.49 / 8.11 / 165.94 | T 1.01 / 1.01 / 165.94 |
| `mlp_hyper_connection.block_inject_weight` | T 68.62 / 67.88 / 165.94 | T 3.49 / 3.33 / 165.94 | T 69.47 / 69.34 / 165.94 | T 3.32 / 3.31 / 165.94 |
| `mlp_hyper_connection.hc_norm` | T 6.50 / 6.48 / 542.29 | T 2.30 / 2.28 / 455.09 | T 7.38 / 7.35 / 542.29 | T 2.25 / 2.23 / 455.09 |
| `mlp_hyper_connection.input_mix_weight_down` | S 1146.38 / 1142.52 / 2005.78 | S 120.35 / 120.33 / 502.55 | S 1137.63 / 1132.94 / 2005.78 | S 122.00 / 121.74 / 502.55 |
| `mlp_hyper_connection.input_mix_weight_up` | S 907.47 / 907.42 / 2005.78 | S 119.11 / 118.89 / 502.55 | S 929.92 / 921.58 / 2005.78 | S 120.42 / 120.01 / 502.55 |
| `ple.conv_silu` | T 3.70 / 3.23 / 920.96 | T 0.924 / 0.888 / 145.60 | T 4.05 / 3.93 / 920.96 | T 0.898 / 0.896 / 145.60 |
| `ple.key_proj` | S 2162.97 / 2160.32 / 3916.92 | S 219.95 / 219.62 / 545.67 | S 2303.13 / 2284.28 / 3916.92 | S 216.60 / 215.22 / 545.67 |
| `ple.norm_conv` | T 8.01 / 7.80 / 542.29 | T 2.64 / 2.62 / 455.09 | T 8.10 / 7.86 / 542.29 | T 2.70 / 2.67 / 455.09 |
| `ple.norm_key` | T 6.81 / 6.03 / 542.29 | T 1.50 / 1.47 / 455.09 | T 7.29 / 4.66 / 542.29 | T 1.56 / 1.54 / 455.09 |
| `ple.norm_query` | T 7.99 / 7.61 / 542.29 | T 2.05 / 2.03 / 455.09 | T 8.15 / 7.94 / 542.29 | T 2.06 / 2.01 / 455.09 |
| `ple.ple_embedding.ngram_embedding` | T 0.0853 / 0.0847 / 178.29 | T 0.0158 / 0.0152 / 178.29 | T 0.0838 / 0.0837 / 178.29 | T 0.016 / 0.0158 / 178.29 |
| `ple.value_proj` | S 1156.48 / 1142.42 / 2005.78 | T 107.05 / 107.04 / 165.94 | S 1170.12 / 1150.81 / 2005.78 | T 109.05 / 108.23 / 165.94 |
| `self_attn.AV` | T 8.19 / 8.11 / 165.94 | T 7.52 / 7.49 / 165.94 | T 8.26 / 8.21 / 165.94 | T 7.54 / 7.54 / 165.94 |
| `self_attn.QK` | T 38.72 / 37.63 / 165.94 | T 10.06 / 9.82 / 165.94 | T 38.38 / 38.26 / 165.94 | T 10.14 / 9.93 / 165.94 |
| `self_attn.indexer.index_qk_proj` | S 977.63 / 944.83 / 2005.78 | — | S 1005.99 / 986.26 / 2005.78 | — |
| `self_attn.indexer.k_layernorm` | T 0.46 / 0.449 / 533.65 | — | T 0.466 / 0.46 / 533.65 | — |
| `self_attn.indexer.q_layernorm` | T 2.62 / 2.32 / 547.15 | — | T 2.98 / 2.83 / 547.15 | — |
| `self_attn.indexer.rope` | T 1.20 / 1.16 / 178.41 | — | T 1.21 / 1.21 / 178.41 | — |
| `self_attn.indexer.scores` | T 13.32 / 13.24 / 2165.52 | — | T 14.17 / 13.61 / 2165.52 | — |
| `self_attn.k_norm` | T 3.01 / 2.59 / 545.12 | T 0.172 / 0.17 / 492.25 | T 3.03 / 2.65 / 545.12 | T 0.172 / 0.17 / 492.25 |
| `self_attn.k_proj` | S 951.91 / 919.80 / 2005.78 | S 90.00 / 89.49 / 502.55 | S 954.18 / 931.47 / 2005.78 | S 93.54 / 92.68 / 502.55 |
| `self_attn.o_proj` | S 1838.46 / 1810.47 / 3916.92 | S 182.03 / 181.75 / 545.60 | S 1836.06 / 1808.93 / 3916.92 | S 181.51 / 181.34 / 545.60 |
| `self_attn.q_norm` | T 3.96 / 3.75 / 546.82 | T 0.832 / 0.827 / 538.76 | T 4.63 / 4.61 / 546.82 | T 0.837 / 0.829 / 538.76 |
| `self_attn.q_proj` | S 2184.62 / 2166.07 / 3916.92 | S 218.77 / 218.26 / 545.67 | S 2164.22 / 2151.86 / 3916.92 | S 217.93 / 217.62 / 545.67 |
| `self_attn.rope` | T 1.03 / 0.935 / 100.97 | T 0.127 / 0.123 / 100.97 | T 1.02 / 1.00 / 100.97 | T 0.129 / 0.127 / 100.97 |
| `self_attn.v_proj` | S 1007.73 / 1003.59 / 2005.78 | S 98.02 / 97.76 / 502.55 | S 1009.57 / 1006.92 / 2005.78 | S 98.04 / 97.98 / 502.55 |
