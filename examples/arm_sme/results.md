# ZAStencil measurements on Apple M4 Max

The geometric mean of the TileLang-to-native throughput ratios was
**101.3%**. The median was **99.8%** and
**57 of 60** cases reached at least 95% of the original throughput.
Each generated kernel passed a full-buffer comparison with the original
on matching random inputs and asymmetric weights. A separate test compares
against a direct PyTorch stencil on 256² and 2048² grids, including halos.

## Method

- TileLang base 66134e0e on the local arm-sme branch, ZAStencil d7f6c96,
  macOS arm64, Apple Clang 21, 512-bit streaming vectors.
- Both libraries use `-O3 -march=native+sme2`. The C code runs through
  the original program's `w_zastencil`. The generated path uses the shared
  Cython adapter's compiled `call` entry. The harness alternates timing order,
  runs one thread with user-interactive QoS, and shares the same arrays.
- Times are median microseconds per evaluation across seven 0.25-second
  windows after a 0.03-second warm-up per implementation. Compilation,
  framework overhead, validation and coefficient packing are excluded.
  QoS does not pin a physical core. Timing varies with scheduling and cache state.
- Python 3.13 and PyTorch 2.16 ran in a restricted shell. A temporary test-only
  compatibility shim reported unavailable optional CPU and cache properties
  as absent where the macOS sandbox denied PyTorch's startup probes.
  The SME feature queries and native kernel instructions ran on the machine.
  No shim is part of TileLang or required by the generated libraries.
- This table retains the complete sweep, including slow cases. The 95%
  threshold is an engineering goal. Timing ratios do not establish exact
  parity or statistical significance.

Run the [comparison utility](README.md#benchmark) with the command below.

```sh
python examples/arm_sme/benchmark.py --sizes 256 512 1024 2048 4096 8192 --repeats 7 --window 0.25
```

## Measurements

The work count is twice the number of nonzero weights per output.
A ratio above 1.0 favors TileLang.

| Stencil | Side | Schedule | Native µs | TileLang µs | TileLang GFLOP/s | Ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Star 1 | 256 | direct | 2.850 | 2.501 | 262.09 | 1.1398 |
| Star 1 | 512 | direct | 11.306 | 10.885 | 240.83 | 1.0387 |
| Star 1 | 1024 | direct | 43.254 | 35.082 | 298.90 | 1.2329 |
| Star 1 | 2048 | direct | 155.715 | 157.545 | 266.23 | 0.9884 |
| Star 1 | 4096 | direct | 1324.899 | 1344.199 | 124.81 | 0.9856 |
| Star 1 | 8192 | direct | 5487.587 | 5599.133 | 119.86 | 0.9801 |
| Star 2 | 256 | direct | 4.167 | 3.621 | 325.79 | 1.1509 |
| Star 2 | 512 | direct | 19.550 | 15.593 | 302.61 | 1.2538 |
| Star 2 | 1024 | direct | 71.689 | 56.268 | 335.44 | 1.2741 |
| Star 2 | 2048 | direct | 219.034 | 219.359 | 344.17 | 0.9985 |
| Star 2 | 4096 | direct | 1536.699 | 1569.394 | 192.42 | 0.9792 |
| Star 2 | 8192 | direct | 6317.625 | 6330.600 | 190.81 | 0.9980 |
| Star 3 | 256 | direct | 5.743 | 5.756 | 296.03 | 0.9977 |
| Star 3 | 512 | direct | 22.127 | 22.086 | 308.60 | 1.0018 |
| Star 3 | 1024 | direct | 93.905 | 96.103 | 283.69 | 0.9771 |
| Star 3 | 2048 | direct | 316.844 | 318.233 | 342.68 | 0.9956 |
| Star 3 | 4096 | direct | 1910.298 | 1932.015 | 225.78 | 0.9888 |
| Star 3 | 8192 | direct | 7185.314 | 7382.559 | 236.34 | 0.9733 |
| Star 4 | 256 | transpose | 6.661 | 6.507 | 342.45 | 1.0237 |
| Star 4 | 512 | transpose | 27.310 | 27.327 | 326.16 | 0.9994 |
| Star 4 | 1024 | transpose | 111.982 | 111.649 | 319.32 | 1.0030 |
| Star 4 | 2048 | direct | 396.502 | 400.627 | 355.96 | 0.9897 |
| Star 4 | 4096 | direct | 2189.461 | 2242.464 | 254.37 | 0.9764 |
| Star 4 | 8192 | direct | 7792.394 | 7864.406 | 290.13 | 0.9908 |
| Star 5 | 256 | transpose | 7.185 | 7.342 | 374.90 | 0.9786 |
| Star 5 | 512 | transpose | 29.461 | 29.290 | 375.89 | 1.0058 |
| Star 5 | 1024 | transpose | 119.830 | 120.874 | 364.35 | 0.9914 |
| Star 5 | 2048 | direct | 514.912 | 516.851 | 340.83 | 0.9962 |
| Star 5 | 4096 | direct | 3411.068 | 3425.205 | 205.72 | 0.9959 |
| Star 5 | 8192 | direct | 13483.842 | 13576.368 | 207.61 | 0.9932 |
| Box 1 | 256 | direct | 3.673 | 3.611 | 326.72 | 1.0173 |
| Box 1 | 512 | direct | 14.493 | 14.007 | 336.88 | 1.0347 |
| Box 1 | 1024 | direct | 57.914 | 58.722 | 321.42 | 0.9862 |
| Box 1 | 2048 | direct | 237.588 | 235.503 | 320.58 | 1.0089 |
| Box 1 | 4096 | direct | 1389.878 | 1411.904 | 213.89 | 0.9844 |
| Box 1 | 8192 | direct | 5270.583 | 5269.062 | 229.26 | 1.0003 |
| Box 2 | 256 | ring | 7.150 | 7.636 | 429.12 | 0.9364 |
| Box 2 | 512 | ring | 28.330 | 28.357 | 462.22 | 0.9990 |
| Box 2 | 1024 | ring | 114.517 | 112.176 | 467.38 | 1.0209 |
| Box 2 | 2048 | direct | 519.164 | 506.698 | 413.89 | 1.0246 |
| Box 2 | 4096 | direct | 2668.043 | 2619.427 | 320.25 | 1.0186 |
| Box 2 | 8192 | direct | 10331.560 | 10359.280 | 323.91 | 0.9973 |
| Box 3 | 256 | ring | 9.258 | 9.611 | 668.26 | 0.9633 |
| Box 3 | 512 | ring | 36.879 | 37.020 | 693.96 | 0.9962 |
| Box 3 | 1024 | ring | 149.487 | 143.497 | 716.12 | 1.0417 |
| Box 3 | 2048 | dense | 751.661 | 759.288 | 541.35 | 0.9900 |
| Box 3 | 4096 | dense | 3530.380 | 3465.027 | 474.50 | 1.0189 |
| Box 3 | 8192 | dense | 13892.611 | 14872.412 | 442.21 | 0.9341 |
| Box 4 | 256 | dense | 16.901 | 15.378 | 690.41 | 1.0991 |
| Box 4 | 512 | dense | 65.652 | 65.845 | 644.96 | 0.9971 |
| Box 4 | 1024 | dense | 264.420 | 250.275 | 678.73 | 1.0565 |
| Box 4 | 2048 | dense | 1009.133 | 1017.028 | 668.10 | 0.9922 |
| Box 4 | 4096 | dense | 4384.155 | 4530.411 | 599.93 | 0.9677 |
| Box 4 | 8192 | dense | 17590.267 | 17485.600 | 621.75 | 1.0060 |
| Box 5 | 256 | dense | 19.948 | 21.123 | 750.84 | 0.9444 |
| Box 5 | 512 | dense | 81.700 | 83.423 | 760.45 | 0.9793 |
| Box 5 | 1024 | dense | 333.177 | 332.339 | 763.54 | 1.0025 |
| Box 5 | 2048 | dense | 1301.176 | 1310.178 | 774.72 | 0.9931 |
| Box 5 | 4096 | dense | 5458.717 | 5447.326 | 745.34 | 1.0021 |
| Box 5 | 8192 | dense | 21773.583 | 21700.167 | 748.40 | 1.0034 |

## Longer follow-up

Each case below 95% in the sweep was retimed in a new process with
nine 0.5-second windows per implementation. These are separate measurements
with freshly allocated inputs. The table and aggregate above are unchanged.

| Stencil | Side | Native µs | TileLang µs | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Box 2 | 256 | 6.980 | 6.945 | 1.0050 |
| Box 3 | 8192 | 13794.324 | 14580.171 | 0.9461 |
| Box 5 | 256 | 20.531 | 20.878 | 0.9834 |

The 8192² radius-three box remained 5.4% below the reference in the
longer run. In shorter scheduling trials the unchanged kernel ranged
from 95.1% to 100.9%. An eight-row prefetch distance or omitting prefetch
reduced throughput substantially. Splitting the input loop gave 101.1%
against 100.9% for the unchanged version in that trial. With no clear
repeatable gain, the implementation retains the 16-row lookahead and
the single input loop.

To repeat the follow-up measurements, use the same benchmark with
`--kinds box --repeats 9 --window 0.5` and run each of
`--radii 2 --sizes 256`, `--radii 3 --sizes 8192`, and
`--radii 5 --sizes 256`. New processes can change data placement and timings.
