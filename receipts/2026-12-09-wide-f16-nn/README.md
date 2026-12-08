# Packed FP16 matrix multiplication on M1 Pro and M2 Max

The baseline is Aurora commit `358f926182befb60e52d88929c75c2500336c131`. Both builds use the MLX revision pinned by that commit, the same Python binding, Linux 7.3.0-11-1-ARCH, OS firmware 13.5 and the packaged Honeykrisp driver from omarchy-mlx-vulkan 0.7.55-1 (Mesa `53ad9af196`). The M1 Pro has 16 GPU cores and reports G13S C0. The M2 Max has 30 GPU cores and reports G14C B1.

## Choosing the tile

The standalone harness ran seven interleaved rounds with three dispatches per sample. Each side used the same inputs. It compared every FP16 output against the first side and sampled 1,024 dot products against a host reference. Both GPUs reported zero output differences and zero nonfinite values at every shape. At 512 cubed, the wide variant dropped from 1.195 to 1.065 TFLOPS on M2 Max. At 2,048 × 2,048 × 1,024 it improved both GPUs. The route requires packed, zero-offset NN operands, M and N of at least 2,048, K of at least 1,024, and whole 32-row by 64-column subgroup tiles. [All 11 shapes on both devices](shapes.csv)

From the repository root with the packaged driver active, the 4,096-cubed comparison is reproducible with:

```sh
c++ -std=c++17 -O2 -pthread tools/gemm-bench/bench.cpp -ldl -o /tmp/gemm-bench
shader=overlay/mlx/backend/omarchy/shaders/matmul_coopmat_direct.comp
/tmp/gemm-bench --mnk 4096,4096,4096 --reps 3 --rounds 7 --samples 1024 \
  --side "base=$shader:64:64:0" \
  --side "wide=$shader:64:128:0:-DWIDE_N=1,-DSWIZZLE_ROWS=8"
```

## Public MLX benchmark

Maclab v0.2.16 bench-3 runs `mx.eval(a @ b)` and synchronizes on each iteration. The two inputs are random 4,096 × 4,096 FP16 arrays. Each score has five warm-ups and 50 timed multiplications. The baseline and candidate used separate Python environments and the same packaged driver. All four blocks ran on AC under the runner's balanced profile, 50% backlight and standard cooldown. Each block opened a fresh Vulkan device.

```sh
python3 -I bench.py --set bench-3.json --list full --only mlx-matmul-fp16 \
  --cache /var/cache/lab-bench --work "$work" --out "$work/score.json" \
  --gui-user "$desktop_user"
```

The initial end-to-end experiment measured the wide kernel before the final view and tile restrictions. The public workload is a packed square matrix.

| GPU | Baseline 1 | Wide 1 | Wide 2 | Baseline 2 |
| --- | ---: | ---: | ---: | ---: |
| M1 Pro | 2.910 | 3.612 | 3.612 | 2.904 |
| M2 Max | 6.886 | 7.288 | 7.284 | 6.887 |

All values are TFLOPS. The two builds produced byte-identical output for six seeded cases on each GPU. [M1 Pro job](https://lab.omarchy-mac.org/jobs/j1209-090430-dc85) · [M2 Max job](https://lab.omarchy-mac.org/jobs/j1209-090432-ed3f)

## Final dispatch and correctness checks

| GPU | Baseline 1 | Candidate 1 | Candidate 2 | Baseline 2 | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 Pro | 2.910 | 3.611 | 3.610 | 2.908 | +24.1% |
| M2 Max | 6.884 | 7.276 | 7.277 | 6.886 | +5.7% |

Values are bench-3 TFLOPS. The baseline shared library SHA-256 was `b9beb02d6435d9b2a2de486c2f35a7cf778efd404ea1607cd7a68ef3c30e8358`. The candidate was `d6a9f47b46743a3283e9834d3beddce78bc66a4801037e9f909dfb2bc6c3501c`. Both used the same CPython binding.

[m1-pro hardware job](https://lab.omarchy-mac.org/jobs/j1209-091336-b44d)

```text
[rtmod] DISPATCH kernel=528 count=16777216 gx=64 gy=64 gz=1
[doctest] assertions: 127 | 127 passed | 0 failed |
[rtmod] DISPATCH kernel=677 count=16777216 gx=32 gy=64 gz=1
```

[m2-max hardware job](https://lab.omarchy-mac.org/jobs/j1209-091340-cc3a)

```text
[rtmod] DISPATCH kernel=528 count=16777216 gx=64 gy=64 gz=1
[doctest] assertions: 127 | 127 passed | 0 failed |
[rtmod] DISPATCH kernel=677 count=16777216 gx=32 gy=64 gz=1
```

The final builds produced byte-identical FP16 buffers for all eight seeded inputs on each GPU. Six dot products per input, including the terminal output tile, also agreed with independent FP64 accumulation within 0.1% relative or 0.01 absolute tolerance. The operator test checked dispatch and the final element of both the packed and padded cases.
