# Packed FP16 matrix multiplication on M1 Pro and M2 Max

The baseline is Aurora commit `358f926182befb60e52d88929c75c2500336c131`. The compared builds use the MLX revision pinned by that commit, the same Python binding, Linux 7.3.0-11-1-ARCH, OS firmware 13.5 and the packaged Honeykrisp driver from omarchy-mlx-vulkan 0.7.55-1 (Mesa `53ad9af196`). The M1 Pro has 16 GPU cores and reports G13S C0. The M2 Max has 30 GPU cores and reports G14C B1.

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

## Wide direct kernel correctness checks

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

The baseline and wide direct builds produced byte-identical FP16 buffers for all eight seeded inputs on each GPU. Six dot products per input, including the terminal output tile, also agreed with independent FP64 accumulation within 0.1% relative or 0.01 absolute tolerance. The operator test checked dispatch and the final element of both the packed and padded cases.

## GPU tile and input-layout experiments

The packaged Honeykrisp compiler showed why doubling the subgroup output tile slowed both GPUs. Its 32 × 64 tile used 175 registers with zero scratch bytes. The 64 × 64 tile generated 64 spill instructions and 36 fill instructions, with 512 bytes of scratch. The paired 4,096-cubed compiler runs averaged 3.629 versus 0.565 TFLOPS on M1 Pro and 7.449 versus 0.676 on M2 Max. Both shaders produced the same complete output. [M1 Pro compiler log](https://lab.omarchy-mac.org/jobs/j1209-093335-a9bc) · [M2 Max compiler log](https://lab.omarchy-mac.org/jobs/j1209-093336-1766)

A separate diagnostic repeated one eight-element strip along the reduction dimension. On this input, repeatedly loading from the same addresses gave essentially the same speed as walking the full buffers. Retaining both strips in registers raised throughput from 3.63 to 5.13 TFLOPS on M1 Pro and from 7.49 to 10.39 on M2 Max. This isolates the cost of issuing the loads and calculating their addresses. Ordinary matrix products need fresh values at each reduction step. [M1 Pro operand control](https://lab.omarchy-mac.org/jobs/j1209-093122-0d3b) · [M2 Max operand control](https://lab.omarchy-mac.org/jobs/j1209-093123-81cf)

With ordinary random inputs, staging one or both matrices through workgroup memory slowed both chips. Rearranging both input buffers into contiguous 8 × 8 tiles ahead of time improved the best standalone multiplication by 2.8% on M1 Pro and 3.0% on M2 Max. Including a GPU packing pass and memory barrier with every multiplication reduced the best tested change to +0.7% and −0.3%, respectively. [M1 Pro packing cost](https://lab.omarchy-mac.org/jobs/j1209-093457-ed52) · [M2 Max packing cost](https://lab.omarchy-mac.org/jobs/j1209-093458-101f)

At the selector’s smallest eligible dimensions (M=N=2,048 and K=1,024), the independent shader harness also charged packing on each call. Direct and vector-packed variants measured 3.418 and 4.389 TFLOPS on M1 Pro and 6.220 and 7.971 on M2 Max. Each pair produced identical FP16 output. [M1 Pro vector trial](https://lab.omarchy-mac.org/jobs/j1209-095520-f04f) · [M2 Max vector trial](https://lab.omarchy-mac.org/jobs/j1209-095522-beba)

## End-to-end FP16 multiplication with fragment packing

The packing pass uses Honeykrisp’s cooperative load for each operand and writes the lane components into temporary buffers. The multiplication shader reads four pairs of FP16 components per 128-bit load and retains FP32 accumulation. It prepares both operands for each eligible multiplication. The host limits the rounded scratch requests to 64 MiB and checks available allocator headroom. Under memory pressure it can dispatch the wide direct kernel.

| GPU | Aurora main | Wide direct | Final PR | macOS Metal | vs. main | vs. macOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 Pro | 2.906 | 3.611 | 4.762 | 4.721 | +63.9% | +0.9% |
| M2 Max | 6.883 | 7.286 | 9.612 | 9.541 | +39.7% | +0.7% |

Each score is TFLOPS for a 4,096 × 4,096 FP16 matrix product. On each Mac, the unmodified bench-3 runner used the same Python binding and packaged Honeykrisp driver for all three Omarchy builds. The eight blocks ran in main, candidate, wide, candidate, candidate, wide, candidate, main order. The macOS reference is the mean of four runs of the pinned Metal benchmark on the same Mac. Each block used five warm-ups and 50 measured multiplications. [M1 Pro hardware run](https://lab.omarchy-mac.org/jobs/j1209-101612-8a36) · [M2 Max hardware run](https://lab.omarchy-mac.org/jobs/j1209-101617-a5aa)

M1 Pro passed 141 matrix assertions and 19 allocator/runtime assertions. M2 Max passed 141 matrix assertions and 19 allocator/runtime assertions. All three builds produced identical FP16 buffers for all 12 seeded cases. The output checks included non-square operands, partial workgroups, transposed and offset views, and a product above the scratch threshold. Traces showed two GPU dispatches on the qualified path. The operator test also forced a low-memory fallback. The candidate library at commit `0685125e` had SHA-256 `508b28b6e973eadbba0aa5ed04590747c313ecf8fc84a497bca7f14ff942028f`.

[All public scores](fragment-public.csv) · [Standalone controls](fragment-diagnostics.csv)

## Recheck on Omarchy 4.6 edge r8981

During qualification Omarchy 4.6 edge advanced to r8981. Both machines updated the omarchy-dev and omarchy-settings-dev packages and stayed on Aurora 7.3.0-11-1-ARCH. On each updated Mac the unmodified Linux benchmark ran in main, candidate, candidate, main order. The Mac then booted macOS unattended, signed into the benchmark account, ran the pinned native Metal test four times and returned to the installed Omarchy system. The GPU driver, binding and candidate library were identical to those in the preceding qualification. [M1 Pro edge job](https://lab.omarchy-mac.org/jobs/j1209-103403-58a3) · [M2 Max edge job](https://lab.omarchy-mac.org/jobs/j1209-102840-5d1c)

| GPU | Aurora main | Final PR | macOS Metal | vs. main | vs. macOS |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 Pro | 2.9075 | 4.7685 | 4.7194 | +64.0% | +1.0% |
| M2 Max | 6.8885 | 9.6155 | 9.5396 | +39.6% | +0.8% |
