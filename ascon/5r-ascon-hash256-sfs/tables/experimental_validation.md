# Cluster Experimental Logs and $2^{40.30}$ Statistical Validation

## 1. Per-GPU Execution Summary (8× NVIDIA Tesla V100, Slurm Job `17203507`)

- **Cluster & Software**: HPC partition `gnall` (nodes `ibc13b02n01`, `ibc13b03n01`, `ibc13b03n04`), 8× NVIDIA Tesla V100 GPUs, CUDA 12 (`nvcc -O3 -arch=sm_70 -std=c++11`), solver [ascon5r_sfs_a100_bench.cu](../src/ascon5r_sfs_a100_bench.cu) (v8).
- **Zero Cross-Worker Overlap**: Every mined head signature `hsig` is deterministically partitioned via `head_owner_worker(hsig, 8)`. Non-evicting 512 MB HBM2 dedup tables recorded **`DedupSat = 0`** across all 8 workers.

| Worker Log | Node | Final State | Elapsed (min) | Net Rate (Pairs/s) | Avg Pairs/Subspace (`PPS`) | Window Dup% | Mined Heads | Evaluated Pairs | Ladder `T1 / T2 / T3 / T4 / Full` | Best Strict Zero Cap Bits |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gpu0.out` | `ibc13b03n01` | `RUN/OK` | 59.6 | 47.80 M/s | 616.5k | 60.3% | 10,912 | 170,819,947,232 | `2464 / 455 / 10 / 2 / 0` | `253/256` |
| `gpu1.out` | `ibc13b03n01` | `RUN/OK` | 60.2 | 46.47 M/s | 601.9k | 64.3% | 12,448 | 167,940,195,648 | `2499 / 412 / 8 / 0 / 0` | `250/256` |
| **`gpu2.out`** | **`ibc13b02n01`** | **`SOLVED`** | **59.4** | **48.93 M/s** | **540.6k** | **61.7%** | **12,515** | **174,525,885,568** | **`2537 / 376 / 5 / 2 / 1`** | **`256/256` (`P1`)** |
| `gpu3.out` | `ibc13b02n01` | `RUN/OK` | 59.5 | 49.15 M/s | 816.0k | 58.8% | 7,894 | 175,474,784,576 | `2613 / 450 / 7 / 1 / 0` | `252/256` |
| `gpu4.out` | `ibc13b02n01` | `RUN/OK` | 59.6 | 47.39 M/s | 511.0k | 61.3% | 13,536 | 169,454,552,576 | `2463 / 386 / 7 / 0 / 0` | `250/256` |
| `gpu5.out` | `ibc13b02n01` | `RUN/OK` | 59.7 | 47.76 M/s | 593.4k | 59.9% | 11,744 | 171,067,371,488 | `2536 / 421 / 3 / 0 / 0` | `250/256` |
| `gpu6.out` | `ibc13b02n01` | `RUN/OK` | 60.1 | 44.51 M/s | 619.0k | 60.5% | 10,010 | 160,506,968,800 | `2419 / 396 / 7 / 0 / 0` | `250/256` |
| `gpu7.out` | `ibc13b03n04` | `RUN/OK` | 59.5 | 46.32 M/s | 600.9k | 63.2% | 12,392 | 165,266,384,896 | `2472 / 415 / 9 / 1 / 0` | `253/256` |
| **8-GPU Total** | — | **1 Hit** | **~59.7** | **378.33 M/s** | **602.7k** | **~61.2%** | **91,451** | **$1.3551 \times 10^{12}$ ($2^{40.30}$)** | **`20003 / 3311 / 56 / 6 / 1`** | **`256/256`** |

- **Total distinct subspaces expanded**: `2,248,153` (`DedupSat = 0`).

---

## 2. Large-Sample Empirical vs. Theoretical Probability Audit

Across $N = 1,355,056,090,784 \approx 2^{40.30}$ deduplicated unordered candidate pairs:

| Cryptographic Event / Tier | Theoretical Probability | Expected Count at $N = 2^{40.30}$ | Observed 8-GPU Count | Empirical Probability / Relative Error |
| :--- | :---: | ---: | ---: | :--- |
| `R0_ge6` ($\ge 6/8$ R0 active cols zero cap) | $277 / 65536$ | `5,727,394,670.8` | `5,725,149,399` | `-0.039%` |
| `R0_cap_zero` (strict $\Delta S_{\text{init}}[1..4] = 0$) | $2^{-16}$ | `20,676,515.1` | `20,636,477` | $2^{-16.0028}$ (`-0.194%`) |
| `P(R3_diag)` (unbiased hash subsample, $n = 21{,}172{,}759{,}822$) | $2^{-10}$ | `20,676,523.3` | `20,802,819` | $2^{-9.9912}$ (`+0.611%`) |
| `R0_R3_Trail` (`T1`, joint $R_0 \cap R_3$) | $2^{-26}$ | `20,191.9` | `20,003` | $2^{-26.0136}$ (`-0.936%`, $z = -1.33$) |
| `Cap240b` (`T2`, strict SFS & $\ge 240/256$ zero cap) | — | Exponential ladder | `3,311` | Target trail + partial bypasses |
| `Cap248b` (`T3`, strict SFS & $\ge 248/256$ zero cap) | — | Exponential ladder | `56` | $\le 8$ non-zero capacity bits |
| `Cap252b` (`T4`, strict SFS & $\ge 252/256$ zero cap) | — | Exponential ladder | `6` | $\le 4$ non-zero capacity bits |
| **`FULL_256b` (`TIER 5`, full Strict SFS collision)** | $\approx 2^{-44}$ | $\lambda = 0.0770$ | **`1` (`P1`)** | First-hour Poisson hit prob. `7.41%` |

---

## 3. Standalone Verification Command

Run from `ascon/5r-ascon-hash256-sfs/` with Python 3.8+ (standard library only):

```bash
python3 -B verification/verify_collisions.py \
  --markdown abstract_5r_ascon_hash256_sfs_practical_collision.md \
  --negative-controls
```
