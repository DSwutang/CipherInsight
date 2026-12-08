# Practical 5-Round Strict SFS Collision on Ascon-Hash256

**English** · [简体中文](README.zh-CN.md)

Independently verifiable practical cryptanalysis result, collision witness, methodology report, complexity analysis, tables, CUDA GPU solver, and zero-dependency verification scripts for **5-round Ascon-Hash256** under the official **NIST SP 800-232** specification.

[Repository Structure](#repository-structure) · [Result Summary](#result-summary) · [Verify the Result](#verify-the-result) · [Reproduce with CUDA Solver](#reproduce-with-cuda-solver)

---

## Repository Structure

```text
.
├── README.md                                                     # English overview
├── README.zh-CN.md                                               # 中文说明
├── verify_all.py                                                 # Unified top-level verification entrypoint
└── ascon/
    ├── README.md                                                 # ASCON case index
    ├── verify_results.py                                         # ASCON verification wrapper
    └── 5r-ascon-hash256-sfs/                                     # 5-round Ascon-Hash256 Strict SFS collision
        ├── abstract_5r_ascon_hash256_sfs_practical_collision.md  # Result overview & verified witness block
        ├── methodology_report.md                                 # Detailed methodology report (方法说明报告)
        ├── complexity_analysis.md                                # Complexity & 2^40.30 empirical audit (复杂度分析报告)
        ├── tables/
        │   ├── results_comparison.md                             # Attack model & literature comparison
        │   ├── experimental_validation.md                        # 8× V100 per-GPU logs & statistical validation
        │   └── trail_details.md                                  # Base rot=0 anchor & verified rot=61 round trace
        ├── verification/
        │   ├── collisions.json                                   # Structured collision witness data (P1)
        │   └── verify_collisions.py                              # Standalone NIST SP 800-232 verifier (stdlib only)
        └── src/
            └── ascon5r_sfs_a100_bench.cu                         # Hardened v8 CUDA GPU solver (sm_70 / sm_80)
```

---

## Result Summary

| Algorithm | Result | Attack Model | Key Highlight | Overview | Methodology | Complexity | Verifier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASCON** | **5-Round Ascon-Hash256 (Strict SFS)** | Strict Semi-Free-Start Collision (NIST last-5 constants `87 78 69 5a 4b`, 2×64-bit blocks + `0x01` pad, full 256-bit digest) | Spindle `[8, 34, 60, 5, 9]` Inside-Out `R1+R2` $\mathbb{F}_2$ connector; outer cost $2^{44}$; verified full 256-bit collision `P1` in **59.4 min** on 8× V100 (`378.33 M pairs/s`, $2^{40.30}$ pairs) | [Abstract](ascon/5r-ascon-hash256-sfs/abstract_5r_ascon_hash256_sfs_practical_collision.md) | [Methodology](ascon/5r-ascon-hash256-sfs/methodology_report.md) | [Complexity](ascon/5r-ascon-hash256-sfs/complexity_analysis.md) | [verify_collisions.py](ascon/5r-ascon-hash256-sfs/verification/verify_collisions.py) |

### Key Verified Witness (`P1`, `rot = 61`)

- **Common 320-bit IV $(x_0..x_4)$**: `258abac3019fd7e0 1fe8928ba0e60190 2a11c03ef0c098b1 64ae34dc3e52cffd 1c5d44f8cef8ed6e`
- **Message $M$ (16 bytes, LE)**: `0000000000000000 0000000000000000` (words: `0000000000000000`, `0000000000000000`)
- **Message $M'$ (16 bytes, LE)**: `8032000008100201 c9068030a4451b48` (words: `0102100800003280`, `481b45a4308006c9`)
- **Common 256-bit Digest (32 bytes, LE)**: `c55b5378e225ff9a 5cfc9d59e9bdb033 8e6b075c4f35f3fd 4b5cd8cdd72f4c44`
  (words: `9aff25e278535bc5 33b0bde9599dfc5c fdf3354f5c076b8e 444c2fd7cdd85c4b`)

---

## Verify the Result

Run the unified verifier from the repository root with Python 3.8+ (standard library only, no external dependencies):

```bash
python3 -B verify_all.py
```

Or run the standalone case verifier directly:

```bash
cd ascon/5r-ascon-hash256-sfs
python3 -B verification/verify_collisions.py \
  --markdown abstract_5r_ascon_hash256_sfs_practical_collision.md \
  --negative-controls
```

The verifier independently checks:
1. Bit-sliced ANF vs. NIST SP 800-232 Table 6 S-box equivalence on all 32 inputs, plus the official 12-round NIST SP 800-232 Table 12 initialization KAT;
2. Full padded 256-bit digest equality and exact 320-bit state merge after second-block absorption for `P1`;
3. Round-by-round active S-box counts `[8, 34, 60, 5, 9]`, exact DDT weights `[16, 106, 193, 10, 18]`, and `R0`/`R1` algebraic invariants;
4. Exact bit-for-bit match between Markdown witness fields and `collisions.json`;
5. Negative controls (wrong round constants, 4r/6r rounds, 1-bit message flip).

---

## Reproduce with CUDA Solver

The hardened v8 GPU searcher lives in [ascon/5r-ascon-hash256-sfs/src/ascon5r_sfs_a100_bench.cu](ascon/5r-ascon-hash256-sfs/src/ascon5r_sfs_a100_bench.cu):

```bash
cd ascon/5r-ascon-hash256-sfs/src
# Single NVIDIA V100 (sm_70) or A100 (sm_80)
nvcc -o ascon ascon5r_sfs_a100_bench.cu -O3 -arch=sm_70 -std=c++11 --ptxas-options=-v
./ascon --worker 0 --num-workers 1 --run-id demo_run --minutes 60 --report-min 5
```
