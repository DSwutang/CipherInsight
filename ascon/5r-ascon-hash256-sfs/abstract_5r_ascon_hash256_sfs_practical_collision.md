# Practical 5-Round Strict Semi-Free-Start Collision for Ascon-Hash256

## Abstract

<!-- abstract:start -->
We present a practical **strict semi-free-start (Strict SFS)** full 256-bit collision for **5-round Ascon-Hash256** under the official **NIST SP 800-232** last-5 round constants (`87 78 69 5a 4b`), standard little-endian absorption, `0x01` padding, and four-word squeezing. Rather than pursuing minimal global active S-box trails or memory-bound meet-in-the-middle tables, our solver constructs a spindle-shaped hybrid differential route with active S-box profile `[8, 34, 60, 5, 9]` using an **Inside-Out Algebraic Connector** across rounds `R1 + R2` paired with bidirectional probabilistic filtering on the sparse outer rounds `R0` ($2^{-16}$), `R3` ($2^{-10}$), and `R4` ($2^{-18}$).

By decomposing all 316 non-trivial Ascon S-box DDT transitions into exact $\mathbb{F}_2$ affine flats, applying a $C_4$ spectral lower-bound filter (`121 + 3·AS1 + C4`), and running 32-lane warp-level WalkSAT deep polishing, the solver compresses the middle linear system to $\le 317$ equations (307 equations, rank 306 on the winning subspace) and yields an average of **602,742 valid unordered pairs per distinct subspace**. Deployed across **8× NVIDIA Tesla V100 GPUs** at a sustained net throughput of **378.33 M pairs/s** ($2^{28.50}$ pairs/s), the search evaluated **$1.355 \times 10^{12} \approx 2^{40.30}$** deduplicated pairs across 2,248,153 distinct subspaces in **59.4 minutes**, confirming statistical independence across the outer filters within $<1\%$ and capturing an independently verified full 256-bit Strict SFS collision pair (`P1`).
<!-- abstract:end -->

---

## Verified 5-Round Strict SFS Collision Witness (`P1`)

Let $p^5$ denote the 5-round Ascon permutation using the official **NIST SP 800-232** last-5 round constants `87 78 69 5a 4b` in every permutation call. Starting from a single attacker-chosen 320-bit chaining state $S_{\text{init}} = (x_0, x_1, x_2, x_3, x_4)$ immediately before the first message absorption:

1. Each message consists of **two 64-bit blocks (16 bytes)** before padding: $M = M_0 \parallel M_1$ and $M' = M_0' \parallel M_1'$.
2. Standard NIST SP 800-232 padding appends `01 00 00 00 00 00 00 00` (giving three absorbed 64-bit blocks in total), with every 64-bit block loaded little-endian and XORed into $x_0$ before applying $p^5$.
3. Squeezing outputs four little-endian 64-bit rate words with $p^5$ applied between consecutive output words, producing a 256-bit (32-byte) digest.

The witness below is **`P1`** (rotational symmetry branch `rot = 61`), captured on **8× NVIDIA Tesla V100 GPUs** in **59.4 minutes** (`gpu2` on `ibc13b02n01`). State words are listed as 64-bit hexadecimal integers $(x_0, x_1, x_2, x_3, x_4)$; messages and digest are listed in NIST SP 800-232 byte transmission order (little-endian 64-bit words).

<!-- collision:P1 -->

**Common IV — five 64-bit words $(x_0, x_1, x_2, x_3, x_4)$**

<!-- field:iv_words -->
```text
258abac3019fd7e0 1fe8928ba0e60190
2a11c03ef0c098b1 64ae34dc3e52cffd
1c5d44f8cef8ed6e
```

**Message $M$ — 16 bytes (before padding, little-endian transmission order)**

<!-- field:message -->
```text
0000000000000000 0000000000000000
```

**Message $M'$ — 16 bytes (before padding, little-endian transmission order)**

<!-- field:message_prime -->
```text
8032000008100201 c9068030a4451b48
```

**Common digest $H_5(S_{\text{init}}, M) = H_5(S_{\text{init}}, M')$ — 32 bytes (little-endian transmission order)**

<!-- field:digest -->
```text
c55b5378e225ff9a 5cfc9d59e9bdb033
8e6b075c4f35f3fd 4b5cd8cdd72f4c44
```

<!-- /collision:P1 -->

In 64-bit word integer notation (matching NIST SP 800-232 internal state words):

- $M = (\mathtt{0000000000000000},\ \mathtt{0000000000000000})$
- $M' = (\mathtt{0102100800003280},\ \mathtt{481b45a4308006c9})$
- Message block differences: $\Delta M_0 = \mathtt{0102100800003280}$ (Hamming weight 8), $\Delta M_1 = \mathtt{481b45a4308006c9}$
- Merged 320-bit state immediately after absorbing $M_1$ / $M_1'$:
  `(7a19ebeb0279c5e1, b4ecbb06805fd159, 45a31ef2ed08762f, 3eed5ce61a11a0ff, 43dbf8821beeb2b3)`
- Digest words $(H_0, H_1, H_2, H_3)$:
  `9aff25e278535bc5 33b0bde9599dfc5c fdf3354f5c076b8e 444c2fd7cdd85c4b`

---

## Standalone Verification

Run from this directory with Python 3.8+ (standard library only):

```bash
python3 -B verification/verify_collisions.py \
  --markdown abstract_5r_ascon_hash256_sfs_practical_collision.md \
  --negative-controls
```

Expected final line: `1 / 1 collision pairs verified.`

---

## Detailed Reports & Supporting Material

- **Methodology Report (方法说明报告)**: [methodology_report.md](methodology_report.md)
- **Complexity & Empirical Audit Report (复杂度分析报告)**: [complexity_analysis.md](complexity_analysis.md)
- **Supporting Tables**:
  - [Attack Model & Literature Comparison](tables/results_comparison.md)
  - [8× V100 Cluster Logs & $2^{40.30}$ Statistical Validation](tables/experimental_validation.md)
  - [Base Tail Anchor (`rot=0`) & Exact Verified Round-by-Round Trace (`rot=61`)](tables/trail_details.md)
- **Verification & Source Code**:
  - [Structured Witness JSON](verification/collisions.json)
  - [Standalone Verifier](verification/verify_collisions.py)
  - [CUDA GPU Solver](src/ascon5r_sfs_a100_bench.cu)

## References

- <a id="ref-nist25"></a>**[NIST25]** M. Sönmez Turan et al. *Ascon-Based Lightweight Cryptography Standards for Constrained Devices: Authenticated Encryption, Hash, and Extendable Output Functions*. NIST SP 800-232, August 2025. [DOI](https://doi.org/10.6028/NIST.SP.800-232).
- <a id="ref-lllqs25"></a>**[LLLQS25]** G. Liu, S. Li, H. Li, W. Qiu, and S. Sun. *SAT-Based Space Partitioning and Applications to Ascon-Hash256 Cryptanalysis*. FSE 2026 / ToSC 2025(3), 577–632. [DOI](https://doi.org/10.46586/tosc.v2025.i3.577-632) · [ePrint 2025/1542](https://eprint.iacr.org/2025/1542).
