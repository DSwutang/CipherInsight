# Attack Model and Comparison with Prior Work

## Common Model and Conventions

The strict semi-free-start (Strict SFS) collision target is $H_5(S_{\text{init}}, M) = H_5(S_{\text{init}}, M')$ with $M \neq M'$ and a single attacker-chosen 320-bit chaining state $S_{\text{init}}$ immediately before the first message absorption (requiring 256/256 identical input capacity bits, $\Delta S_{\text{init}}[1..4] = 0$).

- **Permutation**: 5-round Ascon permutation $p^5$ using the official **NIST SP 800-232** last-5 round constants `87 78 69 5a 4b` in every call.
- **Message format**: Two 64-bit data blocks (16 bytes) before padding, loaded little-endian; NIST SP 800-232 standard padding appends `01 00 00 00 00 00 00 00` (giving three absorbed 64-bit blocks in total).
- **Digest**: Full 256-bit (32-byte) output squeezed as four little-endian 64-bit rate words with $p^5$ between consecutive words.

## Comparison of SFS Collision Results on Ascon-Hash256

| Work / Construction | Rounds | Round Constants | Attack Technique | Complexity | Practical Full 256-Bit SFS Instance |
| :--- | :---: | :---: | :--- | :---: | :--- |
| Liu et al. [[LLLQS25]](../abstract_5r_ascon_hash256_sfs_practical_collision.md#ref-lllqs25) (FSE 2026, Tables 21–22) | 3 | First-3 | SAT-based space partitioning ($w=216$) | Practical | Explicit 3-round collision pair |
| Liu et al. [[LLLQS25]](../abstract_5r_ascon_hash256_sfs_practical_collision.md#ref-lllqs25) (FSE 2026, Tables 23–24) | 4 | First-4 | SAT-based space partitioning ($w=250$) | Practical | Explicit 4-round collision pair |
| Liu et al. [[LLLQS25]](../abstract_5r_ascon_hash256_sfs_practical_collision.md#ref-lllqs25) (FSE 2026, Table 26) | 5 | First-5 | Static GAD on weight-310 trail | $\approx 2^{85}$ candidates | Theoretical only (no explicit 5R pair) |
| **This work (`P1`)** | **5** | **NIST last-5 (`87 78 69 5a 4b`)** | **Inside-Out `R1+R2` $\mathbb{F}_2$ Linear Connector + $C_4$ Spectral Filter + WalkSAT Polishing + Bidirectional Filter** | **$2^{44}$ pairs expected** ($2^{40.30}$ evaluated) | **Verified full 256-bit Strict SFS collision `P1`** (8× V100, 59.4 min) |

## Architectural Tradeoff: Minimal Active S-Boxes vs. Spindle Topology

| Differential Topology | Active S-Box Profile | Round DDT Weights $(w_0..w_4)$ | Total Trail Weight | Linearized 2-Round Window | Outer Probabilistic Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Diffusion-minimized MILP trail | `[3, 11, 17, 31, 34]` | `[6, 35, 59, 100, 110]` | 310 | `(R3, R4)` | $2^{-(6+35+59)} = 2^{-100}$ |
| **Spindle Inside-Out trail (`P1`, `rot=61`)** | **`[8, 34, 60, 5, 9]`** | **`[16, 106, 193, 10, 18]`** | **343** | **`(R1, R2)` (`Pr = 1`)** | **$2^{-(16+10+18)} = 2^{-44}$** |

See [complexity_analysis.md](../complexity_analysis.md) for full cost decomposition, $p^5$-equivalent normalization, and Poisson waiting-time scaling.
