# ASCON

Archived practical cryptanalysis result, methodology report, complexity analysis, tables, CUDA solver, and standalone verification script for reduced-round **ASCON**.

## Archived Case

| Case | Target | Model | Highlights | Overview | Methodology | Complexity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`5r-ascon-hash256-sfs/`](5r-ascon-hash256-sfs/) | 5-round Ascon-Hash256 | Strict Semi-Free-Start (SFS) collision, NIST last-5 constants, 256-bit digest | Inside-Out `R1+R2` $\mathbb{F}_2$ connector (`[8, 34, 60, 5, 9]`), $2^{44}$ outer cost, verified collision `P1` in 59.4 min on 8× V100 | [Abstract](5r-ascon-hash256-sfs/abstract_5r_ascon_hash256_sfs_practical_collision.md) | [Methodology](5r-ascon-hash256-sfs/methodology_report.md) | [Complexity](5r-ascon-hash256-sfs/complexity_analysis.md) |

## Verify

```bash
python3 -B ascon/verify_results.py
```
