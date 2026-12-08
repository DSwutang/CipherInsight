# Differential Trail Anchor (`rot = 0`) and Exact Verified Trace of `P1` (`rot = 61`)

All 64-bit values below are **NIST SP 800-232 internal state words** in hexadecimal (`x0` = rate, `x1..x4` = capacity; bit $j$ corresponds to $2^j$). Every intermediate state and difference has been independently computed and verified under the official NIST SP 800-232 Table 6 S-box and last-5 round constants (`87 78 69 5a 4b`).

---

## 1. Base Fixed Tail Anchor (`rot = 0`)

Rotating all masks by `rot` bits (`rotr64(..., rot)`) yields 64 equivalent branches with identical differential probability.

| Layer | `x0` (Rate) | `x1` | `x2` | `x3` | `x4` | Active Cols |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\Delta y_2^{(0)} = \Sigma^{-1}(\Delta x_3^{(0)})$ | `905868220c82c3a2` | `3ea442e1c32af7ed` | `acdda4e2f28c20fc` | `2ac8276dccc5d705` | `07859ff7152991fe` | **60** |
| $\Delta x_3^{(0)}$ | `0000000004000012` | `0800000000000001` | `0800000000000001` | `0000000004000012` | `0000000004000012` | **5** (`{0,1,4,26,59}`) |
| $\Delta y_3^{(0)}$ | `0000000000000000` | `0800000000000003` | `0000000004000012` | `0000000000000000` | `0000000000000000` | **5** |
| $\Delta x_4^{(0)} = \Sigma(\Delta y_3^{(0)})$ | `0000000000000000` | `480000000610001b` | `480000000610001b` | `0000000000000000` | `0000000000000000` | **9** (all `0x0c`) |
| $\Delta y_4^{(0)}$ | `480000000610001b` | `0000000000000000` | `0000000000000000` | `0000000000000000` | `0000000000000000` | **9** (all `0x10`) |
| $\Delta Q_1^{(0)} = \Sigma(\Delta y_4^{(0)})$ | `290368b4861000d9` | `0000000000000000` | `0000000000000000` | `0000000000000000` | `0000000000000000` | Rate-only |

---

## 2. Realized Round Profile of Verified Collision `P1` (`rot = 61`, i.e., `rotl64(..., 3)`)

| Round | Constant | Active S-Boxes | Weight Distribution (`w=2 / w=3 / w=4`) | Round DDT Weight | Role in Solver |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **R0** | `0x87` | **8** | `8 / 0 / 0` | **16** | Backward 8-column $S^{-1}$ filter ($2^{-16}$) |
| **R1** | `0x78` | **34** | `7 / 16 / 11` | **106** | Linearized into $\mathbb{F}_2$ system (`Pr = 1`) |
| **R2** | `0x69` | **60** | `10 / 27 / 23` | **193** | Linearized into $\mathbb{F}_2$ system (`Pr = 1`) |
| **R3** | `0x5a` | **5** | `5 / 0 / 0` | **10** | Forward sparse bridge ($2^{-10}$) |
| **R4** | `0x4b` | **9** | `9 / 0 / 0` | **18** | Forward capacity zeroing ($2^{-18}$) |
| **Total** | — | **116** | `39 / 43 / 34` | **343** (Outer: **44**) | Winning branch: **307 eqs, rank 306, $d = 14$** |

---

## 3. Exact Verified Round-by-Round State Trace of `P1`

Initial pre-absorption state $S_{\text{init}}$ and first-block states $X^{(0),A} = S_{\text{init}} \oplus (M_0, 0^4)$, $X^{(0),B} = S_{\text{init}} \oplus (M_0', 0^4)$ with $M_0 = \mathtt{0000000000000000}$ and $M_0' = \mathtt{0102100800003280}$:

```text
X0_A               : 258abac3019fd7e0  1fe8928ba0e60190  2a11c03ef0c098b1  64ae34dc3e52cffd  1c5d44f8cef8ed6e
X0_B               : 2488aacb019fe560  1fe8928ba0e60190  2a11c03ef0c098b1  64ae34dc3e52cffd  1c5d44f8cef8ed6e
dX0 (8 active)     : 0102100800003280  0000000000000000  0000000000000000  0000000000000000  0000000000000000
                     Active cols: [7, 9, 12, 13, 35, 44, 49, 56]

[Round 0 | rc = 0x87 | Active S-boxes = 8 | Weight = 16]
  After S-box y0_A : 671dceab4f4d812b  462808cc11d1e561  d257ed6a6f71465b  4802a852a1996e55  7edb70a4d02a2383
  After S-box y0_B : 671fceab4f4db32b  472a18c411d1d7e1  d257ed6a6f71465b  4902a85aa1997e55  7fdb60acd02a2303
  S-box Diff dy0   : 0002000000003200  0102100800003280  0000000000000000  0100000800001000  0100100800000080
                     (Invariant check: dy0[2] == 0, dy0[1] == M0', dy0[0] ^ dy0[4] == M0')
  Round Out x1_A   : 23e0b0fe87440276  ef4bed665dd29e7a  5435446af174206f  6a7a0cf9e11858c2  2a4ed35458351a7c
  Round Out x1_B   : 25a190fec7643076  f6597d4b5dd13cda  5435446af174206f  637a4c71e31c48c6  2f4cc37c08359af5
  Round Diff dx1   : 0641200040203200  1912902d0003a2a0  0000000000000000  0900408802041004  0502102850008089

[Round 1 | rc = 0x78 | Active S-boxes = 34 | Weight = 106 (Linearized Window Part 1)]
  After S-box y1_A : bfef304bc6fafcc1  b6d18a35639fe6f7  448585f74b7c43ae  d88a56f313cbfc93  a67553e9b9afc4ce
  After S-box y1_B : b2eff0e694dc6ced  bd826ab971bcd65e  519745d25b7b7103  cfdba6de43c8eeba  b826a344fba9c66b
  S-box Diff dy1   : 0d00c0ad5226902c  0b53e08c122330a9  1512c025100732ad  1751f02d50031229  1e53f0ad420602a5
  Round Out x2_A   : 8fd8cbadde0080a2  6a9ae453900d725e  dfd5511b33ef9377  0235982384768789  cfe56eac0d8fa1ee
  Round Out x2_B   : 72b48860443fb01f  237246de4121607e  f41aba2c3fab2446  163537da27373d65  cd2b3ae1478286b6
  Round Diff dx2   : fd6c43cd9a3f30bd  49e8a28dd12c1220  2bcfeb370c44b731  1400aff9a341baec  02ce544d4a0d2758

[Round 2 | rc = 0x69 | Active S-boxes = 60 | Weight = 193 (Linearized Window Part 2 -> 60 to 5 Collapse)]
  After S-box y2_A : 322a02d47994d439  bdd258796474d49b  87702c3b55943ed9  7a974ae77c1b47a7  e752b6dd89f97475
  After S-box y2_B : b0e943c41d82c92d  48f04f777d236bf2  e19d0b2cc1f5393c  2cd671891a35ff8e  db7e496520b5fb85
  S-box Diff dy2   : 82c3411064161d14  f522170e1957bf69  66ed2717946107e5  56413b6e662eb829  3c2cffb8a94c8ff0
  Round Out x3_A   : 31e067021b6e764c  a188721b70a9d4f6  22d5fa961208714e  309a527e60b7ff7b  6258ef0a08192fc6
  Round Out x3_B   : 31e067023b6e76dc  e188721b70a9d4fe  62d5fa9612087146  309a527e40b7ffeb  6258ef0a28192f56
  Round Diff dx3   : 0000000020000090  4000000000000008  4000000000000008  0000000020000090  0000000020000090
                     Active cols: [3, 4, 7, 29, 62] (= rotl64(dx3_0, 3))

[Round 3 | rc = 0x5a | Active S-boxes = 5 | Weight = 10]
  After S-box y3_A : a32fcfeb19512c43  c0e720e561c8f665  3ee2da7295565a99  f0bf77fb194f531f  f2c2cf67082654c9
  After S-box y3_B : a32fcfeb19512c43  80e720e561c8f67d  3ee2da72b5565a09  f0bf77fb194f531f  f2c2cf67082654c9
  S-box Diff dy3   : 0000000000000000  4000000000000018  0000000020000090  0000000000000000  0000000000000000
  Round Out x4_A   : 13b57fb4d250b1d8  0d1db622a40e8b0a  c5683c2215a82ebf  9ecca0795c748c6c  d2a359d3a2cf7907
  Round Out x4_B   : 13b57fb4d250b1d8  4d1db622948e8bd0  85683c2225282e65  9ecca0795c748c6c  d2a359d3a2cf7907
  Round Diff dx4   : 0000000000000000  40000000308000da  40000000308000da  0000000000000000  0000000000000000
                     Active cols: [1, 3, 4, 6, 7, 23, 28, 29, 62] (all 9 cols = 0x0c)

[Round 4 | rc = 0x4b | Active S-boxes = 9 | Weight = 18]
  After S-box y4_A : 411047cd1b841a40  1ae3b83c89616f21  77a92c7decd22b02  978a75be4f5d5005  406669aa7abbf66b
  After S-box y4_B : 011047cd2b041a9a  1ae3b83c89616f21  77a92c7decd22b02  978a75be4f5d5005  406669aa7abbf66b
  S-box Diff dy4   : 40000000308000da  0000000000000000  0000000000000000  0000000000000000  0000000000000000
                     (All 9 active cols hit 0x0c -> 0x10; zero capacity diff!)
  Post-p5 Out Q1_A : 7a19ebeb0279c5e1  b4ecbb06805fd159  45a31ef2ed08762f  3eed5ce61a11a0ff  43dbf8821beeb2b3
  Post-p5 Out Q1_B : 3202ae4f32f9c328  b4ecbb06805fd159  45a31ef2ed08762f  3eed5ce61a11a0ff  43dbf8821beeb2b3
  Post-p5 Diff dQ1 : 481b45a4308006c9  0000000000000000  0000000000000000  0000000000000000  0000000000000000
```

Absorbing second blocks $M_1 = \mathtt{0000000000000000}$ and $M_1' = \mathtt{481b45a4308006c9}$ cancels `dQ1[0]` and merges both trajectories to the identical 320-bit state:

```text
X1_A == X1_B       : 7a19ebeb0279c5e1  b4ecbb06805fd159  45a31ef2ed08762f  3eed5ce61a11a0ff  43dbf8821beeb2b3
```

Continuing through the second $p^5$, NIST SP 800-232 empty-block padding `0x0000000000000001`, and four squeezes produces the identical 256-bit digest:

- **Word form**: `9aff25e278535bc5 33b0bde9599dfc5c fdf3354f5c076b8e 444c2fd7cdd85c4b`
- **Byte transmission order (little-endian)**: `c55b5378e225ff9a 5cfc9d59e9bdb033 8e6b075c4f35f3fd 4b5cd8cdd72f4c44`
