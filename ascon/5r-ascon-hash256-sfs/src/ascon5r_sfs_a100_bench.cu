// ============================================================================
// ascon5r_sfs_a100_bench.cu (v8: Post-Audit Hardened Release — F01..F08, R01..R06 & V7-A..V7-D)
// 5-Round Ascon-Hash256 Full 256-Bit SFS Collision:
// GPU-Native Sliding-Window Multi-GPU Searcher for V100 (sm_70) / A100 (sm_80)
//
// [Cluster V100 (gnall, sm_70) Compile Command]:
//   nvcc -o ascon ascon5r_sfs_a100_bench.cu -O3 -arch=sm_70 -std=c++11 --ptxas-options=-v 2>&1
//
// [Slurm Job Array Launch (1 V100 per task, disjoint canonical head ownership)]:
//   ./ascon --worker $SLURM_ARRAY_TASK_ID --num-workers 8 --run-id $SLURM_ARRAY_JOB_ID --minutes 5730 --report-min 5
//
// [Optional CLI Flags]:
//   --minutes <M>       Total finite positive run duration in minutes (default: 30)
//   --seconds <S>       Total finite positive run duration in seconds
//   --report-min <M>    Periodic finite positive report interval in minutes (default: 3)
//   --report-sec <S>    Periodic finite positive report interval in seconds
//   --worker <ID>       0-based worker ID in [0, num-workers) (default: env WORKER_ID / SLURM_ARRAY_TASK_ID / 0)
//   --num-workers <N>   Total parallel GPU workers in job (default: env NUM_WORKERS / SLURM_ARRAY_TASK_COUNT / 1)
//   --run-id <STR>      Unique non-empty run identifier (1..127 bytes, no '/') isolating DONE flags across runs
//   --max-rows <R>      Exact linear row threshold accepted for RREF expansion (default: 317; legacy --max-leq L maps to L-5)
//   --pol-steps <P>     Deep polishing steps per WalkSAT solution (default: 5200, target <= 309 exact rows)
//   --refresh-step <N>  Fresh Rich GoldenHeads harvested per sliding-window step (default: 64)
//   --dup-thresh <F>    Marginal subspace duplicate/saturation threshold to trigger refresh (default: 0.55)
//   --seed <HEX_OR_INT> Optional explicit 64-bit base seed override
//   --sol-prefix <STR>  Non-empty prefix (<= 240 bytes) for saved full 256-bit strict SFS solution & DONE flag
//   --hwa <W>           Hamming weight of Round-0 capacity column mask a in [7, 12] (default: 8)
// ============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <cmath>
#include <sys/time.h>
#include <unistd.h>
#include <vector>
#include <set>
#include <utility>
#include <algorithm>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD_INLINE __host__ __device__ __forceinline__
#else
#include <pthread.h>
#include <atomic>
#define HD_INLINE inline
#endif

typedef unsigned long long u64;
typedef uint32_t           u32;
typedef uint16_t           u16;
typedef int16_t            s16;
typedef uint8_t            u8;

// 2^26 slots * 8 bytes = 512 MB persistent non-evicting atomicCAS deduplication table in HBM2
#define DEFAULT_DEDUP_SLOTS   (1ULL << 26)
// 16 consecutive u64 slots = 128B cache line; never evicts/overwrites historical fingerprints
#define DEDUP_PROBE_LEN       16
// 512-slot Sliding Ring Buffer = 4.62 MB; active window up to 256 verified Rich Heads
#define NUM_GOLDEN_HEADS      512
#define ACTIVE_WINDOW_HEADS   256
#define MAX_LOG_EXAMPLES      64
#define MAX_DONE_PUB_RETRIES  5
#define MAX_RUN_ID_LEN        127
#define MAX_SOL_PREFIX_LEN    240

static double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static void sleep_ms_host(int ms) {
    if (ms <= 0) return;
    struct timeval tv;
    tv.tv_sec  = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    select(0, NULL, NULL, NULL, &tv);
}

static const u8 HOST_SBOX[32] = {
    0x04, 0x0b, 0x1f, 0x14, 0x1a, 0x15, 0x09, 0x02,
    0x1b, 0x05, 0x08, 0x12, 0x1d, 0x03, 0x06, 0x1c,
    0x1e, 0x13, 0x07, 0x0e, 0x00, 0x0d, 0x11, 0x18,
    0x10, 0x0c, 0x01, 0x19, 0x16, 0x0a, 0x0f, 0x17
};

HD_INLINE int popc32(u32 x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
HD_INLINE int popc64(u64 x) {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}
HD_INLINE int ctz32(u32 x) {
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}
HD_INLINE int ctz64(u64 x) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

HD_INLINE u64 rotr64(u64 x, int r) { return (r == 0) ? x : ((x >> r) | (x << (64 - r))); }
HD_INLINE u64 rotl64(u64 x, int r) { return (r == 0) ? x : ((x << r) | (x >> (64 - r))); }
HD_INLINE u64 sigma0(u64 x) { return x ^ rotr64(x, 19) ^ rotr64(x, 28); }
HD_INLINE u64 sigma1(u64 x) { return x ^ rotr64(x, 61) ^ rotr64(x, 39); }
HD_INLINE u64 sigma2(u64 x) { return x ^ rotr64(x,  1) ^ rotr64(x,  6); }
HD_INLINE u64 sigma3(u64 x) { return x ^ rotr64(x, 10) ^ rotr64(x, 17); }
HD_INLINE u64 sigma4(u64 x) { return x ^ rotr64(x,  7) ^ rotr64(x, 41); }

HD_INLINE void sigma_all(const u64 in[5], u64 out[5]) {
    out[0] = sigma0(in[0]); out[1] = sigma1(in[1]); out[2] = sigma2(in[2]);
    out[3] = sigma3(in[3]); out[4] = sigma4(in[4]);
}

// Pure-register Frobenius inverse Sigma_i^{-1}(x) = Sigma_i^{63}(x) over GF(2)[X]/(X^64 + 1)
HD_INLINE u64 inv_sigma_word(u64 x, int a, int b) {
    x = x ^ rotr64(x, a) ^ rotr64(x, b);
    x = x ^ rotr64(x, (2 * a) & 63) ^ rotr64(x, (2 * b) & 63);
    x = x ^ rotr64(x, (4 * a) & 63) ^ rotr64(x, (4 * b) & 63);
    x = x ^ rotr64(x, (8 * a) & 63) ^ rotr64(x, (8 * b) & 63);
    x = x ^ rotr64(x, (16 * a) & 63) ^ rotr64(x, (16 * b) & 63);
    x = x ^ rotr64(x, (32 * a) & 63) ^ rotr64(x, (32 * b) & 63);
    return x;
}

HD_INLINE void inv_sigma_all_reg(const u64 in[5], u64 out[5]) {
    out[0] = inv_sigma_word(in[0], 19, 28);
    out[1] = inv_sigma_word(in[1], 61, 39);
    out[2] = inv_sigma_word(in[2],  1,  6);
    out[3] = inv_sigma_word(in[3], 10, 17);
    out[4] = inv_sigma_word(in[4],  7, 41);
}

HD_INLINE void sbox_bitsliced(u64 s[5]) {
    s[0] ^= s[4]; s[4] ^= s[3]; s[2] ^= s[1];
    u64 t0 = (~s[0]) & s[1], t1 = (~s[1]) & s[2], t2 = (~s[2]) & s[3],
        t3 = (~s[3]) & s[4], t4 = (~s[4]) & s[0];
    s[0] ^= t1; s[1] ^= t2; s[2] ^= t3; s[3] ^= t4; s[4] ^= t0;
    s[1] ^= s[0]; s[0] ^= s[4]; s[3] ^= s[2]; s[2] = ~s[2];
}

// Pure-register closed-form degree-3 ANF for Ascon 5-bit S^{-1}
HD_INLINE void inv_sbox_fast(u64 y[5]) {
    u64 y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4];
    u64 y32 = y3 & y2, y42 = y4 & y2, y43 = y4 & y3, y21 = y2 & y1, y20 = y2 & y0, y10 = y1 & y0;
    u64 x0 = (~0ULL) ^ y3 ^ y2 ^ y32 ^ (y4 & y32) ^ y1 ^ (y43 & y1) ^ (y43 & y0) ^ (y32 & y0) ^ y10;
    u64 x1 = y4 ^ y32 ^ y1 ^ y0 ^ y20 ^ (y42 & y0);
    u64 x2 = (~0ULL) ^ y4 ^ y43 ^ y2 ^ y42 ^ y32 ^ y1 ^ (y3 & y1) ^ (y43 & y1) ^ y21 ^ (y42 & y1) ^ y0 ^ y20 ^ (y42 & y0) ^ (y3 & y10) ^ (y2 & y10);
    u64 x3 = y4 ^ y3 ^ y42 ^ y1 ^ (y4 & y1) ^ y21 ^ (y42 & y1) ^ y20 ^ (y42 & y0);
    u64 x4 = y3 ^ y42 ^ y32 ^ (y4 & y32) ^ y21 ^ (y42 & y1) ^ y20 ^ (y42 & y0) ^ (y32 & y0) ^ y10;
    y[0] = x0; y[1] = x1; y[2] = x2; y[3] = x3; y[4] = x4;
}

// Capacity-only (words 1..4) S^{-1}(uA) ^ S^{-1}(uB) XOR mask for R0 SFS filtering
HD_INLINE u64 inv_sbox_cap_diff_cols(const u64 uA[5], const u64 uB[5]) {
    u64 a0 = uA[0], a1 = uA[1], a2 = uA[2], a3 = uA[3], a4 = uA[4];
    u64 b0 = uB[0], b1 = uB[1], b2 = uB[2], b3 = uB[3], b4 = uB[4];

    u64 a32 = a3 & a2, a42 = a4 & a2, a43 = a4 & a3, a21 = a2 & a1, a20 = a2 & a0, a10 = a1 & a0;
    u64 b32 = b3 & b2, b42 = b4 & b2, b43 = b4 & b3, b21 = b2 & b1, b20 = b2 & b0, b10 = b1 & b0;

    u64 dx1 = (a4 ^ a32 ^ a1 ^ a0 ^ a20 ^ (a42 & a0)) ^
              (b4 ^ b32 ^ b1 ^ b0 ^ b20 ^ (b42 & b0));
    u64 dx2 = (a4 ^ a43 ^ a2 ^ a42 ^ a32 ^ a1 ^ (a3 & a1) ^ (a43 & a1) ^ a21 ^ (a42 & a1) ^ a0 ^ a20 ^ (a42 & a0) ^ (a3 & a10) ^ (a2 & a10)) ^
              (b4 ^ b43 ^ b2 ^ b42 ^ b32 ^ b1 ^ (b3 & b1) ^ (b43 & b1) ^ b21 ^ (b42 & b1) ^ b0 ^ b20 ^ (b42 & b0) ^ (b3 & b10) ^ (b2 & b10));
    u64 dx3 = (a4 ^ a3 ^ a42 ^ a1 ^ (a4 & a1) ^ a21 ^ (a42 & a1) ^ a20 ^ (a42 & a0)) ^
              (b4 ^ b3 ^ b42 ^ b1 ^ (b4 & b1) ^ b21 ^ (b42 & b1) ^ b20 ^ (b42 & b0));
    u64 dx4 = (a3 ^ a42 ^ a32 ^ (a4 & a32) ^ a21 ^ (a42 & a1) ^ a20 ^ (a42 & a0) ^ (a32 & a0) ^ a10) ^
              (b3 ^ b42 ^ b32 ^ (b4 & b32) ^ b21 ^ (b42 & b1) ^ b20 ^ (b42 & b0) ^ (b32 & b0) ^ b10);
    return dx1 | dx2 | dx3 | dx4;
}

static inline void ascon_p5_host(u64 s[5]) {
    const u64 rc5[5] = {0x87ULL, 0x78ULL, 0x69ULL, 0x5aULL, 0x4bULL};
    for (int r = 0; r < 5; ++r) {
        s[2] ^= rc5[r];
        sbox_bitsliced(s);
        u64 t[5]; sigma_all(s, t);
        for (int i = 0; i < 5; ++i) s[i] = t[i];
    }
}

// Standalone forward 5-round Ascon-Hash256 sponge evaluation starting strictly from pre-absorption S_init (R02)
static inline void ascon5r_sponge_from_pre_absorb(
    const u64 s_init[5], u64 m0, u64 m1, u64 out_after_m0_rate[1], u64 out_post_m1_cap[4], u64 out_digest[4])
{
    u64 s[5] = { s_init[0] ^ m0, s_init[1], s_init[2], s_init[3], s_init[4] };
    out_after_m0_rate[0] = s[0];
    ascon_p5_host(s);
    s[0] ^= m1;
    for (int i = 0; i < 4; ++i) out_post_m1_cap[i] = s[i + 1];
    ascon_p5_host(s);
    s[0] ^= 0x01ULL;
    for (int sq = 0; sq < 4; ++sq) {
        ascon_p5_host(s);
        out_digest[sq] = s[0];
    }
}

HD_INLINE int col5(const u64 w[5], int j) {
    return (int)((((w[0] >> j) & 1ULL) << 4) | (((w[1] >> j) & 1ULL) << 3) |
                 (((w[2] >> j) & 1ULL) << 2) | (((w[3] >> j) & 1ULL) << 1) |
                 (((w[4] >> j) & 1ULL) << 0));
}
HD_INLINE void set_col5(u64 w[5], int j, int v) {
    for (int i = 0; i < 5; ++i) {
        if ((v >> (4 - i)) & 1) w[i] |= (1ULL << j);
        else w[i] &= ~(1ULL << j);
    }
}

HD_INLINE u64 eval_anf64(const u64 x[5], const u64 anf[32]) {
    u64 m[32];
    m[0] = ~0ULL;
    m[1] = x[4]; m[2] = x[3]; m[3] = x[3] & x[4];
    m[4] = x[2]; m[5] = x[2] & x[4]; m[6] = x[2] & x[3]; m[7] = m[6] & x[4];
    m[8] = x[1];
    for (int s = 9; s < 16; ++s) m[s] = x[1] & m[s - 8];
    m[16] = x[0];
    for (int s = 17; s < 32; ++s) m[s] = x[0] & m[s - 16];
    u64 res = 0;
    for (int s = 0; s < 32; ++s) res ^= (m[s] & anf[s]);
    return res;
}

HD_INLINE u64 splitmix64(u64& state) {
    u64 z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

HD_INLINE u64 stateless_mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Subspace hashes always have bit 63 == 0 (and != 0ULL); head signatures always have bit 63 == 1
HD_INLINE u64 compute_subspace_hash(
    u64 head_a, u64 head_b0, u64 head_c0, const u64 dy1[5], u32 canon_outer_w2_mask)
{
    u64 h = head_a ^ rotl64(head_b0, 19) ^ rotl64(head_c0, 41) ^
            ((u64)canon_outer_w2_mask * 0x9e3779b97f4a7c15ULL);
    for (int i = 0; i < 5; ++i) {
        u64 z = dy1[i] + 0x9e3779b97f4a7c15ULL * (u64)(i + 1);
        h ^= splitmix64(z);
        h = rotl64(h, 13) * 0xbf58476d1ce4e5b9ULL;
    }
    h = (h ^ (h >> 31)) & 0x7FFFFFFFFFFFFFFFULL;
    return (h == 0ULL) ? 1ULL : h;
}

HD_INLINE u64 compute_head_sig(u64 a, u64 b0, u64 c0) {
    u64 z = a ^ rotl64(b0, 19) ^ rotl64(c0, 41) ^ 0x517cc1b727220a95ULL;
    return splitmix64(z) | (1ULL << 63);
}

// Deterministic canonical multi-GPU head partition: guarantees 0% cross-worker head/subspace overlap (F03)
HD_INLINE int head_owner_worker(u64 hsig, int num_workers) {
    return (num_workers <= 1) ? 0 : (int)(((hsig & 0x7FFFFFFFFFFFFFFFULL) >> 1) % (u64)num_workers);
}

HD_INLINE void non8_head_bounds(int hw_a, int& min_as1, int& max_as1, int& min_K) {
    if (hw_a == 7) {
        min_as1 = 34; max_as1 = 42; min_K = 78;
    } else {
        min_as1 = 32; max_as1 = 46; min_K = 78;
    }
}

// Non-evicting 16-slot linear probe outcome: saturated uninserted keys MUST be skipped, never counted unique (R01)
enum DedupOutcome {
    DEDUP_INSERTED_UNIQUE = 0,
    DEDUP_EXISTING_DUP    = 1,
    DEDUP_SATURATED_SKIP  = 2
};

HD_INLINE DedupOutcome dedup_probe_insert_16(u64* dedup_tbl, u64 dedup_mask, u64 key) {
    u64 base_slot = key & dedup_mask;
    for (int probe = 0; probe < DEDUP_PROBE_LEN; ++probe) {
        size_t slot = (size_t)((base_slot + (u64)probe) & dedup_mask);
#ifdef __CUDA_ARCH__
        u64 prev = atomicCAS(&dedup_tbl[slot], 0ULL, key);
#else
        u64 prev = __sync_val_compare_and_swap(&dedup_tbl[slot], 0ULL, key);
#endif
        if (prev == key)  return DEDUP_EXISTING_DUP;
        if (prev == 0ULL) return DEDUP_INSERTED_UNIQUE;
    }
    return DEDUP_SATURATED_SKIP;
}

struct GoldenHead {
    u64 a, b0, c0;
    u64 dy0[5], dx1[5], p_dy1[5], p_dx2[5];
    u64 r1_w4_anf[32];
    int hw_a, as1, K;
    u64 null_dy1[112][5], null_dx2[112][5];
};

struct ConstTables {
    u64 bad_anf[32], w3_anf[32], w4_anf[32];
    u64 dy2[5], dx3[5], dy3[5], dx4[5];
    u8  dy2_col[64];
    u8  out_base[32], out_basis_cnt[32], out_basis[32][4];
    u8  in_par_cnt[32], in_par_mask[32][5], in_par_rhs[32][5];
    u8  ddt_weight[32][32];
    // Exact R1 equations: for w==2, [0] is shared hyperplane eq, [1..2] is F0, r1_mask_alt[0..1] is F1
    u8  r1_eq_cnt[32][32], r1_mask[32][32][4], r1_rhs0[32][32][4];
    u8  r1_mask_alt[32][32][2], r1_rhs_alt[32][32][2];
    u8  r2_eq_cnt[32][32], r2_mask[32][32][4], r2_x0[32][32];
    GoldenHead heads[NUM_GOLDEN_HEADS];
};

static void build_2d_flat_eqs(int y0, int dy, int v2, int shared_mask, u8 out_m[2], u8 out_r[2]) {
    int bas[5] = {0, 0, 0, 0, 0};
    for (int b = 4; b >= 0; --b) if ((shared_mask >> b) & 1) { bas[b] = shared_mask; break; }
    int cnt = 0;
    for (int m = 1; m < 32 && cnt < 2; ++m) {
        if (__builtin_parity((unsigned)(m & dy)) || __builtin_parity((unsigned)(m & v2))) continue;
        int tmp = m;
        for (int b = 4; b >= 0; --b) if ((tmp >> b) & 1) {
            if (!bas[b]) {
                bas[b] = tmp;
                out_m[cnt] = (u8)m;
                out_r[cnt] = (u8)__builtin_parity((unsigned)(m & y0));
                cnt++;
                break;
            }
            tmp ^= bas[b];
        }
    }
}

static bool build_golden_head(
    const ConstTables& T, u64 a, u64 b0, u64 c0,
    int min_as1, int max_as1, int min_K, GoldenHead& gh)
{
    memset(&gh, 0, sizeof(gh));
    gh.a = a; gh.b0 = b0; gh.c0 = c0;
    gh.hw_a = popc64(a);
    gh.dy0[0] = b0; gh.dy0[1] = a; gh.dy0[2] = 0ULL; gh.dy0[3] = c0; gh.dy0[4] = a ^ b0;
    gh.dx1[0] = sigma0(b0); gh.dx1[1] = sigma1(a); gh.dx1[2] = 0ULL;
    gh.dx1[3] = sigma3(c0); gh.dx1[4] = sigma4(a ^ b0);
    gh.as1 = popc64(gh.dx1[0] | gh.dx1[1] | gh.dx1[3] | gh.dx1[4]);
    if (gh.as1 < min_as1 || gh.as1 > max_as1) return false;

    u8 bv_col[224], bv_val[224];
    int D = 0;
    u64 dy1_base[5] = {0,0,0,0,0}, dx2_base[5];
    for (int j = 0; j < 64; ++j) {
        int a1 = col5(gh.dx1, j);
        if (!a1) continue;
        set_col5(dy1_base, j, T.out_base[a1]);
        for (int k = 0; k < T.out_basis_cnt[a1] && D < 224; ++k) {
            bv_col[D] = (u8)j; bv_val[D] = T.out_basis[a1][k]; D++;
        }
        u8 fw4[32];
        for (int b1 = 0; b1 < 32; ++b1) fw4[b1] = (T.ddt_weight[a1][b1] == 4) ? 1u : 0u;
        for (int bit = 0; bit < 5; ++bit)
            for (int s = 0; s < 32; ++s)
                if ((s >> bit) & 1) fw4[s] ^= fw4[s ^ (1 << bit)];
        for (int s = 0; s < 32; ++s) if (fw4[s]) gh.r1_w4_anf[s] |= (1ULL << j);
    }
    if (D < min_K + 18 || D >= 224) return false;
    sigma_all(dy1_base, dx2_base);
    for (int i = 0; i < 5; ++i) { gh.p_dy1[i] = dy1_base[i]; gh.p_dx2[i] = dx2_base[i]; }

    u32 par_mat[232][8];
    memset(par_mat, 0, sizeof(par_mat));
    int m_par = 0;
    for (int c = 0; c < 64; ++c) {
        int b2 = T.dy2_col[c], ba2 = col5(dx2_base, c);
        for (int p = 0; p < T.in_par_cnt[b2] && m_par < 232; ++p) {
            par_mat[m_par][7] = (u32)(T.in_par_rhs[b2][p] ^ (popc32((u32)(T.in_par_mask[b2][p] & ba2)) & 1));
            m_par++;
        }
    }
    for (int v = 0; v < D; ++v) {
        u64 vy[5] = {0,0,0,0,0}, vx[5];
        set_col5(vy, bv_col[v], bv_val[v]);
        sigma_all(vy, vx);
        int row = 0;
        for (int c = 0; c < 64; ++c) {
            int b2 = T.dy2_col[c], va2 = col5(vx, c);
            for (int p = 0; p < T.in_par_cnt[b2] && row < m_par; ++p) {
                if (popc32((u32)(T.in_par_mask[b2][p] & va2)) & 1) par_mat[row][v >> 5] |= (1u << (v & 31));
                row++;
            }
        }
    }
    int rank_par = 0;
    s16 piv_col[232], piv_row[224];
    for (int i = 0; i < 224; ++i) piv_row[i] = -1;
    for (int col = 0; col < D && rank_par < m_par; ++col) {
        int piv = -1;
        for (int r = rank_par; r < m_par; ++r) if (par_mat[r][col >> 5] & (1u << (col & 31))) { piv = r; break; }
        if (piv == -1) continue;
        for (int w = 0; w < 8; ++w) std::swap(par_mat[rank_par][w], par_mat[piv][w]);
        piv_col[rank_par] = (s16)col; piv_row[col] = (s16)rank_par;
        for (int r = 0; r < m_par; ++r) if (r != rank_par && (par_mat[r][col >> 5] & (1u << (col & 31))))
            for (int w = 0; w < 8; ++w) par_mat[r][w] ^= par_mat[rank_par][w];
        rank_par++;
    }
    for (int r = rank_par; r < m_par; ++r) if (par_mat[r][7] & 1u) return false;
    if (D - rank_par < min_K) return false;

    for (int r = 0; r < rank_par; ++r) if (par_mat[r][7] & 1u) {
        int v = piv_col[r]; u64 vy[5] = {0,0,0,0,0}, vx[5];
        set_col5(vy, bv_col[v], bv_val[v]); sigma_all(vy, vx);
        for (int i = 0; i < 5; ++i) { gh.p_dy1[i] ^= vy[i]; gh.p_dx2[i] ^= vx[i]; }
    }
    int free_cols[112], K = 0;
    for (int col = 0; col < D && K < 112; ++col) if (piv_row[col] == -1) free_cols[K++] = col;
    if (K < min_K) return false;
    gh.K = K;
    for (int k = 0; k < K; ++k) {
        int col = free_cols[k]; u64 ny[5] = {0,0,0,0,0};
        set_col5(ny, bv_col[col], bv_val[col]);
        for (int r = 0; r < rank_par; ++r) if (par_mat[r][col >> 5] & (1u << (col & 31))) {
            int pv = piv_col[r];
            for (int i = 0; i < 5; ++i) ny[i] ^= (u64)((bv_val[pv] >> (4 - i)) & 1) << bv_col[pv];
        }
        sigma_all(ny, gh.null_dx2[k]);
        for (int i = 0; i < 5; ++i) gh.null_dy1[k][i] = ny[i];
    }
    return true;
}

static bool quick_ws_verify_host(const ConstTables& T, const GoldenHead& gh, u64& rng) {
    int wins = 0;
    for (int t = 0; t < 6; ++t) {
        u64 cdy[5], cdx[5];
        for (int i = 0; i < 5; ++i) { cdy[i] = gh.p_dy1[i]; cdx[i] = gh.p_dx2[i]; }
        u64 rm0 = splitmix64(rng), rm1 = splitmix64(rng);
        for (int k = 0; k < gh.K; ++k) {
            u64 word = (k < 64) ? rm0 : rm1;
            if ((word >> (k & 63)) & 1ULL)
                for (int i = 0; i < 5; ++i) { cdy[i] ^= gh.null_dy1[k][i]; cdx[i] ^= gh.null_dx2[k][i]; }
        }
        for (int step = 0; step < 2200; ++step) {
            u64 bm = eval_anf64(cdx, T.bad_anf);
            int cbad = popc64(bm);
            if (cbad == 0) { wins++; break; }
            if ((step == 550 && cbad > 9) || (step == 1300 && cbad > 4)) break;
            u64 rw = splitmix64(rng);
            int pidx = (int)(rw % (u64)cbad);
            for (int q = 0; q < pidx; ++q) bm &= (bm - 1ULL);
            int tc = ctz64(bm);
            u8 touch[112]; int tsz = 0;
            for (int kk = 0; kk < gh.K; ++kk) {
                u64 tm = gh.null_dx2[kk][0] | gh.null_dx2[kk][1] | gh.null_dx2[kk][2] |
                         gh.null_dx2[kk][3] | gh.null_dx2[kk][4];
                if ((tm >> tc) & 1ULL) touch[tsz++] = (u8)kk;
            }
            if (!tsz) break;
            int best_k = -1, best_b = 999;
            if (((rw >> 20) & 127ULL) < 28ULL) best_k = touch[(rw >> 28) % (u64)tsz];
            else {
                for (int s = 0; s < tsz; ++s) {
                    int kk = touch[s];
                    u64 tx[5];
                    for (int i = 0; i < 5; ++i) tx[i] = cdx[i] ^ gh.null_dx2[kk][i];
                    int nb = popc64(eval_anf64(tx, T.bad_anf));
                    if (nb < best_b || (nb == best_b && (splitmix64(rng) & 1ULL))) { best_b = nb; best_k = kk; }
                }
            }
            for (int i = 0; i < 5; ++i) { cdy[i] ^= gh.null_dy1[best_k][i]; cdx[i] ^= gh.null_dx2[best_k][i]; }
        }
        if (wins >= 1 && t >= 2) break;
    }
    return wins >= 1;
}

static int init_host_tables(
    ConstTables& T, int hw_a, int worker_id, int num_workers, u64 worker_salt,
    std::vector<u64>& out_reserved_head_sigs)
{
    memset(&T, 0, sizeof(T));
    int DDT[32][32];
    memset(DDT, 0, sizeof(DDT));
    for (int x = 0; x < 32; ++x)
        for (int dx = 0; dx < 32; ++dx)
            DDT[dx][HOST_SBOX[x] ^ HOST_SBOX[x ^ dx]]++;

    u64 dx3[5] = {0x0000000004000012ULL, 0x0800000000000001ULL, 0x0800000000000001ULL, 0x0000000004000012ULL, 0x0000000004000012ULL};
    u64 dy3[5] = {0ULL, 0x0800000000000003ULL, 0x0000000004000012ULL, 0ULL, 0ULL};
    for (int i = 0; i < 5; ++i) { T.dx3[i] = dx3[i]; T.dy3[i] = dy3[i]; }
    inv_sigma_all_reg(dx3, T.dy2);
    sigma_all(T.dy3, T.dx4);
    for (int c = 0; c < 64; ++c) T.dy2_col[c] = (u8)col5(T.dy2, c);

    for (int dx = 0; dx < 32; ++dx) {
        for (int dy = 0; dy < 32; ++dy) {
            if (dx == 0 && dy == 0) { T.ddt_weight[0][0] = 0; continue; }
            if (DDT[dx][dy] == 0) { T.ddt_weight[dx][dy] = 255; continue; }
            int w = 0; while ((DDT[dx][dy] << w) < 32) w++;
            T.ddt_weight[dx][dy] = (u8)w;
        }
    }

    for (int c = 0; c < 64; ++c) {
        int b2 = T.dy2_col[c];
        u8 f_bad[32], f_w3[32], f_w4[32];
        for (int a2 = 0; a2 < 32; ++a2) {
            f_bad[a2] = (DDT[a2][b2] == 0) ? 1u : 0u;
            f_w3[a2]  = (T.ddt_weight[a2][b2] == 3) ? 1u : 0u;
            f_w4[a2]  = (T.ddt_weight[a2][b2] == 4) ? 1u : 0u;
        }
        for (int bit = 0; bit < 5; ++bit)
            for (int s = 0; s < 32; ++s)
                if ((s >> bit) & 1) {
                    f_bad[s] ^= f_bad[s ^ (1 << bit)];
                    f_w3[s]  ^= f_w3[s ^ (1 << bit)];
                    f_w4[s]  ^= f_w4[s ^ (1 << bit)];
                }
        for (int s = 0; s < 32; ++s) {
            if (f_bad[s]) T.bad_anf[s] |= (1ULL << c);
            if (f_w3[s])  T.w3_anf[s]  |= (1ULL << c);
            if (f_w4[s])  T.w4_anf[s]  |= (1ULL << c);
        }
    }

    for (int al = 1; al < 32; ++al) {
        std::vector<int> betas;
        for (int b = 1; b < 32; ++b) if (DDT[al][b] > 0) betas.push_back(b);
        T.out_base[al] = (u8)betas[0];
        int bas[5] = {0,0,0,0,0};
        for (size_t bi = 0; bi < betas.size(); ++bi) {
            int d = betas[bi] ^ betas[0];
            for (int bit = 4; bit >= 0; --bit) if ((d >> bit) & 1) {
                if (!bas[bit]) { bas[bit] = d; T.out_basis[al][T.out_basis_cnt[al]++] = (u8)d; break; }
                d ^= bas[bit];
            }
        }
    }
    for (int bit = 0; bit < 5; ++bit) { T.in_par_mask[0][bit] = (u8)(1 << bit); T.in_par_rhs[0][bit] = 0; }
    T.in_par_cnt[0] = 5;
    for (int beta = 1; beta < 32; ++beta) {
        std::vector<int> alphas;
        for (int al = 1; al < 32; ++al) if (DDT[al][beta] > 0) alphas.push_back(al);
        int pbas[5] = {0,0,0,0,0};
        for (int m = 1; m < 32; ++m) {
            int p0 = __builtin_parity((unsigned)(m & alphas[0]));
            bool ok = true;
            for (size_t ai = 0; ai < alphas.size(); ++ai)
                if (__builtin_parity((unsigned)(m & alphas[ai])) != p0) { ok = false; break; }
            if (!ok) continue;
            int tmp = m;
            for (int bit = 4; bit >= 0; --bit) if ((tmp >> bit) & 1) {
                if (!pbas[bit]) {
                    pbas[bit] = tmp;
                    int idx = T.in_par_cnt[beta]++;
                    T.in_par_mask[beta][idx] = (u8)m; T.in_par_rhs[beta][idx] = (u8)p0;
                    break;
                }
                tmp ^= pbas[bit];
            }
        }
    }

    for (int dx = 1; dx < 32; ++dx) {
        for (int dy = 1; dy < 32; ++dy) {
            if (!DDT[dx][dy]) continue;
            bool inY[32]; memset(inY, 0, sizeof(inY));
            std::vector<int> Y, X;
            for (int x = 0; x < 32; ++x) if ((HOST_SBOX[x] ^ HOST_SBOX[x ^ dx]) == dy) {
                X.push_back(x); Y.push_back(HOST_SBOX[x]); inY[HOST_SBOX[x]] = true;
            }
            int w = T.ddt_weight[dx][dy];
            if (w >= 3) {
                int y0 = Y[0]; std::vector<int> fbas; fbas.push_back(dy);
                if (w == 3) {
                    for (size_t yi = 0; yi < Y.size(); ++yi)
                        if (Y[yi] != y0 && Y[yi] != (y0 ^ dy)) { fbas.push_back(Y[yi] ^ y0); break; }
                }
                int pbas[5] = {0,0,0,0,0};
                for (int m = 1; m < 32; ++m) {
                    bool orth = true;
                    for (size_t vi = 0; vi < fbas.size(); ++vi)
                        if (__builtin_parity((unsigned)(m & fbas[vi]))) orth = false;
                    if (!orth) continue;
                    int tmp = m;
                    for (int bit = 4; bit >= 0; --bit) if ((tmp >> bit) & 1) {
                        if (!pbas[bit]) {
                            pbas[bit] = tmp;
                            int idx = T.r1_eq_cnt[dx][dy]++;
                            T.r1_mask[dx][dy][idx] = (u8)m;
                            T.r1_rhs0[dx][dy][idx] = (u8)__builtin_parity((unsigned)(m & y0));
                            break;
                        }
                        tmp ^= pbas[bit];
                    }
                }
            } else {
                int sh_m = 0, sh_r = 0;
                for (int m = 1; m < 32; ++m) {
                    int p0 = __builtin_parity((unsigned)(m & Y[0])); bool all_same = true;
                    for (size_t yi = 0; yi < Y.size(); ++yi)
                        if (__builtin_parity((unsigned)(m & Y[yi])) != p0) { all_same = false; break; }
                    if (all_same) { sh_m = m; sh_r = p0; break; }
                }
                int y0 = Y[0], v2 = 0;
                for (size_t yi = 0; yi < Y.size(); ++yi)
                    if (Y[yi] != y0 && Y[yi] != (y0 ^ dy) && inY[Y[yi] ^ dy]) { v2 = Y[yi] ^ y0; break; }
                bool inF0[32]; memset(inF0, 0, sizeof(inF0));
                inF0[y0] = inF0[y0 ^ dy] = inF0[y0 ^ v2] = inF0[y0 ^ dy ^ v2] = true;
                std::vector<int> F1;
                for (size_t yi = 0; yi < Y.size(); ++yi) if (!inF0[Y[yi]]) F1.push_back(Y[yi]);
                int z0 = F1[0], w2 = 0;
                for (size_t zi = 0; zi < F1.size(); ++zi) if (F1[zi] != z0 && F1[zi] != (z0 ^ dy)) { w2 = F1[zi] ^ z0; break; }

                T.r1_eq_cnt[dx][dy] = 3;
                T.r1_mask[dx][dy][0] = (u8)sh_m; T.r1_rhs0[dx][dy][0] = (u8)sh_r;
                build_2d_flat_eqs(y0, dy, v2, sh_m, &T.r1_mask[dx][dy][1], &T.r1_rhs0[dx][dy][1]);
                build_2d_flat_eqs(z0, dy, w2, sh_m, &T.r1_mask_alt[dx][dy][0], &T.r1_rhs_alt[dx][dy][0]);
            }

            int x0 = X[0], xbas[5] = {0,0,0,0,0};
            T.r2_x0[dx][dy] = (u8)x0;
            for (size_t xi = 0; xi < X.size(); ++xi) {
                int d = X[xi] ^ x0;
                for (int bit = 4; bit >= 0; --bit) if ((d >> bit) & 1) { if (!xbas[bit]) { xbas[bit] = d; break; } d ^= xbas[bit]; }
            }
            int xpbas[5] = {0,0,0,0,0};
            for (int m = 1; m < 32; ++m) {
                bool orth = true;
                for (int bit = 0; bit < 5; ++bit)
                    if (xbas[bit] && __builtin_parity((unsigned)(m & xbas[bit]))) orth = false;
                if (!orth) continue;
                int tmp = m;
                for (int bit = 4; bit >= 0; --bit) if ((tmp >> bit) & 1) {
                    if (!xpbas[bit]) { xpbas[bit] = tmp; T.r2_mask[dx][dy][T.r2_eq_cnt[dx][dy]++] = (u8)m; break; }
                    tmp ^= xpbas[bit];
                }
            }
        }
    }

    int distinct_built = 0;
    std::set<u64> seen_set;
    u64 hrng = 0x243f6a8885a308d3ULL ^ ((u64)hw_a * 0x9e3779b97f4a7c15ULL) ^ worker_salt;

    if (hw_a == 8) {
        // 32 host-verified Super-Rich AS1=33..36, low-C4 Golden Seeds (mean Pairs/Subspace = 205,628 @ rows<=317),
        // ordered in snake-balanced rank order; ALL 32 signatures are reserved in d_dedup on EVERY worker so no
        // worker's dynamic harvester ever re-discovers a preset owned by another worker (F03).
        const u64 rich_preset[32][3] = {
            {0x1004460800000202ULL, 0x1004020800000000ULL, 0x0000400000000002ULL},
            {0x1004460800000202ULL, 0x1004020800000200ULL, 0x0000060000000200ULL},
            {0x0004000048280441ULL, 0x0004000040280041ULL, 0x0004000040200041ULL},
            {0x1000080122102040ULL, 0x1000000102002040ULL, 0x1000000002002000ULL},
            {0x5000060600420000ULL, 0x1000040000420000ULL, 0x0000000000420000ULL},
            {0x0008017010100100ULL, 0x0000017000100100ULL, 0x0008003010100000ULL},
            {0x1004460800000202ULL, 0x0000020800000200ULL, 0x1000020000000000ULL},
            {0x0008017010100100ULL, 0x0000017010100000ULL, 0x0000003010100000ULL},
            {0x0004000048280441ULL, 0x0004000048200001ULL, 0x0004000000200440ULL},
            {0x01820000000e00a0ULL, 0x0000000000080000ULL, 0x01020000000c0000ULL},
            {0x0008017010100100ULL, 0x0000013010100100ULL, 0x0008007010000000ULL},
            {0x5000060600420000ULL, 0x1000000200420000ULL, 0x0000000400420000ULL},
            {0x0008017010100100ULL, 0x0000013000100100ULL, 0x0008003000000000ULL},
            {0x0004000048280441ULL, 0x0004000048200401ULL, 0x0004000000200040ULL},
            {0x0008017010100100ULL, 0x0000003010100100ULL, 0x0008003000000000ULL},
            {0x0008017010100100ULL, 0x0000017000100100ULL, 0x0008013010000000ULL},
            {0x0008017010100100ULL, 0x0000013000100100ULL, 0x0008007010100000ULL},
            {0x0004000048280441ULL, 0x0004000048200001ULL, 0x0004000000200041ULL},
            {0x0008017010100100ULL, 0x0000013010100100ULL, 0x0000007010000000ULL},
            {0x01820000000e00a0ULL, 0x0002000000080000ULL, 0x01020000000c0000ULL},
            {0x1004460800000202ULL, 0x1004020000000200ULL, 0x0000440000000002ULL},
            {0x0008017010100100ULL, 0x0000017010100000ULL, 0x0000007010100000ULL},
            {0x0004000048280441ULL, 0x0004000048200041ULL, 0x0004000000280440ULL},
            {0x0004000048280441ULL, 0x0004000048200001ULL, 0x0004000000280040ULL},
            {0x00020e0a02010000ULL, 0x00020c0a02010000ULL, 0x0000040202010000ULL},
            {0x0600000822008300ULL, 0x0600000802000300ULL, 0x0200000020008100ULL},
            {0x1000080122102040ULL, 0x0000080102002040ULL, 0x1000000100002040ULL},
            {0x0008017010100100ULL, 0x0000003010100100ULL, 0x0000007010000000ULL},
            {0x1004460800000202ULL, 0x1004060800000200ULL, 0x0000040000000200ULL},
            {0x0008017010100100ULL, 0x0000017000100100ULL, 0x0008003000100000ULL},
            {0x0004000048280441ULL, 0x0004000000000001ULL, 0x0000000040000041ULL},
            {0x0004000048280441ULL, 0x0000000048200001ULL, 0x0004000000200440ULL}
        };

        for (int i = 0; i < 32; ++i) {
            u64 sa = rich_preset[i][0], sb = rich_preset[i][1], sc = rich_preset[i][2];
            u64 hsig = compute_head_sig(sa, sb, sc);
            if (seen_set.insert(hsig).second) out_reserved_head_sigs.push_back(hsig);
            if (num_workers > 1 && (i % num_workers) != (worker_id % num_workers)) continue;
            if (distinct_built >= ACTIVE_WINDOW_HEADS) continue;
            GoldenHead cand;
            if (!build_golden_head(T, sa, sb, sc, 31, 36, 74, cand)) continue;
            T.heads[distinct_built++] = cand;
        }
    }

    // Bounded host fallback initialization with deterministic cross-worker partition (F03 + F06)
    if (distinct_built == 0 && hw_a >= 7 && hw_a <= 12) {
        int min_as1 = 32, max_as1 = 46, min_K = 78;
        non8_head_bounds(hw_a, min_as1, max_as1, min_K);
        double t_init0 = now_sec();
        const int max_init_attempts = 250000;
        int target_init = (num_workers > 8) ? 2 : 4;
        int sub_tries = (num_workers > 1) ? ((num_workers <= 16) ? num_workers : 16) : 1;
        for (int att = 0; att < max_init_attempts && distinct_built < target_init; ++att) {
            if ((att & 1023) == 1023 && (now_sec() - t_init0) >= 6.0) break;
            u64 a = 0ULL;
            if (hw_a >= 10 && (att & 1) == 0) {
                a = (1ULL << (splitmix64(hrng) & 63ULL));
                while (popc64(a) < hw_a) {
                    u64 r2 = splitmix64(hrng);
                    int b1 = (int)(r2 & 63ULL), b2 = (int)((r2 >> 8) & 63ULL);
                    int s1 = ((a >> b1) & 1ULL) ? 999 : popc64(sigma1(a | (1ULL << b1)));
                    int s2 = ((a >> b2) & 1ULL) ? 999 : popc64(sigma1(a | (1ULL << b2)));
                    int pick = (s1 <= s2) ? b1 : b2;
                    if ((a >> pick) & 1ULL) pick = (int)((r2 >> 16) & 63ULL);
                    a |= (1ULL << pick);
                }
            } else {
                while (popc64(a) < hw_a) a |= (1ULL << (splitmix64(hrng) & 63ULL));
            }
            u64 b0 = 0ULL, c0 = 0ULL, hsig = 0ULL;
            bool owned = false;
            for (int st = 0; st < sub_tries; ++st) {
                b0 = a & (splitmix64(hrng) | splitmix64(hrng));
                c0 = a & splitmix64(hrng);
                if (!b0 && !c0) c0 = a & (~(a - 1ULL));
                hsig = compute_head_sig(a, b0, c0);
                if (head_owner_worker(hsig, num_workers) == (worker_id % num_workers)) { owned = true; break; }
            }
            if (!owned || seen_set.count(hsig)) continue;
            GoldenHead cand;
            if (!build_golden_head(T, a, b0, c0, min_as1, max_as1, min_K, cand)) continue;
            if (!quick_ws_verify_host(T, cand, hrng)) continue;
            seen_set.insert(hsig);
            out_reserved_head_sigs.push_back(hsig);
            T.heads[distinct_built++] = cand;
        }
    }

    return distinct_built;
}

struct HitExample {
    u32 tier;
    u32 cap_coll_bits;
    u64 y1A[5];
    u64 dy1[5];
    int rot;
};

struct GlobalStats {
    u64 unique_subspaces_probed;
    u64 base_trails_solved;
    u64 dup_trails_skipped;
    u64 dedup_probe_saturated;
    u64 head_dedup_saturated;
    u64 total_evaluated_pairs;
    u64 r0_pass_ge6;
    u64 r0_cap_zero;
    u64 r3_subsample_trials;
    u64 r3_subsample_hits;
    u64 r0_r3_trail_hits;
    u64 strict_cap_240b;
    u64 strict_cap_248b;
    u64 strict_cap_252b;
    u64 tier5_full_256b_sfs;
    u64 near_cap_both_248b;
    u64 full_digest_near_sfs_5;
    u64 full_digest_near_sfs_6;
    u32 has_strict_winner;
    u32 tier1_example_count;
    u32 tier2_example_count;
    u32 tier3_example_count;
    u32 near_example_count;
    u32 example_count;
    HitExample strict_winner;
    HitExample examples[MAX_LOG_EXAMPLES];
};

// 19,952 B/warp -> 4 warps/block = 79,808 B (fits in V100 96 KB smem/SM & A100 164 KB smem/SM)
struct WarpShared {
    u32 mat[344][13];
    s16 piv_col[344];
    s16 piv_row[320];
    u8  w2_cols[8];
    u64 y1_part[5];
    u64 basis[16][5];
    u64 saved_dy1[5], saved_dx2[5];
    u32 saved_outer_w2;
};

// 18,048 B/warp -> 4 warps/block = 72,192 B
struct HarvestWarpShared {
    u32 par_mat[232][8];
    GoldenHead cand;
    s16 piv_col[232];
    s16 piv_row[224];
    s16 free_cols[112];
    u8  bv_col[224];
    u8  bv_val[224];
    int D, m_par;
};

HD_INLINE void flip_mat_bit320(u32 mat[344][13], int row, int bit) {
    mat[row][bit >> 5] ^= (1u << (bit & 31));
}

#ifdef __CUDACC__
__constant__ u64 d_bad_anf[32];
__constant__ u64 d_w3_anf[32];
__constant__ u64 d_w4_anf[32];

// Exact expanded linear system row count: 120 base R2 rows (60 active dy2 cols) + 1 canonical row = 121 (F07)
__device__ __forceinline__ int exact_lin_rows_dev(const GoldenHead* gh, const u64 yy[5], const u64 xx[5]) {
    return 121 + 3 * gh->as1
         + __popcll(eval_anf64(yy, gh->r1_w4_anf))
         + __popcll(eval_anf64(xx, d_w3_anf))
         + 2 * __popcll(eval_anf64(xx, d_w4_anf));
}

__device__ bool walksat_core_dev(
    const GoldenHead* gh, u64& rng, int max_steps, u64 cdy[5], u64 cdx[5])
{
    int K = gh->K;
    for (int i = 0; i < 5; ++i) { cdy[i] = gh->p_dy1[i]; cdx[i] = gh->p_dx2[i]; }
    u64 rm0 = splitmix64(rng), rm1 = splitmix64(rng);
    for (int k = 0; k < K; ++k) {
        u64 word = (k < 64) ? rm0 : rm1;
        if ((word >> (k & 63)) & 1ULL)
            for (int i = 0; i < 5; ++i) { cdy[i] ^= gh->null_dy1[k][i]; cdx[i] ^= gh->null_dx2[k][i]; }
    }
    for (int step = 0; step < max_steps; ++step) {
        u64 bm = eval_anf64(cdx, d_bad_anf);
        int cbad = __popcll(bm);
        if (cbad == 0) return true;
        if ((step == 550 && cbad > 9) || (step == 1350 && cbad > 4)) return false;

        u64 rw = splitmix64(rng);
        int pidx = (int)(rw % (u64)cbad);
        for (int q = 0; q < pidx; ++q) bm &= (bm - 1ULL);
        int tc = __ffsll((long long)bm) - 1;

        u8 touch[112];
        int tsz = 0;
        for (int kk = 0; kk < K; ++kk) {
            u64 tm = gh->null_dx2[kk][0] | gh->null_dx2[kk][1] | gh->null_dx2[kk][2] |
                     gh->null_dx2[kk][3] | gh->null_dx2[kk][4];
            if ((tm >> tc) & 1ULL) touch[tsz++] = (u8)kk;
        }
        if (tsz == 0) return false;

        int best_k = -1;
        if (((rw >> 20) & 127ULL) < 28ULL) {
            best_k = touch[(rw >> 28) % (u32)tsz];
        } else {
            int best_b = 999;
            for (int s = 0; s < tsz; ++s) {
                int kk = touch[s];
                u64 tx[5];
                for (int i = 0; i < 5; ++i) tx[i] = cdx[i] ^ gh->null_dx2[kk][i];
                int nb = __popcll(eval_anf64(tx, d_bad_anf));
                if (nb < best_b || (nb == best_b && (splitmix64(rng) & 1ULL))) {
                    best_b = nb; best_k = kk;
                }
            }
        }
        for (int i = 0; i < 5; ++i) { cdy[i] ^= gh->null_dy1[best_k][i]; cdx[i] ^= gh->null_dx2[best_k][i]; }
    }
    return false;
}

// Deep polishing down to <= 309 exact rows (= v5 <= 314): unlocks adim = 5..12 mega-subspaces
__device__ int polish_core_dev(
    const GoldenHead* gh, u64& rng, int pol_steps, u64 cdy[5], u64 cdx[5], u64 bdy[5], u64 bdx[5])
{
    int K = gh->K;
    int cur_rows = exact_lin_rows_dev(gh, cdy, cdx);
    int best_rows = cur_rows;
    for (int i = 0; i < 5; ++i) { bdy[i] = cdy[i]; bdx[i] = cdx[i]; }

    for (int pol = 0; pol < pol_steps && best_rows > 309; ++pol) {
        u64 rw = splitmix64(rng);
        int k1 = (int)(rw % (u64)K);
        int k2 = ((pol & 3) == 0) ? (int)((rw >> 16) % (u64)K) : -1;
        if (k1 == k2) k2 = -1;
        u64 tx[5], ty[5];
        for (int i = 0; i < 5; ++i) {
            tx[i] = cdx[i] ^ gh->null_dx2[k1][i] ^ (k2 >= 0 ? gh->null_dx2[k2][i] : 0ULL);
            ty[i] = cdy[i] ^ gh->null_dy1[k1][i] ^ (k2 >= 0 ? gh->null_dy1[k2][i] : 0ULL);
        }
        if (eval_anf64(tx, d_bad_anf) != 0ULL) continue;
        int nr = exact_lin_rows_dev(gh, ty, tx);
        if (nr < best_rows) {
            best_rows = nr;
            for (int i = 0; i < 5; ++i) { bdy[i] = ty[i]; bdx[i] = tx[i]; }
        }
        if (nr < cur_rows || (nr <= cur_rows + 2 && ((rw >> 32) & 3ULL) == 0ULL)) {
            cur_rows = nr;
            for (int i = 0; i < 5; ++i) { cdy[i] = ty[i]; cdx[i] = tx[i]; }
        }
    }
    return best_rows;
}

__device__ bool solve_trail_per_thread(
    const GoldenHead* __restrict__ gh, u64& rng, int pol_steps, int max_rows, u64 bdy[5], u64 bdx[5])
{
    u64 cdy[5], cdx[5];
    if (!walksat_core_dev(gh, rng, 2600, cdy, cdx)) return false;
    int best_rows = polish_core_dev(gh, rng, pol_steps, cdy, cdx, bdy, bdx);
    return best_rows <= max_rows;
}

// Race-free read-only seed snapshot builder executed on stream BEFORE harvest_heads_kernel (R03)
__global__ void snapshot_seed_a_kernel(const ConstTables* __restrict__ T, u64* __restrict__ d_seed_a, u32 snap_cnt) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 i = idx; i < snap_cnt; i += stride) {
        d_seed_a[i] = T->heads[i].a;
    }
}

// GPU-native Rich-Head Harvester (v7):
// - R03: Reads seed masks ONLY from immutable per-launch `d_seed_a[0..seed_snap_cnt-1]` snapshot;
//        writes new heads ONLY to disjoint `T->heads[claim_idx & 511]` (`stop_at_heads - start_cnt <= 256 < 512`),
//        guaranteeing zero read-write or write-write overlap within a launch.
// - F03: Deterministic cross-worker canonical head ownership `head_owner_worker == worker_id`.
// - Non-evicting 16-slot linear probing in d_dedup.
__global__ __launch_bounds__(128, 2)
void harvest_heads_kernel(
    ConstTables* T, GlobalStats* G, u64* d_dedup, u64 dedup_mask,
    const u64* __restrict__ d_seed_a, u32 seed_snap_cnt, u32* d_harvest_counter,
    u32 stop_at_heads, int hw_a, int harvest_max_rows,
    int worker_id, int num_workers, u64 seed_base,
    int max_ws_probes_per_warp, int max_par_attempts_per_warp)
{
    extern __shared__ HarvestWarpShared h_smem[];
    int warp_id = (int)(threadIdx.x >> 5);
    int lane    = (int)(threadIdx.x & 31u);
    int global_warp = (int)(blockIdx.x * (blockDim.x >> 5)) + warp_id;
    u64 rng = seed_base ^ ((u64)global_warp * 0x9e3779b97f4a7c15ULL) ^ ((u64)lane * 0xd1b54a32d192ed03ULL);
    splitmix64(rng);

    HarvestWarpShared* HS = &h_smem[warp_id];
    int ws_probes    = 0;
    int par_attempts = 0;
    int sub_tries    = (num_workers > 1) ? ((num_workers <= 16) ? num_workers : 16) : 1;

    int non8_min_as1 = 31, non8_max_as1 = 46, non8_min_K = 75;
    non8_head_bounds(hw_a, non8_min_as1, non8_max_as1, non8_min_K);

    while (ws_probes < max_ws_probes_per_warp && par_attempts < max_par_attempts_per_warp) {
        u32 cur_total = 0;
        if (lane == 0) cur_total = atomicAdd(d_harvest_counter, 0u);
        cur_total = __shfl_sync(0xFFFFFFFFu, cur_total, 0);
        if (cur_total >= stop_at_heads) break;

        u64 my_a = 0ULL, my_b0 = 0ULL, my_c0 = 0ULL;
        int my_min_K = 76;
        u32 fast_mask = 0u;

        for (int reg_iter = 0; reg_iter < 28 && fast_mask == 0u; ++reg_iter) {
            u64 mr = splitmix64(rng);
            u64 a = 0ULL;

            if (hw_a == 8 && (mr & 3ULL) < 2ULL && seed_snap_cnt > 0u) {
                u32 pick_slot = (u32)((mr >> 8) % (u64)seed_snap_cnt);
                u64 base_a = d_seed_a[pick_slot];
                if (__popcll(base_a) == 8 && (mr & 3ULL) == 0ULL) {
                    a = base_a;
                } else if (__popcll(base_a) == 8) {
                    int drop = (int)((mr >> 16) & 7ULL);
                    u64 tmp = base_a;
                    for (int q = 0; q < drop; ++q) tmp &= (tmp - 1ULL);
                    u64 a7 = base_a ^ (tmp & (~(tmp - 1ULL)));
                    int best_b = -1, best_sc = 999;
                    u64 r2 = splitmix64(rng);
                    for (int tr = 0; tr < 4; ++tr) {
                        int bit = (int)((r2 + (u64)tr * 17ULL) & 63ULL);
                        if ((a7 >> bit) & 1ULL) continue;
                        int sc = __popcll(sigma1(a7 | (1ULL << bit)) | sigma0(a7 | (1ULL << bit)));
                        if (sc < best_sc) { best_sc = sc; best_b = bit; }
                    }
                    if (best_b >= 0) a = a7 | (1ULL << best_b);
                    else {
                        while (__popcll(a7) < 8) a7 |= (1ULL << (splitmix64(rng) & 63ULL));
                        a = a7;
                    }
                } else {
                    while (__popcll(a) < hw_a) a |= (1ULL << (splitmix64(rng) & 63ULL));
                }
            } else {
                if ((hw_a >= 8) && (mr & 16ULL) != 0ULL) {
                    a = (1ULL << ((mr >> 20) & 63ULL));
                    while (__popcll(a) < hw_a) {
                        u64 r2 = splitmix64(rng);
                        int b1 = (int)(r2 & 63ULL), b2 = (int)((r2 >> 8) & 63ULL);
                        int s1 = ((a >> b1) & 1ULL) ? 999 : __popcll(sigma1(a | (1ULL << b1)));
                        int s2 = ((a >> b2) & 1ULL) ? 999 : __popcll(sigma1(a | (1ULL << b2)));
                        int pick = (s1 <= s2) ? b1 : b2;
                        if ((a >> pick) & 1ULL) pick = (int)((r2 >> 16) & 63ULL);
                        a |= (1ULL << pick);
                    }
                } else {
                    while (__popcll(a) < hw_a) a |= (1ULL << (splitmix64(rng) & 63ULL));
                }
            }

            u64 b0 = 0ULL, c0 = 0ULL;
            bool owned_found = false;
            for (int st = 0; st < sub_tries; ++st) {
                u64 sr = splitmix64(rng);
                if ((sr & 1ULL) == 0ULL) {
                    b0 = a & (splitmix64(rng) | splitmix64(rng));
                    c0 = a & splitmix64(rng) & ((sr & 2ULL) ? splitmix64(rng) : ~0ULL);
                } else {
                    b0 = ((sr & 2ULL) == 0ULL) ? (a & (splitmix64(rng) | splitmix64(rng))) : (a & splitmix64(rng));
                    c0 = a & splitmix64(rng);
                }
                if (b0 == 0ULL && c0 == 0ULL) c0 = a & (~(a - 1ULL));
                u64 hsig = compute_head_sig(a, b0, c0);
                if (head_owner_worker(hsig, num_workers) == (worker_id % num_workers)) {
                    owned_found = true;
                    break;
                }
            }

            bool pass = false;
            if (owned_found) {
                u64 dx0 = sigma0(b0), dx1w = sigma1(a), dx3w = sigma3(c0), dx4w = sigma4(a ^ b0);
                int as1 = __popcll(dx0 | dx1w | dx3w | dx4w);
                int min_as1 = (hw_a == 8) ? 32 : non8_min_as1;
                int max_as1 = (hw_a == 8) ? 36 : non8_max_as1;
                int req_K   = (hw_a == 8) ? ((as1 <= 34) ? 76 : ((as1 == 35) ? 77 : 83)) : non8_min_K;
                if (as1 >= min_as1 && as1 <= max_as1) {
                    u64 dxx[5] = {dx0, dx1w, 0ULL, dx3w, dx4w};
                    int D = 0, c4 = 0;
                    for (int j = 0; j < 64; ++j) {
                        int a1 = col5(dxx, j);
                        if (a1) {
                            int bc = T->out_basis_cnt[a1];
                            D += bc;
                            if (bc == 4) c4++;
                        }
                    }
                    bool c4_ok = (hw_a == 8) ? ((3 * as1 + c4) <= 120) : true;
                    int min_gap = (hw_a == 7) ? 18 : 21;
                    if (c4_ok && D >= req_K + min_gap && D < 224) {
                        pass = true;
                        my_a = a; my_b0 = b0; my_c0 = c0; my_min_K = req_K;
                    }
                }
            }
            fast_mask = __ballot_sync(0xFFFFFFFFu, pass);
        }
        if (fast_mask == 0u) {
            par_attempts += 8;
            continue;
        }

        while (fast_mask != 0u && ws_probes < max_ws_probes_per_warp && par_attempts < max_par_attempts_per_warp) {
            int src_lane = __ffs((int)fast_mask) - 1;
            fast_mask &= (fast_mask - 1u);
            par_attempts++;

            u64 a     = __shfl_sync(0xFFFFFFFFu, my_a, src_lane);
            u64 b0    = __shfl_sync(0xFFFFFFFFu, my_b0, src_lane);
            u64 c0    = __shfl_sync(0xFFFFFFFFu, my_c0, src_lane);
            int min_K = __shfl_sync(0xFFFFFFFFu, my_min_K, src_lane);

            for (int idx = lane; idx < 232 * 8; idx += 32) HS->par_mat[idx >> 3][idx & 7] = 0u;
            for (int idx = lane; idx < 224; idx += 32) HS->piv_row[idx] = -1;
            HS->cand.r1_w4_anf[lane] = 0ULL;
            __syncwarp();

            if (lane == 0) {
                HS->cand.a = a; HS->cand.b0 = b0; HS->cand.c0 = c0;
                HS->cand.hw_a = __popcll(a);
                HS->cand.dy0[0] = b0; HS->cand.dy0[1] = a; HS->cand.dy0[2] = 0ULL;
                HS->cand.dy0[3] = c0; HS->cand.dy0[4] = a ^ b0;
                HS->cand.dx1[0] = sigma0(b0); HS->cand.dx1[1] = sigma1(a); HS->cand.dx1[2] = 0ULL;
                HS->cand.dx1[3] = sigma3(c0); HS->cand.dx1[4] = sigma4(a ^ b0);
                HS->cand.as1 = __popcll(HS->cand.dx1[0] | HS->cand.dx1[1] | HS->cand.dx1[3] | HS->cand.dx1[4]);

                int D = 0;
                u64 dy1_base[5] = {0,0,0,0,0}, dx2_base[5];
                for (int j = 0; j < 64; ++j) {
                    int a1 = col5(HS->cand.dx1, j);
                    if (!a1) continue;
                    set_col5(dy1_base, j, T->out_base[a1]);
                    int bcnt = T->out_basis_cnt[a1];
                    for (int k = 0; k < bcnt && D < 224; ++k) {
                        HS->bv_col[D] = (u8)j;
                        HS->bv_val[D] = T->out_basis[a1][k];
                        D++;
                    }
                }
                sigma_all(dy1_base, dx2_base);
                for (int i = 0; i < 5; ++i) { HS->cand.p_dy1[i] = dy1_base[i]; HS->cand.p_dx2[i] = dx2_base[i]; }

                int m_par = 0;
                for (int c = 0; c < 64; ++c) {
                    int b2 = T->dy2_col[c], ba2 = col5(dx2_base, c);
                    int pcnt = T->in_par_cnt[b2];
                    for (int p = 0; p < pcnt && m_par < 232; ++p) {
                        HS->par_mat[m_par][7] = (u32)(T->in_par_rhs[b2][p] ^ (__popc((u32)(T->in_par_mask[b2][p] & ba2)) & 1));
                        m_par++;
                    }
                }
                HS->D = D;
                HS->m_par = m_par;
            }
            __syncwarp();

            int D = HS->D, m_par = HS->m_par;
            for (int w_blk = 0; w_blk < D; w_blk += 32) {
                int v = w_blk + lane;
                u64 vy[5] = {0,0,0,0,0}, vx[5] = {0,0,0,0,0};
                if (v < D) {
                    set_col5(vy, HS->bv_col[v], HS->bv_val[v]);
                    sigma_all(vy, vx);
                }
                int row = 0;
                for (int c = 0; c < 64; ++c) {
                    int b2 = T->dy2_col[c];
                    int va2 = (v < D) ? col5(vx, c) : 0;
                    int pcnt = T->in_par_cnt[b2];
                    for (int p = 0; p < pcnt && row < m_par; ++p) {
                        bool bit = (v < D) && ((__popc((u32)(T->in_par_mask[b2][p] & va2)) & 1) != 0);
                        u32 wbits = __ballot_sync(0xFFFFFFFFu, bit);
                        if (lane == 0) HS->par_mat[row][w_blk >> 5] = wbits;
                        row++;
                    }
                }
            }
            __syncwarp();

            int rank_par = 0;
            for (int col = 0; col < D && rank_par < m_par; ++col) {
                int w_idx = col >> 5;
                u32 b_msk = 1u << (col & 31);
                int piv = -1;
                for (int r = rank_par + lane; r < m_par; r += 32)
                    if (HS->par_mat[r][w_idx] & b_msk) { piv = r; break; }
                u32 has = __ballot_sync(0xFFFFFFFFu, piv != -1);
                if (!has) continue;
                piv = __shfl_sync(0xFFFFFFFFu, piv, __ffs((int)has) - 1);
                if (lane < 8 && piv != rank_par) {
                    u32 tmp = HS->par_mat[rank_par][lane];
                    HS->par_mat[rank_par][lane] = HS->par_mat[piv][lane];
                    HS->par_mat[piv][lane] = tmp;
                }
                if (lane == 0) { HS->piv_col[rank_par] = (s16)col; HS->piv_row[col] = (s16)rank_par; }
                __syncwarp();

                u32 prow[8];
                for (int w = 0; w < 8; ++w) prow[w] = HS->par_mat[rank_par][w];
                for (int r = lane; r < m_par; r += 32)
                    if (r != rank_par && (HS->par_mat[r][w_idx] & b_msk))
                        for (int w = 0; w < 8; ++w) HS->par_mat[r][w] ^= prow[w];
                rank_par++;
                __syncwarp();
            }

            bool bad_rhs = false;
            for (int r = rank_par + lane; r < m_par; r += 32)
                if (HS->par_mat[r][7] & 1u) bad_rhs = true;
            if (__ballot_sync(0xFFFFFFFFu, bad_rhs) != 0u || (D - rank_par) < min_K) continue;

            // Non-evicting 16-slot head deduplication in d_dedup (bit 63 == 1) (F03)
            int head_skip = 0;
            if (lane == 0) {
                u64 hsig = compute_head_sig(a, b0, c0);
                DedupOutcome dout = dedup_probe_insert_16(d_dedup, dedup_mask, hsig);
                if (dout == DEDUP_EXISTING_DUP) {
                    head_skip = 1;
                } else if (dout == DEDUP_SATURATED_SKIP) {
                    atomicAdd(&G->head_dedup_saturated, 1ULL);
                    head_skip = 1;
                }
            }
            if (__shfl_sync(0xFFFFFFFFu, head_skip, 0)) continue;

            int K = 0;
            if (lane == 0) {
                for (int r = 0; r < rank_par; ++r) if (HS->par_mat[r][7] & 1u) {
                    int v = HS->piv_col[r];
                    u64 vy[5] = {0,0,0,0,0}, vx[5];
                    set_col5(vy, HS->bv_col[v], HS->bv_val[v]);
                    sigma_all(vy, vx);
                    for (int i = 0; i < 5; ++i) { HS->cand.p_dy1[i] ^= vy[i]; HS->cand.p_dx2[i] ^= vx[i]; }
                }
                for (int col = 0; col < D && K < 112; ++col)
                    if (HS->piv_row[col] == -1) HS->free_cols[K++] = (s16)col;
                HS->cand.K = K;

                for (int j = 0; j < 64; ++j) {
                    int a1 = col5(HS->cand.dx1, j);
                    if (!a1) continue;
                    u8 fw4[32];
                    for (int b1 = 0; b1 < 32; ++b1) fw4[b1] = (T->ddt_weight[a1][b1] == 4) ? 1u : 0u;
                    for (int bit = 0; bit < 5; ++bit)
                        for (int s = 0; s < 32; ++s)
                            if ((s >> bit) & 1) fw4[s] ^= fw4[s ^ (1 << bit)];
                    for (int s = 0; s < 32; ++s) if (fw4[s]) HS->cand.r1_w4_anf[s] |= (1ULL << j);
                }
            }
            K = __shfl_sync(0xFFFFFFFFu, K, 0);
            __syncwarp();
            if (K < min_K) continue;

            for (int k = lane; k < K; k += 32) {
                int col = HS->free_cols[k];
                u64 ny[5] = {0,0,0,0,0};
                set_col5(ny, HS->bv_col[col], HS->bv_val[col]);
                for (int r = 0; r < rank_par; ++r)
                    if (HS->par_mat[r][col >> 5] & (1u << (col & 31))) {
                        int pv = HS->piv_col[r];
                        int pval = HS->bv_val[pv], pcol = HS->bv_col[pv];
                        for (int i = 0; i < 5; ++i) ny[i] ^= (u64)((pval >> (4 - i)) & 1) << pcol;
                    }
                sigma_all(ny, HS->cand.null_dx2[k]);
                for (int i = 0; i < 5; ++i) HS->cand.null_dy1[k][i] = ny[i];
            }
            __syncwarp();

            ws_probes++;
            u64 cdy[5], cdx[5];
            bool ws_ok = walksat_core_dev(&HS->cand, rng, 2400, cdy, cdx);
            u32 ws_mask = __ballot_sync(0xFFFFFFFFu, ws_ok);
            int ws_cnt = __popc(ws_mask);
            int req_ws = (HS->cand.as1 <= 34) ? 1 : 2;
            if (ws_cnt < req_ws) continue;

            int pick = lane % ws_cnt;
            u32 tmp_m = ws_mask;
            for (int q = 0; q < pick; ++q) tmp_m &= (tmp_m - 1u);
            int wsrc = __ffs((int)tmp_m) - 1;
            for (int i = 0; i < 5; ++i) {
                cdy[i] = __shfl_sync(0xFFFFFFFFu, cdy[i], wsrc);
                cdx[i] = __shfl_sync(0xFFFFFFFFu, cdx[i], wsrc);
            }

            int cur_rows = exact_lin_rows_dev(&HS->cand, cdy, cdx);
            bool hit_rich = (cur_rows <= harvest_max_rows);
            u32 pol_mask = __ballot_sync(0xFFFFFFFFu, hit_rich);
            for (int pol = 0; pol < 4800 && pol_mask == 0u; ++pol) {
                u64 rw = splitmix64(rng);
                int k1 = (int)(rw % (u64)K);
                int k2 = ((pol & 3) == 0) ? (int)((rw >> 16) % (u64)K) : -1;
                if (k1 == k2) k2 = -1;
                u64 tx[5], ty[5];
                for (int i = 0; i < 5; ++i) {
                    tx[i] = cdx[i] ^ HS->cand.null_dx2[k1][i] ^ (k2 >= 0 ? HS->cand.null_dx2[k2][i] : 0ULL);
                    ty[i] = cdy[i] ^ HS->cand.null_dy1[k1][i] ^ (k2 >= 0 ? HS->cand.null_dy1[k2][i] : 0ULL);
                }
                if (eval_anf64(tx, d_bad_anf) == 0ULL) {
                    int nr = exact_lin_rows_dev(&HS->cand, ty, tx);
                    if (nr <= harvest_max_rows) hit_rich = true;
                    if (nr < cur_rows || (nr <= cur_rows + 2 && ((rw >> 32) & 3ULL) == 0ULL)) {
                        cur_rows = nr;
                        for (int i = 0; i < 5; ++i) { cdy[i] = ty[i]; cdx[i] = tx[i]; }
                    }
                }
                if ((pol & 15) == 15) {
                    pol_mask = __ballot_sync(0xFFFFFFFFu, hit_rich);
                }
            }
            if (pol_mask == 0u) pol_mask = __ballot_sync(0xFFFFFFFFu, hit_rich);
            if (pol_mask == 0u) continue;

            u32 claim_idx = 0xFFFFFFFFu;
            if (lane == 0) {
                u32 prev = atomicAdd(d_harvest_counter, 1u);
                if (prev < stop_at_heads) claim_idx = prev;
            }
            claim_idx = __shfl_sync(0xFFFFFFFFu, claim_idx, 0);
            if (claim_idx != 0xFFFFFFFFu) {
                u32 slot = claim_idx & (NUM_GOLDEN_HEADS - 1u);
                u64* dst = (u64*)&T->heads[slot];
                const u64* src = (const u64*)&HS->cand;
                size_t n_u64 = sizeof(GoldenHead) / sizeof(u64);
                for (size_t i = (size_t)lane; i < n_u64; i += 32u) dst[i] = src[i];
                __threadfence();
            }
            __syncwarp();

            if (claim_idx != 0xFFFFFFFFu && claim_idx + 1u >= stop_at_heads) break;
        }
    }
}

__device__ void expand_trail_warp(
    int lane, WarpShared* S, const ConstTables* __restrict__ T,
    const GoldenHead* __restrict__ gh, GlobalStats* G, u64* d_dedup, u64 dedup_mask, int branch)
{
    int skip_now = 0;
    if (lane == 0) {
        int total_w2 = 0;
        for (int j = 0; j < 64; ++j) {
            int a1 = col5(gh->dx1, j);
            if (a1 && T->ddt_weight[a1][col5(S->saved_dy1, j)] == 2) total_w2++;
        }
        int rem_w2 = (total_w2 > 5) ? (total_w2 - 5) : 0;
        if (rem_w2 == 0 && branch > 0) {
            skip_now = 1;
        } else {
            u32 canon_outer = (rem_w2 > 0) ? (S->saved_outer_w2 & ((rem_w2 >= 32) ? 0xFFFFFFFFu : ((1u << rem_w2) - 1u))) : 0u;
            S->saved_outer_w2 = canon_outer;

            // R01: Saturated uninserted candidates are skipped and counted in dedup_probe_saturated, NEVER as unique
            u64 h = compute_subspace_hash(gh->a, gh->b0, gh->c0, S->saved_dy1, canon_outer);
            DedupOutcome dout = dedup_probe_insert_16(d_dedup, dedup_mask, h);
            if (dout == DEDUP_EXISTING_DUP) {
                atomicAdd(&G->dup_trails_skipped, 1ULL);
                skip_now = 1;
            } else if (dout == DEDUP_SATURATED_SKIP) {
                atomicAdd(&G->dedup_probe_saturated, 1ULL);
                skip_now = 1;
            } else {
                atomicAdd(&G->unique_subspaces_probed, 1ULL);
            }
        }
    }
    skip_now = __shfl_sync(0xFFFFFFFFu, skip_now, 0);
    __syncwarp();
    if (skip_now) return;

    for (int idx = lane; idx < 344 * 13; idx += 32) S->mat[idx / 13][idx % 13] = 0;
    for (int idx = lane; idx < 320; idx += 32) S->piv_row[idx] = -1;
    __syncwarp();

    int m_fixed = 0, num_w2 = 0;
    if (lane == 0) {
        int canon_col = -1;
        for (int i = 0; i < 5 && canon_col < 0; ++i)
            if (S->saved_dy1[i]) canon_col = 64 * i + (__ffsll((long long)S->saved_dy1[i]) - 1);
        if (canon_col >= 0) {
            flip_mat_bit320(S->mat, m_fixed, canon_col);
            m_fixed++;
        }

        const int rots[5][3] = {{0,19,28},{0,61,39},{0,1,6},{0,10,17},{0,7,41}};
        int rem_idx = 0;
        u32 outer_mask = S->saved_outer_w2;

        for (int j = 0; j < 64; ++j) {
            int a1 = col5(gh->dx1, j), b1 = col5(S->saved_dy1, j);
            if (!a1) continue;
            int w = T->ddt_weight[a1][b1], cnt = T->r1_eq_cnt[a1][b1];
            if (w == 2) {
                int m0 = T->r1_mask[a1][b1][0];
                S->mat[m_fixed][12] = T->r1_rhs0[a1][b1][0];
                for (int i = 0; i < 5; ++i) if ((m0 >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                m_fixed++;
                if (num_w2 < 5) {
                    S->w2_cols[num_w2++] = (u8)j;
                } else {
                    bool alt = ((outer_mask >> rem_idx) & 1u) != 0u;
                    rem_idx++;
                    for (int sub = 0; sub < 2 && m_fixed < 332; ++sub) {
                        int mask = alt ? T->r1_mask_alt[a1][b1][sub] : T->r1_mask[a1][b1][1 + sub];
                        int rhs  = alt ? T->r1_rhs_alt[a1][b1][sub]  : T->r1_rhs0[a1][b1][1 + sub];
                        S->mat[m_fixed][12] = (u32)rhs;
                        for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                        m_fixed++;
                    }
                }
            } else {
                for (int e = 0; e < cnt && m_fixed < 332; ++e) {
                    int mask = T->r1_mask[a1][b1][e];
                    S->mat[m_fixed][12] = T->r1_rhs0[a1][b1][e];
                    for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                    m_fixed++;
                }
            }
        }
        for (int j = 0; j < 64; ++j) {
            int a2 = col5(S->saved_dx2, j), b2 = T->dy2_col[j];
            if (!a2) continue;
            int x0 = T->r2_x0[a2][b2], cnt = T->r2_eq_cnt[a2][b2];
            for (int e = 0; e < cnt && m_fixed < 332; ++e) {
                int mask = T->r2_mask[a2][b2][e];
                S->mat[m_fixed][12] = (u32)(__popc((u32)(mask & x0)) & 1);
                if ((mask >> 2) & 1) S->mat[m_fixed][10 + (j >> 5)] |= (1u << (j & 31));
                for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1)
                    for (int t = 0; t < 3; ++t) flip_mat_bit320(S->mat, m_fixed, 64 * i + ((j + rots[i][t]) & 63));
                m_fixed++;
            }
        }
    }
    m_fixed = __shfl_sync(0xFFFFFFFFu, m_fixed, 0);
    num_w2  = __shfl_sync(0xFFFFFFFFu, num_w2, 0);
    __syncwarp();
    int n_extra_rows = 2 * num_w2;
    if (m_fixed + n_extra_rows > 342) return;

    int base_rank = 0;
    for (int col = 0; col < 320 && base_rank < m_fixed; ++col) {
        int w_idx = col >> 5;
        u32 b_msk = 1u << (col & 31);
        int piv = -1;
        for (int r = base_rank + lane; r < m_fixed; r += 32)
            if (S->mat[r][w_idx] & b_msk) { piv = r; break; }
        u32 has = __ballot_sync(0xFFFFFFFFu, piv != -1);
        if (!has) continue;
        piv = __shfl_sync(0xFFFFFFFFu, piv, __ffs((int)has) - 1);
        if (lane < 13 && piv != base_rank) {
            u32 tmp = S->mat[base_rank][lane];
            S->mat[base_rank][lane] = S->mat[piv][lane];
            S->mat[piv][lane] = tmp;
        }
        if (lane == 0) { S->piv_col[base_rank] = (s16)col; S->piv_row[col] = (s16)base_rank; }
        __syncwarp();

        u32 prow[13];
        for (int w = 0; w < 13; ++w) prow[w] = S->mat[base_rank][w];
        for (int r = lane; r < m_fixed; r += 32)
            if (r != base_rank && (S->mat[r][w_idx] & b_msk))
                for (int w = 0; w < 13; ++w) S->mat[r][w] ^= prow[w];
        base_rank++;
        __syncwarp();
    }

    int total_cosets = 1 << num_w2;
    int hw_a = gh->hw_a;
    u64 local_pairs = 0, local_r0_ge6 = 0, local_r0_8 = 0, local_r3_tr = 0, local_r3_hit = 0;

    for (int coset = 0; coset < total_cosets; ++coset) {
        if (lane == 0) {
            for (int idx = 0; idx < num_w2; ++idx) {
                int j = S->w2_cols[idx], a1 = col5(gh->dx1, j), b1 = col5(S->saved_dy1, j);
                bool alt = ((coset >> idx) & 1) != 0;
                for (int sub = 0; sub < 2; ++sub) {
                    int r = m_fixed + 2 * idx + sub;
                    for (int w = 0; w < 13; ++w) S->mat[r][w] = 0;
                    int mask = alt ? T->r1_mask_alt[a1][b1][sub] : T->r1_mask[a1][b1][1 + sub];
                    int rhs  = alt ? T->r1_rhs_alt[a1][b1][sub]  : T->r1_rhs0[a1][b1][1 + sub];
                    S->mat[r][12] = (u32)rhs;
                    for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) {
                        int bit = 64 * i + j;
                        S->mat[r][bit >> 5] ^= (1u << (bit & 31));
                    }
                }
            }
        }
        __syncwarp();

        for (int idx = 0; idx < n_extra_rows; ++idx) {
            int r = m_fixed + idx;
            for (int pr = 0; pr < base_rank; ++pr) {
                int pc = S->piv_col[pr];
                u32 has_pc = S->mat[r][pc >> 5] & (1u << (pc & 31));
                __syncwarp();
                if (has_pc && lane < 13) S->mat[r][lane] ^= S->mat[pr][lane];
                __syncwarp();
            }
        }

        s16 extra_piv_cols[12];
        int num_extra = 0;
        for (int idx = 0; idx < n_extra_rows; ++idx) {
            int r = m_fixed + idx, pcol = -1;
            if (lane < 10) {
                u32 wval = S->mat[r][lane];
                if (wval) pcol = (lane << 5) + (__ffs((int)wval) - 1);
            }
            u32 has = __ballot_sync(0xFFFFFFFFu, pcol != -1);
            if (!has) continue;
            pcol = __shfl_sync(0xFFFFFFFFu, pcol, __ffs((int)has) - 1);
            int target_r = m_fixed + num_extra;
            if (r != target_r && lane < 13) {
                u32 tmp = S->mat[target_r][lane];
                S->mat[target_r][lane] = S->mat[r][lane];
                S->mat[r][lane] = tmp;
            }
            if (lane == 0) S->piv_row[pcol] = (s16)target_r;
            extra_piv_cols[num_extra] = (s16)pcol;
            __syncwarp();

            int w_idx = pcol >> 5;
            u32 b_msk = 1u << (pcol & 31);
            u32 prow = (lane < 13) ? S->mat[target_r][lane] : 0u;
            for (int rr = m_fixed; rr < m_fixed + n_extra_rows; ++rr) {
                u32 has_b = S->mat[rr][w_idx] & b_msk;
                __syncwarp();
                if (rr != target_r && has_b && lane < 13) S->mat[rr][lane] ^= prow;
                __syncwarp();
            }
            num_extra++;
        }

        int adim = 320 - (base_rank + num_extra);
        if (adim < 0 || adim > 15) {
            if (lane == 0) for (int e = 0; e < num_extra; ++e) S->piv_row[extra_piv_cols[e]] = -1;
            __syncwarp();
            continue;
        }

        u64 valid_rot_mask = 0;
        for (int half = 0; half < 2; ++half) {
            int rot = half * 32 + lane;
            u64 rc_eff = rotl64(0x69ULL, rot);
            bool ok = true;
            for (int r = base_rank; r < m_fixed && ok; ++r) {
                u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                if ((S->mat[r][12] & 1u) ^ (u32)(__popcll(rcm & rc_eff) & 1)) ok = false;
            }
            for (int r = m_fixed + num_extra; r < m_fixed + n_extra_rows && ok; ++r) {
                u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                if ((S->mat[r][12] & 1u) ^ (u32)(__popcll(rcm & rc_eff) & 1)) ok = false;
            }
            u32 bm = __ballot_sync(0xFFFFFFFFu, ok);
            if (half == 0) valid_rot_mask |= (u64)bm;
            else           valid_rot_mask |= ((u64)bm << 32);
        }

        if (valid_rot_mask != 0ULL) {
            int free_c[16], fc_cnt = 0;
            for (int col = 0; col < 320 && fc_cnt < adim; ++col)
                if (S->piv_row[col] == -1) free_c[fc_cnt++] = col;

            if (lane < fc_cnt) {
                u32 v32[10] = {0,0,0,0,0,0,0,0,0,0};
                int fcol = free_c[lane];
                v32[fcol >> 5] |= (1u << (fcol & 31));
                for (int e = num_extra - 1; e >= 0; --e) {
                    int r = m_fixed + e, pc = extra_piv_cols[e];
                    u32 acc = 0;
                    for (int w = 0; w < 10; ++w) acc ^= (S->mat[r][w] & v32[w]);
                    if (__popc(acc) & 1) v32[pc >> 5] |= (1u << (pc & 31));
                }
                for (int r = 0; r < base_rank; ++r) {
                    int pc = S->piv_col[r];
                    u32 acc = 0;
                    for (int w = 0; w < 10; ++w) acc ^= (S->mat[r][w] & v32[w]);
                    if (__popc(acc) & 1) v32[pc >> 5] |= (1u << (pc & 31));
                }
                for (int i = 0; i < 5; ++i)
                    S->basis[lane][i] = (u64)v32[2 * i] | ((u64)v32[2 * i + 1] << 32);
            }
            __syncwarp();

            int pts = 1 << fc_cnt;
            u64 vrm = valid_rot_mask;
            while (vrm) {
                int rot = __ffsll((long long)vrm) - 1;
                vrm &= (vrm - 1ULL);
                u64 rc_eff = rotl64(0x69ULL, rot);

                if (lane == 0) {
                    u32 v32[10] = {0,0,0,0,0,0,0,0,0,0};
                    for (int e = num_extra - 1; e >= 0; --e) {
                        int r = m_fixed + e, pc = extra_piv_cols[e];
                        u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                        int bit = (int)((S->mat[r][12] & 1u) ^ (u32)(__popcll(rcm & rc_eff) & 1));
                        u32 acc = 0;
                        for (int w = 0; w < 10; ++w) acc ^= (S->mat[r][w] & v32[w]);
                        if (bit ^ (__popc(acc) & 1)) v32[pc >> 5] |= (1u << (pc & 31));
                    }
                    for (int r = 0; r < base_rank; ++r) {
                        int pc = S->piv_col[r];
                        u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                        int bit = (int)((S->mat[r][12] & 1u) ^ (u32)(__popcll(rcm & rc_eff) & 1));
                        u32 acc = 0;
                        for (int w = 0; w < 10; ++w) acc ^= (S->mat[r][w] & v32[w]);
                        if (bit ^ (__popc(acc) & 1)) v32[pc >> 5] |= (1u << (pc & 31));
                    }
                    for (int i = 0; i < 5; ++i)
                        S->y1_part[i] = (u64)v32[2 * i] | ((u64)v32[2 * i + 1] << 32);
                }
                __syncwarp();

                u64 dy0_rot[5], dy1_rot[5], dy3_rot[5], ypart_rot[5], bas_rot[16][5];
                for (int i = 0; i < 5; ++i) {
                    dy0_rot[i]   = rotr64(gh->dy0[i], rot);
                    dy1_rot[i]   = rotr64(S->saved_dy1[i], rot);
                    dy3_rot[i]   = rotr64(T->dy3[i], rot);
                    ypart_rot[i] = rotr64(S->y1_part[i], rot);
                    for (int b = 0; b < fc_cnt; ++b) bas_rot[b][i] = rotr64(S->basis[b][i], rot);
                }

                // Unbiased hash-randomized 1/64 diagnostic R3 subsampling across all adim sizes (F04)
                u32 r3_pick = (u32)(stateless_mix64(
                    gh->a ^ S->saved_dy1[0] ^ ((u64)coset * 0x9e3779b97f4a7c15ULL) ^ (u64)rot) & 63ULL);

                for (int p = lane; p < pts; p += 32) {
                    local_pairs++;
                    u64 yA[5], yB[5];
                    for (int i = 0; i < 5; ++i) yA[i] = ypart_rot[i];
                    for (int bit = 0; bit < fc_cnt; ++bit)
                        if ((p >> bit) & 1)
                            for (int i = 0; i < 5; ++i) yA[i] ^= bas_rot[bit][i];
                    for (int i = 0; i < 5; ++i) yB[i] = yA[i] ^ dy1_rot[i];

                    u64 x1A[5] = {yA[0], yA[1], yA[2], yA[3], yA[4]};
                    inv_sbox_fast(x1A);
                    x1A[2] ^= 0x78ULL;
                    u64 uA[5], uB[5];
                    inv_sigma_all_reg(x1A, uA);
                    for (int i = 0; i < 5; ++i) uB[i] = uA[i] ^ dy0_rot[i];

                    u64 dcap_in_cols = inv_sbox_cap_diff_cols(uA, uB);
                    int bad_r0_cols = __popcll(dcap_in_cols);
                    int r0_ok_cols  = hw_a - bad_r0_cols;

                    if (((u32)p & 63u) == r3_pick) {
                        local_r3_tr++;
                        u64 x2A[5], x2B[5], x3A[5], x3B[5];
                        sigma_all(yA, x2A); sigma_all(yB, x2B);
                        x2A[2] ^= 0x69ULL; x2B[2] ^= 0x69ULL;
                        sbox_bitsliced(x2A); sbox_bitsliced(x2B);
                        sigma_all(x2A, x3A); sigma_all(x2B, x3B);
                        x3A[2] ^= 0x5aULL; x3B[2] ^= 0x5aULL;
                        sbox_bitsliced(x3A); sbox_bitsliced(x3B);
                        if (((x3A[0]^x3B[0]) == dy3_rot[0]) && ((x3A[1]^x3B[1]) == dy3_rot[1]) &&
                            ((x3A[2]^x3B[2]) == dy3_rot[2]) && ((x3A[3]^x3B[3]) == dy3_rot[3]) &&
                            ((x3A[4]^x3B[4]) == dy3_rot[4])) local_r3_hit++;
                    }

                    if (r0_ok_cols < hw_a - 3) continue;
                    if (r0_ok_cols >= hw_a - 2) local_r0_ge6++;
                    if (bad_r0_cols == 0) local_r0_8++;

                    u64 x2A[5], x2B[5], x3A[5], x3B[5], x4A[5], x4B[5];
                    sigma_all(yA, x2A); sigma_all(yB, x2B);
                    x2A[2] ^= 0x69ULL; x2B[2] ^= 0x69ULL;
                    sbox_bitsliced(x2A); sbox_bitsliced(x2B);
                    sigma_all(x2A, x3A); sigma_all(x2B, x3B);
                    x3A[2] ^= 0x5aULL; x3B[2] ^= 0x5aULL;
                    sbox_bitsliced(x3A); sbox_bitsliced(x3B);

                    bool r3_exact = ((x3A[0]^x3B[0]) == dy3_rot[0]) && ((x3A[1]^x3B[1]) == dy3_rot[1]) &&
                                    ((x3A[2]^x3B[2]) == dy3_rot[2]) && ((x3A[3]^x3B[3]) == dy3_rot[3]) &&
                                    ((x3A[4]^x3B[4]) == dy3_rot[4]);

                    sigma_all(x3A, x4A); sigma_all(x3B, x4B);
                    x4A[2] ^= 0x4bULL; x4B[2] ^= 0x4bULL;
                    sbox_bitsliced(x4A); sbox_bitsliced(x4B);

                    // Exact post-p5 capacity XOR AFTER final linear layer Sigma (F02)!
                    u64 dp1 = sigma1(x4A[1] ^ x4B[1]);
                    u64 dp2 = sigma2(x4A[2] ^ x4B[2]);
                    u64 dp3 = sigma3(x4A[3] ^ x4B[3]);
                    u64 dp4 = sigma4(x4A[4] ^ x4B[4]);
                    int post_cap_zero_bits = 256 - (__popcll(dp1) + __popcll(dp2) + __popcll(dp3) + __popcll(dp4));
                    bool post_cap_all_zero = ((dp1 | dp2 | dp3 | dp4) == 0ULL);

                    u64 dy1_nz = dy1_rot[0] | dy1_rot[1] | dy1_rot[2] | dy1_rot[3] | dy1_rot[4];
                    if (dy1_nz != 0ULL && bad_r0_cols == 0) {
                        if (r3_exact) atomicAdd(&G->r0_r3_trail_hits, 1ULL);
                        if (post_cap_zero_bits >= 240) atomicAdd(&G->strict_cap_240b, 1ULL);
                        if (post_cap_zero_bits >= 248) atomicAdd(&G->strict_cap_248b, 1ULL);
                        if (post_cap_zero_bits >= 252) atomicAdd(&G->strict_cap_252b, 1ULL);

                        if (post_cap_all_zero) {
                            atomicAdd(&G->tier5_full_256b_sfs, 1ULL);
                            if (atomicAdd(&G->has_strict_winner, 1u) == 0u) {
                                for (int i = 0; i < 5; ++i) { G->strict_winner.y1A[i] = yA[i]; G->strict_winner.dy1[i] = dy1_rot[i]; }
                                G->strict_winner.rot = rot;
                                G->strict_winner.cap_coll_bits = 256u;
                                G->strict_winner.tier = 5u;
                            }
                        }

                        u32 tier_tag = post_cap_all_zero ? 5u
                                     : (post_cap_zero_bits >= 252 ? 4u
                                     : (post_cap_zero_bits >= 248 ? 3u
                                     : (post_cap_zero_bits >= 240 ? 2u
                                     : (r3_exact ? 1u : 0u))));

                        bool allow_rec = false;
                        if (tier_tag >= 4u) allow_rec = true;
                        else if (tier_tag == 3u && atomicAdd(&G->tier3_example_count, 1u) < 16u) allow_rec = true;
                        else if (tier_tag == 2u && atomicAdd(&G->tier2_example_count, 1u) < 6u)  allow_rec = true;
                        else if (tier_tag == 1u && atomicAdd(&G->tier1_example_count, 1u) < 2u)  allow_rec = true;

                        if (allow_rec) {
                            u32 slot = atomicAdd(&G->example_count, 1u);
                            if (slot < (u32)MAX_LOG_EXAMPLES) {
                                for (int i = 0; i < 5; ++i) { G->examples[slot].y1A[i] = yA[i]; G->examples[slot].dy1[i] = dy1_rot[i]; }
                                G->examples[slot].rot = rot;
                                G->examples[slot].cap_coll_bits = (u32)post_cap_zero_bits;
                                G->examples[slot].tier = tier_tag;
                            }
                        }
                    }

                    if (dy1_nz != 0ULL && r0_ok_cols >= hw_a - 2 && post_cap_zero_bits >= 248) {
                        atomicAdd(&G->near_cap_both_248b, 1ULL);
                    }
                    if (dy1_nz != 0ULL && post_cap_all_zero && bad_r0_cols > 0) {
                        atomicAdd(&G->full_digest_near_sfs_5, 1ULL);
                        if (r0_ok_cols >= hw_a - 2) atomicAdd(&G->full_digest_near_sfs_6, 1ULL);
                        if (atomicAdd(&G->near_example_count, 1u) < 2u) {
                            u32 slot = atomicAdd(&G->example_count, 1u);
                            if (slot < (u32)MAX_LOG_EXAMPLES) {
                                u64 y0A[5] = {uA[0], uA[1], uA[2], uA[3], uA[4]};
                                u64 y0B[5] = {uB[0], uB[1], uB[2], uB[3], uB[4]};
                                inv_sbox_fast(y0A); inv_sbox_fast(y0B);
                                for (int i = 0; i < 5; ++i) { G->examples[slot].y1A[i] = yA[i]; G->examples[slot].dy1[i] = dy1_rot[i]; }
                                G->examples[slot].rot = rot;
                                G->examples[slot].cap_coll_bits = (u32)(256 - (__popcll(y0A[1]^y0B[1]) + __popcll(y0A[2]^y0B[2]) +
                                                                               __popcll(y0A[3]^y0B[3]) + __popcll(y0A[4]^y0B[4])));
                                G->examples[slot].tier = 100u + (u32)r0_ok_cols;
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
        if (lane == 0) for (int e = 0; e < num_extra; ++e) S->piv_row[extra_piv_cols[e]] = -1;
        __syncwarp();
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_pairs  += __shfl_xor_sync(0xFFFFFFFFu, local_pairs, offset);
        local_r0_ge6 += __shfl_xor_sync(0xFFFFFFFFu, local_r0_ge6, offset);
        local_r0_8   += __shfl_xor_sync(0xFFFFFFFFu, local_r0_8, offset);
        local_r3_tr  += __shfl_xor_sync(0xFFFFFFFFu, local_r3_tr, offset);
        local_r3_hit += __shfl_xor_sync(0xFFFFFFFFu, local_r3_hit, offset);
    }
    if (lane == 0 && local_pairs > 0) {
        atomicAdd(&G->base_trails_solved, 1ULL);
        atomicAdd(&G->total_evaluated_pairs, local_pairs);
        if (local_r0_ge6) atomicAdd(&G->r0_pass_ge6, local_r0_ge6);
        if (local_r0_8)   atomicAdd(&G->r0_cap_zero, local_r0_8);
        if (local_r3_tr)  atomicAdd(&G->r3_subsample_trials, local_r3_tr);
        if (local_r3_hit) atomicAdd(&G->r3_subsample_hits, local_r3_hit);
    }
    __syncwarp();
}

__global__ __launch_bounds__(128, 2)
void sfs_bench_kernel(
    const ConstTables* __restrict__ T, GlobalStats* G, u64* d_dedup, u64 dedup_mask,
    u64 seed_base, u32 batch_idx, u32 active_start, u32 active_count,
    int rounds_per_warp, int pol_steps, int max_rows)
{
    extern __shared__ WarpShared smem_warps[];
    int warp_id = (int)(threadIdx.x >> 5);
    int lane    = (int)(threadIdx.x & 31u);
    int global_warp = (int)(blockIdx.x * (blockDim.x >> 5)) + warp_id;
    u64 rng = seed_base ^ ((u64)global_warp * 0x9e3779b97f4a7c15ULL) ^ ((u64)lane * 0xd1b54a32d192ed03ULL);
    splitmix64(rng);

    WarpShared* S = &smem_warps[warp_id];
    u32 safe_cnt = (active_count > 0u) ? active_count : 1u;

    for (int rnd = 0; rnd < rounds_per_warp; ++rnd) {
        u32 rel = ((u32)global_warp * 3u + batch_idx * 53u + (u32)rnd * 97u) % safe_cnt;
        int head_idx = (int)((active_start + rel) & (NUM_GOLDEN_HEADS - 1u));
        const GoldenHead* gh = &T->heads[head_idx];

        u64 my_bdy[5], my_bdx[5];
        bool ok = solve_trail_per_thread(gh, rng, pol_steps, max_rows, my_bdy, my_bdx);
        u32 my_w2_mask0 = (u32)splitmix64(rng);

        u32 win_mask = __ballot_sync(0xFFFFFFFFu, ok);
        while (win_mask) {
            int wlane = __ffs((int)win_mask) - 1;
            win_mask &= (win_mask - 1u);
            for (int i = 0; i < 5; ++i) {
                u64 vy = __shfl_sync(0xFFFFFFFFu, my_bdy[i], wlane);
                u64 vx = __shfl_sync(0xFFFFFFFFu, my_bdx[i], wlane);
                if (lane == 0) { S->saved_dy1[i] = vy; S->saved_dx2[i] = vx; }
            }
            u32 m0 = __shfl_sync(0xFFFFFFFFu, my_w2_mask0, wlane);

            for (int branch = 0; branch < 2; ++branch) {
                if (lane == 0) S->saved_outer_w2 = (branch == 0) ? m0 : (m0 ^ 1u);
                __syncwarp();
                expand_trail_warp(lane, S, T, gh, G, d_dedup, dedup_mask, branch);
            }
        }
    }
}
#endif

enum VerifyResult {
    VER_SKIP_EMPTY              = 0,
    VER_INVALID_REJECTED        = 1,
    VER_VALID_NONFINAL          = 2,
    VER_STRICT_SAVED_AND_PUB    = 3,
    VER_STRICT_SAVED_PUB_FAILED = 4,
    VER_STRICT_FULL_SAVE_FAILED = 5
};

// Separately tracks local solution durability (`solution_saved`) vs cross-worker DONE notification (`done_published`) (R06)
struct PublishTracker {
    u32  printed_examples;
    bool winner_verified;
    bool solution_saved;
    bool done_published;
    u32  done_retry_count;
    char saved_sol_fname[512];
};

static inline void init_publish_tracker(PublishTracker& pt) {
    memset(&pt, 0, sizeof(pt));
}

// Verifies DONE flag belongs to the exact active `run_id` AND points to a readable saved solution file (F01)
static bool check_peer_done_for_run(const char* sol_prefix, const char* run_id) {
    char flag_name[512];
    int fn = snprintf(flag_name, sizeof(flag_name), "%s_DONE.flag", sol_prefix);
    if (fn <= 0 || (size_t)fn >= sizeof(flag_name)) return false;
    FILE* fp = fopen(flag_name, "r");
    if (!fp) return false;
    char line[640];
    bool run_match = false;
    char sol_path[640];
    sol_path[0] = '\0';
    while (fgets(line, sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (strncmp(line, "run_id=", 7) == 0) {
            if (strcmp(line + 7, run_id) == 0) run_match = true;
        } else if (strncmp(line, "solution_file=", 14) == 0 && len >= 14u) {
            size_t plen = len - 14u;
            memcpy(sol_path, line + 14, plen + 1u);
        }
    }
    fclose(fp);
    if (!run_match || sol_path[0] == '\0') return false;
    return (access(sol_path, R_OK) == 0);
}

// Idempotent, retryable atomic publisher for `<sol_prefix>_DONE.flag` without re-writing solution file (R06)
static bool try_publish_done_flag(
    const char* sol_prefix, const char* run_id, int worker_id, const char* saved_fname, u32 attempt_num)
{
    if (!saved_fname || saved_fname[0] == '\0' || access(saved_fname, R_OK) != 0) return false;

    char flag_name[512], tmp_flag[560];
    int n1 = snprintf(flag_name, sizeof(flag_name), "%s_DONE.flag", sol_prefix);
    int n2 = snprintf(tmp_flag, sizeof(tmp_flag), "%s_DONE.flag.tmp.w%d.p%d", sol_prefix, worker_id, (int)getpid());
    if (n1 <= 0 || (size_t)n1 >= sizeof(flag_name) || n2 <= 0 || (size_t)n2 >= sizeof(tmp_flag)) return false;

    int pub_err = 0;
    FILE* fflag = fopen(tmp_flag, "w");
    bool flag_ok = false;
    if (!fflag) {
        pub_err = errno ? errno : EIO;
    } else {
        int wf = fprintf(fflag, "run_id=%s\nworker=%d\nsolution_file=%s\n", run_id, worker_id, saved_fname);
        bool ferr = (wf <= 0) || (ferror(fflag) != 0);
        if (fflush(fflag) != 0) ferr = true;
        if (fclose(fflag) != 0) ferr = true;
        if (!ferr && rename(tmp_flag, flag_name) == 0) {
            flag_ok = true;
        } else {
            pub_err = errno ? errno : EIO;
            unlink(tmp_flag);
        }
    }
    if (flag_ok) return true;

    // Accept if a sibling worker in the SAME run_id concurrently published a valid DONE flag
    if (check_peer_done_for_run(sol_prefix, run_id)) return true;

    fprintf(stderr, "  >>> [WARN | Worker %d] Solution saved to '%s', DONE flag publish attempt #%u to '%s' failed (%s).\n",
            worker_id, saved_fname, attempt_num, flag_name, strerror(pub_err));
    return false;
}

static VerifyResult print_and_verify_example(
    const HitExample& ex, int idx, int worker_id, double elapsed_sec,
    const char* sol_prefix, const char* run_id, PublishTracker* opt_pt = NULL)
{
    u64 dy_any = ex.dy1[0] | ex.dy1[1] | ex.dy1[2] | ex.dy1[3] | ex.dy1[4];
    if (ex.tier == 0u && dy_any == 0ULL) return VER_SKIP_EMPTY;
    if (ex.tier == 0u || dy_any == 0ULL) {
        printf("\n  >>> [VALIDATION FAILED | SAMPLE #%d (claimed tier=%u, rot=%d): empty tier or zero dy1 — REJECTED!]\n",
               idx + 1, ex.tier, ex.rot);
        fflush(stdout);
        return VER_INVALID_REJECTED;
    }

    u64 yA[5], yB[5];
    for (int i = 0; i < 5; ++i) { yA[i] = ex.y1A[i]; yB[i] = ex.y1A[i] ^ ex.dy1[i]; }

    // x0A, x0B are the states AFTER absorbing M0 and immediately BEFORE the first p5
    u64 x1A[5], x1B[5], x0A[5], x0B[5];
    for (int i = 0; i < 5; ++i) { x1A[i] = yA[i]; x1B[i] = yB[i]; }
    inv_sbox_fast(x1A); inv_sbox_fast(x1B);
    x1A[2] ^= 0x78ULL; x1B[2] ^= 0x78ULL;
    inv_sigma_all_reg(x1A, x0A);
    inv_sigma_all_reg(x1B, x0B);
    inv_sbox_fast(x0A); inv_sbox_fast(x0B);
    x0A[2] ^= 0x87ULL; x0B[2] ^= 0x87ULL;

    u64 sA_mid[5], sB_mid[5];
    for (int i = 0; i < 5; ++i) { sA_mid[i] = x0A[i]; sB_mid[i] = x0B[i]; }
    ascon_p5_host(sA_mid); ascon_p5_host(sB_mid);

    u64 M0_A = 0ULL, M0_B = x0A[0] ^ x0B[0];
    u64 M1_A = 0ULL, M1_B = sA_mid[0] ^ sB_mid[0];
    bool nontrivial_msg = (M0_A != M0_B) || (M1_A != M1_B);

    // R02: Normalize BOTH pre-absorption initial states so S_init_X[0] ^ M0_X == x0X[0] holds identically!
    // S_init_B[0] = x0A[0] => S_init_B[0] ^ M0_B = x0A[0] ^ (x0A[0] ^ x0B[0]) = x0B[0], while capacity words 1..4 = x0B[1..4].
    u64 S_init_A[5] = { x0A[0], x0A[1], x0A[2], x0A[3], x0A[4] };
    u64 S_init_B[5] = { x0A[0], x0B[1], x0B[2], x0B[3], x0B[4] };

    // Forward-replay full sponge strictly from the printed `(S_init_A, Msg A)` and `(S_init_B, Msg B)` tuples (R02)
    u64 after_m0_A[1], after_m0_B[1], capA_post[4], capB_post[4], digA[4], digB[4];
    ascon5r_sponge_from_pre_absorb(S_init_A, M0_A, M1_A, after_m0_A, capA_post, digA);
    ascon5r_sponge_from_pre_absorb(S_init_B, M0_B, M1_B, after_m0_B, capB_post, digB);

    bool replay_rate_ok = (after_m0_A[0] == x0A[0]) && (after_m0_B[0] == x0B[0]);
    u64 init_cap_xor[4] = {
        S_init_A[1] ^ S_init_B[1], S_init_A[2] ^ S_init_B[2],
        S_init_A[3] ^ S_init_B[3], S_init_A[4] ^ S_init_B[4]
    };
    u64 post_m1_cap_xor[4] = {
        capA_post[0] ^ capB_post[0], capA_post[1] ^ capB_post[1],
        capA_post[2] ^ capB_post[2], capA_post[3] ^ capB_post[3]
    };
    int in_cap_same  = 256 - (popc64(init_cap_xor[0]) + popc64(init_cap_xor[1]) +
                              popc64(init_cap_xor[2]) + popc64(init_cap_xor[3]));
    int out_cap_same = 256 - (popc64(post_m1_cap_xor[0]) + popc64(post_m1_cap_xor[1]) +
                              popc64(post_m1_cap_xor[2]) + popc64(post_m1_cap_xor[3]));
    bool digest_eq = (digA[0] == digB[0]) && (digA[1] == digB[1]) &&
                     (digA[2] == digB[2]) && (digA[3] == digB[3]);

    // Strict metadata + self-contained replay consistency check (F08 + R02)
    bool meta_valid = nontrivial_msg && replay_rate_ok;
    if (ex.tier >= 1u && ex.tier <= 5u) {
        if (in_cap_same != 256) meta_valid = false;
        if (ex.tier == 5u && (out_cap_same != 256 || !digest_eq)) meta_valid = false;
        if (ex.tier == 4u && out_cap_same < 252) meta_valid = false;
        if (ex.tier == 3u && out_cap_same < 248) meta_valid = false;
        if (ex.tier == 2u && out_cap_same < 240) meta_valid = false;
    } else if (ex.tier >= 100u) {
        if (in_cap_same == 256 || out_cap_same != 256 || !digest_eq) meta_valid = false;
    } else {
        meta_valid = false;
    }

    if (!meta_valid) {
        printf("\n  >>> [VALIDATION FAILED | SAMPLE #%d (claimed tier=%u, rot=%d): nontrivial=%d, replay=%d, in_cap=%d/256, post_p5_cap=%d/256, digest_eq=%d — REJECTED!]\n",
               idx + 1, ex.tier, ex.rot, nontrivial_msg ? 1 : 0, replay_rate_ok ? 1 : 0,
               in_cap_same, out_cap_same, digest_eq ? 1 : 0);
        fflush(stdout);
        return VER_INVALID_REJECTED;
    }

    bool is_strict_full = nontrivial_msg && (in_cap_same == 256) && (out_cap_same == 256) && digest_eq;

    printf("\n  >>> [HOST-VERIFIED SAMPLE #%d (rot=%d) | ", idx + 1, ex.rot);
    if (is_strict_full) {
        printf("TIER 5: FULL STRICT 256-BIT 5R SFS COLLISION!!]\n");
    } else if (ex.tier <= 4u) {
        printf("TIER %u STRICT SFS (dS_init=0 [%d/256], %d/256 Post-p5 Cap Bits Zero)]\n",
               ex.tier, in_cap_same, out_cap_same);
    } else {
        printf("FULL 256-BIT 5R DIGEST COLLISION (Near-SFS: %d/256 Input Cap Bits Identical)]\n",
               in_cap_same);
    }

    if (in_cap_same == 256) {
        printf("      S_init  = (%016llx, %016llx, %016llx, %016llx, %016llx)\n",
               S_init_A[0], S_init_A[1], S_init_A[2], S_init_A[3], S_init_A[4]);
    } else {
        // Self-consistent pre-absorption initial states + explicit post-M0 rate words (R02)
        printf("      S_init A     = (%016llx, %016llx, %016llx, %016llx, %016llx)\n",
               S_init_A[0], S_init_A[1], S_init_A[2], S_init_A[3], S_init_A[4]);
        printf("      S_init B     = (%016llx, %016llx, %016llx, %016llx, %016llx)\n",
               S_init_B[0], S_init_B[1], S_init_B[2], S_init_B[3], S_init_B[4]);
        printf("      After-M0 R0  = (A=%016llx, B=%016llx)\n", after_m0_A[0], after_m0_B[0]);
        printf("      Init Cap XOR = (%016llx, %016llx, %016llx, %016llx) [%d/256 identical]\n",
               init_cap_xor[0], init_cap_xor[1], init_cap_xor[2], init_cap_xor[3], in_cap_same);
    }
    printf("      Msg A   = (M0=%016llx, M1=%016llx)\n      Msg B   = (M0'=%016llx, M1'=%016llx)\n",
           M0_A, M1_A, M0_B, M1_B);

    if (out_cap_same == 256) {
        printf("      256-bit Digest A      : %016llx %016llx %016llx %016llx\n",
               digA[0], digA[1], digA[2], digA[3]);
        printf("      256-bit Digest B      : %016llx %016llx %016llx %016llx [%s]\n",
               digB[0], digB[1], digB[2], digB[3], digest_eq ? "EXACT 256-BIT MATCH" : "MISMATCH!");

        if (is_strict_full) {
            char fname[512];
            int nfn = snprintf(fname, sizeof(fname), "%s_%s_gpu%d.txt", sol_prefix, run_id, worker_id);
            if (nfn <= 0 || (size_t)nfn >= sizeof(fname)) {
                fprintf(stderr, "  >>> [SAVE ERROR | Worker %d] Solution path length overflow! NOT publishing DONE flag!\n", worker_id);
                return VER_STRICT_FULL_SAVE_FAILED;
            }

            bool already_saved = (opt_pt != NULL && opt_pt->solution_saved &&
                                  opt_pt->saved_sol_fname[0] != '\0' &&
                                  access(opt_pt->saved_sol_fname, R_OK) == 0);
            if (!already_saved) {
                FILE* fp = fopen(fname, "a");
                bool save_ok = false;
                int save_err = 0;
                if (!fp) {
                    save_err = errno;
                } else {
                    int w1 = fprintf(fp,
                        "=== FULL 256-BIT 5-ROUND ASCON-HASH256 STRICT SFS COLLISION (Run %s, GPU Worker %d, t=%.2f s, rot=%d) ===\n"
                        "S_init   = (%016llx, %016llx, %016llx, %016llx, %016llx)\n"
                        "Msg A    = (M0=%016llx, M1=%016llx)\n"
                        "Msg B    = (M0'=%016llx, M1'=%016llx)\n"
                        "Digest A = %016llx %016llx %016llx %016llx\n"
                        "Digest B = %016llx %016llx %016llx %016llx [EXACT 256-BIT MATCH]\n\n",
                        run_id, worker_id, elapsed_sec, ex.rot,
                        S_init_A[0], S_init_A[1], S_init_A[2], S_init_A[3], S_init_A[4],
                        M0_A, M1_A, M0_B, M1_B,
                        digA[0], digA[1], digA[2], digA[3],
                        digB[0], digB[1], digB[2], digB[3]);
                    bool ferr = (w1 <= 0) || (ferror(fp) != 0);
                    if (fflush(fp) != 0) ferr = true;
                    if (fclose(fp) != 0) ferr = true;
                    if (ferr) save_err = errno ? errno : EIO;
                    else save_ok = true;
                }

                if (!save_ok) {
                    fprintf(stderr, "  >>> [SAVE ERROR | Worker %d] Failed to persist verified collision to '%s' (%s)! NOT publishing DONE flag!\n",
                            worker_id, fname, strerror(save_err));
                    printf("  >>> [SAVE ERROR | Worker %d] Failed to persist verified collision to '%s' (%s)! NOT publishing DONE flag!\n",
                           worker_id, fname, strerror(save_err));
                    fflush(stdout);
                    return VER_STRICT_FULL_SAVE_FAILED;
                }
                if (opt_pt != NULL) {
                    opt_pt->winner_verified = true;
                    opt_pt->solution_saved  = true;
                    memcpy(opt_pt->saved_sol_fname, fname, (size_t)nfn + 1u);
                }
            }

            const char* target_sol = (opt_pt != NULL && opt_pt->saved_sol_fname[0] != '\0') ? opt_pt->saved_sol_fname : fname;
            u32 next_att = (opt_pt != NULL) ? (opt_pt->done_retry_count + 1u) : 1u;
            bool pub_ok = try_publish_done_flag(sol_prefix, run_id, worker_id, target_sol, next_att);
            if (opt_pt != NULL) {
                if (pub_ok) opt_pt->done_published = true;
                else        opt_pt->done_retry_count = next_att;
            }
            fflush(stdout);
            return pub_ok ? VER_STRICT_SAVED_AND_PUB : VER_STRICT_SAVED_PUB_FAILED;
        }
    } else {
        printf("      Post-M1 5R Cap XOR    : (%016llx, %016llx, %016llx, %016llx) [%d/256 zero bits]\n",
               post_m1_cap_xor[0], post_m1_cap_xor[1], post_m1_cap_xor[2], post_m1_cap_xor[3], out_cap_same);
    }
    fflush(stdout);
    return VER_VALID_NONFINAL;
}

#ifndef __CUDACC__
static inline int exact_lin_rows_host(const ConstTables* T, const GoldenHead* gh, const u64 yy[5], const u64 xx[5]) {
    return 121 + 3 * gh->as1
         + popc64(eval_anf64(yy, gh->r1_w4_anf))
         + popc64(eval_anf64(xx, T->w3_anf))
         + 2 * popc64(eval_anf64(xx, T->w4_anf));
}

struct CpuThreadArg {
    ConstTables* T;
    GlobalStats* G;
    pthread_mutex_t* mtx;
    std::set<u64>* global_dedup;
    std::atomic<bool>* stop_flag;
    int distinct_init_heads;
    int pol_steps;
    int max_rows;
    int tid;
};

static void* cpu_worker_entry(void* varg) {
    CpuThreadArg* arg = (CpuThreadArg*)varg;
    ConstTables* T = arg->T;
    GlobalStats* G = arg->G;
    u64 rng = 0x123456789abcdef0ULL ^ ((u64)(arg->tid + 1) * 0x9e3779b97f4a7c15ULL);
    std::vector<WarpShared> ws_box(1);
    WarpShared* S = &ws_box[0];
    const int rots[5][3] = {{0,19,28},{0,61,39},{0,1,6},{0,10,17},{0,7,41}};
    int n_heads = (arg->distinct_init_heads > 0) ? arg->distinct_init_heads : 1;
    u32 step_idx = (u32)arg->tid * 7u;

    // R04: Atomic stop-flag load under standard C++11 memory model
    while (!arg->stop_flag->load(std::memory_order_relaxed)) {
        const GoldenHead* gh = &T->heads[(step_idx++) % (u32)n_heads];
        int K = gh->K, hw_a = gh->hw_a;
        u64 cdy[5], cdx[5];
        for (int i = 0; i < 5; ++i) { cdy[i] = gh->p_dy1[i]; cdx[i] = gh->p_dx2[i]; }
        u64 rm0 = splitmix64(rng), rm1 = splitmix64(rng);
        for (int k = 0; k < K; ++k) {
            u64 word = (k < 64) ? rm0 : rm1;
            if ((word >> (k & 63)) & 1ULL)
                for (int i = 0; i < 5; ++i) { cdy[i] ^= gh->null_dy1[k][i]; cdx[i] ^= gh->null_dx2[k][i]; }
        }

        bool solved = false;
        for (int step = 0; step < 2600; ++step) {
            u64 bm = eval_anf64(cdx, T->bad_anf);
            int cbad = popc64(bm);
            if (cbad == 0) { solved = true; break; }
            if ((step == 550 && cbad > 9) || (step == 1350 && cbad > 4)) break;
            u64 rw = splitmix64(rng);
            int pidx = (int)(rw % (u64)cbad);
            for (int q = 0; q < pidx; ++q) bm &= (bm - 1ULL);
            int tc = ctz64(bm);
            u8 touch[112]; int tsz = 0;
            for (int kk = 0; kk < K; ++kk) {
                u64 tm = gh->null_dx2[kk][0]|gh->null_dx2[kk][1]|gh->null_dx2[kk][2]|gh->null_dx2[kk][3]|gh->null_dx2[kk][4];
                if ((tm >> tc) & 1ULL) touch[tsz++] = (u8)kk;
            }
            if (!tsz) break;
            int best_k = -1, best_b = 999;
            if (((rw >> 20) & 127ULL) < 28ULL) best_k = touch[(rw >> 28) % (u64)tsz];
            else {
                for (int s = 0; s < tsz; ++s) {
                    int kk = touch[s];
                    u64 tx[5]; for (int i = 0; i < 5; ++i) tx[i] = cdx[i] ^ gh->null_dx2[kk][i];
                    int nb = popc64(eval_anf64(tx, T->bad_anf));
                    if (nb < best_b || (nb == best_b && (splitmix64(rng) & 1ULL))) { best_b = nb; best_k = kk; }
                }
            }
            for (int i = 0; i < 5; ++i) { cdy[i] ^= gh->null_dy1[best_k][i]; cdx[i] ^= gh->null_dx2[best_k][i]; }
        }
        if (!solved) continue;

        int cur_rows = exact_lin_rows_host(T, gh, cdy, cdx), best_rows = cur_rows;
        u64 bdy[5], bdx[5];
        for (int i = 0; i < 5; ++i) { bdy[i] = cdy[i]; bdx[i] = cdx[i]; }
        for (int pol = 0; pol < arg->pol_steps && best_rows > 309; ++pol) {
            u64 rw = splitmix64(rng);
            int k1 = (int)(rw % (u64)K), k2 = ((pol & 3) == 0) ? (int)((rw >> 16) % (u64)K) : -1;
            if (k1 == k2) k2 = -1;
            u64 tx[5], ty[5];
            for (int i = 0; i < 5; ++i) {
                tx[i] = cdx[i] ^ gh->null_dx2[k1][i] ^ (k2 >= 0 ? gh->null_dx2[k2][i] : 0ULL);
                ty[i] = cdy[i] ^ gh->null_dy1[k1][i] ^ (k2 >= 0 ? gh->null_dy1[k2][i] : 0ULL);
            }
            if (eval_anf64(tx, T->bad_anf) != 0ULL) continue;
            int nr = exact_lin_rows_host(T, gh, ty, tx);
            if (nr < best_rows) { best_rows = nr; for (int i = 0; i < 5; ++i) { bdy[i] = ty[i]; bdx[i] = tx[i]; } }
            if (nr < cur_rows || (nr <= cur_rows + 2 && ((rw >> 32) & 3ULL) == 0ULL)) {
                cur_rows = nr; for (int i = 0; i < 5; ++i) { cdy[i] = ty[i]; cdx[i] = tx[i]; }
            }
        }
        if (best_rows > arg->max_rows) continue;

        int total_w2 = 0;
        for (int j = 0; j < 64; ++j) {
            int a1 = col5(gh->dx1, j);
            if (a1 && T->ddt_weight[a1][col5(bdy, j)] == 2) total_w2++;
        }
        int rem_w2 = (total_w2 > 5) ? (total_w2 - 5) : 0;
        int n_branches = (rem_w2 >= 1) ? 2 : 1;
        u32 base_m = (u32)splitmix64(rng);

        for (int branch = 0; branch < n_branches; ++branch) {
            if (arg->stop_flag->load(std::memory_order_relaxed)) break;
            u32 raw_outer = (branch == 0) ? base_m : (base_m ^ 1u);
            u32 canon_outer = (rem_w2 > 0) ? (raw_outer & ((rem_w2 >= 32) ? 0xFFFFFFFFu : ((1u << rem_w2) - 1u))) : 0u;
            u64 h = compute_subspace_hash(gh->a, gh->b0, gh->c0, bdy, canon_outer);

            pthread_mutex_lock(arg->mtx);
            bool is_new = arg->global_dedup->insert(h).second;
            if (!is_new) G->dup_trails_skipped++;
            else G->unique_subspaces_probed++;
            pthread_mutex_unlock(arg->mtx);
            if (!is_new) continue;

            memset(S->mat, 0, sizeof(S->mat));
            for (int i = 0; i < 320; ++i) S->piv_row[i] = -1;
            int m_fixed = 0, num_w2 = 0, rem_idx = 0;

            int canon_col = -1;
            for (int i = 0; i < 5 && canon_col < 0; ++i)
                if (bdy[i]) canon_col = 64 * i + ctz64(bdy[i]);
            if (canon_col >= 0) {
                flip_mat_bit320(S->mat, m_fixed, canon_col);
                m_fixed++;
            }

            for (int j = 0; j < 64; ++j) {
                int a1 = col5(gh->dx1, j), b1 = col5(bdy, j);
                if (!a1) continue;
                int w = T->ddt_weight[a1][b1], cnt = T->r1_eq_cnt[a1][b1];
                if (w == 2) {
                    int m0 = T->r1_mask[a1][b1][0];
                    S->mat[m_fixed][12] = T->r1_rhs0[a1][b1][0];
                    for (int i = 0; i < 5; ++i) if ((m0 >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                    m_fixed++;
                    if (num_w2 < 5) {
                        S->w2_cols[num_w2++] = (u8)j;
                    } else {
                        bool alt = ((canon_outer >> rem_idx) & 1u) != 0u;
                        rem_idx++;
                        for (int sub = 0; sub < 2 && m_fixed < 332; ++sub) {
                            int mask = alt ? T->r1_mask_alt[a1][b1][sub] : T->r1_mask[a1][b1][1 + sub];
                            int rhs  = alt ? T->r1_rhs_alt[a1][b1][sub]  : T->r1_rhs0[a1][b1][1 + sub];
                            S->mat[m_fixed][12] = (u32)rhs;
                            for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                            m_fixed++;
                        }
                    }
                } else {
                    for (int e = 0; e < cnt && m_fixed < 332; ++e) {
                        int mask = T->r1_mask[a1][b1][e];
                        S->mat[m_fixed][12] = T->r1_rhs0[a1][b1][e];
                        for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) flip_mat_bit320(S->mat, m_fixed, 64 * i + j);
                        m_fixed++;
                    }
                }
            }
            for (int j = 0; j < 64; ++j) {
                int a2 = col5(bdx, j), b2 = T->dy2_col[j];
                if (!a2) continue;
                int x0 = T->r2_x0[a2][b2], cnt = T->r2_eq_cnt[a2][b2];
                for (int e = 0; e < cnt && m_fixed < 332; ++e) {
                    int mask = T->r2_mask[a2][b2][e];
                    S->mat[m_fixed][12] = (u32)(popc32((u32)(mask & x0)) & 1);
                    if ((mask >> 2) & 1) S->mat[m_fixed][10 + (j >> 5)] |= (1u << (j & 31));
                    for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1)
                        for (int t = 0; t < 3; ++t) flip_mat_bit320(S->mat, m_fixed, 64 * i + ((j + rots[i][t]) & 63));
                    m_fixed++;
                }
            }
            int n_extra_rows = 2 * num_w2;
            if (m_fixed + n_extra_rows > 342) continue;

            int base_rank = 0;
            for (int col = 0; col < 320 && base_rank < m_fixed; ++col) {
                int piv = -1;
                for (int r = base_rank; r < m_fixed; ++r) if (S->mat[r][col >> 5] & (1u << (col & 31))) { piv = r; break; }
                if (piv == -1) continue;
                for (int w = 0; w < 13; ++w) std::swap(S->mat[base_rank][w], S->mat[piv][w]);
                S->piv_col[base_rank] = (s16)col; S->piv_row[col] = (s16)base_rank;
                for (int r = 0; r < m_fixed; ++r) if (r != base_rank && (S->mat[r][col >> 5] & (1u << (col & 31))))
                    for (int w = 0; w < 13; ++w) S->mat[r][w] ^= S->mat[base_rank][w];
                base_rank++;
            }

            u64 loc_pairs = 0, loc_r0_ge6 = 0, loc_r0_8 = 0, loc_r3_tr = 0, loc_r3_hit = 0;
            u64 loc_t1 = 0, loc_t2 = 0, loc_t3 = 0, loc_t4 = 0, loc_t5 = 0, loc_nb = 0, loc_fd5 = 0, loc_fd6 = 0;
            int total_cosets = 1 << num_w2;

            for (int coset = 0; coset < total_cosets; ++coset) {
                for (int idx = 0; idx < num_w2; ++idx) {
                    int j = S->w2_cols[idx], a1 = col5(gh->dx1, j), b1 = col5(bdy, j);
                    bool alt = ((coset >> idx) & 1) != 0;
                    for (int sub = 0; sub < 2; ++sub) {
                        int r = m_fixed + 2 * idx + sub;
                        for (int w = 0; w < 13; ++w) S->mat[r][w] = 0;
                        int mask = alt ? T->r1_mask_alt[a1][b1][sub] : T->r1_mask[a1][b1][1 + sub];
                        int rhs  = alt ? T->r1_rhs_alt[a1][b1][sub]  : T->r1_rhs0[a1][b1][1 + sub];
                        S->mat[r][12] = (u32)rhs;
                        for (int i = 0; i < 5; ++i) if ((mask >> (4 - i)) & 1) { int bit = 64 * i + j; S->mat[r][bit >> 5] ^= (1u << (bit & 31)); }
                        for (int pr = 0; pr < base_rank; ++pr) {
                            int pc = S->piv_col[pr];
                            if (S->mat[r][pc >> 5] & (1u << (pc & 31)))
                                for (int w = 0; w < 13; ++w) S->mat[r][w] ^= S->mat[pr][w];
                        }
                    }
                }
                s16 epc[12]; int num_extra = 0;
                for (int idx = 0; idx < n_extra_rows; ++idx) {
                    int r = m_fixed + idx, pcol = -1;
                    for (int w = 0; w < 10; ++w) if (S->mat[r][w]) { pcol = (w << 5) + ctz32(S->mat[r][w]); break; }
                    if (pcol == -1) continue;
                    int tr = m_fixed + num_extra;
                    for (int w = 0; w < 13; ++w) std::swap(S->mat[tr][w], S->mat[r][w]);
                    S->piv_row[pcol] = (s16)tr; epc[num_extra++] = (s16)pcol;
                    for (int rr = m_fixed; rr < m_fixed + n_extra_rows; ++rr)
                        if (rr != tr && (S->mat[rr][pcol >> 5] & (1u << (pcol & 31))))
                            for (int w = 0; w < 13; ++w) S->mat[rr][w] ^= S->mat[tr][w];
                }
                int adim = 320 - (base_rank + num_extra);
                if (adim >= 0 && adim <= 15) {
                    u64 vrm = 0;
                    for (int rot = 0; rot < 64; ++rot) {
                        u64 rce = rotl64(0x69ULL, rot); bool ok = true;
                        for (int r = base_rank; r < m_fixed && ok; ++r) {
                            u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                            if ((S->mat[r][12] & 1u) ^ (u32)(popc64(rcm & rce) & 1)) ok = false;
                        }
                        for (int r = m_fixed + num_extra; r < m_fixed + n_extra_rows && ok; ++r) {
                            u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                            if ((S->mat[r][12] & 1u) ^ (u32)(popc64(rcm & rce) & 1)) ok = false;
                        }
                        if (ok) vrm |= (1ULL << rot);
                    }
                    if (vrm) {
                        int free_c[16], fc = 0;
                        for (int col = 0; col < 320 && fc < adim; ++col) if (S->piv_row[col] == -1) free_c[fc++] = col;
                        for (int b = 0; b < fc; ++b) {
                            u32 v32[10] = {0,0,0,0,0,0,0,0,0,0}; v32[free_c[b] >> 5] |= (1u << (free_c[b] & 31));
                            for (int e = num_extra - 1; e >= 0; --e) {
                                int r = m_fixed + e, pc = epc[e]; u32 ac = 0;
                                for (int w = 0; w < 10; ++w) ac ^= (S->mat[r][w] & v32[w]);
                                if (popc32(ac) & 1) v32[pc >> 5] |= (1u << (pc & 31));
                            }
                            for (int r = 0; r < base_rank; ++r) {
                                int pc = S->piv_col[r]; u32 ac = 0;
                                for (int w = 0; w < 10; ++w) ac ^= (S->mat[r][w] & v32[w]);
                                if (popc32(ac) & 1) v32[pc >> 5] |= (1u << (pc & 31));
                            }
                            for (int i = 0; i < 5; ++i) S->basis[b][i] = (u64)v32[2 * i] | ((u64)v32[2 * i + 1] << 32);
                        }
                        while (vrm) {
                            int rot = ctz64(vrm); vrm &= (vrm - 1ULL);
                            u64 rce = rotl64(0x69ULL, rot);
                            u32 v32[10] = {0,0,0,0,0,0,0,0,0,0};
                            for (int e = num_extra - 1; e >= 0; --e) {
                                int r = m_fixed + e, pc = epc[e];
                                u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                                int bit = (int)((S->mat[r][12] & 1u) ^ (u32)(popc64(rcm & rce) & 1));
                                u32 ac = 0; for (int w = 0; w < 10; ++w) ac ^= (S->mat[r][w] & v32[w]);
                                if (bit ^ (popc32(ac) & 1)) v32[pc >> 5] |= (1u << (pc & 31));
                            }
                            for (int r = 0; r < base_rank; ++r) {
                                int pc = S->piv_col[r];
                                u64 rcm = (u64)S->mat[r][10] | ((u64)S->mat[r][11] << 32);
                                int bit = (int)((S->mat[r][12] & 1u) ^ (u32)(popc64(rcm & rce) & 1));
                                u32 ac = 0; for (int w = 0; w < 10; ++w) ac ^= (S->mat[r][w] & v32[w]);
                                if (bit ^ (popc32(ac) & 1)) v32[pc >> 5] |= (1u << (pc & 31));
                            }
                            for (int i = 0; i < 5; ++i) S->y1_part[i] = (u64)v32[2 * i] | ((u64)v32[2 * i + 1] << 32);

                            u64 dy0_rot[5], dy1_rot[5], dy3_rot[5], ypart_rot[5], bas_rot[16][5];
                            for (int i = 0; i < 5; ++i) {
                                dy0_rot[i]   = rotr64(gh->dy0[i], rot);
                                dy1_rot[i]   = rotr64(bdy[i], rot);
                                dy3_rot[i]   = rotr64(T->dy3[i], rot);
                                ypart_rot[i] = rotr64(S->y1_part[i], rot);
                                for (int b = 0; b < fc; ++b) bas_rot[b][i] = rotr64(S->basis[b][i], rot);
                            }
                            u32 r3_pick = (u32)(stateless_mix64(
                                gh->a ^ bdy[0] ^ ((u64)coset * 0x9e3779b97f4a7c15ULL) ^ (u64)rot) & 63ULL);

                            int pts = 1 << fc;
                            for (int p = 0; p < pts; ++p) {
                                loc_pairs++;
                                u64 yA[5], yB[5];
                                for (int i = 0; i < 5; ++i) yA[i] = ypart_rot[i];
                                for (int b = 0; b < fc; ++b) if ((p >> b) & 1) for (int i = 0; i < 5; ++i) yA[i] ^= bas_rot[b][i];
                                for (int i = 0; i < 5; ++i) yB[i] = yA[i] ^ dy1_rot[i];

                                u64 x1A[5] = {yA[0],yA[1],yA[2],yA[3],yA[4]};
                                inv_sbox_fast(x1A); x1A[2] ^= 0x78ULL;
                                u64 uA[5], uB[5]; inv_sigma_all_reg(x1A, uA);
                                for (int i = 0; i < 5; ++i) uB[i] = uA[i] ^ dy0_rot[i];

                                int bad_r0 = popc64(inv_sbox_cap_diff_cols(uA, uB));
                                int r0_ok  = hw_a - bad_r0;
                                if (((u32)p & 63u) == r3_pick) {
                                    loc_r3_tr++;
                                    u64 x2A[5], x2B[5], x3A[5], x3B[5];
                                    sigma_all(yA, x2A); sigma_all(yB, x2B);
                                    x2A[2] ^= 0x69ULL; x2B[2] ^= 0x69ULL;
                                    sbox_bitsliced(x2A); sbox_bitsliced(x2B);
                                    sigma_all(x2A, x3A); sigma_all(x2B, x3B);
                                    x3A[2] ^= 0x5aULL; x3B[2] ^= 0x5aULL;
                                    sbox_bitsliced(x3A); sbox_bitsliced(x3B);
                                    if (((x3A[0]^x3B[0]) == dy3_rot[0]) && ((x3A[1]^x3B[1]) == dy3_rot[1]) &&
                                        ((x3A[2]^x3B[2]) == dy3_rot[2]) && ((x3A[3]^x3B[3]) == dy3_rot[3]) &&
                                        ((x3A[4]^x3B[4]) == dy3_rot[4])) loc_r3_hit++;
                                }

                                if (r0_ok < hw_a - 3) continue;
                                if (r0_ok >= hw_a - 2) loc_r0_ge6++;
                                if (bad_r0 == 0) loc_r0_8++;

                                u64 x2A[5], x2B[5], x3A[5], x3B[5], x4A[5], x4B[5];
                                sigma_all(yA, x2A); sigma_all(yB, x2B);
                                x2A[2] ^= 0x69ULL; x2B[2] ^= 0x69ULL;
                                sbox_bitsliced(x2A); sbox_bitsliced(x2B);
                                sigma_all(x2A, x3A); sigma_all(x2B, x3B);
                                x3A[2] ^= 0x5aULL; x3B[2] ^= 0x5aULL;
                                sbox_bitsliced(x3A); sbox_bitsliced(x3B);

                                bool r3_exact = ((x3A[0]^x3B[0]) == dy3_rot[0]) && ((x3A[1]^x3B[1]) == dy3_rot[1]) &&
                                                ((x3A[2]^x3B[2]) == dy3_rot[2]) && ((x3A[3]^x3B[3]) == dy3_rot[3]) &&
                                                ((x3A[4]^x3B[4]) == dy3_rot[4]);

                                sigma_all(x3A, x4A); sigma_all(x3B, x4B);
                                x4A[2] ^= 0x4bULL; x4B[2] ^= 0x4bULL;
                                sbox_bitsliced(x4A); sbox_bitsliced(x4B);

                                // Exact post-p5 capacity XOR AFTER final Sigma (F02)!
                                u64 dp1 = sigma1(x4A[1] ^ x4B[1]);
                                u64 dp2 = sigma2(x4A[2] ^ x4B[2]);
                                u64 dp3 = sigma3(x4A[3] ^ x4B[3]);
                                u64 dp4 = sigma4(x4A[4] ^ x4B[4]);
                                int post_zero = 256 - (popc64(dp1) + popc64(dp2) + popc64(dp3) + popc64(dp4));
                                bool post_all_zero = ((dp1 | dp2 | dp3 | dp4) == 0ULL);

                                u64 dy1_nz = dy1_rot[0] | dy1_rot[1] | dy1_rot[2] | dy1_rot[3] | dy1_rot[4];
                                if (dy1_nz != 0ULL && bad_r0 == 0) {
                                    if (r3_exact) loc_t1++;
                                    if (post_zero >= 240) loc_t2++;
                                    if (post_zero >= 248) loc_t3++;
                                    if (post_zero >= 252) loc_t4++;

                                    if (post_all_zero) {
                                        loc_t5++;
                                        pthread_mutex_lock(arg->mtx);
                                        if (G->has_strict_winner == 0u) {
                                            G->has_strict_winner = 1u;
                                            for (int i = 0; i < 5; ++i) { G->strict_winner.y1A[i] = yA[i]; G->strict_winner.dy1[i] = dy1_rot[i]; }
                                            G->strict_winner.rot = rot;
                                            G->strict_winner.cap_coll_bits = 256u;
                                            G->strict_winner.tier = 5u;
                                        }
                                        pthread_mutex_unlock(arg->mtx);
                                    }

                                    u32 tier_tag = post_all_zero ? 5u
                                                 : (post_zero >= 252 ? 4u
                                                 : (post_zero >= 248 ? 3u
                                                 : (post_zero >= 240 ? 2u
                                                 : (r3_exact ? 1u : 0u))));

                                    if (tier_tag > 0u) {
                                        pthread_mutex_lock(arg->mtx);
                                        bool allow_rec = (tier_tag >= 4u) ||
                                                         (tier_tag == 3u && G->tier3_example_count++ < 16u) ||
                                                         (tier_tag == 2u && G->tier2_example_count++ < 6u) ||
                                                         (tier_tag == 1u && G->tier1_example_count++ < 2u);
                                        if (allow_rec && G->example_count < (u32)MAX_LOG_EXAMPLES) {
                                            u32 slot = G->example_count++;
                                            for (int i = 0; i < 5; ++i) { G->examples[slot].y1A[i] = yA[i]; G->examples[slot].dy1[i] = dy1_rot[i]; }
                                            G->examples[slot].rot = rot;
                                            G->examples[slot].cap_coll_bits = (u32)post_zero;
                                            G->examples[slot].tier = tier_tag;
                                        }
                                        pthread_mutex_unlock(arg->mtx);
                                    }
                                }
                                if (dy1_nz != 0ULL && r0_ok >= hw_a - 2 && post_zero >= 248) loc_nb++;
                                if (dy1_nz != 0ULL && post_all_zero && bad_r0 > 0) {
                                    loc_fd5++;
                                    if (r0_ok >= hw_a - 2) loc_fd6++;
                                    pthread_mutex_lock(arg->mtx);
                                    if (G->near_example_count++ < 2u && G->example_count < (u32)MAX_LOG_EXAMPLES) {
                                        u64 y0A[5] = {uA[0], uA[1], uA[2], uA[3], uA[4]};
                                        u64 y0B[5] = {uB[0], uB[1], uB[2], uB[3], uB[4]};
                                        inv_sbox_fast(y0A); inv_sbox_fast(y0B);
                                        u32 slot = G->example_count++;
                                        for (int i = 0; i < 5; ++i) { G->examples[slot].y1A[i] = yA[i]; G->examples[slot].dy1[i] = dy1_rot[i]; }
                                        G->examples[slot].rot = rot;
                                        G->examples[slot].cap_coll_bits = (u32)(256 - (popc64(y0A[1]^y0B[1]) + popc64(y0A[2]^y0B[2]) +
                                                                                       popc64(y0A[3]^y0B[3]) + popc64(y0A[4]^y0B[4])));
                                        G->examples[slot].tier = 100u + (u32)r0_ok;
                                    }
                                    pthread_mutex_unlock(arg->mtx);
                                }
                            }
                        }
                    }
                }
                for (int e = 0; e < num_extra; ++e) S->piv_row[epc[e]] = -1;
            }
            if (loc_pairs > 0) {
                pthread_mutex_lock(arg->mtx);
                G->base_trails_solved++;
                G->total_evaluated_pairs  += loc_pairs;
                G->r0_pass_ge6            += loc_r0_ge6;
                G->r0_cap_zero            += loc_r0_8;
                G->r3_subsample_trials    += loc_r3_tr;
                G->r3_subsample_hits      += loc_r3_hit;
                G->r0_r3_trail_hits       += loc_t1;
                G->strict_cap_240b        += loc_t2;
                G->strict_cap_248b        += loc_t3;
                G->strict_cap_252b        += loc_t4;
                G->tier5_full_256b_sfs    += loc_t5;
                G->near_cap_both_248b     += loc_nb;
                G->full_digest_near_sfs_5 += loc_fd5;
                G->full_digest_near_sfs_6 += loc_fd6;
                pthread_mutex_unlock(arg->mtx);
            }
        }
    }
    return NULL;
}
#endif

static bool same_hit_example(const HitExample& a, const HitExample& b) {
    if (a.rot != b.rot) return false;
    for (int i = 0; i < 5; ++i) {
        if (a.y1A[i] != b.y1A[i] || a.dy1[i] != b.dy1[i]) return false;
    }
    return true;
}

// Processes any newly arrived winner / sample slots AND retries pending DONE-flag notification if a prior
// solution save succeeded while DONE rename failed (F01 + R06). Returns true iff a genuine full 256-bit
// Strict SFS collision has been verified on host AND durably saved to disk (`pt.solution_saved == true`).
static bool drain_and_verify_samples(
    const GlobalStats& G, double elapsed_sec, int worker_id,
    const char* sol_prefix, const char* run_id,
    PublishTracker& pt, bool& out_rejected_winner)
{
    bool attempted_valid_winner_now = false;
    out_rejected_winner = false;

    // R06: If solution was already saved earlier while DONE flag publish failed, retry publishing DONE first
    // without touching or duplicating the saved solution file!
    if (pt.solution_saved && !pt.done_published) {
        u32 next_att = pt.done_retry_count + 1u;
        if (try_publish_done_flag(sol_prefix, run_id, worker_id, pt.saved_sol_fname, next_att)) {
            pt.done_published = true;
        } else {
            pt.done_retry_count = next_att;
        }
    }

    if (G.has_strict_winner > 0u && !pt.solution_saved) {
        VerifyResult vr = print_and_verify_example(
            G.strict_winner, 999, worker_id, elapsed_sec, sol_prefix, run_id, &pt);
        if (vr == VER_STRICT_SAVED_AND_PUB || vr == VER_STRICT_SAVED_PUB_FAILED) {
            attempted_valid_winner_now = true;
        } else if (vr == VER_STRICT_FULL_SAVE_FAILED) {
            attempted_valid_winner_now = true;
        } else {
            out_rejected_winner = true;
        }
    }

    u32 avail = (G.example_count < (u32)MAX_LOG_EXAMPLES) ? G.example_count : (u32)MAX_LOG_EXAMPLES;
    while (pt.printed_examples < avail) {
        const HitExample& cur = G.examples[pt.printed_examples];
        if (G.has_strict_winner > 0u && (pt.winner_verified || attempted_valid_winner_now) &&
            same_hit_example(cur, G.strict_winner))
        {
            pt.printed_examples++;
            continue;
        }
        print_and_verify_example(
            cur, (int)pt.printed_examples, worker_id, elapsed_sec, sol_prefix, run_id, &pt);
        pt.printed_examples++;
    }
    return pt.solution_saved;
}

static void retry_pending_done_publish(
    PublishTracker& pt, const char* sol_prefix, const char* run_id, int worker_id)
{
    for (int r = 0; r < MAX_DONE_PUB_RETRIES && pt.solution_saved && !pt.done_published; ++r) {
        sleep_ms_host(200);
        u32 next_att = pt.done_retry_count + 1u;
        if (try_publish_done_flag(sol_prefix, run_id, worker_id, pt.saved_sol_fname, next_att)) {
            pt.done_published = true;
            break;
        }
        pt.done_retry_count = next_att;
    }
}

static bool print_report(
    const GlobalStats& G, double elapsed_sec, int hw_a, u32 total_heads_used,
    int worker_id, int num_workers, const char* sol_prefix, const char* run_id,
    PublishTracker& pt, bool& out_rejected_winner)
{
    double pairs = (double)G.total_evaluated_pairs;
    double p_rate = pairs / (elapsed_sec > 1e-6 ? elapsed_sec : 1e-6);
    double target_pairs = ldexp(1.0, 2 * hw_a + 28);

    // E01: Enlarged format buffers to prevent any snprintf truncation on 64-bit counters
    char r0_emp_str[64], r3_emp_str[96], prefix[64];
    if (pairs > 0.0 && G.r0_cap_zero >= 10ULL)
        snprintf(r0_emp_str, sizeof(r0_emp_str), "emp 2^%.2f", log((double)G.r0_cap_zero / pairs) / log(2.0));
    else
        snprintf(r0_emp_str, sizeof(r0_emp_str), "n<10");

    if (G.r3_subsample_trials > 0ULL && G.r3_subsample_hits >= 10ULL)
        snprintf(r3_emp_str, sizeof(r3_emp_str), "2^%.2f (%llu/%llu)",
                 log((double)G.r3_subsample_hits / (double)G.r3_subsample_trials) / log(2.0),
                 G.r3_subsample_hits, G.r3_subsample_trials);
    else
        snprintf(r3_emp_str, sizeof(r3_emp_str), "n<10 (%llu/%llu)",
                 G.r3_subsample_hits, G.r3_subsample_trials);

    u64 tot_probed_and_dup = G.unique_subspaces_probed + G.dup_trails_skipped + G.dedup_probe_saturated;
    double dup_pct = (tot_probed_and_dup > 0ULL)
                     ? (100.0 * (double)G.dup_trails_skipped / (double)tot_probed_and_dup) : 0.0;

    int fleet_gpus = (num_workers > 1) ? num_workers : 8;
    if (num_workers > 1) snprintf(prefix, sizeof(prefix), "[GPU %d/%d] ", worker_id, num_workers);
    else prefix[0] = '\0';

    char buf[4096];
    int pos = 0;
    pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
        "================================================================================\n"
        "%s[t = %6.1f s = %5.2f min] UniqueSubspaces = %llu (DupSkip = %.2f%%, DedupSat = %llu, DistinctHeads = %u) | EvaluatedPairs = %llu (%.2f M/s = 2^%.2f /s)\n",
        prefix, elapsed_sec, elapsed_sec / 60.0, G.base_trails_solved, dup_pct,
        G.dedup_probe_saturated + G.head_dedup_saturated, total_heads_used,
        G.total_evaluated_pairs, p_rate / 1e6, (p_rate > 0.0 ? (log(p_rate) / log(2.0)) : 0.0));
    pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
        "%s  Pairs/Subspace = %.1f | R0_ge6 = %llu (exp %.1f) | R0_cap_zero(2^-%d) = %llu (%s) | P(R3_diag) = %s\n",
        prefix, (G.base_trails_solved ? pairs / (double)G.base_trails_solved : 0.0),
        G.r0_pass_ge6, pairs * (1.0 + 3.0 * hw_a + 4.5 * hw_a * (hw_a - 1)) * ldexp(1.0, -2 * hw_a), 2 * hw_a, G.r0_cap_zero, r0_emp_str, r3_emp_str);
    pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
        "%s  [Strict dS_init=0 Post-p5 Cap] R0_R3_Trail(2^-%d)=%llu (exp %.1f) | Cap240b=%llu | Cap248b=%llu | Cap252b=%llu | FULL_256b=%llu\n",
        prefix, 2 * hw_a + 10, G.r0_r3_trail_hits, pairs * ldexp(1.0, -(2 * hw_a + 10)),
        G.strict_cap_240b, G.strict_cap_248b, G.strict_cap_252b, G.tier5_full_256b_sfs);
    pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
        "%s  [Relaxed State & Near-SFS]     NearCap_Both248b=%llu | FullDigest_5/8=%llu | FullDigest_6/8=%llu\n",
        prefix, G.near_cap_both_248b, G.full_digest_near_sfs_5, G.full_digest_near_sfs_6);

    if (p_rate > 0.0) {
        double hrs_1gpu_63 = (target_pairs / p_rate) / 3600.0;
        double hrs_ngpu_63 = hrs_1gpu_63 / (double)fleet_gpus;
        double hrs_ngpu_95 = hrs_ngpu_63 * 2.995732;
        pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "%s  >>> MODEL-BASED ETA (Heuristic Fixed-Trail 2^-%d/pair, Poisson approx assuming independent pairs):\n"
            "%s      1 x Device (63%% Poisson): %.2f hours | %d x Device (63%% Poisson): %.2f hours | %d x Device (95%% = 3x): %.2f hours\n",
            prefix, 2 * hw_a + 28, prefix, hrs_1gpu_63, fleet_gpus, hrs_ngpu_63, fleet_gpus, hrs_ngpu_95);
    }
    fwrite(buf, 1, (size_t)pos, stdout);
    fflush(stdout);

    return drain_and_verify_samples(
        G, elapsed_sec, worker_id, sol_prefix, run_id, pt, out_rejected_winner);
}

#ifdef __CUDACC__
// Batch-boundary soft-budget GPU Rich-Head harvest with immutable per-launch seed snapshot (R03) & CUDA error check (F06)
static u32 run_gpu_harvest_step(
    int grid_blocks, int warps_per_block, size_t harvest_smem,
    ConstTables* d_tbl, GlobalStats* d_stats, u64* d_dedup, u64 dedup_mask,
    u64* d_seed_a, u32* d_harvest_counter,
    u32 cur_cnt, u32 target_stop, int hw_a, int harvest_max_rows,
    int worker_id, int num_workers, u64 worker_salt, u32& harvest_epoch,
    double soft_max_wall_sec, bool& out_cuda_ok)
{
    out_cuda_ok = true;
    double t0 = now_sec();
    while (cur_cnt < target_stop) {
        harvest_epoch++;
        u64 hseed = (0xbb67ae8584caa73bULL ^ worker_salt) + (u64)harvest_epoch * 0x9e3779b97f4a7c15ULL;

        // R03: Snapshot committed `heads[0..snap_cnt-1].a` into dedicated read-only `d_seed_a` BEFORE launch,
        // and bound `launch_stop - cur_cnt <= ACTIVE_WINDOW_HEADS (256 < 512)` so write slots cannot wrap around!
        u32 snap_cnt = (cur_cnt < (u32)NUM_GOLDEN_HEADS) ? cur_cnt : (u32)NUM_GOLDEN_HEADS;
        u32 step_cap = cur_cnt + (u32)ACTIVE_WINDOW_HEADS;
        u32 launch_stop = (target_stop < step_cap) ? target_stop : step_cap;

        if (snap_cnt > 0u) {
            snapshot_seed_a_kernel<<<1, 256>>>(d_tbl, d_seed_a, snap_cnt);
            cudaError_t es = cudaGetLastError();
            if (es != cudaSuccess) {
                fprintf(stderr, "CUDA Seed Snapshot Error [Worker %d]: %s\n", worker_id, cudaGetErrorString(es));
                out_cuda_ok = false;
                break;
            }
        }

        harvest_heads_kernel<<<grid_blocks, (u32)(warps_per_block * 32), harvest_smem>>>(
            d_tbl, d_stats, d_dedup, dedup_mask, d_seed_a, snap_cnt, d_harvest_counter,
            launch_stop, hw_a, harvest_max_rows,
            worker_id, num_workers, hseed, 20, 850);
        cudaError_t e1 = cudaGetLastError();
        cudaError_t e2 = cudaDeviceSynchronize();
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            cudaError_t err = (e1 != cudaSuccess) ? e1 : e2;
            fprintf(stderr, "CUDA Harvest Error [Worker %d] at epoch %u: %s\n",
                    worker_id, harvest_epoch, cudaGetErrorString(err));
            printf("CUDA Harvest Error [Worker %d] at epoch %u: %s\n",
                   worker_id, harvest_epoch, cudaGetErrorString(err));
            fflush(stdout);
            out_cuda_ok = false;
            break;
        }
        cudaError_t e3 = cudaMemcpy(&cur_cnt, d_harvest_counter, sizeof(u32), cudaMemcpyDeviceToHost);
        if (e3 != cudaSuccess) {
            fprintf(stderr, "CUDA Harvest Memcpy Error [Worker %d]: %s\n", worker_id, cudaGetErrorString(e3));
            out_cuda_ok = false;
            break;
        }
        if (cur_cnt > launch_stop) {
            cur_cnt = launch_stop;
            cudaError_t e4 = cudaMemcpy(d_harvest_counter, &cur_cnt, sizeof(u32), cudaMemcpyHostToDevice);
            if (e4 != cudaSuccess) {
                fprintf(stderr, "CUDA Harvest Clamp Memcpy Error [Worker %d]: %s\n", worker_id, cudaGetErrorString(e4));
                out_cuda_ok = false;
                break;
            }
        }
        if ((now_sec() - t0) >= soft_max_wall_sec) break;
    }
    return cur_cnt;
}
#else
// Conditional identity-checked winner cleanup + snapshot invalidation preventing stale-snap double clear (V7-D)
static void clear_rejected_winner_if_same_cpu(
    GlobalStats& shared_stats, pthread_mutex_t* mtx, const HitExample& rejected_cand)
{
    pthread_mutex_lock(mtx);
    if (shared_stats.has_strict_winner > 0u &&
        same_hit_example(shared_stats.strict_winner, rejected_cand))
    {
        memset(&shared_stats.strict_winner, 0, sizeof(HitExample));
        shared_stats.has_strict_winner = 0u;
    }
    pthread_mutex_unlock(mtx);
}

template <typename HookFn>
static bool cpu_monitor_step(
    GlobalStats& h_stats, pthread_mutex_t* mtx, std::atomic<bool>& stop_flag,
    double el, double run_seconds, double report_interval, double& last_report,
    int hw_a, u32 distinct_init_heads, int worker_id, int num_workers,
    const char* sol_prefix, const char* run_id_buf, PublishTracker& pt,
    HookFn post_first_drain_hook)
{
    pthread_mutex_lock(mtx);
    GlobalStats snap = h_stats;
    pthread_mutex_unlock(mtx);

    if ((snap.has_strict_winner > 0u && !pt.solution_saved) || (pt.solution_saved && !pt.done_published)) {
        HitExample snap_win = snap.strict_winner;
        bool rejected_win = false;
        drain_and_verify_samples(snap, el, worker_id, sol_prefix, run_id_buf, pt, rejected_win);
        if (rejected_win) {
            clear_rejected_winner_if_same_cpu(h_stats, mtx, snap_win);
            snap.has_strict_winner = 0u;
            memset(&snap.strict_winner, 0, sizeof(HitExample));
        }
    }

    post_first_drain_hook();

    bool peer_solved = check_peer_done_for_run(sol_prefix, run_id_buf);
    if (el >= run_seconds || pt.solution_saved || peer_solved) {
        stop_flag.store(true, std::memory_order_relaxed);
        return true;
    }
    if ((el - last_report) >= report_interval) {
        HitExample snap_win = snap.strict_winner;
        bool rejected_win = false;
        print_report(snap, el, hw_a, distinct_init_heads, worker_id, num_workers,
                     sol_prefix, run_id_buf, pt, rejected_win);
        if (pt.solution_saved) {
            stop_flag.store(true, std::memory_order_relaxed);
            return true;
        }
        if (rejected_win) {
            clear_rejected_winner_if_same_cpu(h_stats, mtx, snap_win);
            snap.has_strict_winner = 0u;
            memset(&snap.strict_winner, 0, sizeof(HitExample));
        }
        last_report = el;
    }
    return false;
}
#endif

// Strict numeric CLI / env parsers rejecting NaN, Inf, empty strings, trailing garbage, and overflow (R05)
static bool parse_strict_double(const char* opt_name, const char* s, double* out_val) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "Parameter Error: %s requires a non-empty finite floating-point value.\n", opt_name);
        return false;
    }
    for (const char* p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
            fprintf(stderr, "Parameter Error: whitespace not allowed in numeric value for %s: '%s'\n", opt_name, s);
            return false;
        }
    }
    char* endp = NULL;
    errno = 0;
    double v = strtod(s, &endp);
    if (errno != 0 || endp == s || *endp != '\0' || !std::isfinite(v)) {
        fprintf(stderr, "Parameter Error: invalid or non-finite floating-point value for %s: '%s'\n", opt_name, s);
        return false;
    }
    *out_val = v;
    return true;
}

static bool parse_strict_int(const char* opt_name, const char* s, int* out_val) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "Parameter Error: %s requires a non-empty integer.\n", opt_name);
        return false;
    }
    for (const char* p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
            fprintf(stderr, "Parameter Error: whitespace not allowed in integer for %s: '%s'\n", opt_name, s);
            return false;
        }
    }
    char* endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < (long)INT_MIN || v > (long)INT_MAX) {
        fprintf(stderr, "Parameter Error: invalid integer for %s: '%s'\n", opt_name, s);
        return false;
    }
    *out_val = (int)v;
    return true;
}

static bool parse_strict_u64(const char* opt_name, const char* s, u64* out_val) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        fprintf(stderr, "Parameter Error: %s requires a non-negative 64-bit integer.\n", opt_name);
        return false;
    }
    for (const char* p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
            fprintf(stderr, "Parameter Error: whitespace not allowed in integer for %s: '%s'\n", opt_name, s);
            return false;
        }
    }
    char* endp = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &endp, 0);
    if (errno != 0 || endp == s || *endp != '\0') {
        fprintf(stderr, "Parameter Error: invalid 64-bit integer for %s: '%s'\n", opt_name, s);
        return false;
    }
    *out_val = (u64)v;
    return true;
}

// Unified run_id validator for BOTH CLI (--run-id) and environment (ASCON_RUN_ID / SLURM_*) preventing silent truncation (V7-B)
static bool parse_strict_run_id(const char* src_name, const char* s, char* out_buf, size_t out_cap) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "Parameter Error: %s must be non-empty.\n", src_name);
        return false;
    }
    size_t len = strlen(s);
    if (len >= out_cap) {
        fprintf(stderr, "Parameter Error: %s exceeds %zu bytes (got %zu bytes).\n", src_name, out_cap - 1u, len);
        return false;
    }
    for (size_t k = 0; k < len; ++k) {
        unsigned char ch = (unsigned char)s[k];
        if (ch == '/' || ch == '\\' || ch < 0x20u || ch == 0x7fu) {
            fprintf(stderr, "Parameter Error: %s contains invalid path/control character.\n", src_name);
            return false;
        }
    }
    memcpy(out_buf, s, len + 1u);
    return true;
}

static bool validate_strict_sol_prefix(const char* opt_name, const char* s) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "Parameter Error: %s must be non-empty.\n", opt_name);
        return false;
    }
    size_t len = strlen(s);
    if (len > (size_t)MAX_SOL_PREFIX_LEN) {
        fprintf(stderr, "Parameter Error: %s exceeds %d bytes (got %zu bytes).\n", opt_name, MAX_SOL_PREFIX_LEN, len);
        return false;
    }
    for (size_t k = 0; k < len; ++k) {
        unsigned char ch = (unsigned char)s[k];
        if (ch < 0x20u || ch == 0x7fu) {
            fprintf(stderr, "Parameter Error: %s contains control characters.\n", opt_name);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    double run_seconds = 1800.0;     // Default: 30 minutes
    double report_interval = 180.0;  // Default: report every 3 minutes (180 s)
    int hw_a = 8;
    int max_rows = 317;              // Exact linear rows <= 317 (= v5 fast_leq <= 322) (F07)
    int pol_steps = 5200;            // Deep-polishing steps down to <= 309 exact rows
    int worker_id = 0;
    int num_workers = 1;
    int refresh_step_in = 64;
    double dup_thresh = 0.55;
    bool custom_seed_set = false;
    u64 custom_seed = 0ULL;
    const char* sol_prefix = "ascon5r_FULL256_SOLUTION";
    char run_id_buf[MAX_RUN_ID_LEN + 1];
    run_id_buf[0] = '\0';

    const char* env_w = getenv("WORKER_ID");
    if (!env_w) env_w = getenv("SLURM_ARRAY_TASK_ID");
    if (!env_w) env_w = getenv("SLURM_PROCID");
    if (!env_w) env_w = getenv("SLURM_LOCALID");
    if (env_w && env_w[0] != '\0') {
        if (!parse_strict_int("env WORKER_ID", env_w, &worker_id)) return 2;
    }

    const char* env_nw = getenv("NUM_WORKERS");
    if (!env_nw) env_nw = getenv("SLURM_ARRAY_TASK_COUNT");
    if (!env_nw) env_nw = getenv("SLURM_NTASKS");
    if (env_nw && env_nw[0] != '\0') {
        if (!parse_strict_int("env NUM_WORKERS", env_nw, &num_workers)) return 2;
    }

    const char* env_ascon_rid = getenv("ASCON_RUN_ID");
    if (env_ascon_rid != NULL) {
        if (!parse_strict_run_id("env ASCON_RUN_ID", env_ascon_rid, run_id_buf, sizeof(run_id_buf))) return 2;
    } else {
        const char* env_slurm_rid = getenv("SLURM_ARRAY_JOB_ID");
        const char* env_slurm_name = "env SLURM_ARRAY_JOB_ID";
        if (!env_slurm_rid) {
            env_slurm_rid = getenv("SLURM_JOB_ID");
            env_slurm_name = "env SLURM_JOB_ID";
        }
        if (env_slurm_rid && env_slurm_rid[0] != '\0') {
            if (!parse_strict_run_id(env_slurm_name, env_slurm_rid, run_id_buf, sizeof(run_id_buf))) return 2;
        }
    }

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--minutes") == 0 && i + 1 < argc) {
            double v = 0.0;
            if (!parse_strict_double("--minutes", argv[++i], &v)) return 2;
            run_seconds = v * 60.0;
        } else if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            if (!parse_strict_double("--seconds", argv[++i], &run_seconds)) return 2;
        } else if (strcmp(argv[i], "--report-min") == 0 && i + 1 < argc) {
            double v = 0.0;
            if (!parse_strict_double("--report-min", argv[++i], &v)) return 2;
            report_interval = v * 60.0;
        } else if (strcmp(argv[i], "--report-sec") == 0 && i + 1 < argc) {
            if (!parse_strict_double("--report-sec", argv[++i], &report_interval)) return 2;
        } else if (strcmp(argv[i], "--worker") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--worker", argv[++i], &worker_id)) return 2;
        } else if (strcmp(argv[i], "--num-workers") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--num-workers", argv[++i], &num_workers)) return 2;
        } else if (strcmp(argv[i], "--run-id") == 0 && i + 1 < argc) {
            if (!parse_strict_run_id("--run-id", argv[++i], run_id_buf, sizeof(run_id_buf))) return 2;
        } else if (strcmp(argv[i], "--max-rows") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--max-rows", argv[++i], &max_rows)) return 2;
        } else if (strcmp(argv[i], "--max-leq") == 0 && i + 1 < argc) {
            int legacy_leq = 0;
            if (!parse_strict_int("--max-leq", argv[++i], &legacy_leq)) return 2;
            // V7-C: Widen to 64-bit signed before subtracting 5 to prevent signed overflow UB on INT_MIN..INT_MIN+4
            long long rows = (long long)legacy_leq - 5LL;
            if (rows < 311LL) rows = 311LL;
            if (rows > 325LL) rows = 325LL;
            max_rows = (int)rows;
        } else if (strcmp(argv[i], "--pol-steps") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--pol-steps", argv[++i], &pol_steps)) return 2;
        } else if (strcmp(argv[i], "--refresh-step") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--refresh-step", argv[++i], &refresh_step_in)) return 2;
        } else if (strcmp(argv[i], "--dup-thresh") == 0 && i + 1 < argc) {
            if (!parse_strict_double("--dup-thresh", argv[++i], &dup_thresh)) return 2;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_strict_u64("--seed", argv[++i], &custom_seed)) return 2;
            custom_seed_set = true;
        } else if (strcmp(argv[i], "--sol-prefix") == 0 && i + 1 < argc) {
            sol_prefix = argv[++i];
            if (!validate_strict_sol_prefix("--sol-prefix", sol_prefix)) return 2;
        } else if (strcmp(argv[i], "--hwa") == 0 && i + 1 < argc) {
            if (!parse_strict_int("--hwa", argv[++i], &hw_a)) return 2;
        } else {
            fprintf(stderr, "Unknown or incomplete argument: '%s'\n", argv[i]);
            return 2;
        }
    }

    // Strict CLI parameter validation (F06 + R05)
    if (hw_a < 7 || hw_a > 12) {
        fprintf(stderr, "Parameter Error: --hwa %d is outside the WalkSAT-feasible SFS connector range [7, 12] (default: 8).\n", hw_a);
        return 2;
    }
    if (num_workers < 1 || num_workers > 1024) {
        fprintf(stderr, "Parameter Error: --num-workers %d must be in [1, 1024].\n", num_workers);
        return 2;
    }
    if (worker_id < 0 || worker_id >= num_workers) {
        fprintf(stderr, "Parameter Error: --worker %d must be in [0, num-workers=%d).\n", worker_id, num_workers);
        return 2;
    }
    if (!std::isfinite(run_seconds) || run_seconds <= 0.0 || run_seconds > 3.1536e9) {
        fprintf(stderr, "Parameter Error: run duration must be finite and in (0, 3.1536e9] s (got %.6g s).\n", run_seconds);
        return 2;
    }
    if (!std::isfinite(report_interval) || report_interval <= 0.0 || report_interval > 3.1536e9) {
        fprintf(stderr, "Parameter Error: report interval must be finite and positive (got %.6g s).\n", report_interval);
        return 2;
    }
    if (!std::isfinite(dup_thresh) || dup_thresh <= 0.0 || dup_thresh > 1.0) {
        fprintf(stderr, "Parameter Error: --dup-thresh must be finite and in (0, 1] (got %.6g).\n", dup_thresh);
        return 2;
    }
    if (pol_steps <= 0 || refresh_step_in <= 0) {
        fprintf(stderr, "Parameter Error: --pol-steps (%d) and --refresh-step (%d) must be positive.\n", pol_steps, refresh_step_in);
        return 2;
    }

    if (run_id_buf[0] == '\0') {
        snprintf(run_id_buf, sizeof(run_id_buf), "local_%llu_p%d", (u64)now_sec(), (int)getpid());
    }
    if (max_rows < 311) max_rows = 311;
    if (max_rows > 325) max_rows = 325;
    if (pol_steps < 1000) pol_steps = 1000;
    u32 refresh_step = (u32)refresh_step_in;
    if (refresh_step < 16u) refresh_step = 16u;
    if (refresh_step > (u32)ACTIVE_WINDOW_HEADS) refresh_step = (u32)ACTIVE_WINDOW_HEADS;
    if (dup_thresh < 0.15) dup_thresh = 0.15;
    if (dup_thresh > 0.90) dup_thresh = 0.90;
    if (report_interval < 0.5) report_interval = 0.5;

    // Fast startup exit if a peer in the SAME `run_id` already persisted a verified collision (F01)
    if (check_peer_done_for_run(sol_prefix, run_id_buf)) {
        printf("[Worker %d/%d | Run %s] Verified DONE flag already present for this run_id; exiting cleanly.\n",
               worker_id, num_workers, run_id_buf);
        return 0;
    }

    u64 salt_state = custom_seed_set
        ? (custom_seed ^ ((u64)(worker_id + 1) * 0x9e3779b97f4a7c15ULL))
        : ((u64)worker_id * 0xd1b54a32d192ed03ULL);
    u64 worker_salt = (worker_id == 0 && !custom_seed_set) ? 0ULL : splitmix64(salt_state);

    static ConstTables host_tbl;
    std::vector<u64> reserved_sigs;
    int distinct_init_heads = init_host_tables(host_tbl, hw_a, worker_id, num_workers, worker_salt, reserved_sigs);
    if (distinct_init_heads <= 0) {
        fprintf(stderr, "Initialization Error [Worker %d/%d]: failed to construct feasible GoldenHeads for --hwa %d within bounded budget.\n",
                worker_id, num_workers, hw_a);
        return 1;
    }

    printf("=== 5-Round Ascon-Hash256 SFS Rich-Head Deep-Polish Search v8 (Worker %d/%d, RunID=%s, hw(a)=%d) ===\n",
           worker_id, num_workers, run_id_buf, hw_a);
    printf("Config: SoftDuration = %.1f min (%.0f s) | Report = %.1f min | MaxRows = %d (PolSteps = %d) | RefreshStep = %u @ Dup > %.0f%% (HarvestSoftBudget <= 4.5s) | SeedHeads = %d\n",
           run_seconds / 60.0, run_seconds, report_interval / 60.0,
           max_rows, pol_steps, refresh_step, dup_thresh * 100.0, distinct_init_heads);
    fflush(stdout);

#ifdef __CUDACC__
    #define CUDA_CHECK(call) do { \
        cudaError_t err__ = (call); \
        if (err__ != cudaSuccess) { \
            fprintf(stderr, "CUDA Error [Worker %d] at %s:%d -> %s\n", worker_id, __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1; \
        } \
    } while (0)

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    int dev_id = (dev_count > 1) ? (worker_id % dev_count) : 0;
    CUDA_CHECK(cudaSetDevice(dev_id));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    int max_optin_smem = 0, max_sm_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_sm_smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev_id));
    if (max_optin_smem <= 0) max_optin_smem = (int)prop.sharedMemPerBlock;
    if (max_sm_smem <= 0) max_sm_smem = (int)prop.sharedMemPerMultiprocessor;

    int warps_per_block = ((size_t)max_optin_smem >= 4u * sizeof(WarpShared)) ? 4 : 2;
    size_t bench_smem   = (size_t)warps_per_block * sizeof(WarpShared);
    size_t harvest_smem = (size_t)warps_per_block * sizeof(HarvestWarpShared);
    if ((int)bench_smem > (int)prop.sharedMemPerBlock) {
        CUDA_CHECK(cudaFuncSetAttribute((const void*)sfs_bench_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bench_smem));
    }
    if ((int)harvest_smem > (int)prop.sharedMemPerBlock) {
        CUDA_CHECK(cudaFuncSetAttribute((const void*)harvest_heads_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)harvest_smem));
    }

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    u64 dedup_slots = DEFAULT_DEDUP_SLOTS;
    while (dedup_slots > (1ULL << 22) && (size_t)dedup_slots * sizeof(u64) > free_mem / 2u) {
        dedup_slots >>= 1;
    }
    u64 dedup_mask = dedup_slots - 1ULL;

    int blocks_per_sm = ((size_t)max_sm_smem >= 2u * bench_smem + 2048u) ? 2 : 1;
    int grid_blocks = prop.multiProcessorCount * blocks_per_sm;
    printf("[Worker %d] GPU #%d: %s (%d SMs) | Grid: %d blocks x %d warps = %d warps | DedupTable: %llu MB (2^%d slots, %d-probe non-evicting)\n",
           worker_id, dev_id, prop.name, prop.multiProcessorCount, grid_blocks, warps_per_block,
           grid_blocks * warps_per_block, (dedup_slots * sizeof(u64)) >> 20, popc64(dedup_mask), DEDUP_PROBE_LEN);
    fflush(stdout);

    CUDA_CHECK(cudaMemcpyToSymbol(d_bad_anf, host_tbl.bad_anf, sizeof(host_tbl.bad_anf)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_w3_anf,  host_tbl.w3_anf,  sizeof(host_tbl.w3_anf)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_w4_anf,  host_tbl.w4_anf,  sizeof(host_tbl.w4_anf)));

    ConstTables* d_tbl = NULL;
    GlobalStats* d_stats = NULL;
    u64* d_dedup = NULL;
    u64* d_seed_a = NULL;
    u32* d_harvest_counter = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_tbl, sizeof(ConstTables)));
    CUDA_CHECK(cudaMalloc((void**)&d_stats, sizeof(GlobalStats)));
    CUDA_CHECK(cudaMalloc((void**)&d_dedup, (size_t)dedup_slots * sizeof(u64)));
    CUDA_CHECK(cudaMalloc((void**)&d_seed_a, (size_t)NUM_GOLDEN_HEADS * sizeof(u64)));
    CUDA_CHECK(cudaMalloc((void**)&d_harvest_counter, sizeof(u32)));

    CUDA_CHECK(cudaMemcpy(d_tbl, &host_tbl, sizeof(ConstTables), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_stats, 0, sizeof(GlobalStats)));
    CUDA_CHECK(cudaMemset(d_dedup, 0, (size_t)dedup_slots * sizeof(u64)));
    CUDA_CHECK(cudaMemset(d_seed_a, 0, (size_t)NUM_GOLDEN_HEADS * sizeof(u64)));

    // Reserve ALL 32 preset signatures using linear probing so no worker's harvester rediscovers another worker's preset
    for (size_t i = 0; i < reserved_sigs.size(); ++i) {
        u64 hsig = reserved_sigs[i];
        u64 base_slot = hsig & dedup_mask;
        for (int probe = 0; probe < DEDUP_PROBE_LEN; ++probe) {
            size_t slot = (size_t)((base_slot + (u64)probe) & dedup_mask);
            u64 cur_val = 0ULL;
            CUDA_CHECK(cudaMemcpy(&cur_val, &d_dedup[slot], sizeof(u64), cudaMemcpyDeviceToHost));
            if (cur_val == hsig) break;
            if (cur_val == 0ULL) {
                CUDA_CHECK(cudaMemcpy(&d_dedup[slot], &hsig, sizeof(u64), cudaMemcpyHostToDevice));
                break;
            }
        }
    }

    u32 h_harvest_cnt = (u32)distinct_init_heads;
    CUDA_CHECK(cudaMemcpy(d_harvest_counter, &h_harvest_cnt, sizeof(u32), cudaMemcpyHostToDevice));

    double t_start = now_sec();
    u32 harvest_epoch = 0;
    u32 init_target = (run_seconds < 60.0) ? 32u : 96u;
    if (h_harvest_cnt < init_target) {
        double init_soft_budget = (run_seconds * 0.08 < 4.5) ? (run_seconds * 0.08) : 4.5;
        if (init_soft_budget < 1.0) init_soft_budget = 1.0;
        bool harv_ok = true;
        h_harvest_cnt = run_gpu_harvest_step(
            grid_blocks, warps_per_block, harvest_smem,
            d_tbl, d_stats, d_dedup, dedup_mask, d_seed_a, d_harvest_counter,
            h_harvest_cnt, init_target, hw_a, max_rows,
            worker_id, num_workers, worker_salt, harvest_epoch, init_soft_budget, harv_ok);
        if (!harv_ok) {
            cudaFree(d_harvest_counter); cudaFree(d_seed_a); cudaFree(d_dedup); cudaFree(d_tbl); cudaFree(d_stats);
            return 1;
        }
    }
    u32 active_count = (h_harvest_cnt > (u32)ACTIVE_WINDOW_HEADS) ? (u32)ACTIVE_WINDOW_HEADS : h_harvest_cnt;
    if (active_count == 0u) active_count = 1u;
    u32 active_start = h_harvest_cnt - active_count;

    double last_report = 0.0;
    bool warmup_reported = false;
    u32 batch_idx = 0;
    u32 batches_in_window = 0;
    u64 prev_probed = 0, prev_dup = 0, prev_sat = 0;
    PublishTracker pt;
    init_publish_tracker(pt);
    GlobalStats h_stats;
    int exit_code = 0;

    while (1) {
        u64 bseed = (0x243f6a8885a308d3ULL ^ worker_salt) + (u64)batch_idx * 0x9e3779b97f4a7c15ULL;
        sfs_bench_kernel<<<grid_blocks, (u32)(warps_per_block * 32), bench_smem>>>(
            d_tbl, d_stats, d_dedup, dedup_mask,
            bseed, batch_idx, active_start, active_count, 2, pol_steps, max_rows);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        batch_idx++;
        batches_in_window++;

        CUDA_CHECK(cudaMemcpy(&h_stats, d_stats, sizeof(GlobalStats), cudaMemcpyDeviceToHost));
        u64 d_probed = h_stats.unique_subspaces_probed - prev_probed;
        u64 d_dup    = h_stats.dup_trails_skipped - prev_dup;
        u64 d_sat    = h_stats.dedup_probe_saturated - prev_sat;
        prev_probed  = h_stats.unique_subspaces_probed;
        prev_dup     = h_stats.dup_trails_skipped;
        prev_sat     = h_stats.dedup_probe_saturated;

        double el_now = now_sec() - t_start;
        u64 d_tot = d_probed + d_dup + d_sat;
        double marginal_dup_pressure = (d_tot > 0ULL) ? ((double)(d_dup + d_sat) / (double)d_tot) : 0.0;

        // If device claimed a strict_winner, verify on host BEFORE stopping or suppressing harvest (F01 + R06)!
        if (h_stats.has_strict_winner > 0u && !pt.solution_saved) {
            bool rejected_win = false;
            double el_chk = now_sec() - t_start;
            print_report(h_stats, el_chk, hw_a, h_harvest_cnt, worker_id, num_workers,
                         sol_prefix, run_id_buf, pt, rejected_win);
            last_report = el_chk;
            if (rejected_win) {
                CUDA_CHECK(cudaMemset(&d_stats->strict_winner, 0, sizeof(HitExample)));
                CUDA_CHECK(cudaMemset(&d_stats->has_strict_winner, 0, sizeof(u32)));
                h_stats.has_strict_winner = 0u;
            }
            if (pt.solution_saved) break;
        }

        if (batches_in_window >= 6u && marginal_dup_pressure >= dup_thresh &&
            (el_now + 3.0) < run_seconds && !pt.solution_saved)
        {
            u32 target_stop = h_harvest_cnt + refresh_step;
            double step_soft_budget = (run_seconds - el_now) * 0.15;
            if (step_soft_budget > 4.5) step_soft_budget = 4.5;
            if (step_soft_budget >= 0.5) {
                bool harv_ok = true;
                h_harvest_cnt = run_gpu_harvest_step(
                    grid_blocks, warps_per_block, harvest_smem,
                    d_tbl, d_stats, d_dedup, dedup_mask, d_seed_a, d_harvest_counter,
                    h_harvest_cnt, target_stop, hw_a, max_rows,
                    worker_id, num_workers, worker_salt, harvest_epoch, step_soft_budget, harv_ok);
                if (!harv_ok) { exit_code = 1; break; }
                active_count = (h_harvest_cnt > (u32)ACTIVE_WINDOW_HEADS) ? (u32)ACTIVE_WINDOW_HEADS : h_harvest_cnt;
                active_start = h_harvest_cnt - active_count;
                batches_in_window = 0;
            }
        }

        double el = now_sec() - t_start;
        bool peer_solved = false;
        if ((batch_idx & 7u) == 0u) {
            peer_solved = check_peer_done_for_run(sol_prefix, run_id_buf);
        }
        bool do_warmup = (!warmup_reported && el >= 15.0 && report_interval >= 30.0 && el + 15.0 < run_seconds);
        bool do_periodic = ((el - last_report) >= report_interval);
        bool do_time_up = (el >= run_seconds);

        if (do_warmup || do_periodic || do_time_up || peer_solved) {
            bool rejected_win = false;
            print_report(h_stats, el, hw_a, h_harvest_cnt, worker_id, num_workers,
                         sol_prefix, run_id_buf, pt, rejected_win);
            if (rejected_win) {
                CUDA_CHECK(cudaMemset(&d_stats->strict_winner, 0, sizeof(HitExample)));
                CUDA_CHECK(cudaMemset(&d_stats->has_strict_winner, 0, sizeof(u32)));
            }
            if (do_warmup) warmup_reported = true;
            if (do_periodic || do_time_up || peer_solved) last_report = el;
        }
        if (pt.solution_saved || peer_solved || do_time_up) break;
    }

    // R06: Bounded retry if solution was saved locally while transient filesystem issue blocked DONE rename
    if (pt.solution_saved && !pt.done_published) {
        retry_pending_done_publish(pt, sol_prefix, run_id_buf, worker_id);
    }

    cudaFree(d_harvest_counter);
    cudaFree(d_seed_a);
    cudaFree(d_dedup);
    cudaFree(d_tbl);
    cudaFree(d_stats);
    return exit_code;
#else
    GlobalStats h_stats;
    memset(&h_stats, 0, sizeof(h_stats));
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    std::set<u64> global_dedup;
    std::atomic<bool> stop_flag(false);
    double t_start = now_sec();
    const int n_threads = 8;
    pthread_t th[n_threads];
    CpuThreadArg args[n_threads];
    for (int t = 0; t < n_threads; ++t) {
        args[t].T = &host_tbl; args[t].G = &h_stats; args[t].mtx = &mtx;
        args[t].global_dedup = &global_dedup; args[t].stop_flag = &stop_flag;
        args[t].distinct_init_heads = distinct_init_heads;
        args[t].pol_steps = pol_steps; args[t].max_rows = max_rows;
        args[t].tid = t + worker_id * 64;
        pthread_create(&th[t], NULL, cpu_worker_entry, &args[t]);
    }

    double last_report = 0.0;
    PublishTracker pt;
    init_publish_tracker(pt);

    while (1) {
        sleep_ms_host(200);
        double el = now_sec() - t_start;
        if (cpu_monitor_step(h_stats, &mtx, stop_flag, el, run_seconds, report_interval, last_report,
                             hw_a, (u32)distinct_init_heads, worker_id, num_workers,
                             sol_prefix, run_id_buf, pt, [](){}))
        {
            break;
        }
    }

    // Join ALL worker threads BEFORE taking final snapshot & emitting final summary (F05 + R04)!
    for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
    double el_final = now_sec() - t_start;
    bool rejected_final = false;
    print_report(h_stats, el_final, hw_a, (u32)distinct_init_heads, worker_id, num_workers,
                 sol_prefix, run_id_buf, pt, rejected_final);

    if (pt.solution_saved && !pt.done_published) {
        retry_pending_done_publish(pt, sol_prefix, run_id_buf, worker_id);
    }
    return 0;
#endif
}
