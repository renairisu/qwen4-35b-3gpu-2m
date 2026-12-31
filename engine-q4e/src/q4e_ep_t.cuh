// q4e_ep_t.cuh: 404 Engine's optimized decoder (q4e_moe_t.cuh) for the expert-parallel MoE on three cards: each card's held picks
// (k_ep_pick: lsel / ln / lw) run at the expert's full FF (512), gate | up rows and down columns. Gate | up only here: the values
// are q4e_moe_t's (xp_get / xp_dec / xp_end), the same bits as k_moe_gu_t, with rows of a held pick 512 rather than 256.
// Blocks are assigned to the tokens in proportion to their work (ep_alloc): with 8 tokens and 2..5 held picks a card, equal blocks
// per token made a token with six picks 2.3 times slower than the average. Gate | up balances on ln[t]; down balances on its
// batches (a warp handles floor(8/ln[t]) row pairs at once, filling the eight 4-lane groups rather than using a quarter of them).
#pragma once
#include "q4e_moe_t.cuh"
#include "q4e_ep.cuh"

namespace q4e {

// weight of token t for the block split: rows for gate | up (ln[t]), rows per pick for down (ln[t]; its batches per pick
// have 2 R rows, so a token's total rows and blocks stay in proportion)
__device__ __forceinline__ int ep_weight(int n, bool down) {
    if (n <= 0) return 0;
    return n;
}
// token of block b of B: one block for every token that has work (down: every token, so ln == 0 still writes its zero rows), the
// remaining blocks split over the work in proportion. Deterministic on every card, no extra launch or memory. j: this block's
// place among the token's nb; false past the assigned blocks.
__device__ __forceinline__ bool ep_alloc(int b, const int* __restrict__ ln, int Tn, int B, bool down, int& tok, int& j, int& nb) {
    int act = 0, wsum = 0;
    for (int t = 0; t < Tn; ++t) {
        const int n = ln[t];
        if (!down && n <= 0) continue;
        ++act;
        wsum += ep_weight(n, down);
    }
    if (!act || b < 0 || b >= B) return false;
    const int rem = B - act;
    int prefix = 0, cum = 0;
    for (int t = 0; t < Tn; ++t) {
        const int n = ln[t];
        if (!down && n <= 0) continue;
        const int w = ep_weight(n, down);
        const int next = prefix + w;
        const int extra = wsum ? (rem * next) / wsum - (rem * prefix) / wsum : 0;
        prefix = next;
        const int nbi = 1 + extra;
        if (b < cum + nbi) {
            tok = t, j = b - cum, nb = nbi;
            return true;
        }
        cum += nbi;
    }
    return false;
}

template <int TY, bool I2 = false>
__global__ void __launch_bounds__(512) k_ep_gu_t(const uint8_t* G, const uint8_t* U, size_t rb, size_t eb, const int* __restrict__ lsel,
                                                 const int* __restrict__ ln, const float* __restrict__ x, float* __restrict__ h, int T, int inv, const int* __restrict__ pT) {
    static_assert(TY == T_Q4_K || TY == T_Q5_K, "k_ep_gu_t: Q4 or Q5 gate | up");
    constexpr int B = KSB<TY>::B, RB = (N / 256) * B, QO = B - 128;
    constexpr float XL = I2 ? XP_24 : XP_48, XH = TY == T_Q4_K ? XP_44 : XP_48;
    __shared__ __align__(16) float xs[32 * 68];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sb = lane >> 2, q = lane & 3;
    int t, j, nb;
    if (!ep_alloc(blockIdx.x, ln, pT[0], (int) gridDim.x, false, t, j, nb)) return;
    const int nheld = ln[t];
    const int NR = nheld * EP_FF;
    const int e8 = lsel[t * EP_K + min(tid & 7, nheld - 1)];   // lanes 0 .. 7 of every warp hold all the token's picks
    const uint8_t *gh = G + sb * B, *gn = gh + QO + 32 * q, *uh = U + sb * B, *un = uh + QO + 32 * q;
    KQ<TY> g, u;
    auto load = [&](int n, int e) {   // row n of the token's held picks
        const uint32_t o = (uint32_t) ((size_t) e * (uint32_t) eb + (uint32_t) (n & (EP_FF - 1)) * (uint32_t) rb);
        xp_get<TY>(gh + o, gn + o, g);
        xp_get<TY>(uh + o, un + o, u);
    };
    const float4 v4 = *(const float4*) (x + (size_t) t * N + 4 * tid);
    int n = j + warp * nb;
    const int e0 = __shfl_sync(0xffffffffu, e8, min(n >> 9, EP_K - 1));
    Q4E_ST(0);
    if (n < NR) load(n, e0);
    Q4E_ST(1);
    {
        const float s = tid & 8 ? XH : XL;
        *(float4*) (xs + 68 * (tid >> 4) + 4 * (tid & 15)) = make_float4(v4.x * s, v4.y * s, v4.z * s, v4.w * s);
    }
    __syncthreads();
    if (tid < 64) {   // the sums of 32 values each, in order (the mins'), times 2^24
        const float* p = xs + 68 * (tid >> 1) + 32 * (tid & 1);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
            const float4 z = *(const float4*) (p + l);
            a += z.x;
            a += z.y;
            a += z.z;
            a += z.w;
        }
        xs[68 * (tid >> 1) + 64 + (tid & 1)] = a * (tid & 1 ? XP_24 / XH : XP_24 / XL);
    }
    __syncthreads();
    Q4E_ST(2);
    const float* xq = xs + 68 * lane;
    const float s0 = xq[64], s1 = xq[65];
    const XpCut cut = xp_cut(q);
    const int q2 = 2 * q;
    const bool up = lane >= 16;
    while (n < NR) {
        const int row = n, jp = row >> 9, r = row & (EP_FF - 1);
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 xa = *(const float4*) (xq + 4 * i), xb = *(const float4*) (xq + 32 + 4 * i);
            float4 l, m;
            xp_dec<TY, I2>(g.w[i], TY == T_Q5_K ? g.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
            a0 = xp_mac(a0, l, xa), a1 = xp_mac(a1, m, xb);
            xp_dec<TY, I2>(u.w[i], TY == T_Q5_K ? u.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
            b0 = xp_mac(b0, l, xa), b1 = xp_mac(b1, m, xb);
        }
        const float ga = xp_end(g.hd, cut, a0, a1, s0, s1), ua = xp_end(u.hd, cut, b0, b1, s0, s1);
        float v = up ? ua : ga;
        v += __shfl_xor_sync(0xffffffffu, up ? ga : ua, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float out = __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane == 0) h[((size_t) t * EP_K + jp) * EP_FF + r] = silu(v) * out;
        n = row + 16 * nb;
        if (n < NR) load(n, __shfl_sync(0xffffffffu, e8, min(n >> 9, EP_K - 1)));
    }
    Q4E_ST(4);
}

// down: the expert-parallel down rows (full FF = 512: two 256-column superblocks a row) with 404 Engine's decoder (xp_row / xp_dec /
// xp_end). The padded Q6_K (224 bytes a superblock) and Q5_K (176 bytes) layouts in memory are read with the same offsets as 404's
// q6x / padded rows. A warp's eight 4-lane groups each hold one (row pair, pick): with n held picks a warp makes R = floor(8 / n)
// row pairs at once (n = 2: four pairs, n = 3: two, n >= 5: one), instead of using only n of the eight groups on one pair. The
// partial sums go through shared memory and lanes 0 .. 2R-1 add a row pair's n picks and four quarters in order.
template <bool Q6>
__global__ void __launch_bounds__(512) k_ep_down_t(const uint8_t* Dw, size_t rb_row, size_t eb, const int* __restrict__ lsel,
                                                   const float* __restrict__ lw, const int* __restrict__ ln, const float* __restrict__ h,
                                                   float* __restrict__ y, int T, int inv, const int* __restrict__ pT) {
    constexpr int TD = Q6 ? T_Q6_KX : T_Q5_K;
    constexpr int RB = KSB<TD>::B;   // 208 (Q6_KX's 208 bytes of a superblock) or 176 (Q5_K)
    constexpr int SB_ROWS = EP_FF / 256;   // 2 superblocks a row
    constexpr int NP = N / 2;
    constexpr float XL = XP_48, XH = XP_48;
    __shared__ __align__(16) float hs[SB_ROWS * 32 * 68];
    __shared__ float psum[16][32][2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, g = lane >> 2;
    int t, j, nb;
    if (!ep_alloc(blockIdx.x, ln, pT[0], (int) gridDim.x, true, t, j, nb)) return;
    const int nheld = ln[t];
    if (nheld <= 0) {   // no held picks: every output row of the token is zero (k_moe_down's sum)
        for (int r = warp; r < N; r += 16) y[(size_t) t * N + r] = 0.f;
        return;
    }
    // stage h[t][pick][512] for the held picks in the decoder's layout
    const int i4 = 4 * tid;
    const int pk = i4 >> 8, col = i4 & 255;
    const int piece = Q6 ? 4 * pk + 2 * ((i4 >> 7) & 1) + ((i4 >> 5) & 1) : (i4 >> 6);
    const int half = Q6 ? ((i4 >> 6) & 1) : ((i4 >> 5) & 1);
    if (pk < nheld) {
        const float s = half ? XH : XL;
#pragma unroll
        for (int sb = 0; sb < SB_ROWS; ++sb) {
            const float4 v = *(const float4*) (h + ((size_t) t * EP_K + pk) * EP_FF + sb * 256 + col);
            *(float4*) (hs + 68 * (32 * sb + piece) + 32 * half + (col & 31)) = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
        }
    }
    __syncthreads();
    if constexpr (!Q6) {   // Q5_K's mins: the sums of 32 values each half, times 2^24
        if (tid < 128) {
            const int sb = tid >> 6, e = tid & 63, pc = e >> 1, hf = e & 1;
            if (pc < 4 * nheld) {
                const float* p = hs + 68 * (32 * sb + pc) + 32 * hf;
                float a = 0.f;
#pragma unroll
                for (int l = 0; l < 32; l += 4) {
                    const float4 z = *(const float4*) (p + l);
                    a += z.x; a += z.y; a += z.z; a += z.w;
                }
                hs[68 * (32 * sb + pc) + 64 + hf] = a * (hf ? XP_24 / XH : XP_24 / XL);
            }
        }
        __syncthreads();
    }
    const int R = 8 / nheld;
    const int batches = NP / R;
    const bool active = g < R * nheld;
    const int rp = active ? g / nheld : 0;
    const int kpick = active ? g - rp * nheld : 0;
    const int e = active ? lsel[t * EP_K + kpick] : 0;
    const float wk = active ? lw[t * EP_K + kpick] : 0.f;
    const uint8_t* const ex = Dw + (size_t) e * eb;
    const XpCut cut = xp_cut(q);
    const int q2 = Q6 ? 2 * (q & 1) : 2 * q;
    const int lane_hi = Q6 ? 128 + 16 * (q & 2) : 0, lane_lo = Q6 ? 32 * q : 48 + 32 * q, lane_sv = 192 + 4 * (q & 2);
    const int pbase = 4 * kpick + q;
    for (int bi = j + warp * nb; bi < batches; bi += 16 * nb) {
        float vs[2] = {0.f, 0.f};
        if (active) {
            const int m = bi * R + rp;
#pragma unroll
            for (int sb = 0; sb < SB_ROWS; ++sb) {
                const uint8_t* base[2] = {ex + (size_t) (2 * m) * rb_row + (size_t) sb * (Q6 ? Q6K_SB : KSB<T_Q5_K>::B),
                                          ex + (size_t) (2 * m + 1) * rb_row + (size_t) sb * (Q6 ? Q6K_SB : KSB<T_Q5_K>::B)};
                XpRow<TD> c[2];
                uint32_t dd = 0;
                xp_row<TD, false>(base[0] + lane_lo, base[0] + lane_hi, Q6 ? base[0] + lane_sv : nullptr, c[0]);
                xp_row<TD, false>(base[1] + lane_lo, base[1] + lane_hi, Q6 ? base[1] + lane_sv : nullptr, c[1]);
                if constexpr (Q6) {
                    const uint32_t d0 = *(const uint16_t*) (base[0] + 208), d1 = *(const uint16_t*) (base[1] + 208);
                    dd = d0 | (d1 << 16);
                }
                const float* xq = hs + 68 * (32 * sb + pbase);
                const float s0 = Q6 ? 0.f : xq[64], s1 = Q6 ? 0.f : xq[65];
                float a[2][4] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 xa = *(const float4*) (xq + 4 * i), xb = *(const float4*) (xq + 32 + 4 * i);
                    const int z = Q6 ? i >> 2 : 0;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float4 l, f;
                        xp_dec<TD, false>(c[r].w[i], c[r].hh[i], q2, l, f);
                        a[r][z] = xp_mac(a[r][z], l, xa);
                        a[r][2 + z] = xp_mac(a[r][2 + z], f, xb);
                    }
                }
                float2 d2 = make_float2(0.f, 0.f);
                if constexpr (Q6) d2 = xp_h2(dd);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float v;
                    if constexpr (Q6) {
                        const uint32_t eB = __byte_perm(c[r].sv.x, c[r].sv.y, cut.pk) ^ 0x80808080u;
                        const float2 p = xp_h2b(eB & 0x00FF00FFu, 0x80808080u), n = xp_h2b((eB >> 8) & 0x00FF00FFu, 0x80808080u);
                        const float f = fmaf(n.y, a[r][3], fmaf(p.y, a[r][2], fmaf(p.x, a[r][0], __fmul_rn(n.x, a[r][1]))));
                        v = __fmul_rn(wk, __fmul_rn(r ? d2.y : d2.x, f));
                    } else {
                        v = __fmul_rn(wk, xp_end(c[r].hd, cut, a[r][0], a[r][2], s0, s1));
                    }
                    vs[r] += v;
                }
            }
        }
        psum[warp][lane][0] = vs[0];
        psum[warp][lane][1] = vs[1];
        __syncwarp();
        if (lane < 2 * R) {
            const int r = lane >> 1, row = lane & 1;
            float sum = 0.f;
            for (int kk = 0; kk < nheld; ++kk) {
                const int lb = 4 * (r * nheld + kk);
                sum += psum[warp][lb][row];
                sum += psum[warp][lb + 1][row];
                sum += psum[warp][lb + 2][row];
                sum += psum[warp][lb + 3][row];
            }
            const int m = bi * R + r;
            y[(size_t) t * N + 2 * m + row] = sum;
        }
        __syncwarp();
    }
}

}  // namespace q4e
