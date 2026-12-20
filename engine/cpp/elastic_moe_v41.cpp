// DeepSeek-V4.1-Flash Native C++/CUDA Multi-Thread Sparse MoE & Async Engram IOCP Orchestrator
//   - Locked V4.1 geometry: 40 MoE layers (L0..L39, 0 hash layers), 384 experts/layer, H=5120, I=2304
//   - Dual-ISA SIMD CPU Kernels: AVX-512 VNNI & Universal AVX2 (MXFP4 / Q3_G64 / Q2_G64 / Q2_G128)
//   - Live Elastic Routing + Async Lookahead NVMe Prefetcher (sqrt(softplus(x)) + bias)
//   - Zero-RAM Async Windows IOCP OVERLAPPED ReadFile Engram Fetcher (FP8-E4M3FN + UE8M0 -> BF16)
//
// Build (MSVC 2022 x64):
//   cl /nologo /LD /O2 /Oi /Ot /GL /EHsc /arch:AVX512 /DUSE_AVX512 elastic_moe_v41.cpp /Fe:..\bin\elastic_moe_v41_avx512.dll /link /LTCG
//   cl /nologo /LD /O2 /Oi /Ot /GL /EHsc /arch:AVX2                elastic_moe_v41.cpp /Fe:..\bin\elastic_moe_v41_avx2.dll   /link /LTCG

#define NOMINMAX
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <atomic>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <chrono>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#include <cpuid.h>
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif

static constexpr int D_HIDDEN          = 5120;
static constexpr int D_INTER           = 2304;
static constexpr int N_GRP64           = 80;    // 5120 / 64
static constexpr int N_GRP128          = 40;    // 5120 / 128
static constexpr int MAX_EXPERTS_L     = 384;
static constexpr int NUM_LAYERS_V41    = 40;    // L0..L39 (0 hash layers)
static constexpr int MAX_LAYERS_V10    = 64;    // Padded table capacity (>= NUM_LAYERS_V41)
static constexpr int P1_UNITS_PER_EXP  = D_INTER / 32; // 72 (32 rows/unit)
static constexpr float INV_D_INTER     = 1.0f / static_cast<float>(D_INTER);

// Native V4.1 MXFP4 offsets & strides (exact `dn_w_T` format, total = 18,800,640 B)
static constexpr int GU_STRIDE_B       = 2560;  // 5120 / 2
static constexpr int GU_STRIDE_S       = 160;   // 5120 / 32
static constexpr int X_HALF_STRIDE     = (D_HIDDEN / 2) + 16; // 2576 floats = 10,304 B (64B-aligned, 0 4K-aliasing across tokens!)
static constexpr int DN_STRIDE_B       = 1152;  // 2304 / 2
static constexpr int DN_STRIDE_S       = 72;    // 2304 / 32
static constexpr int DNT_STRIDE_B      = 2560;  // 5120 / 2
static constexpr int DNT_STRIDE_S      = 160;   // 5120 / 32
static constexpr size_t OFF_GU_W       = 0;
static constexpr size_t OFF_GU_S       = 11796480; // 4608 * 2560
static constexpr size_t OFF_DN_W       = 12533760; // 11796480 + 4608 * 160
static constexpr size_t OFF_DN_S       = 18432000; // 12533760 + 5120 * 1152
static constexpr size_t DN_W_BYTES     = 5898240ULL; // 2304 * 2560
static constexpr size_t DN_S_BYTES     = 368640ULL;  // 2304 * 160
static constexpr size_t MXFP4_EXP_BYTES = 18800640ULL;

// V4.1 Q2_G64 layout: 20 B / 64w -> 1600 B / row -> 3,686,400 B / mat -> 11,059,200 B / expert (2700 x 4KB)
static constexpr int Q2_GRP_BYTES      = 20;
static constexpr int Q2_ROW_BYTES      = N_GRP64 * Q2_GRP_BYTES;                    // 1600
static constexpr size_t Q2_MAT_BYTES   = static_cast<size_t>(D_INTER) * Q2_ROW_BYTES; // 3,686,400
static constexpr size_t Q2_OFF_GATE    = 0;
static constexpr size_t Q2_OFF_UP      = Q2_MAT_BYTES;
static constexpr size_t Q2_OFF_DNT     = 2 * Q2_MAT_BYTES;
static constexpr size_t Q2_EXP_BYTES   = 3 * Q2_MAT_BYTES;                          // 11,059,200

// V4.1 Q3_G64 layout: 28 B / 64w -> 2240 B / row -> 5,160,960 B / mat -> 15,482,880 B / expert (3780 x 4KB)
static constexpr int Q3_GRP_BYTES      = 28;
static constexpr int Q3_ROW_BYTES      = N_GRP64 * Q3_GRP_BYTES;                    // 2240
static constexpr size_t Q3_MAT_BYTES   = static_cast<size_t>(D_INTER) * Q3_ROW_BYTES; // 5,160,960
static constexpr size_t Q3_OFF_GATE    = 0;
static constexpr size_t Q3_OFF_UP      = Q3_MAT_BYTES;
static constexpr size_t Q3_OFF_DNT     = 2 * Q3_MAT_BYTES;
static constexpr size_t Q3_EXP_BYTES   = 3 * Q3_MAT_BYTES;                          // 15,482,880

// V4.1 Q2_G128 layout: 36 B / 128w -> 1440 B / row -> 3,317,760 B / mat -> 9,953,280 B / expert
static constexpr int Q2_128_GRP_BYTES  = 36;                                        // 4B (sc,mn fp16) + 32B (2x16B)
static constexpr int Q2_128_ROW_BYTES  = N_GRP128 * Q2_128_GRP_BYTES;               // 1440
static constexpr size_t Q2_128_MAT_BYTES = static_cast<size_t>(D_INTER) * Q2_128_ROW_BYTES; // 3,317,760
static constexpr size_t Q2_128_OFF_GATE  = 0;
static constexpr size_t Q2_128_OFF_UP    = Q2_128_MAT_BYTES;
static constexpr size_t Q2_128_OFF_DNT   = 2 * Q2_128_MAT_BYTES;
static constexpr size_t Q2_128_EXP_BYTES = 3 * Q2_128_MAT_BYTES;                    // 9,953,280

static constexpr uint8_t FMT_MXFP4          = 0;
static constexpr uint8_t FMT_Q3_G64         = 1;
static constexpr uint8_t FMT_Q2_G64         = 2;
static constexpr uint8_t FMT_Q2_G128        = 3;
static constexpr uint8_t FMT_MXFP4_RAW      = 4; // 100% bit-exact untouched official w1+w3+w2 MXFP4 (0 repack, 0 quant!)
static constexpr uint8_t FMT_MXFP4_EXACT_T  = 5; // 100% bit-exact lossless w2_T[2304,2560] + s2_T[72,5120] (0% quant!)
// Compacted Top-256 Q3_G64 periphery skeleton (256/2304 = 1/9 size, 420 x 4KB = 1.640625 MiB, zero re-quant!)
static constexpr int    Q3_K256_INTER       = 256;
static constexpr size_t Q3_K256_MAT_BYTES   = static_cast<size_t>(Q3_K256_INTER) * Q3_ROW_BYTES; // 573,440
static constexpr size_t Q3_K256_OFF_GATE    = 0;
static constexpr size_t Q3_K256_OFF_UP      = Q3_K256_MAT_BYTES;
static constexpr size_t Q3_K256_OFF_DNT     = 2 * Q3_K256_MAT_BYTES;
static constexpr size_t Q3_K256_EXP_BYTES   = 3 * Q3_K256_MAT_BYTES; // 1,720,320 (exact 1/9 of Q3_G64)
static constexpr uint8_t FMT_Q3_K256        = 6;

static constexpr int SEG_NORMAL   = 0;
static constexpr int SEG_PARALLEL = 1;

static constexpr int MAX_BATCH_S    = 256;
static constexpr int MAX_FUSED_S    = 8;
static constexpr int MAX_FUSED_U    = 64;
static constexpr int MASK_WORDS     = (MAX_BATCH_S + 63) / 64; // 4 x uint64 = 256 bits
static constexpr int MAX_THREADS    = 32;

// Runtime Kernel Mode:
//   0 = Exact FP32 baseline (for 1-command A/B ablation inside same DLL)
//   1 = 15-bit INT16 VPMADDWD Stage-1/2 (Q2_G64 + Q3_G64) + exact FP32 Stage-3 (`down_T`)
//   2 = 15-bit INT16 VPMADDWD on S=1 + exact FP32 on S>1
//   3 = Bit-Exact FP32 1-Global-Barrier Fused S=1 + Register-Tiled Fused S=2..8
static std::atomic<int> g_v19_q2_mode{1};
static std::atomic<int> g_v41_fused_batch{1};
static std::atomic<int> g_intra_layer_queue{1}; // 1 = RAM-First + Async-SSD Concurrent Queueing (default ON)

// Resident expert pointer & format lookup tables
static uint64_t g_expert_ptrs[MAX_LAYERS_V10][MAX_EXPERTS_L];
static uint8_t  g_expert_fmt[MAX_LAYERS_V10][MAX_EXPERTS_L];

// Strictly isolated periphery-skeleton lookup table (NEVER touched by Exact / Tier 1 / Tier 2 paths!)
static uint64_t g_periph_ptrs[MAX_LAYERS_V10][MAX_EXPERTS_L];
static std::atomic<int> g_periph_active{0};
static std::atomic<int> g_act_ema_active{0};
static uint8_t* g_act_ema = nullptr; // Lazy-allocated [MAX_LAYERS_V10 * MAX_EXPERTS_L * D_INTER] (~33.75 MiB)
static std::atomic<int64_t> g_periph_hits{0};

// Independent ablation mask vs orthogonal GPU hot-hub CPU-skip mask
static uint8_t g_ablate_mask[MAX_LAYERS_V10][MAX_EXPERTS_L];
static std::atomic<int> g_ablate_active{0};

static uint8_t g_gpu_hub_mask[MAX_LAYERS_V10][MAX_EXPERTS_L];
static int32_t g_gpu_hub_layer_cnt[MAX_LAYERS_V10];
static std::atomic<int> g_gpu_hub_active{0};

// Module: Dynamic CUDA Runtime API table & Native 40-Layer Execution Plan
struct V13CudaApi {
#ifdef _WIN32
    HMODULE hmod = nullptr;
#endif
    int (*graph_launch)(void*, void*) = nullptr;
    int (*event_record)(void*, void*) = nullptr;
    int (*stream_wait_event)(void*, void*, unsigned int) = nullptr;
    int (*stream_query)(void*) = nullptr;
    int (*event_query)(void*) = nullptr;
    int (*event_sync)(void*) = nullptr;
    int (*stream_sync)(void*) = nullptr;
    int (*memcpy_async)(void*, const void*, size_t, int, void*) = nullptr;
    bool ready = false;
};
static V13CudaApi g_cuda;

struct V13SegmentDesc {
    int   layer_idx;
    int   is_hash;
    int   seg_type;       // 0 = SEG_NORMAL, 1 = SEG_PARALLEL (g_par_prep + g_par_attn_shared on def_s!)
    int   k_raw;
    int   k_min;
    int   k_max;
    float r_scale;
    float swiglu_limit;
    float beta_r_s1;
    float beta_r_s2;
    void* g_chain_exec;
    void* g_shared_exec;
};

// Module:A: Predicted expert IDs for zero-loss L3 cache pre-warm
static int32_t g_prev_eids[MAX_LAYERS_V10][8];
static int32_t g_prev_k[MAX_LAYERS_V10];
static int32_t g_hash_hint_eids[3][8];
static int32_t g_hash_hint_k[3] = {0, 0, 0};

struct V13Plan {
    int   n_segs = 0;
    void* def_stream = nullptr;
    void* sh_stream = nullptr;
    void* ev_d2h = nullptr;
    void* ev_sh_done = nullptr;
    void* ev_tail = nullptr;
    void* g_tail_exec = nullptr;
    const void*    x_host_ptr = nullptr;
    const int32_t* idx_host_ptr = nullptr;
    const float*   sc_host_ptr = nullptr;
    void*          out_host_ptr = nullptr;
    void*          mlp_gpu_ptr = nullptr;
    volatile int32_t* flag_host_ptr = nullptr;
    V13SegmentDesc segs[MAX_LAYERS_V10];
};
static V13Plan g_plan;

static inline int _select_adaptive_k_c(const float* sc, int k_min, int k_max, float tau, float r_min) {
    if (k_min >= k_max || (tau >= 1.0f && r_min <= 0.0f)) return k_max;
    const float s0 = sc[0];
    const float tot = sc[0] + sc[1] + sc[2] + sc[3] + sc[4] + sc[5];
    float cum = 0.0f;
    for (int j = 0; j < k_min; ++j) cum += sc[j];
    int k_eff = k_min;
    const float thr_mass = tau * tot;
    const float thr_ratio = r_min * s0;
    while (k_eff < k_max) {
        if (tau < 1.0f && cum >= thr_mass) break;
        if (r_min > 0.0f && sc[k_eff] < thr_ratio) break;
        cum += sc[k_eff];
        ++k_eff;
    }
    return k_eff;
}

alignas(64) static float g_ue8m0_lut[256];
alignas(64) static float g_ue8m0_lut_half[256];
alignas(64) static float g_fp8_e4m3_lut[256];
static bool g_lut_inited = false;

static void init_luts() {
    if (g_lut_inited) return;
    // Exact OCP MX / IEEE float8_e8m0fnu decoding:
    //   0      -> 2^-127 (0x00400000 subnormal; 0.0f * 2^-127 == 0.0f for zero blocks)
    //   1..254 -> 2^(s - 127)
    //   255    -> 0.0f (safe finite guard for NaN sentinel)
    {
        uint32_t b0 = 0x00400000u;
        memcpy(&g_ue8m0_lut[0], &b0, sizeof(float));
        uint32_t b0h = 0x00200000u; // exact 2^-128 subnormal = 0.5f * 2^-127
        memcpy(&g_ue8m0_lut_half[0], &b0h, sizeof(float));
    }
    for (int s = 1; s < 255; ++s) {
        uint32_t bits = static_cast<uint32_t>(s) << 23;
        float f;
        memcpy(&f, &bits, sizeof(float));
        g_ue8m0_lut[s] = f;
        g_ue8m0_lut_half[s] = f * 0.5f;
    }
    g_ue8m0_lut[255] = 0.0f;
    g_ue8m0_lut_half[255] = 0.0f;

    // Exact IEEE / PyTorch torch.float8_e4m3fn decoding (bit-exact across all 254 finite values)
    for (int b = 0; b < 256; ++b) {
        const int s = (b >> 7) & 1;
        const int e = (b >> 3) & 0xF;
        const int m = b & 0x7;
        if (e == 0xF && m == 0x7) {
            g_fp8_e4m3_lut[b] = 0.0f;
        } else {
            float v = (e == 0)
                ? ldexpf(static_cast<float>(m) * 0.125f, -6)
                : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
            uint32_t bits;
            memcpy(&bits, &v, sizeof(uint32_t));
            if (s) bits |= 0x80000000u;
            memcpy(&g_fp8_e4m3_lut[b], &bits, sizeof(float));
        }
    }

    memset(g_expert_ptrs, 0, sizeof(g_expert_ptrs));
    memset(g_expert_fmt, 0, sizeof(g_expert_fmt));
    g_lut_inited = true;
}

alignas(64) static const float g_fp4_lut16[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
alignas(64) static const float g_fp4_lut8_pos[8] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f
};
alignas(16) static const int8_t g_fp4_lut16_i8x2[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline uint16_t f32_to_f16_hw(float f) {
    // Hardware F16C round-to-nearest-even (available on all AVX2 / AVX-512 x86_64 CPUs)
    __m128 vf = _mm_set_ss(f);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(vh));
}

static inline void load_f16_pair_hw(const uint8_t* hdr_ptr, float& sc, float& mn) {
    uint32_t u;
    memcpy(&u, hdr_ptr, sizeof(uint32_t));
    __m128 sm = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u)));
    sc = _mm_cvtss_f32(sm);
    mn = _mm_cvtss_f32(_mm_shuffle_ps(sm, sm, 1));
}

static inline float silu_clamped_scalar(float g, float limit) {
    if (g > limit) g = limit;
    if (g < -88.0f) return 0.0f;
    return g / (1.0f + expf(-g));
}

static inline float clamp_up_scalar(float u, float limit) {
    if (u > limit) return limit;
    if (u < -limit) return -limit;
    return u;
}

static inline uint8_t quant_fp4_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if (a < 1.75f) {
        if (a < 0.75f) mag = (a < 0.25f) ? 0u : 1u;
        else           mag = (a < 1.25f) ? 2u : 3u;
    } else {
        if (a < 3.5f)  mag = (a < 2.5f)  ? 4u : 5u;
        else           mag = (a < 5.0f)  ? 6u : 7u;
    }
    return sign | mag;
}

// ============================================================================
// STATELESS REENTRANT CLIPPED-OLS TRANSCODERS: MXFP4 -> Q2_G64 / Q3_G64 / MXFP4-T
// ============================================================================

static inline void quantize_group64_ols(
    const float* __restrict w64, int qmax, uint8_t* __restrict q_out,
    uint16_t& sc_h_out, uint16_t& mn_h_out
) {
#if defined(USE_AVX512)
    const __m512 w0 = _mm512_loadu_ps(w64);
    const __m512 w1 = _mm512_loadu_ps(w64 + 16);
    const __m512 w2 = _mm512_loadu_ps(w64 + 32);
    const __m512 w3 = _mm512_loadu_ps(w64 + 48);

    const float vmin = _mm512_reduce_min_ps(_mm512_min_ps(_mm512_min_ps(w0, w1), _mm512_min_ps(w2, w3)));
    const float vmax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(w0, w1), _mm512_max_ps(w2, w3)));
    const float sum_w = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(w0, w1), _mm512_add_ps(w2, w3)));
    const float sum_w2 = _mm512_reduce_add_ps(
        _mm512_fmadd_ps(w0, w0, _mm512_fmadd_ps(w1, w1, _mm512_fmadd_ps(w2, w2, _mm512_mul_ps(w3, w3))))
    );
#else
    const __m256 w0 = _mm256_loadu_ps(w64);
    const __m256 w1 = _mm256_loadu_ps(w64 + 8);
    const __m256 w2 = _mm256_loadu_ps(w64 + 16);
    const __m256 w3 = _mm256_loadu_ps(w64 + 24);
    const __m256 w4 = _mm256_loadu_ps(w64 + 32);
    const __m256 w5 = _mm256_loadu_ps(w64 + 40);
    const __m256 w6 = _mm256_loadu_ps(w64 + 48);
    const __m256 w7 = _mm256_loadu_ps(w64 + 56);

    auto hsum256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    auto hmin256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s  = _mm_min_ps(lo, hi);
        s = _mm_min_ps(s, _mm_movehl_ps(s, s));
        s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    auto hmax256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s  = _mm_max_ps(lo, hi);
        s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    __m256 vmn_a = _mm256_min_ps(_mm256_min_ps(w0, w1), _mm256_min_ps(w2, w3));
    __m256 vmn_b = _mm256_min_ps(_mm256_min_ps(w4, w5), _mm256_min_ps(w6, w7));
    __m256 vmx_a = _mm256_max_ps(_mm256_max_ps(w0, w1), _mm256_max_ps(w2, w3));
    __m256 vmx_b = _mm256_max_ps(_mm256_max_ps(w4, w5), _mm256_max_ps(w6, w7));
    const float vmin = hmin256(_mm256_min_ps(vmn_a, vmn_b));
    const float vmax = hmax256(_mm256_max_ps(vmx_a, vmx_b));
    __m256 vsw = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(w0, w1), _mm256_add_ps(w2, w3)),
        _mm256_add_ps(_mm256_add_ps(w4, w5), _mm256_add_ps(w6, w7))
    );
    __m256 vsw2_a = _mm256_fmadd_ps(w0, w0, _mm256_fmadd_ps(w1, w1, _mm256_fmadd_ps(w2, w2, _mm256_mul_ps(w3, w3))));
    __m256 vsw2_b = _mm256_fmadd_ps(w4, w4, _mm256_fmadd_ps(w5, w5, _mm256_fmadd_ps(w6, w6, _mm256_mul_ps(w7, w7))));
    const float sum_w  = hsum256(vsw);
    const float sum_w2 = hsum256(_mm256_add_ps(vsw2_a, vsw2_b));
#endif
    const float span = vmax - vmin;
    if (span <= 1e-12f) {
        sc_h_out = 0;
        mn_h_out = f32_to_f16_hw(sum_w * (1.0f / 64.0f));
        memset(q_out, 0, 64);
        return;
    }

    const float mean_w = sum_w * (1.0f / 64.0f);
    const float var_w  = std::max(0.0f, sum_w2 * (1.0f / 64.0f) - mean_w * mean_w);
    const float std_w  = sqrtf(var_w);
    const float fqmax  = static_cast<float>(qmax);

    // Analytic Lloyd-Max optimal half-span (`1.72*std` for 2-bit, `2.35*std` for 3-bit)
    const float k_sig = (qmax == 3) ? 1.72f : 2.35f;
    float lo = std::max(vmin, mean_w - k_sig * std_w);
    float hi = std::min(vmax, mean_w + k_sig * std_w);
    if (hi - lo <= 1e-12f) { lo = vmin; hi = vmax; }

    float sc = (hi - lo) / fqmax;
    float mn = lo;

    // 2-step exact closed-form OLS Lloyd-Max refinement (SIMD vectorized, 100% bit-identical to pre-folded cache!)
#if defined(USE_AVX512)
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_qmax = _mm512_set1_ps(fqmax);
    for (int it = 0; it < 2; ++it) {
        const __m512 v_inv = _mm512_set1_ps(1.0f / sc);
        const __m512 v_mn  = _mm512_set1_ps(mn);
        auto q_vec = [&](__m512 w) -> __m512 {
            __m512 r = _mm512_mul_ps(_mm512_sub_ps(w, v_mn), v_inv);
            __m512 c = _mm512_add_ps(_mm512_max_ps(v_zero, r), v_half);
            return _mm512_min_ps(v_qmax, _mm512_roundscale_ps(c, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
        };
        __m512 q0 = q_vec(w0);
        __m512 q1 = q_vec(w1);
        __m512 q2 = q_vec(w2);
        __m512 q3 = q_vec(w3);
        float sq  = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(q0, q1), _mm512_add_ps(q2, q3)));
        float sq2 = _mm512_reduce_add_ps(
            _mm512_fmadd_ps(q0, q0, _mm512_fmadd_ps(q1, q1, _mm512_fmadd_ps(q2, q2, _mm512_mul_ps(q3, q3))))
        );
        float sqw = _mm512_reduce_add_ps(
            _mm512_fmadd_ps(q0, w0, _mm512_fmadd_ps(q1, w1, _mm512_fmadd_ps(q2, w2, _mm512_mul_ps(q3, w3))))
        );
        float denom = 64.0f * sq2 - sq * sq;
        if (denom > 1e-6f) {
            float new_sc = (64.0f * sqw - sq * sum_w) / denom;
            if (new_sc > 1e-12f) {
                sc = new_sc;
                mn = (sum_w - sc * sq) * (1.0f / 64.0f);
            }
        }
    }
#else
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_qmax = _mm256_set1_ps(fqmax);
    for (int it = 0; it < 2; ++it) {
        const __m256 v_inv = _mm256_set1_ps(1.0f / sc);
        const __m256 v_mn  = _mm256_set1_ps(mn);
        auto q_vec = [&](__m256 w) -> __m256 {
            __m256 r = _mm256_mul_ps(_mm256_sub_ps(w, v_mn), v_inv);
            __m256 c = _mm256_add_ps(_mm256_max_ps(v_zero, r), v_half);
            return _mm256_min_ps(v_qmax, _mm256_floor_ps(c));
        };
        __m256 q0 = q_vec(w0), q1 = q_vec(w1), q2 = q_vec(w2), q3 = q_vec(w3);
        __m256 q4 = q_vec(w4), q5 = q_vec(w5), q6 = q_vec(w6), q7 = q_vec(w7);
        float sq = hsum256(_mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3)),
            _mm256_add_ps(_mm256_add_ps(q4, q5), _mm256_add_ps(q6, q7))
        ));
        float sq2 = hsum256(_mm256_add_ps(
            _mm256_fmadd_ps(q0, q0, _mm256_fmadd_ps(q1, q1, _mm256_fmadd_ps(q2, q2, _mm256_mul_ps(q3, q3)))),
            _mm256_fmadd_ps(q4, q4, _mm256_fmadd_ps(q5, q5, _mm256_fmadd_ps(q6, q6, _mm256_mul_ps(q7, q7))))
        ));
        float sqw = hsum256(_mm256_add_ps(
            _mm256_fmadd_ps(q0, w0, _mm256_fmadd_ps(q1, w1, _mm256_fmadd_ps(q2, w2, _mm256_mul_ps(q3, w3)))),
            _mm256_fmadd_ps(q4, w4, _mm256_fmadd_ps(q5, w5, _mm256_fmadd_ps(q6, w6, _mm256_mul_ps(q7, w7))))
        ));
        float denom = 64.0f * sq2 - sq * sq;
        if (denom > 1e-6f) {
            float new_sc = (64.0f * sqw - sq * sum_w) / denom;
            if (new_sc > 1e-12f) {
                sc = new_sc;
                mn = (sum_w - sc * sq) * (1.0f / 64.0f);
            }
        }
    }
#endif

    uint16_t sch = f32_to_f16_hw(sc);
    uint16_t mnh = f32_to_f16_hw(mn);
    uint32_t packed_hdr = static_cast<uint32_t>(sch) | (static_cast<uint32_t>(mnh) << 16);
    __m128 sm = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(packed_hdr)));
    float sc_f = _mm_cvtss_f32(sm);
    float mn_f = _mm_cvtss_f32(_mm_shuffle_ps(sm, sm, 1));
    if (sc_f <= 1e-12f) {
        sc_h_out = 0;
        mn_h_out = mnh;
        memset(q_out, 0, 64);
        return;
    }
#if defined(USE_AVX512)
    const __m512 v_invf = _mm512_set1_ps(1.0f / sc_f);
    const __m512 v_mnf  = _mm512_set1_ps(mn_f);
    auto q_u8_16 = [&](__m512 w) -> __m128i {
        __m512 r = _mm512_mul_ps(_mm512_sub_ps(w, v_mnf), v_invf);
        __m512 c = _mm512_min_ps(v_qmax, _mm512_roundscale_ps(_mm512_add_ps(_mm512_max_ps(v_zero, r), v_half), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
        return _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(c));
    };
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out),      q_u8_16(w0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 16), q_u8_16(w1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 32), q_u8_16(w2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 48), q_u8_16(w3));
#else
    const __m256 v_invf = _mm256_set1_ps(1.0f / sc_f);
    const __m256 v_mnf  = _mm256_set1_ps(mn_f);
    auto q_i32_8 = [&](__m256 w) -> __m256i {
        __m256 r = _mm256_mul_ps(_mm256_sub_ps(w, v_mnf), v_invf);
        __m256 c = _mm256_min_ps(v_qmax, _mm256_floor_ps(_mm256_add_ps(_mm256_max_ps(v_zero, r), v_half)));
        return _mm256_cvttps_epi32(c);
    };
    auto pack16_u8 = [](__m256i a, __m256i b) -> __m128i {
        __m128i a0 = _mm256_castsi256_si128(a);
        __m128i a1 = _mm256_extracti128_si256(a, 1);
        __m128i b0 = _mm256_castsi256_si128(b);
        __m128i b1 = _mm256_extracti128_si256(b, 1);
        return _mm_packus_epi16(_mm_packus_epi32(a0, a1), _mm_packus_epi32(b0, b1));
    };
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out),      pack16_u8(q_i32_8(w0), q_i32_8(w1)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 16), pack16_u8(q_i32_8(w2), q_i32_8(w3)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 32), pack16_u8(q_i32_8(w4), q_i32_8(w5)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 48), pack16_u8(q_i32_8(w6), q_i32_8(w7)));
#endif
    sc_h_out = sch;
    mn_h_out = mnh;
}

static inline void pack_group64_q2(const float* __restrict w64, uint8_t* __restrict dst20) {
    alignas(16) uint8_t q[64];
    uint16_t sch, mnh;
    quantize_group64_ols(w64, 3, q, sch, mnh);
    memcpy(dst20,     &sch, 2);
    memcpy(dst20 + 2, &mnh, 2);
    const __m128i mask3 = _mm_set1_epi8(3);
    __m128i v0 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q)),      mask3);
    __m128i v1 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q + 16)), mask3);
    __m128i v2 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q + 32)), mask3);
    __m128i v3 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q + 48)), mask3);
    __m128i p  = _mm_or_si128(
        _mm_or_si128(v0, _mm_slli_epi16(v1, 2)),
        _mm_or_si128(_mm_slli_epi16(v2, 4), _mm_slli_epi16(v3, 6))
    );
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst20 + 4), p);
}

static inline void pack_group64_q3(const float* __restrict w64, uint8_t* __restrict dst28) {
    alignas(16) uint8_t q[64];
    uint16_t sch, mnh;
    quantize_group64_ols(w64, 7, q, sch, mnh);
    memcpy(dst28,     &sch, 2);
    memcpy(dst28 + 2, &mnh, 2);
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m128i mask4 = _mm_set1_epi8(4);
    __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(q));
    __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + 16));
    __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + 32));
    __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(q + 48));
    __m128i v0 = _mm_and_si128(r0, mask3);
    __m128i v1 = _mm_and_si128(r1, mask3);
    __m128i v2 = _mm_and_si128(r2, mask3);
    __m128i v3 = _mm_and_si128(r3, mask3);
    __m128i p  = _mm_or_si128(
        _mm_or_si128(v0, _mm_slli_epi16(v1, 2)),
        _mm_or_si128(_mm_slli_epi16(v2, 4), _mm_slli_epi16(v3, 6))
    );
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst28 + 4), p);
    uint16_t qh[4] = {
        static_cast<uint16_t>(_mm_movemask_epi8(_mm_slli_epi16(_mm_and_si128(r0, mask4), 5))),
        static_cast<uint16_t>(_mm_movemask_epi8(_mm_slli_epi16(_mm_and_si128(r1, mask4), 5))),
        static_cast<uint16_t>(_mm_movemask_epi8(_mm_slli_epi16(_mm_and_si128(r2, mask4), 5))),
        static_cast<uint16_t>(_mm_movemask_epi8(_mm_slli_epi16(_mm_and_si128(r3, mask4), 5))),
    };
    memcpy(dst28 + 20, qh, 8);
}

// V14 Module: Group-128 2-bit OLS Lloyd-Max quantizer & packer (36 B / 128w)
static inline void quantize_group128_ols(
    const float* __restrict w128, int qmax, uint8_t* __restrict q_out,
    uint16_t& sc_h_out, uint16_t& mn_h_out
) {
    float vmin = w128[0], vmax = w128[0];
    float sum_w = 0.0f, sum_w2 = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float v = w128[i];
        sum_w  += v;
        sum_w2 += v * v;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    const float span = vmax - vmin;
    if (span <= 1e-12f) {
        sc_h_out = 0;
        mn_h_out = f32_to_f16_hw(sum_w * (1.0f / 128.0f));
        memset(q_out, 0, 128);
        return;
    }
    const float mean_w = sum_w * (1.0f / 128.0f);
    const float var_w  = std::max(0.0f, sum_w2 * (1.0f / 128.0f) - mean_w * mean_w);
    const float std_w  = sqrtf(var_w);
    const float fqmax  = static_cast<float>(qmax);
    const float k_sig  = (qmax == 3) ? 1.72f : 2.35f;
    float lo = std::max(vmin, mean_w - k_sig * std_w);
    float hi = std::min(vmax, mean_w + k_sig * std_w);
    if (hi - lo <= 1e-12f) { lo = vmin; hi = vmax; }

    float sc = (hi - lo) / fqmax;
    float mn = lo;
    for (int it = 0; it < 2; ++it) {
        const float inv_sc = 1.0f / sc;
        float sq = 0.0f, sq2 = 0.0f, sqw = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float r = (w128[i] - mn) * inv_sc;
            int qi = (r <= 0.0f) ? 0 : ((r >= fqmax) ? qmax : static_cast<int>(r + 0.5f));
            float fq = static_cast<float>(qi);
            sq  += fq;
            sq2 += fq * fq;
            sqw += fq * w128[i];
        }
        float denom = 128.0f * sq2 - sq * sq;
        if (denom > 1e-6f) {
            float new_sc = (128.0f * sqw - sq * sum_w) / denom;
            if (new_sc > 1e-12f) {
                sc = new_sc;
                mn = (sum_w - sc * sq) * (1.0f / 128.0f);
            }
        }
    }
    uint16_t sch = f32_to_f16_hw(sc);
    uint16_t mnh = f32_to_f16_hw(mn);
    uint32_t packed_hdr = static_cast<uint32_t>(sch) | (static_cast<uint32_t>(mnh) << 16);
    __m128 sm = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(packed_hdr)));
    float sc_f = _mm_cvtss_f32(sm);
    float mn_f = _mm_cvtss_f32(_mm_shuffle_ps(sm, sm, 1));
    if (sc_f <= 1e-12f) {
        sc_h_out = 0;
        mn_h_out = mnh;
        memset(q_out, 0, 128);
        return;
    }
    const float inv_scf = 1.0f / sc_f;
    for (int i = 0; i < 128; ++i) {
        float r = (w128[i] - mn_f) * inv_scf;
        int qi = (r <= 0.0f) ? 0 : ((r >= fqmax) ? qmax : static_cast<int>(r + 0.5f));
        q_out[i] = static_cast<uint8_t>(qi);
    }
    sc_h_out = sch;
    mn_h_out = mnh;
}

static inline void pack_group128_q2(const float* __restrict w128, uint8_t* __restrict dst36) {
    uint8_t q[128];
    uint16_t sch, mnh;
    quantize_group128_ols(w128, 3, q, sch, mnh);
    memcpy(dst36,     &sch, 2);
    memcpy(dst36 + 2, &mnh, 2);
    uint8_t* pq0 = dst36 + 4;
    uint8_t* pq1 = dst36 + 20;
    for (int i = 0; i < 16; ++i) {
        pq0[i] = static_cast<uint8_t>(
            (q[i]      & 3u) | ((q[i + 16] & 3u) << 2) |
            ((q[i + 32] & 3u) << 4) | ((q[i + 48] & 3u) << 6)
        );
        pq1[i] = static_cast<uint8_t>(
            (q[64 + i]      & 3u) | ((q[64 + i + 16] & 3u) << 2) |
            ((q[64 + i + 32] & 3u) << 4) | ((q[64 + i + 48] & 3u) << 6)
        );
    }
}

static inline void decode_mxfp4_row_5120(const uint8_t* __restrict rw, const uint8_t* __restrict rs, float* __restrict out5120);

static void transcode_mxfp4_to_q2_g128_st(const uint8_t* __restrict raw_mxfp4, uint8_t* __restrict dst_buf) {
    init_luts();
    alignas(64) float row_f[D_HIDDEN];
    const uint8_t* gu_w = raw_mxfp4 + OFF_GU_W;
    const uint8_t* gu_s = raw_mxfp4 + OFF_GU_S;
    for (int r = 0; r < 2 * D_INTER; ++r) {
        decode_mxfp4_row_5120(
            gu_w + static_cast<size_t>(r) * GU_STRIDE_B,
            gu_s + static_cast<size_t>(r) * GU_STRIDE_S,
            row_f
        );
        uint8_t* dst_row = (r < D_INTER)
            ? (dst_buf + static_cast<size_t>(r) * Q2_128_ROW_BYTES)
            : (dst_buf + Q2_128_OFF_UP + static_cast<size_t>(r - D_INTER) * Q2_128_ROW_BYTES);
        for (int g = 0; g < N_GRP128; ++g) {
            pack_group128_q2(row_f + (g << 7), dst_row + g * Q2_128_GRP_BYTES);
        }
    }
    const uint8_t* src_dn_w = raw_mxfp4 + OFF_DN_W;
    const uint8_t* src_dn_s = raw_mxfp4 + OFF_DN_S;
    uint8_t* dst_dnt = dst_buf + Q2_128_OFF_DNT;
    std::vector<float> tile(128 * D_INTER);
    alignas(64) float col128[128];
    for (int g = 0; g < N_GRP128; ++g) {
        const int r_base = g << 7;
        for (int dr = 0; dr < 128; ++dr) {
            const int r = r_base + dr;
            const uint8_t* rw = src_dn_w + static_cast<size_t>(r) * DN_STRIDE_B;
            const uint8_t* rs = src_dn_s + static_cast<size_t>(r) * DN_STRIDE_S;
            float* trow = tile.data() + static_cast<size_t>(dr) * D_INTER;
            for (int ib = 0; ib < DN_STRIDE_S; ++ib) {
                const float sc = g_ue8m0_lut[rs[ib]];
                const uint8_t* bp = rw + (ib << 4);
                float* dp = trow + (ib << 5);
                for (int q = 0; q < 16; ++q) {
                    uint8_t byte = bp[q];
                    dp[2 * q]     = g_fp4_lut16[byte & 0x0Fu] * sc;
                    dp[2 * q + 1] = g_fp4_lut16[byte >> 4]    * sc;
                }
            }
        }
        const size_t g_byte_off = static_cast<size_t>(g) * Q2_128_GRP_BYTES;
        for (int j = 0; j < D_INTER; ++j) {
            for (int dr = 0; dr < 128; ++dr) {
                col128[dr] = tile[static_cast<size_t>(dr) * D_INTER + j];
            }
            pack_group128_q2(col128, dst_dnt + static_cast<size_t>(j) * Q2_128_ROW_BYTES + g_byte_off);
        }
    }
}

// Fast C++ unpack of Q3_G64 AoS (15,482,880 B) -> GPU-coalesced SoA (exact 15,482,880 B, 0 extra bytes!)
static void unpack_q3_to_soa_st(
    const uint8_t* __restrict src_q3,
    uint16_t* __restrict dst_hdr,  // [3 * 2304 * 80 * 2] fp16
    uint8_t*  __restrict dst_pq2,  // [3 * 2304 * 80 * 16] uint8
    uint16_t* __restrict dst_qh    // [3 * 2304 * 80 * 4] uint16
) {
    const size_t n_grps_tot = 3ULL * D_INTER * N_GRP64;
    for (size_t i = 0; i < n_grps_tot; ++i) {
        const uint8_t* gp = src_q3 + i * Q3_GRP_BYTES;
        memcpy(dst_hdr + i * 2,  gp,      4);
        memcpy(dst_pq2 + i * 16, gp + 4,  16);
        memcpy(dst_qh  + i * 4,  gp + 20, 8);
    }
}

static inline void decode_mxfp4_block32_simd(const uint8_t* __restrict p16, uint8_t s_byte, float* __restrict dst32) {
#if defined(USE_AVX512)
    const __m512 lut = _mm512_load_ps(g_fp4_lut16);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i raw16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    const __m128i lo_u8  = _mm_and_si128(raw16, mask0f);
    const __m128i hi_u8  = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
    const __m128i i0_u8  = _mm_unpacklo_epi8(lo_u8, hi_u8);
    const __m128i i1_u8  = _mm_unpackhi_epi8(lo_u8, hi_u8);
    const __m512 vsc     = _mm512_set1_ps(g_ue8m0_lut[s_byte]);
    _mm512_storeu_ps(dst32,      _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i0_u8), lut), vsc));
    _mm512_storeu_ps(dst32 + 16, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(i1_u8), lut), vsc));
#else
    const __m128i lut_2x = _mm_load_si128(reinterpret_cast<const __m128i*>(g_fp4_lut16_i8x2));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i raw16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    const __m128i lo_u8  = _mm_and_si128(raw16, mask0f);
    const __m128i hi_u8  = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
    const __m128i i0_u8  = _mm_unpacklo_epi8(lo_u8, hi_u8);
    const __m128i i1_u8  = _mm_unpackhi_epi8(lo_u8, hi_u8);
    const __m128i v0_i8  = _mm_shuffle_epi8(lut_2x, i0_u8);
    const __m128i v1_i8  = _mm_shuffle_epi8(lut_2x, i1_u8);
    const __m256 vsc_h   = _mm256_set1_ps(g_ue8m0_lut_half[s_byte]);
    _mm256_storeu_ps(dst32,      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0_i8)), vsc_h));
    _mm256_storeu_ps(dst32 + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0_i8, 8))), vsc_h));
    _mm256_storeu_ps(dst32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1_i8)), vsc_h));
    _mm256_storeu_ps(dst32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1_i8, 8))), vsc_h));
#endif
}

static inline void decode_mxfp4_row_5120(const uint8_t* __restrict rw, const uint8_t* __restrict rs, float* __restrict out5120) {
    for (int b = 0; b < GU_STRIDE_S; ++b) {
        decode_mxfp4_block32_simd(rw + (b << 4), rs[b], out5120 + (b << 5));
    }
}

static void transcode_mxfp4_gu_rows(
    const uint8_t* __restrict raw_mxfp4, uint8_t* __restrict dst_buf, uint8_t target_fmt,
    int r_lo, int r_hi
) {
    const bool is_q2 = (target_fmt == FMT_Q2_G64);
    const int row_bytes = is_q2 ? Q2_ROW_BYTES : Q3_ROW_BYTES;
    const size_t off_up  = is_q2 ? Q2_OFF_UP  : Q3_OFF_UP;

    alignas(64) float row_f[D_HIDDEN];
    const uint8_t* gu_w = raw_mxfp4 + OFF_GU_W;
    const uint8_t* gu_s = raw_mxfp4 + OFF_GU_S;
    for (int r = r_lo; r < r_hi; ++r) {
        decode_mxfp4_row_5120(
            gu_w + static_cast<size_t>(r) * GU_STRIDE_B,
            gu_s + static_cast<size_t>(r) * GU_STRIDE_S,
            row_f
        );
        uint8_t* dst_row = (r < D_INTER)
            ? (dst_buf + static_cast<size_t>(r) * row_bytes)
            : (dst_buf + off_up + static_cast<size_t>(r - D_INTER) * row_bytes);
        if (is_q2) {
            for (int g = 0; g < N_GRP64; ++g) pack_group64_q2(row_f + (g << 6), dst_row + g * Q2_GRP_BYTES);
        } else {
            for (int g = 0; g < N_GRP64; ++g) pack_group64_q3(row_f + (g << 6), dst_row + g * Q3_GRP_BYTES);
        }
    }
}

static void transcode_mxfp4_dnt_groups(
    const uint8_t* __restrict raw_mxfp4, uint8_t* __restrict dst_buf, uint8_t target_fmt,
    int g_lo, int g_hi
) {
    const bool is_q2 = (target_fmt == FMT_Q2_G64);
    const int grp_bytes = is_q2 ? Q2_GRP_BYTES : Q3_GRP_BYTES;
    const int row_bytes = is_q2 ? Q2_ROW_BYTES : Q3_ROW_BYTES;
    const size_t off_dnt = is_q2 ? Q2_OFF_DNT : Q3_OFF_DNT;

    const uint8_t* src_dn_w = raw_mxfp4 + OFF_DN_W;
    const uint8_t* src_dn_s = raw_mxfp4 + OFF_DN_S;
    uint8_t* dst_dnt = dst_buf + off_dnt;
    thread_local std::vector<float> tls_tile;
    if (tls_tile.size() < static_cast<size_t>(64 * D_INTER)) {
        tls_tile.resize(static_cast<size_t>(64 * D_INTER));
    }
    float* tile = tls_tile.data();
    alignas(64) float cols[16][64];

    for (int g = g_lo; g < g_hi; ++g) {
        const int r_base = g << 6;
        for (int dr = 0; dr < 64; ++dr) {
            const int r = r_base + dr;
            const uint8_t* rw = src_dn_w + static_cast<size_t>(r) * DN_STRIDE_B;
            const uint8_t* rs = src_dn_s + static_cast<size_t>(r) * DN_STRIDE_S;
            float* trow = tile + static_cast<size_t>(dr) * D_INTER;
            for (int ib = 0; ib < DN_STRIDE_S; ++ib) {
                decode_mxfp4_block32_simd(rw + (ib << 4), rs[ib], trow + (ib << 5));
            }
        }
        const size_t g_byte_off = static_cast<size_t>(g) * grp_bytes;
        for (int j0 = 0; j0 < D_INTER; j0 += 16) {
            for (int dr = 0; dr < 64; ++dr) {
                const float* src = tile + static_cast<size_t>(dr) * D_INTER + j0;
                for (int c = 0; c < 16; ++c) cols[c][dr] = src[c];
            }
            for (int c = 0; c < 16; ++c) {
                uint8_t* out_grp = dst_dnt + static_cast<size_t>(j0 + c) * row_bytes + g_byte_off;
                if (is_q2) pack_group64_q2(cols[c], out_grp);
                else       pack_group64_q3(cols[c], out_grp);
            }
        }
    }
}

static void transcode_mxfp4_expert_st(const uint8_t* __restrict raw_mxfp4, uint8_t* __restrict dst_buf, uint8_t target_fmt) {
    init_luts();
    transcode_mxfp4_gu_rows(raw_mxfp4, dst_buf, target_fmt, 0, 2 * D_INTER);
    transcode_mxfp4_dnt_groups(raw_mxfp4, dst_buf, target_fmt, 0, N_GRP64);
}

static void repack_mxfp4_dn_t_inplace_st(uint8_t* __restrict flat_mxfp4) {
    init_luts();
    const uint8_t* src_w = flat_mxfp4 + OFF_DN_W;
    const uint8_t* src_s = flat_mxfp4 + OFF_DN_S;
    std::vector<uint8_t> tmp(DN_W_BYTES + DN_S_BYTES);
    uint8_t* dst_w = tmp.data();
    uint8_t* dst_s = tmp.data() + DN_W_BYTES;
    std::vector<float> tile(32 * D_INTER);
    for (int b = 0; b < DNT_STRIDE_S; ++b) {
        const int r_base = b << 5;
        for (int dr = 0; dr < 32; ++dr) {
            const int r = r_base + dr;
            const uint8_t* rw = src_w + static_cast<size_t>(r) * DN_STRIDE_B;
            const uint8_t* rs = src_s + static_cast<size_t>(r) * DN_STRIDE_S;
            float* trow = tile.data() + static_cast<size_t>(dr) * D_INTER;
            for (int ib = 0; ib < DN_STRIDE_S; ++ib) {
                const float sc = g_ue8m0_lut[rs[ib]];
                const uint8_t* bp = rw + (ib << 4);
                float* dp = trow + (ib << 5);
                for (int q = 0; q < 16; ++q) {
                    uint8_t byte = bp[q];
                    dp[2 * q]     = g_fp4_lut16[byte & 0x0Fu] * sc;
                    dp[2 * q + 1] = g_fp4_lut16[byte >> 4]    * sc;
                }
            }
        }
        for (int j = 0; j < D_INTER; ++j) {
            float col32[32];
            float amax = 0.0f;
            for (int dr = 0; dr < 32; ++dr) {
                float v = tile[static_cast<size_t>(dr) * D_INTER + j];
                col32[dr] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            uint8_t* out_w = dst_w + static_cast<size_t>(j) * DNT_STRIDE_B + (b << 4);
            uint8_t* out_s = dst_s + static_cast<size_t>(j) * DNT_STRIDE_S + b;
            if (amax <= 0.0f) {
                *out_s = 0;
                memset(out_w, 0, 16);
            } else {
                float s_req = amax * (1.0f / 6.0f);
                uint32_t bits;
                memcpy(&bits, &s_req, sizeof(uint32_t));
                int exp_c = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
                if (exp_c < 1) exp_c = 1;
                if (exp_c > 254) exp_c = 254;
                *out_s = static_cast<uint8_t>(exp_c);
                float inv_sc = 1.0f / g_ue8m0_lut[exp_c];
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = quant_fp4_e2m1(col32[i]      * inv_sc);
                    uint8_t hi = quant_fp4_e2m1(col32[i + 16] * inv_sc);
                    out_w[i] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }
    memcpy(flat_mxfp4 + OFF_DN_W, tmp.data(), tmp.size());
}

// 100% Bit-Exact Lossless MXFP4 w2 Transpose (ZERO weight quantization, 64B cache-line aligned!):
//   w2[5120, 1152] nibbles -> w2_T[2304, 2560] (half-split 32-output blocks: lo=0..15, hi=16..31)
//   s2[5120, 72]   UE8M0   -> s2_T[72, 5120]   (jb-factored exact scales, 1 cache line per 64 outputs!)
// Processes 128-row super-blocks `b4 in [0, 40)` so EVERY write to `dst_w` is an exact 64B cache line
// and EVERY write to `dst_s` is an exact 128B (2 cache line) write -> 0x write-allocate amplification!
static constexpr int N_B4_SUPERBLKS = D_HIDDEN / 128; // 40

static void repack_mxfp4_raw_to_exact_t_b4_range(
    const uint8_t* __restrict src_w, const uint8_t* __restrict src_s,
    uint8_t* __restrict dst_w, uint8_t* __restrict dst_s,
    int b4_lo, int b4_hi
) {
    alignas(64) uint8_t tile[32][64];
    alignas(64) uint8_t s_col[128];
    for (int b4 = b4_lo; b4 < b4_hi; ++b4) {
        const int r0 = b4 << 7; // 128 * b4
        const size_t dst_w_off = static_cast<size_t>(b4) << 6; // 64 bytes per super-block
        const size_t dst_s_off = static_cast<size_t>(r0);      // 128 bytes per super-block
        for (int jb = 0; jb < DN_STRIDE_S; ++jb) {
            const size_t src_w_col = static_cast<size_t>(jb) << 4;
            const int j_base = jb << 5;
            for (int dr = 0; dr < 128; ++dr) {
                s_col[dr] = src_s[static_cast<size_t>(r0 + dr) * DN_STRIDE_S + jb];
            }
            memcpy(dst_s + static_cast<size_t>(jb) * D_HIDDEN + dst_s_off, s_col, 128);
            for (int sb = 0; sb < 4; ++sb) {
                const int r_base = r0 + (sb << 5);
                const int t_off  = sb << 4;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t* r_lo = src_w + static_cast<size_t>(r_base + i)      * DN_STRIDE_B + src_w_col;
                    const uint8_t* r_hi = src_w + static_cast<size_t>(r_base + i + 16) * DN_STRIDE_B + src_w_col;
                    for (int q = 0; q < 16; ++q) {
                        const uint8_t bl = r_lo[q];
                        const uint8_t bh = r_hi[q];
                        tile[2 * q][t_off + i]     = static_cast<uint8_t>((bl & 0x0Fu) | ((bh & 0x0Fu) << 4));
                        tile[2 * q + 1][t_off + i] = static_cast<uint8_t>((bl >> 4)    | (bh & 0xF0u));
                    }
                }
            }
            for (int dj = 0; dj < 32; ++dj) {
                memcpy(dst_w + static_cast<size_t>(j_base + dj) * DNT_STRIDE_B + dst_w_off, tile[dj], 64);
            }
        }
    }
}

static void repack_mxfp4_exact_t_to_raw_b4_range(
    const uint8_t* __restrict src_w, const uint8_t* __restrict src_s,
    uint8_t* __restrict dst_w, uint8_t* __restrict dst_s,
    int b4_lo, int b4_hi
) {
    alignas(64) uint8_t tile[32][64];
    for (int b4 = b4_lo; b4 < b4_hi; ++b4) {
        const int r0 = b4 << 7;
        const size_t src_w_off = static_cast<size_t>(b4) << 6;
        const size_t src_s_off = static_cast<size_t>(r0);
        for (int jb = 0; jb < DN_STRIDE_S; ++jb) {
            const size_t dst_w_col = static_cast<size_t>(jb) << 4;
            const int j_base = jb << 5;
            const uint8_t* s_src = src_s + static_cast<size_t>(jb) * D_HIDDEN + src_s_off;
            for (int dr = 0; dr < 128; ++dr) {
                dst_s[static_cast<size_t>(r0 + dr) * DN_STRIDE_S + jb] = s_src[dr];
            }
            for (int dj = 0; dj < 32; ++dj) {
                memcpy(tile[dj], src_w + static_cast<size_t>(j_base + dj) * DNT_STRIDE_B + src_w_off, 64);
            }
            for (int sb = 0; sb < 4; ++sb) {
                const int r_base = r0 + (sb << 5);
                const int t_off  = sb << 4;
                for (int i = 0; i < 16; ++i) {
                    uint8_t* r_lo = dst_w + static_cast<size_t>(r_base + i)      * DN_STRIDE_B + dst_w_col;
                    uint8_t* r_hi = dst_w + static_cast<size_t>(r_base + i + 16) * DN_STRIDE_B + dst_w_col;
                    for (int q = 0; q < 16; ++q) {
                        const uint8_t ev = tile[2 * q][t_off + i];
                        const uint8_t od = tile[2 * q + 1][t_off + i];
                        r_lo[q] = static_cast<uint8_t>((ev & 0x0Fu) | ((od & 0x0Fu) << 4));
                        r_hi[q] = static_cast<uint8_t>((ev >> 4)    | (od & 0xF0u));
                    }
                }
            }
        }
    }
}

static void repack_mxfp4_raw_to_exact_t_inplace_st(uint8_t* __restrict flat_mxfp4) {
    std::vector<uint8_t> tmp(DN_W_BYTES + DN_S_BYTES);
    repack_mxfp4_raw_to_exact_t_b4_range(
        flat_mxfp4 + OFF_DN_W, flat_mxfp4 + OFF_DN_S,
        tmp.data(), tmp.data() + DN_W_BYTES,
        0, N_B4_SUPERBLKS
    );
    memcpy(flat_mxfp4 + OFF_DN_W, tmp.data(), tmp.size());
}

static void repack_mxfp4_exact_t_to_raw_inplace_st(uint8_t* __restrict flat_mxfp4) {
    std::vector<uint8_t> tmp(DN_W_BYTES + DN_S_BYTES);
    repack_mxfp4_exact_t_to_raw_b4_range(
        flat_mxfp4 + OFF_DN_W, flat_mxfp4 + OFF_DN_S,
        tmp.data(), tmp.data() + DN_W_BYTES,
        0, N_B4_SUPERBLKS
    );
    memcpy(flat_mxfp4 + OFF_DN_W, tmp.data(), tmp.size());
}

// ============================================================================
// INPUT PREPARATION (`x_f32` + `x_gsum[80]` + optional `x_even / x_odd`)
// ============================================================================

static void prepare_inputs_v10(
    const void* x_ptr, bool x_is_bf16, int S, bool need_mxfp4_split,
    float* __restrict x_f32, float* __restrict x_gsum,
    float* __restrict x_even, float* __restrict x_odd
) {
    if (x_is_bf16) {
        const uint16_t* xb = static_cast<const uint16_t*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const uint16_t* row = xb + static_cast<size_t>(t) * D_HIDDEN;
            float* xf = x_f32  + static_cast<size_t>(t) * D_HIDDEN;
            float* gs = x_gsum + static_cast<size_t>(t) * N_GRP64;
            for (int g = 0; g < N_GRP64; ++g) {
                const int base = g << 6;
                float s = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float v = bf16_to_f32(row[base + i]);
                    xf[base + i] = v;
                    s += v;
                }
                gs[g] = s;
            }
            if (need_mxfp4_split) {
                float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
                float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
                for (int j = 0; j < D_HIDDEN / 2; ++j) {
                    ev[j] = xf[2 * j];
                    od[j] = xf[2 * j + 1];
                }
            }
        }
    } else {
        const float* xsrc = static_cast<const float*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const float* row = xsrc + static_cast<size_t>(t) * D_HIDDEN;
            float* xf = x_f32  + static_cast<size_t>(t) * D_HIDDEN;
            float* gs = x_gsum + static_cast<size_t>(t) * N_GRP64;
            memcpy(xf, row, D_HIDDEN * sizeof(float));
            for (int g = 0; g < N_GRP64; ++g) {
                const int base = g << 6;
                float s = 0.0f;
                for (int i = 0; i < 64; ++i) s += xf[base + i];
                gs[g] = s;
            }
            if (need_mxfp4_split) {
                float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
                float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
                for (int j = 0; j < D_HIDDEN / 2; ++j) {
                    ev[j] = xf[2 * j];
                    od[j] = xf[2 * j + 1];
                }
            }
        }
    }
}

// ============================================================================
// CORE SIMD KERNELS: AVX-512 (AVX-512VL/BW/VNNI) & UNIVERSAL AVX2
// ============================================================================

#if defined(USE_AVX512)

static inline float hsum512_ps(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s256 = _mm256_add_ps(lo, hi);
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    return _mm_cvtss_f32(s128);
}

static inline float vec_rms_inter(const float* p) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (int i = 0; i < D_INTER; i += 32) {
        __m512 a = _mm512_load_ps(p + i);
        __m512 b = _mm512_load_ps(p + i + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    return sqrtf(hsum512_ps(_mm512_add_ps(s0, s1)) * INV_D_INTER);
}

static inline void prepare_x_f32_g64_row_simd(
    const void* x_row_ptr, bool x_is_bf16,
    float* __restrict xf, float* __restrict gs
) {
    const uint16_t* xb = static_cast<const uint16_t*>(x_row_ptr);
    const float* xsrc  = static_cast<const float*>(x_row_ptr);
    for (int g = 0; g < N_GRP64; ++g) {
        const int base = g << 6;
        __m512 v0, v1, v2, v3;
        if (x_is_bf16) {
            v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base))),      16));
            v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 16))), 16));
            v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 32))), 16));
            v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 48))), 16));
        } else {
            v0 = _mm512_loadu_ps(xsrc + base);
            v1 = _mm512_loadu_ps(xsrc + base + 16);
            v2 = _mm512_loadu_ps(xsrc + base + 32);
            v3 = _mm512_loadu_ps(xsrc + base + 48);
        }
        _mm512_store_ps(xf + base,      v0);
        _mm512_store_ps(xf + base + 16, v1);
        _mm512_store_ps(xf + base + 32, v2);
        _mm512_store_ps(xf + base + 48, v3);
        gs[g] = hsum512_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3)));
    }
}

// ---- Q2_G64 15-BIT INT16 DOT (AVX-512VL/AVX-512BW VPMADDWD):
// BF16 input has 8-bit precision; Group-64 INT16 (+/-32767) gives 15-bit precision (258x finer than INT8,
// ZERO threshold flips, cos > 0.999999, KL ~ 0.00000!) while running 4-row single-pumped 256-bit VPMADDWD!
static inline void prepare_x_int16_g64_row_simd(
    const void* x_row_ptr, bool x_is_bf16, bool need_f32,
    float* __restrict xf, float* __restrict gs,
    int16_t* __restrict xq, float* __restrict xsc
) {
    const __m512 v_abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v_32767    = _mm512_set1_ps(32767.0f);
    const __m512 v_m32767   = _mm512_set1_ps(-32767.0f);
    const uint16_t* xb = static_cast<const uint16_t*>(x_row_ptr);
    const float* xsrc = static_cast<const float*>(x_row_ptr);

    for (int g = 0; g < N_GRP64; ++g) {
        const int base = g << 6;
        __m512 v0, v1, v2, v3;
        if (x_is_bf16) {
            v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base))),      16));
            v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 16))), 16));
            v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 32))), 16));
            v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + base + 48))), 16));
        } else {
            v0 = _mm512_loadu_ps(xsrc + base);
            v1 = _mm512_loadu_ps(xsrc + base + 16);
            v2 = _mm512_loadu_ps(xsrc + base + 32);
            v3 = _mm512_loadu_ps(xsrc + base + 48);
        }
        if (need_f32) {
            _mm512_store_ps(xf + base,      v0);
            _mm512_store_ps(xf + base + 16, v1);
            _mm512_store_ps(xf + base + 32, v2);
            _mm512_store_ps(xf + base + 48, v3);
        }
        __m512 sum_v = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
        gs[g] = hsum512_ps(sum_v);

        __m512 a01 = _mm512_max_ps(_mm512_and_ps(v0, v_abs_mask), _mm512_and_ps(v1, v_abs_mask));
        __m512 a23 = _mm512_max_ps(_mm512_and_ps(v2, v_abs_mask), _mm512_and_ps(v3, v_abs_mask));
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a01, a23));
        if (amax <= 1e-12f) {
            xsc[g] = 0.0f;
            _mm512_store_si512(reinterpret_cast<void*>(xq + base),      _mm512_setzero_si512());
            _mm512_store_si512(reinterpret_cast<void*>(xq + base + 32), _mm512_setzero_si512());
        } else {
            xsc[g] = amax * (1.0f / 32767.0f);
            __m512 vinv = _mm512_set1_ps(32767.0f / amax);
            __m256i q0 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_max_ps(v_m32767, _mm512_min_ps(v_32767, _mm512_mul_ps(v0, vinv)))));
            __m256i q1 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_max_ps(v_m32767, _mm512_min_ps(v_32767, _mm512_mul_ps(v1, vinv)))));
            __m256i q2 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_max_ps(v_m32767, _mm512_min_ps(v_32767, _mm512_mul_ps(v2, vinv)))));
            __m256i q3 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_max_ps(v_m32767, _mm512_min_ps(v_32767, _mm512_mul_ps(v3, vinv)))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(xq + base),      q0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(xq + base + 16), q1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(xq + base + 32), q2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(xq + base + 48), q3);
        }
    }
}

static inline float hsum256_ps_512(__m256 v) {
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    return _mm_cvtss_f32(s128);
}

// Optimal 256-bit EVEX 15-bit INT16 VPMADDWD (`_mm256_madd_epi16`):
// Single-pumped 256-bit EVEX pipes, 4-row register reuse, 15-bit exact integer dot!
static inline void dot_q2_vnni_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q2_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 7) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        const float xs  = xsc[g];
        const float xgs = xg[g];

        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m256& acc) {
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m256i s = _mm256_madd_epi16(_mm256_and_si256(b, v_03), x0);
            s = _mm256_dpwssd_epi32(s, _mm256_and_si256(_mm256_srli_epi16(b, 2), v_03), x1);
            s = _mm256_dpwssd_epi32(s, _mm256_and_si256(_mm256_srli_epi16(b, 4), v_03), x2);
            s = _mm256_dpwssd_epi32(s, _mm256_srli_epi16(b, 6), x3);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(sc * xs), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);

        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps_512(acc0) + mn0;
    out1 = hsum256_ps_512(acc1) + mn1;
    out2 = hsum256_ps_512(acc2) + mn2;
    out3 = hsum256_ps_512(acc3) + mn3;
}

static inline void dot_q2_vnni_2rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f;
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_GRP_BYTES;
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        const float xs = xsc[g], xgs = xg[g];
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i s0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b0, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b0, 6), x3))
        );
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xs), acc0);
        __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m256i s1 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b1, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b1, 6), x3))
        );
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(sc1 * xs), acc1);
        mn0 += m0 * xgs; mn1 += m1 * xgs;
    }
    out0 = hsum256_ps_512(acc0) + mn0;
    out1 = hsum256_ps_512(acc1) + mn1;
}

static inline void dot_q2_vnni_1row_s1(
    const uint8_t* __restrict r0,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps();
    float mn0 = 0.0f;
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i s0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b0, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b0, 6), x3))
        );
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc[g]), acc0);
        mn0 += m0 * xg[g];
    }
    out0 = hsum256_ps_512(acc0) + mn0;
}

// ---- Batch-Matrix 15-bit INT16 Q2_G64 (Single-Pumped 256-bit EVEX + VPDPWSSD): 2 rows x MB tokens ----
template <int MB>
static inline void dot_q2_vnni_2rows_mb(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0[MB], acc1[MB];
    float mn0[MB], mn1[MB];
    for (int k = 0; k < MB; ++k) {
        acc0[k] = _mm256_setzero_ps(); acc1[k] = _mm256_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i q00 = _mm256_and_si256(b0, v_03);
        __m256i q01 = _mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03);
        __m256i q02 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03);
        __m256i q03 = _mm256_srli_epi16(b0, 6);
        __m256i b1  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m256i q10 = _mm256_and_si256(b1, v_03);
        __m256i q11 = _mm256_and_si256(_mm256_srli_epi16(b1, 2), v_03);
        __m256i q12 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), v_03);
        __m256i q13 = _mm256_srli_epi16(b1, 6);
        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
            const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
            const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
            const float xs = xsc_ptrs[k][g];
            __m256i s0 = _mm256_madd_epi16(q00, x0);
            s0 = _mm256_dpwssd_epi32(s0, q01, x1);
            s0 = _mm256_dpwssd_epi32(s0, q02, x2);
            s0 = _mm256_dpwssd_epi32(s0, q03, x3);
            __m256i s1 = _mm256_madd_epi16(q10, x0);
            s1 = _mm256_dpwssd_epi32(s1, q11, x1);
            s1 = _mm256_dpwssd_epi32(s1, q12, x2);
            s1 = _mm256_dpwssd_epi32(s1, q13, x3);
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xs), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(sc1 * xs), acc1[k]);
            const float xgs = xg_ptrs[k][g];
            mn0[k] += m0 * xgs;
            mn1[k] += m1 * xgs;
        }
    }
    for (int k = 0; k < MB; ++k) {
        out0[k] = hsum256_ps_512(acc0[k]) + mn0[k];
        out1[k] = hsum256_ps_512(acc1[k]) + mn1[k];
    }
}

template <int MB>
static inline void dot_q2_vnni_1row_mb(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0[MB];
    float mn0[MB];
    for (int k = 0; k < MB; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i q00 = _mm256_and_si256(b0, v_03);
        __m256i q01 = _mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03);
        __m256i q02 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03);
        __m256i q03 = _mm256_srli_epi16(b0, 6);
        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            __m256i s0 = _mm256_madd_epi16(q00, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)));
            s0 = _mm256_dpwssd_epi32(s0, q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16)));
            s0 = _mm256_dpwssd_epi32(s0, q02, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32)));
            s0 = _mm256_dpwssd_epi32(s0, q03, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48)));
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc_ptrs[k][g]), acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < MB; ++k) out0[k] = hsum256_ps_512(acc0[k]) + mn0[k];
}

static inline void dot_q2_vnni_2rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    // Exact single-pass register-tiled fast paths for m=1..5 (+ MB=8 for large prefill!)
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 8)      { dot_q2_vnni_2rows_mb<8>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 8; }
        else if (rem >= 5) { dot_q2_vnni_2rows_mb<5>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 5; }
        else if (rem == 4) { dot_q2_vnni_2rows_mb<4>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 4; }
        else if (rem == 3) { dot_q2_vnni_2rows_mb<3>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 3; }
        else if (rem == 2) { dot_q2_vnni_2rows_mb<2>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 2; }
        else               { dot_q2_vnni_2rows_s1(r0, r1, xq_ptrs[off], xsc_ptrs[off], xg_ptrs[off], out0[off], out1[off]); off += 1; }
    }
}

static inline void dot_q2_vnni_1row_batch_any(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 8)      { dot_q2_vnni_1row_mb<8>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 8; }
        else if (rem >= 5) { dot_q2_vnni_1row_mb<5>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 5; }
        else if (rem == 4) { dot_q2_vnni_1row_mb<4>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 4; }
        else if (rem == 3) { dot_q2_vnni_1row_mb<3>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 3; }
        else if (rem == 2) { dot_q2_vnni_1row_mb<2>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 2; }
        else               { dot_q2_vnni_1row_s1(r0, xq_ptrs[off], xsc_ptrs[off], xg_ptrs[off], out0[off]); off += 1; }
    }
}

// Zero-spill 4-row dispatcher (2x zero-spill 2-row calls keeps <= 28 EVEX YMMs; avoids 40-reg stack spills!)
static inline void dot_q2_vnni_4rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    if (m == 1) {
        dot_q2_vnni_4rows_s1(r0, r1, r2, r3, xq_ptrs[0], xsc_ptrs[0], xg_ptrs[0], out0[0], out1[0], out2[0], out3[0]);
        return;
    }
    dot_q2_vnni_2rows_batch_any(r0, r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0, out1);
    dot_q2_vnni_2rows_batch_any(r2, r3, xq_ptrs, xsc_ptrs, xg_ptrs, m, out2, out3);
}

// ---- Batch-Matrix 15-bit INT16 Q3_G64 (Single-Pumped 256-bit EVEX + AVX-512VL/BW + VPDPWSSD) ----
static inline void dot_q3_int16_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    const __m256i v_04 = _mm256_set1_epi16(4);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q3_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        const float xs  = xsc[g];
        const float xgs = xg[g];

        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m256& acc) {
            uint64_t qh;
            memcpy(&qh, pr + 20, 8);
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m256i l0 = _mm256_and_si256(b, v_03);
            __m256i l1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), v_03);
            __m256i l2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), v_03);
            __m256i l3 = _mm256_srli_epi16(b, 6);
            __m256i q0 = _mm256_mask_add_epi16(l0, static_cast<__mmask16>(qh),       l0, v_04);
            __m256i q1 = _mm256_mask_add_epi16(l1, static_cast<__mmask16>(qh >> 16), l1, v_04);
            __m256i q2 = _mm256_mask_add_epi16(l2, static_cast<__mmask16>(qh >> 32), l2, v_04);
            __m256i q3 = _mm256_mask_add_epi16(l3, static_cast<__mmask16>(qh >> 48), l3, v_04);
            __m256i s = _mm256_madd_epi16(q0, x0);
            s = _mm256_dpwssd_epi32(s, q1, x1);
            s = _mm256_dpwssd_epi32(s, q2, x2);
            s = _mm256_dpwssd_epi32(s, q3, x3);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(sc * xs), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps_512(acc0) + mn0;
    out1 = hsum256_ps_512(acc1) + mn1;
    out2 = hsum256_ps_512(acc2) + mn2;
    out3 = hsum256_ps_512(acc3) + mn3;
}

template <int MB>
static inline void dot_q3_int16_2rows_mb(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    const __m256i v_04 = _mm256_set1_epi16(4);
    __m256 acc0[MB], acc1[MB];
    float mn0[MB], mn1[MB];
    for (int k = 0; k < MB; ++k) {
        acc0[k] = _mm256_setzero_ps(); acc1[k] = _mm256_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);

        uint64_t qh0, qh1;
        memcpy(&qh0, p0 + 20, 8);
        memcpy(&qh1, p1 + 20, 8);

        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i l00 = _mm256_and_si256(b0, v_03);
        __m256i l01 = _mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03);
        __m256i l02 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03);
        __m256i l03 = _mm256_srli_epi16(b0, 6);
        __m256i q00 = _mm256_mask_add_epi16(l00, static_cast<__mmask16>(qh0),       l00, v_04);
        __m256i q01 = _mm256_mask_add_epi16(l01, static_cast<__mmask16>(qh0 >> 16), l01, v_04);
        __m256i q02 = _mm256_mask_add_epi16(l02, static_cast<__mmask16>(qh0 >> 32), l02, v_04);
        __m256i q03 = _mm256_mask_add_epi16(l03, static_cast<__mmask16>(qh0 >> 48), l03, v_04);

        __m256i b1  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m256i l10 = _mm256_and_si256(b1, v_03);
        __m256i l11 = _mm256_and_si256(_mm256_srli_epi16(b1, 2), v_03);
        __m256i l12 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), v_03);
        __m256i l13 = _mm256_srli_epi16(b1, 6);
        __m256i q10 = _mm256_mask_add_epi16(l10, static_cast<__mmask16>(qh1),       l10, v_04);
        __m256i q11 = _mm256_mask_add_epi16(l11, static_cast<__mmask16>(qh1 >> 16), l11, v_04);
        __m256i q12 = _mm256_mask_add_epi16(l12, static_cast<__mmask16>(qh1 >> 32), l12, v_04);
        __m256i q13 = _mm256_mask_add_epi16(l13, static_cast<__mmask16>(qh1 >> 48), l13, v_04);

        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
            const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
            const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
            const float xs = xsc_ptrs[k][g];
            __m256i s0 = _mm256_madd_epi16(q00, x0);
            s0 = _mm256_dpwssd_epi32(s0, q01, x1);
            s0 = _mm256_dpwssd_epi32(s0, q02, x2);
            s0 = _mm256_dpwssd_epi32(s0, q03, x3);
            __m256i s1 = _mm256_madd_epi16(q10, x0);
            s1 = _mm256_dpwssd_epi32(s1, q11, x1);
            s1 = _mm256_dpwssd_epi32(s1, q12, x2);
            s1 = _mm256_dpwssd_epi32(s1, q13, x3);
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xs), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(sc1 * xs), acc1[k]);
            const float xgs = xg_ptrs[k][g];
            mn0[k] += m0 * xgs;
            mn1[k] += m1 * xgs;
        }
    }
    for (int k = 0; k < MB; ++k) {
        out0[k] = hsum256_ps_512(acc0[k]) + mn0[k];
        out1[k] = hsum256_ps_512(acc1[k]) + mn1[k];
    }
}

template <int MB>
static inline void dot_q3_int16_1row_mb(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    const __m256i v_04 = _mm256_set1_epi16(4);
    __m256 acc0[MB];
    float mn0[MB];
    for (int k = 0; k < MB; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        uint64_t qh0;
        memcpy(&qh0, p0 + 20, 8);
        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i l00 = _mm256_and_si256(b0, v_03);
        __m256i l01 = _mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03);
        __m256i l02 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03);
        __m256i l03 = _mm256_srli_epi16(b0, 6);
        __m256i q00 = _mm256_mask_add_epi16(l00, static_cast<__mmask16>(qh0),       l00, v_04);
        __m256i q01 = _mm256_mask_add_epi16(l01, static_cast<__mmask16>(qh0 >> 16), l01, v_04);
        __m256i q02 = _mm256_mask_add_epi16(l02, static_cast<__mmask16>(qh0 >> 32), l02, v_04);
        __m256i q03 = _mm256_mask_add_epi16(l03, static_cast<__mmask16>(qh0 >> 48), l03, v_04);
        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            __m256i s0 = _mm256_madd_epi16(q00, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)));
            s0 = _mm256_dpwssd_epi32(s0, q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16)));
            s0 = _mm256_dpwssd_epi32(s0, q02, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32)));
            s0 = _mm256_dpwssd_epi32(s0, q03, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48)));
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc_ptrs[k][g]), acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < MB; ++k) out0[k] = hsum256_ps_512(acc0[k]) + mn0[k];
}

static inline void dot_q3_int16_2rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 8)      { dot_q3_int16_2rows_mb<8>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 8; }
        else if (rem >= 5) { dot_q3_int16_2rows_mb<5>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 5; }
        else if (rem == 4) { dot_q3_int16_2rows_mb<4>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 4; }
        else if (rem == 3) { dot_q3_int16_2rows_mb<3>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 3; }
        else if (rem == 2) { dot_q3_int16_2rows_mb<2>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 2; }
        else               { dot_q3_int16_2rows_mb<1>(r0, r1, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off, out1+off); off += 1; }
    }
}

static inline void dot_q3_int16_4rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    if (m == 1) {
        dot_q3_int16_4rows_s1(r0, r1, r2, r3, xq_ptrs[0], xsc_ptrs[0], xg_ptrs[0], out0[0], out1[0], out2[0], out3[0]);
        return;
    }
    dot_q3_int16_2rows_batch_any(r0, r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0, out1);
    dot_q3_int16_2rows_batch_any(r2, r3, xq_ptrs, xsc_ptrs, xg_ptrs, m, out2, out3);
}

static inline void dot_q3_int16_1row_batch_any(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 8)      { dot_q3_int16_1row_mb<8>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 8; }
        else if (rem >= 5) { dot_q3_int16_1row_mb<5>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 5; }
        else if (rem == 4) { dot_q3_int16_1row_mb<4>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 4; }
        else if (rem == 3) { dot_q3_int16_1row_mb<3>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 3; }
        else if (rem == 2) { dot_q3_int16_1row_mb<2>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 2; }
        else               { dot_q3_int16_1row_mb<1>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 1; }
    }
}

// Bit-Exact 1x-unpack Batch SAXPY for Prefill `down_T` (AVX-512): exact match to `saxpy_q2_row_t_q` (`0.000e+00` diff!)
static inline void saxpy_q2_row_t_batch_v19(
    const uint8_t* __restrict row_slice, int n_grps,
    int q_cnt, const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q2_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4)));
        __m512 w0 = _mm512_cvtepi32_ps(_mm512_and_si512(b, v3));
        __m512 w1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3));
        __m512 w2 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3));
        __m512 w3 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6));
        const int off = lg << 6;
        for (int q = 0; q < q_cnt; ++q) {
            const __m512 vasc = _mm512_set1_ps(a_vals[q] * sc);
            const __m512 vamn = _mm512_set1_ps(a_vals[q] * mn);
            float* d = acc_ptrs[q] + off;
            _mm512_storeu_ps(d,      _mm512_fmadd_ps(w0, vasc, _mm512_add_ps(_mm512_loadu_ps(d),      vamn)));
            _mm512_storeu_ps(d + 16, _mm512_fmadd_ps(w1, vasc, _mm512_add_ps(_mm512_loadu_ps(d + 16), vamn)));
            _mm512_storeu_ps(d + 32, _mm512_fmadd_ps(w2, vasc, _mm512_add_ps(_mm512_loadu_ps(d + 32), vamn)));
            _mm512_storeu_ps(d + 48, _mm512_fmadd_ps(w3, vasc, _mm512_add_ps(_mm512_loadu_ps(d + 48), vamn)));
        }
    }
}

// Forward declare `dot_q2_2rows_m` / `dot_q2_1row_m` and tile in register-resident MB=8 blocks (0 L1 spills!)
template <int M> static inline void dot_q2_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1);
template <int M> static inline void dot_q2_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0);

static inline void dot_q2_fp32_2rows_batch_v19(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_2rows_m<5>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_q2_2rows_m<4>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_q2_2rows_m<3>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_q2_2rows_m<2>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_q2_2rows_m<1>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_q2_fp32_1row_batch_v19(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_1row_m<5>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_q2_1row_m<4>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_q2_1row_m<3>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_q2_1row_m<2>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 2; }
        else               { dot_q2_1row_m<1>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 1; }
    }
}

// ---- Bit-Exact FP32 4-Row Q2_G64 Dot (AVX-512): 0.0000000 KL + 4x X reuse + 1-barrier! ----
static inline void dot_q2_fp32_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* __restrict xp_base, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q2_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 7) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        const float* xp = xp_base + (g << 6);
        const __m512 x0 = _mm512_load_ps(xp);
        const __m512 x1 = _mm512_load_ps(xp + 16);
        const __m512 x2 = _mm512_load_ps(xp + 32);
        const __m512 x3 = _mm512_load_ps(xp + 48);
        const float xgs = xg[g];

        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m512& acc) {
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m512 d = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6)), x3,
                       _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3)), x2,
                       _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3)), x1,
                       _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b, v3)), x0))));
            acc = _mm512_fmadd_ps(d, _mm512_set1_ps(sc), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum512_ps(acc0) + mn0;
    out1 = hsum512_ps(acc1) + mn1;
    out2 = hsum512_ps(acc2) + mn2;
    out3 = hsum512_ps(acc3) + mn3;
}

// ---- Q2_G64 DOT (AVX-512): 20 B / 64w, zero shuffles, hoisted min*x_gsum ----
template <int M>
static inline void dot_q2_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm512_setzero_ps(); acc1[k] = _mm512_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);

        __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m512 w00 = _mm512_cvtepi32_ps(_mm512_and_si512(b0, v3));
        __m512 w01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3));
        __m512 w02 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3));
        __m512 w03 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6));

        __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m512 w10 = _mm512_cvtepi32_ps(_mm512_and_si512(b1, v3));
        __m512 w11 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 2), v3));
        __m512 w12 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 4), v3));
        __m512 w13 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 6));

        const __m512 vsc0 = _mm512_set1_ps(sc0);
        const __m512 vsc1 = _mm512_set1_ps(sc1);
        const int off = g << 6;
        for (int k = 0; k < M; ++k) {
            const float* xp = x_ptrs[k] + off;
            __m512 x0 = _mm512_load_ps(xp);
            __m512 x1 = _mm512_load_ps(xp + 16);
            __m512 x2 = _mm512_load_ps(xp + 32);
            __m512 x3 = _mm512_load_ps(xp + 48);
            __m512 d0 = _mm512_fmadd_ps(w03, x3, _mm512_fmadd_ps(w02, x2, _mm512_fmadd_ps(w01, x1, _mm512_mul_ps(w00, x0))));
            __m512 d1 = _mm512_fmadd_ps(w13, x3, _mm512_fmadd_ps(w12, x2, _mm512_fmadd_ps(w11, x1, _mm512_mul_ps(w10, x0))));
            acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
            acc1[k] = _mm512_fmadd_ps(d1, vsc1, acc1[k]);
            const float xg = xg_ptrs[k][g];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum512_ps(acc0[k]) + mn0[k];
        out1[k] = hsum512_ps(acc1[k]) + mn1[k];
    }
}

template <int M>
static inline void dot_q2_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm512_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m512 w00 = _mm512_cvtepi32_ps(_mm512_and_si512(b0, v3));
        __m512 w01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3));
        __m512 w02 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3));
        __m512 w03 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6));
        const __m512 vsc0 = _mm512_set1_ps(sc0);
        const int off = g << 6;
        for (int k = 0; k < M; ++k) {
            const float* xp = x_ptrs[k] + off;
            __m512 d0 = _mm512_fmadd_ps(w03, _mm512_load_ps(xp + 48),
                        _mm512_fmadd_ps(w02, _mm512_load_ps(xp + 32),
                        _mm512_fmadd_ps(w01, _mm512_load_ps(xp + 16),
                        _mm512_mul_ps(w00, _mm512_load_ps(xp)))));
            acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum512_ps(acc0[k]) + mn0[k];
}

template <int M>
static inline void dot_q2_4rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    dot_q2_2rows_m<M>(r0, r1, x_ptrs, xg_ptrs, out0, out1);
    dot_q2_2rows_m<M>(r2, r3, x_ptrs, xg_ptrs, out2, out3);
}

// ---- Q2_G128 DOT (AVX-512): 36 B / 128w, half header loads & min-offset hoisting! ----
template <int M>
static inline void dot_q2_128_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm512_setzero_ps(); acc1[k] = _mm512_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP128; ++g) {
        const uint8_t* p0 = r0 + g * Q2_128_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_128_GRP_BYTES;
        if ((g & 1) == 0 && g + 8 < N_GRP128) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 288), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 288), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        const __m512 vsc0 = _mm512_set1_ps(sc0);
        const __m512 vsc1 = _mm512_set1_ps(sc1);

        for (int half = 0; half < 2; ++half) {
            const int boff = 4 + (half << 4);
            __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + boff)));
            __m512 w00 = _mm512_cvtepi32_ps(_mm512_and_si512(b0, v3));
            __m512 w01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3));
            __m512 w02 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3));
            __m512 w03 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6));

            __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + boff)));
            __m512 w10 = _mm512_cvtepi32_ps(_mm512_and_si512(b1, v3));
            __m512 w11 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 2), v3));
            __m512 w12 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 4), v3));
            __m512 w13 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 6));

            const int off = (g << 7) + (half << 6);
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m512 x0 = _mm512_load_ps(xp);
                __m512 x1 = _mm512_load_ps(xp + 16);
                __m512 x2 = _mm512_load_ps(xp + 32);
                __m512 x3 = _mm512_load_ps(xp + 48);
                __m512 d0 = _mm512_fmadd_ps(w03, x3, _mm512_fmadd_ps(w02, x2, _mm512_fmadd_ps(w01, x1, _mm512_mul_ps(w00, x0))));
                __m512 d1 = _mm512_fmadd_ps(w13, x3, _mm512_fmadd_ps(w12, x2, _mm512_fmadd_ps(w11, x1, _mm512_mul_ps(w10, x0))));
                acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
                acc1[k] = _mm512_fmadd_ps(d1, vsc1, acc1[k]);
            }
        }
        const int g2 = g << 1;
        for (int k = 0; k < M; ++k) {
            const float xg = xg_ptrs[k][g2] + xg_ptrs[k][g2 + 1];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum512_ps(acc0[k]) + mn0[k];
        out1[k] = hsum512_ps(acc1[k]) + mn1[k];
    }
}

template <int M>
static inline void dot_q2_128_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm512_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP128; ++g) {
        const uint8_t* p0 = r0 + g * Q2_128_GRP_BYTES;
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        const __m512 vsc0 = _mm512_set1_ps(sc0);
        for (int half = 0; half < 2; ++half) {
            __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4 + (half << 4))));
            __m512 w00 = _mm512_cvtepi32_ps(_mm512_and_si512(b0, v3));
            __m512 w01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3));
            __m512 w02 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3));
            __m512 w03 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6));
            const int off = (g << 7) + (half << 6);
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m512 d0 = _mm512_fmadd_ps(w03, _mm512_load_ps(xp + 48),
                            _mm512_fmadd_ps(w02, _mm512_load_ps(xp + 32),
                            _mm512_fmadd_ps(w01, _mm512_load_ps(xp + 16),
                            _mm512_mul_ps(w00, _mm512_load_ps(xp)))));
                acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
            }
        }
        const int g2 = g << 1;
        for (int k = 0; k < M; ++k) mn0[k] += m0 * (xg_ptrs[k][g2] + xg_ptrs[k][g2 + 1]);
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum512_ps(acc0[k]) + mn0[k];
}

// ---- Q3_G64 4-Row FP32 DOT (AVX-512): 4x X reuse for m=1 experts ----
static inline void dot_q3_fp32_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* __restrict xp_base, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q3_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        const float* xp = xp_base + (g << 6);
        const __m512 x0 = _mm512_load_ps(xp);
        const __m512 x1 = _mm512_load_ps(xp + 16);
        const __m512 x2 = _mm512_load_ps(xp + 32);
        const __m512 x3 = _mm512_load_ps(xp + 48);
        const float xgs = xg[g];

        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m512& acc) {
            uint64_t qh;
            memcpy(&qh, pr + 20, 8);
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m512i l0 = _mm512_and_si512(b, v3);
            __m512i l1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), v3);
            __m512i l2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), v3);
            __m512i l3 = _mm512_srli_epi32(b, 6);
            __m512 d = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l3, static_cast<__mmask16>(qh >> 48), l3, v4)), x3,
                       _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l2, static_cast<__mmask16>(qh >> 32), l2, v4)), x2,
                       _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l1, static_cast<__mmask16>(qh >> 16), l1, v4)), x1,
                       _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l0, static_cast<__mmask16>(qh),       l0, v4)), x0))));
            acc = _mm512_fmadd_ps(d, _mm512_set1_ps(sc), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum512_ps(acc0) + mn0;
    out1 = hsum512_ps(acc1) + mn1;
    out2 = hsum512_ps(acc2) + mn2;
    out3 = hsum512_ps(acc3) + mn3;
}

// ---- Q3_G64 DOT (AVX-512): 28 B / 64w, hardware mask-add +4.0f! ----
template <int M>
static inline void dot_q3_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    __m512 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm512_setzero_ps(); acc1[k] = _mm512_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);

        uint64_t qh0, qh1;
        memcpy(&qh0, p0 + 20, 8);
        memcpy(&qh1, p1 + 20, 8);

        __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m512i l00 = _mm512_and_si512(b0, v3);
        __m512i l01 = _mm512_and_si512(_mm512_srli_epi32(b0, 2), v3);
        __m512i l02 = _mm512_and_si512(_mm512_srli_epi32(b0, 4), v3);
        __m512i l03 = _mm512_srli_epi32(b0, 6);
        __m512 w00 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l00, static_cast<__mmask16>(qh0),       l00, v4));
        __m512 w01 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l01, static_cast<__mmask16>(qh0 >> 16), l01, v4));
        __m512 w02 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l02, static_cast<__mmask16>(qh0 >> 32), l02, v4));
        __m512 w03 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l03, static_cast<__mmask16>(qh0 >> 48), l03, v4));

        __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m512i l10 = _mm512_and_si512(b1, v3);
        __m512i l11 = _mm512_and_si512(_mm512_srli_epi32(b1, 2), v3);
        __m512i l12 = _mm512_and_si512(_mm512_srli_epi32(b1, 4), v3);
        __m512i l13 = _mm512_srli_epi32(b1, 6);
        __m512 w10 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l10, static_cast<__mmask16>(qh1),       l10, v4));
        __m512 w11 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l11, static_cast<__mmask16>(qh1 >> 16), l11, v4));
        __m512 w12 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l12, static_cast<__mmask16>(qh1 >> 32), l12, v4));
        __m512 w13 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l13, static_cast<__mmask16>(qh1 >> 48), l13, v4));

        const __m512 vsc0 = _mm512_set1_ps(sc0);
        const __m512 vsc1 = _mm512_set1_ps(sc1);
        const int off = g << 6;
        for (int k = 0; k < M; ++k) {
            const float* xp = x_ptrs[k] + off;
            __m512 x0 = _mm512_load_ps(xp);
            __m512 x1 = _mm512_load_ps(xp + 16);
            __m512 x2 = _mm512_load_ps(xp + 32);
            __m512 x3 = _mm512_load_ps(xp + 48);
            __m512 d0 = _mm512_fmadd_ps(w03, x3, _mm512_fmadd_ps(w02, x2, _mm512_fmadd_ps(w01, x1, _mm512_mul_ps(w00, x0))));
            __m512 d1 = _mm512_fmadd_ps(w13, x3, _mm512_fmadd_ps(w12, x2, _mm512_fmadd_ps(w11, x1, _mm512_mul_ps(w10, x0))));
            acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
            acc1[k] = _mm512_fmadd_ps(d1, vsc1, acc1[k]);
            const float xg = xg_ptrs[k][g];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum512_ps(acc0[k]) + mn0[k];
        out1[k] = hsum512_ps(acc1[k]) + mn1[k];
    }
}

template <int M>
static inline void dot_q3_4rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    dot_q3_2rows_m<M>(r0, r1, x_ptrs, xg_ptrs, out0, out1);
    dot_q3_2rows_m<M>(r2, r3, x_ptrs, xg_ptrs, out2, out3);
}

template <int M>
static inline void dot_q3_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    __m512 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm512_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        uint64_t qh0;
        memcpy(&qh0, p0 + 20, 8);
        __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m512i l00 = _mm512_and_si512(b0, v3);
        __m512i l01 = _mm512_and_si512(_mm512_srli_epi32(b0, 2), v3);
        __m512i l02 = _mm512_and_si512(_mm512_srli_epi32(b0, 4), v3);
        __m512i l03 = _mm512_srli_epi32(b0, 6);
        __m512 w00 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l00, static_cast<__mmask16>(qh0),       l00, v4));
        __m512 w01 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l01, static_cast<__mmask16>(qh0 >> 16), l01, v4));
        __m512 w02 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l02, static_cast<__mmask16>(qh0 >> 32), l02, v4));
        __m512 w03 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l03, static_cast<__mmask16>(qh0 >> 48), l03, v4));
        const __m512 vsc0 = _mm512_set1_ps(sc0);
        const int off = g << 6;
        for (int k = 0; k < M; ++k) {
            const float* xp = x_ptrs[k] + off;
            __m512 d0 = _mm512_fmadd_ps(w03, _mm512_load_ps(xp + 48),
                        _mm512_fmadd_ps(w02, _mm512_load_ps(xp + 32),
                        _mm512_fmadd_ps(w01, _mm512_load_ps(xp + 16),
                        _mm512_mul_ps(w00, _mm512_load_ps(xp)))));
            acc0[k] = _mm512_fmadd_ps(d0, vsc0, acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum512_ps(acc0[k]) + mn0[k];
}

// ---- MXFP4 DOT (AVX-512 lossless fast kernels: 5-op vpermps, 4-row M<=3, spill-free 2-row M>=4!) ----
static inline void prepare_x_mxfp4_split_simd(
    const void* x_ptr, bool x_is_bf16, int S,
    float* __restrict x_even, float* __restrict x_odd
) {
    const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    if (x_is_bf16) {
        const uint16_t* xb = static_cast<const uint16_t*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const uint16_t* row = xb + static_cast<size_t>(t) * D_HIDDEN;
            float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
            float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
            for (int i = 0; i < D_HIDDEN; i += 32) {
                __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i))), 16));
                __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i + 16))), 16));
                const int j = i >> 1;
                _mm512_store_ps(ev + j, _mm512_permutex2var_ps(f0, idx_ev, f1));
                _mm512_store_ps(od + j, _mm512_permutex2var_ps(f0, idx_od, f1));
            }
        }
    } else {
        const float* xf = static_cast<const float*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const float* row = xf + static_cast<size_t>(t) * D_HIDDEN;
            float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
            float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
            for (int i = 0; i < D_HIDDEN; i += 32) {
                __m512 f0 = _mm512_loadu_ps(row + i);
                __m512 f1 = _mm512_loadu_ps(row + i + 16);
                const int j = i >> 1;
                _mm512_store_ps(ev + j, _mm512_permutex2var_ps(f0, idx_ev, f1));
                _mm512_store_ps(od + j, _mm512_permutex2var_ps(f0, idx_od, f1));
            }
        }
    }
}

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_2rows_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const uint8_t* __restrict w1, const uint8_t* __restrict s1,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m512 lut = _mm512_load_ps(g_fp4_lut16);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const float* xe_p[M];
    const float* xo_p[M];
    __m512 acc0[M], acc1[M];
    for (int k = 0; k < M; ++k) {
        xe_p[k] = xe_ptrs[k];
        xo_p[k] = xo_ptrs[k];
        acc0[k] = _mm512_setzero_ps();
        acc1[k] = _mm512_setzero_ps();
    }
    _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
    if (N_BLKS > 128) {
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
    }
    for (int b = 0; b < N_BLKS; ++b) {
        const int off = b << 4;
        if ((b & 3) == 0 && b + 16 < N_BLKS) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
        }
        __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off)));
        __m512 sc0 = _mm512_set1_ps(g_ue8m0_lut[s0[b]]);
        __m512 w0l = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v0, mask0f), lut), sc0);
        __m512 w0h = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut), sc0);
        __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off)));
        __m512 sc1 = _mm512_set1_ps(g_ue8m0_lut[s1[b]]);
        __m512 w1l = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v1, mask0f), lut), sc1);
        __m512 w1h = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut), sc1);
        for (int k = 0; k < M; ++k) {
            __m512 xe = _mm512_load_ps(xe_p[k] + off);
            __m512 xo = _mm512_load_ps(xo_p[k] + off);
            acc0[k] = _mm512_fmadd_ps(w0l, xe, acc0[k]);
            acc0[k] = _mm512_fmadd_ps(w0h, xo, acc0[k]);
            acc1[k] = _mm512_fmadd_ps(w1l, xe, acc1[k]);
            acc1[k] = _mm512_fmadd_ps(w1h, xo, acc1[k]);
        }
    }
    for (int k = 0; k < M; ++k) { out0[k] = hsum512_ps(acc0[k]); out1[k] = hsum512_ps(acc1[k]); }
}

template <int M, int N_BLKS>
struct DotMxfp4_4RowsAvx512 {
    // M >= 4: spill-free 2-row fused dispatch (16-18 ZMMs vs 30+ ZMMs spilling in 4-row!)
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        dot_mxfp4_2rows_m<M, N_BLKS>(w0, s0, w1, s1, xe_ptrs, xo_ptrs, out0, out1);
        dot_mxfp4_2rows_m<M, N_BLKS>(w2, s2, w3, s3, xe_ptrs, xo_ptrs, out2, out3);
    }
};

// M == 1: 4 rows simultaneously with 5-op vpermps (13 ZMMs peak, 0 spills, xe/xo loaded ONCE, post-scaled!)
template <int N_BLKS>
struct DotMxfp4_4RowsAvx512<1, N_BLKS> {
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        const __m512 lut = _mm512_load_ps(g_fp4_lut16);
        const __m512i mask0f = _mm512_set1_epi32(0x0F);
        const float* __restrict xe0 = xe_ptrs[0];
        const float* __restrict xo0 = xo_ptrs[0];
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s2 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s3 + 64), _MM_HINT_T0);
        if (N_BLKS > 128) {
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s2 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + 128), _MM_HINT_T0);
        }
        for (int b = 0; b < N_BLKS; ++b) {
            const int off = b << 4;
            if ((b & 3) == 0 && b + 16 < N_BLKS) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 256), _MM_HINT_T0);
            }
            const __m512 xe = _mm512_load_ps(xe0 + off);
            const __m512 xo = _mm512_load_ps(xo0 + off);
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe, _mm512_mul_ps(wh, xo)), _mm512_set1_ps(g_ue8m0_lut[s0[b]]), acc0);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe, _mm512_mul_ps(wh, xo)), _mm512_set1_ps(g_ue8m0_lut[s1[b]]), acc1);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                acc2 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe, _mm512_mul_ps(wh, xo)), _mm512_set1_ps(g_ue8m0_lut[s2[b]]), acc2);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                acc3 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe, _mm512_mul_ps(wh, xo)), _mm512_set1_ps(g_ue8m0_lut[s3[b]]), acc3);
            }
        }
        out0[0] = hsum512_ps(acc0);
        out1[0] = hsum512_ps(acc1);
        out2[0] = hsum512_ps(acc2);
        out3[0] = hsum512_ps(acc3);
    }
};

// M == 2: 4 rows simultaneously with 5-op vpermps, 20 ZMMs peak (0 spills!), xe[0..1]/xo[0..1] loaded ONCE
template <int N_BLKS>
struct DotMxfp4_4RowsAvx512<2, N_BLKS> {
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        const __m512 lut = _mm512_load_ps(g_fp4_lut16);
        const __m512i mask0f = _mm512_set1_epi32(0x0F);
        const float* __restrict xe0 = xe_ptrs[0]; const float* __restrict xo0 = xo_ptrs[0];
        const float* __restrict xe1 = xe_ptrs[1]; const float* __restrict xo1 = xo_ptrs[1];
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s2 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s3 + 64), _MM_HINT_T0);
        if (N_BLKS > 128) {
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s2 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + 128), _MM_HINT_T0);
        }
        for (int b = 0; b < N_BLKS; ++b) {
            const int off = b << 4;
            if ((b & 3) == 0 && b + 16 < N_BLKS) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 256), _MM_HINT_T0);
            }
            const __m512 xe_0 = _mm512_load_ps(xe0 + off);
            const __m512 xo_0 = _mm512_load_ps(xo0 + off);
            const __m512 xe_1 = _mm512_load_ps(xe1 + off);
            const __m512 xo_1 = _mm512_load_ps(xo1 + off);
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s0[b]]);
                a00 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_0, _mm512_mul_ps(wh, xo_0)), sc, a00);
                a01 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_1, _mm512_mul_ps(wh, xo_1)), sc, a01);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s1[b]]);
                a10 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_0, _mm512_mul_ps(wh, xo_0)), sc, a10);
                a11 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_1, _mm512_mul_ps(wh, xo_1)), sc, a11);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s2[b]]);
                a20 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_0, _mm512_mul_ps(wh, xo_0)), sc, a20);
                a21 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_1, _mm512_mul_ps(wh, xo_1)), sc, a21);
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + off)));
                __m512 wl = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
                __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s3[b]]);
                a30 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_0, _mm512_mul_ps(wh, xo_0)), sc, a30);
                a31 = _mm512_fmadd_ps(_mm512_fmadd_ps(wl, xe_1, _mm512_mul_ps(wh, xo_1)), sc, a31);
            }
        }
        out0[0] = hsum512_ps(a00); out0[1] = hsum512_ps(a01);
        out1[0] = hsum512_ps(a10); out1[1] = hsum512_ps(a11);
        out2[0] = hsum512_ps(a20); out2[1] = hsum512_ps(a21);
        out3[0] = hsum512_ps(a30); out3[1] = hsum512_ps(a31);
    }
};

// M == 3: 4 rows simultaneously with 5-op vpermps, 24 ZMMs peak (0 spills!), xe[0..2]/xo[0..2] loaded ONCE
template <int N_BLKS>
struct DotMxfp4_4RowsAvx512<3, N_BLKS> {
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        const __m512 lut = _mm512_load_ps(g_fp4_lut16);
        const __m512i mask0f = _mm512_set1_epi32(0x0F);
        const float* __restrict xe0 = xe_ptrs[0]; const float* __restrict xo0 = xo_ptrs[0];
        const float* __restrict xe1 = xe_ptrs[1]; const float* __restrict xo1 = xo_ptrs[1];
        const float* __restrict xe2 = xe_ptrs[2]; const float* __restrict xo2 = xo_ptrs[2];
        __m512 a0[3] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        __m512 a1[3] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        __m512 a2[3] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        __m512 a3[3] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s2 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s3 + 64), _MM_HINT_T0);
        if (N_BLKS > 128) {
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s2 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + 128), _MM_HINT_T0);
        }
        for (int b = 0; b < N_BLKS; ++b) {
            const int off = b << 4;
            if ((b & 3) == 0 && b + 16 < N_BLKS) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 256), _MM_HINT_T0);
            }
            const __m512 xe_0 = _mm512_load_ps(xe0 + off); const __m512 xo_0 = _mm512_load_ps(xo0 + off);
            const __m512 xe_1 = _mm512_load_ps(xe1 + off); const __m512 xo_1 = _mm512_load_ps(xo1 + off);
            const __m512 xe_2 = _mm512_load_ps(xe2 + off); const __m512 xo_2 = _mm512_load_ps(xo2 + off);
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off)));
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s0[b]]);
                __m512 wl = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut), sc);
                __m512 wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), sc);
                a0[0] = _mm512_fmadd_ps(wh, xo_0, _mm512_fmadd_ps(wl, xe_0, a0[0]));
                a0[1] = _mm512_fmadd_ps(wh, xo_1, _mm512_fmadd_ps(wl, xe_1, a0[1]));
                a0[2] = _mm512_fmadd_ps(wh, xo_2, _mm512_fmadd_ps(wl, xe_2, a0[2]));
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off)));
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s1[b]]);
                __m512 wl = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut), sc);
                __m512 wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), sc);
                a1[0] = _mm512_fmadd_ps(wh, xo_0, _mm512_fmadd_ps(wl, xe_0, a1[0]));
                a1[1] = _mm512_fmadd_ps(wh, xo_1, _mm512_fmadd_ps(wl, xe_1, a1[1]));
                a1[2] = _mm512_fmadd_ps(wh, xo_2, _mm512_fmadd_ps(wl, xe_2, a1[2]));
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + off)));
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s2[b]]);
                __m512 wl = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut), sc);
                __m512 wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), sc);
                a2[0] = _mm512_fmadd_ps(wh, xo_0, _mm512_fmadd_ps(wl, xe_0, a2[0]));
                a2[1] = _mm512_fmadd_ps(wh, xo_1, _mm512_fmadd_ps(wl, xe_1, a2[1]));
                a2[2] = _mm512_fmadd_ps(wh, xo_2, _mm512_fmadd_ps(wl, xe_2, a2[2]));
            }
            {
                __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + off)));
                __m512 sc = _mm512_set1_ps(g_ue8m0_lut[s3[b]]);
                __m512 wl = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut), sc);
                __m512 wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), sc);
                a3[0] = _mm512_fmadd_ps(wh, xo_0, _mm512_fmadd_ps(wl, xe_0, a3[0]));
                a3[1] = _mm512_fmadd_ps(wh, xo_1, _mm512_fmadd_ps(wl, xe_1, a3[1]));
                a3[2] = _mm512_fmadd_ps(wh, xo_2, _mm512_fmadd_ps(wl, xe_2, a3[2]));
            }
        }
        for (int k = 0; k < 3; ++k) {
            out0[k] = hsum512_ps(a0[k]); out1[k] = hsum512_ps(a1[k]);
            out2[k] = hsum512_ps(a2[k]); out3[k] = hsum512_ps(a3[k]);
        }
    }
};

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_4rows_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const uint8_t* __restrict w1, const uint8_t* __restrict s1,
    const uint8_t* __restrict w2, const uint8_t* __restrict s2,
    const uint8_t* __restrict w3, const uint8_t* __restrict s3,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) {
    DotMxfp4_4RowsAvx512<M, N_BLKS>::run(w0, s0, w1, s1, w2, s2, w3, s3, xe_ptrs, xo_ptrs, out0, out1, out2, out3);
}

template <int M>
static inline void dot_mxfp4_gate_up_2rows_m(
    const uint8_t* __restrict w1_r0, const uint8_t* __restrict s1_r0,
    const uint8_t* __restrict w1_r1, const uint8_t* __restrict s1_r1,
    const uint8_t* __restrict w3_r0, const uint8_t* __restrict s3_r0,
    const uint8_t* __restrict w3_r1, const uint8_t* __restrict s3_r1,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict g0, float* __restrict g1,
    float* __restrict u0, float* __restrict u1
) {
    if (M <= 3) {
        dot_mxfp4_4rows_m<M, GU_STRIDE_S>(
            w1_r0, s1_r0, w1_r1, s1_r1, w3_r0, s3_r0, w3_r1, s3_r1,
            xe_ptrs, xo_ptrs, g0, g1, u0, u1
        );
    } else {
        // Spill-free 2-row fused (w1[r0]+w3[r0]) then (w1[r1]+w3[r1]): <= 18 ZMMs, 0 register spills!
        dot_mxfp4_2rows_m<M, GU_STRIDE_S>(w1_r0, s1_r0, w3_r0, s3_r0, xe_ptrs, xo_ptrs, g0, u0);
        dot_mxfp4_2rows_m<M, GU_STRIDE_S>(w1_r1, s1_r1, w3_r1, s3_r1, xe_ptrs, xo_ptrs, g1, u1);
    }
}

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_1row_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0
) {
    const __m512 lut = _mm512_load_ps(g_fp4_lut16);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const float* xe_p[M];
    const float* xo_p[M];
    __m512 acc0[M];
    for (int k = 0; k < M; ++k) {
        xe_p[k] = xe_ptrs[k];
        xo_p[k] = xo_ptrs[k];
        acc0[k] = _mm512_setzero_ps();
    }
    for (int b = 0; b < N_BLKS; ++b) {
        const int off = b << 4;
        if ((b & 3) == 0 && b + 16 < N_BLKS) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
        }
        __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off)));
        __m512 sc0 = _mm512_set1_ps(g_ue8m0_lut[s0[b]]);
        __m512 w0l = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(v0, mask0f), lut), sc0);
        __m512 w0h = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut), sc0);
        for (int k = 0; k < M; ++k) {
            acc0[k] = _mm512_fmadd_ps(w0l, _mm512_load_ps(xe_p[k] + off), acc0[k]);
            acc0[k] = _mm512_fmadd_ps(w0h, _mm512_load_ps(xo_p[k] + off), acc0[k]);
        }
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum512_ps(acc0[k]);
}

// ---- SAXPY (Prefill S > 1 & fallback) AVX-512 ----
template <int Q>
static inline void saxpy_q2_row_t_q(
    const uint8_t* __restrict row_slice, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q2_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4)));
        __m512 w0 = _mm512_cvtepi32_ps(_mm512_and_si512(b, v3));
        __m512 w1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3));
        __m512 w2 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3));
        __m512 w3 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6));
        const int off = lg << 6;
        for (int q = 0; q < Q; ++q) {
            __m512 vasc = _mm512_set1_ps(a[q] * sc);
            __m512 vamn = _mm512_set1_ps(a[q] * mn);
            float* d = dst[q] + off;
            _mm512_store_ps(d,      _mm512_fmadd_ps(w0, vasc, _mm512_add_ps(_mm512_load_ps(d),      vamn)));
            _mm512_store_ps(d + 16, _mm512_fmadd_ps(w1, vasc, _mm512_add_ps(_mm512_load_ps(d + 16), vamn)));
            _mm512_store_ps(d + 32, _mm512_fmadd_ps(w2, vasc, _mm512_add_ps(_mm512_load_ps(d + 32), vamn)));
            _mm512_store_ps(d + 48, _mm512_fmadd_ps(w3, vasc, _mm512_add_ps(_mm512_load_ps(d + 48), vamn)));
        }
    }
}

template <int Q>
static inline void saxpy_q2_128_row_t_q(
    const uint8_t* __restrict row_base, int g_start, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const int g64  = g_start + lg;
        const int g128 = g64 >> 1;
        const int half = g64 & 1;
        const uint8_t* gp = row_base + g128 * Q2_128_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(gp, sc, mn);
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4 + (half << 4))));
        __m512 w0 = _mm512_cvtepi32_ps(_mm512_and_si512(b, v3));
        __m512 w1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3));
        __m512 w2 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3));
        __m512 w3 = _mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6));
        const int off = lg << 6;
        for (int q = 0; q < Q; ++q) {
            __m512 vasc = _mm512_set1_ps(a[q] * sc);
            __m512 vamn = _mm512_set1_ps(a[q] * mn);
            float* d = dst[q] + off;
            _mm512_store_ps(d,      _mm512_fmadd_ps(w0, vasc, _mm512_add_ps(_mm512_load_ps(d),      vamn)));
            _mm512_store_ps(d + 16, _mm512_fmadd_ps(w1, vasc, _mm512_add_ps(_mm512_load_ps(d + 16), vamn)));
            _mm512_store_ps(d + 32, _mm512_fmadd_ps(w2, vasc, _mm512_add_ps(_mm512_load_ps(d + 32), vamn)));
            _mm512_store_ps(d + 48, _mm512_fmadd_ps(w3, vasc, _mm512_add_ps(_mm512_load_ps(d + 48), vamn)));
        }
    }
}

template <int Q>
static inline void saxpy_q3_row_t_q(
    const uint8_t* __restrict row_slice, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q3_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        uint64_t qh;
        memcpy(&qh, p + 20, 8);
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4)));
        __m512i l0 = _mm512_and_si512(b, v3);
        __m512i l1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), v3);
        __m512i l2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), v3);
        __m512i l3 = _mm512_srli_epi32(b, 6);
        __m512 w0 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l0, static_cast<__mmask16>(qh),       l0, v4));
        __m512 w1 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l1, static_cast<__mmask16>(qh >> 16), l1, v4));
        __m512 w2 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l2, static_cast<__mmask16>(qh >> 32), l2, v4));
        __m512 w3 = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l3, static_cast<__mmask16>(qh >> 48), l3, v4));
        const int off = lg << 6;
        for (int q = 0; q < Q; ++q) {
            __m512 vasc = _mm512_set1_ps(a[q] * sc);
            __m512 vamn = _mm512_set1_ps(a[q] * mn);
            float* d = dst[q] + off;
            _mm512_store_ps(d,      _mm512_fmadd_ps(w0, vasc, _mm512_add_ps(_mm512_load_ps(d),      vamn)));
            _mm512_store_ps(d + 16, _mm512_fmadd_ps(w1, vasc, _mm512_add_ps(_mm512_load_ps(d + 16), vamn)));
            _mm512_store_ps(d + 32, _mm512_fmadd_ps(w2, vasc, _mm512_add_ps(_mm512_load_ps(d + 32), vamn)));
            _mm512_store_ps(d + 48, _mm512_fmadd_ps(w3, vasc, _mm512_add_ps(_mm512_load_ps(d + 48), vamn)));
        }
    }
}

template <int Q>
static inline void saxpy_mxfp4_row_t_q(
    const uint8_t* __restrict w_slice, const uint8_t* __restrict s_slice, int n_blks32,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m512 lut = _mm512_load_ps(g_fp4_lut16);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lb = 0; lb < n_blks32; ++lb) {
        __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_slice + (lb << 4))));
        const float sf = g_ue8m0_lut[s_slice[lb]];
        __m512 wlo = _mm512_permutexvar_ps(_mm512_and_si512(v, mask0f), lut);
        __m512 whi = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
        const int off = lb << 5;
        for (int q = 0; q < Q; ++q) {
            __m512 scq = _mm512_set1_ps(a[q] * sf);
            float* d = dst[q] + off;
            _mm512_store_ps(d,      _mm512_fmadd_ps(wlo, scq, _mm512_load_ps(d)));
            _mm512_store_ps(d + 16, _mm512_fmadd_ps(whi, scq, _mm512_load_ps(d + 16)));
        }
    }
}

static inline __m512 ue8m0_16_to_f32_avx512(const uint8_t* __restrict sp) {
    __m512i e    = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
    __m512i bits = _mm512_slli_epi32(e, 23);
    const __m512i v0   = _mm512_setzero_si512();
    const __m512i v255 = _mm512_set1_epi32(255);
    const __m512i vsub = _mm512_set1_epi32(0x00400000);
    bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(e, v0),   vsub);
    bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(e, v255), v0);
    return _mm512_castsi512_ps(bits);
}

// 100% Bit-Exact jb-factored AVX-512 S=1 Phase-3 Kernel for FMT_MXFP4_EXACT_T:
//   - Outer loop over jb (32-ch blocks) -> 1 SINGLE PASS over w2_T (3x fewer TLB misses vs cg-outer!)
//   - Holds ALL n_grps (up to 6 groups = 24 ZMMs) of jb block accumulators simultaneously in registers
//   - Applies UE8M0 scale_T[jb, r] ONCE per 32-ch block jb (32x fewer scale ops, 0 LUT gathers!)
static inline void down_t_exact_mxfp4_s1_avx512(
    const uint8_t* __restrict base_ptr,
    const uint16_t* __restrict active_ch, const float* __restrict active_a, int n2,
    int g_start, int n_grps, float* __restrict acc_ptr
) {
    if (n2 <= 0 || n_grps <= 0) return;
    const __m512  fp4_lut = _mm512_load_ps(g_fp4_lut16);
    const __m512i mask0f  = _mm512_set1_epi32(0x0F);
    const uint8_t* dwt_base = base_ptr + OFF_DN_W + (static_cast<size_t>(g_start) << 5);
    const uint8_t* dst_base = base_ptr + OFF_DN_S + (static_cast<size_t>(g_start) << 6);

    const int prime = std::min(6, n2);
    for (int q = 0; q < prime; ++q) {
        const char* pf = reinterpret_cast<const char*>(dwt_base + static_cast<size_t>(active_ch[q]) * DNT_STRIDE_B);
        _mm_prefetch(pf, _MM_HINT_T0);
        if (n_grps >= 3) _mm_prefetch(pf + 64, _MM_HINT_T0);
        if (n_grps >= 5) _mm_prefetch(pf + 128, _MM_HINT_T0);
    }

    int p = 0;
    while (p < n2) {
        const int jb = static_cast<int>(active_ch[p]) >> 5;
        int p_end = p + 1;
        while (p_end < n2 && (static_cast<int>(active_ch[p_end]) >> 5) == jb) ++p_end;

        const uint8_t* sr_jb = dst_base + static_cast<size_t>(jb) * D_HIDDEN;
        _mm_prefetch(reinterpret_cast<const char*>(sr_jb), _MM_HINT_T0);
        if (n_grps >= 2) _mm_prefetch(reinterpret_cast<const char*>(sr_jb + 64), _MM_HINT_T0);
        if (n_grps >= 3) _mm_prefetch(reinterpret_cast<const char*>(sr_jb + 128), _MM_HINT_T0);
        if (n_grps >= 4) _mm_prefetch(reinterpret_cast<const char*>(sr_jb + 192), _MM_HINT_T0);
        if (n_grps >= 5) _mm_prefetch(reinterpret_cast<const char*>(sr_jb + 256), _MM_HINT_T0);

        // Tile in chunks of up to 5 groups (20 ZMMs -> 0 spills; single pass for nt>=16 where n_grps==5!)
        for (int cg = 0; cg < n_grps; cg += 5) {
            const int c_n = std::min(5, n_grps - cg);
            const uint8_t* dwt = dwt_base + (static_cast<size_t>(cg) << 5);
            const uint8_t* sr  = sr_jb + (static_cast<size_t>(cg) << 6);

            __m512 b0[5], b1[5], b2[5], b3[5];
            for (int lg = 0; lg < c_n; ++lg) {
                b0[lg] = _mm512_setzero_ps();
                b1[lg] = _mm512_setzero_ps();
                b2[lg] = _mm512_setzero_ps();
                b3[lg] = _mm512_setzero_ps();
            }

            for (int q = p; q < p_end; ++q) {
                if (cg == 0 && q + 6 < n2) {
                    const char* pf = reinterpret_cast<const char*>(dwt_base + static_cast<size_t>(active_ch[q + 6]) * DNT_STRIDE_B);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    if (n_grps >= 3) _mm_prefetch(pf + 64, _MM_HINT_T0);
                    if (n_grps >= 5) _mm_prefetch(pf + 128, _MM_HINT_T0);
                }
                const __m512 va = _mm512_set1_ps(active_a[q]);
                const uint8_t* wr = dwt + static_cast<size_t>(active_ch[q]) * DNT_STRIDE_B;
                for (int lg = 0; lg < c_n; ++lg) {
                    const uint8_t* wp = wr + (lg << 5);
                    __m512i v_a = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
                    b0[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(v_a, mask0f), fp4_lut), va, b0[lg]);
                    b1[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v_a, 4), fp4_lut),     va, b1[lg]);
                    __m512i v_b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16)));
                    b2[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(v_b, mask0f), fp4_lut), va, b2[lg]);
                    b3[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v_b, 4), fp4_lut),     va, b3[lg]);
                }
            }

            for (int lg = 0; lg < c_n; ++lg) {
                const uint8_t* sp = sr + (lg << 6);
                float* d = acc_ptr + ((cg + lg) << 6);
                _mm512_store_ps(d,      _mm512_fmadd_ps(b0[lg], ue8m0_16_to_f32_avx512(sp),      _mm512_load_ps(d)));
                _mm512_store_ps(d + 16, _mm512_fmadd_ps(b1[lg], ue8m0_16_to_f32_avx512(sp + 16), _mm512_load_ps(d + 16)));
                _mm512_store_ps(d + 32, _mm512_fmadd_ps(b2[lg], ue8m0_16_to_f32_avx512(sp + 32), _mm512_load_ps(d + 32)));
                _mm512_store_ps(d + 48, _mm512_fmadd_ps(b3[lg], ue8m0_16_to_f32_avx512(sp + 48), _mm512_load_ps(d + 48)));
            }
        }
        p = p_end;
    }
}

static inline void saxpy_exact_mxfp4_jb_avx512(
    const uint8_t* __restrict base_ptr, int jb,
    const uint16_t* __restrict j_list, int n_j,
    int m, const float* __restrict a_mat, int a_stride,
    int g_start, int n_grps, float* const* __restrict acc_ptrs
) {
    if (n_j <= 0 || m <= 0 || n_grps <= 0) return;
    const __m512  fp4_lut = _mm512_load_ps(g_fp4_lut16);
    const __m512i mask0f  = _mm512_set1_epi32(0x0F);
    const uint8_t* dwt = base_ptr + OFF_DN_W + (static_cast<size_t>(g_start) << 5);
    const uint8_t* sr  = base_ptr + OFF_DN_S + static_cast<size_t>(jb) * D_HIDDEN + (static_cast<size_t>(g_start) << 6);
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* sp = sr + (lg << 6);
        const __m512 s0 = ue8m0_16_to_f32_avx512(sp);
        const __m512 s1 = ue8m0_16_to_f32_avx512(sp + 16);
        const __m512 s2 = ue8m0_16_to_f32_avx512(sp + 32);
        const __m512 s3 = ue8m0_16_to_f32_avx512(sp + 48);
        const int off = lg << 6;
        for (int k0 = 0; k0 < m; k0 += 4) {
            const int bk = std::min(4, m - k0);
            __m512 b0[4], b1[4], b2[4], b3[4];
            for (int bi = 0; bi < bk; ++bi) {
                b0[bi] = b1[bi] = b2[bi] = b3[bi] = _mm512_setzero_ps();
            }
            for (int q = 0; q < n_j; ++q) {
                const uint8_t* wp = dwt + static_cast<size_t>(j_list[q]) * DNT_STRIDE_B + (lg << 5);
                __m512i va = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
                __m512  w0 = _mm512_permutexvar_ps(_mm512_and_si512(va, mask0f), fp4_lut);
                __m512  w1 = _mm512_permutexvar_ps(_mm512_srli_epi32(va, 4), fp4_lut);
                __m512i vb = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16)));
                __m512  w2 = _mm512_permutexvar_ps(_mm512_and_si512(vb, mask0f), fp4_lut);
                __m512  w3 = _mm512_permutexvar_ps(_mm512_srli_epi32(vb, 4), fp4_lut);
                const float* ap = a_mat + static_cast<size_t>(q) * a_stride + k0;
                for (int bi = 0; bi < bk; ++bi) {
                    const float av = ap[bi];
                    if (av != 0.0f) {
                        const __m512 vav = _mm512_set1_ps(av);
                        b0[bi] = _mm512_fmadd_ps(w0, vav, b0[bi]);
                        b1[bi] = _mm512_fmadd_ps(w1, vav, b1[bi]);
                        b2[bi] = _mm512_fmadd_ps(w2, vav, b2[bi]);
                        b3[bi] = _mm512_fmadd_ps(w3, vav, b3[bi]);
                    }
                }
            }
            for (int bi = 0; bi < bk; ++bi) {
                float* d = acc_ptrs[k0 + bi] + off;
                _mm512_store_ps(d,      _mm512_fmadd_ps(b0[bi], s0, _mm512_load_ps(d)));
                _mm512_store_ps(d + 16, _mm512_fmadd_ps(b1[bi], s1, _mm512_load_ps(d + 16)));
                _mm512_store_ps(d + 32, _mm512_fmadd_ps(b2[bi], s2, _mm512_load_ps(d + 32)));
                _mm512_store_ps(d + 48, _mm512_fmadd_ps(b3[bi], s3, _mm512_load_ps(d + 48)));
            }
        }
    }
}

// ---- REGISTER-TILED MULTI-TOKEN FUSED `down_T` KERNELS (AVX-512, Q2_G64 & Q3_G64) ----
// Single-pass DDR5 weight streaming (PB=128 rows keep all groups L1/L2-hot across CG passes),
// ZERO acc load/store inside inner row loop, hoisted mn bias, compile-time unrolled M & CG!
template <int M, int CG, bool DENSE, bool DO_PREFETCH>
static inline void down_t_fused_q2_block_avx512(
    const uint8_t* __restrict dnt_slice,
    const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int p0, int p1, int cg, int n_grps,
    float* const* __restrict acc_ptrs,
    float* const* __restrict bias_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    __m512 r0[CG][M], r1[CG][M], r2[CG][M], r3[CG][M];
    float b_loc[CG][M];
    for (int lg = 0; lg < CG; ++lg) {
        const int off = (cg + lg) << 6;
        for (int k = 0; k < M; ++k) {
            const float* d = acc_ptrs[k] + off;
            r0[lg][k] = _mm512_load_ps(d);
            r1[lg][k] = _mm512_load_ps(d + 16);
            r2[lg][k] = _mm512_load_ps(d + 32);
            r3[lg][k] = _mm512_load_ps(d + 48);
            b_loc[lg][k] = 0.0f;
        }
    }
    if (DO_PREFETCH) {
        const int prime_end = std::min(p1, p0 + 8);
        for (int q = p0; q < prime_end; ++q) {
            const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
            if (n_grps >= 10) _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
    }
    const size_t cg_off_b = static_cast<size_t>(cg) * Q2_GRP_BYTES;
    for (int p = p0; p < p1; ++p) {
        if (DO_PREFETCH && p + 8 < p1) {
            const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
            if (n_grps >= 10) _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
        const int j = DENSE ? p : static_cast<int>(active_ch[p]);
        const uint8_t* rowp = dnt_slice + static_cast<size_t>(j) * Q2_ROW_BYTES + cg_off_b;
        const float* ap = a_inter + static_cast<size_t>(p) * m_stride;
        float av[M];
        for (int k = 0; k < M; ++k) av[k] = ap[k];
        for (int lg = 0; lg < CG; ++lg) {
            const uint8_t* gp = rowp + lg * Q2_GRP_BYTES;
            float sc, mn;
            load_f16_pair_hw(gp, sc, mn);
            __m512 vasc[M];
            for (int k = 0; k < M; ++k) {
                b_loc[lg][k] += av[k] * mn;
                vasc[k] = _mm512_set1_ps(av[k] * sc);
            }
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4)));
            __m512 w = _mm512_cvtepi32_ps(_mm512_and_si512(b, v3));
            for (int k = 0; k < M; ++k) r0[lg][k] = _mm512_fmadd_ps(w, vasc[k], r0[lg][k]);
            w = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3));
            for (int k = 0; k < M; ++k) r1[lg][k] = _mm512_fmadd_ps(w, vasc[k], r1[lg][k]);
            w = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3));
            for (int k = 0; k < M; ++k) r2[lg][k] = _mm512_fmadd_ps(w, vasc[k], r2[lg][k]);
            w = _mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6));
            for (int k = 0; k < M; ++k) r3[lg][k] = _mm512_fmadd_ps(w, vasc[k], r3[lg][k]);
        }
    }
    for (int lg = 0; lg < CG; ++lg) {
        const int off = (cg + lg) << 6;
        for (int k = 0; k < M; ++k) {
            float* d = acc_ptrs[k] + off;
            _mm512_store_ps(d,      r0[lg][k]);
            _mm512_store_ps(d + 16, r1[lg][k]);
            _mm512_store_ps(d + 32, r2[lg][k]);
            _mm512_store_ps(d + 48, r3[lg][k]);
            bias_ptrs[k][cg + lg] += b_loc[lg][k];
        }
    }
}

template <int M, int CG, bool DENSE, bool DO_PREFETCH>
static inline void down_t_fused_q3_block_avx512(
    const uint8_t* __restrict dnt_slice,
    const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int p0, int p1, int cg, int n_grps,
    float* const* __restrict acc_ptrs,
    float* const* __restrict bias_ptrs
) {
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    __m512 r0[CG][M], r1[CG][M], r2[CG][M], r3[CG][M];
    float b_loc[CG][M];
    for (int lg = 0; lg < CG; ++lg) {
        const int off = (cg + lg) << 6;
        for (int k = 0; k < M; ++k) {
            const float* d = acc_ptrs[k] + off;
            r0[lg][k] = _mm512_load_ps(d);
            r1[lg][k] = _mm512_load_ps(d + 16);
            r2[lg][k] = _mm512_load_ps(d + 32);
            r3[lg][k] = _mm512_load_ps(d + 48);
            b_loc[lg][k] = 0.0f;
        }
    }
    if (DO_PREFETCH) {
        const int prime_end = std::min(p1, p0 + 8);
        for (int q = p0; q < prime_end; ++q) {
            const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
            if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
            if (n_grps >= 9) _mm_prefetch(pf + 256, _MM_HINT_T0);
        }
    }
    const size_t cg_off_b = static_cast<size_t>(cg) * Q3_GRP_BYTES;
    for (int p = p0; p < p1; ++p) {
        if (DO_PREFETCH && p + 8 < p1) {
            const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
            if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
            if (n_grps >= 9) _mm_prefetch(pf + 256, _MM_HINT_T0);
        }
        const int j = DENSE ? p : static_cast<int>(active_ch[p]);
        const uint8_t* rowp = dnt_slice + static_cast<size_t>(j) * Q3_ROW_BYTES + cg_off_b;
        const float* ap = a_inter + static_cast<size_t>(p) * m_stride;
        float av[M];
        for (int k = 0; k < M; ++k) av[k] = ap[k];
        for (int lg = 0; lg < CG; ++lg) {
            const uint8_t* gp = rowp + lg * Q3_GRP_BYTES;
            float sc, mn;
            load_f16_pair_hw(gp, sc, mn);
            __m512 vasc[M];
            for (int k = 0; k < M; ++k) {
                b_loc[lg][k] += av[k] * mn;
                vasc[k] = _mm512_set1_ps(av[k] * sc);
            }
            uint64_t qh;
            memcpy(&qh, gp + 20, 8);
            __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4)));
            __m512i l = _mm512_and_si512(b, v3);
            __m512 w = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l, static_cast<__mmask16>(qh), l, v4));
            for (int k = 0; k < M; ++k) r0[lg][k] = _mm512_fmadd_ps(w, vasc[k], r0[lg][k]);
            l = _mm512_and_si512(_mm512_srli_epi32(b, 2), v3);
            w = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l, static_cast<__mmask16>(qh >> 16), l, v4));
            for (int k = 0; k < M; ++k) r1[lg][k] = _mm512_fmadd_ps(w, vasc[k], r1[lg][k]);
            l = _mm512_and_si512(_mm512_srli_epi32(b, 4), v3);
            w = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l, static_cast<__mmask16>(qh >> 32), l, v4));
            for (int k = 0; k < M; ++k) r2[lg][k] = _mm512_fmadd_ps(w, vasc[k], r2[lg][k]);
            l = _mm512_srli_epi32(b, 6);
            w = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(l, static_cast<__mmask16>(qh >> 48), l, v4));
            for (int k = 0; k < M; ++k) r3[lg][k] = _mm512_fmadd_ps(w, vasc[k], r3[lg][k]);
        }
    }
    for (int lg = 0; lg < CG; ++lg) {
        const int off = (cg + lg) << 6;
        for (int k = 0; k < M; ++k) {
            float* d = acc_ptrs[k] + off;
            _mm512_store_ps(d,      r0[lg][k]);
            _mm512_store_ps(d + 16, r1[lg][k]);
            _mm512_store_ps(d + 32, r2[lg][k]);
            _mm512_store_ps(d + 48, r3[lg][k]);
            bias_ptrs[k][cg + lg] += b_loc[lg][k];
        }
    }
}

template <bool DENSE>
static inline void down_t_fused_q2_groups_avx512(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride, int m_chunk,
    int p0, int p1, int n_grps, bool do_pf,
    float* const* __restrict acc_ptrs, float* const* __restrict bias_ptrs
) {
    if (m_chunk == 5) {
        for (int cg = 0; cg < n_grps; ++cg) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<5, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<5, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 4) {
        for (int cg = 0; cg < n_grps; ++cg) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<4, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<4, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 3) {
        int cg = 0;
        for (; cg + 2 <= n_grps; cg += 2) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<3, 2, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<3, 2, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        if (cg < n_grps) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<3, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<3, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 2) {
        int cg = 0;
        for (; cg + 2 <= n_grps; cg += 2) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<2, 2, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<2, 2, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        if (cg < n_grps) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<2, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<2, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else {
        int cg = 0;
        for (; cg + 6 <= n_grps; cg += 6) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<1, 6, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<1, 6, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        for (; cg + 2 <= n_grps; cg += 2) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<1, 2, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<1, 2, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        if (cg < n_grps) {
            if (do_pf && cg == 0)
                down_t_fused_q2_block_avx512<1, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q2_block_avx512<1, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    }
}

template <bool DENSE>
static inline void down_t_fused_q3_groups_avx512(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride, int m_chunk,
    int p0, int p1, int n_grps, bool do_pf,
    float* const* __restrict acc_ptrs, float* const* __restrict bias_ptrs
) {
    if (m_chunk == 5) {
        for (int cg = 0; cg < n_grps; ++cg) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<5, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<5, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 4) {
        for (int cg = 0; cg < n_grps; ++cg) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<4, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<4, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 3) {
        for (int cg = 0; cg < n_grps; ++cg) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<3, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<3, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else if (m_chunk == 2) {
        int cg = 0;
        for (; cg + 2 <= n_grps; cg += 2) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<2, 2, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<2, 2, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        if (cg < n_grps) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<2, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<2, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    } else {
        int cg = 0;
        for (; cg + 6 <= n_grps; cg += 6) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<1, 6, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<1, 6, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        for (; cg + 2 <= n_grps; cg += 2) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<1, 2, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<1, 2, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
        if (cg < n_grps) {
            if (do_pf && cg == 0)
                down_t_fused_q3_block_avx512<1, 1, DENSE, true>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
            else
                down_t_fused_q3_block_avx512<1, 1, DENSE, false>(dnt_slice, active_ch, a_inter, m_stride, p0, p1, cg, n_grps, acc_ptrs, bias_ptrs);
        }
    }
}

template <bool DENSE>
static inline void down_t_fused_dispatch(
    uint8_t fmt, const uint8_t* __restrict base_ptr,
    const uint16_t* __restrict active_ch, int n2,
    const float* __restrict a_inter, int m_total,
    int g_start, int n_grps,
    float* const* __restrict acc_ptrs,
    float* const* __restrict bias_ptrs
) {
    if (n2 <= 0 || m_total <= 0) return;
    // PB=64 keeps (64 rows x 3 CL = 12 KB) + (25 pages) inside SMT L1D & L1 DTLB while 64x-amortizing acc store!
    constexpr int PB = 64;
    const int step = (m_total == 1 && n_grps <= 6) ? n2 : PB;
    if (fmt == FMT_Q2_G64) {
        const uint8_t* dnt_slice = base_ptr + Q2_OFF_DNT + static_cast<size_t>(g_start) * Q2_GRP_BYTES;
        for (int p0 = 0; p0 < n2; p0 += step) {
            const int p1 = std::min(n2, p0 + step);
            for (int k_off = 0; k_off < m_total; ) {
                const int m_chunk = std::min(5, m_total - k_off);
                down_t_fused_q2_groups_avx512<DENSE>(
                    dnt_slice, active_ch, a_inter + k_off, m_total, m_chunk,
                    p0, p1, n_grps, (k_off == 0), acc_ptrs + k_off, bias_ptrs + k_off
                );
                k_off += m_chunk;
            }
        }
    } else {
        const uint8_t* dnt_slice = base_ptr + Q3_OFF_DNT + static_cast<size_t>(g_start) * Q3_GRP_BYTES;
        for (int p0 = 0; p0 < n2; p0 += step) {
            const int p1 = std::min(n2, p0 + step);
            for (int k_off = 0; k_off < m_total; ) {
                const int m_chunk = std::min(5, m_total - k_off);
                down_t_fused_q3_groups_avx512<DENSE>(
                    dnt_slice, active_ch, a_inter + k_off, m_total, m_chunk,
                    p0, p1, n_grps, (k_off == 0), acc_ptrs + k_off, bias_ptrs + k_off
                );
                k_off += m_chunk;
            }
        }
    }
}

static inline void store_acc_with_bias_out_simd(
    const float* __restrict acc_ptr, const float bias_g[MAX_FUSED_S][N_GRP64],
    int S, int col_start, int n_grps, void* __restrict out_ptr, int out_mode
) {
    const int n_cols = n_grps << 6;
    if (out_mode == 1) {
        const __m512i v_7fff = _mm512_set1_epi32(0x7FFF);
        const __m512i v_one  = _mm512_set1_epi32(1);
        uint16_t* out_bf = static_cast<uint16_t*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            uint16_t* dst = out_bf + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m512 vb = _mm512_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                uint16_t* dp = dst + (lg << 6);
                for (int q = 0; q < 64; q += 16) {
                    __m512 vf = _mm512_add_ps(_mm512_load_ps(sp + q), vb);
                    __m512i u = _mm512_castps_si512(vf);
                    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
                    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(v_7fff, lsb)), 16);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), _mm512_cvtepi32_epi16(r));
                }
            }
        }
    } else if (out_mode >= 2) {
        double* out_d = static_cast<double*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            double* dst = out_d + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m256 vb = _mm256_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                double* dp = dst + (lg << 6);
                for (int q = 0; q < 64; q += 8) {
                    _mm512_storeu_pd(dp + q, _mm512_cvtps_pd(_mm256_add_ps(_mm256_loadu_ps(sp + q), vb)));
                }
            }
        }
    } else {
        float* out_f = static_cast<float*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            float* dst = out_f + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m512 vb = _mm512_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                float* dp = dst + (lg << 6);
                _mm512_storeu_ps(dp,      _mm512_add_ps(_mm512_load_ps(sp),      vb));
                _mm512_storeu_ps(dp + 16, _mm512_add_ps(_mm512_load_ps(sp + 16), vb));
                _mm512_storeu_ps(dp + 32, _mm512_add_ps(_mm512_load_ps(sp + 32), vb));
                _mm512_storeu_ps(dp + 48, _mm512_add_ps(_mm512_load_ps(sp + 48), vb));
            }
        }
    }
}

static inline void store_acc_plain_out_f64_simd(
    const double* __restrict acc_ptr, int S, int col_start, int n_cols,
    void* __restrict out_ptr, int out_mode
) {
    if (out_mode == 1) {
        const __m512i v_7fff = _mm512_set1_epi32(0x7FFF);
        const __m512i v_one  = _mm512_set1_epi32(1);
        uint16_t* out_bf = static_cast<uint16_t*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            uint16_t* dst = out_bf + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int q = 0; q < n_cols; q += 16) {
                __m256 lo = _mm512_cvtpd_ps(_mm512_loadu_pd(src + q));
                __m256 hi = _mm512_cvtpd_ps(_mm512_loadu_pd(src + q + 8));
                __m512 vf = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
                __m512i u = _mm512_castps_si512(vf);
                __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
                __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(v_7fff, lsb)), 16);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q), _mm512_cvtepi32_epi16(r));
            }
        }
    } else if (out_mode >= 2) {
        double* out_d = static_cast<double*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            double* dst = out_d + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            memcpy(dst, src, static_cast<size_t>(n_cols) * sizeof(double));
        }
    } else {
        float* out_f = static_cast<float*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            float* dst = out_f + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int q = 0; q < n_cols; q += 8) {
                _mm256_storeu_ps(dst + q, _mm512_cvtpd_ps(_mm512_loadu_pd(src + q)));
            }
        }
    }
}

#else
// ============================================================================
// UNIVERSAL AVX2 KERNELS (ZERO-GATHER, IDENTICAL Q2_G64 / Q3_G64 LAYOUT!)
// ============================================================================

static inline float hsum256_ps(__m256 v) {
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    return _mm_cvtss_f32(s128);
}

static inline float vec_rms_inter(const float* p) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (int i = 0; i < D_INTER; i += 16) {
        __m256 a = _mm256_load_ps(p + i);
        __m256 b = _mm256_load_ps(p + i + 8);
        s0 = _mm256_fmadd_ps(a, a, s0);
        s1 = _mm256_fmadd_ps(b, b, s1);
    }
    return sqrtf(hsum256_ps(_mm256_add_ps(s0, s1)) * INV_D_INTER);
}

static inline __m256i bitmask8_to_hi4_avx2(uint8_t mask8, const __m256i& v_bitpos, const __m256i& v_zero, const __m256i& v_4) {
    __m256i bm = _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(mask8)), v_bitpos);
    return _mm256_andnot_si256(_mm256_cmpeq_epi32(bm, v_zero), v_4);
}

static inline __m256i bitmask16_to_hi4_avx2(uint16_t mask16, const __m256i& v_bitpos16, const __m256i& v_zero, const __m256i& v_4_16) {
    __m256i bm = _mm256_and_si256(_mm256_set1_epi16(static_cast<short>(mask16)), v_bitpos16);
    return _mm256_andnot_si256(_mm256_cmpeq_epi16(bm, v_zero), v_4_16);
}

static inline void prepare_x_f32_g64_row_simd(
    const void* x_row_ptr, bool x_is_bf16,
    float* __restrict xf, float* __restrict gs
) {
    const uint16_t* xb = static_cast<const uint16_t*>(x_row_ptr);
    const float* xsrc  = static_cast<const float*>(x_row_ptr);
    for (int g = 0; g < N_GRP64; ++g) {
        const int base = g << 6;
        __m256 sum_v = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) {
            __m256 v = x_is_bf16
                ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + base + i))), 16))
                : _mm256_loadu_ps(xsrc + base + i);
            _mm256_store_ps(xf + base + i, v);
            sum_v = _mm256_add_ps(sum_v, v);
        }
        gs[g] = hsum256_ps(sum_v);
    }
}

// ---- Q2_G64 15-BIT INT16 DOT (Universal AVX2 VPMADDWD): exact bit-equivalent to AVX-512! ----
static inline void prepare_x_int16_g64_row_simd(
    const void* x_row_ptr, bool x_is_bf16, bool need_f32,
    float* __restrict xf, float* __restrict gs,
    int16_t* __restrict xq, float* __restrict xsc
) {
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_32767    = _mm256_set1_ps(32767.0f);
    const __m256 v_m32767   = _mm256_set1_ps(-32767.0f);
    const uint16_t* xb = static_cast<const uint16_t*>(x_row_ptr);
    const float* xsrc = static_cast<const float*>(x_row_ptr);
    alignas(32) float tmp64[64];

    for (int g = 0; g < N_GRP64; ++g) {
        const int base = g << 6;
        __m256 sum_v = _mm256_setzero_ps();
        __m256 max_v = _mm256_setzero_ps();
        float* dst_f = need_f32 ? (xf + base) : tmp64;
        for (int i = 0; i < 64; i += 8) {
            __m256 v;
            if (x_is_bf16) {
                v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + base + i))), 16));
            } else {
                v = _mm256_loadu_ps(xsrc + base + i);
            }
            _mm256_store_ps(dst_f + i, v);
            sum_v = _mm256_add_ps(sum_v, v);
            max_v = _mm256_max_ps(max_v, _mm256_and_ps(v, v_abs_mask));
        }
        gs[g] = hsum256_ps(sum_v);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(max_v), _mm256_extractf128_ps(max_v, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        if (amax <= 1e-12f) {
            xsc[g] = 0.0f;
            for (int h = 0; h < 64; h += 16) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(xq + base + h), _mm256_setzero_si256());
            }
        } else {
            xsc[g] = amax * (1.0f / 32767.0f);
            __m256 vinv = _mm256_set1_ps(32767.0f / amax);
            for (int h = 0; h < 64; h += 8) {
                __m256i i8 = _mm256_cvtps_epi32(_mm256_max_ps(v_m32767, _mm256_min_ps(v_32767, _mm256_mul_ps(_mm256_load_ps(dst_f + h), vinv))));
                _mm_store_si128(reinterpret_cast<__m128i*>(xq + base + h),
                                _mm_packs_epi32(_mm256_castsi256_si128(i8), _mm256_extracti128_si256(i8, 1)));
            }
        }
    }
}

static inline void dot_q2_vnni_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q2_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 7) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        const float xs = xsc[g], xgs = xg[g];

        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m256& acc) {
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m256i s = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b, v_03), x0),
                                 _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 2), v_03), x1)),
                _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), v_03), x2),
                                 _mm256_madd_epi16(_mm256_srli_epi16(b, 6), x3))
            );
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(sc * xs), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps(acc0) + mn0;
    out1 = hsum256_ps(acc1) + mn1;
    out2 = hsum256_ps(acc2) + mn2;
    out3 = hsum256_ps(acc3) + mn3;
}

static inline void dot_q2_vnni_2rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f;
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_GRP_BYTES;
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        const float xs = xsc[g], xgs = xg[g];
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i s0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b0, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b0, 6), x3))
        );
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xs), acc0);
        __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 4)));
        __m256i s1 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b1, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b1, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b1, 6), x3))
        );
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(sc1 * xs), acc1);
        mn0 += m0 * xgs; mn1 += m1 * xgs;
    }
    out0 = hsum256_ps(acc0) + mn0;
    out1 = hsum256_ps(acc1) + mn1;
}

static inline void dot_q2_vnni_1row_s1(
    const uint8_t* __restrict r0,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0 = _mm256_setzero_ps();
    float mn0 = 0.0f;
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const int16_t* xp = xq + (g << 6);
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48));
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i s0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(b0, v_03), x0),
                             _mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03), x1)),
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03), x2),
                             _mm256_madd_epi16(_mm256_srli_epi16(b0, 6), x3))
        );
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc[g]), acc0);
        mn0 += m0 * xg[g];
    }
    out0 = hsum256_ps(acc0) + mn0;
}

// Zero-spill AVX2 15-bit INT16 Q2_G64 1-row x MB tokens (<= 13 YMMs for MB <= 5!)
template <int MB>
static inline void dot_q2_int16_1row_mb(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    __m256 acc0[MB];
    float mn0[MB];
    for (int k = 0; k < MB; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i q00 = _mm256_and_si256(b0, v_03);
        __m256i q01 = _mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03);
        __m256i q02 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03);
        __m256i q03 = _mm256_srli_epi16(b0, 6);
        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            __m256i s0 = _mm256_madd_epi16(q00, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16))));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q02, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q03, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48))));
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc_ptrs[k][g]), acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < MB; ++k) out0[k] = hsum256_ps(acc0[k]) + mn0[k];
}

static inline void dot_q2_vnni_1row_batch_any(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_int16_1row_mb<5>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 5; }
        else if (rem == 4) { dot_q2_int16_1row_mb<4>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 4; }
        else if (rem == 3) { dot_q2_int16_1row_mb<3>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 3; }
        else if (rem == 2) { dot_q2_int16_1row_mb<2>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 2; }
        else               { dot_q2_vnni_1row_s1(r0, xq_ptrs[off], xsc_ptrs[off], xg_ptrs[off], out0[off]); off += 1; }
    }
}

static inline void dot_q2_vnni_2rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    if (m == 1) { dot_q2_vnni_2rows_s1(r0, r1, xq_ptrs[0], xsc_ptrs[0], xg_ptrs[0], out0[0], out1[0]); return; }
    dot_q2_vnni_1row_batch_any(r0, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0);
    dot_q2_vnni_1row_batch_any(r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out1);
}

static inline void dot_q2_vnni_4rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    if (m == 1) {
        dot_q2_vnni_4rows_s1(r0, r1, r2, r3, xq_ptrs[0], xsc_ptrs[0], xg_ptrs[0], out0[0], out1[0], out2[0], out3[0]);
        return;
    }
    dot_q2_vnni_1row_batch_any(r0, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0);
    dot_q2_vnni_1row_batch_any(r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out1);
    dot_q2_vnni_1row_batch_any(r2, xq_ptrs, xsc_ptrs, xg_ptrs, m, out2);
    dot_q2_vnni_1row_batch_any(r3, xq_ptrs, xsc_ptrs, xg_ptrs, m, out3);
}

// ---- AVX2 15-bit INT16 Q3_G64 (4-row S=1 + Zero-Spill 1-row MB=1..5) ----
static inline void dot_q3_int16_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* __restrict xq, const float* __restrict xsc, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    const __m256i v_04 = _mm256_set1_epi16(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bp16 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        256, 512, 1024, 2048, 4096, 8192, 16384, static_cast<short>(-32768)
    );
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q3_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
        }
        const int16_t* xp = xq + (g << 6);
        const float xs = xsc[g], xgs = xg[g];
        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);

        auto one_row = [&](const uint8_t* pr, float sc, __m256& acc) {
            uint16_t qh[4];
            memcpy(qh, pr + 20, 8);
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 4)));
            __m256i q0 = _mm256_or_si256(_mm256_and_si256(b, v_03),                        bitmask16_to_hi4_avx2(qh[0], v_bp16, v_zero, v_04));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 2), v_03),  bitmask16_to_hi4_avx2(qh[1], v_bp16, v_zero, v_04));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), v_03),  bitmask16_to_hi4_avx2(qh[2], v_bp16, v_zero, v_04));
            __m256i q3 = _mm256_or_si256(_mm256_srli_epi16(b, 6),                          bitmask16_to_hi4_avx2(qh[3], v_bp16, v_zero, v_04));
            __m256i s = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(q0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp))),
                                 _mm256_madd_epi16(q1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16)))),
                _mm256_add_epi32(_mm256_madd_epi16(q2, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))),
                                 _mm256_madd_epi16(q3, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48))))
            );
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(sc * xs), acc);
        };
        one_row(p0, sc0, acc0);
        one_row(p1, sc1, acc1);
        one_row(p2, sc2, acc2);
        one_row(p3, sc3, acc3);
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps(acc0) + mn0;
    out1 = hsum256_ps(acc1) + mn1;
    out2 = hsum256_ps(acc2) + mn2;
    out3 = hsum256_ps(acc3) + mn3;
}

template <int MB>
static inline void dot_q3_int16_1row_mb(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v_03 = _mm256_set1_epi16(3);
    const __m256i v_04 = _mm256_set1_epi16(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bp16 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        256, 512, 1024, 2048, 4096, 8192, 16384, static_cast<short>(-32768)
    );
    __m256 acc0[MB];
    float mn0[MB];
    for (int k = 0; k < MB; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        uint16_t qh[4];
        memcpy(qh, p0 + 20, 8);
        __m256i b0  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 4)));
        __m256i q00 = _mm256_or_si256(_mm256_and_si256(b0, v_03),                        bitmask16_to_hi4_avx2(qh[0], v_bp16, v_zero, v_04));
        __m256i q01 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b0, 2), v_03),  bitmask16_to_hi4_avx2(qh[1], v_bp16, v_zero, v_04));
        __m256i q02 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b0, 4), v_03),  bitmask16_to_hi4_avx2(qh[2], v_bp16, v_zero, v_04));
        __m256i q03 = _mm256_or_si256(_mm256_srli_epi16(b0, 6),                          bitmask16_to_hi4_avx2(qh[3], v_bp16, v_zero, v_04));
        const int off = g << 6;
        for (int k = 0; k < MB; ++k) {
            const int16_t* xp = xq_ptrs[k] + off;
            __m256i s0 = _mm256_madd_epi16(q00, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q01, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 16))));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q02, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32))));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q03, _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 48))));
            acc0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(sc0 * xsc_ptrs[k][g]), acc0[k]);
            mn0[k] += m0 * xg_ptrs[k][g];
        }
    }
    for (int k = 0; k < MB; ++k) out0[k] = hsum256_ps(acc0[k]) + mn0[k];
}

static inline void dot_q3_int16_1row_batch_any(
    const uint8_t* __restrict r0,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q3_int16_1row_mb<5>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 5; }
        else if (rem == 4) { dot_q3_int16_1row_mb<4>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 4; }
        else if (rem == 3) { dot_q3_int16_1row_mb<3>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 3; }
        else if (rem == 2) { dot_q3_int16_1row_mb<2>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 2; }
        else               { dot_q3_int16_1row_mb<1>(r0, xq_ptrs+off, xsc_ptrs+off, xg_ptrs+off, out0+off); off += 1; }
    }
}

static inline void dot_q3_int16_2rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    dot_q3_int16_1row_batch_any(r0, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0);
    dot_q3_int16_1row_batch_any(r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out1);
}

static inline void dot_q3_int16_4rows_batch_any(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const int16_t* const* __restrict xq_ptrs, const float* const* __restrict xsc_ptrs,
    const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    if (m == 1) {
        dot_q3_int16_4rows_s1(r0, r1, r2, r3, xq_ptrs[0], xsc_ptrs[0], xg_ptrs[0], out0[0], out1[0], out2[0], out3[0]);
        return;
    }
    dot_q3_int16_1row_batch_any(r0, xq_ptrs, xsc_ptrs, xg_ptrs, m, out0);
    dot_q3_int16_1row_batch_any(r1, xq_ptrs, xsc_ptrs, xg_ptrs, m, out1);
    dot_q3_int16_1row_batch_any(r2, xq_ptrs, xsc_ptrs, xg_ptrs, m, out2);
    dot_q3_int16_1row_batch_any(r3, xq_ptrs, xsc_ptrs, xg_ptrs, m, out3);
}

// Bit-Exact 1x-unpack Batch SAXPY for Prefill `down_T` (AVX2): exact match to `saxpy_q2_row_t_q`!
static inline void saxpy_q2_row_t_batch_v19(
    const uint8_t* __restrict row_slice, int n_grps,
    int q_cnt, const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q2_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 4 + sb)));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_and_si256(b, v3));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6));
            const int off = (lg << 6) + sb;
            for (int q = 0; q < q_cnt; ++q) {
                const __m256 vasc = _mm256_set1_ps(a_vals[q] * sc);
                const __m256 vamn = _mm256_set1_ps(a_vals[q] * mn);
                float* d = acc_ptrs[q] + off;
                _mm256_storeu_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_add_ps(_mm256_loadu_ps(d),      vamn)));
                _mm256_storeu_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_add_ps(_mm256_loadu_ps(d + 16), vamn)));
                _mm256_storeu_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_add_ps(_mm256_loadu_ps(d + 32), vamn)));
                _mm256_storeu_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_add_ps(_mm256_loadu_ps(d + 48), vamn)));
            }
        }
    }
}

template <int M> static inline void dot_q2_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1);
template <int M> static inline void dot_q2_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0);

static inline void dot_q2_fp32_2rows_batch_v19(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0, float* __restrict out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_2rows_m<5>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_q2_2rows_m<4>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_q2_2rows_m<3>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_q2_2rows_m<2>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_q2_2rows_m<1>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_q2_fp32_1row_batch_v19(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs, int m,
    float* __restrict out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_1row_m<5>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_q2_1row_m<4>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_q2_1row_m<3>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_q2_1row_m<2>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 2; }
        else               { dot_q2_1row_m<1>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 1; }
    }
}

// ---- Bit-Exact FP32 4-Row Q2_G64 Dot (Universal AVX2): 0.0000000 KL + 4x X reuse + 1-barrier! ----
static inline void dot_q2_fp32_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* __restrict xp_base, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q2_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 7) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);
        const __m256 vsc0 = _mm256_set1_ps(sc0), vsc1 = _mm256_set1_ps(sc1);
        const __m256 vsc2 = _mm256_set1_ps(sc2), vsc3 = _mm256_set1_ps(sc3);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            const float* xp = xp_base + (g << 6) + sb;
            const __m256 x0 = _mm256_load_ps(xp);
            const __m256 x1 = _mm256_load_ps(xp + 16);
            const __m256 x2 = _mm256_load_ps(xp + 32);
            const __m256 x3 = _mm256_load_ps(xp + 48);
            auto one_sub = [&](const uint8_t* pr, __m256 vsc, __m256& acc) {
                __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pr + 4 + sb)));
                __m256 d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6)), x3,
                           _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3)), x2,
                           _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3)), x1,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b, v3)), x0))));
                acc = _mm256_fmadd_ps(d, vsc, acc);
            };
            one_sub(p0, vsc0, acc0);
            one_sub(p1, vsc1, acc1);
            one_sub(p2, vsc2, acc2);
            one_sub(p3, vsc3, acc3);
        }
        const float xgs = xg[g];
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps(acc0) + mn0;
    out1 = hsum256_ps(acc1) + mn1;
    out2 = hsum256_ps(acc2) + mn2;
    out3 = hsum256_ps(acc3) + mn3;
}

// ---- Q2_G64 DOT (AVX2, zero-spill for M>=2 on 16 YMM registers) ----
template <int M>
static inline void dot_q2_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    if (M >= 2) {
        dot_q2_1row_m<M>(r0, x_ptrs, xg_ptrs, out0);
        dot_q2_1row_m<M>(r1, x_ptrs, xg_ptrs, out1);
        return;
    }
    const __m256i v3 = _mm256_set1_epi32(3);
    __m256 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm256_setzero_ps(); acc1[k] = _mm256_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        const __m256 vsc1 = _mm256_set1_ps(sc1);

        // Two halves of 8 bytes (sub=0: cols 0..7,16..23,32..39,48..55; sub=1: +8)
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 4 + sb)));
            __m256 w00 = _mm256_cvtepi32_ps(_mm256_and_si256(b0, v3));
            __m256 w01 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3));
            __m256 w02 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3));
            __m256 w03 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 6));

            __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 4 + sb)));
            __m256 w10 = _mm256_cvtepi32_ps(_mm256_and_si256(b1, v3));
            __m256 w11 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b1, 2), v3));
            __m256 w12 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b1, 4), v3));
            __m256 w13 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b1, 6));

            const int off = (g << 6) + sb;
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m256 x0 = _mm256_load_ps(xp);
                __m256 x1 = _mm256_load_ps(xp + 16);
                __m256 x2 = _mm256_load_ps(xp + 32);
                __m256 x3 = _mm256_load_ps(xp + 48);
                __m256 d0 = _mm256_fmadd_ps(w03, x3, _mm256_fmadd_ps(w02, x2, _mm256_fmadd_ps(w01, x1, _mm256_mul_ps(w00, x0))));
                __m256 d1 = _mm256_fmadd_ps(w13, x3, _mm256_fmadd_ps(w12, x2, _mm256_fmadd_ps(w11, x1, _mm256_mul_ps(w10, x0))));
                acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
                acc1[k] = _mm256_fmadd_ps(d1, vsc1, acc1[k]);
            }
        }
        for (int k = 0; k < M; ++k) {
            const float xg = xg_ptrs[k][g];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum256_ps(acc0[k]) + mn0[k];
        out1[k] = hsum256_ps(acc1[k]) + mn1[k];
    }
}

// ---- Q2_G128 DOT (AVX2) ----
template <int M>
static inline void dot_q2_128_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    __m256 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm256_setzero_ps(); acc1[k] = _mm256_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP128; ++g) {
        const uint8_t* p0 = r0 + g * Q2_128_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q2_128_GRP_BYTES;
        if ((g & 1) == 0 && g + 8 < N_GRP128) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 288), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 288), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        const __m256 vsc1 = _mm256_set1_ps(sc1);
        for (int half = 0; half < 2; ++half) {
            const int boff = 4 + (half << 4);
            for (int sub = 0; sub < 2; ++sub) {
                const int sb = sub << 3;
                __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + boff + sb)));
                __m256 w00 = _mm256_cvtepi32_ps(_mm256_and_si256(b0, v3));
                __m256 w01 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3));
                __m256 w02 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3));
                __m256 w03 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 6));

                __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + boff + sb)));
                __m256 w10 = _mm256_cvtepi32_ps(_mm256_and_si256(b1, v3));
                __m256 w11 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b1, 2), v3));
                __m256 w12 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b1, 4), v3));
                __m256 w13 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b1, 6));

                const int off = (g << 7) + (half << 6) + sb;
                for (int k = 0; k < M; ++k) {
                    const float* xp = x_ptrs[k] + off;
                    __m256 x0 = _mm256_load_ps(xp);
                    __m256 x1 = _mm256_load_ps(xp + 16);
                    __m256 x2 = _mm256_load_ps(xp + 32);
                    __m256 x3 = _mm256_load_ps(xp + 48);
                    __m256 d0 = _mm256_fmadd_ps(w03, x3, _mm256_fmadd_ps(w02, x2, _mm256_fmadd_ps(w01, x1, _mm256_mul_ps(w00, x0))));
                    __m256 d1 = _mm256_fmadd_ps(w13, x3, _mm256_fmadd_ps(w12, x2, _mm256_fmadd_ps(w11, x1, _mm256_mul_ps(w10, x0))));
                    acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
                    acc1[k] = _mm256_fmadd_ps(d1, vsc1, acc1[k]);
                }
            }
        }
        const int g2 = g << 1;
        for (int k = 0; k < M; ++k) {
            const float xg = xg_ptrs[k][g2] + xg_ptrs[k][g2 + 1];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum256_ps(acc0[k]) + mn0[k];
        out1[k] = hsum256_ps(acc1[k]) + mn1[k];
    }
}

template <int M>
static inline void dot_q2_128_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    __m256 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP128; ++g) {
        const uint8_t* p0 = r0 + g * Q2_128_GRP_BYTES;
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        for (int half = 0; half < 2; ++half) {
            const int boff = 4 + (half << 4);
            for (int sub = 0; sub < 2; ++sub) {
                const int sb = sub << 3;
                __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + boff + sb)));
                __m256 w00 = _mm256_cvtepi32_ps(_mm256_and_si256(b0, v3));
                __m256 w01 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3));
                __m256 w02 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3));
                __m256 w03 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 6));
                const int off = (g << 7) + (half << 6) + sb;
                for (int k = 0; k < M; ++k) {
                    const float* xp = x_ptrs[k] + off;
                    __m256 d0 = _mm256_fmadd_ps(w03, _mm256_load_ps(xp + 48),
                                _mm256_fmadd_ps(w02, _mm256_load_ps(xp + 32),
                                _mm256_fmadd_ps(w01, _mm256_load_ps(xp + 16),
                                _mm256_mul_ps(w00, _mm256_load_ps(xp)))));
                    acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
                }
            }
        }
        const int g2 = g << 1;
        for (int k = 0; k < M; ++k) mn0[k] += m0 * (xg_ptrs[k][g2] + xg_ptrs[k][g2 + 1]);
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum256_ps(acc0[k]) + mn0[k];
}

template <int M>
static inline void dot_q2_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    __m256 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q2_GRP_BYTES;
        if ((g & 3) == 0 && g + 16 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 4 + sb)));
            __m256 w00 = _mm256_cvtepi32_ps(_mm256_and_si256(b0, v3));
            __m256 w01 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3));
            __m256 w02 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3));
            __m256 w03 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 6));
            const int off = (g << 6) + sb;
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m256 d0 = _mm256_fmadd_ps(w03, _mm256_load_ps(xp + 48),
                            _mm256_fmadd_ps(w02, _mm256_load_ps(xp + 32),
                            _mm256_fmadd_ps(w01, _mm256_load_ps(xp + 16),
                            _mm256_mul_ps(w00, _mm256_load_ps(xp)))));
                acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
            }
        }
        for (int k = 0; k < M; ++k) mn0[k] += m0 * xg_ptrs[k][g];
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum256_ps(acc0[k]) + mn0[k];
}

template <int M>
static inline void dot_q2_4rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    dot_q2_1row_m<M>(r0, x_ptrs, xg_ptrs, out0);
    dot_q2_1row_m<M>(r1, x_ptrs, xg_ptrs, out1);
    dot_q2_1row_m<M>(r2, x_ptrs, xg_ptrs, out2);
    dot_q2_1row_m<M>(r3, x_ptrs, xg_ptrs, out3);
}

// ---- Q3_G64 DOT (AVX2, zero-spill for M>=2 on 16 YMM registers) ----
template <int M> static inline void dot_q3_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0);

static inline void dot_q3_fp32_4rows_s1(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* __restrict xp_base, const float* __restrict xg,
    float& out0, float& out1, float& out2, float& out3
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;

    for (int g = 0; g < N_GRP64; ++g) {
        const int boff = g * Q3_GRP_BYTES;
        const uint8_t* p0 = r0 + boff;
        const uint8_t* p1 = r1 + boff;
        const uint8_t* p2 = r2 + boff;
        const uint8_t* p3 = r3 + boff;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + 256), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        load_f16_pair_hw(p2, sc2, m2);
        load_f16_pair_hw(p3, sc3, m3);
        const __m256 vsc0 = _mm256_set1_ps(sc0), vsc1 = _mm256_set1_ps(sc1);
        const __m256 vsc2 = _mm256_set1_ps(sc2), vsc3 = _mm256_set1_ps(sc3);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            const float* xp = xp_base + (g << 6) + sb;
            const __m256 x0 = _mm256_load_ps(xp);
            const __m256 x1 = _mm256_load_ps(xp + 16);
            const __m256 x2 = _mm256_load_ps(xp + 32);
            const __m256 x3 = _mm256_load_ps(xp + 48);
            auto one_sub = [&](const uint8_t* pr, __m256 vsc, __m256& acc) {
                const uint8_t* qh = pr + 20;
                __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pr + 4 + sb)));
                __m256 d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b, 6),                       bitmask8_to_hi4_avx2(qh[6 + sub], v_bitpos, v_zero, v4))), x3,
                           _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3), bitmask8_to_hi4_avx2(qh[4 + sub], v_bitpos, v_zero, v4))), x2,
                           _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3), bitmask8_to_hi4_avx2(qh[2 + sub], v_bitpos, v_zero, v4))), x1,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b, v3),                         bitmask8_to_hi4_avx2(qh[0 + sub], v_bitpos, v_zero, v4))), x0))));
                acc = _mm256_fmadd_ps(d, vsc, acc);
            };
            one_sub(p0, vsc0, acc0);
            one_sub(p1, vsc1, acc1);
            one_sub(p2, vsc2, acc2);
            one_sub(p3, vsc3, acc3);
        }
        const float xgs = xg[g];
        mn0 += m0 * xgs; mn1 += m1 * xgs; mn2 += m2 * xgs; mn3 += m3 * xgs;
    }
    out0 = hsum256_ps(acc0) + mn0;
    out1 = hsum256_ps(acc1) + mn1;
    out2 = hsum256_ps(acc2) + mn2;
    out3 = hsum256_ps(acc3) + mn3;
}

template <int M>
static inline void dot_q3_2rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    if (M >= 2) {
        dot_q3_1row_m<M>(r0, x_ptrs, xg_ptrs, out0);
        dot_q3_1row_m<M>(r1, x_ptrs, xg_ptrs, out1);
        return;
    }
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256 acc0[M], acc1[M];
    float mn0[M], mn1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm256_setzero_ps(); acc1[k] = _mm256_setzero_ps();
        mn0[k] = 0.0f; mn1[k] = 0.0f;
    }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        const uint8_t* p1 = r1 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + 320), _MM_HINT_T0);
        }
        float sc0, m0, sc1, m1;
        load_f16_pair_hw(p0, sc0, m0);
        load_f16_pair_hw(p1, sc1, m1);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        const __m256 vsc1 = _mm256_set1_ps(sc1);
        const uint8_t* qh0 = p0 + 20;
        const uint8_t* qh1 = p1 + 20;

        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 4 + sb)));
            __m256 w00 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b0, v3),                        bitmask8_to_hi4_avx2(qh0[0 + sub], v_bitpos, v_zero, v4)));
            __m256 w01 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3), bitmask8_to_hi4_avx2(qh0[2 + sub], v_bitpos, v_zero, v4)));
            __m256 w02 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3), bitmask8_to_hi4_avx2(qh0[4 + sub], v_bitpos, v_zero, v4)));
            __m256 w03 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b0, 6),                       bitmask8_to_hi4_avx2(qh0[6 + sub], v_bitpos, v_zero, v4)));

            __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 4 + sb)));
            __m256 w10 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b1, v3),                        bitmask8_to_hi4_avx2(qh1[0 + sub], v_bitpos, v_zero, v4)));
            __m256 w11 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b1, 2), v3), bitmask8_to_hi4_avx2(qh1[2 + sub], v_bitpos, v_zero, v4)));
            __m256 w12 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b1, 4), v3), bitmask8_to_hi4_avx2(qh1[4 + sub], v_bitpos, v_zero, v4)));
            __m256 w13 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b1, 6),                       bitmask8_to_hi4_avx2(qh1[6 + sub], v_bitpos, v_zero, v4)));

            const int off = (g << 6) + sb;
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m256 x0 = _mm256_load_ps(xp);
                __m256 x1 = _mm256_load_ps(xp + 16);
                __m256 x2 = _mm256_load_ps(xp + 32);
                __m256 x3 = _mm256_load_ps(xp + 48);
                __m256 d0 = _mm256_fmadd_ps(w03, x3, _mm256_fmadd_ps(w02, x2, _mm256_fmadd_ps(w01, x1, _mm256_mul_ps(w00, x0))));
                __m256 d1 = _mm256_fmadd_ps(w13, x3, _mm256_fmadd_ps(w12, x2, _mm256_fmadd_ps(w11, x1, _mm256_mul_ps(w10, x0))));
                acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
                acc1[k] = _mm256_fmadd_ps(d1, vsc1, acc1[k]);
            }
        }
        for (int k = 0; k < M; ++k) {
            const float xg = xg_ptrs[k][g];
            mn0[k] += m0 * xg;
            mn1[k] += m1 * xg;
        }
    }
    for (int k = 0; k < M; ++k) {
        out0[k] = hsum256_ps(acc0[k]) + mn0[k];
        out1[k] = hsum256_ps(acc1[k]) + mn1[k];
    }
}

template <int M>
static inline void dot_q3_1row_m(
    const uint8_t* __restrict r0,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256 acc0[M];
    float mn0[M];
    for (int k = 0; k < M; ++k) { acc0[k] = _mm256_setzero_ps(); mn0[k] = 0.0f; }
    for (int g = 0; g < N_GRP64; ++g) {
        const uint8_t* p0 = r0 + g * Q3_GRP_BYTES;
        if ((g & 3) == 0 && g + 12 < N_GRP64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 320), _MM_HINT_T0);
        }
        float sc0, m0;
        load_f16_pair_hw(p0, sc0, m0);
        const __m256 vsc0 = _mm256_set1_ps(sc0);
        const uint8_t* qh0 = p0 + 20;
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 4 + sb)));
            __m256 w00 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b0, v3),                        bitmask8_to_hi4_avx2(qh0[0 + sub], v_bitpos, v_zero, v4)));
            __m256 w01 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b0, 2), v3), bitmask8_to_hi4_avx2(qh0[2 + sub], v_bitpos, v_zero, v4)));
            __m256 w02 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b0, 4), v3), bitmask8_to_hi4_avx2(qh0[4 + sub], v_bitpos, v_zero, v4)));
            __m256 w03 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b0, 6),                       bitmask8_to_hi4_avx2(qh0[6 + sub], v_bitpos, v_zero, v4)));
            const int off = (g << 6) + sb;
            for (int k = 0; k < M; ++k) {
                const float* xp = x_ptrs[k] + off;
                __m256 d0 = _mm256_fmadd_ps(w03, _mm256_load_ps(xp + 48),
                            _mm256_fmadd_ps(w02, _mm256_load_ps(xp + 32),
                            _mm256_fmadd_ps(w01, _mm256_load_ps(xp + 16),
                            _mm256_mul_ps(w00, _mm256_load_ps(xp)))));
                acc0[k] = _mm256_fmadd_ps(d0, vsc0, acc0[k]);
            }
        }
        for (int k = 0; k < M; ++k) mn0[k] += m0 * xg_ptrs[k][g];
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum256_ps(acc0[k]) + mn0[k];
}

template <int M>
static inline void dot_q3_4rows_m(
    const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    const uint8_t* __restrict r2, const uint8_t* __restrict r3,
    const float* const* __restrict x_ptrs, const float* const* __restrict xg_ptrs,
    float* __restrict out0, float* __restrict out1, float* __restrict out2, float* __restrict out3
) {
    dot_q3_1row_m<M>(r0, x_ptrs, xg_ptrs, out0);
    dot_q3_1row_m<M>(r1, x_ptrs, xg_ptrs, out1);
    dot_q3_1row_m<M>(r2, x_ptrs, xg_ptrs, out2);
    dot_q3_1row_m<M>(r3, x_ptrs, xg_ptrs, out3);
}

// ---- MXFP4 DOT (AVX2: fast PSHUFB x2-int8 LUT + UE8M0/2, 0 cross-lane vpermps!) ----
static inline void prepare_x_mxfp4_split_simd(
    const void* x_ptr, bool x_is_bf16, int S,
    float* __restrict x_even, float* __restrict x_odd
) {
    const __m256i perm_deint = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    if (x_is_bf16) {
        const uint16_t* xb = static_cast<const uint16_t*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const uint16_t* row = xb + static_cast<size_t>(t) * D_HIDDEN;
            float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
            float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
            for (int i = 0; i < D_HIDDEN; i += 16) {
                __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i))), 16));
                __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8))), 16));
                const int j = i >> 1;
                _mm256_store_ps(ev + j, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(f0, f1, 0x88), perm_deint));
                _mm256_store_ps(od + j, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(f0, f1, 0xDD), perm_deint));
            }
        }
    } else {
        const float* xf = static_cast<const float*>(x_ptr);
        for (int t = 0; t < S; ++t) {
            const float* row = xf + static_cast<size_t>(t) * D_HIDDEN;
            float* ev = x_even + static_cast<size_t>(t) * X_HALF_STRIDE;
            float* od = x_odd  + static_cast<size_t>(t) * X_HALF_STRIDE;
            for (int i = 0; i < D_HIDDEN; i += 16) {
                __m256 f0 = _mm256_loadu_ps(row + i);
                __m256 f1 = _mm256_loadu_ps(row + i + 8);
                const int j = i >> 1;
                _mm256_store_ps(ev + j, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(f0, f1, 0x88), perm_deint));
                _mm256_store_ps(od + j, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(f0, f1, 0xDD), perm_deint));
            }
        }
    }
}

static inline void decode_8bytes_raw_avx2(
    const uint8_t* ptr, const __m256& lut_pos, const __m256i& mask07, const __m256i& mask08,
    __m256& w_lo, __m256& w_hi
) {
    __m256i raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)));
    __m256i lo_m = _mm256_and_si256(raw, mask07);
    __m256i lo_s = _mm256_slli_epi32(_mm256_and_si256(raw, mask08), 28);
    w_lo = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut_pos, lo_m), _mm256_castsi256_ps(lo_s));
    __m256i hi_n = _mm256_srli_epi32(raw, 4);
    __m256i hi_m = _mm256_and_si256(hi_n, mask07);
    __m256i hi_s = _mm256_slli_epi32(_mm256_and_si256(hi_n, mask08), 28);
    w_hi = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut_pos, hi_m), _mm256_castsi256_ps(hi_s));
}

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_1row_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0
) {
    const __m128i lut_i8 = _mm_load_si128(reinterpret_cast<const __m128i*>(g_fp4_lut16_i8x2));
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const float* xe_p[M];
    const float* xo_p[M];
    __m256 acc0[M];
    for (int k = 0; k < M; ++k) {
        xe_p[k] = xe_ptrs[k];
        xo_p[k] = xo_ptrs[k];
        acc0[k] = _mm256_setzero_ps();
    }
    _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
    if (N_BLKS > 128) _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
    for (int b = 0; b < N_BLKS; ++b) {
        const int off = b << 4;
        if ((b & 3) == 0 && b + 16 < N_BLKS) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
        }
        const __m256 sc0 = _mm256_set1_ps(g_ue8m0_lut_half[s0[b]]);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off));
        __m128i lb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, m0f));
        __m128i hb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
        {
            __m256 wl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lb)), sc0);
            __m256 wh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hb)), sc0);
            for (int k = 0; k < M; ++k) {
                acc0[k] = _mm256_fmadd_ps(wl, _mm256_load_ps(xe_p[k] + off), acc0[k]);
                acc0[k] = _mm256_fmadd_ps(wh, _mm256_load_ps(xo_p[k] + off), acc0[k]);
            }
        }
        {
            __m256 wl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lb, 8))), sc0);
            __m256 wh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hb, 8))), sc0);
            for (int k = 0; k < M; ++k) {
                acc0[k] = _mm256_fmadd_ps(wl, _mm256_load_ps(xe_p[k] + off + 8), acc0[k]);
                acc0[k] = _mm256_fmadd_ps(wh, _mm256_load_ps(xo_p[k] + off + 8), acc0[k]);
            }
        }
    }
    for (int k = 0; k < M; ++k) out0[k] = hsum256_ps(acc0[k]);
}

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_2rows_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const uint8_t* __restrict w1, const uint8_t* __restrict s1,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0, float* __restrict out1
) {
    if (M >= 4) {
        dot_mxfp4_1row_m<M, N_BLKS>(w0, s0, xe_ptrs, xo_ptrs, out0);
        dot_mxfp4_1row_m<M, N_BLKS>(w1, s1, xe_ptrs, xo_ptrs, out1);
        return;
    }
    const __m128i lut_i8 = _mm_load_si128(reinterpret_cast<const __m128i*>(g_fp4_lut16_i8x2));
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const float* xe_p[M];
    const float* xo_p[M];
    __m256 acc0[M], acc1[M];
    for (int k = 0; k < M; ++k) {
        xe_p[k] = xe_ptrs[k];
        xo_p[k] = xo_ptrs[k];
        acc0[k] = _mm256_setzero_ps();
        acc1[k] = _mm256_setzero_ps();
    }
    _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
    if (N_BLKS > 128) {
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
    }
    for (int b = 0; b < N_BLKS; ++b) {
        const int off = b << 4;
        if ((b & 3) == 0 && b + 16 < N_BLKS) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
        }
        const __m256 sc0 = _mm256_set1_ps(g_ue8m0_lut_half[s0[b]]);
        const __m256 sc1 = _mm256_set1_ps(g_ue8m0_lut_half[s1[b]]);
        __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off));
        __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off));
        __m128i l0 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(r0, m0f));
        __m128i h0 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(r0, 4), m0f));
        __m128i l1 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(r1, m0f));
        __m128i h1 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(r1, 4), m0f));
        {
            __m256 w0l = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l0)), sc0);
            __m256 w0h = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h0)), sc0);
            __m256 w1l = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l1)), sc1);
            __m256 w1h = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h1)), sc1);
            for (int k = 0; k < M; ++k) {
                __m256 xe = _mm256_load_ps(xe_p[k] + off);
                __m256 xo = _mm256_load_ps(xo_p[k] + off);
                acc0[k] = _mm256_fmadd_ps(w0l, xe, acc0[k]);
                acc0[k] = _mm256_fmadd_ps(w0h, xo, acc0[k]);
                acc1[k] = _mm256_fmadd_ps(w1l, xe, acc1[k]);
                acc1[k] = _mm256_fmadd_ps(w1h, xo, acc1[k]);
            }
        }
        {
            __m256 w0l = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l0, 8))), sc0);
            __m256 w0h = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h0, 8))), sc0);
            __m256 w1l = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l1, 8))), sc1);
            __m256 w1h = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h1, 8))), sc1);
            for (int k = 0; k < M; ++k) {
                __m256 xe = _mm256_load_ps(xe_p[k] + off + 8);
                __m256 xo = _mm256_load_ps(xo_p[k] + off + 8);
                acc0[k] = _mm256_fmadd_ps(w0l, xe, acc0[k]);
                acc0[k] = _mm256_fmadd_ps(w0h, xo, acc0[k]);
                acc1[k] = _mm256_fmadd_ps(w1l, xe, acc1[k]);
                acc1[k] = _mm256_fmadd_ps(w1h, xo, acc1[k]);
            }
        }
    }
    for (int k = 0; k < M; ++k) { out0[k] = hsum256_ps(acc0[k]); out1[k] = hsum256_ps(acc1[k]); }
}

template <int M, int N_BLKS>
struct DotMxfp4_4RowsAvx2 {
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        dot_mxfp4_2rows_m<M, N_BLKS>(w0, s0, w1, s1, xe_ptrs, xo_ptrs, out0, out1);
        dot_mxfp4_2rows_m<M, N_BLKS>(w2, s2, w3, s3, xe_ptrs, xo_ptrs, out2, out3);
    }
};

// AVX2 M == 1: true 4-row fused kernel (12 YMMs peak, 0 spills, xe/xo loaded ONCE per 4 rows!)
template <int N_BLKS>
struct DotMxfp4_4RowsAvx2<1, N_BLKS> {
    static inline void run(
        const uint8_t* __restrict w0, const uint8_t* __restrict s0,
        const uint8_t* __restrict w1, const uint8_t* __restrict s1,
        const uint8_t* __restrict w2, const uint8_t* __restrict s2,
        const uint8_t* __restrict w3, const uint8_t* __restrict s3,
        const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
        float* __restrict out0, float* __restrict out1,
        float* __restrict out2, float* __restrict out3
    ) {
        const __m128i lut_i8 = _mm_load_si128(reinterpret_cast<const __m128i*>(g_fp4_lut16_i8x2));
        const __m128i m0f    = _mm_set1_epi8(0x0F);
        const float* __restrict xe0 = xe_ptrs[0];
        const float* __restrict xo0 = xo_ptrs[0];
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        _mm_prefetch(reinterpret_cast<const char*>(s0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s2 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s3 + 64), _MM_HINT_T0);
        if (N_BLKS > 128) {
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s2 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + 128), _MM_HINT_T0);
        }
        for (int b = 0; b < N_BLKS; ++b) {
            const int off = b << 4;
            if ((b & 3) == 0 && b + 16 < N_BLKS) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 256), _MM_HINT_T0);
            }
            const __m256 xe_a = _mm256_load_ps(xe0 + off);
            const __m256 xo_a = _mm256_load_ps(xo0 + off);
            const __m256 xe_b = _mm256_load_ps(xe0 + off + 8);
            const __m256 xo_b = _mm256_load_ps(xo0 + off + 8);
            {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + off));
                __m128i lb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, m0f));
                __m128i hb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                __m256 t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lb)), xe_a,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hb)), xo_a));
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lb, 8))), xe_b, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hb, 8))), xo_b, t);
                acc0 = _mm256_fmadd_ps(t, _mm256_set1_ps(g_ue8m0_lut_half[s0[b]]), acc0);
            }
            {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + off));
                __m128i lb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, m0f));
                __m128i hb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                __m256 t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lb)), xe_a,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hb)), xo_a));
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lb, 8))), xe_b, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hb, 8))), xo_b, t);
                acc1 = _mm256_fmadd_ps(t, _mm256_set1_ps(g_ue8m0_lut_half[s1[b]]), acc1);
            }
            {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + off));
                __m128i lb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, m0f));
                __m128i hb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                __m256 t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lb)), xe_a,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hb)), xo_a));
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lb, 8))), xe_b, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hb, 8))), xo_b, t);
                acc2 = _mm256_fmadd_ps(t, _mm256_set1_ps(g_ue8m0_lut_half[s2[b]]), acc2);
            }
            {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + off));
                __m128i lb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, m0f));
                __m128i hb  = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                __m256 t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lb)), xe_a,
                           _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hb)), xo_a));
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lb, 8))), xe_b, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hb, 8))), xo_b, t);
                acc3 = _mm256_fmadd_ps(t, _mm256_set1_ps(g_ue8m0_lut_half[s3[b]]), acc3);
            }
        }
        out0[0] = hsum256_ps(acc0);
        out1[0] = hsum256_ps(acc1);
        out2[0] = hsum256_ps(acc2);
        out3[0] = hsum256_ps(acc3);
    }
};

template <int M, int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_4rows_m(
    const uint8_t* __restrict w0, const uint8_t* __restrict s0,
    const uint8_t* __restrict w1, const uint8_t* __restrict s1,
    const uint8_t* __restrict w2, const uint8_t* __restrict s2,
    const uint8_t* __restrict w3, const uint8_t* __restrict s3,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) {
    DotMxfp4_4RowsAvx2<M, N_BLKS>::run(w0, s0, w1, s1, w2, s2, w3, s3, xe_ptrs, xo_ptrs, out0, out1, out2, out3);
}

template <int M>
static inline void dot_mxfp4_gate_up_2rows_m(
    const uint8_t* __restrict w1_r0, const uint8_t* __restrict s1_r0,
    const uint8_t* __restrict w1_r1, const uint8_t* __restrict s1_r1,
    const uint8_t* __restrict w3_r0, const uint8_t* __restrict s3_r0,
    const uint8_t* __restrict w3_r1, const uint8_t* __restrict s3_r1,
    const float* const* __restrict xe_ptrs, const float* const* __restrict xo_ptrs,
    float* __restrict g0, float* __restrict g1,
    float* __restrict u0, float* __restrict u1
) {
    if (M == 1) {
        dot_mxfp4_4rows_m<1, GU_STRIDE_S>(
            w1_r0, s1_r0, w1_r1, s1_r1, w3_r0, s3_r0, w3_r1, s3_r1,
            xe_ptrs, xo_ptrs, g0, g1, u0, u1
        );
    } else if (M <= 3) {
        // 2-row fused (w1_r0 + w3_r0) then (w1_r1 + w3_r1): <= 14 YMMs, 0 register spills!
        dot_mxfp4_2rows_m<M, GU_STRIDE_S>(w1_r0, s1_r0, w3_r0, s3_r0, xe_ptrs, xo_ptrs, g0, u0);
        dot_mxfp4_2rows_m<M, GU_STRIDE_S>(w1_r1, s1_r1, w3_r1, s3_r1, xe_ptrs, xo_ptrs, g1, u1);
    } else {
        // Spill-free 1-row for M >= 4 on 16-YMM AVX2
        dot_mxfp4_1row_m<M, GU_STRIDE_S>(w1_r0, s1_r0, xe_ptrs, xo_ptrs, g0);
        dot_mxfp4_1row_m<M, GU_STRIDE_S>(w3_r0, s3_r0, xe_ptrs, xo_ptrs, u0);
        dot_mxfp4_1row_m<M, GU_STRIDE_S>(w1_r1, s1_r1, xe_ptrs, xo_ptrs, g1);
        dot_mxfp4_1row_m<M, GU_STRIDE_S>(w3_r1, s3_r1, xe_ptrs, xo_ptrs, u1);
    }
}

// ---- SAXPY AVX2 ----
template <int Q>
static inline void saxpy_q2_row_t_q(
    const uint8_t* __restrict row_slice, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q2_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 4 + sb)));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_and_si256(b, v3));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6));
            const int off = (lg << 6) + sb;
            for (int q = 0; q < Q; ++q) {
                __m256 vasc = _mm256_set1_ps(a[q] * sc);
                __m256 vamn = _mm256_set1_ps(a[q] * mn);
                float* d = dst[q] + off;
                _mm256_store_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_add_ps(_mm256_load_ps(d),      vamn)));
                _mm256_store_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_add_ps(_mm256_load_ps(d + 16), vamn)));
                _mm256_store_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_add_ps(_mm256_load_ps(d + 32), vamn)));
                _mm256_store_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_add_ps(_mm256_load_ps(d + 48), vamn)));
            }
        }
    }
}

template <int Q>
static inline void saxpy_q3_row_t_q(
    const uint8_t* __restrict row_slice, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const uint8_t* p = row_slice + lg * Q3_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(p, sc, mn);
        const uint8_t* qh = p + 20;
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 4 + sb)));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b, v3),                        bitmask8_to_hi4_avx2(qh[0 + sub], v_bitpos, v_zero, v4)));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3), bitmask8_to_hi4_avx2(qh[2 + sub], v_bitpos, v_zero, v4)));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3), bitmask8_to_hi4_avx2(qh[4 + sub], v_bitpos, v_zero, v4)));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b, 6),                       bitmask8_to_hi4_avx2(qh[6 + sub], v_bitpos, v_zero, v4)));
            const int off = (lg << 6) + sb;
            for (int q = 0; q < Q; ++q) {
                __m256 vasc = _mm256_set1_ps(a[q] * sc);
                __m256 vamn = _mm256_set1_ps(a[q] * mn);
                float* d = dst[q] + off;
                _mm256_store_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_add_ps(_mm256_load_ps(d),      vamn)));
                _mm256_store_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_add_ps(_mm256_load_ps(d + 16), vamn)));
                _mm256_store_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_add_ps(_mm256_load_ps(d + 32), vamn)));
                _mm256_store_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_add_ps(_mm256_load_ps(d + 48), vamn)));
            }
        }
    }
}

template <int Q>
static inline void saxpy_q2_128_row_t_q(
    const uint8_t* __restrict row_base, int g_start, int n_grps,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lg = 0; lg < n_grps; ++lg) {
        const int g64  = g_start + lg;
        const int g128 = g64 >> 1;
        const int half = g64 & 1;
        const uint8_t* gp = row_base + g128 * Q2_128_GRP_BYTES;
        float sc, mn;
        load_f16_pair_hw(gp, sc, mn);
        const int boff = 4 + (half << 4);
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = sub << 3;
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + boff + sb)));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_and_si256(b, v3));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6));
            const int off = (lg << 6) + sb;
            for (int q = 0; q < Q; ++q) {
                __m256 vasc = _mm256_set1_ps(a[q] * sc);
                __m256 vamn = _mm256_set1_ps(a[q] * mn);
                float* d = dst[q] + off;
                _mm256_store_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_add_ps(_mm256_load_ps(d),      vamn)));
                _mm256_store_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_add_ps(_mm256_load_ps(d + 16), vamn)));
                _mm256_store_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_add_ps(_mm256_load_ps(d + 32), vamn)));
                _mm256_store_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_add_ps(_mm256_load_ps(d + 48), vamn)));
            }
        }
    }
}

template <int Q>
static inline void saxpy_mxfp4_row_t_q(
    const uint8_t* __restrict w_slice, const uint8_t* __restrict s_slice, int n_blks32,
    const float* __restrict a_vals, float* const* __restrict acc_ptrs
) {
    const __m256 lut_pos = _mm256_load_ps(g_fp4_lut8_pos);
    const __m256i mask07 = _mm256_set1_epi32(0x07);
    const __m256i mask08 = _mm256_set1_epi32(0x08);
    float a[Q]; float* dst[Q];
    for (int q = 0; q < Q; ++q) { a[q] = a_vals[q]; dst[q] = acc_ptrs[q]; }
    for (int lb = 0; lb < n_blks32; ++lb) {
        const float sf = g_ue8m0_lut[s_slice[lb]];
        const uint8_t* bp = w_slice + (lb << 4);
        __m256 wlo_a, whi_a, wlo_b, whi_b;
        decode_8bytes_raw_avx2(bp,     lut_pos, mask07, mask08, wlo_a, whi_a);
        decode_8bytes_raw_avx2(bp + 8, lut_pos, mask07, mask08, wlo_b, whi_b);
        const int off = lb << 5;
        for (int q = 0; q < Q; ++q) {
            __m256 scq = _mm256_set1_ps(a[q] * sf);
            float* d = dst[q] + off;
            _mm256_store_ps(d,      _mm256_fmadd_ps(wlo_a, scq, _mm256_load_ps(d)));
            _mm256_store_ps(d + 8,  _mm256_fmadd_ps(wlo_b, scq, _mm256_load_ps(d + 8)));
            _mm256_store_ps(d + 16, _mm256_fmadd_ps(whi_a, scq, _mm256_load_ps(d + 16)));
            _mm256_store_ps(d + 24, _mm256_fmadd_ps(whi_b, scq, _mm256_load_ps(d + 24)));
        }
    }
}

static inline __m256 ue8m0_8_to_f32_avx2(const uint8_t* __restrict sp) {
    __m256i e    = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp)));
    __m256i bits = _mm256_slli_epi32(e, 23);
    const __m256i v0   = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i vsub = _mm256_set1_epi32(0x00400000);
    bits = _mm256_blendv_epi8(bits, vsub, _mm256_cmpeq_epi32(e, v0));
    bits = _mm256_blendv_epi8(bits, v0,   _mm256_cmpeq_epi32(e, v255));
    return _mm256_castsi256_ps(bits);
}

// 100% Bit-Exact jb-factored Universal AVX2 S=1 Phase-3 Kernel for FMT_MXFP4_EXACT_T (0 register spills!)
static inline void down_t_exact_mxfp4_s1_avx2(
    const uint8_t* __restrict base_ptr,
    const uint16_t* __restrict active_ch, const float* __restrict active_a, int n2,
    int g_start, int n_grps, float* __restrict acc_ptr
) {
    if (n2 <= 0 || n_grps <= 0) return;
    const __m256  lut_pos = _mm256_load_ps(g_fp4_lut8_pos);
    const __m256i mask07  = _mm256_set1_epi32(0x07);
    const __m256i mask08  = _mm256_set1_epi32(0x08);
    const uint8_t* dwt_base = base_ptr + OFF_DN_W;
    const uint8_t* dst_base = base_ptr + OFF_DN_S;

    for (int lg = 0; lg < n_grps; ++lg) {
        const int g_tile = g_start + lg;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* dwt = dwt_base + (static_cast<size_t>(g_tile) << 5) + (static_cast<size_t>(h) << 4);
            const size_t col_off = (static_cast<size_t>(g_tile) << 6) + (static_cast<size_t>(h) << 5);
            float* d = acc_ptr + (lg << 6) + (h << 5);
            __m256 r0 = _mm256_load_ps(d);
            __m256 r1 = _mm256_load_ps(d + 8);
            __m256 r2 = _mm256_load_ps(d + 16);
            __m256 r3 = _mm256_load_ps(d + 24);

            int p = 0;
            while (p < n2) {
                const int jb = static_cast<int>(active_ch[p]) >> 5;
                int p_end = p + 1;
                while (p_end < n2 && (static_cast<int>(active_ch[p_end]) >> 5) == jb) ++p_end;

                const uint8_t* sp = dst_base + static_cast<size_t>(jb) * D_HIDDEN + col_off;
                _mm_prefetch(reinterpret_cast<const char*>(sp), _MM_HINT_T0);

                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                for (int q = p; q < p_end; ++q) {
                    if (q + 6 < n2) {
                        _mm_prefetch(reinterpret_cast<const char*>(dwt + static_cast<size_t>(active_ch[q + 6]) * DNT_STRIDE_B), _MM_HINT_T0);
                    }
                    const __m256 va = _mm256_set1_ps(active_a[q]);
                    const uint8_t* bp = dwt + static_cast<size_t>(active_ch[q]) * DNT_STRIDE_B;
                    __m256 wlo_a, whi_a, wlo_b, whi_b;
                    decode_8bytes_raw_avx2(bp,     lut_pos, mask07, mask08, wlo_a, whi_a);
                    decode_8bytes_raw_avx2(bp + 8, lut_pos, mask07, mask08, wlo_b, whi_b);
                    b0 = _mm256_fmadd_ps(wlo_a, va, b0);
                    b1 = _mm256_fmadd_ps(wlo_b, va, b1);
                    b2 = _mm256_fmadd_ps(whi_a, va, b2);
                    b3 = _mm256_fmadd_ps(whi_b, va, b3);
                }

                r0 = _mm256_fmadd_ps(b0, ue8m0_8_to_f32_avx2(sp),      r0);
                r1 = _mm256_fmadd_ps(b1, ue8m0_8_to_f32_avx2(sp + 8),  r1);
                r2 = _mm256_fmadd_ps(b2, ue8m0_8_to_f32_avx2(sp + 16), r2);
                r3 = _mm256_fmadd_ps(b3, ue8m0_8_to_f32_avx2(sp + 24), r3);
                p = p_end;
            }
            _mm256_store_ps(d,      r0);
            _mm256_store_ps(d + 8,  r1);
            _mm256_store_ps(d + 16, r2);
            _mm256_store_ps(d + 24, r3);
        }
    }
}

static inline void saxpy_exact_mxfp4_jb_avx2(
    const uint8_t* __restrict base_ptr, int jb,
    const uint16_t* __restrict j_list, int n_j,
    int m, const float* __restrict a_mat, int a_stride,
    int g_start, int n_grps, float* const* __restrict acc_ptrs
) {
    if (n_j <= 0 || m <= 0 || n_grps <= 0) return;
    const __m256  lut_pos = _mm256_load_ps(g_fp4_lut8_pos);
    const __m256i mask07  = _mm256_set1_epi32(0x07);
    const __m256i mask08  = _mm256_set1_epi32(0x08);
    const uint8_t* dwt = base_ptr + OFF_DN_W + (static_cast<size_t>(g_start) << 5);
    const uint8_t* sr  = base_ptr + OFF_DN_S + static_cast<size_t>(jb) * D_HIDDEN + (static_cast<size_t>(g_start) << 6);
    for (int lg = 0; lg < n_grps; ++lg) {
        for (int h = 0; h < 2; ++h) {
            const uint8_t* sp = sr + (lg << 6) + (h << 5);
            const __m256 s0 = ue8m0_8_to_f32_avx2(sp);
            const __m256 s1 = ue8m0_8_to_f32_avx2(sp + 8);
            const __m256 s2 = ue8m0_8_to_f32_avx2(sp + 16);
            const __m256 s3 = ue8m0_8_to_f32_avx2(sp + 24);
            const int off = (lg << 6) + (h << 5);
            for (int k = 0; k < m; ++k) {
                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                for (int q = 0; q < n_j; ++q) {
                    const float av = a_mat[static_cast<size_t>(q) * a_stride + k];
                    if (av == 0.0f) continue;
                    const __m256 vav = _mm256_set1_ps(av);
                    const uint8_t* bp = dwt + static_cast<size_t>(j_list[q]) * DNT_STRIDE_B + (lg << 5) + (h << 4);
                    __m256 wlo_a, whi_a, wlo_b, whi_b;
                    decode_8bytes_raw_avx2(bp,     lut_pos, mask07, mask08, wlo_a, whi_a);
                    decode_8bytes_raw_avx2(bp + 8, lut_pos, mask07, mask08, wlo_b, whi_b);
                    b0 = _mm256_fmadd_ps(wlo_a, vav, b0);
                    b1 = _mm256_fmadd_ps(wlo_b, vav, b1);
                    b2 = _mm256_fmadd_ps(whi_a, vav, b2);
                    b3 = _mm256_fmadd_ps(whi_b, vav, b3);
                }
                float* d = acc_ptrs[k] + off;
                _mm256_store_ps(d,      _mm256_fmadd_ps(b0, s0, _mm256_load_ps(d)));
                _mm256_store_ps(d + 8,  _mm256_fmadd_ps(b1, s1, _mm256_load_ps(d + 8)));
                _mm256_store_ps(d + 16, _mm256_fmadd_ps(b2, s2, _mm256_load_ps(d + 16)));
                _mm256_store_ps(d + 24, _mm256_fmadd_ps(b3, s3, _mm256_load_ps(d + 24)));
            }
        }
    }
}

// ---- REGISTER-TILED MULTI-TOKEN FUSED `down_T` KERNELS (UNIVERSAL AVX2, ZERO SPILLS!) ----
// 16-YMM register-budgeted: M=1 holds 1 full 64-col group (8 YMMs); M=2/3 holds 1 half-group (32 cols: 8/12 YMMs).
// PB=128 outer row tiling keeps all groups of the 128 rows 100% L1/L2-hot -> exact 1x DDR5 streaming!
template <bool DENSE, bool DO_PREFETCH>
static inline void down_t_fused_q2_full1_avx2(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int p0, int p1, int cg, int n_grps,
    float* __restrict acc_p, float* __restrict bias_p
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const int off = cg << 6;
    float* d = acc_p + off;
    __m256 r0a = _mm256_load_ps(d),      r1a = _mm256_load_ps(d + 16);
    __m256 r2a = _mm256_load_ps(d + 32), r3a = _mm256_load_ps(d + 48);
    __m256 r0b = _mm256_load_ps(d + 8),  r1b = _mm256_load_ps(d + 24);
    __m256 r2b = _mm256_load_ps(d + 40), r3b = _mm256_load_ps(d + 56);
    float b_acc = bias_p[cg];

    if (DO_PREFETCH) {
        const int prime_end = std::min(p1, p0 + 8);
        for (int q = p0; q < prime_end; ++q) {
            const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
        }
    }
    const size_t cg_off_b = static_cast<size_t>(cg) * Q2_GRP_BYTES;
    for (int p = p0; p < p1; ++p) {
        if (DO_PREFETCH && p + 8 < p1) {
            const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
        }
        const int j = DENSE ? p : static_cast<int>(active_ch[p]);
        const uint8_t* gp = dnt_slice + static_cast<size_t>(j) * Q2_ROW_BYTES + cg_off_b;
        const float a0 = a_inter[static_cast<size_t>(p) * m_stride];
        float sc, mn;
        load_f16_pair_hw(gp, sc, mn);
        b_acc += a0 * mn;
        const __m256 vasc = _mm256_set1_ps(a0 * sc);
        __m256i ba = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4)));
        r0a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(ba, v3)),                        vasc, r0a);
        r1a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(ba, 2), v3)), vasc, r1a);
        r2a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(ba, 4), v3)), vasc, r2a);
        r3a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(ba, 6)),                       vasc, r3a);
        __m256i bb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 12)));
        r0b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(bb, v3)),                        vasc, r0b);
        r1b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(bb, 2), v3)), vasc, r1b);
        r2b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(bb, 4), v3)), vasc, r2b);
        r3b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(bb, 6)),                       vasc, r3b);
    }
    _mm256_store_ps(d,      r0a); _mm256_store_ps(d + 16, r1a);
    _mm256_store_ps(d + 32, r2a); _mm256_store_ps(d + 48, r3a);
    _mm256_store_ps(d + 8,  r0b); _mm256_store_ps(d + 24, r1b);
    _mm256_store_ps(d + 40, r2b); _mm256_store_ps(d + 56, r3b);
    bias_p[cg] = b_acc;
}

template <int M, bool DENSE, bool DO_PREFETCH>
static inline void down_t_fused_q2_half_avx2(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int p0, int p1, int cg, int n_grps,
    float* const* __restrict acc_ptrs, float* const* __restrict bias_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const size_t cg_off_b = static_cast<size_t>(cg) * Q2_GRP_BYTES;
    float b_loc[M];
    for (int k = 0; k < M; ++k) b_loc[k] = 0.0f;
    // Process sub=0 (32 cols) then sub=1 (32 cols): 4*M YMMs <= 12 YMMs for M<=3 (ZERO spills!)
    for (int sub = 0; sub < 2; ++sub) {
        const int sb = sub << 3;
        const int off = (cg << 6) + sb;
        __m256 r0[M], r1[M], r2[M], r3[M];
        for (int k = 0; k < M; ++k) {
            const float* d = acc_ptrs[k] + off;
            r0[k] = _mm256_load_ps(d);
            r1[k] = _mm256_load_ps(d + 16);
            r2[k] = _mm256_load_ps(d + 32);
            r3[k] = _mm256_load_ps(d + 48);
        }
        if (DO_PREFETCH && sub == 0) {
            const int prime_end = std::min(p1, p0 + 8);
            for (int q = p0; q < prime_end; ++q) {
                const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
                const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
            }
        }
        for (int p = p0; p < p1; ++p) {
            if (DO_PREFETCH && sub == 0 && p + 8 < p1) {
                const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
                const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q2_ROW_BYTES);
                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
            }
            const int j = DENSE ? p : static_cast<int>(active_ch[p]);
            const uint8_t* gp = dnt_slice + static_cast<size_t>(j) * Q2_ROW_BYTES + cg_off_b;
            const float* ap = a_inter + static_cast<size_t>(p) * m_stride;
            float sc, mn;
            load_f16_pair_hw(gp, sc, mn);
            float asc[M];
            for (int k = 0; k < M; ++k) {
                const float ak = ap[k];
                if (sub == 0) b_loc[k] += ak * mn;
                asc[k] = ak * sc;
            }
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4 + sb)));
            __m256 w = _mm256_cvtepi32_ps(_mm256_and_si256(b, v3));
            for (int k = 0; k < M; ++k) r0[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r0[k]);
            w = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3));
            for (int k = 0; k < M; ++k) r1[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r1[k]);
            w = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3));
            for (int k = 0; k < M; ++k) r2[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r2[k]);
            w = _mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6));
            for (int k = 0; k < M; ++k) r3[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r3[k]);
        }
        for (int k = 0; k < M; ++k) {
            float* d = acc_ptrs[k] + off;
            _mm256_store_ps(d,      r0[k]);
            _mm256_store_ps(d + 16, r1[k]);
            _mm256_store_ps(d + 32, r2[k]);
            _mm256_store_ps(d + 48, r3[k]);
        }
    }
    for (int k = 0; k < M; ++k) bias_ptrs[k][cg] += b_loc[k];
}

template <int M, bool DENSE, bool DO_PREFETCH>
static inline void down_t_fused_q3_half_avx2(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int p0, int p1, int cg, int n_grps,
    float* const* __restrict acc_ptrs, float* const* __restrict bias_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const size_t cg_off_b = static_cast<size_t>(cg) * Q3_GRP_BYTES;
    float b_loc[M];
    for (int k = 0; k < M; ++k) b_loc[k] = 0.0f;
    // M <= 2 -> 8 accumulator YMMs + 7 work YMMs = 15 YMMs <= 16 YMMs (ZERO spills!)
    for (int sub = 0; sub < 2; ++sub) {
        const int sb = sub << 3;
        const int off = (cg << 6) + sb;
        __m256 r0[M], r1[M], r2[M], r3[M];
        for (int k = 0; k < M; ++k) {
            const float* d = acc_ptrs[k] + off;
            r0[k] = _mm256_load_ps(d);
            r1[k] = _mm256_load_ps(d + 16);
            r2[k] = _mm256_load_ps(d + 32);
            r3[k] = _mm256_load_ps(d + 48);
        }
        if (DO_PREFETCH && sub == 0) {
            const int prime_end = std::min(p1, p0 + 8);
            for (int q = p0; q < prime_end; ++q) {
                const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
                const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
                if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
            }
        }
        for (int p = p0; p < p1; ++p) {
            if (DO_PREFETCH && sub == 0 && p + 8 < p1) {
                const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
                const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
                if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
            }
            const int j = DENSE ? p : static_cast<int>(active_ch[p]);
            const uint8_t* gp = dnt_slice + static_cast<size_t>(j) * Q3_ROW_BYTES + cg_off_b;
            const float* ap = a_inter + static_cast<size_t>(p) * m_stride;
            float sc, mn;
            load_f16_pair_hw(gp, sc, mn);
            float asc[M];
            for (int k = 0; k < M; ++k) {
                const float ak = ap[k];
                if (sub == 0) b_loc[k] += ak * mn;
                asc[k] = ak * sc;
            }
            const uint8_t* qh = gp + 20;
            __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4 + sb)));
            __m256 w = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b, v3), bitmask8_to_hi4_avx2(qh[0 + sub], v_bitpos, v_zero, v4)));
            for (int k = 0; k < M; ++k) r0[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r0[k]);
            w = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3), bitmask8_to_hi4_avx2(qh[2 + sub], v_bitpos, v_zero, v4)));
            for (int k = 0; k < M; ++k) r1[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r1[k]);
            w = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3), bitmask8_to_hi4_avx2(qh[4 + sub], v_bitpos, v_zero, v4)));
            for (int k = 0; k < M; ++k) r2[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r2[k]);
            w = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b, 6), bitmask8_to_hi4_avx2(qh[6 + sub], v_bitpos, v_zero, v4)));
            for (int k = 0; k < M; ++k) r3[k] = _mm256_fmadd_ps(w, _mm256_set1_ps(asc[k]), r3[k]);
        }
        for (int k = 0; k < M; ++k) {
            float* d = acc_ptrs[k] + off;
            _mm256_store_ps(d,      r0[k]);
            _mm256_store_ps(d + 16, r1[k]);
            _mm256_store_ps(d + 32, r2[k]);
            _mm256_store_ps(d + 48, r3[k]);
        }
    }
    for (int k = 0; k < M; ++k) bias_ptrs[k][cg] += b_loc[k];
}

// 1-Pass Q3_G64 AVX2 for M=3..5: unpacks each Q3 group ONCE across ALL M tokens (avoids 3x bitmask unpack!),
// hoists scalar bias_g (0 vamn adds), and prefetches 8 rows ahead into L1-resident acc_ptrs!
template <int M, bool DENSE>
static inline void down_t_fused_q3_1pass_avx2(
    const uint8_t* __restrict dnt_slice, const uint16_t* __restrict active_ch,
    const float* __restrict a_inter, int m_stride,
    int n2, int n_grps,
    float* const* __restrict acc_ptrs, float* const* __restrict bias_ptrs
) {
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const int prime_end = std::min(n2, 8);
    for (int q = 0; q < prime_end; ++q) {
        const int j_pf = DENSE ? q : static_cast<int>(active_ch[q]);
        const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
        _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
        if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
        if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
    }
    for (int p = 0; p < n2; ++p) {
        if (p + 8 < n2) {
            const int j_pf = DENSE ? (p + 8) : static_cast<int>(active_ch[p + 8]);
            const char* pf = reinterpret_cast<const char*>(dnt_slice + static_cast<size_t>(j_pf) * Q3_ROW_BYTES);
            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
            if (n_grps >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
            if (n_grps >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
        const int j = DENSE ? p : static_cast<int>(active_ch[p]);
        const uint8_t* rowp = dnt_slice + static_cast<size_t>(j) * Q3_ROW_BYTES;
        const float* ap = a_inter + static_cast<size_t>(p) * m_stride;
        float av[M];
        for (int k = 0; k < M; ++k) av[k] = ap[k];
        for (int lg = 0; lg < n_grps; ++lg) {
            const uint8_t* gp = rowp + lg * Q3_GRP_BYTES;
            float sc, mn;
            load_f16_pair_hw(gp, sc, mn);
            float asc[M];
            for (int k = 0; k < M; ++k) {
                bias_ptrs[k][lg] += av[k] * mn;
                asc[k] = av[k] * sc;
            }
            const uint8_t* qh = gp + 20;
            for (int sub = 0; sub < 2; ++sub) {
                const int sb = sub << 3;
                const int off = (lg << 6) + sb;
                __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4 + sb)));
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b, v3),                        bitmask8_to_hi4_avx2(qh[0 + sub], v_bitpos, v_zero, v4)));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3), bitmask8_to_hi4_avx2(qh[2 + sub], v_bitpos, v_zero, v4)));
                __m256 w2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3), bitmask8_to_hi4_avx2(qh[4 + sub], v_bitpos, v_zero, v4)));
                __m256 w3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b, 6),                       bitmask8_to_hi4_avx2(qh[6 + sub], v_bitpos, v_zero, v4)));
                for (int k = 0; k < M; ++k) {
                    const __m256 vasc = _mm256_set1_ps(asc[k]);
                    float* d = acc_ptrs[k] + off;
                    _mm256_store_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_load_ps(d)));
                    _mm256_store_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_load_ps(d + 16)));
                    _mm256_store_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_load_ps(d + 32)));
                    _mm256_store_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_load_ps(d + 48)));
                }
            }
        }
    }
}

template <bool DENSE>
static inline void down_t_fused_dispatch(
    uint8_t fmt, const uint8_t* __restrict base_ptr,
    const uint16_t* __restrict active_ch, int n2,
    const float* __restrict a_inter, int m_total,
    int g_start, int n_grps,
    float* const* __restrict acc_ptrs,
    float* const* __restrict bias_ptrs
) {
    if (n2 <= 0 || m_total <= 0) return;
    constexpr int PB = 32;
    if (fmt == FMT_Q2_G64) {
        const uint8_t* dnt_slice = base_ptr + Q2_OFF_DNT + static_cast<size_t>(g_start) * Q2_GRP_BYTES;
        for (int p0 = 0; p0 < n2; p0 += PB) {
            const int p1 = std::min(n2, p0 + PB);
            for (int k_off = 0; k_off < m_total; ) {
                const int rem = m_total - k_off;
                const bool pf0 = (k_off == 0);
                // Chunk tokens by 3 or 2 (5 -> 3+2, 4 -> 2+2, 3 -> 3, 2 -> 2, 1 -> full1) inside PB=32 SMT-L1D tile!
                if (rem == 3 || rem >= 5) {
                    for (int cg = 0; cg < n_grps; ++cg) {
                        if (pf0 && cg == 0)
                            down_t_fused_q2_half_avx2<3, DENSE, true>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                        else
                            down_t_fused_q2_half_avx2<3, DENSE, false>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                    }
                    k_off += 3;
                } else if (rem >= 2) {
                    for (int cg = 0; cg < n_grps; ++cg) {
                        if (pf0 && cg == 0)
                            down_t_fused_q2_half_avx2<2, DENSE, true>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                        else
                            down_t_fused_q2_half_avx2<2, DENSE, false>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                    }
                    k_off += 2;
                } else {
                    for (int cg = 0; cg < n_grps; ++cg) {
                        if (pf0 && cg == 0)
                            down_t_fused_q2_full1_avx2<DENSE, true>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs[k_off], bias_ptrs[k_off]);
                        else
                            down_t_fused_q2_full1_avx2<DENSE, false>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs[k_off], bias_ptrs[k_off]);
                    }
                    k_off += 1;
                }
            }
        }
    } else {
        const uint8_t* dnt_slice = base_ptr + Q3_OFF_DNT + static_cast<size_t>(g_start) * Q3_GRP_BYTES;
        if (m_total == 5) {
            down_t_fused_q3_1pass_avx2<5, DENSE>(dnt_slice, active_ch, a_inter, m_total, n2, n_grps, acc_ptrs, bias_ptrs);
            return;
        }
        if (m_total == 4) {
            down_t_fused_q3_1pass_avx2<4, DENSE>(dnt_slice, active_ch, a_inter, m_total, n2, n_grps, acc_ptrs, bias_ptrs);
            return;
        }
        if (m_total == 3) {
            down_t_fused_q3_1pass_avx2<3, DENSE>(dnt_slice, active_ch, a_inter, m_total, n2, n_grps, acc_ptrs, bias_ptrs);
            return;
        }
        for (int p0 = 0; p0 < n2; p0 += PB) {
            const int p1 = std::min(n2, p0 + PB);
            for (int k_off = 0; k_off < m_total; ) {
                const int rem = m_total - k_off;
                const bool pf0 = (k_off == 0);
                if (rem >= 2) {
                    for (int cg = 0; cg < n_grps; ++cg) {
                        if (pf0 && cg == 0)
                            down_t_fused_q3_half_avx2<2, DENSE, true>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                        else
                            down_t_fused_q3_half_avx2<2, DENSE, false>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                    }
                    k_off += 2;
                } else {
                    for (int cg = 0; cg < n_grps; ++cg) {
                        if (pf0 && cg == 0)
                            down_t_fused_q3_half_avx2<1, DENSE, true>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                        else
                            down_t_fused_q3_half_avx2<1, DENSE, false>(dnt_slice, active_ch, a_inter + k_off, m_total, p0, p1, cg, n_grps, acc_ptrs + k_off, bias_ptrs + k_off);
                    }
                    k_off += 1;
                }
            }
        }
    }
}

static inline void store_acc_with_bias_out_simd(
    const float* __restrict acc_ptr, const float bias_g[MAX_FUSED_S][N_GRP64],
    int S, int col_start, int n_grps, void* __restrict out_ptr, int out_mode
) {
    const int n_cols = n_grps << 6;
    if (out_mode == 1) {
        const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
        const __m256i v_one  = _mm256_set1_epi32(1);
        uint16_t* out_bf = static_cast<uint16_t*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            uint16_t* dst = out_bf + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m256 vb = _mm256_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                uint16_t* dp = dst + (lg << 6);
                for (int q = 0; q < 64; q += 8) {
                    __m256 vf = _mm256_add_ps(_mm256_load_ps(sp + q), vb);
                    __m256i u = _mm256_castps_si256(vf);
                    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
                    __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(v_7fff, lsb)), 16);
                    __m128i lo = _mm256_castsi256_si128(r);
                    __m128i hi = _mm256_extracti128_si256(r, 1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + q), _mm_packus_epi32(lo, hi));
                }
            }
        }
    } else if (out_mode >= 2) {
        double* out_d = static_cast<double*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            double* dst = out_d + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m128 vb = _mm_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                double* dp = dst + (lg << 6);
                for (int q = 0; q < 64; q += 4) {
                    _mm256_storeu_pd(dp + q, _mm256_cvtps_pd(_mm_add_ps(_mm_loadu_ps(sp + q), vb)));
                }
            }
        }
    } else {
        float* out_f = static_cast<float*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            float* dst = out_f + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int lg = 0; lg < n_grps; ++lg) {
                const __m256 vb = _mm256_set1_ps(bias_g[tk][lg]);
                const float* sp = src + (lg << 6);
                float* dp = dst + (lg << 6);
                for (int q = 0; q < 64; q += 8) {
                    _mm256_storeu_ps(dp + q, _mm256_add_ps(_mm256_load_ps(sp + q), vb));
                }
            }
        }
    }
}

static inline void store_acc_plain_out_f64_simd(
    const double* __restrict acc_ptr, int S, int col_start, int n_cols,
    void* __restrict out_ptr, int out_mode
) {
    if (out_mode == 1) {
        const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
        const __m256i v_one  = _mm256_set1_epi32(1);
        uint16_t* out_bf = static_cast<uint16_t*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            uint16_t* dst = out_bf + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int q = 0; q < n_cols; q += 8) {
                __m128 lo = _mm256_cvtpd_ps(_mm256_loadu_pd(src + q));
                __m128 hi = _mm256_cvtpd_ps(_mm256_loadu_pd(src + q + 4));
                __m256 vf = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                __m256i u = _mm256_castps_si256(vf);
                __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
                __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(v_7fff, lsb)), 16);
                __m128i rlo = _mm256_castsi256_si128(r);
                __m128i rhi = _mm256_extracti128_si256(r, 1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q), _mm_packus_epi32(rlo, rhi));
            }
        }
    } else if (out_mode >= 2) {
        double* out_d = static_cast<double*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            double* dst = out_d + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            memcpy(dst, src, static_cast<size_t>(n_cols) * sizeof(double));
        }
    } else {
        float* out_f = static_cast<float*>(out_ptr);
        for (int tk = 0; tk < S; ++tk) {
            const double* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
            float* dst = out_f + static_cast<size_t>(tk) * D_HIDDEN + col_start;
            for (int q = 0; q < n_cols; q += 4) {
                _mm_storeu_ps(dst + q, _mm256_cvtpd_ps(_mm256_loadu_pd(src + q)));
            }
        }
    }
}

#endif

static inline size_t out_elem_bytes(int out_mode) {
    if (out_mode == 1) return 2u;
    if (out_mode >= 2) return 8u;
    return 4u;
}

// 100% Bit-Exact FP64 sum -> FP32 -> BF16 RNE conversion for Intra-Layer Queue (Queue 1 RAM + Queue 2 SSD)
static inline void sum_f64_to_bf16_rne_5120(
    const double* __restrict a, const double* __restrict b, uint16_t* __restrict dst
) {
#if defined(USE_AVX512)
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFF);
    const __m512i v_one  = _mm512_set1_epi32(1);
    for (int i = 0; i < D_HIDDEN; i += 16) {
        __m512d s0 = _mm512_add_pd(_mm512_loadu_pd(a + i),     _mm512_loadu_pd(b + i));
        __m512d s1 = _mm512_add_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8));
        __m512 vf = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(s0)), _mm512_cvtpd_ps(s1), 1);
        __m512i u = _mm512_castps_si512(vf);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(v_7fff, lsb)), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(r));
    }
#else
    const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    for (int i = 0; i < D_HIDDEN; i += 8) {
        __m256d s0 = _mm256_add_pd(_mm256_loadu_pd(a + i),     _mm256_loadu_pd(b + i));
        __m256d s1 = _mm256_add_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
        __m256 vf = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(s0)), _mm256_cvtpd_ps(s1), 1);
        __m256i u = _mm256_castps_si256(vf);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
        __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(v_7fff, lsb)), 16);
        __m128i lo = _mm256_castsi256_si128(r);
        __m128i hi = _mm256_extracti128_si256(r, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
#endif
}

// ---- Multi-token dispatchers (Prefill S > 1 & S == 1 unified!) ----
static inline void dot_q2_2rows_any(
    const uint8_t* r0, const uint8_t* r1,
    const float* const* x_ptrs, const float* const* xg_ptrs, int m,
    float* out0, float* out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_2rows_m<5>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_q2_2rows_m<4>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_q2_2rows_m<3>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_q2_2rows_m<2>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_q2_2rows_m<1>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_q2_1row_any(
    const uint8_t* r0, const float* const* x_ptrs, const float* const* xg_ptrs, int m, float* out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_1row_m<5>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_q2_1row_m<4>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_q2_1row_m<3>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_q2_1row_m<2>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 2; }
        else               { dot_q2_1row_m<1>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 1; }
    }
}

static inline void dot_q2_4rows_any(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const float* const* x_ptrs, const float* const* xg_ptrs, int m,
    float* out0, float* out1, float* out2, float* out3
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_4rows_m<5>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 5; }
        else if (rem == 4) { dot_q2_4rows_m<4>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 4; }
        else if (rem == 3) { dot_q2_4rows_m<3>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 3; }
        else if (rem == 2) { dot_q2_4rows_m<2>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 2; }
        else               { dot_q2_fp32_4rows_s1(r0, r1, r2, r3, x_ptrs[off], xg_ptrs[off], out0[off], out1[off], out2[off], out3[off]); off += 1; }
    }
}

static inline void dot_q3_2rows_any(
    const uint8_t* r0, const uint8_t* r1,
    const float* const* x_ptrs, const float* const* xg_ptrs, int m,
    float* out0, float* out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q3_2rows_m<5>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_q3_2rows_m<4>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_q3_2rows_m<3>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_q3_2rows_m<2>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_q3_2rows_m<1>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_q3_1row_any(
    const uint8_t* r0, const float* const* x_ptrs, const float* const* xg_ptrs, int m, float* out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q3_1row_m<5>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_q3_1row_m<4>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_q3_1row_m<3>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_q3_1row_m<2>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 2; }
        else               { dot_q3_1row_m<1>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 1; }
    }
}

static inline void dot_q3_4rows_any(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const float* const* x_ptrs, const float* const* xg_ptrs, int m,
    float* out0, float* out1, float* out2, float* out3
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q3_4rows_m<5>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 5; }
        else if (rem == 4) { dot_q3_4rows_m<4>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 4; }
        else if (rem == 3) { dot_q3_4rows_m<3>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 3; }
        else if (rem == 2) { dot_q3_4rows_m<2>(r0, r1, r2, r3, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off, out2 + off, out3 + off); off += 2; }
        else               { dot_q3_fp32_4rows_s1(r0, r1, r2, r3, x_ptrs[off], xg_ptrs[off], out0[off], out1[off], out2[off], out3[off]); off += 1; }
    }
}

template <int N_BLKS = GU_STRIDE_S>
static inline void dot_mxfp4_2rows_any(
    const uint8_t* w0, const uint8_t* s0, const uint8_t* w1, const uint8_t* s1,
    const float* const* xe_ptrs, const float* const* xo_ptrs, int m,
    float* out0, float* out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_mxfp4_2rows_m<5, N_BLKS>(w0, s0, w1, s1, xe_ptrs + off, xo_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_mxfp4_2rows_m<4, N_BLKS>(w0, s0, w1, s1, xe_ptrs + off, xo_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_mxfp4_2rows_m<3, N_BLKS>(w0, s0, w1, s1, xe_ptrs + off, xo_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_mxfp4_2rows_m<2, N_BLKS>(w0, s0, w1, s1, xe_ptrs + off, xo_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_mxfp4_2rows_m<1, N_BLKS>(w0, s0, w1, s1, xe_ptrs + off, xo_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_mxfp4_1row_any(
    const uint8_t* w0, const uint8_t* s0,
    const float* const* xe_ptrs, const float* const* xo_ptrs, int m, float* out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_mxfp4_1row_m<5>(w0, s0, xe_ptrs + off, xo_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_mxfp4_1row_m<4>(w0, s0, xe_ptrs + off, xo_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_mxfp4_1row_m<3>(w0, s0, xe_ptrs + off, xo_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_mxfp4_1row_m<2>(w0, s0, xe_ptrs + off, xo_ptrs + off, out0 + off); off += 2; }
        else               { dot_mxfp4_1row_m<1>(w0, s0, xe_ptrs + off, xo_ptrs + off, out0 + off); off += 1; }
    }
}

static inline void dot_q2_128_2rows_any(
    const uint8_t* r0, const uint8_t* r1,
    const float* const* x_ptrs, const float* const* xg_ptrs, int m,
    float* out0, float* out1
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_128_2rows_m<5>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 5; }
        else if (rem == 4) { dot_q2_128_2rows_m<4>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 4; }
        else if (rem == 3) { dot_q2_128_2rows_m<3>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 3; }
        else if (rem == 2) { dot_q2_128_2rows_m<2>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 2; }
        else               { dot_q2_128_2rows_m<1>(r0, r1, x_ptrs + off, xg_ptrs + off, out0 + off, out1 + off); off += 1; }
    }
}

static inline void dot_q2_128_1row_any(
    const uint8_t* r0, const float* const* x_ptrs, const float* const* xg_ptrs, int m, float* out0
) {
    int off = 0;
    while (off < m) {
        int rem = m - off;
        if (rem >= 5)      { dot_q2_128_1row_m<5>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 5; }
        else if (rem == 4) { dot_q2_128_1row_m<4>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 4; }
        else if (rem == 3) { dot_q2_128_1row_m<3>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 3; }
        else if (rem == 2) { dot_q2_128_1row_m<2>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 2; }
        else               { dot_q2_128_1row_m<1>(r0, x_ptrs + off, xg_ptrs + off, out0 + off); off += 1; }
    }
}

static inline void saxpy_row_t_dispatch(
    uint8_t fmt, const uint8_t* base_ptr, int j, int g_start, int n_grps,
    int q_cnt, const float* a_vals, float* const* acc_ptrs
) {
    int off = 0;
    if (fmt == FMT_Q2_G64) {
        const uint8_t* p = base_ptr + Q2_OFF_DNT + static_cast<size_t>(j) * Q2_ROW_BYTES + static_cast<size_t>(g_start) * Q2_GRP_BYTES;
        if (q_cnt > 1 && g_v19_q2_mode.load(std::memory_order_relaxed) != 0) {
            saxpy_q2_row_t_batch_v19(p, n_grps, q_cnt, a_vals, acc_ptrs);
            return;
        }
        while (off < q_cnt) {
            int rem = q_cnt - off;
            if (rem >= 5)      { saxpy_q2_row_t_q<5>(p, n_grps, a_vals + off, acc_ptrs + off); off += 5; }
            else if (rem == 4) { saxpy_q2_row_t_q<4>(p, n_grps, a_vals + off, acc_ptrs + off); off += 4; }
            else if (rem == 3) { saxpy_q2_row_t_q<3>(p, n_grps, a_vals + off, acc_ptrs + off); off += 3; }
            else if (rem == 2) { saxpy_q2_row_t_q<2>(p, n_grps, a_vals + off, acc_ptrs + off); off += 2; }
            else               { saxpy_q2_row_t_q<1>(p, n_grps, a_vals + off, acc_ptrs + off); off += 1; }
        }
    } else if (fmt == FMT_Q2_G128) {
        const uint8_t* row_base = base_ptr + Q2_128_OFF_DNT + static_cast<size_t>(j) * Q2_128_ROW_BYTES;
        while (off < q_cnt) {
            int rem = q_cnt - off;
            if (rem >= 5)      { saxpy_q2_128_row_t_q<5>(row_base, g_start, n_grps, a_vals + off, acc_ptrs + off); off += 5; }
            else if (rem == 4) { saxpy_q2_128_row_t_q<4>(row_base, g_start, n_grps, a_vals + off, acc_ptrs + off); off += 4; }
            else if (rem == 3) { saxpy_q2_128_row_t_q<3>(row_base, g_start, n_grps, a_vals + off, acc_ptrs + off); off += 3; }
            else if (rem == 2) { saxpy_q2_128_row_t_q<2>(row_base, g_start, n_grps, a_vals + off, acc_ptrs + off); off += 2; }
            else               { saxpy_q2_128_row_t_q<1>(row_base, g_start, n_grps, a_vals + off, acc_ptrs + off); off += 1; }
        }
    } else if (fmt == FMT_Q3_G64 || fmt == FMT_Q3_K256) {
        const size_t d_off = (fmt == FMT_Q3_K256) ? Q3_K256_OFF_DNT : Q3_OFF_DNT;
        const uint8_t* p = base_ptr + d_off + static_cast<size_t>(j) * Q3_ROW_BYTES + static_cast<size_t>(g_start) * Q3_GRP_BYTES;
        while (off < q_cnt) {
            int rem = q_cnt - off;
            if (rem >= 5)      { saxpy_q3_row_t_q<5>(p, n_grps, a_vals + off, acc_ptrs + off); off += 5; }
            else if (rem == 4) { saxpy_q3_row_t_q<4>(p, n_grps, a_vals + off, acc_ptrs + off); off += 4; }
            else if (rem == 3) { saxpy_q3_row_t_q<3>(p, n_grps, a_vals + off, acc_ptrs + off); off += 3; }
            else if (rem == 2) { saxpy_q3_row_t_q<2>(p, n_grps, a_vals + off, acc_ptrs + off); off += 2; }
            else               { saxpy_q3_row_t_q<1>(p, n_grps, a_vals + off, acc_ptrs + off); off += 1; }
        }
    } else {
        const int blk_start = g_start << 1;
        const int n_blks32  = n_grps << 1;
        const uint8_t* pw = base_ptr + OFF_DN_W + static_cast<size_t>(j) * DNT_STRIDE_B + (static_cast<size_t>(blk_start) << 4);
        const uint8_t* ps = base_ptr + OFF_DN_S + static_cast<size_t>(j) * DNT_STRIDE_S + blk_start;
        while (off < q_cnt) {
            int rem = q_cnt - off;
            if (rem >= 5)      { saxpy_mxfp4_row_t_q<5>(pw, ps, n_blks32, a_vals + off, acc_ptrs + off); off += 5; }
            else if (rem == 4) { saxpy_mxfp4_row_t_q<4>(pw, ps, n_blks32, a_vals + off, acc_ptrs + off); off += 4; }
            else if (rem == 3) { saxpy_mxfp4_row_t_q<3>(pw, ps, n_blks32, a_vals + off, acc_ptrs + off); off += 3; }
            else if (rem == 2) { saxpy_mxfp4_row_t_q<2>(pw, ps, n_blks32, a_vals + off, acc_ptrs + off); off += 2; }
            else               { saxpy_mxfp4_row_t_q<1>(pw, ps, n_blks32, a_vals + off, acc_ptrs + off); off += 1; }
        }
    }
}

// ============================================================================
// PERSISTENT V10 ZERO-WAKEUP HOT-SPIN WORKER POOL
// ============================================================================

struct ExpertTaskV10 {
    const uint8_t* base_ptr;
    uint8_t        fmt;
    int            eid;
    int            m_toks;
    int            tok_ids[MAX_BATCH_S];
    float          tok_weights[MAX_BATCH_S];
    const float*   x_ptrs[MAX_BATCH_S];
    const float*   xg_ptrs[MAX_BATCH_S];
    const int16_t* xq_ptrs[MAX_BATCH_S];
    const float*   xsc_ptrs[MAX_BATCH_S];
    const float*   xe_ptrs[MAX_BATCH_S];
    const float*   xo_ptrs[MAX_BATCH_S];
    float*         g_base;
    float*         act_base;
    int            n_act_s1;
    uint16_t       ch_s1[D_INTER];
    uint64_t       mask_s1[D_INTER * MASK_WORDS];
    int            n_act_s2;
    uint16_t       ch_s2[D_INTER];
    uint16_t       src_s2[D_INTER];
    uint64_t       mask_s2[D_INTER * MASK_WORDS];
    int            sub_nt_used;
    int            sub_off[MAX_THREADS];
    int            sub_cnt[MAX_THREADS];
    int            fused_t_lo;
    int            fused_t_hi;
    alignas(64) float gate_sq_sub[MAX_THREADS];
    alignas(64) float partial_sq[MAX_THREADS];
};

struct V10Job {
    int   active_nt;
    int   layer_idx;
    int   S;
    int   U;
    int   q2_mode;
    bool  all_q2_g64;
    bool  all_q2_or_q3;
    bool  all_mxfp4_exact_t;
    bool  use_fused_s28;
    bool  use_fused_mxfp4_raw;
    float swiglu_limit;
    float beta_r_s1;
    float beta_r_s2;
    void* out_ptr;
    int   out_mode; // 0=FP32, 1=BF16, 2=FP64, 3=FP64+2T I/O headroom, 4=FP64+4T I/O headroom
    ExpertTaskV10 experts[MAX_EXPERTS_L];
};

class PersistentV10Pool {
public:
    PersistentV10Pool() {
        init_luts();
#ifdef _WIN32
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        qpc_freq_ = (f.QuadPart > 0) ? f.QuadPart : 10000000LL;
#endif
        x_f32_buf_  = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * D_HIDDEN * sizeof(float), 64));
        x_gsum_buf_ = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * N_GRP64  * sizeof(float), 64));
        x_q_buf_    = static_cast<int16_t*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * D_HIDDEN * sizeof(int16_t), 64));
        x_sc_buf_   = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * N_GRP64  * sizeof(float), 64));
        x_even_buf_ = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * X_HALF_STRIDE * sizeof(float), 64));
        x_odd_buf_  = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_BATCH_S) * X_HALF_STRIDE * sizeof(float), 64));
        fused_gsq_buf_ = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_THREADS) * MAX_FUSED_U * MAX_FUSED_S * sizeof(float), 64));
        fused_asq_buf_ = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_THREADS) * MAX_FUSED_U * MAX_FUSED_S * sizeof(float), 64));
        fused_loc_a_buf_  = static_cast<float*>(_aligned_malloc(static_cast<size_t>(MAX_THREADS) * D_INTER * MAX_FUSED_S * sizeof(float), 64));
        fused_loc_ch_buf_ = static_cast<uint16_t*>(_aligned_malloc(static_cast<size_t>(MAX_THREADS) * D_INTER * sizeof(uint16_t), 64));
        for (int i = 0; i < 16; ++i) sub_bar_[i].store(0, std::memory_order_relaxed);
        ensure_rt_cap(64);
        set_num_threads(12);
    }

    ~PersistentV10Pool() {
        shutdown_workers();
        if (x_f32_buf_)  _aligned_free(x_f32_buf_);
        if (x_gsum_buf_) _aligned_free(x_gsum_buf_);
        if (x_q_buf_)    _aligned_free(x_q_buf_);
        if (x_sc_buf_)   _aligned_free(x_sc_buf_);
        if (x_even_buf_) _aligned_free(x_even_buf_);
        if (x_odd_buf_)  _aligned_free(x_odd_buf_);
        if (fused_gsq_buf_)    _aligned_free(fused_gsq_buf_);
        if (fused_asq_buf_)    _aligned_free(fused_asq_buf_);
        if (fused_loc_a_buf_)  _aligned_free(fused_loc_a_buf_);
        if (fused_loc_ch_buf_) _aligned_free(fused_loc_ch_buf_);
        if (rt_g_buf_)   _aligned_free(rt_g_buf_);
        if (rt_act_buf_) _aligned_free(rt_act_buf_);
    }

    void ensure_rt_cap(int pairs) {
        if (pairs <= rt_cap_pairs_) return;
        int new_cap = std::max(pairs, rt_cap_pairs_ * 2);
        if (rt_g_buf_)   _aligned_free(rt_g_buf_);
        if (rt_act_buf_) _aligned_free(rt_act_buf_);
        rt_g_buf_   = static_cast<float*>(_aligned_malloc(static_cast<size_t>(new_cap) * D_INTER * sizeof(float), 64));
        rt_act_buf_ = static_cast<float*>(_aligned_malloc(static_cast<size_t>(new_cap) * D_INTER * sizeof(float), 64));
        rt_cap_pairs_ = new_cap;
    }

    void shutdown_workers() {
        spin_timeout_us_.store(0, std::memory_order_release);
        if (!workers_.empty()) {
            stop_flag_.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
                sleep_cv_.notify_all();
            }
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
        }
        stop_flag_.store(false, std::memory_order_release);
    }

    void set_num_threads(int nt) {
        if (nt < 1) nt = 1;
        if (nt > MAX_THREADS) nt = MAX_THREADS;
        if (nt == n_threads_ && static_cast<int>(workers_.size()) == nt - 1) return;
        shutdown_workers();
        n_threads_ = nt;
        const uint64_t start_gen = job_gen_.load(std::memory_order_acquire);
        for (int tid = 1; tid < n_threads_; ++tid) {
            workers_.emplace_back(&PersistentV10Pool::worker_loop, this, tid, start_gen);
        }
    }

    int get_num_threads() const { return n_threads_; }

    void set_pin_affinity(bool enable) {
        if (enable == pin_affinity_) return;
        pin_affinity_ = enable;
        int nt = n_threads_;
        shutdown_workers();
        n_threads_ = nt;
        const uint64_t start_gen = job_gen_.load(std::memory_order_acquire);
        for (int tid = 1; tid < n_threads_; ++tid) {
            workers_.emplace_back(&PersistentV10Pool::worker_loop, this, tid, start_gen);
        }
    }

    void decode_spin_begin(int timeout_us) {
        if (timeout_us <= 0) { decode_spin_end(); return; }
        spin_timeout_us_.store(timeout_us, std::memory_order_release);
        spin_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }
    }

    void decode_spin_end() {
        spin_timeout_us_.store(0, std::memory_order_release);
    }

    void dispatch_sync(int override_nt = 0) {
        const int nt = n_threads_;
        const int active_nt = (override_nt > 0 && override_nt < nt) ? override_nt : nt;
        job_.active_nt = active_nt;
        job_kind_.store(0, std::memory_order_relaxed);
        b1_done_.store(0, std::memory_order_relaxed);
        b15_done_.store(0, std::memory_order_relaxed);
        b2_done_.store(0, std::memory_order_relaxed);
        b25_done_.store(0, std::memory_order_relaxed);
        if (job_.S == 1 && job_.U <= 16) {
            for (int u = 0; u < job_.U; ++u) sub_bar_[u].store(0, std::memory_order_relaxed);
        }
        job_done_cnt_.store(0, std::memory_order_relaxed);

        if (nt > 1) {
            job_gen_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
                sleep_cv_.notify_all();
            }
        }
        execute_slice(0);
        if (nt > 1) {
            while (job_done_cnt_.load(std::memory_order_acquire) < nt - 1) {
                _mm_pause();
            }
        }
    }

    // Module:A: Non-blocking cancelable L3 cache pre-warm on idle worker threads during GPU wait!
    bool begin_l3_prefetch(int layer_idx, int is_hash) {
        const int nt = n_threads_;
        if (nt <= 1 || layer_idx < 0 || layer_idx >= MAX_LAYERS_V10) return false;
        const int32_t* e_arr = (is_hash != 0 && layer_idx < 3) ? g_hash_hint_eids[layer_idx] : g_prev_eids[layer_idx];
        const int      e_cnt = (is_hash != 0 && layer_idx < 3) ? g_hash_hint_k[layer_idx]    : g_prev_k[layer_idx];
        int cnt = 0;
        for (int j = 0; j < e_cnt && cnt < 4; ++j) {
            int e = e_arr[j];
            if (e < 0 || e >= MAX_EXPERTS_L) continue;
            uint64_t p = g_expert_ptrs[layer_idx][e];
            if (p == 0ULL) continue;
            uint8_t fmt = g_expert_fmt[layer_idx][e];
            size_t mb = (fmt == FMT_Q2_G128) ? Q2_128_MAT_BYTES :
                        ((fmt == FMT_Q2_G64) ? Q2_MAT_BYTES :
                        ((fmt == FMT_Q3_G64) ? Q3_MAT_BYTES : DN_W_BYTES));
            pf_ptrs_[cnt]  = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
            pf_bytes_[cnt] = mb;
            ++cnt;
        }
        if (cnt == 0) return false;
        pf_count_ = cnt;
        pf_cancel_.store(0, std::memory_order_relaxed);
        job_kind_.store(1, std::memory_order_relaxed);
        job_done_cnt_.store(0, std::memory_order_relaxed);
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }
        return true;
    }

    void end_l3_prefetch() {
        const int nt = n_threads_;
        if (nt <= 1) return;
        pf_cancel_.store(1, std::memory_order_release);
        while (job_done_cnt_.load(std::memory_order_acquire) < nt - 1) {
            _mm_pause();
        }
    }

    // Ultra-fast S=1 direct path reading GPU-written pinned router indices/scores & g_expert_ptrs/fmt
    int run_s1_direct(
        int layer_idx, const void* x_ptr, bool x_is_bf16,
        const int32_t* idx_i32_ptr, const float* sc_f32_ptr,
        int k_raw, int k_use, bool is_hash, float routed_scaling_factor,
        float swiglu_limit, float beta_r_s1, float beta_r_s2,
        void* out_ptr, bool out_is_bf16, int32_t* stats_out,
        const uint64_t* ext_ptrs = nullptr, const uint8_t* ext_fmts = nullptr
    ) {
        if (layer_idx < 0 || layer_idx >= MAX_LAYERS_V10) return -1;
        if (k_use > k_raw) k_use = k_raw;
        if (k_use <= 0) {
            memset(out_ptr, 0, D_HIDDEN * (out_is_bf16 ? 2 : 4));
            return 0;
        }

        int eids[16];
        float wts[16];
        uint64_t ptrs[16];
        uint8_t  fmts[16];
        int U = 0;
        const bool abl_on = (g_ablate_active.load(std::memory_order_relaxed) != 0);
        const bool hub_on = (g_gpu_hub_active.load(std::memory_order_relaxed) != 0 && g_gpu_hub_layer_cnt[layer_idx] > 0);

        if (is_hash) {
            for (int j = 0; j < k_use; ++j) {
                int e = idx_i32_ptr[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[layer_idx][e] != 0) continue;
                if (hub_on && g_gpu_hub_mask[layer_idx][e] != 0) continue;
                uint64_t p = (ext_ptrs != nullptr) ? ext_ptrs[j] : g_expert_ptrs[layer_idx][e];
                if (p == 0ULL) return -1;
                uint8_t f = (ext_fmts != nullptr) ? ext_fmts[j] : g_expert_fmt[layer_idx][e];
                eids[U] = e; wts[U] = sc_f32_ptr[j]; ptrs[U] = p; fmts[U] = f;
                ++U;
            }
        } else {
            // Preserve exact un-renormalized full Top-K denominator even when skipping ablated or GPU-resident hubs!
            float denom = 1e-20f;
            for (int j = 0; j < k_use; ++j) denom += sc_f32_ptr[j];
            const float mul = routed_scaling_factor / denom;
            for (int j = 0; j < k_use; ++j) {
                int e = idx_i32_ptr[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[layer_idx][e] != 0) continue;
                if (hub_on && g_gpu_hub_mask[layer_idx][e] != 0) continue;
                uint64_t p = (ext_ptrs != nullptr) ? ext_ptrs[j] : g_expert_ptrs[layer_idx][e];
                if (p == 0ULL) return -1;
                uint8_t f = (ext_fmts != nullptr) ? ext_fmts[j] : g_expert_fmt[layer_idx][e];
                eids[U] = e; wts[U] = sc_f32_ptr[j] * mul; ptrs[U] = p; fmts[U] = f;
                ++U;
            }
        }
        if (U == 0) {
            memset(out_ptr, 0, D_HIDDEN * (out_is_bf16 ? 2 : 4));
            if (stats_out != nullptr) { stats_out[0] = 0; stats_out[1] = 0; stats_out[2] = 0; }
            return 0;
        }

        // Sort ascending by eid for deterministic FP accumulation order
        for (int a = 1; a < U; ++a) {
            int ke = eids[a]; float kw = wts[a]; uint64_t kp = ptrs[a]; uint8_t kf = fmts[a];
            int b = a - 1;
            while (b >= 0 && eids[b] > ke) {
                eids[b + 1] = eids[b]; wts[b + 1] = wts[b]; ptrs[b + 1] = ptrs[b]; fmts[b + 1] = fmts[b];
                --b;
            }
            eids[b + 1] = ke; wts[b + 1] = kw; ptrs[b + 1] = kp; fmts[b + 1] = kf;
        }

        uintptr_t u_ptrs[16];
        int32_t   p_offs[17];
        int32_t   p_tids[16];
        float     p_wts[16];
        p_offs[0] = 0;
        for (int u = 0; u < U; ++u) {
            u_ptrs[u] = static_cast<uintptr_t>(ptrs[u]);
            p_tids[u] = 0;
            p_wts[u]  = wts[u];
            p_offs[u + 1] = u + 1;
            job_.experts[u].eid = eids[u];
        }
        // Record last-seen experts for Module:A L3 pre-warm prediction
        if (!is_hash && layer_idx >= 0 && layer_idx < MAX_LAYERS_V10) {
            int pk = std::min(U, 8);
            for (int u = 0; u < pk; ++u) g_prev_eids[layer_idx][u] = eids[u];
            g_prev_k[layer_idx] = pk;
        }
        job_.layer_idx = layer_idx;

        run_csr_sync(
            x_ptr, x_is_bf16, 1, U,
            u_ptrs, fmts, p_offs, p_tids, p_wts,
            swiglu_limit, beta_r_s1, beta_r_s2,
            out_ptr, out_is_bf16 ? 1 : 0, stats_out
        );
        return 0;
    }

    // Exact pre-weighted S=1 execution (used by Unified Exact Top-K & Intra-Layer Queue 1/2)
    void run_s1_weighted_ptrs(
        int layer_idx, const void* x_ptr, bool x_is_bf16,
        int U, const int32_t* eids_in, const float* wts_in,
        const uint64_t* ptrs_in, const uint8_t* fmts_in,
        float swiglu_limit, float beta_r_s1, float beta_r_s2,
        void* out_ptr, int out_mode, bool record_prev = false
    ) {
        if (U <= 0) {
            memset(out_ptr, 0, D_HIDDEN * out_elem_bytes(out_mode));
            return;
        }
        if (U > 16) U = 16;
        int32_t  eids[16];
        float    wts[16];
        uint64_t ptrs[16];
        uint8_t  fmts[16];
        for (int u = 0; u < U; ++u) {
            eids[u] = eids_in[u];
            wts[u]  = wts_in[u];
            ptrs[u] = ptrs_in[u];
            fmts[u] = fmts_in[u];
        }
        for (int a = 1; a < U; ++a) {
            int32_t ke = eids[a]; float kw = wts[a]; uint64_t kp = ptrs[a]; uint8_t kf = fmts[a];
            int b = a - 1;
            while (b >= 0 && eids[b] > ke) {
                eids[b + 1] = eids[b]; wts[b + 1] = wts[b]; ptrs[b + 1] = ptrs[b]; fmts[b + 1] = fmts[b];
                --b;
            }
            eids[b + 1] = ke; wts[b + 1] = kw; ptrs[b + 1] = kp; fmts[b + 1] = kf;
        }
        uintptr_t u_ptrs[16];
        int32_t   p_offs[17];
        int32_t   p_tids[16];
        float     p_wts[16];
        p_offs[0] = 0;
        for (int u = 0; u < U; ++u) {
            u_ptrs[u] = static_cast<uintptr_t>(ptrs[u]);
            p_tids[u] = 0;
            p_wts[u]  = wts[u];
            p_offs[u + 1] = u + 1;
            job_.experts[u].eid = eids[u];
        }
        if (record_prev && layer_idx >= 0 && layer_idx < MAX_LAYERS_V10) {
            int pk = std::min(U, 8);
            for (int u = 0; u < pk; ++u) g_prev_eids[layer_idx][u] = eids[u];
            g_prev_k[layer_idx] = pk;
        }
        job_.layer_idx = layer_idx;
        run_csr_sync(
            x_ptr, x_is_bf16, 1, U,
            u_ptrs, fmts, p_offs, p_tids, p_wts,
            swiglu_limit, beta_r_s1, beta_r_s2,
            out_ptr, out_mode, nullptr
        );
    }

    // V19 Module: Direct C++ Batch-Matrix Prefill (`S <= 256`) with batch missing-expert reporting!
    int run_prefill_layer_direct(
        int layer_idx, const void* x_ptr, bool x_is_bf16, int S,
        const int32_t* idx_i32_ptr, const float* sc_f32_ptr,
        int k_raw, int k_use, bool is_hash, float routed_scaling_factor,
        float swiglu_limit, float beta_r_s1, float beta_r_s2,
        void* out_ptr, int out_mode,
        int32_t* missing_eids_out, int max_missing
    ) {
        if (layer_idx < 0 || layer_idx >= MAX_LAYERS_V10 || S <= 0 || S > MAX_BATCH_S) return -9999;
        if (k_use > k_raw) k_use = k_raw;
        if (k_use <= 0) {
            memset(out_ptr, 0, static_cast<size_t>(S) * D_HIDDEN * out_elem_bytes(out_mode));
            return 0;
        }

        // Pass 1: count pairs per expert & collect ALL missing experts in ONE pass
        // Honors BOTH g_ablate_mask and orthogonal g_gpu_hub_mask (zero renormalization!)
        const bool abl_on = (g_ablate_active.load(std::memory_order_relaxed) != 0);
        const bool hub_on = (g_gpu_hub_active.load(std::memory_order_relaxed) != 0 && g_gpu_hub_layer_cnt[layer_idx] > 0);
        uint8_t seen_miss[MAX_EXPERTS_L];
        int     cnt[MAX_EXPERTS_L];
        memset(seen_miss, 0, sizeof(seen_miss));
        memset(cnt, 0, sizeof(cnt));
        int n_miss = 0;

        for (int t = 0; t < S; ++t) {
            const int32_t* row_i = idx_i32_ptr + static_cast<size_t>(t) * k_raw;
            for (int j = 0; j < k_use; ++j) {
                const int e = row_i[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[layer_idx][e] != 0) continue;
                if (hub_on && g_gpu_hub_mask[layer_idx][e] != 0) continue;
                if (g_expert_ptrs[layer_idx][e] == 0ULL) {
                    if (!seen_miss[e]) {
                        seen_miss[e] = 1;
                        if (missing_eids_out != nullptr && n_miss < max_missing) {
                            missing_eids_out[n_miss] = e;
                        }
                        ++n_miss;
                    }
                } else {
                    cnt[e] += 1;
                }
            }
        }
        if (n_miss > 0) return -n_miss;

        // Pass 2: build compact CSR sorted by ascending eid
        uintptr_t u_ptrs[MAX_EXPERTS_L];
        uint8_t   u_fmts[MAX_EXPERTS_L];
        int32_t   p_offs[MAX_EXPERTS_L + 1];
        int       eid_to_u[MAX_EXPERTS_L];
        int       cursor[MAX_EXPERTS_L];
        int U = 0;
        int total_pairs = 0;
        for (int e = 0; e < MAX_EXPERTS_L; ++e) {
            if (cnt[e] > 0) {
                eid_to_u[e] = U;
                u_ptrs[U]   = static_cast<uintptr_t>(g_expert_ptrs[layer_idx][e]);
                u_fmts[U]   = g_expert_fmt[layer_idx][e];
                p_offs[U]   = total_pairs;
                cursor[U]   = total_pairs;
                job_.experts[U].eid = e;
                total_pairs += cnt[e];
                ++U;
            } else {
                eid_to_u[e] = -1;
            }
        }
        p_offs[U] = total_pairs;
        if (U == 0) {
            memset(out_ptr, 0, static_cast<size_t>(S) * D_HIDDEN * out_elem_bytes(out_mode));
            return 0;
        }

        int32_t stack_tids[64];
        float   stack_wts[64];
        std::vector<int32_t> heap_tids;
        std::vector<float>   heap_wts;
        int32_t* p_tids = stack_tids;
        float*   p_wts  = stack_wts;
        if (total_pairs > 64) {
            heap_tids.resize(static_cast<size_t>(total_pairs));
            heap_wts.resize(static_cast<size_t>(total_pairs));
            p_tids = heap_tids.data();
            p_wts  = heap_wts.data();
        }
        for (int t = 0; t < S; ++t) {
            const int32_t* row_i = idx_i32_ptr + static_cast<size_t>(t) * k_raw;
            const float*   row_s = sc_f32_ptr  + static_cast<size_t>(t) * k_raw;
            double denom = 1e-20;
            if (!is_hash) {
                for (int j = 0; j < k_use; ++j) denom += static_cast<double>(row_s[j]);
            }
            double sc_f = is_hash ? 1.0 : (static_cast<double>(routed_scaling_factor) / denom);
            for (int j = 0; j < k_use; ++j) {
                const int e = row_i[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                const int u = eid_to_u[e];
                if (u < 0) continue;
                const int pos = cursor[u]++;
                p_tids[pos] = t;
                p_wts[pos]  = is_hash ? row_s[j] : static_cast<float>(static_cast<double>(row_s[j]) * sc_f);
            }
        }

        job_.layer_idx = layer_idx;
        run_csr_sync(
            x_ptr, x_is_bf16, S, U,
            u_ptrs, u_fmts, p_offs, p_tids, p_wts,
            swiglu_limit, beta_r_s1, beta_r_s2,
            out_ptr, out_mode, nullptr
        );
        return 0;
    }

    inline int compute_eff_nt(int out_mode) const {
        if (out_mode == 4 && n_threads_ >= 8) {
            return std::max(n_threads_ - 4, n_threads_ / 2);
        }
        if (out_mode >= 3 && n_threads_ >= 6) {
            return std::max(n_threads_ - 2, n_threads_ / 2);
        }
        return n_threads_;
    }

    void run_csr_sync(
        const void* x_ptr, bool x_is_bf16, int S, int U,
        const uintptr_t* expert_ptrs, const uint8_t* expert_fmts,
        const int32_t* pair_offsets, const int32_t* pair_tok_ids, const float* pair_weights,
        float swiglu_limit, float beta_r_s1, float beta_r_s2,
        void* out_ptr, int out_mode, int32_t* stats_out
    ) {
        if (S <= 0 || S > MAX_BATCH_S || U <= 0) {
            if (S > 0 && out_ptr) {
                memset(out_ptr, 0, static_cast<size_t>(S) * D_HIDDEN * out_elem_bytes(out_mode));
            }
            return;
        }
        if (U > MAX_EXPERTS_L) U = MAX_EXPERTS_L;

        // Effective q2_mode for this call:
        //   mode == 0: legacy FP32 (M<=5, 3-barrier)
        //   mode == 1: 15-bit INT16 VPMADDWD on MoE (L>=3) + exact 1x-unpack FP32 on sensitive Hash L0..L2!
        //   mode == 2: 15-bit INT16 VPMADDWD on S=1 Decode (L>=3) + exact 1x-unpack FP32 on ALL layers for S>1 Prefill!
        //   mode == 3: Bit-Exact FP32 4-row 1-Global-Barrier Fused S=1 + 1x-unpack FP32 Prefill (0.000000 KL!)
        const int raw_q2_mode = g_v19_q2_mode.load(std::memory_order_relaxed);
        const bool is_sensitive_hash = false; // V4.1 has 0 hash layers (all 40 layers L0..L39 are MoE)
        int q2_mode = raw_q2_mode;
        if (raw_q2_mode == 1 && S > 1 && is_sensitive_hash) q2_mode = 2;
        if (raw_q2_mode == 2 && S == 1) q2_mode = is_sensitive_hash ? 0 : 1;
        if (raw_q2_mode == 3 && S > 1) q2_mode = 2;
        bool has_mxfp4 = false;
        bool has_q2_g64 = false;
        bool has_q3_g64 = false;
        bool all_q2_g64 = true;
        bool all_q2_or_q3 = true;
        bool all_mxfp4_raw = true;
        bool all_mxfp4_exact_t = true;
        bool all_mxfp4_any = true;
        for (int u = 0; u < U; ++u) {
            const uint8_t f = expert_fmts[u];
            if (f == FMT_MXFP4 || f == FMT_MXFP4_RAW || f == FMT_MXFP4_EXACT_T) has_mxfp4 = true;
            else all_mxfp4_any = false;
            if (f != FMT_MXFP4_RAW) all_mxfp4_raw = false;
            if (f != FMT_MXFP4_EXACT_T) all_mxfp4_exact_t = false;
            if (f == FMT_Q2_G64) has_q2_g64 = true;
            else                 all_q2_g64 = false;
            if (f == FMT_Q3_G64 || f == FMT_Q3_K256) has_q3_g64 = true;
            if (f != FMT_Q2_G64 && f != FMT_Q3_G64 && f != FMT_Q3_K256) all_q2_or_q3 = false;
        }

        const bool use_fused_mxfp4_raw = (
            S >= 1 && S <= 5 && U > 0 && all_mxfp4_raw &&
            beta_r_s1 <= 0.0f && beta_r_s2 <= 0.0f &&
            g_v41_fused_batch.load(std::memory_order_relaxed) != 0
        );

        const bool use_vnni_prep = (q2_mode == 1 && (has_q2_g64 || has_q3_g64));
        const bool need_f32      = (!all_q2_or_q3) || (q2_mode != 1) || has_mxfp4;
        if (use_fused_mxfp4_raw || all_mxfp4_any) {
            prepare_x_mxfp4_split_simd(x_ptr, x_is_bf16, S, x_even_buf_, x_odd_buf_);
        } else if (use_vnni_prep) {
            const size_t row_stride_b = static_cast<size_t>(D_HIDDEN) * (x_is_bf16 ? 2u : 4u);
            const uint8_t* xb_raw = static_cast<const uint8_t*>(x_ptr);
            for (int t = 0; t < S; ++t) {
                float*   xf  = x_f32_buf_  + static_cast<size_t>(t) * D_HIDDEN;
                float*   gs  = x_gsum_buf_ + static_cast<size_t>(t) * N_GRP64;
                int16_t* xq  = x_q_buf_    + static_cast<size_t>(t) * D_HIDDEN;
                float*   xsc = x_sc_buf_   + static_cast<size_t>(t) * N_GRP64;
                prepare_x_int16_g64_row_simd(xb_raw + static_cast<size_t>(t) * row_stride_b, x_is_bf16, need_f32, xf, gs, xq, xsc);
                if (has_mxfp4) {
                    float* ev = x_even_buf_ + static_cast<size_t>(t) * X_HALF_STRIDE;
                    float* od = x_odd_buf_  + static_cast<size_t>(t) * X_HALF_STRIDE;
                    for (int j = 0; j < D_HIDDEN / 2; ++j) {
                        ev[j] = xf[2 * j];
                        od[j] = xf[2 * j + 1];
                    }
                }
            }
        } else if (q2_mode >= 2 && !has_mxfp4) {
            const size_t row_stride_b = static_cast<size_t>(D_HIDDEN) * (x_is_bf16 ? 2u : 4u);
            const uint8_t* xb_raw = static_cast<const uint8_t*>(x_ptr);
            for (int t = 0; t < S; ++t) {
                float* xf = x_f32_buf_  + static_cast<size_t>(t) * D_HIDDEN;
                float* gs = x_gsum_buf_ + static_cast<size_t>(t) * N_GRP64;
                prepare_x_f32_g64_row_simd(xb_raw + static_cast<size_t>(t) * row_stride_b, x_is_bf16, xf, gs);
            }
        } else {
            prepare_inputs_v10(x_ptr, x_is_bf16, S, has_mxfp4, x_f32_buf_, x_gsum_buf_, x_even_buf_, x_odd_buf_);
        }

        int total_pairs = pair_offsets[U];
        if (total_pairs > 0) ensure_rt_cap(total_pairs);

        const bool use_fused_s28 = (
            S >= 2 && S <= MAX_FUSED_S && U > 0 && U <= MAX_FUSED_U &&
            all_q2_or_q3 && g_v41_fused_batch.load(std::memory_order_relaxed) != 0
        );

        const int eff_nt = compute_eff_nt(out_mode);
        job_.S = S;
        job_.U = U;
        job_.q2_mode = q2_mode;
        job_.all_q2_g64 = all_q2_g64;
        job_.all_q2_or_q3 = all_q2_or_q3;
        job_.all_mxfp4_exact_t = all_mxfp4_exact_t;
        job_.use_fused_s28 = use_fused_s28;
        job_.use_fused_mxfp4_raw = use_fused_mxfp4_raw;
        job_.swiglu_limit = swiglu_limit;
        job_.beta_r_s1 = beta_r_s1;
        job_.beta_r_s2 = beta_r_s2;
        job_.out_ptr = out_ptr;
        job_.out_mode = out_mode;

        int cursor = 0;
        for (int u = 0; u < U; ++u) {
            ExpertTaskV10& et = job_.experts[u];
            et.base_ptr = reinterpret_cast<const uint8_t*>(expert_ptrs[u]);
            et.fmt      = expert_fmts[u];
            et.sub_nt_used = 0;
            et.fused_t_lo = eff_nt;
            et.fused_t_hi = 0;
            int p0 = pair_offsets[u];
            int p1 = pair_offsets[u + 1];
            int raw_m = std::min(p1 - p0, MAX_BATCH_S);
            et.g_base   = rt_g_buf_   + static_cast<size_t>(cursor) * D_INTER;
            et.act_base = rt_act_buf_ + static_cast<size_t>(cursor) * D_INTER;
            if (S == 1 && (beta_r_s2 > 0.0f || (all_mxfp4_exact_t && beta_r_s1 > 0.0f))) {
                memset(et.partial_sq, 0, static_cast<size_t>(n_threads_) * sizeof(float));
                memset(et.gate_sq_sub, 0, static_cast<size_t>(n_threads_) * sizeof(float));
            }
            int m = 0;
            if (use_fused_s28 || use_fused_mxfp4_raw) {
                // Deduplicate any repeated token IDs within the same expert (merging weights exactly)
                // so register-tiled Phase-3 accumulators never alias!
                const int max_m_cap = use_fused_mxfp4_raw ? 5 : MAX_FUSED_S;
                for (int k = 0; k < raw_m; ++k) {
                    int tk = pair_tok_ids[p0 + k];
                    float w = pair_weights[p0 + k];
                    int dup = -1;
                    for (int q = 0; q < m; ++q) {
                        if (et.tok_ids[q] == tk) { dup = q; break; }
                    }
                    if (dup >= 0) {
                        et.tok_weights[dup] += w;
                    } else if (m < max_m_cap) {
                        et.tok_ids[m]     = tk;
                        et.tok_weights[m] = w;
                        et.x_ptrs[m]      = x_f32_buf_  + static_cast<size_t>(tk) * D_HIDDEN;
                        et.xg_ptrs[m]     = x_gsum_buf_ + static_cast<size_t>(tk) * N_GRP64;
                        et.xq_ptrs[m]     = x_q_buf_    + static_cast<size_t>(tk) * D_HIDDEN;
                        et.xsc_ptrs[m]    = x_sc_buf_   + static_cast<size_t>(tk) * N_GRP64;
                        et.xe_ptrs[m]     = x_even_buf_ + static_cast<size_t>(tk) * X_HALF_STRIDE;
                        et.xo_ptrs[m]     = x_odd_buf_  + static_cast<size_t>(tk) * X_HALF_STRIDE;
                        ++m;
                    }
                }
            } else {
                m = raw_m;
                for (int k = 0; k < m; ++k) {
                    int tk = pair_tok_ids[p0 + k];
                    et.tok_ids[k]     = tk;
                    et.tok_weights[k] = pair_weights[p0 + k];
                    et.x_ptrs[k]      = x_f32_buf_  + static_cast<size_t>(tk) * D_HIDDEN;
                    et.xg_ptrs[k]     = x_gsum_buf_ + static_cast<size_t>(tk) * N_GRP64;
                    et.xq_ptrs[k]     = x_q_buf_    + static_cast<size_t>(tk) * D_HIDDEN;
                    et.xsc_ptrs[k]    = x_sc_buf_   + static_cast<size_t>(tk) * N_GRP64;
                    et.xe_ptrs[k]     = x_even_buf_ + static_cast<size_t>(tk) * X_HALF_STRIDE;
                    et.xo_ptrs[k]     = x_odd_buf_  + static_cast<size_t>(tk) * X_HALF_STRIDE;
                }
            }
            et.m_toks = m;
            cursor += m;
        }

        if (use_fused_mxfp4_raw) {
            // Work-weighted contiguous 32-row unit partition across `eff_nt` threads:
            // every thread streams contiguous w1/w3/s1/s3 slices sequentially from DDR5
            // and writes to cache-line-disjoint (64 B) slices of pre-split ae/ao!
            const int nt = eff_nt;
            const int tot_units = U * P1_UNITS_PER_EXP;
            int64_t u_wt[MAX_EXPERTS_L];
            int64_t exp_pref[MAX_EXPERTS_L + 1];
            exp_pref[0] = 0;
            for (int u = 0; u < U; ++u) {
                const int mt = job_.experts[u].m_toks;
                u_wt[u] = (S == 1) ? 1LL : (10LL + 3LL * static_cast<int64_t>(std::max(0, mt - 1)));
                exp_pref[u + 1] = exp_pref[u] + static_cast<int64_t>(P1_UNITS_PER_EXP) * u_wt[u];
            }
            const int64_t tot_wt = exp_pref[U];
            fused_unit_lo_[0] = 0;
            for (int t = 1; t < nt; ++t) {
                const int64_t target = (tot_wt * static_cast<int64_t>(t)) / static_cast<int64_t>(nt);
                int ue = 0;
                while (ue + 1 < U && exp_pref[ue + 1] <= target) ++ue;
                int64_t rem = target - exp_pref[ue];
                int g_off = (u_wt[ue] > 0) ? static_cast<int>(rem / u_wt[ue]) : 0;
                if (g_off > P1_UNITS_PER_EXP) g_off = P1_UNITS_PER_EXP;
                int split = ue * P1_UNITS_PER_EXP + g_off;
                if (split < fused_unit_lo_[t - 1]) split = fused_unit_lo_[t - 1];
                if (split > tot_units) split = tot_units;
                fused_unit_lo_[t] = split;
            }
            for (int t = 0; t < nt; ++t) {
                fused_unit_hi_[t] = (t + 1 < nt) ? fused_unit_lo_[t + 1] : tot_units;
            }
        } else if (use_fused_s28) {
            // Build work-weighted contiguous unit partition across `eff_nt` threads so every thread streams
            // contiguous expert weight slices sequentially from DDR5 while balancing heterogeneous `m_toks`!
            const int nt = eff_nt;
            const int tot_units = U * P1_UNITS_PER_EXP;
            int64_t u_wt[MAX_FUSED_U];
            int64_t exp_pref[MAX_FUSED_U + 1];
            exp_pref[0] = 0;
            for (int u = 0; u < U; ++u) {
                const ExpertTaskV10& et = job_.experts[u];
                int64_t base_w = (et.fmt == FMT_Q3_G64) ? 14 : 10;
                u_wt[u] = base_w + 3 * static_cast<int64_t>(std::max(0, et.m_toks - 1));
                exp_pref[u + 1] = exp_pref[u] + static_cast<int64_t>(P1_UNITS_PER_EXP) * u_wt[u];
            }
            const int64_t tot_wt = exp_pref[U];
            fused_unit_lo_[0] = 0;
            for (int t = 1; t < nt; ++t) {
                const int64_t target = (tot_wt * static_cast<int64_t>(t)) / static_cast<int64_t>(nt);
                int ue = 0;
                while (ue + 1 < U && exp_pref[ue + 1] <= target) ++ue;
                int64_t rem = target - exp_pref[ue];
                int g_off = (u_wt[ue] > 0) ? static_cast<int>(rem / u_wt[ue]) : 0;
                if (g_off > P1_UNITS_PER_EXP) g_off = P1_UNITS_PER_EXP;
                int split = ue * P1_UNITS_PER_EXP + g_off;
                if (split < fused_unit_lo_[t - 1]) split = fused_unit_lo_[t - 1];
                if (split > tot_units) split = tot_units;
                fused_unit_lo_[t] = split;
            }
            for (int t = 0; t < nt; ++t) {
                fused_unit_hi_[t] = (t + 1 < nt) ? fused_unit_lo_[t + 1] : tot_units;
                int lo = fused_unit_lo_[t];
                int hi = fused_unit_hi_[t];
                if (lo < hi) {
                    int u_first = lo / P1_UNITS_PER_EXP;
                    int u_last  = (hi - 1) / P1_UNITS_PER_EXP;
                    for (int u = u_first; u <= u_last; ++u) {
                        ExpertTaskV10& et = job_.experts[u];
                        if (t < et.fused_t_lo) et.fused_t_lo = t;
                        if (t + 1 > et.fused_t_hi) et.fused_t_hi = t + 1;
                    }
                }
            }
        }

        dispatch_sync(eff_nt);

        if (stats_out != nullptr) {
            int rt_s1 = 0, rt_s2 = 0;
            for (int u = 0; u < U; ++u) {
                const ExpertTaskV10& et = job_.experts[u];
                const int n_seg = (et.sub_nt_used > 0) ? et.sub_nt_used : 1;
                int u_s1 = 0;
                for (int sg = 0; sg < n_seg; ++sg) {
                    u_s1 += (et.sub_nt_used > 0) ? et.sub_cnt[sg] : et.n_act_s1;
                }
                rt_s1 += u_s1;
                if (beta_r_s2 > 0.0f) {
                    if (S == 1) {
                        float sq = 0.0f;
                        for (int t = 0; t < job_.active_nt; ++t) sq += et.partial_sq[t];
                        float thr = beta_r_s2 * sqrtf(sq * INV_D_INTER);
                        int cnt = 0;
                        for (int sg = 0; sg < n_seg; ++sg) {
                            const int off = (et.sub_nt_used > 0) ? et.sub_off[sg] : 0;
                            const int nc  = (et.sub_nt_used > 0) ? et.sub_cnt[sg] : et.n_act_s1;
                            for (int idx = 0; idx < nc; ++idx) {
                                if (fabsf(et.act_base[off + idx]) >= thr) ++cnt;
                            }
                        }
                        rt_s2 += cnt;
                    } else {
                        rt_s2 += et.n_act_s2;
                    }
                } else {
                    rt_s2 += u_s1;
                }
            }
            stats_out[0] = U * D_INTER;
            stats_out[1] = rt_s1;
            stats_out[2] = rt_s2;
        }
    }

    int64_t get_qpc_freq() const { return qpc_freq_; }

private:
    static inline void spin_barrier(std::atomic<int>& cnt, int nt) {
        cnt.fetch_add(1, std::memory_order_acq_rel);
        while (cnt.load(std::memory_order_acquire) < nt) {
            _mm_pause();
        }
    }

    // =========================================================================
    // V4.1 REGISTER-TILED MULTI-TOKEN FUSED S=2..8 FAST PATH (Q2_G64 & Q3_G64)
    //   - Single-pass DDR5 weight streaming across m=1..5 (and chunked m>5)
    //   - 1 Global Barrier when br1==0 (fused gate+up+SiLU, 0 g_base traffic)
    //   - 2 Global Barriers when br1>0 (inline RMS + L1-hot row filter)
    //   - PB=128 Register-Tiled Hoisted-Bias Prefetched `down_T` + SIMD BF16
    // =========================================================================
    void execute_fused_s28_slice(int tid) {
        const int nt        = job_.active_nt;
        const int U         = job_.U;
        const int S         = job_.S;
        const bool use_i16  = (job_.q2_mode == 1);
        const float lim     = job_.swiglu_limit;
        const float br1     = job_.beta_r_s1;
        const float br2     = job_.beta_r_s2;
        const bool use_r_s2 = (br2 > 0.0f);
        const int u_start   = fused_unit_lo_[tid];
        const int u_end     = fused_unit_hi_[tid];

        float* my_gsq = fused_gsq_buf_ + static_cast<size_t>(tid) * MAX_FUSED_U * MAX_FUSED_S;
        float* my_asq = fused_asq_buf_ + static_cast<size_t>(tid) * MAX_FUSED_U * MAX_FUSED_S;

        auto dot_4rows_s1 = [&](const ExpertTaskV10& et, const uint8_t* mat, int j0, int j1, int j2, int j3,
                                float& o0, float& o1, float& o2, float& o3) {
            if (et.fmt == FMT_Q2_G64) {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q2_ROW_BYTES;
                const uint8_t* r1 = mat + static_cast<size_t>(j1) * Q2_ROW_BYTES;
                const uint8_t* r2 = mat + static_cast<size_t>(j2) * Q2_ROW_BYTES;
                const uint8_t* r3 = mat + static_cast<size_t>(j3) * Q2_ROW_BYTES;
                if (use_i16) dot_q2_vnni_4rows_s1(r0, r1, r2, r3, et.xq_ptrs[0], et.xsc_ptrs[0], et.xg_ptrs[0], o0, o1, o2, o3);
                else         dot_q2_fp32_4rows_s1(r0, r1, r2, r3, et.x_ptrs[0],  et.xg_ptrs[0], o0, o1, o2, o3);
            } else {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q3_ROW_BYTES;
                const uint8_t* r1 = mat + static_cast<size_t>(j1) * Q3_ROW_BYTES;
                const uint8_t* r2 = mat + static_cast<size_t>(j2) * Q3_ROW_BYTES;
                const uint8_t* r3 = mat + static_cast<size_t>(j3) * Q3_ROW_BYTES;
                if (use_i16) dot_q3_int16_4rows_s1(r0, r1, r2, r3, et.xq_ptrs[0], et.xsc_ptrs[0], et.xg_ptrs[0], o0, o1, o2, o3);
                else         dot_q3_fp32_4rows_s1(r0, r1, r2, r3, et.x_ptrs[0],  et.xg_ptrs[0], o0, o1, o2, o3);
            }
        };

        auto dot_4rows_ptrs_m = [&](const ExpertTaskV10& et,
                                    const uint8_t* r0, const uint8_t* r1,
                                    const uint8_t* r2, const uint8_t* r3, int m,
                                    float* o0, float* o1, float* o2, float* o3) {
            if (et.fmt == FMT_Q2_G64) {
                if (use_i16) dot_q2_vnni_4rows_batch_any(r0, r1, r2, r3, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, o0, o1, o2, o3);
                else         dot_q2_4rows_any(r0, r1, r2, r3, et.x_ptrs, et.xg_ptrs, m, o0, o1, o2, o3);
            } else {
                if (use_i16) dot_q3_int16_4rows_batch_any(r0, r1, r2, r3, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, o0, o1, o2, o3);
                else         dot_q3_4rows_any(r0, r1, r2, r3, et.x_ptrs, et.xg_ptrs, m, o0, o1, o2, o3);
            }
        };

        auto dot_2rows_sub = [&](const ExpertTaskV10& et, const uint8_t* mat, int j0, int j1, int mc,
                                 const float* const* xp, const int16_t* const* xqp,
                                 const float* const* xscp, const float* const* xgp,
                                 float* o0, float* o1) {
            if (et.fmt == FMT_Q2_G64) {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q2_ROW_BYTES;
                const uint8_t* r1 = mat + static_cast<size_t>(j1) * Q2_ROW_BYTES;
                if (use_i16) dot_q2_vnni_2rows_batch_any(r0, r1, xqp, xscp, xgp, mc, o0, o1);
                else         dot_q2_2rows_any(r0, r1, xp, xgp, mc, o0, o1);
            } else {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q3_ROW_BYTES;
                const uint8_t* r1 = mat + static_cast<size_t>(j1) * Q3_ROW_BYTES;
                if (use_i16) dot_q3_int16_2rows_batch_any(r0, r1, xqp, xscp, xgp, mc, o0, o1);
                else         dot_q3_2rows_any(r0, r1, xp, xgp, mc, o0, o1);
            }
        };

        auto dot_1row_sub = [&](const ExpertTaskV10& et, const uint8_t* mat, int j0, int mc,
                                const float* const* xp, const int16_t* const* xqp,
                                const float* const* xscp, const float* const* xgp,
                                float* o0) {
            if (et.fmt == FMT_Q2_G64) {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q2_ROW_BYTES;
                if (use_i16) dot_q2_vnni_1row_batch_any(r0, xqp, xscp, xgp, mc, o0);
                else         dot_q2_1row_any(r0, xp, xgp, mc, o0);
            } else {
                const uint8_t* r0 = mat + static_cast<size_t>(j0) * Q3_ROW_BYTES;
                if (use_i16) dot_q3_int16_1row_batch_any(r0, xqp, xscp, xgp, mc, o0);
                else         dot_q3_1row_any(r0, xp, xgp, mc, o0);
            }
        };

        auto dot_2rows_m = [&](const ExpertTaskV10& et, const uint8_t* mat, int j0, int j1, int m,
                               float* o0, float* o1) {
            dot_2rows_sub(et, mat, j0, j1, m, et.x_ptrs, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, o0, o1);
        };

        auto dot_1row_m = [&](const ExpertTaskV10& et, const uint8_t* mat, int j0, int m, float* o0) {
            dot_1row_sub(et, mat, j0, m, et.x_ptrs, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, o0);
        };

        static const uint8_t kPop16[16] = { 0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4 };
        auto popcnt8 = [&](uint8_t x) -> int {
            return static_cast<int>(kPop16[x & 15u] + kPop16[x >> 4]);
        };

        if (br1 <= 0.0f) {
            // -----------------------------------------------------------------
            // DENSE FUSED GATE + UP + SiLU (ZERO g_base memory traffic, 1 barrier!)
            // -----------------------------------------------------------------
            int cur = u_start;
            while (cur < u_end) {
                const int u = cur / P1_UNITS_PER_EXP;
                const int g0 = cur % P1_UNITS_PER_EXP;
                const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                const int nxt = (u_end < u_lim) ? u_end : u_lim;
                const int r_start = g0 << 5;
                const int r_end   = (g0 + (nxt - cur)) << 5;
                cur = nxt;

                const ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                const size_t row_b = (et.fmt == FMT_Q2_G64) ? static_cast<size_t>(Q2_ROW_BYTES) : static_cast<size_t>(Q3_ROW_BYTES);
                const uint8_t* gw = et.base_ptr + ((et.fmt == FMT_Q2_G64) ? Q2_OFF_GATE : Q3_OFF_GATE);
                const uint8_t* uw = et.base_ptr + ((et.fmt == FMT_Q2_G64) ? Q2_OFF_UP   : Q3_OFF_UP);

                float local_asq[MAX_FUSED_S] = { 0.0f };
                if (m == 1) {
                    const float rw = use_r_s2 ? 1.0f : et.tok_weights[0];
                    float* dst_a = et.act_base;
                    for (int r = r_start; r < r_end; r += 4) {
                        if (r + 4 < r_end) {
                            const char* pg0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 4) * row_b);
                            const char* pg1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 5) * row_b);
                            const char* pu0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(r + 4) * row_b);
                            const char* pu1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(r + 5) * row_b);
                            _mm_prefetch(pg0, _MM_HINT_T0); _mm_prefetch(pg0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pg1, _MM_HINT_T0); _mm_prefetch(pg1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pu0, _MM_HINT_T0); _mm_prefetch(pu0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pu1, _MM_HINT_T0); _mm_prefetch(pu1 + 64, _MM_HINT_T0);
                        }
                        float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                        dot_4rows_s1(et, gw, r, r + 1, r + 2, r + 3, gv0, gv1, gv2, gv3);
                        dot_4rows_s1(et, uw, r, r + 1, r + 2, r + 3, uv0, uv1, uv2, uv3);
                        float a0 = silu_clamped_scalar(gv0, lim) * clamp_up_scalar(uv0, lim);
                        float a1 = silu_clamped_scalar(gv1, lim) * clamp_up_scalar(uv1, lim);
                        float a2 = silu_clamped_scalar(gv2, lim) * clamp_up_scalar(uv2, lim);
                        float a3 = silu_clamped_scalar(gv3, lim) * clamp_up_scalar(uv3, lim);
                        if (use_r_s2) {
                            dst_a[r] = a0; dst_a[r + 1] = a1; dst_a[r + 2] = a2; dst_a[r + 3] = a3;
                            local_asq[0] += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                        } else {
                            dst_a[r] = a0 * rw; dst_a[r + 1] = a1 * rw; dst_a[r + 2] = a2 * rw; dst_a[r + 3] = a3 * rw;
                        }
                    }
                } else {
                    float gv0[MAX_FUSED_S], gv1[MAX_FUSED_S];
                    float uv0[MAX_FUSED_S], uv1[MAX_FUSED_S];
                    for (int r = r_start; r < r_end; r += 2) {
                        if (r + 2 < r_end) {
                            const char* pg0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 2) * row_b);
                            const char* pg1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 3) * row_b);
                            const char* pu0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(r + 2) * row_b);
                            const char* pu1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(r + 3) * row_b);
                            _mm_prefetch(pg0, _MM_HINT_T0); _mm_prefetch(pg0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pg1, _MM_HINT_T0); _mm_prefetch(pg1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pu0, _MM_HINT_T0); _mm_prefetch(pu0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pu1, _MM_HINT_T0); _mm_prefetch(pu1 + 64, _MM_HINT_T0);
                        }
                        dot_4rows_ptrs_m(
                            et,
                            gw + static_cast<size_t>(r)     * row_b,
                            gw + static_cast<size_t>(r + 1) * row_b,
                            uw + static_cast<size_t>(r)     * row_b,
                            uw + static_cast<size_t>(r + 1) * row_b,
                            m, gv0, gv1, uv0, uv1
                        );
                        float* dst0 = et.act_base + static_cast<size_t>(r) * m;
                        float* dst1 = dst0 + m;
                        if (use_r_s2) {
                            for (int k = 0; k < m; ++k) {
                                float a0 = silu_clamped_scalar(gv0[k], lim) * clamp_up_scalar(uv0[k], lim);
                                float a1 = silu_clamped_scalar(gv1[k], lim) * clamp_up_scalar(uv1[k], lim);
                                dst0[k] = a0;
                                dst1[k] = a1;
                                local_asq[k] += a0 * a0 + a1 * a1;
                            }
                        } else {
                            for (int k = 0; k < m; ++k) {
                                const float rw = et.tok_weights[k];
                                dst0[k] = silu_clamped_scalar(gv0[k], lim) * clamp_up_scalar(uv0[k], lim) * rw;
                                dst1[k] = silu_clamped_scalar(gv1[k], lim) * clamp_up_scalar(uv1[k], lim) * rw;
                            }
                        }
                    }
                }
                if (use_r_s2) {
                    float* dst_sq = my_asq + u * MAX_FUSED_S;
                    for (int k = 0; k < m; ++k) dst_sq[k] = local_asq[k];
                }
            }
            // ONLY 1 GLOBAL BARRIER for dense Gate+Up!
            spin_barrier(b2_done_, nt);
        } else {
            // -----------------------------------------------------------------
            // SPARSE STAGE-1: Gate+inline_gsq -> Barrier 1 -> L1-hot filter+Up -> Barrier 2
            // -----------------------------------------------------------------
            int cur = u_start;
            while (cur < u_end) {
                const int u = cur / P1_UNITS_PER_EXP;
                const int g0 = cur % P1_UNITS_PER_EXP;
                const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                const int nxt = (u_end < u_lim) ? u_end : u_lim;
                const int r_start = g0 << 5;
                const int r_end   = (g0 + (nxt - cur)) << 5;
                cur = nxt;

                const ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                const size_t row_b = (et.fmt == FMT_Q2_G64) ? static_cast<size_t>(Q2_ROW_BYTES) : static_cast<size_t>(Q3_ROW_BYTES);
                const uint8_t* gw = et.base_ptr + ((et.fmt == FMT_Q2_G64) ? Q2_OFF_GATE : Q3_OFF_GATE);
                float local_gsq[MAX_FUSED_S] = { 0.0f };

                if (m == 1) {
                    float* g_dst = et.g_base;
                    for (int r = r_start; r < r_end; r += 4) {
                        if (r + 4 < r_end) {
                            const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 4) * row_b);
                            const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 5) * row_b);
                            const char* pf2 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 6) * row_b);
                            const char* pf3 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 7) * row_b);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf2, _MM_HINT_T0); _mm_prefetch(pf2 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf3, _MM_HINT_T0); _mm_prefetch(pf3 + 64, _MM_HINT_T0);
                        }
                        float gv0, gv1, gv2, gv3;
                        dot_4rows_s1(et, gw, r, r + 1, r + 2, r + 3, gv0, gv1, gv2, gv3);
                        gv0 = silu_clamped_scalar(gv0, lim);
                        gv1 = silu_clamped_scalar(gv1, lim);
                        gv2 = silu_clamped_scalar(gv2, lim);
                        gv3 = silu_clamped_scalar(gv3, lim);
                        g_dst[r] = gv0; g_dst[r + 1] = gv1; g_dst[r + 2] = gv2; g_dst[r + 3] = gv3;
                        local_gsq[0] += gv0 * gv0 + gv1 * gv1 + gv2 * gv2 + gv3 * gv3;
                    }
                } else {
                    float gv0[MAX_FUSED_S], gv1[MAX_FUSED_S], gv2[MAX_FUSED_S], gv3[MAX_FUSED_S];
                    for (int r = r_start; r < r_end; r += 4) {
                        if (r + 4 < r_end) {
                            const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 4) * row_b);
                            const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 5) * row_b);
                            const char* pf2 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 6) * row_b);
                            const char* pf3 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 7) * row_b);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf2, _MM_HINT_T0); _mm_prefetch(pf2 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf3, _MM_HINT_T0); _mm_prefetch(pf3 + 64, _MM_HINT_T0);
                        }
                        dot_4rows_ptrs_m(
                            et,
                            gw + static_cast<size_t>(r)     * row_b,
                            gw + static_cast<size_t>(r + 1) * row_b,
                            gw + static_cast<size_t>(r + 2) * row_b,
                            gw + static_cast<size_t>(r + 3) * row_b,
                            m, gv0, gv1, gv2, gv3
                        );
                        float* dst0 = et.g_base + static_cast<size_t>(r) * m;
                        float* dst1 = dst0 + m;
                        float* dst2 = dst1 + m;
                        float* dst3 = dst2 + m;
                        for (int k = 0; k < m; ++k) {
                            float s0 = silu_clamped_scalar(gv0[k], lim);
                            float s1 = silu_clamped_scalar(gv1[k], lim);
                            float s2 = silu_clamped_scalar(gv2[k], lim);
                            float s3 = silu_clamped_scalar(gv3[k], lim);
                            dst0[k] = s0; dst1[k] = s1; dst2[k] = s2; dst3[k] = s3;
                            local_gsq[k] += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                        }
                    }
                }
                float* dst_sq = my_gsq + u * MAX_FUSED_S;
                for (int k = 0; k < m; ++k) dst_sq[k] = local_gsq[k];
            }

            spin_barrier(b1_done_, nt);

            // Pass 2: SAME contiguous expert slices (g_base is L1/L2-hot in this core!) -> inline filter + sparse Up!
            uint16_t* act_r = fused_loc_ch_buf_ + static_cast<size_t>(tid) * D_INTER;
            uint8_t   act_m[D_INTER];
            cur = u_start;
            while (cur < u_end) {
                const int u = cur / P1_UNITS_PER_EXP;
                const int g0 = cur % P1_UNITS_PER_EXP;
                const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                const int nxt = (u_end < u_lim) ? u_end : u_lim;
                const int r_start = g0 << 5;
                const int r_end   = (g0 + (nxt - cur)) << 5;
                cur = nxt;

                const ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                float thr1[MAX_FUSED_S];
                for (int k = 0; k < m; ++k) {
                    float tot = 0.0f;
                    for (int t = et.fused_t_lo; t < et.fused_t_hi; ++t) {
                        if (fused_unit_lo_[t] < fused_unit_hi_[t]) {
                            tot += fused_gsq_buf_[(static_cast<size_t>(t) * MAX_FUSED_U + u) * MAX_FUSED_S + k];
                        }
                    }
                    thr1[k] = br1 * sqrtf(tot * INV_D_INTER);
                }

                int na = 0;
                if (m == 1) {
                    const float t0 = thr1[0];
                    for (int r = r_start; r < r_end; ++r) {
                        if (fabsf(et.g_base[r]) >= t0) {
                            act_r[na++] = static_cast<uint16_t>(r);
                        } else {
                            et.act_base[r] = 0.0f;
                        }
                    }
                } else {
                    for (int r = r_start; r < r_end; ++r) {
                        const float* gp = et.g_base + static_cast<size_t>(r) * m;
                        uint8_t bm = 0u;
                        for (int k = 0; k < m; ++k) {
                            if (fabsf(gp[k]) >= thr1[k]) bm |= static_cast<uint8_t>(1u << k);
                        }
                        if (bm != 0u) {
                            act_r[na] = static_cast<uint16_t>(r);
                            act_m[na] = bm;
                            ++na;
                        } else {
                            float* ap = et.act_base + static_cast<size_t>(r) * m;
                            for (int k = 0; k < m; ++k) ap[k] = 0.0f;
                        }
                    }
                }

                const size_t row_b = (et.fmt == FMT_Q2_G64) ? static_cast<size_t>(Q2_ROW_BYTES) : static_cast<size_t>(Q3_ROW_BYTES);
                const uint8_t* uw = et.base_ptr + ((et.fmt == FMT_Q2_G64) ? Q2_OFF_UP : Q3_OFF_UP);
                float local_asq[MAX_FUSED_S] = { 0.0f };

                if (m == 1) {
                    const float rw = use_r_s2 ? 1.0f : et.tok_weights[0];
                    int idx = 0;
                    for (; idx + 3 < na; idx += 4) {
                        const int j0 = act_r[idx], j1 = act_r[idx + 1], j2 = act_r[idx + 2], j3 = act_r[idx + 3];
                        if (idx + 7 < na) {
                            const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 4]) * row_b);
                            const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 5]) * row_b);
                            const char* pf2 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 6]) * row_b);
                            const char* pf3 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 7]) * row_b);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf2, _MM_HINT_T0); _mm_prefetch(pf2 + 64, _MM_HINT_T0);
                            _mm_prefetch(pf3, _MM_HINT_T0); _mm_prefetch(pf3 + 64, _MM_HINT_T0);
                        }
                        float u0, u1, u2, u3;
                        dot_4rows_s1(et, uw, j0, j1, j2, j3, u0, u1, u2, u3);
                        float a0 = et.g_base[j0] * clamp_up_scalar(u0, lim);
                        float a1 = et.g_base[j1] * clamp_up_scalar(u1, lim);
                        float a2 = et.g_base[j2] * clamp_up_scalar(u2, lim);
                        float a3 = et.g_base[j3] * clamp_up_scalar(u3, lim);
                        if (use_r_s2) {
                            et.act_base[j0] = a0; et.act_base[j1] = a1; et.act_base[j2] = a2; et.act_base[j3] = a3;
                            local_asq[0] += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                        } else {
                            et.act_base[j0] = a0 * rw; et.act_base[j1] = a1 * rw; et.act_base[j2] = a2 * rw; et.act_base[j3] = a3 * rw;
                        }
                    }
                    if (idx + 1 < na) {
                        const int j0 = act_r[idx], j1 = act_r[idx + 1];
                        float u0, u1;
                        dot_2rows_m(et, uw, j0, j1, 1, &u0, &u1);
                        float a0 = et.g_base[j0] * clamp_up_scalar(u0, lim);
                        float a1 = et.g_base[j1] * clamp_up_scalar(u1, lim);
                        if (use_r_s2) { et.act_base[j0] = a0; et.act_base[j1] = a1; local_asq[0] += a0 * a0 + a1 * a1; }
                        else          { et.act_base[j0] = a0 * rw; et.act_base[j1] = a1 * rw; }
                        idx += 2;
                    }
                    if (idx < na) {
                        const int j0 = act_r[idx];
                        float u0;
                        dot_1row_m(et, uw, j0, 1, &u0);
                        float a0 = et.g_base[j0] * clamp_up_scalar(u0, lim);
                        if (use_r_s2) { et.act_base[j0] = a0; local_asq[0] += a0 * a0; }
                        else          { et.act_base[j0] = a0 * rw; }
                    }
                } else {
                    // Active-token masked sparse Up: skips zero-gate tokens in registers while streaming uw ONCE!
                    const float*   sub_x[MAX_FUSED_S];
                    const int16_t* sub_xq[MAX_FUSED_S];
                    const float*   sub_xsc[MAX_FUSED_S];
                    const float*   sub_xg[MAX_FUSED_S];
                    int            sub_k[MAX_FUSED_S];
                    float uv0[MAX_FUSED_S], uv1[MAX_FUSED_S];
                    int idx = 0;
                    while (idx < na) {
                        if (idx + 1 < na) {
                            const uint8_t bm0 = act_m[idx];
                            const uint8_t bm1 = act_m[idx + 1];
                            const uint8_t ubm = static_cast<uint8_t>(bm0 | bm1);
                            const int c0 = popcnt8(bm0);
                            const int c1 = popcnt8(bm1);
                            const int cu = popcnt8(ubm);
                            if (2 * cu <= c0 + c1 + 1) {
                                const int j0 = act_r[idx], j1 = act_r[idx + 1];
                                if (idx + 3 < na) {
                                    const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 2]) * row_b);
                                    const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 3]) * row_b);
                                    _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                                    _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                                }
                                int mc = 0;
                                if (cu == m) {
                                    dot_2rows_m(et, uw, j0, j1, m, uv0, uv1);
                                    const float* gp0 = et.g_base + static_cast<size_t>(j0) * m;
                                    const float* gp1 = et.g_base + static_cast<size_t>(j1) * m;
                                    float* ap0 = et.act_base + static_cast<size_t>(j0) * m;
                                    float* ap1 = et.act_base + static_cast<size_t>(j1) * m;
                                    if (use_r_s2) {
                                        for (int k = 0; k < m; ++k) {
                                            const uint8_t kb = static_cast<uint8_t>(1u << k);
                                            float a0 = (bm0 & kb) ? (gp0[k] * clamp_up_scalar(uv0[k], lim)) : 0.0f;
                                            float a1 = (bm1 & kb) ? (gp1[k] * clamp_up_scalar(uv1[k], lim)) : 0.0f;
                                            ap0[k] = a0; ap1[k] = a1;
                                            local_asq[k] += a0 * a0 + a1 * a1;
                                        }
                                    } else {
                                        for (int k = 0; k < m; ++k) {
                                            const uint8_t kb = static_cast<uint8_t>(1u << k);
                                            const float rw = et.tok_weights[k];
                                            ap0[k] = (bm0 & kb) ? (gp0[k] * clamp_up_scalar(uv0[k], lim) * rw) : 0.0f;
                                            ap1[k] = (bm1 & kb) ? (gp1[k] * clamp_up_scalar(uv1[k], lim) * rw) : 0.0f;
                                        }
                                    }
                                } else {
                                    for (int k = 0; k < m; ++k) {
                                        if (ubm & static_cast<uint8_t>(1u << k)) {
                                            sub_k[mc]   = k;
                                            sub_x[mc]   = et.x_ptrs[k];
                                            sub_xq[mc]  = et.xq_ptrs[k];
                                            sub_xsc[mc] = et.xsc_ptrs[k];
                                            sub_xg[mc]  = et.xg_ptrs[k];
                                            ++mc;
                                        }
                                    }
                                    dot_2rows_sub(et, uw, j0, j1, mc, sub_x, sub_xq, sub_xsc, sub_xg, uv0, uv1);
                                    const float* gp0 = et.g_base + static_cast<size_t>(j0) * m;
                                    const float* gp1 = et.g_base + static_cast<size_t>(j1) * m;
                                    float* ap0 = et.act_base + static_cast<size_t>(j0) * m;
                                    float* ap1 = et.act_base + static_cast<size_t>(j1) * m;
                                    for (int k = 0; k < m; ++k) { ap0[k] = 0.0f; ap1[k] = 0.0f; }
                                    if (use_r_s2) {
                                        for (int q = 0; q < mc; ++q) {
                                            const int k = sub_k[q];
                                            const uint8_t kb = static_cast<uint8_t>(1u << k);
                                            if (bm0 & kb) { float a0 = gp0[k] * clamp_up_scalar(uv0[q], lim); ap0[k] = a0; local_asq[k] += a0 * a0; }
                                            if (bm1 & kb) { float a1 = gp1[k] * clamp_up_scalar(uv1[q], lim); ap1[k] = a1; local_asq[k] += a1 * a1; }
                                        }
                                    } else {
                                        for (int q = 0; q < mc; ++q) {
                                            const int k = sub_k[q];
                                            const uint8_t kb = static_cast<uint8_t>(1u << k);
                                            const float rw = et.tok_weights[k];
                                            if (bm0 & kb) ap0[k] = gp0[k] * clamp_up_scalar(uv0[q], lim) * rw;
                                            if (bm1 & kb) ap1[k] = gp1[k] * clamp_up_scalar(uv1[q], lim) * rw;
                                        }
                                    }
                                }
                                idx += 2;
                                continue;
                            }
                        }
                        const int j0 = act_r[idx];
                        const uint8_t bm0 = act_m[idx];
                        if (idx + 2 < na) {
                            const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(act_r[idx + 2]) * row_b);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                        }
                        int mc = 0;
                        for (int k = 0; k < m; ++k) {
                            if (bm0 & static_cast<uint8_t>(1u << k)) {
                                sub_k[mc]   = k;
                                sub_x[mc]   = et.x_ptrs[k];
                                sub_xq[mc]  = et.xq_ptrs[k];
                                sub_xsc[mc] = et.xsc_ptrs[k];
                                sub_xg[mc]  = et.xg_ptrs[k];
                                ++mc;
                            }
                        }
                        dot_1row_sub(et, uw, j0, mc, sub_x, sub_xq, sub_xsc, sub_xg, uv0);
                        const float* gp0 = et.g_base + static_cast<size_t>(j0) * m;
                        float* ap0 = et.act_base + static_cast<size_t>(j0) * m;
                        for (int k = 0; k < m; ++k) ap0[k] = 0.0f;
                        if (use_r_s2) {
                            for (int q = 0; q < mc; ++q) {
                                const int k = sub_k[q];
                                float a0 = gp0[k] * clamp_up_scalar(uv0[q], lim);
                                ap0[k] = a0;
                                local_asq[k] += a0 * a0;
                            }
                        } else {
                            for (int q = 0; q < mc; ++q) {
                                const int k = sub_k[q];
                                ap0[k] = gp0[k] * clamp_up_scalar(uv0[q], lim) * et.tok_weights[k];
                            }
                        }
                        idx += 1;
                    }
                }
                if (use_r_s2) {
                    float* dst_sq = my_asq + u * MAX_FUSED_S;
                    for (int k = 0; k < m; ++k) dst_sq[k] = local_asq[k];
                }
            }

            spin_barrier(b2_done_, nt);
        }

        // =====================================================================
        // PHASE 3: LOCK-FREE REGISTER-TILED `PB=128` MULTI-TOKEN `down_T`
        // =====================================================================
        const int g_start   = (N_GRP64 * tid) / nt;
        const int g_end     = (N_GRP64 * (tid + 1)) / nt;
        const int n_grps    = g_end - g_start;
        const int col_start = g_start << 6;
        const int n_cols    = n_grps << 6;

        alignas(64) float stack_acc[MAX_FUSED_S * 640];
        std::vector<float> heap_acc;
        float* acc_ptr = nullptr;
        const size_t acc_n = static_cast<size_t>(S) * n_cols;
        if (n_cols <= 640) {
            acc_ptr = stack_acc;
            memset(acc_ptr, 0, acc_n * sizeof(float));
        } else {
            heap_acc.assign(acc_n + 16, 0.0f);
            uintptr_t raw = reinterpret_cast<uintptr_t>(heap_acc.data());
            acc_ptr = reinterpret_cast<float*>((raw + 63ULL) & ~63ULL);
        }

        alignas(64) float bias_g[MAX_FUSED_S][N_GRP64];
        for (int tk = 0; tk < S; ++tk) {
            memset(bias_g[tk], 0, static_cast<size_t>(n_grps) * sizeof(float));
        }

        uint16_t* loc_ch = fused_loc_ch_buf_ + static_cast<size_t>(tid) * D_INTER;
        float*    loc_a  = fused_loc_a_buf_  + static_cast<size_t>(tid) * D_INTER * MAX_FUSED_S;
        float*    acc_sub[MAX_FUSED_S];
        float*    bias_sub[MAX_FUSED_S];

        for (int u = 0; u < U; ++u) {
            ExpertTaskV10& et = job_.experts[u];
            const int m = et.m_toks;
            if (m <= 0) continue;
            for (int k = 0; k < m; ++k) {
                const int tk = et.tok_ids[k];
                acc_sub[k]  = acc_ptr + static_cast<size_t>(tk) * n_cols;
                bias_sub[k] = bias_g[tk];
            }

            if (br1 <= 0.0f && !use_r_s2) {
                if (tid == 0) { et.n_act_s1 = D_INTER; et.n_act_s2 = D_INTER; }
                down_t_fused_dispatch<true>(
                    et.fmt, et.base_ptr, nullptr, D_INTER,
                    et.act_base, m, g_start, n_grps, acc_sub, bias_sub
                );
            } else if (m >= 2 && m <= 5) {
                // Bitmask-Bucketed Sparse Down (2 <= m <= 5):
                // Partitions active rows into <= 31 exact active-token subsets:
                // ZERO wasted zero-FMAs, ZERO inner branches, EXACTLY 1x DDR5 reads!
                float thr2[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (use_r_s2) {
                    for (int k = 0; k < m; ++k) {
                        float tot = 0.0f;
                        for (int t = et.fused_t_lo; t < et.fused_t_hi; ++t) {
                            if (fused_unit_lo_[t] < fused_unit_hi_[t]) {
                                tot += fused_asq_buf_[(static_cast<size_t>(t) * MAX_FUSED_U + u) * MAX_FUSED_S + k];
                            }
                        }
                        thr2[k] = br2 * sqrtf(tot * INV_D_INTER);
                    }
                }
                const int n_bkt = (1 << m);
                uint16_t b_cnt[32];
                memset(b_cnt, 0, static_cast<size_t>(n_bkt) * sizeof(uint16_t));
                uint8_t row_bm[D_INTER];
                int n1_cnt = 0;
                int n2_tot = 0;
                if (use_r_s2) {
                    for (int j = 0; j < D_INTER; ++j) {
                        const float* ap = et.act_base + static_cast<size_t>(j) * m;
                        bool any_nz = false;
                        uint8_t bm = 0u;
                        for (int k = 0; k < m; ++k) {
                            const float v = ap[k];
                            if (v != 0.0f) {
                                any_nz = true;
                                if (fabsf(v) >= thr2[k]) bm |= static_cast<uint8_t>(1u << k);
                            }
                        }
                        if (any_nz) ++n1_cnt;
                        row_bm[j] = bm;
                        if (bm != 0u) { ++b_cnt[bm]; ++n2_tot; }
                    }
                } else {
                    for (int j = 0; j < D_INTER; ++j) {
                        const float* ap = et.act_base + static_cast<size_t>(j) * m;
                        uint8_t bm = 0u;
                        for (int k = 0; k < m; ++k) {
                            if (ap[k] != 0.0f) bm |= static_cast<uint8_t>(1u << k);
                        }
                        row_bm[j] = bm;
                        if (bm != 0u) { ++b_cnt[bm]; ++n2_tot; }
                    }
                    n1_cnt = n2_tot;
                }
                if (tid == 0) { et.n_act_s1 = (br1 <= 0.0f) ? D_INTER : n1_cnt; et.n_act_s2 = n2_tot; }
                if (n2_tot > 0) {
                    uint16_t b_off[33], b_cur[32];
                    uint32_t a_off[33], a_cur[32];
                    uint8_t  b_pop[32];
                    b_off[0] = 0; b_off[1] = 0;
                    a_off[0] = 0; a_off[1] = 0;
                    for (int b = 1; b < n_bkt; ++b) {
                        b_pop[b] = static_cast<uint8_t>(popcnt8(static_cast<uint8_t>(b)));
                        b_cur[b] = b_off[b];
                        a_cur[b] = a_off[b];
                        b_off[b + 1] = static_cast<uint16_t>(b_off[b] + b_cnt[b]);
                        a_off[b + 1] = a_off[b] + static_cast<uint32_t>(b_cnt[b]) * static_cast<uint32_t>(b_pop[b]);
                    }
                    if (use_r_s2) {
                        for (int j = 0; j < D_INTER; ++j) {
                            const uint8_t bm = row_bm[j];
                            if (bm == 0u) continue;
                            loc_ch[b_cur[bm]++] = static_cast<uint16_t>(j);
                            float* dst = loc_a + a_cur[bm];
                            a_cur[bm] += b_pop[bm];
                            const float* ap = et.act_base + static_cast<size_t>(j) * m;
                            int q = 0;
                            for (int k = 0; k < m; ++k) {
                                if (bm & static_cast<uint8_t>(1u << k)) dst[q++] = ap[k] * et.tok_weights[k];
                            }
                        }
                    } else {
                        for (int j = 0; j < D_INTER; ++j) {
                            const uint8_t bm = row_bm[j];
                            if (bm == 0u) continue;
                            loc_ch[b_cur[bm]++] = static_cast<uint16_t>(j);
                            float* dst = loc_a + a_cur[bm];
                            a_cur[bm] += b_pop[bm];
                            const float* ap = et.act_base + static_cast<size_t>(j) * m;
                            int q = 0;
                            for (int k = 0; k < m; ++k) {
                                if (bm & static_cast<uint8_t>(1u << k)) dst[q++] = ap[k];
                            }
                        }
                    }
                    float* acc_b[5];
                    float* bias_b[5];
                    for (int b = 1; b < n_bkt; ++b) {
                        const int nb = static_cast<int>(b_cnt[b]);
                        if (nb == 0) continue;
                        int mc = 0;
                        for (int k = 0; k < m; ++k) {
                            if (b & (1 << k)) {
                                acc_b[mc]  = acc_sub[k];
                                bias_b[mc] = bias_sub[k];
                                ++mc;
                            }
                        }
                        down_t_fused_dispatch<false>(
                            et.fmt, et.base_ptr, loc_ch + b_off[b], nb,
                            loc_a + a_off[b], mc, g_start, n_grps, acc_b, bias_b
                        );
                    }
                }
            } else if (use_r_s2) {
                float thr2[MAX_FUSED_S];
                for (int k = 0; k < m; ++k) {
                    float tot = 0.0f;
                    for (int t = et.fused_t_lo; t < et.fused_t_hi; ++t) {
                        if (fused_unit_lo_[t] < fused_unit_hi_[t]) {
                            tot += fused_asq_buf_[(static_cast<size_t>(t) * MAX_FUSED_U + u) * MAX_FUSED_S + k];
                        }
                    }
                    thr2[k] = br2 * sqrtf(tot * INV_D_INTER);
                }
                int n1_cnt = 0;
                int n2 = 0;
                for (int j = 0; j < D_INTER; ++j) {
                    const float* ap = et.act_base + static_cast<size_t>(j) * m;
                    bool any_nz = false;
                    bool any_s2 = false;
                    for (int k = 0; k < m; ++k) {
                        const float v = ap[k];
                        if (v != 0.0f) {
                            any_nz = true;
                            if (fabsf(v) >= thr2[k]) any_s2 = true;
                        }
                    }
                    if (any_nz) ++n1_cnt;
                    if (any_s2) {
                        loc_ch[n2] = static_cast<uint16_t>(j);
                        float* dst = loc_a + static_cast<size_t>(n2) * m;
                        for (int k = 0; k < m; ++k) {
                            const float v = ap[k];
                            dst[k] = (v != 0.0f && fabsf(v) >= thr2[k]) ? (v * et.tok_weights[k]) : 0.0f;
                        }
                        ++n2;
                    }
                }
                if (tid == 0) { et.n_act_s1 = (br1 <= 0.0f) ? D_INTER : n1_cnt; et.n_act_s2 = n2; }
                if (n2 > 0) {
                    down_t_fused_dispatch<false>(
                        et.fmt, et.base_ptr, loc_ch, n2,
                        loc_a, m, g_start, n_grps, acc_sub, bias_sub
                    );
                }
            } else {
                // br1 > 0.0f && !use_r_s2
                int n2 = 0;
                for (int j = 0; j < D_INTER; ++j) {
                    const float* ap = et.act_base + static_cast<size_t>(j) * m;
                    bool any_nz = false;
                    for (int k = 0; k < m; ++k) {
                        if (ap[k] != 0.0f) { any_nz = true; break; }
                    }
                    if (any_nz) {
                        loc_ch[n2] = static_cast<uint16_t>(j);
                        float* dst = loc_a + static_cast<size_t>(n2) * m;
                        for (int k = 0; k < m; ++k) dst[k] = ap[k];
                        ++n2;
                    }
                }
                if (tid == 0) { et.n_act_s1 = n2; et.n_act_s2 = n2; }
                if (n2 > 0) {
                    down_t_fused_dispatch<false>(
                        et.fmt, et.base_ptr, loc_ch, n2,
                        loc_a, m, g_start, n_grps, acc_sub, bias_sub
                    );
                }
            }
        }

        store_acc_with_bias_out_simd(acc_ptr, bias_g, S, col_start, n_grps, job_.out_ptr, job_.out_mode);
    }

    // =========================================================================
    // 100% BIT-EXACT 1-BARRIER FUSED `FMT_MXFP4_RAW` FAST PATH (1 <= S <= 5)
    //   - Zero barriers between w1 & w3, zero Phase 1.5, zero g_base writes!
    //   - Writes SwiGLU activations directly into pre-split 64B-aligned ae/ao
    //   - Single spin_barrier before Phase 3 (zero copy/scatter in Phase 3!)
    //   - 4-row unrolled w2 with 16-col balanced partition + SIMD BF16 RNE
    // =========================================================================
    template <int M>
    static inline void run_mxfp4_p12_rows(
        const ExpertTaskV10& et, int r_start, int r_end, float lim
    ) {
        const uint8_t* w1 = et.base_ptr + OFF_GU_W;
        const uint8_t* w3 = w1 + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
        const uint8_t* s1 = et.base_ptr + OFF_GU_S;
        const uint8_t* s3 = s1 + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
        float* dst_ae[M];
        float* dst_ao[M];
        float rw[M];
        for (int k = 0; k < M; ++k) {
            dst_ae[k] = et.act_base + static_cast<size_t>(k) * D_INTER;
            dst_ao[k] = dst_ae[k] + (D_INTER / 2);
            rw[k] = et.tok_weights[k];
        }
        if (r_start < r_end) {
            const char* p10 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r_start)     * GU_STRIDE_B);
            const char* p11 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r_start + 1) * GU_STRIDE_B);
            const char* p30 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r_start)     * GU_STRIDE_B);
            const char* p31 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r_start + 1) * GU_STRIDE_B);
            _mm_prefetch(p10, _MM_HINT_T0); _mm_prefetch(p10 + 64, _MM_HINT_T0);
            _mm_prefetch(p11, _MM_HINT_T0); _mm_prefetch(p11 + 64, _MM_HINT_T0);
            _mm_prefetch(p30, _MM_HINT_T0); _mm_prefetch(p30 + 64, _MM_HINT_T0);
            _mm_prefetch(p31, _MM_HINT_T0); _mm_prefetch(p31 + 64, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(r_start)     * GU_STRIDE_S), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(r_start + 1) * GU_STRIDE_S), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(r_start)     * GU_STRIDE_S), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(r_start + 1) * GU_STRIDE_S), _MM_HINT_T0);
        }
        float g0v[M], g1v[M], u0v[M], u1v[M];
        for (int r = r_start; r < r_end; r += 2) {
            if (r + 2 < r_end) {
                const char* p10 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r + 2) * GU_STRIDE_B);
                const char* p11 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r + 3) * GU_STRIDE_B);
                const char* p30 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r + 2) * GU_STRIDE_B);
                const char* p31 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r + 3) * GU_STRIDE_B);
                _mm_prefetch(p10, _MM_HINT_T0); _mm_prefetch(p10 + 64, _MM_HINT_T0);
                _mm_prefetch(p11, _MM_HINT_T0); _mm_prefetch(p11 + 64, _MM_HINT_T0);
                _mm_prefetch(p30, _MM_HINT_T0); _mm_prefetch(p30 + 64, _MM_HINT_T0);
                _mm_prefetch(p31, _MM_HINT_T0); _mm_prefetch(p31 + 64, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(r + 2) * GU_STRIDE_S), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(r + 3) * GU_STRIDE_S), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(r + 2) * GU_STRIDE_S), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(r + 3) * GU_STRIDE_S), _MM_HINT_T0);
            }
            dot_mxfp4_gate_up_2rows_m<M>(
                w1 + static_cast<size_t>(r)     * GU_STRIDE_B, s1 + static_cast<size_t>(r)     * GU_STRIDE_S,
                w1 + static_cast<size_t>(r + 1) * GU_STRIDE_B, s1 + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                w3 + static_cast<size_t>(r)     * GU_STRIDE_B, s3 + static_cast<size_t>(r)     * GU_STRIDE_S,
                w3 + static_cast<size_t>(r + 1) * GU_STRIDE_B, s3 + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                et.xe_ptrs, et.xo_ptrs, g0v, g1v, u0v, u1v
            );
            const int half_r = r >> 1;
            for (int k = 0; k < M; ++k) {
                dst_ae[k][half_r] = silu_clamped_scalar(g0v[k], lim) * clamp_up_scalar(u0v[k], lim) * rw[k];
                dst_ao[k][half_r] = silu_clamped_scalar(g1v[k], lim) * clamp_up_scalar(u1v[k], lim) * rw[k];
            }
        }
    }

    template <int M>
    static inline void run_mxfp4_p3_rows(
        const ExpertTaskV10& et, int col_start, int n_cols, double* __restrict acc_ptr
    ) {
        const float* ae_p[M];
        const float* ao_p[M];
        double* dst_rows[M];
        for (int k = 0; k < M; ++k) {
            const float* ab = et.act_base + static_cast<size_t>(k) * D_INTER;
            ae_p[k] = ab;
            ao_p[k] = ab + (D_INTER / 2);
            dst_rows[k] = acc_ptr + static_cast<size_t>(et.tok_ids[k]) * n_cols;
        }
        const uint8_t* dw = et.base_ptr + OFF_DN_W;
        const uint8_t* ds = et.base_ptr + OFF_DN_S;
        if (n_cols >= 4) {
            for (int dr = 0; dr < 4; ++dr) {
                const char* p = reinterpret_cast<const char*>(dw + static_cast<size_t>(col_start + dr) * DN_STRIDE_B);
                _mm_prefetch(p, _MM_HINT_T0); _mm_prefetch(p + 64, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(ds + static_cast<size_t>(col_start + dr) * DN_STRIDE_S), _MM_HINT_T0);
            }
        }
        float v0[M], v1[M], v2[M], v3[M];
        for (int i = 0; i < n_cols; i += 4) {
            const int r = col_start + i;
            if (i + 4 < n_cols) {
                for (int dr = 0; dr < 4; ++dr) {
                    const char* p = reinterpret_cast<const char*>(dw + static_cast<size_t>(r + 4 + dr) * DN_STRIDE_B);
                    _mm_prefetch(p, _MM_HINT_T0); _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ds + static_cast<size_t>(r + 4 + dr) * DN_STRIDE_S), _MM_HINT_T0);
                }
            }
            dot_mxfp4_4rows_m<M, DN_STRIDE_S>(
                dw + static_cast<size_t>(r)     * DN_STRIDE_B, ds + static_cast<size_t>(r)     * DN_STRIDE_S,
                dw + static_cast<size_t>(r + 1) * DN_STRIDE_B, ds + static_cast<size_t>(r + 1) * DN_STRIDE_S,
                dw + static_cast<size_t>(r + 2) * DN_STRIDE_B, ds + static_cast<size_t>(r + 2) * DN_STRIDE_S,
                dw + static_cast<size_t>(r + 3) * DN_STRIDE_B, ds + static_cast<size_t>(r + 3) * DN_STRIDE_S,
                ae_p, ao_p, v0, v1, v2, v3
            );
            for (int k = 0; k < M; ++k) {
                double* d = dst_rows[k] + i;
                d[0] += static_cast<double>(v0[k]);
                d[1] += static_cast<double>(v1[k]);
                d[2] += static_cast<double>(v2[k]);
                d[3] += static_cast<double>(v3[k]);
            }
        }
    }

    void execute_fused_mxfp4_raw_slice(int tid) {
        const int nt  = job_.active_nt;
        const int U   = job_.U;
        const int S   = job_.S;
        const float lim = job_.swiglu_limit;
        const int u_start = fused_unit_lo_[tid];
        const int u_end   = fused_unit_hi_[tid];

        // Fused Phase 1+2 (w1 + w3 + SwiGLU -> pre-split 64B-aligned ae/ao, ZERO barriers!)
        int cur = u_start;
        while (cur < u_end) {
            const int u = cur / P1_UNITS_PER_EXP;
            const int g0 = cur % P1_UNITS_PER_EXP;
            const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
            const int nxt = (u_end < u_lim) ? u_end : u_lim;
            const int r_start = g0 << 5;
            const int r_end   = (g0 + (nxt - cur)) << 5;
            cur = nxt;

            const ExpertTaskV10& et = job_.experts[u];
            const int m = et.m_toks;
            if (m == 1)      run_mxfp4_p12_rows<1>(et, r_start, r_end, lim);
            else if (m == 2) run_mxfp4_p12_rows<2>(et, r_start, r_end, lim);
            else if (m == 3) run_mxfp4_p12_rows<3>(et, r_start, r_end, lim);
            else if (m == 4) run_mxfp4_p12_rows<4>(et, r_start, r_end, lim);
            else if (m == 5) run_mxfp4_p12_rows<5>(et, r_start, r_end, lim);
        }

        // ONLY ONE SINGLE BARRIER before Phase 3!
        spin_barrier(b2_done_, nt);

        // Phase 3: 4-Row Unrolled w2 across balanced 16-row output column slices (5120 / 16 = 320 blocks)
        // Accumulates in FP64 (53-bit significand) so Queue 1 + Queue 2 is 100% associative & BF16 bit-exact!
        constexpr int N_BLK16 = D_HIDDEN / 16;
        const int b16_start = (N_BLK16 * tid) / nt;
        const int b16_end   = (N_BLK16 * (tid + 1)) / nt;
        const int col_start = b16_start << 4;
        const int n_cols    = (b16_end - b16_start) << 4;
        if (n_cols <= 0) return;

        alignas(64) double stack_acc[5 * 640];
        std::vector<double> heap_acc;
        double* acc_ptr = nullptr;
        const size_t acc_n = static_cast<size_t>(S) * n_cols;
        if (n_cols <= 640) {
            acc_ptr = stack_acc;
            memset(acc_ptr, 0, acc_n * sizeof(double));
        } else {
            heap_acc.assign(acc_n + 8, 0.0);
            uintptr_t raw = reinterpret_cast<uintptr_t>(heap_acc.data());
            acc_ptr = reinterpret_cast<double*>((raw + 63ULL) & ~63ULL);
        }

        for (int u = 0; u < U; ++u) {
            ExpertTaskV10& et = job_.experts[u];
            if (tid == 0) { et.n_act_s1 = D_INTER; et.n_act_s2 = D_INTER; }
            const int m = et.m_toks;
            if (m == 1)      run_mxfp4_p3_rows<1>(et, col_start, n_cols, acc_ptr);
            else if (m == 2) run_mxfp4_p3_rows<2>(et, col_start, n_cols, acc_ptr);
            else if (m == 3) run_mxfp4_p3_rows<3>(et, col_start, n_cols, acc_ptr);
            else if (m == 4) run_mxfp4_p3_rows<4>(et, col_start, n_cols, acc_ptr);
            else if (m == 5) run_mxfp4_p3_rows<5>(et, col_start, n_cols, acc_ptr);
        }

        store_acc_plain_out_f64_simd(acc_ptr, S, col_start, n_cols, job_.out_ptr, job_.out_mode);
    }

    void execute_slice(int tid) {
        if (job_.use_fused_mxfp4_raw) {
            execute_fused_mxfp4_raw_slice(tid);
            return;
        }
        if (job_.use_fused_s28) {
            execute_fused_s28_slice(tid);
            return;
        }
        const int nt = job_.active_nt;
        const int U  = job_.U;
        const int S  = job_.S;
        const int q2_mode = job_.q2_mode;
        const float lim = job_.swiglu_limit;
        const float br1 = job_.beta_r_s1;
        const float br2 = job_.beta_r_s2;
        const bool use_r_s2 = (br2 > 0.0f);

        // =====================================================================
        // PERFECTLY BALANCED S=1 `FMT_MXFP4_EXACT_T` FAST PATH (0% QUANT!)
        //   - Splits U*72 32-row units evenly across ALL `nt` threads (27 units/T
        //     at U=6, nt=16 -> 100.0% load balance vs 33% skew from expert split!)
        //   - Dense (br1<=0): 1 global barrier, fused 4-row w1+w3+SiLU!
        //   - Sparse (br1>0): 4-row w1 -> b1 -> fused L1 filter + 4-row sparse w3 -> b2 -> jb-factored w2_T+s2_T!
        // =====================================================================
        if (S == 1 && job_.all_mxfp4_exact_t && U > 0 && U <= 16) {
            const int tot_units = U * P1_UNITS_PER_EXP; // 72 * U
            const int u_start   = (tot_units * tid) / nt;
            const int u_end     = (tot_units * (tid + 1)) / nt;

            if (br1 <= 0.0f) {
                int cur = u_start;
                while (cur < u_end) {
                    const int u     = cur / P1_UNITS_PER_EXP;
                    const int g0    = cur % P1_UNITS_PER_EXP;
                    const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                    const int nxt   = (u_end < u_lim) ? u_end : u_lim;
                    const int r_start = g0 << 5;
                    const int r_end   = (g0 + (nxt - cur)) << 5;
                    cur = nxt;

                    ExpertTaskV10& et = job_.experts[u];
                    const uint8_t* w1 = et.base_ptr + OFF_GU_W;
                    const uint8_t* w3 = w1 + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
                    const uint8_t* s1 = et.base_ptr + OFF_GU_S;
                    const uint8_t* s3 = s1 + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
                    const float rw    = use_r_s2 ? 1.0f : et.tok_weights[0];
                    float local_asq   = 0.0f;
                    for (int r = r_start; r < r_end; r += 2) {
                        if (r + 2 < r_end) {
                            const char* p10 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r + 2) * GU_STRIDE_B);
                            const char* p11 = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r + 3) * GU_STRIDE_B);
                            const char* p30 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r + 2) * GU_STRIDE_B);
                            const char* p31 = reinterpret_cast<const char*>(w3 + static_cast<size_t>(r + 3) * GU_STRIDE_B);
                            _mm_prefetch(p10, _MM_HINT_T0); _mm_prefetch(p10 + 64, _MM_HINT_T0);
                            _mm_prefetch(p11, _MM_HINT_T0); _mm_prefetch(p11 + 64, _MM_HINT_T0);
                            _mm_prefetch(p30, _MM_HINT_T0); _mm_prefetch(p30 + 64, _MM_HINT_T0);
                            _mm_prefetch(p31, _MM_HINT_T0); _mm_prefetch(p31 + 64, _MM_HINT_T0);
                        }
                        float g0v, g1v, u0v, u1v;
                        dot_mxfp4_gate_up_2rows_m<1>(
                            w1 + static_cast<size_t>(r)     * GU_STRIDE_B, s1 + static_cast<size_t>(r)     * GU_STRIDE_S,
                            w1 + static_cast<size_t>(r + 1) * GU_STRIDE_B, s1 + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                            w3 + static_cast<size_t>(r)     * GU_STRIDE_B, s3 + static_cast<size_t>(r)     * GU_STRIDE_S,
                            w3 + static_cast<size_t>(r + 1) * GU_STRIDE_B, s3 + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                            et.xe_ptrs, et.xo_ptrs, &g0v, &g1v, &u0v, &u1v
                        );
                        const float a0 = silu_clamped_scalar(g0v, lim) * clamp_up_scalar(u0v, lim);
                        const float a1 = silu_clamped_scalar(g1v, lim) * clamp_up_scalar(u1v, lim);
                        et.ch_s1[r]     = static_cast<uint16_t>(r);
                        et.ch_s1[r + 1] = static_cast<uint16_t>(r + 1);
                        if (use_r_s2) {
                            et.act_base[r]     = a0;
                            et.act_base[r + 1] = a1;
                            local_asq += a0 * a0 + a1 * a1;
                        } else {
                            et.act_base[r]     = a0 * rw;
                            et.act_base[r + 1] = a1 * rw;
                        }
                    }
                    if (use_r_s2) et.partial_sq[tid] += local_asq;
                    if (r_start == 0) {
                        et.n_act_s1    = D_INTER;
                        et.sub_nt_used = 0;
                    }
                }
                spin_barrier(b2_done_, nt);
                goto v19_phase3_entry;
            }

            // Sparse Stage-1: 100% evenly balanced Phase 1 (4-row w1 + inline gsq) across all nt threads
            int cur = u_start;
            while (cur < u_end) {
                const int u     = cur / P1_UNITS_PER_EXP;
                const int g0    = cur % P1_UNITS_PER_EXP;
                const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                const int nxt   = (u_end < u_lim) ? u_end : u_lim;
                const int r_start = g0 << 5;
                const int r_end   = (g0 + (nxt - cur)) << 5;
                cur = nxt;

                ExpertTaskV10& et = job_.experts[u];
                const uint8_t* w1 = et.base_ptr + OFF_GU_W;
                const uint8_t* s1 = et.base_ptr + OFF_GU_S;
                float* g_row = et.g_base;
                float local_gsq = 0.0f;
                for (int r = r_start; r < r_end; r += 4) {
                    if (r + 4 < r_end) {
                        for (int dr = 0; dr < 4; ++dr) {
                            const char* pf = reinterpret_cast<const char*>(w1 + static_cast<size_t>(r + 4 + dr) * GU_STRIDE_B);
                            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(r + 4 + dr) * GU_STRIDE_S), _MM_HINT_T0);
                        }
                    }
                    float gv0, gv1, gv2, gv3;
                    dot_mxfp4_4rows_m<1, GU_STRIDE_S>(
                        w1 + static_cast<size_t>(r)     * GU_STRIDE_B, s1 + static_cast<size_t>(r)     * GU_STRIDE_S,
                        w1 + static_cast<size_t>(r + 1) * GU_STRIDE_B, s1 + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                        w1 + static_cast<size_t>(r + 2) * GU_STRIDE_B, s1 + static_cast<size_t>(r + 2) * GU_STRIDE_S,
                        w1 + static_cast<size_t>(r + 3) * GU_STRIDE_B, s1 + static_cast<size_t>(r + 3) * GU_STRIDE_S,
                        et.xe_ptrs, et.xo_ptrs, &gv0, &gv1, &gv2, &gv3
                    );
                    gv0 = silu_clamped_scalar(gv0, lim);
                    gv1 = silu_clamped_scalar(gv1, lim);
                    gv2 = silu_clamped_scalar(gv2, lim);
                    gv3 = silu_clamped_scalar(gv3, lim);
                    g_row[r]     = gv0;
                    g_row[r + 1] = gv1;
                    g_row[r + 2] = gv2;
                    g_row[r + 3] = gv3;
                    local_gsq += gv0 * gv0 + gv1 * gv1 + gv2 * gv2 + gv3 * gv3;
                }
                et.gate_sq_sub[tid] = local_gsq;
                et.sub_off[tid]     = r_start;
                et.sub_cnt[tid]     = 0;
            }
            if (tid == 0) {
                for (int u = 0; u < U; ++u) {
                    ExpertTaskV10& et = job_.experts[u];
                    for (int t = 0; t < nt; ++t) {
                        const int tu0 = (tot_units * t) / nt;
                        const int tu1 = (tot_units * (t + 1)) / nt;
                        const int lo  = std::max(tu0, u * P1_UNITS_PER_EXP);
                        const int hi  = std::min(tu1, (u + 1) * P1_UNITS_PER_EXP);
                        if (lo >= hi) et.sub_cnt[t] = 0;
                    }
                    et.sub_nt_used = nt;
                }
            }
            spin_barrier(b1_done_, nt);

            // Fused Phase 1.5 (L1-hot filter) + Phase 2 (4-row sparse w3 + inline asq) -- ZERO b15 barrier!
            cur = u_start;
            while (cur < u_end) {
                const int u     = cur / P1_UNITS_PER_EXP;
                const int g0    = cur % P1_UNITS_PER_EXP;
                const int u_lim = (u + 1) * P1_UNITS_PER_EXP;
                const int nxt   = (u_end < u_lim) ? u_end : u_lim;
                const int r_start = g0 << 5;
                const int r_end   = (g0 + (nxt - cur)) << 5;
                cur = nxt;

                ExpertTaskV10& et = job_.experts[u];
                const float* g_row = et.g_base;
                float tot_gsq = 0.0f;
                for (int t = 0; t < nt; ++t) tot_gsq += et.gate_sq_sub[t];
                const float thr1 = br1 * sqrtf(tot_gsq * INV_D_INTER);

                uint16_t* my_ch  = et.ch_s1 + r_start;
                float*    my_act = et.act_base + r_start;
                int local_n = 0;
                for (int r = r_start; r < r_end; ++r) {
                    if (fabsf(g_row[r]) >= thr1) my_ch[local_n++] = static_cast<uint16_t>(r);
                }

                const uint8_t* w3 = et.base_ptr + OFF_GU_W + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
                const uint8_t* s3 = et.base_ptr + OFF_GU_S + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
                const float rw    = use_r_s2 ? 1.0f : et.tok_weights[0];
                float local_asq   = 0.0f;
                int idx = 0;
                for (; idx + 3 < local_n; idx += 4) {
                    const int j0 = my_ch[idx];
                    const int j1 = my_ch[idx + 1];
                    const int j2 = my_ch[idx + 2];
                    const int j3 = my_ch[idx + 3];
                    if (idx + 7 < local_n) {
                        for (int dr = 0; dr < 4; ++dr) {
                            const int jf = my_ch[idx + 4 + dr];
                            const char* pf = reinterpret_cast<const char*>(w3 + static_cast<size_t>(jf) * GU_STRIDE_B);
                            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(jf) * GU_STRIDE_S), _MM_HINT_T0);
                        }
                    }
                    float u0, u1, u2, u3;
                    dot_mxfp4_4rows_m<1, GU_STRIDE_S>(
                        w3 + static_cast<size_t>(j0) * GU_STRIDE_B, s3 + static_cast<size_t>(j0) * GU_STRIDE_S,
                        w3 + static_cast<size_t>(j1) * GU_STRIDE_B, s3 + static_cast<size_t>(j1) * GU_STRIDE_S,
                        w3 + static_cast<size_t>(j2) * GU_STRIDE_B, s3 + static_cast<size_t>(j2) * GU_STRIDE_S,
                        w3 + static_cast<size_t>(j3) * GU_STRIDE_B, s3 + static_cast<size_t>(j3) * GU_STRIDE_S,
                        et.xe_ptrs, et.xo_ptrs, &u0, &u1, &u2, &u3
                    );
                    const float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                    const float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                    const float a2 = g_row[j2] * clamp_up_scalar(u2, lim);
                    const float a3 = g_row[j3] * clamp_up_scalar(u3, lim);
                    if (use_r_s2) {
                        my_act[idx] = a0; my_act[idx + 1] = a1; my_act[idx + 2] = a2; my_act[idx + 3] = a3;
                        local_asq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                    } else {
                        my_act[idx] = a0 * rw; my_act[idx + 1] = a1 * rw; my_act[idx + 2] = a2 * rw; my_act[idx + 3] = a3 * rw;
                    }
                }
                if (idx + 1 < local_n) {
                    const int j0 = my_ch[idx];
                    const int j1 = my_ch[idx + 1];
                    float u0, u1;
                    dot_mxfp4_2rows_m<1, GU_STRIDE_S>(
                        w3 + static_cast<size_t>(j0) * GU_STRIDE_B, s3 + static_cast<size_t>(j0) * GU_STRIDE_S,
                        w3 + static_cast<size_t>(j1) * GU_STRIDE_B, s3 + static_cast<size_t>(j1) * GU_STRIDE_S,
                        et.xe_ptrs, et.xo_ptrs, &u0, &u1
                    );
                    const float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                    const float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                    if (use_r_s2) { my_act[idx] = a0; my_act[idx + 1] = a1; local_asq += a0 * a0 + a1 * a1; }
                    else          { my_act[idx] = a0 * rw; my_act[idx + 1] = a1 * rw; }
                    idx += 2;
                }
                if (idx < local_n) {
                    const int j0 = my_ch[idx];
                    float u0;
                    dot_mxfp4_1row_m<1, GU_STRIDE_S>(
                        w3 + static_cast<size_t>(j0) * GU_STRIDE_B, s3 + static_cast<size_t>(j0) * GU_STRIDE_S,
                        et.xe_ptrs, et.xo_ptrs, &u0
                    );
                    const float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                    if (use_r_s2) { my_act[idx] = a0; local_asq += a0 * a0; }
                    else          { my_act[idx] = a0 * rw; }
                }

                et.sub_off[tid] = r_start;
                et.sub_cnt[tid] = local_n;
                if (use_r_s2) et.partial_sq[tid] = local_asq;
            }
            spin_barrier(b2_done_, nt);
            goto v19_phase3_entry;
        }

        // =====================================================================
        // V19 Module: FUSED 1-GLOBAL-BARRIER S=1 VNNI/FP32 FAST PATH (Q2 & Q3)!
        // Partitions `nt` threads directly across `U` experts (e.g. 3T/expert
        // for U=4, 6T/expert for U=2): 4-row gate + inline RMS + sub-barrier
        // + L1-hot filter + 4-row sparse up -> ONE global barrier before Phase 3!
        // =====================================================================
        if (S == 1 && (q2_mode == 1 || q2_mode == 3) && job_.all_q2_or_q3 && U > 0 && U <= nt && U <= 16) {
            const bool use_fp32_4r = (q2_mode == 3);
            bool any_k256 = false;
            for (int u = 0; u < U; ++u) {
                if (job_.experts[u].fmt == FMT_Q3_K256) { any_k256 = true; break; }
            }
            int my_u = 0, t_lo = 0, t_hi = 0;
            if (!any_k256) {
                while (my_u + 1 < U && ((my_u + 1) * nt) / U <= tid) ++my_u;
                t_lo = (my_u * nt) / U;
                t_hi = ((my_u + 1) * nt) / U;
            } else {
                // Weight full Q2/Q3 experts 9x vs 256-row periphery skeletons 1x (min 1 thread each)
                int t_cnt[16];
                for (int u = 0; u < U; ++u) t_cnt[u] = 1;
                for (int rem_t = nt - U; rem_t > 0; --rem_t) {
                    int best_u = 0;
                    float best_r = -1.0f;
                    for (int u = 0; u < U; ++u) {
                        float wu = (job_.experts[u].fmt == FMT_Q3_K256) ? 1.0f : 9.0f;
                        float r = wu / static_cast<float>(t_cnt[u]);
                        if (r > best_r) { best_r = r; best_u = u; }
                    }
                    ++t_cnt[best_u];
                }
                while (my_u + 1 < U && t_lo + t_cnt[my_u] <= tid) { t_lo += t_cnt[my_u]; ++my_u; }
                t_hi = t_lo + t_cnt[my_u];
            }
            const int sub_nt  = t_hi - t_lo;
            const int sub_tid = tid - t_lo;

            ExpertTaskV10& et = job_.experts[my_u];
            const bool is_q2   = (et.fmt == FMT_Q2_G64);
            const bool is_k256 = (et.fmt == FMT_Q3_K256);
            const int  d_int_u = is_k256 ? Q3_K256_INTER : D_INTER;
            const int  n_blk4  = d_int_u >> 2; // 64 blocks of 4 for K256 vs 576 for full
            const int  r_start = ((n_blk4 * sub_tid) / sub_nt) << 2;
            const int  r_end   = ((n_blk4 * (sub_tid + 1)) / sub_nt) << 2;
            const size_t row_b = is_q2 ? static_cast<size_t>(Q2_ROW_BYTES) : static_cast<size_t>(Q3_ROW_BYTES);
            const uint8_t* gw = et.base_ptr + (is_q2 ? Q2_OFF_GATE : (is_k256 ? Q3_K256_OFF_GATE : Q3_OFF_GATE));
            const float*   xf = et.x_ptrs[0];
            const int16_t* xq = et.xq_ptrs[0];
            const float*   xsc = et.xsc_ptrs[0];
            const float*   xg = et.xg_ptrs[0];
            float* g_row = et.g_base;

            // Phase 1 (fused gate + inline local_gsq)
            float local_gsq = 0.0f;
            for (int r = r_start; r < r_end; r += 4) {
                if (r + 4 < r_end) {
                    const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 4) * row_b);
                    const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 5) * row_b);
                    const char* pf2 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 6) * row_b);
                    const char* pf3 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 7) * row_b);
                    _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf2, _MM_HINT_T0); _mm_prefetch(pf2 + 64, _MM_HINT_T0); _mm_prefetch(pf2 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf3, _MM_HINT_T0); _mm_prefetch(pf3 + 64, _MM_HINT_T0); _mm_prefetch(pf3 + 128, _MM_HINT_T0);
                }
                const uint8_t* gr0 = gw + static_cast<size_t>(r)     * row_b;
                const uint8_t* gr1 = gw + static_cast<size_t>(r + 1) * row_b;
                const uint8_t* gr2 = gw + static_cast<size_t>(r + 2) * row_b;
                const uint8_t* gr3 = gw + static_cast<size_t>(r + 3) * row_b;
                float gv0, gv1, gv2, gv3;
                if (is_q2) {
                    if (use_fp32_4r) dot_q2_fp32_4rows_s1(gr0, gr1, gr2, gr3, xf, xg, gv0, gv1, gv2, gv3);
                    else             dot_q2_vnni_4rows_s1(gr0, gr1, gr2, gr3, xq, xsc, xg, gv0, gv1, gv2, gv3);
                } else {
                    if (use_fp32_4r) dot_q3_fp32_4rows_s1(gr0, gr1, gr2, gr3, xf, xg, gv0, gv1, gv2, gv3);
                    else             dot_q3_int16_4rows_s1(gr0, gr1, gr2, gr3, xq, xsc, xg, gv0, gv1, gv2, gv3);
                }
                gv0 = silu_clamped_scalar(gv0, lim);
                gv1 = silu_clamped_scalar(gv1, lim);
                gv2 = silu_clamped_scalar(gv2, lim);
                gv3 = silu_clamped_scalar(gv3, lim);
                g_row[r]     = gv0;
                g_row[r + 1] = gv1;
                g_row[r + 2] = gv2;
                g_row[r + 3] = gv3;
                local_gsq += gv0 * gv0 + gv1 * gv1 + gv2 * gv2 + gv3 * gv3;
            }
            et.gate_sq_sub[sub_tid] = local_gsq;
            if (sub_nt > 1) {
                spin_barrier(sub_bar_[my_u], sub_nt);
            }

            // Phase 1.5 (L1-hot inline Stage-1 active channel filter!)
            uint16_t* my_ch = et.ch_s1 + r_start;
            int local_n = 0;
            if (br1 <= 0.0f) {
                for (int r = r_start; r < r_end; ++r) my_ch[local_n++] = static_cast<uint16_t>(r);
            } else {
                float tot_gsq = 0.0f;
                for (int s = 0; s < sub_nt; ++s) tot_gsq += et.gate_sq_sub[s];
                const float inv_du = is_k256 ? (1.0f / static_cast<float>(Q3_K256_INTER)) : INV_D_INTER;
                const float thr1 = br1 * sqrtf(tot_gsq * inv_du);
                for (int r = r_start; r < r_end; ++r) {
                    if (fabsf(g_row[r]) >= thr1) my_ch[local_n++] = static_cast<uint16_t>(r);
                }
            }

            // Phase 2 (4-row sparse `up` + inline `partial_sq`!)
            const uint8_t* uw = et.base_ptr + (is_q2 ? Q2_OFF_UP : (is_k256 ? Q3_K256_OFF_UP : Q3_OFF_UP));
            uint8_t* ema_row = (
                (!is_q2) && (!is_k256)
                && g_act_ema != nullptr
                && g_act_ema_active.load(std::memory_order_relaxed) != 0
                && job_.layer_idx >= 0 && job_.layer_idx < MAX_LAYERS_V10
                && et.eid >= 0 && et.eid < MAX_EXPERTS_L
            ) ? (g_act_ema + (static_cast<size_t>(job_.layer_idx) * MAX_EXPERTS_L + static_cast<size_t>(et.eid)) * D_INTER) : nullptr;
            auto _upd_ema = [&](int j, float a) {
                int q = static_cast<int>(fabsf(a) * 96.0f + 0.5f);
                if (q > 255) q = 255;
                uint8_t o = ema_row[j];
                ema_row[j] = (o == 0) ? static_cast<uint8_t>(q) : static_cast<uint8_t>((static_cast<int>(o) * 3 + q + 2) >> 2);
            };
            float* my_act = et.act_base + r_start;
            const float rw = use_r_s2 ? 1.0f : et.tok_weights[0];
            float local_asq = 0.0f;
            int idx = 0;
            for (; idx + 3 < local_n; idx += 4) {
                const int j0 = my_ch[idx];
                const int j1 = my_ch[idx + 1];
                const int j2 = my_ch[idx + 2];
                const int j3 = my_ch[idx + 3];
                if (idx + 7 < local_n) {
                    const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(my_ch[idx + 4]) * row_b);
                    const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(my_ch[idx + 5]) * row_b);
                    const char* pf2 = reinterpret_cast<const char*>(uw + static_cast<size_t>(my_ch[idx + 6]) * row_b);
                    const char* pf3 = reinterpret_cast<const char*>(uw + static_cast<size_t>(my_ch[idx + 7]) * row_b);
                    _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf2, _MM_HINT_T0); _mm_prefetch(pf2 + 64, _MM_HINT_T0); _mm_prefetch(pf2 + 128, _MM_HINT_T0);
                    _mm_prefetch(pf3, _MM_HINT_T0); _mm_prefetch(pf3 + 64, _MM_HINT_T0); _mm_prefetch(pf3 + 128, _MM_HINT_T0);
                }
                const uint8_t* ur0 = uw + static_cast<size_t>(j0) * row_b;
                const uint8_t* ur1 = uw + static_cast<size_t>(j1) * row_b;
                const uint8_t* ur2 = uw + static_cast<size_t>(j2) * row_b;
                const uint8_t* ur3 = uw + static_cast<size_t>(j3) * row_b;
                float u0, u1, u2, u3;
                if (is_q2) {
                    if (use_fp32_4r) dot_q2_fp32_4rows_s1(ur0, ur1, ur2, ur3, xf, xg, u0, u1, u2, u3);
                    else             dot_q2_vnni_4rows_s1(ur0, ur1, ur2, ur3, xq, xsc, xg, u0, u1, u2, u3);
                } else {
                    if (use_fp32_4r) dot_q3_fp32_4rows_s1(ur0, ur1, ur2, ur3, xf, xg, u0, u1, u2, u3);
                    else             dot_q3_int16_4rows_s1(ur0, ur1, ur2, ur3, xq, xsc, xg, u0, u1, u2, u3);
                }
                float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                float a2 = g_row[j2] * clamp_up_scalar(u2, lim);
                float a3 = g_row[j3] * clamp_up_scalar(u3, lim);
                if (ema_row != nullptr) {
                    _upd_ema(j0, a0); _upd_ema(j1, a1); _upd_ema(j2, a2); _upd_ema(j3, a3);
                }
                if (use_r_s2) {
                    my_act[idx] = a0; my_act[idx + 1] = a1; my_act[idx + 2] = a2; my_act[idx + 3] = a3;
                    local_asq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                } else {
                    my_act[idx] = a0 * rw; my_act[idx + 1] = a1 * rw; my_act[idx + 2] = a2 * rw; my_act[idx + 3] = a3 * rw;
                }
            }
            if (idx + 1 < local_n) {
                const int j0 = my_ch[idx];
                const int j1 = my_ch[idx + 1];
                const uint8_t* ur0 = uw + static_cast<size_t>(j0) * row_b;
                const uint8_t* ur1 = uw + static_cast<size_t>(j1) * row_b;
                float u0, u1;
                if (is_q2) {
                    if (use_fp32_4r) dot_q2_2rows_m<1>(ur0, ur1, et.x_ptrs, et.xg_ptrs, &u0, &u1);
                    else             dot_q2_vnni_2rows_s1(ur0, ur1, xq, xsc, xg, u0, u1);
                } else {
                    if (use_fp32_4r) dot_q3_2rows_m<1>(ur0, ur1, et.x_ptrs, et.xg_ptrs, &u0, &u1);
                    else             dot_q3_int16_2rows_batch_any(ur0, ur1, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, 1, &u0, &u1);
                }
                float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                if (use_r_s2) { my_act[idx] = a0; my_act[idx + 1] = a1; local_asq += a0 * a0 + a1 * a1; }
                else          { my_act[idx] = a0 * rw; my_act[idx + 1] = a1 * rw; }
                idx += 2;
            }
            if (idx < local_n) {
                const int j0 = my_ch[idx];
                const uint8_t* ur0 = uw + static_cast<size_t>(j0) * row_b;
                float u0;
                if (is_q2) {
                    if (use_fp32_4r) dot_q2_1row_m<1>(ur0, et.x_ptrs, et.xg_ptrs, &u0);
                    else             dot_q2_vnni_1row_s1(ur0, xq, xsc, xg, u0);
                } else {
                    if (use_fp32_4r) dot_q3_1row_m<1>(ur0, et.x_ptrs, et.xg_ptrs, &u0);
                    else             dot_q3_int16_1row_batch_any(ur0, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, 1, &u0);
                }
                float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                if (use_r_s2) { my_act[idx] = a0; local_asq += a0 * a0; }
                else          { my_act[idx] = a0 * rw; }
            }

            et.sub_off[sub_tid] = r_start;
            et.sub_cnt[sub_tid] = local_n;
            if (use_r_s2) et.partial_sq[tid] = local_asq;
            if (sub_tid == 0) et.sub_nt_used = sub_nt;

            // ONLY ONE GLOBAL BARRIER before Phase 3!
            spin_barrier(b2_done_, nt);
            goto v19_phase3_entry;
        }

        // =====================================================================
        // STANDARD PHASE 1: GATE PROJECTION (FP32 fallback OR S>1 VNNI Batch!)
        // =====================================================================
        {
        const int rt_units = U * P1_UNITS_PER_EXP; // 72 units of 32 rows per expert (2304 rows)
        const int p1_start = (S == 1) ? ((rt_units * tid) / nt) : tid;
        const int p1_end   = (S == 1) ? ((rt_units * (tid + 1)) / nt) : rt_units;
        const int p1_step  = (S == 1) ? 1 : nt;

        float v0[MAX_BATCH_S], v1[MAX_BATCH_S];
        for (int uidx = p1_start; uidx < p1_end; uidx += p1_step) {
            const int u = uidx / P1_UNITS_PER_EXP;
            const int g = uidx % P1_UNITS_PER_EXP;
            const int r_base = g << 5;
            const ExpertTaskV10& et = job_.experts[u];
            const int m = et.m_toks;
            if (et.fmt == FMT_Q2_G64) {
                const uint8_t* gw = et.base_ptr + Q2_OFF_GATE;
                for (int dr = 0; dr < 32; dr += 2) {
                    const int r = r_base + dr;
                    if (dr + 2 < 32) {
                        const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 2) * Q2_ROW_BYTES);
                        const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 3) * Q2_ROW_BYTES);
                        _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                        _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                    }
                    if (q2_mode == 1) {
                        dot_q2_vnni_2rows_batch_any(
                            gw + static_cast<size_t>(r) * Q2_ROW_BYTES,
                            gw + static_cast<size_t>(r + 1) * Q2_ROW_BYTES,
                            et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0, v1
                        );
                    } else if (q2_mode == 2 && m > 5) {
                        dot_q2_fp32_2rows_batch_v19(
                            gw + static_cast<size_t>(r) * Q2_ROW_BYTES,
                            gw + static_cast<size_t>(r + 1) * Q2_ROW_BYTES,
                            et.x_ptrs, et.xg_ptrs, m, v0, v1
                        );
                    } else {
                        dot_q2_2rows_any(
                            gw + static_cast<size_t>(r) * Q2_ROW_BYTES,
                            gw + static_cast<size_t>(r + 1) * Q2_ROW_BYTES,
                            et.x_ptrs, et.xg_ptrs, m, v0, v1
                        );
                    }
                    for (int k = 0; k < m; ++k) {
                        float* dst = et.g_base + static_cast<size_t>(k) * D_INTER;
                        dst[r]     = silu_clamped_scalar(v0[k], lim);
                        dst[r + 1] = silu_clamped_scalar(v1[k], lim);
                    }
                }
            } else if (et.fmt == FMT_Q2_G128) {
                const uint8_t* gw = et.base_ptr + Q2_128_OFF_GATE;
                for (int dr = 0; dr < 32; dr += 2) {
                    const int r = r_base + dr;
                    if (dr + 2 < 32) {
                        const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 2) * Q2_128_ROW_BYTES);
                        const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 3) * Q2_128_ROW_BYTES);
                        _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                        _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                    }
                    dot_q2_128_2rows_any(
                        gw + static_cast<size_t>(r) * Q2_128_ROW_BYTES,
                        gw + static_cast<size_t>(r + 1) * Q2_128_ROW_BYTES,
                        et.x_ptrs, et.xg_ptrs, m, v0, v1
                    );
                    for (int k = 0; k < m; ++k) {
                        float* dst = et.g_base + static_cast<size_t>(k) * D_INTER;
                        dst[r]     = silu_clamped_scalar(v0[k], lim);
                        dst[r + 1] = silu_clamped_scalar(v1[k], lim);
                    }
                }
            } else if (et.fmt == FMT_Q3_G64) {
                const uint8_t* gw = et.base_ptr + Q3_OFF_GATE;
                for (int dr = 0; dr < 32; dr += 2) {
                    const int r = r_base + dr;
                    if (dr + 2 < 32) {
                        const char* pf0 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 2) * Q3_ROW_BYTES);
                        const char* pf1 = reinterpret_cast<const char*>(gw + static_cast<size_t>(r + 3) * Q3_ROW_BYTES);
                        _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                        _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                    }
                    if (q2_mode == 1) {
                        dot_q3_int16_2rows_batch_any(
                            gw + static_cast<size_t>(r) * Q3_ROW_BYTES,
                            gw + static_cast<size_t>(r + 1) * Q3_ROW_BYTES,
                            et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0, v1
                        );
                    } else {
                        dot_q3_2rows_any(
                            gw + static_cast<size_t>(r) * Q3_ROW_BYTES,
                            gw + static_cast<size_t>(r + 1) * Q3_ROW_BYTES,
                            et.x_ptrs, et.xg_ptrs, m, v0, v1
                        );
                    }
                    for (int k = 0; k < m; ++k) {
                        float* dst = et.g_base + static_cast<size_t>(k) * D_INTER;
                        dst[r]     = silu_clamped_scalar(v0[k], lim);
                        dst[r + 1] = silu_clamped_scalar(v1[k], lim);
                    }
                }
            } else {
                const uint8_t* gw = et.base_ptr + OFF_GU_W;
                const uint8_t* gs = et.base_ptr + OFF_GU_S;
                for (int dr = 0; dr < 32; dr += 2) {
                    const int r = r_base + dr;
                    dot_mxfp4_2rows_any(
                        gw + static_cast<size_t>(r) * GU_STRIDE_B, gs + static_cast<size_t>(r) * GU_STRIDE_S,
                        gw + static_cast<size_t>(r + 1) * GU_STRIDE_B, gs + static_cast<size_t>(r + 1) * GU_STRIDE_S,
                        et.xe_ptrs, et.xo_ptrs, m, v0, v1
                    );
                    for (int k = 0; k < m; ++k) {
                        float* dst = et.g_base + static_cast<size_t>(k) * D_INTER;
                        dst[r]     = silu_clamped_scalar(v0[k], lim);
                        dst[r + 1] = silu_clamped_scalar(v1[k], lim);
                    }
                }
            }
        }

        spin_barrier(b1_done_, nt);

        // =====================================================================
        // PHASE 1.5: PER-TOKEN STAGE-1 ACTIVE CHANNEL MASK (256-bit!)
        // =====================================================================
        for (int u = tid; u < U; u += nt) {
            ExpertTaskV10& et = job_.experts[u];
            const int m = et.m_toks;
            if (br1 <= 0.0f) {
                uint64_t all_w[MASK_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
                for (int k = 0; k < m; ++k) all_w[k >> 6] |= (1ULL << (k & 63));
                et.n_act_s1 = D_INTER;
                for (int j = 0; j < D_INTER; ++j) {
                    et.ch_s1[j] = static_cast<uint16_t>(j);
                    uint64_t* dst_m = et.mask_s1 + static_cast<size_t>(j) * MASK_WORDS;
                    dst_m[0] = all_w[0]; dst_m[1] = all_w[1]; dst_m[2] = all_w[2]; dst_m[3] = all_w[3];
                }
            } else {
                float thr[MAX_BATCH_S];
                for (int k = 0; k < m; ++k) {
                    thr[k] = br1 * vec_rms_inter(et.g_base + static_cast<size_t>(k) * D_INTER);
                }
                int n_act = 0;
                for (int j = 0; j < D_INTER; ++j) {
                    uint64_t bm[MASK_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
                    for (int k = 0; k < m; ++k) {
                        if (fabsf(et.g_base[static_cast<size_t>(k) * D_INTER + j]) >= thr[k]) {
                            bm[k >> 6] |= (1ULL << (k & 63));
                        }
                    }
                    if ((bm[0] | bm[1] | bm[2] | bm[3]) != 0ULL) {
                        et.ch_s1[n_act] = static_cast<uint16_t>(j);
                        uint64_t* dst_m = et.mask_s1 + static_cast<size_t>(n_act) * MASK_WORDS;
                        dst_m[0] = bm[0]; dst_m[1] = bm[1]; dst_m[2] = bm[2]; dst_m[3] = bm[3];
                        ++n_act;
                    }
                }
                et.n_act_s1 = n_act;
            }
        }

        spin_barrier(b15_done_, nt);

        // =====================================================================
        // PHASE 2: SPARSE `up` PROJECTION (+ ZERO-BARRIER S=1 `partial_sq`!)
        // =====================================================================
        if (S == 1) {
            int chunk_off[MAX_EXPERTS_L + 2];
            chunk_off[0] = 0;
            for (int u = 0; u < U; ++u) {
                chunk_off[u + 1] = chunk_off[u] + ((job_.experts[u].n_act_s1 + 7) >> 3);
            }
            const int tot_p2 = chunk_off[U];
            const int c_start = (tot_p2 * tid) / nt;
            const int c_end   = (tot_p2 * (tid + 1)) / nt;

            for (int u = 0; u < U; ++u) {
                const int i_c0 = chunk_off[u];
                const int i_c1 = chunk_off[u + 1];
                if (i_c1 <= c_start || i_c0 >= c_end) continue;
                const int lc0 = std::max(c_start, i_c0) - i_c0;
                const int lc1 = std::min(c_end,   i_c1) - i_c0;

                ExpertTaskV10& et = job_.experts[u];
                const int n_act = et.n_act_s1;
                const int idx0 = lc0 << 3;
                const int idx1 = std::min(n_act, lc1 << 3);
                const float* g_row = et.g_base;
                float* a_row = et.act_base;
                const float rw = use_r_s2 ? 1.0f : et.tok_weights[0];
                float local_sq = 0.0f;

                if (et.fmt == FMT_Q2_G64) {
                    const uint8_t* uw = et.base_ptr + Q2_OFF_UP;
                    int idx = idx0;
                    for (; idx + 1 < idx1; idx += 2) {
                        const int j0 = et.ch_s1[idx];
                        const int j1 = et.ch_s1[idx + 1];
                        if (idx + 3 < idx1) {
                            const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 2]) * Q2_ROW_BYTES);
                            const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 3]) * Q2_ROW_BYTES);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                        }
                        float u0, u1;
                        if (q2_mode == 1) {
                            dot_q2_vnni_2rows_s1(
                                uw + static_cast<size_t>(j0) * Q2_ROW_BYTES,
                                uw + static_cast<size_t>(j1) * Q2_ROW_BYTES,
                                et.xq_ptrs[0], et.xsc_ptrs[0], et.xg_ptrs[0], u0, u1
                            );
                        } else {
                            dot_q2_2rows_m<1>(
                                uw + static_cast<size_t>(j0) * Q2_ROW_BYTES,
                                uw + static_cast<size_t>(j1) * Q2_ROW_BYTES,
                                et.x_ptrs, et.xg_ptrs, &u0, &u1
                            );
                        }
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                        if (use_r_s2) { a_row[idx] = a0; a_row[idx + 1] = a1; local_sq += a0 * a0 + a1 * a1; }
                        else          { a_row[idx] = a0 * rw; a_row[idx + 1] = a1 * rw; }
                    }
                    if (idx < idx1) {
                        const int j0 = et.ch_s1[idx];
                        float u0;
                        if (q2_mode == 1) {
                            dot_q2_vnni_1row_s1(uw + static_cast<size_t>(j0) * Q2_ROW_BYTES, et.xq_ptrs[0], et.xsc_ptrs[0], et.xg_ptrs[0], u0);
                        } else {
                            dot_q2_1row_m<1>(uw + static_cast<size_t>(j0) * Q2_ROW_BYTES, et.x_ptrs, et.xg_ptrs, &u0);
                        }
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        if (use_r_s2) { a_row[idx] = a0; local_sq += a0 * a0; }
                        else          { a_row[idx] = a0 * rw; }
                    }
                } else if (et.fmt == FMT_Q2_G128) {
                    const uint8_t* uw = et.base_ptr + Q2_128_OFF_UP;
                    int idx = idx0;
                    for (; idx + 1 < idx1; idx += 2) {
                        const int j0 = et.ch_s1[idx];
                        const int j1 = et.ch_s1[idx + 1];
                        if (idx + 3 < idx1) {
                            const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 2]) * Q2_128_ROW_BYTES);
                            const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 3]) * Q2_128_ROW_BYTES);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                        }
                        float u0, u1;
                        dot_q2_128_2rows_m<1>(
                            uw + static_cast<size_t>(j0) * Q2_128_ROW_BYTES,
                            uw + static_cast<size_t>(j1) * Q2_128_ROW_BYTES,
                            et.x_ptrs, et.xg_ptrs, &u0, &u1
                        );
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                        if (use_r_s2) { a_row[idx] = a0; a_row[idx + 1] = a1; local_sq += a0 * a0 + a1 * a1; }
                        else          { a_row[idx] = a0 * rw; a_row[idx + 1] = a1 * rw; }
                    }
                    if (idx < idx1) {
                        const int j0 = et.ch_s1[idx];
                        float u0;
                        dot_q2_128_1row_m<1>(uw + static_cast<size_t>(j0) * Q2_128_ROW_BYTES, et.x_ptrs, et.xg_ptrs, &u0);
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        if (use_r_s2) { a_row[idx] = a0; local_sq += a0 * a0; }
                        else          { a_row[idx] = a0 * rw; }
                    }
                } else if (et.fmt == FMT_Q3_G64) {
                    const uint8_t* uw = et.base_ptr + Q3_OFF_UP;
                    int idx = idx0;
                    for (; idx + 1 < idx1; idx += 2) {
                        const int j0 = et.ch_s1[idx];
                        const int j1 = et.ch_s1[idx + 1];
                        if (idx + 3 < idx1) {
                            const char* pf0 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 2]) * Q3_ROW_BYTES);
                            const char* pf1 = reinterpret_cast<const char*>(uw + static_cast<size_t>(et.ch_s1[idx + 3]) * Q3_ROW_BYTES);
                            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0); _mm_prefetch(pf0 + 128, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0); _mm_prefetch(pf1 + 128, _MM_HINT_T0);
                        }
                        float u0, u1;
                        if (q2_mode == 1) {
                            dot_q3_int16_2rows_batch_any(
                                uw + static_cast<size_t>(j0) * Q3_ROW_BYTES,
                                uw + static_cast<size_t>(j1) * Q3_ROW_BYTES,
                                et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, 1, &u0, &u1
                            );
                        } else {
                            dot_q3_2rows_m<1>(
                                uw + static_cast<size_t>(j0) * Q3_ROW_BYTES,
                                uw + static_cast<size_t>(j1) * Q3_ROW_BYTES,
                                et.x_ptrs, et.xg_ptrs, &u0, &u1
                            );
                        }
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                        if (use_r_s2) { a_row[idx] = a0; a_row[idx + 1] = a1; local_sq += a0 * a0 + a1 * a1; }
                        else          { a_row[idx] = a0 * rw; a_row[idx + 1] = a1 * rw; }
                    }
                    if (idx < idx1) {
                        const int j0 = et.ch_s1[idx];
                        float u0;
                        if (q2_mode == 1) {
                            dot_q3_int16_1row_batch_any(uw + static_cast<size_t>(j0) * Q3_ROW_BYTES, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, 1, &u0);
                        } else {
                            dot_q3_1row_m<1>(uw + static_cast<size_t>(j0) * Q3_ROW_BYTES, et.x_ptrs, et.xg_ptrs, &u0);
                        }
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        if (use_r_s2) { a_row[idx] = a0; local_sq += a0 * a0; }
                        else          { a_row[idx] = a0 * rw; }
                    }
                } else {
                    const uint8_t* uw = et.base_ptr + OFF_GU_W + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
                    const uint8_t* us = et.base_ptr + OFF_GU_S + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
                    int idx = idx0;
                    for (; idx + 1 < idx1; idx += 2) {
                        const int j0 = et.ch_s1[idx];
                        const int j1 = et.ch_s1[idx + 1];
                        float u0, u1;
                        dot_mxfp4_2rows_m<1>(
                            uw + static_cast<size_t>(j0) * GU_STRIDE_B, us + static_cast<size_t>(j0) * GU_STRIDE_S,
                            uw + static_cast<size_t>(j1) * GU_STRIDE_B, us + static_cast<size_t>(j1) * GU_STRIDE_S,
                            et.xe_ptrs, et.xo_ptrs, &u0, &u1
                        );
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        float a1 = g_row[j1] * clamp_up_scalar(u1, lim);
                        if (use_r_s2) { a_row[idx] = a0; a_row[idx + 1] = a1; local_sq += a0 * a0 + a1 * a1; }
                        else          { a_row[idx] = a0 * rw; a_row[idx + 1] = a1 * rw; }
                    }
                    if (idx < idx1) {
                        const int j0 = et.ch_s1[idx];
                        float u0;
                        dot_mxfp4_1row_m<1>(
                            uw + static_cast<size_t>(j0) * GU_STRIDE_B, us + static_cast<size_t>(j0) * GU_STRIDE_S,
                            et.xe_ptrs, et.xo_ptrs, &u0
                        );
                        float a0 = g_row[j0] * clamp_up_scalar(u0, lim);
                        if (use_r_s2) { a_row[idx] = a0; local_sq += a0 * a0; }
                        else          { a_row[idx] = a0 * rw; }
                    }
                }
                if (use_r_s2) et.partial_sq[tid] = local_sq;
            }
        } else {
            // S > 1 (Prefill: Batch-Matrix VNNI + 256-bit mask!)
            for (int u = 0; u < U; ++u) {
                const ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                const int n_act = et.n_act_s1;
                if (n_act <= 0) continue;
                const int n_ch = (n_act + 15) >> 4;
                for (int c = tid; c < n_ch; c += nt) {
                    const int idx0 = c << 4;
                    const int idx1 = std::min(n_act, idx0 + 16);
                    int idx = idx0;
                    for (; idx + 1 < idx1; idx += 2) {
                        const int j0 = et.ch_s1[idx];
                        const int j1 = et.ch_s1[idx + 1];
                        if (et.fmt == FMT_Q2_G64) {
                            const uint8_t* uw = et.base_ptr + Q2_OFF_UP;
                            if (q2_mode == 1) {
                                dot_q2_vnni_2rows_batch_any(uw + static_cast<size_t>(j0) * Q2_ROW_BYTES, uw + static_cast<size_t>(j1) * Q2_ROW_BYTES, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0, v1);
                            } else if (q2_mode == 2 && m > 5) {
                                dot_q2_fp32_2rows_batch_v19(uw + static_cast<size_t>(j0) * Q2_ROW_BYTES, uw + static_cast<size_t>(j1) * Q2_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0, v1);
                            } else {
                                dot_q2_2rows_any(uw + static_cast<size_t>(j0) * Q2_ROW_BYTES, uw + static_cast<size_t>(j1) * Q2_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0, v1);
                            }
                        } else if (et.fmt == FMT_Q2_G128) {
                            const uint8_t* uw = et.base_ptr + Q2_128_OFF_UP;
                            dot_q2_128_2rows_any(uw + static_cast<size_t>(j0) * Q2_128_ROW_BYTES, uw + static_cast<size_t>(j1) * Q2_128_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0, v1);
                        } else if (et.fmt == FMT_Q3_G64) {
                            const uint8_t* uw = et.base_ptr + Q3_OFF_UP;
                            if (q2_mode == 1) {
                                dot_q3_int16_2rows_batch_any(uw + static_cast<size_t>(j0) * Q3_ROW_BYTES, uw + static_cast<size_t>(j1) * Q3_ROW_BYTES, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0, v1);
                            } else {
                                dot_q3_2rows_any(uw + static_cast<size_t>(j0) * Q3_ROW_BYTES, uw + static_cast<size_t>(j1) * Q3_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0, v1);
                            }
                        } else {
                            const uint8_t* uw = et.base_ptr + OFF_GU_W + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
                            const uint8_t* us = et.base_ptr + OFF_GU_S + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
                            dot_mxfp4_2rows_any(uw + static_cast<size_t>(j0) * GU_STRIDE_B, us + static_cast<size_t>(j0) * GU_STRIDE_S,
                                                uw + static_cast<size_t>(j1) * GU_STRIDE_B, us + static_cast<size_t>(j1) * GU_STRIDE_S, et.xe_ptrs, et.xo_ptrs, m, v0, v1);
                        }
                        if (br1 <= 0.0f) {
                            for (int k = 0; k < m; ++k) {
                                const float* g_row = et.g_base + static_cast<size_t>(k) * D_INTER;
                                float* a_row = et.act_base + static_cast<size_t>(k) * D_INTER;
                                const float rw = use_r_s2 ? 1.0f : et.tok_weights[k];
                                a_row[idx]     = g_row[j0] * clamp_up_scalar(v0[k], lim) * rw;
                                a_row[idx + 1] = g_row[j1] * clamp_up_scalar(v1[k], lim) * rw;
                            }
                        } else {
                            const uint64_t* mk0 = et.mask_s1 + static_cast<size_t>(idx) * MASK_WORDS;
                            const uint64_t* mk1 = et.mask_s1 + static_cast<size_t>(idx + 1) * MASK_WORDS;
                            for (int k = 0; k < m; ++k) {
                                const float* g_row = et.g_base + static_cast<size_t>(k) * D_INTER;
                                float* a_row = et.act_base + static_cast<size_t>(k) * D_INTER;
                                const float rw = use_r_s2 ? 1.0f : et.tok_weights[k];
                                const int kw = k >> 6;
                                const uint64_t kb = 1ULL << (k & 63);
                                a_row[idx]     = (mk0[kw] & kb) ? (g_row[j0] * clamp_up_scalar(v0[k], lim) * rw) : 0.0f;
                                a_row[idx + 1] = (mk1[kw] & kb) ? (g_row[j1] * clamp_up_scalar(v1[k], lim) * rw) : 0.0f;
                            }
                        }
                    }
                    if (idx < idx1) {
                        const int j0 = et.ch_s1[idx];
                        if (et.fmt == FMT_Q2_G64) {
                            if (q2_mode == 1) {
                                dot_q2_vnni_1row_batch_any(et.base_ptr + Q2_OFF_UP + static_cast<size_t>(j0) * Q2_ROW_BYTES, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0);
                            } else if (q2_mode == 2 && m > 5) {
                                dot_q2_fp32_1row_batch_v19(et.base_ptr + Q2_OFF_UP + static_cast<size_t>(j0) * Q2_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0);
                            } else {
                                dot_q2_1row_any(et.base_ptr + Q2_OFF_UP + static_cast<size_t>(j0) * Q2_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0);
                            }
                        } else if (et.fmt == FMT_Q2_G128) {
                            dot_q2_128_1row_any(et.base_ptr + Q2_128_OFF_UP + static_cast<size_t>(j0) * Q2_128_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0);
                        } else if (et.fmt == FMT_Q3_G64) {
                            if (q2_mode == 1) {
                                dot_q3_int16_1row_batch_any(et.base_ptr + Q3_OFF_UP + static_cast<size_t>(j0) * Q3_ROW_BYTES, et.xq_ptrs, et.xsc_ptrs, et.xg_ptrs, m, v0);
                            } else {
                                dot_q3_1row_any(et.base_ptr + Q3_OFF_UP + static_cast<size_t>(j0) * Q3_ROW_BYTES, et.x_ptrs, et.xg_ptrs, m, v0);
                            }
                        } else {
                            const uint8_t* uw = et.base_ptr + OFF_GU_W + static_cast<size_t>(D_INTER) * GU_STRIDE_B;
                            const uint8_t* us = et.base_ptr + OFF_GU_S + static_cast<size_t>(D_INTER) * GU_STRIDE_S;
                            dot_mxfp4_1row_any(uw + static_cast<size_t>(j0) * GU_STRIDE_B, us + static_cast<size_t>(j0) * GU_STRIDE_S, et.xe_ptrs, et.xo_ptrs, m, v0);
                        }
                        if (br1 <= 0.0f) {
                            for (int k = 0; k < m; ++k) {
                                const float* g_row = et.g_base + static_cast<size_t>(k) * D_INTER;
                                float* a_row = et.act_base + static_cast<size_t>(k) * D_INTER;
                                const float rw = use_r_s2 ? 1.0f : et.tok_weights[k];
                                a_row[idx] = g_row[j0] * clamp_up_scalar(v0[k], lim) * rw;
                            }
                        } else {
                            const uint64_t* mk0 = et.mask_s1 + static_cast<size_t>(idx) * MASK_WORDS;
                            for (int k = 0; k < m; ++k) {
                                const float* g_row = et.g_base + static_cast<size_t>(k) * D_INTER;
                                float* a_row = et.act_base + static_cast<size_t>(k) * D_INTER;
                                const float rw = use_r_s2 ? 1.0f : et.tok_weights[k];
                                a_row[idx] = ((mk0[k >> 6] >> (k & 63)) & 1ULL) ? (g_row[j0] * clamp_up_scalar(v0[k], lim) * rw) : 0.0f;
                            }
                        }
                    }
                }
            }
        }

        spin_barrier(b2_done_, nt);

        // Phase 2.5 (only if S > 1 && use_r_s2; skipped for S==1!)
        if (S > 1 && use_r_s2) {
            for (int u = tid; u < U; u += nt) {
                ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                const int n1 = et.n_act_s1;
                float thr[MAX_BATCH_S];
                for (int k = 0; k < m; ++k) {
                    const float* a_row = et.act_base + static_cast<size_t>(k) * D_INTER;
                    float s2 = 0.0f;
                    for (int idx = 0; idx < n1; ++idx) s2 += a_row[idx] * a_row[idx];
                    thr[k] = br2 * sqrtf(s2 * INV_D_INTER);
                }
                int n2 = 0;
                for (int idx = 0; idx < n1; ++idx) {
                    const uint64_t* mk1 = et.mask_s1 + static_cast<size_t>(idx) * MASK_WORDS;
                    uint64_t bm2[MASK_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
                    for (int k = 0; k < m; ++k) {
                        if ((mk1[k >> 6] >> (k & 63)) & 1ULL) {
                            float val = et.act_base[static_cast<size_t>(k) * D_INTER + idx];
                            if (fabsf(val) >= thr[k]) {
                                bm2[k >> 6] |= (1ULL << (k & 63));
                                et.act_base[static_cast<size_t>(k) * D_INTER + idx] = val * et.tok_weights[k];
                            }
                        }
                    }
                    if ((bm2[0] | bm2[1] | bm2[2] | bm2[3]) != 0ULL) {
                        et.ch_s2[n2] = et.ch_s1[idx];
                        et.src_s2[n2] = static_cast<uint16_t>(idx);
                        uint64_t* dst_m = et.mask_s2 + static_cast<size_t>(n2) * MASK_WORDS;
                        dst_m[0] = bm2[0]; dst_m[1] = bm2[1]; dst_m[2] = bm2[2]; dst_m[3] = bm2[3];
                        ++n2;
                    }
                }
                et.n_act_s2 = n2;
            }
            spin_barrier(b25_done_, nt);
        }
        } // end standard Phase 1..2.5 scope

        v19_phase3_entry:
        // =====================================================================
        // PHASE 3: LOCK-FREE 64-COL-GROUP SLICED `down_T` SAXPY
        // (Zero-barrier Stage-2 + Hoisted `bias_g` + 3-CL Prefetch!)
        // =====================================================================
        const int g_start   = (N_GRP64 * tid) / nt;
        const int g_end     = (N_GRP64 * (tid + 1)) / nt;
        const int n_grps    = g_end - g_start;
        const int col_start = g_start << 6;
        const int n_cols    = n_grps << 6;

        alignas(64) float stack_acc[8 * 640];
        std::vector<float> heap_acc;
        float* acc_ptr = nullptr;
        const size_t acc_n = static_cast<size_t>(S) * n_cols;
        if (S <= 8 && n_cols <= 640) {
            acc_ptr = stack_acc;
            memset(acc_ptr, 0, acc_n * sizeof(float));
        } else {
            // Over-allocate by 16 floats to guarantee 64-byte alignment for aligned AVX-512/AVX2 stores!
            heap_acc.assign(acc_n + 16, 0.0f);
            uintptr_t raw = reinterpret_cast<uintptr_t>(heap_acc.data());
            acc_ptr = reinterpret_cast<float*>((raw + 63ULL) & ~63ULL);
        }

        if (S == 1) {
#if defined(USE_AVX512)
            {
                // 100% Register-Resident Tiled AVX-512 S=1 Fast Path:
                // Tiles ANY `n_grps` (1..80, including n_grps=7 at nt=12) in chunks of <= 6 groups (<= 24 ZMMs)!
                float bias_g[N_GRP64];
                memset(bias_g, 0, static_cast<size_t>(n_grps) * sizeof(float));
                const __m512i v3 = _mm512_set1_epi32(3);
                const __m512i v4 = _mm512_set1_epi32(4);
                const __m512  fp4_lut = _mm512_load_ps(g_fp4_lut16);
                const __m512i mask0f  = _mm512_set1_epi32(0x0F);

                uint16_t loc_ch[D_INTER];
                float    loc_a[D_INTER];

                for (int u = 0; u < U; ++u) {
                    const ExpertTaskV10& et = job_.experts[u];
                    const uint16_t* ch1 = et.ch_s1;
                    const float* ab = et.act_base;
                    int n2 = 0;
                    const uint16_t* active_ch = ch1;
                    const float* active_a = ab;
                    if (et.sub_nt_used > 0) {
                        if (use_r_s2) {
                            const float rw = et.tok_weights[0];
                            float sq = 0.0f;
                            for (int t = 0; t < nt; ++t) sq += et.partial_sq[t];
                            const float thr2 = br2 * sqrtf(sq * INV_D_INTER);
                            for (int sg = 0; sg < et.sub_nt_used; ++sg) {
                                const int off = et.sub_off[sg];
                                const int nc  = et.sub_cnt[sg];
                                for (int p = 0; p < nc; ++p) {
                                    const float raw_a = ab[off + p];
                                    if (fabsf(raw_a) >= thr2) {
                                        loc_ch[n2] = ch1[off + p];
                                        loc_a[n2]  = raw_a * rw;
                                        ++n2;
                                    }
                                }
                            }
                        } else {
                            for (int sg = 0; sg < et.sub_nt_used; ++sg) {
                                const int off = et.sub_off[sg];
                                const int nc  = et.sub_cnt[sg];
                                for (int p = 0; p < nc; ++p) {
                                    loc_ch[n2] = ch1[off + p];
                                    loc_a[n2]  = ab[off + p];
                                    ++n2;
                                }
                            }
                        }
                        active_ch = loc_ch;
                        active_a  = loc_a;
                    } else if (use_r_s2) {
                        const int n1 = et.n_act_s1;
                        const float rw = et.tok_weights[0];
                        float sq = 0.0f;
                        for (int t = 0; t < nt; ++t) sq += et.partial_sq[t];
                        const float thr2 = br2 * sqrtf(sq * INV_D_INTER);
                        for (int p = 0; p < n1; ++p) {
                            const float raw_a = ab[p];
                            if (fabsf(raw_a) >= thr2) {
                                loc_ch[n2] = ch1[p];
                                loc_a[n2]  = raw_a * rw;
                                ++n2;
                            }
                        }
                        active_ch = loc_ch;
                        active_a  = loc_a;
                    } else {
                        n2 = et.n_act_s1;
                    }
                    if (n2 <= 0) continue;

                    if (et.fmt == FMT_MXFP4_EXACT_T) {
                        down_t_exact_mxfp4_s1_avx512(
                            et.base_ptr, active_ch, active_a, n2, g_start, n_grps, acc_ptr
                        );
                        continue;
                    }

                    if (et.fmt == FMT_MXFP4_RAW) {
                        alignas(64) float ae[D_INTER / 2];
                        alignas(64) float ao[D_INTER / 2];
                        memset(ae, 0, sizeof(ae));
                        memset(ao, 0, sizeof(ao));
                        for (int p = 0; p < n2; ++p) {
                            const int j = active_ch[p];
                            if (j & 1) ao[j >> 1] = active_a[p];
                            else       ae[j >> 1] = active_a[p];
                        }
                        const float* ae_p[1] = { ae };
                        const float* ao_p[1] = { ao };
                        const uint8_t* dw = et.base_ptr + OFF_DN_W;
                        const uint8_t* ds = et.base_ptr + OFF_DN_S;
                        for (int i = 0; i < n_cols; i += 2) {
                            const int r = col_start + i;
                            float v0 = 0.0f, v1 = 0.0f;
                            dot_mxfp4_2rows_m<1, DN_STRIDE_S>(
                                dw + static_cast<size_t>(r)     * DN_STRIDE_B, ds + static_cast<size_t>(r)     * DN_STRIDE_S,
                                dw + static_cast<size_t>(r + 1) * DN_STRIDE_B, ds + static_cast<size_t>(r + 1) * DN_STRIDE_S,
                                ae_p, ao_p, &v0, &v1
                            );
                            acc_ptr[i]     += v0;
                            acc_ptr[i + 1] += v1;
                        }
                        continue;
                    }

                    for (int cg = 0; cg < n_grps; cg += 6) {
                        const int c_n = std::min(6, n_grps - cg);
                        const int g_tile = g_start + cg;
                        __m512 r0[6], r1[6], r2[6], r3[6];
                        for (int lg = 0; lg < c_n; ++lg) {
                            const float* d = acc_ptr + ((cg + lg) << 6);
                            r0[lg] = _mm512_load_ps(d);
                            r1[lg] = _mm512_load_ps(d + 16);
                            r2[lg] = _mm512_load_ps(d + 32);
                            r3[lg] = _mm512_load_ps(d + 48);
                        }

                        if (et.fmt == FMT_Q2_G64) {
                            const uint8_t* dnt = et.base_ptr + Q2_OFF_DNT + static_cast<size_t>(g_tile) * Q2_GRP_BYTES;
                            const int prime = std::min(10, n2);
                            for (int q = 0; q < prime; ++q) {
                                const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[q]) * Q2_ROW_BYTES);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                if (c_n >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
                            }
                            for (int p = 0; p < n2; ++p) {
                                if (p + 10 < n2) {
                                    const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[p + 10]) * Q2_ROW_BYTES);
                                    _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                    if (c_n >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
                                }
                                const float a0 = active_a[p];
                                const uint8_t* rowp = dnt + static_cast<size_t>(active_ch[p]) * Q2_ROW_BYTES;
                                for (int lg = 0; lg < c_n; ++lg) {
                                    const uint8_t* gp = rowp + lg * Q2_GRP_BYTES;
                                    float sc, mn;
                                    load_f16_pair_hw(gp, sc, mn);
                                    bias_g[cg + lg] += a0 * mn;
                                    const __m512 vasc = _mm512_set1_ps(a0 * sc);
                                    __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4)));
                                    r0[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b, v3)),                         vasc, r0[lg]);
                                    r1[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3)),  vasc, r1[lg]);
                                    r2[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3)),  vasc, r2[lg]);
                                    r3[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6)),                        vasc, r3[lg]);
                                }
                            }
                        } else if (et.fmt == FMT_Q2_G128) {
                            const uint8_t* dnt_base = et.base_ptr + Q2_128_OFF_DNT;
                            const size_t pf_off = static_cast<size_t>(g_tile >> 1) * Q2_128_GRP_BYTES;
                            const int prime = std::min(8, n2);
                            for (int q = 0; q < prime; ++q) {
                                const char* pf = reinterpret_cast<const char*>(dnt_base + static_cast<size_t>(active_ch[q]) * Q2_128_ROW_BYTES + pf_off);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                            }
                            for (int p = 0; p < n2; ++p) {
                                if (p + 8 < n2) {
                                    const char* pf = reinterpret_cast<const char*>(dnt_base + static_cast<size_t>(active_ch[p + 8]) * Q2_128_ROW_BYTES + pf_off);
                                    _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                }
                                const float a0 = active_a[p];
                                const uint8_t* rowp = dnt_base + static_cast<size_t>(active_ch[p]) * Q2_128_ROW_BYTES;
                                for (int lg = 0; lg < c_n; ) {
                                    const int g64  = g_tile + lg;
                                    const int g128 = g64 >> 1;
                                    const int half = g64 & 1;
                                    const uint8_t* gp = rowp + g128 * Q2_128_GRP_BYTES;
                                    float sc, mn;
                                    load_f16_pair_hw(gp, sc, mn);
                                    const float amn = a0 * mn;
                                    const __m512 vasc = _mm512_set1_ps(a0 * sc);
                                    if (half == 0 && lg + 1 < c_n) {
                                        bias_g[cg + lg]     += amn;
                                        bias_g[cg + lg + 1] += amn;
                                        __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4)));
                                        r0[lg]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b0, v3)),                        vasc, r0[lg]);
                                        r1[lg]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3)), vasc, r1[lg]);
                                        r2[lg]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3)), vasc, r2[lg]);
                                        r3[lg]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6)),                       vasc, r3[lg]);
                                        __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 20)));
                                        r0[lg + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b1, v3)),                        vasc, r0[lg + 1]);
                                        r1[lg + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 2), v3)), vasc, r1[lg + 1]);
                                        r2[lg + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 4), v3)), vasc, r2[lg + 1]);
                                        r3[lg + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 6)),                       vasc, r3[lg + 1]);
                                        lg += 2;
                                    } else {
                                        bias_g[cg + lg] += amn;
                                        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4 + (half << 4))));
                                        r0[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b, v3)),                        vasc, r0[lg]);
                                        r1[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 2), v3)), vasc, r1[lg]);
                                        r2[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b, 4), v3)), vasc, r2[lg]);
                                        r3[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b, 6)),                       vasc, r3[lg]);
                                        lg += 1;
                                    }
                                }
                            }
                        } else if (et.fmt == FMT_Q3_G64 || et.fmt == FMT_Q3_K256) {
                            const uint8_t* dnt = et.base_ptr + ((et.fmt == FMT_Q3_K256) ? Q3_K256_OFF_DNT : Q3_OFF_DNT) + static_cast<size_t>(g_tile) * Q3_GRP_BYTES;
                            const int prime = std::min(8, n2);
                            for (int q = 0; q < prime; ++q) {
                                const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[q]) * Q3_ROW_BYTES);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                if (c_n >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
                                if (c_n >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
                            }
                            for (int p = 0; p < n2; ++p) {
                                if (p + 8 < n2) {
                                    const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[p + 8]) * Q3_ROW_BYTES);
                                    _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                    if (c_n >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
                                    if (c_n >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
                                }
                                const float a0 = active_a[p];
                                const uint8_t* rowp = dnt + static_cast<size_t>(active_ch[p]) * Q3_ROW_BYTES;
                                for (int lg = 0; lg < c_n; ++lg) {
                                    const uint8_t* gp = rowp + lg * Q3_GRP_BYTES;
                                    float sc, mn;
                                    load_f16_pair_hw(gp, sc, mn);
                                    bias_g[cg + lg] += a0 * mn;
                                    const __m512 vasc = _mm512_set1_ps(a0 * sc);
                                    uint64_t qh;
                                    memcpy(&qh, gp + 20, 8);
                                    __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 4)));
                                    __m512i l0 = _mm512_and_si512(b, v3);
                                    __m512i l1 = _mm512_and_si512(_mm512_srli_epi32(b, 2), v3);
                                    __m512i l2 = _mm512_and_si512(_mm512_srli_epi32(b, 4), v3);
                                    __m512i l3 = _mm512_srli_epi32(b, 6);
                                    r0[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l0, static_cast<__mmask16>(qh),       l0, v4)), vasc, r0[lg]);
                                    r1[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l1, static_cast<__mmask16>(qh >> 16), l1, v4)), vasc, r1[lg]);
                                    r2[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l2, static_cast<__mmask16>(qh >> 32), l2, v4)), vasc, r2[lg]);
                                    r3[lg] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_add_epi32(l3, static_cast<__mmask16>(qh >> 48), l3, v4)), vasc, r3[lg]);
                                }
                            }
                        } else {
                            const int blk_start = g_tile << 1;
                            const size_t slice_w_off = static_cast<size_t>(blk_start) << 4;
                            const uint8_t* dwt = et.base_ptr + OFF_DN_W + slice_w_off;
                            const uint8_t* dst = et.base_ptr + OFF_DN_S + blk_start;
                            for (int p = 0; p < n2; ++p) {
                                if (p + 6 < n2) {
                                    const char* pf = reinterpret_cast<const char*>(dwt + static_cast<size_t>(active_ch[p + 6]) * DNT_STRIDE_B);
                                    _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                    if (c_n >= 3) _mm_prefetch(pf + 128, _MM_HINT_T0);
                                    if (c_n >= 5) _mm_prefetch(pf + 192, _MM_HINT_T0);
                                }
                                const float a0 = active_a[p];
                                const int j = active_ch[p];
                                const uint8_t* wr = dwt + static_cast<size_t>(j) * DNT_STRIDE_B;
                                const uint8_t* sr = dst + static_cast<size_t>(j) * DNT_STRIDE_S;
                                for (int lg = 0; lg < c_n; ++lg) {
                                    const int b0 = lg << 1;
                                    __m512i va = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + (b0 << 4))));
                                    __m512 sca = _mm512_set1_ps(a0 * g_ue8m0_lut[sr[b0]]);
                                    r0[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(va, mask0f), fp4_lut), sca, r0[lg]);
                                    r1[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(va, 4), fp4_lut),     sca, r1[lg]);
                                    __m512i vb = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + ((b0 + 1) << 4))));
                                    __m512 scb = _mm512_set1_ps(a0 * g_ue8m0_lut[sr[b0 + 1]]);
                                    r2[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_si512(vb, mask0f), fp4_lut), scb, r2[lg]);
                                    r3[lg] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(vb, 4), fp4_lut),     scb, r3[lg]);
                                }
                            }
                        }

                        for (int lg = 0; lg < c_n; ++lg) {
                            float* d = acc_ptr + ((cg + lg) << 6);
                            _mm512_store_ps(d,      r0[lg]);
                            _mm512_store_ps(d + 16, r1[lg]);
                            _mm512_store_ps(d + 32, r2[lg]);
                            _mm512_store_ps(d + 48, r3[lg]);
                        }
                    }
                }
                for (int lg = 0; lg < n_grps; ++lg) {
                    if (bias_g[lg] != 0.0f) {
                        const __m512 vb = _mm512_set1_ps(bias_g[lg]);
                        float* d = acc_ptr + (lg << 6);
                        _mm512_store_ps(d,      _mm512_add_ps(_mm512_load_ps(d),      vb));
                        _mm512_store_ps(d + 16, _mm512_add_ps(_mm512_load_ps(d + 16), vb));
                        _mm512_store_ps(d + 32, _mm512_add_ps(_mm512_load_ps(d + 32), vb));
                        _mm512_store_ps(d + 48, _mm512_add_ps(_mm512_load_ps(d + 48), vb));
                    }
                }
            }
#else
            {
                // Universal AVX2 S=1 zero-barrier Stage-2 path with hoisted bias_g & prefetch!
                float bias_g[N_GRP64];
                memset(bias_g, 0, static_cast<size_t>(n_grps) * sizeof(float));
                float* acc1_ptr[1] = { acc_ptr };
                uint16_t loc_ch[D_INTER];
                float    loc_a[D_INTER];

                for (int u = 0; u < U; ++u) {
                    const ExpertTaskV10& et = job_.experts[u];
                    const uint16_t* ch1 = et.ch_s1;
                    const float* ab = et.act_base;
                    int n2 = 0;
                    const uint16_t* active_ch = ch1;
                    const float* active_a = ab;
                    if (et.sub_nt_used > 0) {
                        if (use_r_s2) {
                            const float rw = et.tok_weights[0];
                            float sq = 0.0f;
                            for (int t = 0; t < nt; ++t) sq += et.partial_sq[t];
                            const float thr2 = br2 * sqrtf(sq * INV_D_INTER);
                            for (int sg = 0; sg < et.sub_nt_used; ++sg) {
                                const int off = et.sub_off[sg];
                                const int nc  = et.sub_cnt[sg];
                                for (int p = 0; p < nc; ++p) {
                                    const float raw_a = ab[off + p];
                                    if (fabsf(raw_a) >= thr2) {
                                        loc_ch[n2] = ch1[off + p];
                                        loc_a[n2]  = raw_a * rw;
                                        ++n2;
                                    }
                                }
                            }
                        } else {
                            for (int sg = 0; sg < et.sub_nt_used; ++sg) {
                                const int off = et.sub_off[sg];
                                const int nc  = et.sub_cnt[sg];
                                for (int p = 0; p < nc; ++p) {
                                    loc_ch[n2] = ch1[off + p];
                                    loc_a[n2]  = ab[off + p];
                                    ++n2;
                                }
                            }
                        }
                        active_ch = loc_ch;
                        active_a  = loc_a;
                    } else if (use_r_s2) {
                        const int n1 = et.n_act_s1;
                        const float rw = et.tok_weights[0];
                        float sq = 0.0f;
                        for (int t = 0; t < nt; ++t) sq += et.partial_sq[t];
                        const float thr2 = br2 * sqrtf(sq * INV_D_INTER);
                        for (int p = 0; p < n1; ++p) {
                            const float raw_a = ab[p];
                            if (fabsf(raw_a) >= thr2) {
                                loc_ch[n2] = ch1[p];
                                loc_a[n2]  = raw_a * rw;
                                ++n2;
                            }
                        }
                        active_ch = loc_ch;
                        active_a  = loc_a;
                    } else {
                        n2 = et.n_act_s1;
                    }

                    if (et.fmt == FMT_Q2_G64) {
                        const __m256i v3 = _mm256_set1_epi32(3);
                        const uint8_t* dnt = et.base_ptr + Q2_OFF_DNT + static_cast<size_t>(g_start) * Q2_GRP_BYTES;
                        const int prime = std::min(10, n2);
                        for (int q = 0; q < prime; ++q) {
                            const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[q]) * Q2_ROW_BYTES);
                            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                            if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
                        }
                        for (int p = 0; p < n2; ++p) {
                            if (p + 10 < n2) {
                                const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[p + 10]) * Q2_ROW_BYTES);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                                if (n_grps >= 4) _mm_prefetch(pf + 128, _MM_HINT_T0);
                            }
                            const float a0 = active_a[p];
                            const uint8_t* rowp = dnt + static_cast<size_t>(active_ch[p]) * Q2_ROW_BYTES;
                            for (int lg = 0; lg < n_grps; ++lg) {
                                const uint8_t* gp = rowp + lg * Q2_GRP_BYTES;
                                float sc, mn;
                                load_f16_pair_hw(gp, sc, mn);
                                bias_g[lg] += a0 * mn;
                                const __m256 vasc = _mm256_set1_ps(a0 * sc);
                                float* d0 = acc_ptr + (lg << 6);
                                for (int sub = 0; sub < 2; ++sub) {
                                    const int sb = sub << 3;
                                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4 + sb)));
                                    float* d = d0 + sb;
                                    _mm256_store_ps(d,      _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b, v3)),                        vasc, _mm256_load_ps(d)));
                                    _mm256_store_ps(d + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3)), vasc, _mm256_load_ps(d + 16)));
                                    _mm256_store_ps(d + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3)), vasc, _mm256_load_ps(d + 32)));
                                    _mm256_store_ps(d + 48, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6)),                       vasc, _mm256_load_ps(d + 48)));
                                }
                            }
                        }
                    } else if (et.fmt == FMT_Q2_G128) {
                        const __m256i v3 = _mm256_set1_epi32(3);
                        const uint8_t* dnt_base = et.base_ptr + Q2_128_OFF_DNT;
                        const size_t pf_off = static_cast<size_t>(g_start >> 1) * Q2_128_GRP_BYTES;
                        const int prime = std::min(8, n2);
                        for (int q = 0; q < prime; ++q) {
                            const char* pf = reinterpret_cast<const char*>(dnt_base + static_cast<size_t>(active_ch[q]) * Q2_128_ROW_BYTES + pf_off);
                            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                        }
                        for (int p = 0; p < n2; ++p) {
                            if (p + 8 < n2) {
                                const char* pf = reinterpret_cast<const char*>(dnt_base + static_cast<size_t>(active_ch[p + 8]) * Q2_128_ROW_BYTES + pf_off);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                            }
                            const float a0 = active_a[p];
                            const uint8_t* rowp = dnt_base + static_cast<size_t>(active_ch[p]) * Q2_128_ROW_BYTES;
                            for (int lg = 0; lg < n_grps; ++lg) {
                                const int g64  = g_start + lg;
                                const int g128 = g64 >> 1;
                                const int half = g64 & 1;
                                const uint8_t* gp = rowp + g128 * Q2_128_GRP_BYTES;
                                float sc, mn;
                                load_f16_pair_hw(gp, sc, mn);
                                bias_g[lg] += a0 * mn;
                                const __m256 vasc = _mm256_set1_ps(a0 * sc);
                                float* d0 = acc_ptr + (lg << 6);
                                const int boff = 4 + (half << 4);
                                for (int sub = 0; sub < 2; ++sub) {
                                    const int sb = sub << 3;
                                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + boff + sb)));
                                    float* d = d0 + sb;
                                    _mm256_store_ps(d,      _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b, v3)),                        vasc, _mm256_load_ps(d)));
                                    _mm256_store_ps(d + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3)), vasc, _mm256_load_ps(d + 16)));
                                    _mm256_store_ps(d + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3)), vasc, _mm256_load_ps(d + 32)));
                                    _mm256_store_ps(d + 48, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b, 6)),                       vasc, _mm256_load_ps(d + 48)));
                                }
                            }
                        }
                    } else if (et.fmt == FMT_Q3_G64 || et.fmt == FMT_Q3_K256) {
                        const __m256i v3 = _mm256_set1_epi32(3);
                        const __m256i v4 = _mm256_set1_epi32(4);
                        const __m256i v_zero = _mm256_setzero_si256();
                        const __m256i v_bitpos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                        const uint8_t* dnt = et.base_ptr + ((et.fmt == FMT_Q3_K256) ? Q3_K256_OFF_DNT : Q3_OFF_DNT) + static_cast<size_t>(g_start) * Q3_GRP_BYTES;
                        const int prime = std::min(8, n2);
                        for (int q = 0; q < prime; ++q) {
                            const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[q]) * Q3_ROW_BYTES);
                            _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0); _mm_prefetch(pf + 128, _MM_HINT_T0);
                        }
                        for (int p = 0; p < n2; ++p) {
                            if (p + 8 < n2) {
                                const char* pf = reinterpret_cast<const char*>(dnt + static_cast<size_t>(active_ch[p + 8]) * Q3_ROW_BYTES);
                                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0); _mm_prefetch(pf + 128, _MM_HINT_T0);
                            }
                            const float a0 = active_a[p];
                            const uint8_t* rowp = dnt + static_cast<size_t>(active_ch[p]) * Q3_ROW_BYTES;
                            for (int lg = 0; lg < n_grps; ++lg) {
                                const uint8_t* gp = rowp + lg * Q3_GRP_BYTES;
                                float sc, mn;
                                load_f16_pair_hw(gp, sc, mn);
                                bias_g[lg] += a0 * mn;
                                const __m256 vasc = _mm256_set1_ps(a0 * sc);
                                const uint8_t* qh = gp + 20;
                                float* d0 = acc_ptr + (lg << 6);
                                for (int sub = 0; sub < 2; ++sub) {
                                    const int sb = sub << 3;
                                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gp + 4 + sb)));
                                    __m256 w0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(b, v3),                        bitmask8_to_hi4_avx2(qh[0 + sub], v_bitpos, v_zero, v4)));
                                    __m256 w1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 2), v3), bitmask8_to_hi4_avx2(qh[2 + sub], v_bitpos, v_zero, v4)));
                                    __m256 w2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(b, 4), v3), bitmask8_to_hi4_avx2(qh[4 + sub], v_bitpos, v_zero, v4)));
                                    __m256 w3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(b, 6),                       bitmask8_to_hi4_avx2(qh[6 + sub], v_bitpos, v_zero, v4)));
                                    float* d = d0 + sb;
                                    _mm256_store_ps(d,      _mm256_fmadd_ps(w0, vasc, _mm256_load_ps(d)));
                                    _mm256_store_ps(d + 16, _mm256_fmadd_ps(w1, vasc, _mm256_load_ps(d + 16)));
                                    _mm256_store_ps(d + 32, _mm256_fmadd_ps(w2, vasc, _mm256_load_ps(d + 32)));
                                    _mm256_store_ps(d + 48, _mm256_fmadd_ps(w3, vasc, _mm256_load_ps(d + 48)));
                                }
                            }
                        }
                    } else if (et.fmt == FMT_MXFP4_EXACT_T) {
                        down_t_exact_mxfp4_s1_avx2(
                            et.base_ptr, active_ch, active_a, n2, g_start, n_grps, acc_ptr
                        );
                    } else if (et.fmt == FMT_MXFP4_RAW) {
                        alignas(64) float ae[D_INTER / 2];
                        alignas(64) float ao[D_INTER / 2];
                        memset(ae, 0, sizeof(ae));
                        memset(ao, 0, sizeof(ao));
                        for (int p = 0; p < n2; ++p) {
                            const int j = active_ch[p];
                            if (j & 1) ao[j >> 1] = active_a[p];
                            else       ae[j >> 1] = active_a[p];
                        }
                        const float* ae_p[1] = { ae };
                        const float* ao_p[1] = { ao };
                        const uint8_t* dw = et.base_ptr + OFF_DN_W;
                        const uint8_t* ds = et.base_ptr + OFF_DN_S;
                        for (int i = 0; i < n_cols; i += 2) {
                            const int r = col_start + i;
                            float v0 = 0.0f, v1 = 0.0f;
                            dot_mxfp4_2rows_m<1, DN_STRIDE_S>(
                                dw + static_cast<size_t>(r)     * DN_STRIDE_B, ds + static_cast<size_t>(r)     * DN_STRIDE_S,
                                dw + static_cast<size_t>(r + 1) * DN_STRIDE_B, ds + static_cast<size_t>(r + 1) * DN_STRIDE_S,
                                ae_p, ao_p, &v0, &v1
                            );
                            acc_ptr[i]     += v0;
                            acc_ptr[i + 1] += v1;
                        }
                    } else {
                        for (int p = 0; p < n2; ++p) {
                            float a0 = active_a[p];
                            saxpy_row_t_dispatch(et.fmt, et.base_ptr, active_ch[p], g_start, n_grps, 1, &a0, acc1_ptr);
                        }
                    }
                }
                for (int lg = 0; lg < n_grps; ++lg) {
                    if (bias_g[lg] != 0.0f) {
                        const float bv = bias_g[lg];
                        float* d = acc_ptr + (lg << 6);
                        for (int i = 0; i < 64; ++i) d[i] += bv;
                    }
                }
            }
#endif
        } else {
            // S > 1 (Prefill: 1x-unpack batch SAXPY + fast dense bypass + 256-bit mask!)
            float a_sub[MAX_BATCH_S];
            float* acc_sub[MAX_BATCH_S];
            for (int u = 0; u < U; ++u) {
                const ExpertTaskV10& et = job_.experts[u];
                const int m = et.m_toks;
                if (et.fmt == FMT_MXFP4_EXACT_T) {
                    for (int k = 0; k < m; ++k) {
                        acc_sub[k] = acc_ptr + static_cast<size_t>(et.tok_ids[k]) * n_cols;
                    }
                    uint16_t jb_ch[32];
                    std::vector<float> jb_a(32 * static_cast<size_t>(m), 0.0f);
                    if (br1 <= 0.0f && !use_r_s2) {
                        for (int jb = 0; jb < DN_STRIDE_S; ++jb) {
                            const int j0 = jb << 5;
                            for (int dj = 0; dj < 32; ++dj) {
                                jb_ch[dj] = static_cast<uint16_t>(j0 + dj);
                                float* dst_a = jb_a.data() + static_cast<size_t>(dj) * m;
                                for (int k = 0; k < m; ++k) {
                                    dst_a[k] = et.act_base[static_cast<size_t>(k) * D_INTER + (j0 + dj)];
                                }
                            }
#if defined(USE_AVX512)
                            saxpy_exact_mxfp4_jb_avx512(et.base_ptr, jb, jb_ch, 32, m, jb_a.data(), m, g_start, n_grps, acc_sub);
#else
                            saxpy_exact_mxfp4_jb_avx2(et.base_ptr, jb, jb_ch, 32, m, jb_a.data(), m, g_start, n_grps, acc_sub);
#endif
                        }
                    } else {
                        const int n_dn = use_r_s2 ? et.n_act_s2 : et.n_act_s1;
                        const uint16_t* ch_dn = use_r_s2 ? et.ch_s2 : et.ch_s1;
                        const uint64_t* mk_dn = use_r_s2 ? et.mask_s2 : et.mask_s1;
                        int p = 0;
                        while (p < n_dn) {
                            const int jb = static_cast<int>(ch_dn[p]) >> 5;
                            int n_j = 0;
                            while (p < n_dn && (static_cast<int>(ch_dn[p]) >> 5) == jb && n_j < 32) {
                                jb_ch[n_j] = ch_dn[p];
                                const int sidx = use_r_s2 ? et.src_s2[p] : p;
                                const uint64_t* mkp = mk_dn + static_cast<size_t>(p) * MASK_WORDS;
                                float* dst_a = jb_a.data() + static_cast<size_t>(n_j) * m;
                                for (int k = 0; k < m; ++k) {
                                    dst_a[k] = ((mkp[k >> 6] >> (k & 63)) & 1ULL)
                                        ? et.act_base[static_cast<size_t>(k) * D_INTER + sidx]
                                        : 0.0f;
                                }
                                ++n_j;
                                ++p;
                            }
#if defined(USE_AVX512)
                            saxpy_exact_mxfp4_jb_avx512(et.base_ptr, jb, jb_ch, n_j, m, jb_a.data(), m, g_start, n_grps, acc_sub);
#else
                            saxpy_exact_mxfp4_jb_avx2(et.base_ptr, jb, jb_ch, n_j, m, jb_a.data(), m, g_start, n_grps, acc_sub);
#endif
                        }
                    }
                    continue;
                }
                if (et.fmt == FMT_MXFP4_RAW) {
                    alignas(64) float ae_buf[5][D_INTER / 2];
                    alignas(64) float ao_buf[5][D_INTER / 2];
                    const uint8_t* dw = et.base_ptr + OFF_DN_W;
                    const uint8_t* ds = et.base_ptr + OFF_DN_S;
                    for (int k0 = 0; k0 < m; k0 += 5) {
                        const int bk = std::min(5, m - k0);
                        const float* ae_p[5];
                        const float* ao_p[5];
                        for (int bi = 0; bi < bk; ++bi) {
                            const int k = k0 + bi;
                            memset(ae_buf[bi], 0, sizeof(ae_buf[bi]));
                            memset(ao_buf[bi], 0, sizeof(ao_buf[bi]));
                            if (br1 <= 0.0f && !use_r_s2) {
                                const float* ap = et.act_base + static_cast<size_t>(k) * D_INTER;
                                for (int j = 0; j < D_INTER / 2; ++j) {
                                    ae_buf[bi][j] = ap[2 * j];
                                    ao_buf[bi][j] = ap[2 * j + 1];
                                }
                            } else {
                                const int n_dn = use_r_s2 ? et.n_act_s2 : et.n_act_s1;
                                const uint16_t* ch_dn = use_r_s2 ? et.ch_s2 : et.ch_s1;
                                const uint64_t* mk_dn = use_r_s2 ? et.mask_s2 : et.mask_s1;
                                for (int p = 0; p < n_dn; ++p) {
                                    const uint64_t* mkp = mk_dn + static_cast<size_t>(p) * MASK_WORDS;
                                    if ((mkp[k >> 6] >> (k & 63)) & 1ULL) {
                                        const int j = ch_dn[p];
                                        const int sidx = use_r_s2 ? et.src_s2[p] : p;
                                        const float av = et.act_base[static_cast<size_t>(k) * D_INTER + sidx];
                                        if (j & 1) ao_buf[bi][j >> 1] = av;
                                        else       ae_buf[bi][j >> 1] = av;
                                    }
                                }
                            }
                            ae_p[bi] = ae_buf[bi];
                            ao_p[bi] = ao_buf[bi];
                        }
                        float v0[5], v1[5];
                        for (int i = 0; i < n_cols; i += 2) {
                            const int r = col_start + i;
                            dot_mxfp4_2rows_any<DN_STRIDE_S>(
                                dw + static_cast<size_t>(r)     * DN_STRIDE_B, ds + static_cast<size_t>(r)     * DN_STRIDE_S,
                                dw + static_cast<size_t>(r + 1) * DN_STRIDE_B, ds + static_cast<size_t>(r + 1) * DN_STRIDE_S,
                                ae_p, ao_p, bk, v0, v1
                            );
                            for (int bi = 0; bi < bk; ++bi) {
                                float* dst_row = acc_ptr + static_cast<size_t>(et.tok_ids[k0 + bi]) * n_cols;
                                dst_row[i]     += v0[bi];
                                dst_row[i + 1] += v1[bi];
                            }
                        }
                    }
                    continue;
                }
                if (br1 <= 0.0f && !use_r_s2) {
                    for (int k = 0; k < m; ++k) {
                        acc_sub[k] = acc_ptr + static_cast<size_t>(et.tok_ids[k]) * n_cols;
                    }
                    for (int j = 0; j < D_INTER; ++j) {
                        for (int k = 0; k < m; ++k) {
                            a_sub[k] = et.act_base[static_cast<size_t>(k) * D_INTER + j];
                        }
                        saxpy_row_t_dispatch(et.fmt, et.base_ptr, j, g_start, n_grps, m, a_sub, acc_sub);
                    }
                } else {
                    const int n_dn = use_r_s2 ? et.n_act_s2 : et.n_act_s1;
                    const uint16_t* ch_dn = use_r_s2 ? et.ch_s2 : et.ch_s1;
                    const uint64_t* mk_dn = use_r_s2 ? et.mask_s2 : et.mask_s1;
                    for (int p = 0; p < n_dn; ++p) {
                        const int j = ch_dn[p];
                        const int sidx = use_r_s2 ? et.src_s2[p] : p;
                        const uint64_t* mkp = mk_dn + static_cast<size_t>(p) * MASK_WORDS;
                        int q_cnt = 0;
                        for (int k = 0; k < m; ++k) {
                            if ((mkp[k >> 6] >> (k & 63)) & 1ULL) {
                                a_sub[q_cnt]   = et.act_base[static_cast<size_t>(k) * D_INTER + sidx];
                                acc_sub[q_cnt] = acc_ptr + static_cast<size_t>(et.tok_ids[k]) * n_cols;
                                ++q_cnt;
                            }
                        }
                        if (q_cnt > 0) {
                            saxpy_row_t_dispatch(et.fmt, et.base_ptr, j, g_start, n_grps, q_cnt, a_sub, acc_sub);
                        }
                    }
                }
            }
        }

        // Write BF16 / FP32 / FP64 output
        if (job_.out_mode == 1) {
            uint16_t* out_bf = static_cast<uint16_t*>(job_.out_ptr);
            for (int tk = 0; tk < S; ++tk) {
                const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
                uint16_t* dst = out_bf + static_cast<size_t>(tk) * D_HIDDEN + col_start;
                for (int i = 0; i < n_cols; ++i) dst[i] = f32_to_bf16_rne(src[i]);
            }
        } else if (job_.out_mode >= 2) {
            double* out_d = static_cast<double*>(job_.out_ptr);
            for (int tk = 0; tk < S; ++tk) {
                const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
                double* dst = out_d + static_cast<size_t>(tk) * D_HIDDEN + col_start;
                for (int i = 0; i < n_cols; ++i) dst[i] = static_cast<double>(src[i]);
            }
        } else {
            float* out_f = static_cast<float*>(job_.out_ptr);
            for (int tk = 0; tk < S; ++tk) {
                const float* src = acc_ptr + static_cast<size_t>(tk) * n_cols;
                float* dst = out_f + static_cast<size_t>(tk) * D_HIDDEN + col_start;
                memcpy(dst, src, static_cast<size_t>(n_cols) * sizeof(float));
            }
        }
    }

    void worker_loop(int tid, uint64_t start_gen) {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        if (pin_affinity_ && tid < 16) {
            int cpu_id = (tid < 8) ? (tid * 2) : ((tid - 8) * 2 + 1);
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR(1) << (cpu_id & 15)));
        }
#endif
        uint64_t seen_gen = start_gen;
        uint64_t seen_spin_gen = spin_gen_.load(std::memory_order_acquire);
        bool skip_spin = false;
        while (true) {
            bool woke = false;
            const bool skip_spin_sleep = skip_spin;
            if (skip_spin) {
                skip_spin = false;
                if (job_gen_.load(std::memory_order_acquire) != seen_gen) {
                    woke = true;
                } else if (stop_flag_.load(std::memory_order_acquire)) {
                    return;
                }
            } else {
                int t_us = spin_timeout_us_.load(std::memory_order_acquire);
                if (t_us > 0) {
#ifdef _WIN32
                    LARGE_INTEGER t0, now;
                    QueryPerformanceCounter(&t0);
                    const int64_t limit_ticks = (qpc_freq_ * static_cast<int64_t>(t_us)) / 1000000LL;
                    int iter = 0;
                    while (true) {
                        if (job_gen_.load(std::memory_order_acquire) != seen_gen) { woke = true; break; }
                        if (stop_flag_.load(std::memory_order_acquire)) return;
                        if ((++iter & 127) == 0) {
                            if (spin_timeout_us_.load(std::memory_order_relaxed) <= 0) break;
                            QueryPerformanceCounter(&now);
                            if ((now.QuadPart - t0.QuadPart) >= limit_ticks) break;
                        }
                        _mm_pause();
                    }
#else
                    for (int spin = 0; spin < 250000; ++spin) {
                        if (job_gen_.load(std::memory_order_acquire) != seen_gen) { woke = true; break; }
                        if (stop_flag_.load(std::memory_order_acquire)) return;
                        _mm_pause();
                    }
#endif
                } else {
                    for (int spin = 0; spin < 2500; ++spin) {
                        if (job_gen_.load(std::memory_order_acquire) != seen_gen) { woke = true; break; }
                        if (stop_flag_.load(std::memory_order_acquire)) return;
                        _mm_pause();
                    }
                }
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(sleep_mtx_);
                sleeping_cnt_.fetch_add(1, std::memory_order_seq_cst);
                sleep_cv_.wait(lk, [&]() {
                    return job_gen_.load(std::memory_order_seq_cst) != seen_gen ||
                           stop_flag_.load(std::memory_order_acquire) ||
                           (!skip_spin_sleep && spin_timeout_us_.load(std::memory_order_acquire) > 0 &&
                            spin_gen_.load(std::memory_order_acquire) != seen_spin_gen);
                });
                sleeping_cnt_.fetch_sub(1, std::memory_order_seq_cst);
                if (stop_flag_.load(std::memory_order_acquire)) return;
                if (job_gen_.load(std::memory_order_acquire) == seen_gen) {
                    seen_spin_gen = spin_gen_.load(std::memory_order_acquire);
                    continue;
                }
            }
            seen_gen = job_gen_.load(std::memory_order_acquire);
            seen_spin_gen = spin_gen_.load(std::memory_order_acquire);
            const int jk = job_kind_.load(std::memory_order_relaxed);
            if (jk == 1) {
                execute_prefetch_slice(tid);
            } else if (jk == 2) {
                execute_repack_slice(tid);
            } else if (jk == 3) {
                execute_transcode_slice(tid);
            } else if (tid < job_.active_nt) {
                execute_slice(tid);
            } else {
                // Parked during Queue-1 I/O headroom: yield OS CPU immediately to NVMe threads!
                skip_spin = true;
            }
            job_done_cnt_.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_repack_slice(int tid) {
        const int nt = n_threads_;
        const int b4_lo = (N_B4_SUPERBLKS * tid) / nt;
        const int b4_hi = (N_B4_SUPERBLKS * (tid + 1)) / nt;
        constexpr size_t TOTAL_DN_BYTES = DN_W_BYTES + DN_S_BYTES;
        const size_t cp_lo = (TOTAL_DN_BYTES * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        const size_t cp_hi = (TOTAL_DN_BYTES * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        const size_t cp_sz = cp_hi - cp_lo;

        int local_sense = 0;
        auto bar_wait = [&]() {
            if (nt <= 1) return;
            local_sense ^= 1;
            if (repack_arrived_.fetch_add(1, std::memory_order_acq_rel) == nt - 1) {
                repack_arrived_.store(0, std::memory_order_relaxed);
                repack_sense_.store(local_sense, std::memory_order_release);
            } else {
                while (repack_sense_.load(std::memory_order_acquire) != local_sense) {
                    _mm_pause();
                }
            }
        };

        uint8_t* tmp_w = repack_tmp_;
        uint8_t* tmp_s = repack_tmp_ + DN_W_BYTES;
        const bool to_t = (repack_to_exact_t_ != 0);
        for (int idx = 0; idx < repack_n_; ++idx) {
            uint8_t* flat = reinterpret_cast<uint8_t*>(repack_ptrs_[idx]);
            if (flat == nullptr) continue;
            if (to_t) {
                repack_mxfp4_raw_to_exact_t_b4_range(
                    flat + OFF_DN_W, flat + OFF_DN_S, tmp_w, tmp_s, b4_lo, b4_hi
                );
            } else {
                repack_mxfp4_exact_t_to_raw_b4_range(
                    flat + OFF_DN_W, flat + OFF_DN_S, tmp_w, tmp_s, b4_lo, b4_hi
                );
            }
            bar_wait();
            if (cp_sz > 0) {
                memcpy(flat + OFF_DN_W + cp_lo, repack_tmp_ + cp_lo, cp_sz);
            }
            bar_wait();
        }
    }

    void execute_transcode_slice(int tid) {
        const int nt = n_threads_;
        const int n = tc_n_;
        if (n <= 0 || tc_raw_ptrs_ == nullptr || tc_dst_ptrs_ == nullptr || tc_fmts_ == nullptr) return;
        if (n >= nt * 2) {
            for (int idx = tid; idx < n; idx += nt) {
                const uint8_t* raw = reinterpret_cast<const uint8_t*>(tc_raw_ptrs_[idx]);
                uint8_t* dst = reinterpret_cast<uint8_t*>(tc_dst_ptrs_[idx]);
                const uint8_t fmt = tc_fmts_[idx];
                if (raw != nullptr && dst != nullptr && (fmt == FMT_Q2_G64 || fmt == FMT_Q3_G64)) {
                    transcode_mxfp4_expert_st(raw, dst, fmt);
                }
            }
        } else {
            const int r_lo = ((2 * D_INTER) * tid) / nt;
            const int r_hi = ((2 * D_INTER) * (tid + 1)) / nt;
            const int g_lo = (N_GRP64 * tid) / nt;
            const int g_hi = (N_GRP64 * (tid + 1)) / nt;
            for (int idx = 0; idx < n; ++idx) {
                const uint8_t* raw = reinterpret_cast<const uint8_t*>(tc_raw_ptrs_[idx]);
                uint8_t* dst = reinterpret_cast<uint8_t*>(tc_dst_ptrs_[idx]);
                const uint8_t fmt = tc_fmts_[idx];
                if (raw != nullptr && dst != nullptr && (fmt == FMT_Q2_G64 || fmt == FMT_Q3_G64)) {
                    transcode_mxfp4_gu_rows(raw, dst, fmt, r_lo, r_hi);
                    transcode_mxfp4_dnt_groups(raw, dst, fmt, g_lo, g_hi);
                }
            }
        }
    }

public:
    void transcode_mxfp4_batch_mt(
        const uint64_t* raw_ptrs, const uint64_t* dst_ptrs, const uint8_t* fmts, int n
    ) {
        if (raw_ptrs == nullptr || dst_ptrs == nullptr || fmts == nullptr || n <= 0) return;
        init_luts();
        const int nt = n_threads_;
        tc_raw_ptrs_ = raw_ptrs;
        tc_dst_ptrs_ = dst_ptrs;
        tc_fmts_     = fmts;
        tc_n_        = n;
        job_kind_.store(3, std::memory_order_relaxed);
        job_done_cnt_.store(0, std::memory_order_relaxed);
        if (nt > 1) {
            job_gen_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
                sleep_cv_.notify_all();
            }
        }
        execute_transcode_slice(0);
        if (nt > 1) {
            while (job_done_cnt_.load(std::memory_order_acquire) < nt - 1) {
                _mm_pause();
            }
        }
        job_kind_.store(0, std::memory_order_relaxed);
        tc_raw_ptrs_ = nullptr;
        tc_dst_ptrs_ = nullptr;
        tc_fmts_     = nullptr;
        tc_n_        = 0;
    }

    void repack_mxfp4_exact_t_batch_mt(const uint64_t* ptrs, int n, int to_exact_t) {
        if (ptrs == nullptr || n <= 0) return;
        const int nt = n_threads_;
        uint8_t* tmp = static_cast<uint8_t*>(_aligned_malloc(DN_W_BYTES + DN_S_BYTES, 64));
        if (tmp == nullptr) return;
        repack_ptrs_       = ptrs;
        repack_n_          = n;
        repack_to_exact_t_ = to_exact_t;
        repack_tmp_        = tmp;
        repack_arrived_.store(0, std::memory_order_relaxed);
        repack_sense_.store(0, std::memory_order_relaxed);
        job_kind_.store(2, std::memory_order_relaxed);
        job_done_cnt_.store(0, std::memory_order_relaxed);
        if (nt > 1) {
            job_gen_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
                sleep_cv_.notify_all();
            }
        }
        execute_repack_slice(0);
        if (nt > 1) {
            while (job_done_cnt_.load(std::memory_order_acquire) < nt - 1) {
                _mm_pause();
            }
        }
        job_kind_.store(0, std::memory_order_relaxed);
        repack_ptrs_ = nullptr;
        repack_n_    = 0;
        repack_tmp_  = nullptr;
        _aligned_free(tmp);
    }

private:
    void execute_prefetch_slice(int tid) {
        const int n_wk = n_threads_ - 1;
        const int w_id = tid - 1;
        if (w_id < 0 || n_wk <= 0) return;
        const int cnt = pf_count_;
        for (int e = 0; e < cnt; ++e) {
            const char* base = reinterpret_cast<const char*>(pf_ptrs_[e]);
            const size_t total_b = pf_bytes_[e];
            const size_t chunk = (total_b / static_cast<size_t>(n_wk)) & ~63ULL;
            const size_t b0 = static_cast<size_t>(w_id) * chunk;
            const size_t b1 = (w_id == n_wk - 1) ? total_b : (b0 + chunk);
            size_t iter = 0;
            for (size_t off = b0; off < b1; off += 64) {
                if ((++iter & 31ULL) == 0ULL && pf_cancel_.load(std::memory_order_relaxed) != 0) return;
                _mm_prefetch(base + off, _MM_HINT_T2);
            }
        }
    }

    int n_threads_ = 0;
    bool pin_affinity_ = false;
    int64_t qpc_freq_ = 10000000LL;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<int> spin_timeout_us_{0};
    std::atomic<uint64_t> spin_gen_{0};
    std::atomic<uint64_t> job_gen_{0};
    std::atomic<int> job_kind_{0};
    std::atomic<int> pf_cancel_{0};
    const uint8_t* pf_ptrs_[8] = {};
    size_t         pf_bytes_[8] = {};
    int            pf_count_ = 0;
    std::atomic<int> b1_done_{0};
    std::atomic<int> b15_done_{0};
    std::atomic<int> b2_done_{0};
    std::atomic<int> b25_done_{0};
    alignas(64) std::atomic<int> sub_bar_[16];
    alignas(64) std::atomic<int> repack_arrived_{0};
    alignas(64) std::atomic<int> repack_sense_{0};
    const uint64_t* repack_ptrs_ = nullptr;
    int             repack_n_    = 0;
    int             repack_to_exact_t_ = 1;
    uint8_t*        repack_tmp_  = nullptr;
    const uint64_t* tc_raw_ptrs_ = nullptr;
    const uint64_t* tc_dst_ptrs_ = nullptr;
    const uint8_t*  tc_fmts_     = nullptr;
    int             tc_n_        = 0;
    std::atomic<int> job_done_cnt_{0};
    std::atomic<int> sleeping_cnt_{0};
    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;

    V10Job job_;
    int fused_unit_lo_[MAX_THREADS] = {};
    int fused_unit_hi_[MAX_THREADS] = {};
    float*    x_f32_buf_        = nullptr;
    float*    x_gsum_buf_       = nullptr;
    int16_t*  x_q_buf_          = nullptr;
    float*    x_sc_buf_         = nullptr;
    float*    x_even_buf_       = nullptr;
    float*    x_odd_buf_        = nullptr;
    float*    fused_gsq_buf_    = nullptr;
    float*    fused_asq_buf_    = nullptr;
    float*    fused_loc_a_buf_  = nullptr;
    uint16_t* fused_loc_ch_buf_ = nullptr;
    float*    rt_g_buf_         = nullptr;
    float*    rt_act_buf_       = nullptr;
    int rt_cap_pairs_  = 0;
};

static PersistentV10Pool* g_v10_pool = nullptr;
static std::mutex g_v10_mtx;

static PersistentV10Pool* get_v10_pool() {
    if (!g_v10_pool) {
        std::lock_guard<std::mutex> lk(g_v10_mtx);
        if (!g_v10_pool) g_v10_pool = new PersistentV10Pool();
    }
    return g_v10_pool;
}

// ============================================================================
// EXPORTED C ABI
// ============================================================================

EXPORT_API const char* em_get_isa_name() {
#if defined(USE_AVX512)
    return "AVX512";
#else
    return "AVX2";
#endif
}

EXPORT_API int em_host_supports_avx512() {
#ifdef _WIN32
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    if ((info[2] & (1 << 27)) == 0) return 0;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return 0;
    int ext[4] = {0, 0, 0, 0};
    __cpuidex(ext, 7, 0);
    return (((ext[1] & (1 << 16)) != 0) && ((ext[1] & (1 << 30)) != 0) && ((ext[1] & (1 << 31)) != 0)) ? 1 : 0;
#else
    return 0;
#endif
}

EXPORT_API void em_set_num_threads(int n_threads) { get_v10_pool()->set_num_threads(n_threads); }
EXPORT_API int  em_get_num_threads() { return get_v10_pool()->get_num_threads(); }
EXPORT_API void em_set_pin_affinity(int enable) { get_v10_pool()->set_pin_affinity(enable != 0); }
EXPORT_API void em_decode_spin_begin(int timeout_us) { get_v10_pool()->decode_spin_begin(timeout_us); }
EXPORT_API void em_decode_spin_end() { get_v10_pool()->decode_spin_end(); }

static void la_shutdown_internal();
static void engram_shutdown_internal();
EXPORT_API void em_clear_periphery(int free_ema);

EXPORT_API void em_shutdown() {
    la_shutdown_internal();
    engram_shutdown_internal();
    std::lock_guard<std::mutex> lk(g_v10_mtx);
    if (g_v10_pool) {
        delete g_v10_pool;
        g_v10_pool = nullptr;
    }
    em_clear_periphery(1);
}

EXPORT_API void em_register_expert(int layer_idx, int eid, uint64_t ptr, uint8_t fmt) {
    init_luts();
    if (layer_idx >= 0 && layer_idx < MAX_LAYERS_V10 && eid >= 0 && eid < MAX_EXPERTS_L) {
        g_expert_ptrs[layer_idx][eid] = ptr;
        g_expert_fmt[layer_idx][eid]  = fmt;
    }
}

EXPORT_API void em_evict_expert(int layer_idx, int eid) {
    if (layer_idx >= 0 && layer_idx < MAX_LAYERS_V10 && eid >= 0 && eid < MAX_EXPERTS_L) {
        g_expert_ptrs[layer_idx][eid] = 0ULL;
        g_expert_fmt[layer_idx][eid]  = 0;
    }
}

EXPORT_API void em_clear_experts() {
    memset(g_expert_ptrs, 0, sizeof(g_expert_ptrs));
    memset(g_expert_fmt, 0, sizeof(g_expert_fmt));
}

EXPORT_API void em_register_periphery(int layer_idx, int eid, uint64_t ptr) {
    init_luts();
    if (layer_idx >= 0 && layer_idx < MAX_LAYERS_V10 && eid >= 0 && eid < MAX_EXPERTS_L) {
        g_periph_ptrs[layer_idx][eid] = ptr;
    }
}

EXPORT_API void em_evict_periphery(int layer_idx, int eid) {
    if (layer_idx >= 0 && layer_idx < MAX_LAYERS_V10 && eid >= 0 && eid < MAX_EXPERTS_L) {
        g_periph_ptrs[layer_idx][eid] = 0ULL;
    }
}

EXPORT_API void em_clear_periphery(int free_ema) {
    g_periph_active.store(0, std::memory_order_release);
    memset(g_periph_ptrs, 0, sizeof(g_periph_ptrs));
    g_periph_hits.store(0, std::memory_order_relaxed);
    if (free_ema) {
        g_act_ema_active.store(0, std::memory_order_release);
        if (g_act_ema != nullptr) {
            delete[] g_act_ema;
            g_act_ema = nullptr;
        }
    } else if (g_act_ema != nullptr) {
        memset(g_act_ema, 0, static_cast<size_t>(MAX_LAYERS_V10) * MAX_EXPERTS_L * D_INTER);
    }
}

EXPORT_API void em_set_periphery_active(int active, int track_ema) {
    if (track_ema && g_act_ema == nullptr) {
        g_act_ema = new (std::nothrow) uint8_t[static_cast<size_t>(MAX_LAYERS_V10) * MAX_EXPERTS_L * D_INTER]();
    }
    g_act_ema_active.store((track_ema && g_act_ema != nullptr) ? 1 : 0, std::memory_order_release);
    g_periph_active.store(active ? 1 : 0, std::memory_order_release);
}

EXPORT_API int64_t em_get_periphery_hits() {
    return g_periph_hits.load(std::memory_order_relaxed);
}

EXPORT_API void em_reset_periphery_hits() {
    g_periph_hits.store(0, std::memory_order_relaxed);
}

EXPORT_API int em_compact_q3_to_k256(int layer_idx, int eid, const uint8_t* src_q3, uint8_t* dst_k256) {
    if (src_q3 == nullptr || dst_k256 == nullptr) return -1;
    const uint8_t* src_g = src_q3 + Q3_OFF_GATE;
    const uint8_t* src_u = src_q3 + Q3_OFF_UP;
    const uint8_t* src_d = src_q3 + Q3_OFF_DNT;
    const uint8_t* ema_row = (
        g_act_ema != nullptr
        && layer_idx >= 0 && layer_idx < MAX_LAYERS_V10
        && eid >= 0 && eid < MAX_EXPERTS_L
    ) ? (g_act_ema + (static_cast<size_t>(layer_idx) * MAX_EXPERTS_L + static_cast<size_t>(eid)) * D_INTER) : nullptr;

    uint8_t max_ema = 0;
    if (ema_row != nullptr) {
        for (int r = 0; r < D_INTER; ++r) {
            if (ema_row[r] > max_ema) max_ema = ema_row[r];
        }
    }
    const bool use_ema = (max_ema > 0);
    auto row_scale_sum = [](const uint8_t* row) -> float {
        float s = 0.0f;
        for (int g = 0; g < N_GRP64; g += 4) {
            float sc = 0.0f, mn = 0.0f;
            load_f16_pair_hw(row + static_cast<size_t>(g) * Q3_GRP_BYTES, sc, mn);
            s += fabsf(sc);
        }
        return s + 1e-6f;
    };

    float scores[D_INTER];
    uint16_t order[D_INTER];
    for (int r = 0; r < D_INTER; ++r) {
        order[r] = static_cast<uint16_t>(r);
        const float ds = row_scale_sum(src_d + static_cast<size_t>(r) * Q3_ROW_BYTES);
        if (use_ema) {
            scores[r] = (static_cast<float>(ema_row[r]) + 0.05f) * ds;
        } else {
            const float gs = row_scale_sum(src_g + static_cast<size_t>(r) * Q3_ROW_BYTES);
            const float us = row_scale_sum(src_u + static_cast<size_t>(r) * Q3_ROW_BYTES);
            scores[r] = gs * us * ds;
        }
    }
    std::nth_element(order, order + Q3_K256_INTER, order + D_INTER, [&](uint16_t a, uint16_t b) {
        return scores[a] > scores[b];
    });
    std::sort(order, order + Q3_K256_INTER);

    uint8_t* dst_g = dst_k256 + Q3_K256_OFF_GATE;
    uint8_t* dst_u = dst_k256 + Q3_K256_OFF_UP;
    uint8_t* dst_d = dst_k256 + Q3_K256_OFF_DNT;
    for (int i = 0; i < Q3_K256_INTER; ++i) {
        const size_t r_off = static_cast<size_t>(order[i]) * Q3_ROW_BYTES;
        const size_t d_off = static_cast<size_t>(i) * Q3_ROW_BYTES;
        memcpy(dst_g + d_off, src_g + r_off, Q3_ROW_BYTES);
        memcpy(dst_u + d_off, src_u + r_off, Q3_ROW_BYTES);
        memcpy(dst_d + d_off, src_d + r_off, Q3_ROW_BYTES);
    }
    return use_ema ? 1 : 0;
}

// Reentrant stateless transcoders (safe to invoke concurrently from Python ThreadPoolExecutor!)
EXPORT_API void em_transcode_mxfp4_to_q2_g64_st(const uint8_t* raw_mxfp4, uint8_t* dst_q2) {
    transcode_mxfp4_expert_st(raw_mxfp4, dst_q2, FMT_Q2_G64);
}

EXPORT_API void em_transcode_mxfp4_to_q3_g64_st(const uint8_t* raw_mxfp4, uint8_t* dst_q3) {
    transcode_mxfp4_expert_st(raw_mxfp4, dst_q3, FMT_Q3_G64);
}

EXPORT_API void em_repack_mxfp4_dn_t_inplace_st(uint8_t* raw_mxfp4) {
    repack_mxfp4_dn_t_inplace_st(raw_mxfp4);
}

EXPORT_API void em_repack_mxfp4_raw_to_exact_t_st(uint8_t* raw_mxfp4) {
    repack_mxfp4_raw_to_exact_t_inplace_st(raw_mxfp4);
}

EXPORT_API void em_repack_mxfp4_exact_t_to_raw_st(uint8_t* exact_t_mxfp4) {
    repack_mxfp4_exact_t_to_raw_inplace_st(exact_t_mxfp4);
}

EXPORT_API void em_repack_mxfp4_exact_t_batch_mt(const uint64_t* ptrs, int n, int to_exact_t) {
    get_v10_pool()->repack_mxfp4_exact_t_batch_mt(ptrs, n, to_exact_t);
}

EXPORT_API void em_transcode_mxfp4_batch_mt(
    const uint64_t* raw_ptrs, const uint64_t* dst_ptrs, const uint8_t* target_fmts, int n
) {
    get_v10_pool()->transcode_mxfp4_batch_mt(raw_ptrs, dst_ptrs, target_fmts, n);
}

EXPORT_API int em_sparse_s1_direct(
    int layer_idx, const void* x_ptr, int x_is_bf16,
    const int32_t* idx_i32_ptr, const float* sc_f32_ptr,
    int k_raw, int k_use, int is_hash, float routed_scaling_factor,
    float swiglu_limit, float beta_r_s1, float beta_r_s2,
    void* out_ptr, int out_is_bf16, int32_t* stats_out
) {
    return get_v10_pool()->run_s1_direct(
        layer_idx, x_ptr, x_is_bf16 != 0,
        idx_i32_ptr, sc_f32_ptr, k_raw, k_use, is_hash != 0, routed_scaling_factor,
        swiglu_limit, beta_r_s1, beta_r_s2,
        out_ptr, out_is_bf16 != 0, stats_out
    );
}

EXPORT_API void em_sparse_csr_sync(
    const void* x_ptr, int x_is_bf16, int S, int U,
    const uintptr_t* expert_ptrs, const uint8_t* expert_fmts,
    const int32_t* pair_offsets, const int32_t* pair_tok_ids, const float* pair_weights,
    float swiglu_limit, float beta_r_s1, float beta_r_s2,
    void* out_ptr, int out_is_bf16, int32_t* stats_out
) {
    get_v10_pool()->run_csr_sync(
        x_ptr, x_is_bf16 != 0, S, U,
        expert_ptrs, expert_fmts, pair_offsets, pair_tok_ids, pair_weights,
        swiglu_limit, beta_r_s1, beta_r_s2,
        out_ptr, out_is_bf16, stats_out
    );
}

// ============================================================================
// Module: NATIVE C++/CUDA 40-LAYER SINGLE-CALL ORCHESTRATOR ABI
// ============================================================================

EXPORT_API int em_init_cudart(const char* dll_path) {
#ifdef _WIN32
    if (g_cuda.ready) return 0;
    HMODULE h = LoadLibraryA(dll_path);
    if (!h) return -1;
    g_cuda.hmod = h;
    g_cuda.graph_launch      = reinterpret_cast<int(*)(void*, void*)>(GetProcAddress(h, "cudaGraphLaunch"));
    g_cuda.event_record      = reinterpret_cast<int(*)(void*, void*)>(GetProcAddress(h, "cudaEventRecord"));
    g_cuda.stream_wait_event = reinterpret_cast<int(*)(void*, void*, unsigned int)>(GetProcAddress(h, "cudaStreamWaitEvent"));
    g_cuda.stream_query      = reinterpret_cast<int(*)(void*)>(GetProcAddress(h, "cudaStreamQuery"));
    g_cuda.event_query       = reinterpret_cast<int(*)(void*)>(GetProcAddress(h, "cudaEventQuery"));
    g_cuda.event_sync        = reinterpret_cast<int(*)(void*)>(GetProcAddress(h, "cudaEventSynchronize"));
    g_cuda.stream_sync       = reinterpret_cast<int(*)(void*)>(GetProcAddress(h, "cudaStreamSynchronize"));
    g_cuda.memcpy_async      = reinterpret_cast<int(*)(void*, const void*, size_t, int, void*)>(GetProcAddress(h, "cudaMemcpyAsync"));
    if (!g_cuda.graph_launch || !g_cuda.event_record || !g_cuda.stream_wait_event ||
        !g_cuda.stream_query || !g_cuda.event_query || !g_cuda.event_sync ||
        !g_cuda.stream_sync || !g_cuda.memcpy_async) {
        return -2;
    }
    g_cuda.ready = true;
    return 0;
#else
    (void)dll_path;
    return -3;
#endif
}

EXPORT_API void em_set_plan_header(
    int n_segs,
    uint64_t def_stream, uint64_t sh_stream,
    uint64_t ev_d2h, uint64_t ev_sh_done, uint64_t ev_tail,
    uint64_t g_tail_exec,
    uint64_t x_host_ptr, uint64_t idx_host_ptr, uint64_t sc_host_ptr,
    uint64_t out_host_ptr, uint64_t mlp_gpu_ptr, uint64_t flag_host_ptr
) {
    if (n_segs < 0) n_segs = 0;
    if (n_segs > MAX_LAYERS_V10) n_segs = MAX_LAYERS_V10;
    g_plan.n_segs       = n_segs;
    g_plan.def_stream   = reinterpret_cast<void*>(static_cast<uintptr_t>(def_stream));
    g_plan.sh_stream    = reinterpret_cast<void*>(static_cast<uintptr_t>(sh_stream));
    g_plan.ev_d2h       = reinterpret_cast<void*>(static_cast<uintptr_t>(ev_d2h));
    g_plan.ev_sh_done   = reinterpret_cast<void*>(static_cast<uintptr_t>(ev_sh_done));
    g_plan.ev_tail      = reinterpret_cast<void*>(static_cast<uintptr_t>(ev_tail));
    g_plan.g_tail_exec  = reinterpret_cast<void*>(static_cast<uintptr_t>(g_tail_exec));
    g_plan.x_host_ptr   = reinterpret_cast<const void*>(static_cast<uintptr_t>(x_host_ptr));
    g_plan.idx_host_ptr = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(idx_host_ptr));
    g_plan.sc_host_ptr  = reinterpret_cast<const float*>(static_cast<uintptr_t>(sc_host_ptr));
    g_plan.out_host_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(out_host_ptr));
    g_plan.mlp_gpu_ptr  = reinterpret_cast<void*>(static_cast<uintptr_t>(mlp_gpu_ptr));
    g_plan.flag_host_ptr = reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(flag_host_ptr));
}

EXPORT_API void em_set_plan_segment(
    int seg_idx, int layer_idx, int is_hash, int k_raw, int k_min, int k_max,
    float r_scale, float swiglu_limit, float beta_r_s1, float beta_r_s2,
    uint64_t g_chain_exec, uint64_t g_shared_exec
) {
    if (seg_idx < 0 || seg_idx >= MAX_LAYERS_V10) return;
    V13SegmentDesc& s = g_plan.segs[seg_idx];
    s.layer_idx     = layer_idx;
    s.is_hash       = is_hash;
    s.seg_type      = SEG_NORMAL;
    s.k_raw         = k_raw;
    s.k_min         = k_min;
    s.k_max         = k_max;
    s.r_scale       = r_scale;
    s.swiglu_limit  = swiglu_limit;
    s.beta_r_s1     = beta_r_s1;
    s.beta_r_s2     = beta_r_s2;
    s.g_chain_exec  = reinterpret_cast<void*>(static_cast<uintptr_t>(g_chain_exec));
    s.g_shared_exec = reinterpret_cast<void*>(static_cast<uintptr_t>(g_shared_exec));
}

EXPORT_API void em_update_segment_params(
    int seg_idx, int k_min, int k_max, float beta_r_s1, float beta_r_s2
) {
    if (seg_idx < 0 || seg_idx >= MAX_LAYERS_V10) return;
    g_plan.segs[seg_idx].k_min     = k_min;
    g_plan.segs[seg_idx].k_max     = k_max;
    g_plan.segs[seg_idx].beta_r_s1 = beta_r_s1;
    g_plan.segs[seg_idx].beta_r_s2 = beta_r_s2;
}

static inline int64_t v13_qpc_now() {
#ifdef _WIN32
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return li.QuadPart;
#else
    return 0;
#endif
}

// Execute ALL segments `start_seg .. n_segs-1` + `g_tail` in ONE C++ call!
// Returns:
//   0         : complete success!
//   -(s + 1)  : cold expert cache miss at segment `s` (Python fetches & resumes with `start_seg=s, resume_cpu_first=1`)
//   < -1000   : CUDA runtime error code
EXPORT_API int em_run_all_segments_s1_legacy(
    int start_seg, int resume_cpu_first, int32_t token_seq,
    float adapt_tau, float adapt_r_min,
    int sync_mode, int h2d_mode, int sync_tail,
    double* out_timings_ms, int32_t* out_eff_k_pair
) {
    if (!g_cuda.ready || g_plan.n_segs <= 0) return -9999;
    PersistentV10Pool* pool = get_v10_pool();
    const bool do_prof = (out_timings_ms != nullptr);
    const double tick_to_ms = 1000.0 / static_cast<double>(pool->get_qpc_freq());

    int64_t t_all0 = do_prof ? v13_qpc_now() : 0;
    int64_t ticks_gpu_wait = 0;
    int64_t ticks_cpu = 0;
    int64_t ticks_h2d_post = 0;
    int64_t ticks_tail = 0;
    int64_t ticks_sh_exp = 0;

    int32_t eff_k_sum = 0;
    int32_t eff_k_cnt = 0;

    void* const def_s = g_plan.def_stream;
    void* const sh_s  = g_plan.sh_stream;
    void* const ev_d  = g_plan.ev_d2h;
    void* const ev_sh = g_plan.ev_sh_done;
    void* const ev_tl = g_plan.ev_tail;

    for (int s = start_seg; s < g_plan.n_segs; ++s) {
        const V13SegmentDesc& seg = g_plan.segs[s];

        if (!(s == start_seg && resume_cpu_first != 0)) {
            int64_t tg0 = do_prof ? v13_qpc_now() : 0;
            int rc = g_cuda.graph_launch(seg.g_chain_exec, def_s);
            if (rc != 0) return -10000 - rc;
            rc = g_cuda.event_record(ev_d, def_s);
            if (rc != 0) return -11000 - rc;
            rc = g_cuda.stream_wait_event(sh_s, ev_d, 0u);
            if (rc != 0) return -12000 - rc;
            rc = g_cuda.graph_launch(seg.g_shared_exec, sh_s);
            if (rc != 0) return -13000 - rc;
            rc = g_cuda.event_record(ev_sh, sh_s);
            if (rc != 0) return -14000 - rc;

            if (sync_mode == 0 && g_plan.flag_host_ptr != nullptr) {
                // WDDM batch doorbell kick + ultra-low-latency mapped host flag spin!
                (void)g_cuda.stream_query(def_s);
                volatile int32_t* fp = g_plan.flag_host_ptr + s;
                int spins = 0;
                while (*fp != token_seq) {
                    _mm_pause();
                    if (++spins > 4000000) {
                        rc = g_cuda.event_sync(ev_d);
                        if (rc != 0) return -15000 - rc;
                        break;
                    }
                }
                _mm_lfence();
            } else if (sync_mode == 1) {
                // WDDM batch doorbell kick + cudaEventQuery spin (100% CUDA-spec CE+SM ordered!)
                (void)g_cuda.stream_query(def_s);
                while (true) {
                    int qrc = g_cuda.event_query(ev_d);
                    if (qrc == 0) break;
                    if (qrc != 600) return -16000 - qrc;
                    _mm_pause();
                }
            } else {
                // Classic cudaEventSynchronize inside C++
                rc = g_cuda.event_sync(ev_d);
                if (rc != 0) return -17000 - rc;
            }
            if (do_prof) ticks_gpu_wait += (v13_qpc_now() - tg0);
        }

        const int k_use = (seg.is_hash != 0)
            ? seg.k_raw
            : _select_adaptive_k_c(g_plan.sc_host_ptr, seg.k_min, seg.k_max, adapt_tau, adapt_r_min);

        int64_t tc0 = do_prof ? v13_qpc_now() : 0;
        int cpu_rc = pool->run_s1_direct(
            seg.layer_idx, g_plan.x_host_ptr, true,
            g_plan.idx_host_ptr, g_plan.sc_host_ptr,
            seg.k_raw, k_use, seg.is_hash != 0, seg.r_scale,
            seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
            g_plan.out_host_ptr, true, nullptr
        );
        if (do_prof) ticks_cpu += (v13_qpc_now() - tc0);

        if (cpu_rc != 0) {
            if (out_eff_k_pair != nullptr) {
                out_eff_k_pair[0] += eff_k_sum;
                out_eff_k_pair[1] += eff_k_cnt;
            }
            if (do_prof) {
                out_timings_ms[0] += ticks_gpu_wait * tick_to_ms;
                out_timings_ms[1] += ticks_cpu * tick_to_ms;
                out_timings_ms[2] += ticks_h2d_post * tick_to_ms;
                out_timings_ms[3] += ticks_tail * tick_to_ms;
                out_timings_ms[4] += (v13_qpc_now() - t_all0) * tick_to_ms;
                out_timings_ms[5] += ticks_sh_exp * tick_to_ms;
            }
            return -(s + 1);
        }

        if (seg.is_hash == 0) {
            eff_k_sum += k_use;
            eff_k_cnt += 1;
        }

        // Flush CPU BF16 stores before next GPU H2D or Zero-Copy PCIe read!
        _mm_sfence();

        int64_t th0 = do_prof ? v13_qpc_now() : 0;
        if (do_prof) {
            int sq = g_cuda.event_query(ev_sh);
            if (sq == 600) {
                int64_t tse0 = v13_qpc_now();
                (void)g_cuda.event_sync(ev_sh);
                ticks_sh_exp += (v13_qpc_now() - tse0);
            }
        }
        if (h2d_mode == 0) {
            int rc = g_cuda.memcpy_async(g_plan.mlp_gpu_ptr, g_plan.out_host_ptr, static_cast<size_t>(D_HIDDEN) * 2u, 1, def_s);
            if (rc != 0) return -18000 - rc;
        }
        int wrc = g_cuda.stream_wait_event(def_s, ev_sh, 0u);
        if (wrc != 0) return -19000 - wrc;
        if (do_prof) ticks_h2d_post += (v13_qpc_now() - th0);
    }

    // Launch g_tail (last writeback + any trailing skipped layers + hc_head + norm + lm_head + argmax!)
    int64_t ttl0 = do_prof ? v13_qpc_now() : 0;
    if (g_plan.g_tail_exec != nullptr) {
        int rc = g_cuda.graph_launch(g_plan.g_tail_exec, def_s);
        if (rc != 0) return -20000 - rc;
        if (ev_tl != nullptr) {
            rc = g_cuda.event_record(ev_tl, def_s);
            if (rc != 0) return -21000 - rc;
        }
        (void)g_cuda.stream_query(def_s);
        if (sync_tail != 0) {
            if (ev_tl != nullptr && sync_mode <= 1) {
                while (true) {
                    int qrc = g_cuda.event_query(ev_tl);
                    if (qrc == 0) break;
                    if (qrc != 600) return -22000 - qrc;
                    _mm_pause();
                }
            } else if (ev_tl != nullptr) {
                rc = g_cuda.event_sync(ev_tl);
                if (rc != 0) return -23000 - rc;
            } else {
                rc = g_cuda.stream_sync(def_s);
                if (rc != 0) return -24000 - rc;
            }
        }
    }
    if (do_prof) {
        ticks_tail += (v13_qpc_now() - ttl0);
        out_timings_ms[0] += ticks_gpu_wait * tick_to_ms;
        out_timings_ms[1] += ticks_cpu * tick_to_ms;
        out_timings_ms[2] += ticks_h2d_post * tick_to_ms;
        out_timings_ms[3] += ticks_tail * tick_to_ms;
        out_timings_ms[4] += (v13_qpc_now() - t_all0) * tick_to_ms;
        out_timings_ms[5] += ticks_sh_exp * tick_to_ms;
    }
    if (out_eff_k_pair != nullptr) {
        out_eff_k_pair[0] += eff_k_sum;
        out_eff_k_pair[1] += eff_k_cnt;
    }
    return 0;
}

// ============================================================================
// V14 EXPORTS: Q2_G128 TRANSCODER, Q3->SOA UNPACKER, L3 PREFETCH, PARALLEL ATTN||MOE!
// ============================================================================

EXPORT_API void em_transcode_mxfp4_to_q2_g128_st(const uint8_t* raw_mxfp4, uint8_t* dst_q2_128) {
    transcode_mxfp4_to_q2_g128_st(raw_mxfp4, dst_q2_128);
}

EXPORT_API void em_unpack_q3_to_soa_st(
    const uint8_t* src_q3, uint16_t* dst_hdr, uint8_t* dst_pq2, uint16_t* dst_qh
) {
    unpack_q3_to_soa_st(src_q3, dst_hdr, dst_pq2, dst_qh);
}

EXPORT_API void em_set_segment_type(int seg_idx, int seg_type) {
    if (seg_idx >= 0 && seg_idx < MAX_LAYERS_V10) {
        g_plan.segs[seg_idx].seg_type = seg_type;
    }
}

EXPORT_API void em_set_hash_hints(
    const int32_t* h0, int k0, const int32_t* h1, int k1, const int32_t* h2, int k2
) {
    auto copy_h = [](int idx, const int32_t* src, int k) {
        int n = (src != nullptr && k > 0) ? std::min(k, 8) : 0;
        for (int i = 0; i < n; ++i) g_hash_hint_eids[idx][i] = src[i];
        g_hash_hint_k[idx] = n;
    };
    copy_h(0, h0, k0);
    copy_h(1, h1, k1);
    copy_h(2, h2, k2);
}

// ============================================================================
// V20 LIVE MID-SENTENCE ELASTIC LANE ROUTING (100% opt-in; default disabled!)
//   - Zero hard masking! Always enforces mandatory exact top-N (`1` or `2`) per layer.
//   - Fills remaining slots up to `max_k` from IN-RAM hits among `idx[req_n .. k_raw-1]`
//     so low-weight tail misses never stall on NVMe while true core experts hot-swap live!
// ============================================================================
struct V20ElasticConfig {
    int enabled;
    int min_k;
    int max_k;
    int32_t exact_top_n[MAX_LAYERS_V10];
    float mass_floor;
};
static V20ElasticConfig g_v20_elastic = { 0, 2, 4, {0}, 0.0f };

static int32_t g_v20_last_idx[MAX_LAYERS_V10][6];
static float   g_v20_last_sc[MAX_LAYERS_V10][6];
static int32_t g_v20_last_k[MAX_LAYERS_V10];
static float   g_v20_last_ram_mass[MAX_LAYERS_V10];
static int32_t g_v20_last_n_sel[MAX_LAYERS_V10];
static int32_t g_v20_last_skip_idx[MAX_LAYERS_V10][6];
static float   g_v20_last_skip_sc[MAX_LAYERS_V10][6];
static int32_t g_v20_last_skip_k[MAX_LAYERS_V10];

// ============================================================================
// ASYNC LOOKAHEAD NVMe EXPERT PREFETCHER (Zero-Training, Official Read-Only Gates)
//   - Predicts upcoming L+d (up to 6 horizons) missing experts via INT8 SIMD GEMV (~0.03 ms)
//     using the model's own read-only `mlp.gate.weight + e_score_correction_bias`,
//     optionally blended with a per-prompt routing corridor prior for far horizons (d >= 3).
//   - Supports BOTH:
//       (a) `.qbin` Q2_G64 / Q3_G64 disk cache (`em_init_lookahead_store`), AND
//       (b) 100% lossless direct-safetensors `FMT_MXFP4_RAW` (`em_init_lookahead_mxfp4_raw`)
//           reading all 6 MXFP4 tensor slices (18,800,640 B) directly via Windows OVERLAPPED ReadFile
//           into a sealed VirtualAlloc staging ring (zero Python GIL!).
//   - Drops stale jobs automatically; pins active slots during `run_s1_direct`;
//     100% OS RAM release on `em_shutdown_lookahead_store` / `em_shutdown`.
// ============================================================================
static constexpr int LA_MAX_SLOTS    = 96;
static constexpr int LA_Q_CAP        = 128;
static constexpr int LA_MAX_SHARDS   = 128;
static constexpr int LA_RAW_SLICES   = 6;
static constexpr int LA_MAX_HORIZONS = 6;
static constexpr int ILQ_MAX_SLOTS   = 6;
static constexpr int ILQ_ZC_FREE_CAP = 64;
static constexpr int ILQ_ZC_PROM_CAP = 256;
static constexpr int ILQ_NUM_FMTS    = 6;

// Exact 18,800,640 B contiguous MXFP4 expert layout matching shard_io.read_expert_mxfp4_into:
//   [0]=w1.weight, [1]=w3.weight, [2]=w1.scale, [3]=w3.scale, [4]=w2.weight, [5]=w2.scale
static constexpr size_t LA_RAW_SLICE_DST_OFF[LA_RAW_SLICES] = {
    0ULL, 5898240ULL, 11796480ULL, 12165120ULL, 12533760ULL, 18432000ULL
};
static constexpr size_t LA_RAW_SLICE_BYTES[LA_RAW_SLICES] = {
    5898240ULL, 5898240ULL, 368640ULL, 368640ULL, 5898240ULL, 368640ULL
};

struct LaSlot {
    int      layer     = -1;
    int      eid       = -1;
    int      state     = 0;     // 0=FREE, 1=LOADING, 2=READY
    int      pin_count = 0;
    uint8_t  fmt       = 0;
    uint64_t ptr       = 0ULL;
    uint64_t last_use  = 0ULL;
};

struct LaIoJob {
    uint64_t tok_id  = 0ULL;
    int      layer   = -1;
    int      eid     = -1;
    int      slot_id = -1;
};

struct IlqSlot {
    uint64_t ptr           = 0ULL;
    uint64_t fallback_ptr  = 0ULL;
    uint64_t raw_tmp_ptr   = 0ULL;
    uint8_t  fmt           = 0;
    bool     is_zc         = false;
    bool     needs_mt_tc   = false;
    bool     transient_raw = false;
    int      layer         = -1;
    int      eid           = -1;
    int      state         = 0; // 0=FREE, 1=LOADING, 2=READY, 3=ERROR
};

struct IlqJob {
    int     layer   = -1;
    int     eid     = -1;
    int     ilq_idx = -1;
    uint8_t fmt     = 0;
};

struct IlqZcPromoted {
    int32_t  layer = -1;
    int32_t  eid   = -1;
    uint8_t  fmt   = 0;
    uint64_t ptr   = 0ULL;
};

struct LookaheadNVMeEngine {
    std::mutex              mtx;
    std::condition_variable io_cv;
    std::condition_variable ready_cv;
    std::condition_variable ilq_done_cv;

    std::mutex              pred_mtx;
    std::condition_variable pred_cv;

    std::mutex              prior_mtx;

    bool initialized = false;
    bool stopping    = false;
    bool raw_mode    = false;
    bool raw_transcode_mode = false;
    std::atomic<int> enabled{0};

    // Sealed VirtualAlloc staging ring:
    //   - qbin mode: [0..n_q2-1] = Q2_G64, [n_q2..n_q2+n_q3-1] = Q3_G64
    //   - raw mode:  [0..n_raw_slots-1] = FMT_MXFP4_RAW (18,800,640 B each)
    uint8_t* slab_base   = nullptr;
    size_t   slab_bytes  = 0;
    int      n_q2_slots  = 0;
    int      n_q3_slots  = 0;
    int      n_raw_slots = 0;
    LaSlot   slots[LA_MAX_SLOTS];
    std::atomic<uint8_t> slot_pinned[LA_MAX_SLOTS];
    uint64_t clock_tick  = 0ULL;
    std::atomic<int16_t> slot_map[MAX_LAYERS_V10][MAX_EXPERTS_L];

    // Dedicated Intra-Layer Queue (Queue 2) slots + Zero-Copy Main RAM slab handoff
    IlqSlot       ilq_raw_slots[ILQ_MAX_SLOTS];
    IlqSlot       ilq_q2_slots[ILQ_MAX_SLOTS];
    IlqSlot       ilq_q3_slots[ILQ_MAX_SLOTS];
    uint64_t      ilq_raw_tmp[ILQ_MAX_SLOTS];
    IlqJob        ilq_q[ILQ_MAX_SLOTS];
    int           ilq_head  = 0;
    int           ilq_tail  = 0;
    int           ilq_count = 0;
    uint64_t      ilq_zc_free[ILQ_NUM_FMTS][ILQ_ZC_FREE_CAP];
    int           ilq_zc_free_n[ILQ_NUM_FMTS];
    IlqZcPromoted ilq_zc_prom[ILQ_ZC_PROM_CAP];
    int           ilq_zc_prom_n = 0;

    // Admission Filter for zero-disk MXFP4_RAW -> Q2/Q3 Main RAM promotion (~15 KB):
    // Default 1-hit immediate promotion prevents re-reading the same cold expert from NVMe across turns!
    uint8_t       miss_seen[NUM_LAYERS_V41][MAX_EXPERTS_L];
    int           promote_min_hits    = 1;
    int           la_promote_min_hits = 1;

    // Disk store metadata & overlapped handles (qbin mode)
#ifdef _WIN32
    HANDLE   layer_handles[MAX_LAYERS_V10];
    HANDLE   raw_shard_handles[LA_MAX_SHARDS];
#endif
    int      num_raw_shards = 0;
    uint8_t  layer_fmt[MAX_LAYERS_V10];
    uint64_t layer_stride[MAX_LAYERS_V10];
    uint8_t  disk_bitmap[MAX_LAYERS_V10 * MAX_EXPERTS_L];

    // Compact flat 6-slice offset table for direct-safetensors FMT_MXFP4_RAW mode (~900 KB)
    int16_t  raw_shard_idx[NUM_LAYERS_V41][MAX_EXPERTS_L][LA_RAW_SLICES];
    uint64_t raw_abs_off[NUM_LAYERS_V41][MAX_EXPERTS_L][LA_RAW_SLICES];

    // Quantized official read-only router gates (symmetric per-row INT8, ~79 MB total)
    int8_t*  gate_w[MAX_LAYERS_V10];
    float    gate_row_scale[MAX_LAYERS_V10][MAX_EXPERTS_L];
    float    gate_row_sum[MAX_LAYERS_V10][MAX_EXPERTS_L];
    float    gate_bias[MAX_LAYERS_V10][MAX_EXPERTS_L];
    bool     gate_ready[MAX_LAYERS_V10];

    // Optional per-prompt corridor prior [40][384] (~60 KB) for far-horizon (d >= 3) stabilization
    std::atomic<float> prior_alpha{0.0f};
    bool               has_prompt_prior = false;
    float              prompt_prior[NUM_LAYERS_V41][MAX_EXPERTS_L];

    // Tunable multi-horizon lookahead & budget (up to 6 horizons)
    int lead_d[LA_MAX_HORIZONS] = { 2, 3, 1, 0, 0, 0 };
    int pred_k[LA_MAX_HORIZONS] = { 6, 4, 2, 0, 0, 0 };
    int max_enq_per_layer       = 2;
    int n_io_threads            = 3;

    // Live token/layer progress for automatic stale-job cancellation
    std::atomic<uint64_t> cur_tok_id{0};
    std::atomic<int>      cur_layer{-1};
    std::atomic<uint64_t> staging_gen{0};

    // Latest-wins predictor mailbox
    uint64_t trig_gen      = 0ULL;
    uint64_t trig_tok_id   = 0ULL;
    int      trig_layer    = -1;
    bool     trig_is_start = false;
    uint16_t trig_x_bf16[D_HIDDEN];
    int32_t  trig_prev_edge[3][6];
    int32_t  trig_prev_edge_k[3];

    // Circular I/O job queue
    LaIoJob io_q[LA_Q_CAP];
    int     io_head  = 0;
    int     io_tail  = 0;
    int     io_count = 0;

    // Per-token per-layer enqueue cap (prevents multi-horizon over-prefetching of the same layer!)
    uint64_t layer_enq_tok[MAX_LAYERS_V10];
    int      layer_enq_cnt[MAX_LAYERS_V10];

    // Staging-hit promotion log (drained by Python at token end for zero-disk-I/O Main LRU promotion!)
    static constexpr int LA_HIT_LOG_CAP = 128;
    int32_t hit_log_li[LA_HIT_LOG_CAP];
    int32_t hit_log_eid[LA_HIT_LOG_CAP];
    int     hit_log_n = 0;

    // Background worker threads
    std::thread              pred_thread;
    std::vector<std::thread> io_threads;

    // Telemetry counters
    std::atomic<int64_t> stat_enqueued{0};
    std::atomic<int64_t> stat_completed{0};
    std::atomic<int64_t> stat_stale_dropped{0};
    std::atomic<int64_t> stat_hits_ready{0};
    std::atomic<int64_t> stat_hits_waited{0};
    std::atomic<int64_t> stat_evictions{0};
    std::atomic<int64_t> stat_io_errors{0};

    // Intra-Layer Queue (ILQ) telemetry counters
    std::atomic<int64_t> stat_ilq_layers{0};
    std::atomic<int64_t> stat_ilq_ram_experts{0};
    std::atomic<int64_t> stat_ilq_ssd_experts{0};
    std::atomic<int64_t> stat_ilq_la_waited{0};
    std::atomic<int64_t> stat_ilq_zc_promoted{0};
    std::atomic<int64_t> stat_ilq_io_errors{0};

    LookaheadNVMeEngine() {
        for (int i = 0; i < LA_MAX_SLOTS; ++i) {
            slot_pinned[i].store(0, std::memory_order_relaxed);
        }
        for (int f = 0; f < ILQ_NUM_FMTS; ++f) {
            ilq_zc_free_n[f] = 0;
        }
        for (int i = 0; i < ILQ_MAX_SLOTS; ++i) {
            ilq_raw_tmp[i] = 0ULL;
        }
        memset(miss_seen, 0, sizeof(miss_seen));
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
#ifdef _WIN32
            layer_handles[li] = INVALID_HANDLE_VALUE;
#endif
            layer_fmt[li]    = 0;
            layer_stride[li] = 0ULL;
            gate_w[li]       = nullptr;
            gate_ready[li]   = false;
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                slot_map[li][e].store(-1, std::memory_order_relaxed);
                gate_row_scale[li][e] = 0.0f;
                gate_row_sum[li][e]   = 0.0f;
                gate_bias[li][e]      = 0.0f;
            }
        }
#ifdef _WIN32
        for (int s = 0; s < LA_MAX_SHARDS; ++s) {
            raw_shard_handles[s] = INVALID_HANDLE_VALUE;
        }
#endif
        for (int li = 0; li < NUM_LAYERS_V41; ++li) {
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                prompt_prior[li][e] = 0.0f;
                for (int sl = 0; sl < LA_RAW_SLICES; ++sl) {
                    raw_shard_idx[li][e][sl] = -1;
                    raw_abs_off[li][e][sl]   = 0ULL;
                }
            }
        }
        memset(disk_bitmap, 0, sizeof(disk_bitmap));
        memset(trig_prev_edge_k, 0, sizeof(trig_prev_edge_k));
        memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
        memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));
    }

#ifdef _WIN32
    static inline bool read_exact_overlapped(
        HANDLE h, uint64_t base_off, uint8_t* dst, size_t total_bytes, HANDLE hEvent
    ) {
        if (h == INVALID_HANDLE_VALUE || dst == nullptr || hEvent == nullptr) return false;
        size_t done = 0;
        while (done < total_bytes) {
            const size_t rem = total_bytes - done;
            const DWORD to_read = (rem > 0x7FFFF000ULL) ? 0x7FFFF000UL : static_cast<DWORD>(rem);
            const uint64_t cur_off = base_off + static_cast<uint64_t>(done);
            OVERLAPPED ov;
            memset(&ov, 0, sizeof(ov));
            ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
            ResetEvent(hEvent);
            ov.hEvent = hEvent;
            DWORD nread = 0;
            BOOL r = ReadFile(h, dst + done, to_read, &nread, &ov);
            if (!r) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    r = GetOverlappedResult(h, &ov, &nread, TRUE);
                }
            }
            if (!r || nread == 0) return false;
            done += static_cast<size_t>(nread);
        }
        return true;
    }

    inline bool sort_raw_slices(int li, int eid, int order[LA_RAW_SLICES]) const {
        for (int s = 0; s < LA_RAW_SLICES; ++s) {
            order[s] = s;
            const int16_t si = raw_shard_idx[li][eid][s];
            if (si < 0 || si >= num_raw_shards || raw_shard_handles[si] == INVALID_HANDLE_VALUE) {
                return false;
            }
        }
        // Insertion sort 6 slices into ascending (shard_idx, abs_off) order for sequential NVMe locality
        for (int i = 1; i < LA_RAW_SLICES; ++i) {
            const int key = order[i];
            const int16_t k_si = raw_shard_idx[li][eid][key];
            const uint64_t k_off = raw_abs_off[li][eid][key];
            int j = i - 1;
            while (j >= 0) {
                const int16_t j_si = raw_shard_idx[li][eid][order[j]];
                const uint64_t j_off = raw_abs_off[li][eid][order[j]];
                if (j_si > k_si || (j_si == k_si && j_off > k_off)) {
                    order[j + 1] = order[j];
                    --j;
                } else {
                    break;
                }
            }
            order[j + 1] = key;
        }
        return true;
    }
#endif

    static inline void quantize_bf16_to_u8_127(
        const uint16_t* x_bf16, uint8_t* x_u8, float& out_sc, float& out_min
    ) {
        float x_f32[D_HIDDEN];
        float mn = 1.0e30f, mx = -1.0e30f;
        for (int i = 0; i < D_HIDDEN; ++i) {
            float v = bf16_to_f32(x_bf16[i]);
            x_f32[i] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float span = mx - mn;
        if (span < 1.0e-7f) {
            memset(x_u8, 0, D_HIDDEN);
            out_sc = 0.0f;
            out_min = mn;
            return;
        }
        float inv_sc = 127.0f / span;
        out_sc = span / 127.0f;
        out_min = mn;
        for (int i = 0; i < D_HIDDEN; ++i) {
            int q = static_cast<int>((x_f32[i] - mn) * inv_sc + 0.5f);
            if (q < 0) q = 0;
            if (q > 127) q = 127;
            x_u8[i] = static_cast<uint8_t>(q);
        }
    }

    void score_gate_int8(int li, const uint8_t* x_u8, float x_sc, float x_min, float* out_scores) const {
        const int8_t* W = gate_w[li];
        const float* rsc = gate_row_scale[li];
        const float* rsm = gate_row_sum[li];
        const float* bia = gate_bias[li];
#if defined(USE_AVX512)
        const __m512i ones16 = _mm512_set1_epi16(1);
        for (int e = 0; e < MAX_EXPERTS_L; ++e) {
            const int8_t* row = W + static_cast<size_t>(e) * D_HIDDEN;
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            for (int k = 0; k < D_HIDDEN; k += 128) {
                __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_u8 + k));
                __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + k));
                __m512i p0 = _mm512_maddubs_epi16(x0, w0);
                acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(p0, ones16));

                __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_u8 + k + 64));
                __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + k + 64));
                __m512i p1 = _mm512_maddubs_epi16(x1, w1);
                acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(p1, ones16));
            }
            int32_t dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
            float logit = rsc[e] * (x_sc * static_cast<float>(dot) + x_min * rsm[e]);
            float sp = (logit > 20.0f) ? logit : ((logit < -20.0f) ? expf(logit) : log1pf(expf(logit)));
            out_scores[e] = sqrtf(sp) + bia[e];
        }
#else
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int e = 0; e < MAX_EXPERTS_L; ++e) {
            const int8_t* row = W + static_cast<size_t>(e) * D_HIDDEN;
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            for (int k = 0; k < D_HIDDEN; k += 64) {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_u8 + k));
                __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
                __m256i p0 = _mm256_maddubs_epi16(x0, w0);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));

                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_u8 + k + 32));
                __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k + 32));
                __m256i p1 = _mm256_maddubs_epi16(x1, w1);
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones16));
            }
            __m256i sum = _mm256_add_epi32(acc0, acc1);
            __m128i lo  = _mm256_castsi256_si128(sum);
            __m128i hi  = _mm256_extracti128_si256(sum, 1);
            __m128i s   = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            int32_t dot = _mm_cvtsi128_si32(s);
            float logit = rsc[e] * (x_sc * static_cast<float>(dot) + x_min * rsm[e]);
            float sp = (logit > 20.0f) ? logit : ((logit < -20.0f) ? expf(logit) : log1pf(expf(logit)));
            out_scores[e] = sqrtf(sp) + bia[e];
        }
#endif
    }

    int claim_slot_locked(int li, int eid, uint8_t fmt) {
        int16_t cur = slot_map[li][eid].load(std::memory_order_relaxed);
        if (cur >= 0) {
            slots[cur].last_use = ++clock_tick;
            return -1; // already LOADING or READY
        }
        int lo = 0, hi = 0;
        if (fmt == FMT_MXFP4_RAW) {
            if (n_raw_slots <= 0) return -1;
            lo = n_q2_slots + n_q3_slots;
            hi = lo + n_raw_slots;
        } else if (fmt == FMT_Q2_G64) {
            if (n_q2_slots <= 0) return -1;
            lo = 0;
            hi = n_q2_slots;
        } else if (fmt == FMT_Q3_G64) {
            if (n_q3_slots <= 0) return -1;
            lo = n_q2_slots;
            hi = n_q2_slots + n_q3_slots;
        } else {
            return -1;
        }
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int i = lo; i < hi; ++i) {
            const LaSlot& s = slots[i];
            if (s.state == 0 && s.pin_count == 0) {
                best = i;
                break;
            }
            if (s.state == 2 && s.pin_count == 0 && s.last_use < best_tick) {
                best_tick = s.last_use;
                best = i;
            }
        }
        if (best < 0) return -1;
        LaSlot& dst = slots[best];
        if (dst.state == 2 && dst.layer >= 0 && dst.eid >= 0) {
            slot_map[dst.layer][dst.eid].store(-1, std::memory_order_release);
            stat_evictions.fetch_add(1, std::memory_order_relaxed);
        }
        dst.layer     = li;
        dst.eid       = eid;
        dst.fmt       = fmt;
        dst.state     = 1; // LOADING
        dst.pin_count = 0;
        slot_pinned[best].store(0, std::memory_order_release);
        dst.last_use  = ++clock_tick;
        slot_map[li][eid].store(static_cast<int16_t>(best), std::memory_order_release);
        return best;
    }

    void enqueue_missing_candidates(uint64_t tok_id, int tgt, const int* cands, int n_cand, int max_enq) {
        if (tgt < 0 || tgt >= NUM_LAYERS_V41) return;
#ifdef _WIN32
        if (!raw_mode && layer_handles[tgt] == INVALID_HANDLE_VALUE && !(raw_transcode_mode && num_raw_shards > 0)) return;
        if (raw_mode && num_raw_shards <= 0) return;
#else
        return;
#endif
        const uint8_t l_fmt = layer_fmt[tgt];
        if (l_fmt != FMT_Q2_G64 && l_fmt != FMT_Q3_G64 && l_fmt != FMT_MXFP4_RAW) return;

        if (layer_enq_tok[tgt] != tok_id) {
            layer_enq_tok[tgt] = tok_id;
            layer_enq_cnt[tgt] = 0;
        }
        if (layer_enq_cnt[tgt] >= max_enq) return;

        const int q_cap = raw_mode
            ? std::min(LA_Q_CAP - 1, std::max(12, n_raw_slots / 2))
            : ((n_raw_slots > 0) ? 4 : 6);

        for (int i = 0; i < n_cand && layer_enq_cnt[tgt] < max_enq; ++i) {
            const int e = cands[i];
            if (e < 0 || e >= MAX_EXPERTS_L) continue;
            const uint8_t bm_v = disk_bitmap[tgt * MAX_EXPERTS_L + e];
            if (bm_v == 0u) continue;
            // Fast zero-transcode reads ONLY:
            //   - bm_v == 1u: pre-folded .qbin -> native Q2/Q3 staging slot
            //   - bm_v == 2u: direct-safetensors -> FMT_MXFP4_RAW staging slot (0% CPU transcode!)
            uint8_t slot_fmt = l_fmt;
            if (!raw_mode) {
                if (bm_v == 1u) {
                    slot_fmt = l_fmt;
                } else if (bm_v == 2u && n_raw_slots > 0) {
                    slot_fmt = FMT_MXFP4_RAW;
                } else {
                    continue;
                }
            }
            if (g_gpu_hub_active.load(std::memory_order_relaxed) != 0 && g_gpu_hub_mask[tgt][e] != 0) continue;
            if (g_expert_ptrs[tgt][e] != 0ULL) continue; // already in main RAM!
            if (slot_map[tgt][e].load(std::memory_order_acquire) >= 0) continue; // already LOADING/READY!

            std::unique_lock<std::mutex> lk(mtx);
            if (stopping || enabled.load(std::memory_order_relaxed) == 0) return;
            uint64_t ct = cur_tok_id.load(std::memory_order_acquire);
            int cl = cur_layer.load(std::memory_order_acquire);
            if (tok_id < ct || (tok_id == ct && tgt <= cl)) return; // already passed!
            // Queue depth cap prevents NVMe head-of-line blocking & DDR5 DMA flooding
            if (io_count >= q_cap) return;
            if (g_expert_ptrs[tgt][e] != 0ULL) continue;

            int sid = claim_slot_locked(tgt, e, slot_fmt);
            if (sid >= 0) {
                io_q[io_tail] = { tok_id, tgt, e, sid };
                io_tail = (io_tail + 1) % LA_Q_CAP;
                ++io_count;
                stat_enqueued.fetch_add(1, std::memory_order_relaxed);
                ++layer_enq_cnt[tgt];
                lk.unlock();
                io_cv.notify_one();
            }
        }
    }

    void predictor_loop() {
#ifdef _WIN32
        // Keep predictor strictly below NORMAL so it can NEVER preempt tid=0 inside PersistentV10Pool barriers!
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
        uint64_t seen_gen = 0ULL;
        uint64_t seen_stg = staging_gen.load(std::memory_order_acquire);
        uint16_t local_x[D_HIDDEN];
        uint8_t  x_u8[D_HIDDEN];
        float    scores[MAX_EXPERTS_L];
        int      local_prev_edge[3][6];
        int      local_prev_edge_k[3];
        int      local_lead_d[LA_MAX_HORIZONS];
        int      local_pred_k[LA_MAX_HORIZONS];
        int      local_max_enq = 2;

        while (true) {
            uint64_t tok_id = 0ULL;
            int src_li = -1;
            bool is_start = false;
            {
                std::unique_lock<std::mutex> lk(pred_mtx);
                pred_cv.wait(lk, [&]() { return stopping || trig_gen != seen_gen; });
                if (stopping) break;
                seen_gen      = trig_gen;
                tok_id        = trig_tok_id;
                src_li        = trig_layer;
                is_start      = trig_is_start;
                local_max_enq = max_enq_per_layer;
                memcpy(local_lead_d, lead_d, sizeof(local_lead_d));
                memcpy(local_pred_k, pred_k, sizeof(local_pred_k));
                if (is_start) {
                    memcpy(local_prev_edge, trig_prev_edge, sizeof(local_prev_edge));
                    memcpy(local_prev_edge_k, trig_prev_edge_k, sizeof(local_prev_edge_k));
                } else {
                    memcpy(local_x, trig_x_bf16, sizeof(local_x));
                }
            }
            if (enabled.load(std::memory_order_acquire) == 0) continue;

            uint64_t cur_stg = staging_gen.load(std::memory_order_acquire);
            if (cur_stg != seen_stg) {
                seen_stg = cur_stg;
                memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
                memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));
            }

            if (is_start) {
                // Warm L0, L1, L2 using previous token's active experts at token start (V4.1: 0 hash layers)
                for (int idx = 0; idx < 3; ++idx) {
                    int tgt = idx;
                    int nk = local_prev_edge_k[idx];
                    if (nk > 0) {
                        enqueue_missing_candidates(tok_id, tgt, local_prev_edge[idx], nk, local_max_enq);
                    }
                }
                continue;
            }

            float x_sc = 0.0f, x_min = 0.0f;
            quantize_bf16_to_u8_127(local_x, x_u8, x_sc, x_min);

            const float p_alpha = prior_alpha.load(std::memory_order_acquire);
            for (int h = 0; h < LA_MAX_HORIZONS; ++h) {
                int d = local_lead_d[h];
                int pk = local_pred_k[h];
                if (d <= 0 || pk <= 0) continue;
                int tgt = src_li + d;
                if (tgt < 0 || tgt >= NUM_LAYERS_V41) continue;
                if (!gate_ready[tgt] || gate_w[tgt] == nullptr) continue;

                // Skip if main thread already caught up!
                uint64_t ct = cur_tok_id.load(std::memory_order_acquire);
                int cl = cur_layer.load(std::memory_order_acquire);
                if (tok_id < ct || (tok_id == ct && tgt <= cl)) continue;

                score_gate_int8(tgt, x_u8, x_sc, x_min, scores);

                // Optional per-prompt corridor prior blend for far horizons (d >= 3); zero overhead when alpha <= 0
                if (p_alpha > 0.0f && d >= 3) {
                    std::lock_guard<std::mutex> plk(prior_mtx);
                    if (has_prompt_prior) {
                        const float* pr = prompt_prior[tgt];
                        for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                            scores[e] += p_alpha * pr[e];
                        }
                    }
                }

                // Elastic-aware surgical miss filter:
                // Only prefetch experts that will ACTUALLY trigger a mandatory Step-1 or Step-2.5 mass_floor miss!
                // If predicted Top-K resident (RAM + GPU-hub + staging) mass ALREADY covers req_n & mass_floor,
                // enqueue ZERO experts so NVMe & DDR5 bandwidth stay 100% clean!
                int top_e[12];
                float top_s[12];
                int k_lim = (pk > 12) ? 12 : pk;
                const bool is_el = (g_v20_elastic.enabled != 0);
                int req_n = 0;
                if (is_el) {
                    req_n = static_cast<int>(g_v20_elastic.exact_top_n[tgt]);
                    if (req_n < 0) req_n = 0;
                    if (req_n == 0 && g_v20_elastic.min_k == 0 && g_v20_elastic.mass_floor <= 0.0f) {
                        continue; // 0-SSD-miss fast pass: skip cold NVMe prefetch on this layer
                    }
                    int cand_k = (g_v20_elastic.max_k > 0 && g_v20_elastic.max_k <= 6) ? g_v20_elastic.max_k : 4;
                    if (k_lim < cand_k) k_lim = cand_k;
                    if (k_lim > cand_k) k_lim = cand_k;
                }
                if (k_lim <= 0) continue;
                int n_top = 0;
                for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                    float sc = scores[e];
                    if (n_top < k_lim || sc > top_s[n_top - 1]) {
                        int pos = n_top;
                        if (pos == k_lim) --pos; else ++n_top;
                        while (pos > 0 && sc > top_s[pos - 1]) {
                            top_s[pos] = top_s[pos - 1];
                            top_e[pos] = top_e[pos - 1];
                            --pos;
                        }
                        top_s[pos] = sc;
                        top_e[pos] = e;
                    }
                }
                if (is_el) {
                    const bool hub_on_p = (g_gpu_hub_active.load(std::memory_order_relaxed) != 0);
                    int   need_e[6];
                    int   n_need = 0;
                    float pred_denom = 1e-20f;
                    float pred_res   = 0.0f;
                    bool  covered[12] = {false};
                    for (int j = 0; j < n_top; ++j) {
                        const int e = top_e[j];
                        const float s_val = (top_s[j] > 0.0f) ? top_s[j] : 0.0f;
                        pred_denom += s_val;
                        const bool is_in = (hub_on_p && g_gpu_hub_mask[tgt][e] != 0)
                            || (g_expert_ptrs[tgt][e] != 0ULL)
                            || (slot_map[tgt][e].load(std::memory_order_acquire) >= 0);
                        if (is_in) {
                            covered[j] = true;
                            pred_res += s_val;
                        }
                    }
                    // 1) Mandatory req_n experts missing from RAM/GPU/staging
                    for (int j = 0; j < req_n && j < n_top && n_need < local_max_enq; ++j) {
                        if (!covered[j]) {
                            need_e[n_need++] = top_e[j];
                            covered[j] = true;
                            pred_res += (top_s[j] > 0.0f) ? top_s[j] : 0.0f;
                        }
                    }
                    // 2) Mass-floor gap: ONLY enqueue if predicted resident mass is strictly below mass_floor!
                    const float mf = g_v20_elastic.mass_floor;
                    if (mf > 0.0f && (pred_res / pred_denom) < mf) {
                        for (int j = req_n; j < n_top && n_need < local_max_enq && (pred_res / pred_denom) < mf; ++j) {
                            if (!covered[j]) {
                                need_e[n_need++] = top_e[j];
                                covered[j] = true;
                                pred_res += (top_s[j] > 0.0f) ? top_s[j] : 0.0f;
                            }
                        }
                    }
                    if (n_need > 0) {
                        enqueue_missing_candidates(tok_id, tgt, need_e, n_need, local_max_enq);
                    }
                } else {
                    enqueue_missing_candidates(tok_id, tgt, top_e, n_top, local_max_enq);
                }
            }
        }
    }

    inline IlqSlot* get_ilq_slot(uint8_t fmt, int idx) {
        if (idx < 0 || idx >= ILQ_MAX_SLOTS) return nullptr;
        if (fmt == FMT_MXFP4_RAW) return &ilq_raw_slots[idx];
        if (fmt == FMT_Q2_G64)    return &ilq_q2_slots[idx];
        if (fmt == FMT_Q3_G64)    return &ilq_q3_slots[idx];
        return nullptr;
    }

    inline void log_hit_locked(int li, int eid) {
        if (hit_log_n >= LA_HIT_LOG_CAP) return;
        for (int q = 0; q < hit_log_n; ++q) {
            if (hit_log_li[q] == li && hit_log_eid[q] == eid) return;
        }
        hit_log_li[hit_log_n]  = li;
        hit_log_eid[hit_log_n] = eid;
        ++hit_log_n;
    }

    inline void maybe_log_hit_locked(int li, int eid, uint8_t slot_fmt) {
        if (li < 0 || li >= NUM_LAYERS_V41 || eid < 0 || eid >= MAX_EXPERTS_L) return;
        if (raw_mode || slot_fmt == layer_fmt[li]) {
            log_hit_locked(li, eid);
            return;
        }
        uint8_t prev = miss_seen[li][eid];
        uint8_t cur  = (prev < 255u) ? static_cast<uint8_t>(prev + 1u) : 255u;
        miss_seen[li][eid] = cur;
        if (static_cast<int>(cur) >= la_promote_min_hits) {
            log_hit_locked(li, eid);
        }
    }

#ifdef _WIN32
    int read_mxfp4_raw_sync_with_events(
        int li, int eid, uint8_t* dst_buf, HANDLE hEvents[LA_RAW_SLICES]
    ) const {
        if (!initialized || (!raw_mode && !raw_transcode_mode)) return -2;
        if (li < 0 || li >= NUM_LAYERS_V41 || eid < 0 || eid >= MAX_EXPERTS_L || dst_buf == nullptr) return -3;

        int order[LA_RAW_SLICES];
        if (!sort_raw_slices(li, eid, order)) return -4;

        OVERLAPPED ovs[LA_RAW_SLICES];
        HANDLE     hs[LA_RAW_SLICES];
        DWORD      got[LA_RAW_SLICES];
        bool       pending[LA_RAW_SLICES];
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            if (hEvents[i] == nullptr) return -5;
            ResetEvent(hEvents[i]);
            memset(&ovs[i], 0, sizeof(OVERLAPPED));
            hs[i]      = INVALID_HANDLE_VALUE;
            got[i]     = 0;
            pending[i] = false;
        }

        // Issue all 6 overlapped slice reads concurrently (QD=6 even on a single thread)
        bool ok = true;
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            const int s = order[i];
            HANDLE h = raw_shard_handles[raw_shard_idx[li][eid][s]];
            const uint64_t off = raw_abs_off[li][eid][s];
            uint8_t* dst = dst_buf + LA_RAW_SLICE_DST_OFF[s];
            const DWORD req = static_cast<DWORD>(LA_RAW_SLICE_BYTES[s]);

            hs[i]             = h;
            ovs[i].Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
            ovs[i].hEvent     = hEvents[i];

            DWORD nread = 0;
            BOOL r = ReadFile(h, dst, req, &nread, &ovs[i]);
            if (r) {
                got[i] = nread;
            } else {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    pending[i] = true;
                } else {
                    ok = false;
                    break;
                }
            }
        }

        // Always reap every pending OVERLAPPED op before returning (stack lifetime safety)
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            if (pending[i]) {
                DWORD nread = 0;
                BOOL r = GetOverlappedResult(hs[i], &ovs[i], &nread, TRUE);
                if (!r) {
                    ok = false;
                } else {
                    got[i] = nread;
                }
            }
        }

        // Finish any partial read so zero short reads are possible
        if (ok) {
            for (int i = 0; i < LA_RAW_SLICES; ++i) {
                const int s = order[i];
                const size_t total_b = LA_RAW_SLICE_BYTES[s];
                if (static_cast<size_t>(got[i]) < total_b) {
                    const uint64_t rem_off = raw_abs_off[li][eid][s] + static_cast<uint64_t>(got[i]);
                    uint8_t* rem_dst = dst_buf + LA_RAW_SLICE_DST_OFF[s] + static_cast<size_t>(got[i]);
                    if (!read_exact_overlapped(hs[i], rem_off, rem_dst, total_b - static_cast<size_t>(got[i]), hEvents[i])) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        return ok ? 0 : -6;
    }

    inline bool execute_ilq_read(
        int li, int eid, uint8_t* dst, uint8_t* slot_raw_tmp, bool& out_needs_mt_tc,
        HANDLE hEvent, HANDLE hSliceEvents[LA_RAW_SLICES]
    ) const {
        out_needs_mt_tc = false;
        if (dst == nullptr || li < 0 || li >= NUM_LAYERS_V41 || eid < 0 || eid >= MAX_EXPERTS_L) return false;
        if (raw_mode) {
            return read_mxfp4_raw_sync_with_events(li, eid, dst, hSliceEvents) == 0;
        }
        HANDLE h = layer_handles[li];
        uint64_t stride = layer_stride[li];
        if (h != INVALID_HANDLE_VALUE && stride > 0ULL && disk_bitmap[li * MAX_EXPERTS_L + eid] == 1u) {
            uint64_t base_off = static_cast<uint64_t>(eid) * stride;
            return read_exact_overlapped(h, base_off, dst, static_cast<size_t>(stride), hEvent);
        }
        if (raw_transcode_mode && slot_raw_tmp != nullptr && num_raw_shards > 0) {
            // Pure overlapped NVMe read ONLY on I/O thread (~3.5 ms, 0% CPU interference with Queue 1!);
            // PersistentV10Pool runs 12-thread MT SIMD transcode (~7.5 ms) immediately in ilq_wait_batch!
            if (read_mxfp4_raw_sync_with_events(li, eid, slot_raw_tmp, hSliceEvents) != 0) return false;
            out_needs_mt_tc = true;
            return true;
        }
        return false;
    }
#endif

    void io_worker_loop() {
#ifdef _WIN32
        // Keep NVMe I/O workers (4 threads) at default THREAD_PRIORITY_NORMAL:
        // During Queue 1 (active_nt=12 -> 11 ABOVE_NORMAL + tid=0 NORMAL + 4 I/O NORMAL = 16 CPUs),
        // there is zero oversubscription, zero spin-barrier preemption, and zero OS starvation!
        HANDLE hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE hSliceEvents[LA_RAW_SLICES];
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            hSliceEvents[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        }
        while (true) {
            bool is_urgent = false;
            IlqJob ujob;
            uint8_t* u_dst = nullptr;
            uint8_t* u_raw_tmp = nullptr;
            LaIoJob job;
            uint8_t* job_dst = nullptr;
            uint8_t  job_fmt = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                io_cv.wait(lk, [&]() { return stopping || ilq_count > 0 || io_count > 0; });
                if (stopping) break;
                if (ilq_count > 0) {
                    is_urgent = true;
                    ujob = ilq_q[ilq_head];
                    ilq_head = (ilq_head + 1) % ILQ_MAX_SLOTS;
                    --ilq_count;
                    IlqSlot* sl = get_ilq_slot(ujob.fmt, ujob.ilq_idx);
                    u_dst     = (sl != nullptr) ? reinterpret_cast<uint8_t*>(sl->ptr) : nullptr;
                    u_raw_tmp = (sl != nullptr) ? reinterpret_cast<uint8_t*>(sl->raw_tmp_ptr) : nullptr;
                } else {
                    job = io_q[io_head];
                    io_head = (io_head + 1) % LA_Q_CAP;
                    --io_count;
                    job_dst = reinterpret_cast<uint8_t*>(slots[job.slot_id].ptr);
                    job_fmt = slots[job.slot_id].fmt;
                }
            }

            if (is_urgent) {
                bool needs_tc = false;
                bool ok = execute_ilq_read(
                    ujob.layer, ujob.eid, u_dst, u_raw_tmp, needs_tc, hEvent, hSliceEvents
                );
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    IlqSlot* sl = get_ilq_slot(ujob.fmt, ujob.ilq_idx);
                    if (sl != nullptr && sl->state == 1 && sl->layer == ujob.layer && sl->eid == ujob.eid) {
                        sl->needs_mt_tc = (ok && needs_tc && !sl->transient_raw);
                        sl->state = ok ? 2 : 3;
                        if (!ok) stat_ilq_io_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                ilq_done_cv.notify_all();
                continue;
            }

            // Stale-drop check BEFORE touching SSD (never drop a pinned slot!)
            uint64_t ct = cur_tok_id.load(std::memory_order_acquire);
            int cl = cur_layer.load(std::memory_order_acquire);
            bool stale = (job.tok_id < ct) || (job.tok_id == ct && job.layer < cl);
            if (stopping || (stale && slot_pinned[job.slot_id].load(std::memory_order_acquire) == 0)) {
                bool dropped = false;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    LaSlot& s = slots[job.slot_id];
                    if (stopping || s.pin_count == 0) {
                        if (s.state == 1 && s.layer == job.layer && s.eid == job.eid) {
                            slot_map[job.layer][job.eid].store(-1, std::memory_order_release);
                            s.layer = -1; s.eid = -1; s.state = 0;
                        }
                        dropped = true;
                    }
                }
                if (dropped) {
                    stat_stale_dropped.fetch_add(1, std::memory_order_relaxed);
                    ready_cv.notify_all();
                    continue;
                }
            }

            uint8_t* dst = job_dst;
            bool ok = (dst != nullptr && hEvent != nullptr);
            bool aborted_stale = false;

            if (ok && (raw_mode || job_fmt == FMT_MXFP4_RAW)) {
                // Concurrent QD=6 overlapped 6-slice MXFP4 read (~3.5-4.5 ms, 0% CPU transcode!)
                ok = (read_mxfp4_raw_sync_with_events(job.layer, job.eid, dst, hSliceEvents) == 0);
            } else if (ok) {
                HANDLE h = layer_handles[job.layer];
                uint64_t stride = layer_stride[job.layer];
                if (h != INVALID_HANDLE_VALUE && stride > 0ULL && disk_bitmap[job.layer * MAX_EXPERTS_L + job.eid] == 1u) {
                    uint64_t base_off = static_cast<uint64_t>(job.eid) * stride;
                    ok = read_exact_overlapped(h, base_off, dst, static_cast<size_t>(stride), hEvent);
                } else {
                    ok = false;
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                LaSlot& s = slots[job.slot_id];
                if (aborted_stale) {
                    if (s.state == 1 && s.layer == job.layer && s.eid == job.eid) {
                        slot_map[job.layer][job.eid].store(-1, std::memory_order_release);
                        s.layer = -1; s.eid = -1; s.state = 0;
                    }
                    stat_stale_dropped.fetch_add(1, std::memory_order_relaxed);
                } else if (ok && s.state == 1 && s.layer == job.layer && s.eid == job.eid) {
                    s.state    = 2; // READY!
                    s.last_use = ++clock_tick;
                    stat_completed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (s.layer == job.layer && s.eid == job.eid) {
                        slot_map[job.layer][job.eid].store(-1, std::memory_order_release);
                        s.layer = -1; s.eid = -1; s.state = 0;
                    }
                    stat_io_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            ready_cv.notify_all();
        }
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            if (hSliceEvents[i] != nullptr) CloseHandle(hSliceEvents[i]);
        }
        if (hEvent != nullptr) CloseHandle(hEvent);
#endif
    }

    int read_mxfp4_raw_sync(int li, int eid, uint8_t* dst_buf) const {
#ifndef _WIN32
        (void)li; (void)eid; (void)dst_buf;
        return -1;
#else
        HANDLE hEvents[LA_RAW_SLICES];
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            hEvents[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (hEvents[i] == nullptr) {
                for (int j = 0; j < i; ++j) CloseHandle(hEvents[j]);
                return -5;
            }
        }
        int rc = read_mxfp4_raw_sync_with_events(li, eid, dst_buf, hEvents);
        for (int i = 0; i < LA_RAW_SLICES; ++i) {
            CloseHandle(hEvents[i]);
        }
        return rc;
#endif
    }

    inline void submit_token_start(uint64_t tok_id, const int32_t prev_idx[MAX_LAYERS_V10][6], const int32_t prev_k[MAX_LAYERS_V10]) {
        if (!initialized || enabled.load(std::memory_order_relaxed) == 0) return;
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            trig_tok_id   = tok_id;
            trig_layer    = 0;
            trig_is_start = true;
            for (int i = 0; i < 3; ++i) {
                int nk = prev_k[i];
                if (nk < 0) nk = 0;
                if (nk > 6) nk = 6;
                trig_prev_edge_k[i] = nk;
                for (int j = 0; j < nk; ++j) trig_prev_edge[i][j] = prev_idx[i][j];
            }
            ++trig_gen;
        }
        pred_cv.notify_one();
    }

    inline void submit_layer_x(uint64_t tok_id, int src_li, const void* x_bf16_ptr) {
        if (!initialized || enabled.load(std::memory_order_relaxed) == 0 || x_bf16_ptr == nullptr) return;
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            trig_tok_id   = tok_id;
            trig_layer    = src_li;
            trig_is_start = false;
            memcpy(trig_x_bf16, x_bf16_ptr, D_HIDDEN * sizeof(uint16_t));
            ++trig_gen;
        }
        pred_cv.notify_one();
    }

    inline bool try_resolve(
        int li, int eid, bool wait_if_loading,
        uint64_t& out_ptr, uint8_t& out_fmt, int& out_slot_id,
        bool allow_promote = true
    ) {
        if (!initialized || enabled.load(std::memory_order_relaxed) == 0) return false;
        if (li < 0 || li >= MAX_LAYERS_V10 || eid < 0 || eid >= MAX_EXPERTS_L) return false;
        // Fast lock-free miss path (~2 ns!)
        if (slot_map[li][eid].load(std::memory_order_acquire) < 0) return false;

        std::unique_lock<std::mutex> lk(mtx);
        int16_t sid = slot_map[li][eid].load(std::memory_order_relaxed);
        if (sid < 0) return false;
        LaSlot& s = slots[sid];
        bool waited = false;
        if (s.state == 1) {
            if (!wait_if_loading) return false;
            waited = true;
            const int wait_ms = (raw_mode || n_raw_slots > 0) ? 150 : 50;
            ready_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
                return stopping || s.state != 1 || s.layer != li || s.eid != eid;
            });
        }
        if (s.state == 2 && s.layer == li && s.eid == eid) {
            s.pin_count += 1;
            slot_pinned[sid].store(1, std::memory_order_release);
            s.last_use   = ++clock_tick;
            out_ptr      = s.ptr;
            out_fmt      = s.fmt;
            out_slot_id  = static_cast<int>(sid);
            if (waited) stat_hits_waited.fetch_add(1, std::memory_order_relaxed);
            else        stat_hits_ready.fetch_add(1, std::memory_order_relaxed);
            // Only promote mandatory/mass_floor hits (never optional Step-2 bonus fills!)
            if (allow_promote) {
                maybe_log_hit_locked(li, eid, s.fmt);
            }
            return true;
        }
        return false;
    }

    inline bool try_resolve_or_pin_loading(
        int li, int eid,
        uint64_t& out_ptr, uint8_t& out_fmt, int& out_slot_id, bool& out_is_loading
    ) {
        if (!initialized || enabled.load(std::memory_order_relaxed) == 0) return false;
        if (li < 0 || li >= MAX_LAYERS_V10 || eid < 0 || eid >= MAX_EXPERTS_L) return false;
        if (slot_map[li][eid].load(std::memory_order_acquire) < 0) return false;

        std::lock_guard<std::mutex> lk(mtx);
        int16_t sid = slot_map[li][eid].load(std::memory_order_relaxed);
        if (sid < 0) return false;
        LaSlot& s = slots[sid];
        if (s.layer != li || s.eid != eid) return false;
        if (s.state == 2) {
            s.pin_count += 1;
            slot_pinned[sid].store(1, std::memory_order_release);
            s.last_use     = ++clock_tick;
            out_ptr        = s.ptr;
            out_fmt        = s.fmt;
            out_slot_id    = static_cast<int>(sid);
            out_is_loading = false;
            stat_hits_ready.fetch_add(1, std::memory_order_relaxed);
            maybe_log_hit_locked(li, eid, s.fmt);
            return true;
        }
        if (s.state == 1) {
            s.pin_count += 1;
            slot_pinned[sid].store(1, std::memory_order_release);
            s.last_use     = ++clock_tick;
            out_ptr        = 0ULL;
            out_fmt        = s.fmt;
            out_slot_id    = static_cast<int>(sid);
            out_is_loading = true;
            return true;
        }
        return false;
    }

    bool wait_pinned_loading_batch(
        int li, const int32_t* eids, const int* sids, int n,
        uint64_t* out_ptrs, uint8_t* out_fmts
    ) {
        if (n <= 0) return true;
        std::unique_lock<std::mutex> lk(mtx);
        const int wait_ms = (raw_mode || n_raw_slots > 0) ? 200 : 100;
        bool all_ok = true;
        for (int i = 0; i < n; ++i) {
            const int sid = sids[i];
            const int eid = eids[i];
            if (sid < 0 || sid >= LA_MAX_SLOTS) { all_ok = false; continue; }
            LaSlot& s = slots[sid];
            if (s.state == 1 && s.layer == li && s.eid == eid) {
                ready_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
                    return stopping || s.state != 1 || s.layer != li || s.eid != eid;
                });
            }
            if (s.state == 2 && s.layer == li && s.eid == eid) {
                s.last_use  = ++clock_tick;
                out_ptrs[i] = s.ptr;
                out_fmts[i] = s.fmt;
                stat_hits_waited.fetch_add(1, std::memory_order_relaxed);
                maybe_log_hit_locked(li, eid, s.fmt);
            } else {
                all_ok = false;
            }
        }
        return all_ok;
    }

    inline void unpin_slots(const int* sids, int n) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> lk(mtx);
        for (int i = 0; i < n; ++i) {
            int sid = sids[i];
            if (sid >= 0 && sid < LA_MAX_SLOTS && slots[sid].pin_count > 0) {
                slots[sid].pin_count -= 1;
                if (slots[sid].pin_count == 0) {
                    slot_pinned[sid].store(0, std::memory_order_release);
                }
            }
        }
    }

    bool can_ilq_read_all(int li, const int32_t* eids, int n, uint8_t& out_fmt) const {
        if (!initialized || stopping) return false;
        if (li < 0 || li >= NUM_LAYERS_V41 || n < 0 || n > ILQ_MAX_SLOTS) return false;
        out_fmt = layer_fmt[li];
#ifndef _WIN32
        (void)eids;
        return false;
#else
        if (raw_mode) {
            if (out_fmt != FMT_MXFP4_RAW || num_raw_shards <= 0) return false;
        } else {
            const bool has_qbin = (layer_handles[li] != INVALID_HANDLE_VALUE && layer_stride[li] > 0ULL);
            const bool has_rt   = (raw_transcode_mode && num_raw_shards > 0 && layer_stride[li] > 0ULL);
            if ((out_fmt != FMT_Q2_G64 && out_fmt != FMT_Q3_G64) || (!has_qbin && !has_rt)) {
                return false;
            }
        }
        for (int i = 0; i < n; ++i) {
            const int e = eids[i];
            if (e < 0 || e >= MAX_EXPERTS_L) return false;
            if (disk_bitmap[li * MAX_EXPERTS_L + e] == 0) return false;
        }
        return true;
#endif
    }

    bool ilq_dispatch_batch(int li, const int32_t* eids, int n, uint8_t fmt) {
        if (n <= 0 || n > ILQ_MAX_SLOTS || fmt >= ILQ_NUM_FMTS) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!initialized || stopping) return false;
            for (int m = 0; m < n; ++m) {
                IlqSlot* sl = get_ilq_slot(fmt, m);
                if (sl == nullptr || sl->fallback_ptr == 0ULL) return false;
            }
            for (int m = 0; m < n; ++m) {
                IlqSlot* sl = get_ilq_slot(fmt, m);
                const int eid = eids[m];
                const bool is_raw_tc_miss = (!raw_mode && raw_transcode_mode && num_raw_shards > 0
                    && li >= 0 && li < NUM_LAYERS_V41 && eid >= 0 && eid < MAX_EXPERTS_L
                    && disk_bitmap[li * MAX_EXPERTS_L + eid] == 2u
                    && ilq_raw_tmp[m] != 0ULL);
                bool do_transient = false;
                if (is_raw_tc_miss) {
                    uint8_t prev = miss_seen[li][eid];
                    uint8_t cur  = (prev < 255u) ? static_cast<uint8_t>(prev + 1u) : 255u;
                    miss_seen[li][eid] = cur;
                    if (static_cast<int>(cur) < promote_min_hits) {
                        do_transient = true;
                    }
                }
                sl->transient_raw = do_transient;
                sl->raw_tmp_ptr   = ilq_raw_tmp[m];
                if (!do_transient && ilq_zc_free_n[fmt] > 0 && (ilq_zc_prom_n + 1) <= ILQ_ZC_PROM_CAP) {
                    sl->ptr   = ilq_zc_free[fmt][--ilq_zc_free_n[fmt]];
                    sl->is_zc = true;
                } else {
                    sl->ptr   = sl->fallback_ptr;
                    sl->is_zc = false;
                }
                sl->fmt         = fmt;
                sl->needs_mt_tc = false;
                sl->layer       = li;
                sl->eid         = eid;
                sl->state       = 1; // LOADING
                ilq_q[ilq_tail] = { li, eid, m, fmt };
                ilq_tail = (ilq_tail + 1) % ILQ_MAX_SLOTS;
                ++ilq_count;
            }
        }
        io_cv.notify_all();
        return true;
    }

    bool ilq_wait_batch(uint8_t fmt, int n, uint64_t* out_ptrs, uint8_t* out_fmts = nullptr) {
        if (n <= 0) return true;
        std::unique_lock<std::mutex> lk(mtx);
        auto all_done = [&]() -> bool {
            if (stopping) return true;
            for (int m = 0; m < n; ++m) {
                IlqSlot* sl = get_ilq_slot(fmt, m);
                if (sl != nullptr && sl->state == 1) return false;
            }
            return true;
        };
        while (!all_done()) {
            // If all I/O threads are busy with speculative jobs, help pop an unstarted urgent job right here!
            if (ilq_count > 0 && !stopping) {
                IlqJob ujob = ilq_q[ilq_head];
                ilq_head = (ilq_head + 1) % ILQ_MAX_SLOTS;
                --ilq_count;
                IlqSlot* sl = get_ilq_slot(ujob.fmt, ujob.ilq_idx);
                uint8_t* u_dst     = (sl != nullptr) ? reinterpret_cast<uint8_t*>(sl->ptr) : nullptr;
                uint8_t* u_raw_tmp = (sl != nullptr) ? reinterpret_cast<uint8_t*>(sl->raw_tmp_ptr) : nullptr;
                lk.unlock();
                bool ok = false;
                bool needs_tc = false;
#ifdef _WIN32
                if (raw_mode) {
                    ok = (u_dst != nullptr && read_mxfp4_raw_sync(ujob.layer, ujob.eid, u_dst) == 0);
                } else {
                    HANDLE h = (ujob.layer >= 0 && ujob.layer < NUM_LAYERS_V41) ? layer_handles[ujob.layer] : INVALID_HANDLE_VALUE;
                    uint64_t stride = (ujob.layer >= 0 && ujob.layer < NUM_LAYERS_V41) ? layer_stride[ujob.layer] : 0ULL;
                    if (u_dst != nullptr && h != INVALID_HANDLE_VALUE && stride > 0ULL
                        && disk_bitmap[ujob.layer * MAX_EXPERTS_L + ujob.eid] == 1u) {
                        HANDLE hEv = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                        uint64_t base_off = static_cast<uint64_t>(ujob.eid) * stride;
                        ok = (hEv != nullptr && read_exact_overlapped(h, base_off, u_dst, static_cast<size_t>(stride), hEv));
                        if (hEv != nullptr) CloseHandle(hEv);
                    } else if (u_dst != nullptr && u_raw_tmp != nullptr && raw_transcode_mode && num_raw_shards > 0
                               && ujob.layer >= 0 && ujob.layer < NUM_LAYERS_V41) {
                        if (read_mxfp4_raw_sync(ujob.layer, ujob.eid, u_raw_tmp) == 0) {
                            ok = true;
                            needs_tc = true;
                        }
                    }
                }
#endif
                lk.lock();
                IlqSlot* sl2 = get_ilq_slot(ujob.fmt, ujob.ilq_idx);
                if (sl2 != nullptr && sl2->state == 1 && sl2->layer == ujob.layer && sl2->eid == ujob.eid) {
                    sl2->needs_mt_tc = (ok && needs_tc && !sl2->transient_raw);
                    sl2->state = ok ? 2 : 3;
                    if (!ok) stat_ilq_io_errors.fetch_add(1, std::memory_order_relaxed);
                }
                ilq_done_cv.notify_all();
                continue;
            }
            ilq_done_cv.wait(lk, [&]() { return stopping || ilq_count > 0 || all_done(); });
        }
        bool all_ok = !stopping;
        uint64_t tc_raw[ILQ_MAX_SLOTS];
        uint64_t tc_dst[ILQ_MAX_SLOTS];
        uint8_t  tc_fmt[ILQ_MAX_SLOTS];
        int      tc_n = 0;
        for (int m = 0; m < n; ++m) {
            IlqSlot* sl = get_ilq_slot(fmt, m);
            if (sl == nullptr || sl->state != 2 || sl->ptr == 0ULL) {
                all_ok = false;
            } else if (sl->transient_raw && sl->raw_tmp_ptr != 0ULL) {
                // Zero-Transcode Transient MXFP4_RAW Fast Path (saves 7.0 ms transcode + 0% quant error!)
                sl->needs_mt_tc = false;
                if (out_ptrs != nullptr) out_ptrs[m] = sl->raw_tmp_ptr;
                if (out_fmts != nullptr) out_fmts[m] = FMT_MXFP4_RAW;
            } else {
                if (sl->needs_mt_tc && sl->raw_tmp_ptr != 0ULL) {
                    tc_raw[tc_n] = sl->raw_tmp_ptr;
                    tc_dst[tc_n] = sl->ptr;
                    tc_fmt[tc_n] = fmt;
                    ++tc_n;
                    sl->needs_mt_tc = false;
                }
                if (out_ptrs != nullptr) out_ptrs[m] = sl->ptr;
                if (out_fmts != nullptr) out_fmts[m] = fmt;
            }
        }
        lk.unlock();
        if (all_ok && tc_n > 0) {
            get_v10_pool()->transcode_mxfp4_batch_mt(tc_raw, tc_dst, tc_fmt, tc_n);
        }
        return all_ok;
    }

    void ilq_promote_and_release(int li, uint8_t fmt, int n, bool ok_to_promote) {
        if (n <= 0 || fmt >= ILQ_NUM_FMTS) return;
        std::lock_guard<std::mutex> lk(mtx);
        int lo = 0, hi = 0;
        if (fmt == FMT_MXFP4_RAW && n_raw_slots > 0) {
            lo = n_q2_slots + n_q3_slots; hi = lo + n_raw_slots;
        } else if (fmt == FMT_Q2_G64 && n_q2_slots > 0) {
            lo = 0; hi = n_q2_slots;
        } else if (fmt == FMT_Q3_G64 && n_q3_slots > 0) {
            lo = n_q2_slots; hi = n_q2_slots + n_q3_slots;
        }
        const int raw_lo = n_q2_slots + n_q3_slots;
        const int raw_hi = raw_lo + n_raw_slots;
        for (int m = 0; m < n; ++m) {
            IlqSlot* sl = get_ilq_slot(fmt, m);
            if (sl == nullptr) continue;
            const int eid = sl->eid;
            if (ok_to_promote && sl->state == 2 && eid >= 0 && eid < MAX_EXPERTS_L) {
                if (sl->transient_raw) {
                    // O(1) pointer-swap transient MXFP4_RAW buffer into the staging ring (0 ms, 0 Main RAM eviction!):
                    // If reused on upcoming tokens, hits staging READY at 0.0 ms and promotes on 2nd hit!
                    if (n_raw_slots > 0 && ilq_raw_tmp[m] != 0ULL && slot_map[li][eid].load(std::memory_order_relaxed) < 0) {
                        int best = -1;
                        uint64_t best_tick = UINT64_MAX;
                        for (int i = raw_lo; i < raw_hi; ++i) {
                            const LaSlot& s = slots[i];
                            if (s.state == 0 && s.pin_count == 0) { best = i; break; }
                            if (s.state == 2 && s.pin_count == 0 && s.last_use < best_tick) {
                                best_tick = s.last_use;
                                best = i;
                            }
                        }
                        if (best >= 0) {
                            LaSlot& dst = slots[best];
                            if (dst.state == 2 && dst.layer >= 0 && dst.eid >= 0) {
                                slot_map[dst.layer][dst.eid].store(-1, std::memory_order_release);
                                stat_evictions.fetch_add(1, std::memory_order_relaxed);
                            }
                            uint64_t tmp = dst.ptr;
                            dst.ptr        = ilq_raw_tmp[m];
                            ilq_raw_tmp[m] = tmp;
                            ilq_q2_slots[m].raw_tmp_ptr = tmp;
                            ilq_q3_slots[m].raw_tmp_ptr = tmp;
                            dst.layer      = li;
                            dst.eid        = eid;
                            dst.fmt        = FMT_MXFP4_RAW;
                            dst.state      = 2; // READY
                            dst.pin_count  = 0;
                            slot_pinned[best].store(0, std::memory_order_release);
                            dst.last_use   = ++clock_tick;
                            slot_map[li][eid].store(static_cast<int16_t>(best), std::memory_order_release);
                        }
                    }
                } else if (sl->is_zc) {
                    if (g_expert_ptrs[li][eid] == 0ULL && ilq_zc_prom_n < ILQ_ZC_PROM_CAP) {
                        g_expert_fmt[li][eid]  = fmt;
                        g_expert_ptrs[li][eid] = sl->ptr;
                        ilq_zc_prom[ilq_zc_prom_n++] = { li, eid, fmt, sl->ptr };
                        stat_ilq_zc_promoted.fetch_add(1, std::memory_order_relaxed);
                    } else if (ilq_zc_free_n[fmt] < ILQ_ZC_FREE_CAP) {
                        ilq_zc_free[fmt][ilq_zc_free_n[fmt]++] = sl->ptr;
                    }
                } else if (hi > lo && slot_map[li][eid].load(std::memory_order_relaxed) < 0) {
                    // Fallback: zero-copy O(1) pointer swap into speculative staging ring + hit_log!
                    int best = -1;
                    uint64_t best_tick = UINT64_MAX;
                    for (int i = lo; i < hi; ++i) {
                        const LaSlot& s = slots[i];
                        if (s.state == 0 && s.pin_count == 0) {
                            best = i;
                            break;
                        }
                        if (s.state == 2 && s.pin_count == 0 && s.last_use < best_tick) {
                            best_tick = s.last_use;
                            best = i;
                        }
                    }
                    if (best >= 0) {
                        LaSlot& dst = slots[best];
                        if (dst.state == 2 && dst.layer >= 0 && dst.eid >= 0) {
                            slot_map[dst.layer][dst.eid].store(-1, std::memory_order_release);
                            stat_evictions.fetch_add(1, std::memory_order_relaxed);
                        }
                        uint64_t tmp = dst.ptr;
                        dst.ptr          = sl->fallback_ptr;
                        sl->fallback_ptr = tmp;
                        dst.layer        = li;
                        dst.eid          = eid;
                        dst.fmt          = fmt;
                        dst.state        = 2; // READY
                        dst.pin_count    = 0;
                        slot_pinned[best].store(0, std::memory_order_release);
                        dst.last_use     = ++clock_tick;
                        slot_map[li][eid].store(static_cast<int16_t>(best), std::memory_order_release);
                        log_hit_locked(li, eid);
                    }
                }
            } else if (sl->is_zc && sl->ptr != 0ULL && ilq_zc_free_n[fmt] < ILQ_ZC_FREE_CAP) {
                ilq_zc_free[fmt][ilq_zc_free_n[fmt]++] = sl->ptr;
            }
            sl->ptr           = sl->fallback_ptr;
            sl->is_zc         = false;
            sl->transient_raw = false;
            sl->layer         = -1;
            sl->eid           = -1;
            sl->state         = 0;
        }
    }

    void ilq_record_ram_touches(int li, const int32_t* eids, int n) {
        if (n <= 0 || eids == nullptr) return;
        std::lock_guard<std::mutex> lk(mtx);
        for (int i = 0; i < n && ilq_zc_prom_n < ILQ_ZC_PROM_CAP; ++i) {
            const int32_t e = eids[i];
            if (e >= 0 && e < MAX_EXPERTS_L) {
                ilq_zc_prom[ilq_zc_prom_n++] = { li, e, 0, 0ULL };
            }
        }
    }

    int ilq_push_free_slot(uint8_t fmt, uint64_t ptr) {
        if (!initialized || stopping || fmt >= ILQ_NUM_FMTS || ptr == 0ULL) return 0;
        std::lock_guard<std::mutex> lk(mtx);
        if (!initialized || stopping) return 0;
        if (ilq_zc_free_n[fmt] >= ILQ_ZC_FREE_CAP) return 0;
        ilq_zc_free[fmt][ilq_zc_free_n[fmt]++] = ptr;
        return 1;
    }

    int ilq_free_slot_count(uint8_t fmt) {
        if (fmt >= ILQ_NUM_FMTS) return 0;
        std::lock_guard<std::mutex> lk(mtx);
        return ilq_zc_free_n[fmt];
    }

    int ilq_drain_promoted(int32_t* out_li, int32_t* out_eid, uint8_t* out_fmt, uint64_t* out_ptr, int max_n) {
        std::lock_guard<std::mutex> lk(mtx);
        int n = (ilq_zc_prom_n < max_n) ? ilq_zc_prom_n : max_n;
        for (int i = 0; i < n; ++i) {
            if (out_li)  out_li[i]  = ilq_zc_prom[i].layer;
            if (out_eid) out_eid[i] = ilq_zc_prom[i].eid;
            if (out_fmt) out_fmt[i] = ilq_zc_prom[i].fmt;
            if (out_ptr) out_ptr[i] = ilq_zc_prom[i].ptr;
        }
        if (n < ilq_zc_prom_n) {
            const int rem = ilq_zc_prom_n - n;
            memmove(ilq_zc_prom, ilq_zc_prom + n, static_cast<size_t>(rem) * sizeof(IlqZcPromoted));
            ilq_zc_prom_n = rem;
        } else {
            ilq_zc_prom_n = 0;
        }
        return n;
    }

    int ilq_reclaim_free_slots(uint8_t* out_fmt, uint64_t* out_ptr, int max_n) {
        std::lock_guard<std::mutex> lk(mtx);
        int out_n = 0;
        for (int f = 0; f < ILQ_NUM_FMTS && out_n < max_n; ++f) {
            while (ilq_zc_free_n[f] > 0 && out_n < max_n) {
                uint64_t p = ilq_zc_free[f][--ilq_zc_free_n[f]];
                if (out_fmt) out_fmt[out_n] = static_cast<uint8_t>(f);
                if (out_ptr) out_ptr[out_n] = p;
                ++out_n;
            }
        }
        return out_n;
    }

    void reset_ilq_stats() {
        stat_ilq_layers.store(0);
        stat_ilq_ram_experts.store(0);
        stat_ilq_ssd_experts.store(0);
        stat_ilq_la_waited.store(0);
        stat_ilq_zc_promoted.store(0);
        stat_ilq_io_errors.store(0);
    }

    int drain_hits(int32_t* out_li, int32_t* out_eid, int max_n) {
        std::lock_guard<std::mutex> lk(mtx);
        int n = (hit_log_n < max_n) ? hit_log_n : max_n;
        if (out_li != nullptr && out_eid != nullptr) {
            for (int i = 0; i < n; ++i) {
                out_li[i]  = hit_log_li[i];
                out_eid[i] = hit_log_eid[i];
            }
        }
        hit_log_n = 0;
        return n;
    }

    int copy_and_release_slot(int li, int eid, void* dst_buf, size_t dst_bytes) {
        if (!initialized || dst_buf == nullptr || li < 0 || li >= MAX_LAYERS_V10 || eid < 0 || eid >= MAX_EXPERTS_L) {
            return 0;
        }
        uint64_t src_ptr = 0ULL;
        size_t copy_bytes = 0;
        int ret_code = 0;
        int sid = -1;
        {
            std::lock_guard<std::mutex> lk(mtx);
            int16_t cur = slot_map[li][eid].load(std::memory_order_relaxed);
            if (cur < 0) return 0;
            LaSlot& s = slots[cur];
            if (s.state != 2 || s.layer != li || s.eid != eid) return 0;
            const size_t stride = static_cast<size_t>(layer_stride[li]);
            const uint8_t tgt_fmt = layer_fmt[li];
            const uint8_t src_fmt = s.fmt;
            // Pure thread-safe memcpy ONLY (NEVER calls PersistentV10Pool inside copy_and_release_slot,
            // guaranteeing zero pool deadlocks when invoked concurrently from S=5 async I/O threads!):
            //   - ret=1: native format match (copied `stride` bytes)
            //   - ret=2: raw MXFP4 staging slot copied into caller's >=18,800,640 B raw scratch buffer
            if (src_fmt == tgt_fmt && stride > 0 && dst_bytes >= stride) {
                copy_bytes = stride;
                ret_code = 1;
            } else if (src_fmt == FMT_MXFP4_RAW && dst_bytes >= MXFP4_EXP_BYTES) {
                copy_bytes = MXFP4_EXP_BYTES;
                ret_code = 2;
            } else {
                return 0;
            }
            s.pin_count += 1;
            slot_pinned[cur].store(1, std::memory_order_release);
            src_ptr = s.ptr;
            sid = static_cast<int>(cur);
        }
        memcpy(dst_buf, reinterpret_cast<const void*>(src_ptr), copy_bytes);
        {
            std::lock_guard<std::mutex> lk(mtx);
            LaSlot& s = slots[sid];
            if (s.pin_count > 0) s.pin_count -= 1;
            if (s.pin_count == 0) slot_pinned[sid].store(0, std::memory_order_release);
            // Free staging slot immediately once copied out (zero duplicates!)
            if (s.pin_count == 0 && s.state == 2 && s.layer == li && s.eid == eid) {
                slot_map[li][eid].store(-1, std::memory_order_release);
                s.layer = -1; s.eid = -1; s.state = 0; s.last_use = 0;
            }
        }
        return ret_code;
    }

    void clear_staging() {
        std::lock_guard<std::mutex> lk(mtx);
        hit_log_n = 0;
        memset(miss_seen, 0, sizeof(miss_seen));
        // Cancel queued (not yet started) I/O jobs and release their LOADING slots cleanly!
        while (io_count > 0) {
            LaIoJob j = io_q[io_head];
            io_head = (io_head + 1) % LA_Q_CAP;
            --io_count;
            if (j.slot_id >= 0 && j.slot_id < LA_MAX_SLOTS) {
                LaSlot& s = slots[j.slot_id];
                if (s.state == 1 && s.pin_count == 0 && s.layer == j.layer && s.eid == j.eid) {
                    slot_map[j.layer][j.eid].store(-1, std::memory_order_release);
                    s.layer = -1; s.eid = -1; s.state = 0; s.pin_count = 0; s.last_use = 0;
                    slot_pinned[j.slot_id].store(0, std::memory_order_release);
                }
            }
        }
        io_head = io_tail = io_count = 0;
        const int total_slots = n_q2_slots + n_q3_slots + n_raw_slots;
        for (int i = 0; i < total_slots; ++i) {
            LaSlot& s = slots[i];
            if (s.state == 2 && s.pin_count == 0) {
                if (s.layer >= 0 && s.eid >= 0) {
                    slot_map[s.layer][s.eid].store(-1, std::memory_order_release);
                }
                s.layer = -1; s.eid = -1; s.state = 0; s.last_use = 0;
            }
        }
        staging_gen.fetch_add(1, std::memory_order_release);
        ready_cv.notify_all();
    }

    void reset_stats() {
        stat_enqueued.store(0);
        stat_completed.store(0);
        stat_stale_dropped.store(0);
        stat_hits_ready.store(0);
        stat_hits_waited.store(0);
        stat_evictions.store(0);
        stat_io_errors.store(0);
    }

    int init(
        const char* cache_dir_utf8,
        const uint8_t* fmts_40,
        const uint64_t* strides_40,
        const uint8_t* bitmap_40x384,
        int req_q2_slots, int req_q3_slots, int req_io_threads
    ) {
        shutdown();
#ifndef _WIN32
        return -1;
#else
        if (cache_dir_utf8 == nullptr || fmts_40 == nullptr || strides_40 == nullptr || bitmap_40x384 == nullptr) {
            return -2;
        }
        if (req_q2_slots < 4) req_q2_slots = 4;
        if (req_q3_slots < 2) req_q3_slots = 2;
        if (req_q2_slots + req_q3_slots > LA_MAX_SLOTS) {
            req_q2_slots = LA_MAX_SLOTS - req_q3_slots;
        }
        if (req_io_threads < 1) req_io_threads = 1;
        if (req_io_threads > 6) req_io_threads = 6;

        // Convert UTF-8 cache directory path to UTF-16 for CreateFileW (supports Unicode/CJK paths!)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, cache_dir_utf8, -1, nullptr, 0);
        if (wlen <= 0) return -3;
        std::vector<wchar_t> wdir(static_cast<size_t>(wlen));
        MultiByteToWideChar(CP_UTF8, 0, cache_dir_utf8, -1, wdir.data(), wlen);

        int opened = 0;
        for (int li = 0; li < NUM_LAYERS_V41; ++li) {
            layer_fmt[li]    = fmts_40[li];
            layer_stride[li] = strides_40[li];
            memcpy(disk_bitmap + li * MAX_EXPERTS_L, bitmap_40x384 + li * MAX_EXPERTS_L, MAX_EXPERTS_L);
            wchar_t fpath[1024];
            swprintf_s(fpath, 1024, L"%s\\L%02d.qbin", wdir.data(), li);
            HANDLE h = CreateFileW(
                fpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
            layer_handles[li] = h;
            if (h != INVALID_HANDLE_VALUE) ++opened;
        }
        if (opened == 0) {
            shutdown();
            return -4;
        }

        const size_t q2_bytes     = static_cast<size_t>(req_q2_slots) * Q2_EXP_BYTES;
        const size_t q3_bytes     = static_cast<size_t>(req_q3_slots) * Q3_EXP_BYTES;
        const size_t ilq_q2_bytes = static_cast<size_t>(ILQ_MAX_SLOTS) * Q2_EXP_BYTES;
        const size_t ilq_q3_bytes = static_cast<size_t>(ILQ_MAX_SLOTS) * Q3_EXP_BYTES;
        const size_t total_b      = q2_bytes + q3_bytes + ilq_q2_bytes + ilq_q3_bytes;
        uint8_t* base = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, total_b, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        );
        if (base == nullptr) {
            shutdown();
            return -5;
        }

        raw_mode           = false;
        raw_transcode_mode = false;
        num_raw_shards     = 0;
        n_raw_slots    = 0;
        slab_base      = base;
        slab_bytes     = total_b;
        n_q2_slots     = req_q2_slots;
        n_q3_slots     = req_q3_slots;
        n_io_threads   = req_io_threads;
        clock_tick     = 0ULL;
        io_head = io_tail = io_count = 0;
        ilq_head = ilq_tail = ilq_count = 0;
        ilq_zc_prom_n  = 0;
        for (int f = 0; f < ILQ_NUM_FMTS; ++f) ilq_zc_free_n[f] = 0;
        hit_log_n      = 0;
        stopping       = false;
        memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
        memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));

        for (int i = 0; i < LA_MAX_SLOTS; ++i) {
            slots[i] = LaSlot{};
            slot_pinned[i].store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < n_q2_slots; ++i) {
            slots[i].ptr = reinterpret_cast<uint64_t>(slab_base + static_cast<size_t>(i) * Q2_EXP_BYTES);
            slots[i].fmt = FMT_Q2_G64;
        }
        for (int i = 0; i < n_q3_slots; ++i) {
            slots[n_q2_slots + i].ptr = reinterpret_cast<uint64_t>(
                slab_base + q2_bytes + static_cast<size_t>(i) * Q3_EXP_BYTES
            );
            slots[n_q2_slots + i].fmt = FMT_Q3_G64;
        }
        for (int i = 0; i < ILQ_MAX_SLOTS; ++i) {
            ilq_raw_slots[i] = IlqSlot{};
            ilq_q2_slots[i]  = IlqSlot{};
            ilq_q3_slots[i]  = IlqSlot{};
            uint64_t p_q2 = reinterpret_cast<uint64_t>(
                slab_base + q2_bytes + q3_bytes + static_cast<size_t>(i) * Q2_EXP_BYTES
            );
            uint64_t p_q3 = reinterpret_cast<uint64_t>(
                slab_base + q2_bytes + q3_bytes + ilq_q2_bytes + static_cast<size_t>(i) * Q3_EXP_BYTES
            );
            ilq_q2_slots[i].ptr = ilq_q2_slots[i].fallback_ptr = p_q2;
            ilq_q2_slots[i].fmt = FMT_Q2_G64;
            ilq_q3_slots[i].ptr = ilq_q3_slots[i].fallback_ptr = p_q3;
            ilq_q3_slots[i].fmt = FMT_Q3_G64;
        }
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                slot_map[li][e].store(-1, std::memory_order_relaxed);
            }
        }
        reset_stats();
        reset_ilq_stats();

        initialized = true;
        pred_thread = std::thread(&LookaheadNVMeEngine::predictor_loop, this);
        io_threads.reserve(static_cast<size_t>(n_io_threads));
        for (int t = 0; t < n_io_threads; ++t) {
            io_threads.emplace_back(&LookaheadNVMeEngine::io_worker_loop, this);
        }
        return opened;
#endif
    }

    int init_mxfp4_raw(
        const char* const* shard_paths_utf8,
        int n_shards,
        const int16_t* shard_idx_40x384x6,
        const uint64_t* abs_off_40x384x6,
        int req_raw_slots,
        int req_io_threads
    ) {
        shutdown();
#ifndef _WIN32
        (void)shard_paths_utf8; (void)n_shards;
        (void)shard_idx_40x384x6; (void)abs_off_40x384x6;
        (void)req_raw_slots; (void)req_io_threads;
        return -1;
#else
        if (shard_paths_utf8 == nullptr || shard_idx_40x384x6 == nullptr || abs_off_40x384x6 == nullptr) {
            return -2;
        }
        if (n_shards <= 0 || n_shards > LA_MAX_SHARDS) {
            return -3;
        }
        if (req_raw_slots < 4) req_raw_slots = 4;
        if (req_raw_slots > LA_MAX_SLOTS) req_raw_slots = LA_MAX_SLOTS;
        if (req_io_threads < 1) req_io_threads = 1;
        if (req_io_threads > 6) req_io_threads = 6;

        int opened = 0;
        for (int s = 0; s < n_shards; ++s) {
            const char* p_utf8 = shard_paths_utf8[s];
            if (p_utf8 == nullptr || p_utf8[0] == '\0') {
                raw_shard_handles[s] = INVALID_HANDLE_VALUE;
                continue;
            }
            int wlen = MultiByteToWideChar(CP_UTF8, 0, p_utf8, -1, nullptr, 0);
            if (wlen <= 0) {
                raw_shard_handles[s] = INVALID_HANDLE_VALUE;
                continue;
            }
            std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
            MultiByteToWideChar(CP_UTF8, 0, p_utf8, -1, wpath.data(), wlen);
            HANDLE h = CreateFileW(
                wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
            raw_shard_handles[s] = h;
            if (h != INVALID_HANDLE_VALUE) ++opened;
        }
        if (opened == 0) {
            shutdown();
            return -4;
        }

        const size_t total_slices = static_cast<size_t>(NUM_LAYERS_V41) * MAX_EXPERTS_L * LA_RAW_SLICES;
        memcpy(raw_shard_idx, shard_idx_40x384x6, total_slices * sizeof(int16_t));
        memcpy(raw_abs_off,   abs_off_40x384x6,   total_slices * sizeof(uint64_t));

        memset(disk_bitmap, 0, sizeof(disk_bitmap));
        for (int li = 0; li < NUM_LAYERS_V41; ++li) {
            layer_fmt[li]    = FMT_MXFP4_RAW;
            layer_stride[li] = MXFP4_EXP_BYTES;
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                bool valid = true;
                for (int sl = 0; sl < LA_RAW_SLICES; ++sl) {
                    int16_t si = raw_shard_idx[li][e][sl];
                    if (si < 0 || si >= n_shards || raw_shard_handles[si] == INVALID_HANDLE_VALUE) {
                        valid = false;
                        break;
                    }
                }
                disk_bitmap[li * MAX_EXPERTS_L + e] = valid ? 1u : 0u;
            }
        }

        const size_t ring_bytes = static_cast<size_t>(req_raw_slots) * MXFP4_EXP_BYTES;
        const size_t ilq_bytes  = static_cast<size_t>(ILQ_MAX_SLOTS) * MXFP4_EXP_BYTES;
        const size_t total_b    = ring_bytes + ilq_bytes;
        uint8_t* base = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, total_b, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        );
        if (base == nullptr) {
            shutdown();
            return -5;
        }

        raw_mode           = true;
        raw_transcode_mode = false;
        num_raw_shards     = n_shards;
        slab_base      = base;
        slab_bytes     = total_b;
        n_q2_slots     = 0;
        n_q3_slots     = 0;
        n_raw_slots    = req_raw_slots;
        n_io_threads   = req_io_threads;
        clock_tick     = 0ULL;
        io_head = io_tail = io_count = 0;
        ilq_head = ilq_tail = ilq_count = 0;
        ilq_zc_prom_n  = 0;
        for (int f = 0; f < ILQ_NUM_FMTS; ++f) ilq_zc_free_n[f] = 0;
        hit_log_n      = 0;
        stopping       = false;
        memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
        memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));

        for (int i = 0; i < LA_MAX_SLOTS; ++i) {
            slots[i] = LaSlot{};
            slot_pinned[i].store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < n_raw_slots; ++i) {
            slots[i].ptr = reinterpret_cast<uint64_t>(slab_base + static_cast<size_t>(i) * MXFP4_EXP_BYTES);
            slots[i].fmt = FMT_MXFP4_RAW;
        }
        for (int i = 0; i < ILQ_MAX_SLOTS; ++i) {
            ilq_raw_slots[i] = IlqSlot{};
            ilq_q2_slots[i]  = IlqSlot{};
            ilq_q3_slots[i]  = IlqSlot{};
            uint64_t p_raw = reinterpret_cast<uint64_t>(
                slab_base + ring_bytes + static_cast<size_t>(i) * MXFP4_EXP_BYTES
            );
            ilq_raw_slots[i].ptr = ilq_raw_slots[i].fallback_ptr = p_raw;
            ilq_raw_slots[i].fmt = FMT_MXFP4_RAW;
        }
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                slot_map[li][e].store(-1, std::memory_order_relaxed);
            }
        }
        reset_stats();
        reset_ilq_stats();

        initialized = true;
        pred_thread = std::thread(&LookaheadNVMeEngine::predictor_loop, this);
        io_threads.reserve(static_cast<size_t>(n_io_threads));
        for (int t = 0; t < n_io_threads; ++t) {
            io_threads.emplace_back(&LookaheadNVMeEngine::io_worker_loop, this);
        }
        return opened;
#endif
    }

    int init_q2q3_hybrid(
        const char* cache_dir_utf8,
        const uint8_t* fmts_40,
        const uint64_t* strides_40,
        const uint8_t* qbin_bitmap_40x384,
        const char* const* shard_paths_utf8,
        int n_shards,
        const int16_t* shard_idx_40x384x6,
        const uint64_t* abs_off_40x384x6,
        int req_q2_slots,
        int req_q3_slots,
        int req_io_threads
    ) {
        shutdown();
#ifndef _WIN32
        (void)cache_dir_utf8; (void)fmts_40; (void)strides_40; (void)qbin_bitmap_40x384;
        (void)shard_paths_utf8; (void)n_shards; (void)shard_idx_40x384x6; (void)abs_off_40x384x6;
        (void)req_q2_slots; (void)req_q3_slots; (void)req_io_threads;
        return -1;
#else
        if (fmts_40 == nullptr || strides_40 == nullptr) return -2;
        if (req_io_threads < 1) req_io_threads = 1;
        if (req_io_threads > 6) req_io_threads = 6;

        int opened_qbin = 0;
        if (cache_dir_utf8 != nullptr && cache_dir_utf8[0] != '\0' && qbin_bitmap_40x384 != nullptr) {
            int wlen = MultiByteToWideChar(CP_UTF8, 0, cache_dir_utf8, -1, nullptr, 0);
            if (wlen > 0) {
                std::vector<wchar_t> wdir(static_cast<size_t>(wlen));
                MultiByteToWideChar(CP_UTF8, 0, cache_dir_utf8, -1, wdir.data(), wlen);
                for (int li = 0; li < NUM_LAYERS_V41; ++li) {
                    bool any_qbin_l = false;
                    for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                        if (qbin_bitmap_40x384[li * MAX_EXPERTS_L + e] != 0u) { any_qbin_l = true; break; }
                    }
                    if (!any_qbin_l) continue;
                    wchar_t fpath[1024];
                    swprintf_s(fpath, 1024, L"%s\\L%02d.qbin", wdir.data(), li);
                    HANDLE h = CreateFileW(
                        fpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                        OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                        nullptr
                    );
                    layer_handles[li] = h;
                    if (h != INVALID_HANDLE_VALUE) ++opened_qbin;
                }
            }
        }

        int opened_shards = 0;
        if (shard_paths_utf8 != nullptr && n_shards > 0 && n_shards <= LA_MAX_SHARDS
            && shard_idx_40x384x6 != nullptr && abs_off_40x384x6 != nullptr) {
            for (int s = 0; s < n_shards; ++s) {
                const char* p_utf8 = shard_paths_utf8[s];
                if (p_utf8 == nullptr || p_utf8[0] == '\0') {
                    raw_shard_handles[s] = INVALID_HANDLE_VALUE;
                    continue;
                }
                int wlen = MultiByteToWideChar(CP_UTF8, 0, p_utf8, -1, nullptr, 0);
                if (wlen <= 0) {
                    raw_shard_handles[s] = INVALID_HANDLE_VALUE;
                    continue;
                }
                std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
                MultiByteToWideChar(CP_UTF8, 0, p_utf8, -1, wpath.data(), wlen);
                HANDLE h = CreateFileW(
                    wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                    nullptr
                );
                raw_shard_handles[s] = h;
                if (h != INVALID_HANDLE_VALUE) ++opened_shards;
            }
            if (opened_shards > 0) {
                const size_t total_slices = static_cast<size_t>(NUM_LAYERS_V41) * MAX_EXPERTS_L * LA_RAW_SLICES;
                memcpy(raw_shard_idx, shard_idx_40x384x6, total_slices * sizeof(int16_t));
                memcpy(raw_abs_off,   abs_off_40x384x6,   total_slices * sizeof(uint64_t));
            }
        }

        if (opened_qbin == 0 && opened_shards == 0) {
            shutdown();
            return -4;
        }

        memset(disk_bitmap, 0, sizeof(disk_bitmap));
        for (int li = 0; li < NUM_LAYERS_V41; ++li) {
            layer_fmt[li]    = fmts_40[li];
            layer_stride[li] = strides_40[li];
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                if (layer_handles[li] != INVALID_HANDLE_VALUE
                    && qbin_bitmap_40x384 != nullptr
                    && qbin_bitmap_40x384[li * MAX_EXPERTS_L + e] != 0u) {
                    disk_bitmap[li * MAX_EXPERTS_L + e] = 1u;
                } else if (opened_shards > 0) {
                    bool valid = true;
                    for (int sl = 0; sl < LA_RAW_SLICES; ++sl) {
                        int16_t si = raw_shard_idx[li][e][sl];
                        if (si < 0 || si >= n_shards || raw_shard_handles[si] == INVALID_HANDLE_VALUE) {
                            valid = false;
                            break;
                        }
                    }
                    if (valid) disk_bitmap[li * MAX_EXPERTS_L + e] = 2u;
                }
            }
        }

        int alloc_q2  = 0;
        int alloc_q3  = 0;
        int alloc_raw = 0;
        if (opened_qbin == 0 && opened_shards > 0) {
            // Pure zero-disk direct-safetensors mode: replace unused Q2/Q3 lookahead ring with
            // zero-transcode FMT_MXFP4_RAW lookahead + transient ring (fits <= 0.80 GiB VirtualAlloc!)
            int want_raw = req_q2_slots + req_q3_slots;
            if (want_raw < 16) want_raw = 16;
            if (want_raw > 36) want_raw = 36;
            alloc_raw = want_raw;
        } else {
            alloc_q2 = (req_q2_slots < 4) ? 4 : req_q2_slots;
            alloc_q3 = (req_q3_slots < 2) ? 2 : req_q3_slots;
            if (alloc_q2 + alloc_q3 > LA_MAX_SLOTS) {
                alloc_q2 = LA_MAX_SLOTS - alloc_q3;
            }
            if (opened_shards > 0) {
                int rem = LA_MAX_SLOTS - (alloc_q2 + alloc_q3);
                alloc_raw = (rem > 16) ? 16 : ((rem > 0) ? rem : 0);
            }
        }

        const size_t q2_bytes       = static_cast<size_t>(alloc_q2)  * Q2_EXP_BYTES;
        const size_t q3_bytes       = static_cast<size_t>(alloc_q3)  * Q3_EXP_BYTES;
        const size_t raw_ring_bytes = static_cast<size_t>(alloc_raw) * MXFP4_EXP_BYTES;
        const size_t ilq_q2_bytes   = static_cast<size_t>(ILQ_MAX_SLOTS) * Q2_EXP_BYTES;
        const size_t ilq_q3_bytes   = static_cast<size_t>(ILQ_MAX_SLOTS) * Q3_EXP_BYTES;
        const size_t ilq_raw_tmp_b  = (opened_shards > 0) ? (static_cast<size_t>(ILQ_MAX_SLOTS) * MXFP4_EXP_BYTES) : 0ULL;
        const size_t total_b        = q2_bytes + q3_bytes + raw_ring_bytes + ilq_q2_bytes + ilq_q3_bytes + ilq_raw_tmp_b;
        uint8_t* base = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, total_b, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        );
        if (base == nullptr) {
            shutdown();
            return -5;
        }

        raw_mode           = false;
        raw_transcode_mode = (opened_shards > 0);
        num_raw_shards     = (opened_shards > 0) ? n_shards : 0;
        slab_base          = base;
        slab_bytes         = total_b;
        n_q2_slots         = alloc_q2;
        n_q3_slots         = alloc_q3;
        n_raw_slots        = alloc_raw;
        n_io_threads       = req_io_threads;
        clock_tick         = 0ULL;
        io_head = io_tail = io_count = 0;
        ilq_head = ilq_tail = ilq_count = 0;
        ilq_zc_prom_n      = 0;
        for (int f = 0; f < ILQ_NUM_FMTS; ++f) ilq_zc_free_n[f] = 0;
        memset(miss_seen, 0, sizeof(miss_seen));
        hit_log_n          = 0;
        stopping           = false;
        memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
        memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));

        for (int i = 0; i < LA_MAX_SLOTS; ++i) {
            slots[i] = LaSlot{};
            slot_pinned[i].store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < n_q2_slots; ++i) {
            slots[i].ptr = reinterpret_cast<uint64_t>(slab_base + static_cast<size_t>(i) * Q2_EXP_BYTES);
            slots[i].fmt = FMT_Q2_G64;
        }
        for (int i = 0; i < n_q3_slots; ++i) {
            slots[n_q2_slots + i].ptr = reinterpret_cast<uint64_t>(
                slab_base + q2_bytes + static_cast<size_t>(i) * Q3_EXP_BYTES
            );
            slots[n_q2_slots + i].fmt = FMT_Q3_G64;
        }
        for (int i = 0; i < n_raw_slots; ++i) {
            slots[n_q2_slots + n_q3_slots + i].ptr = reinterpret_cast<uint64_t>(
                slab_base + q2_bytes + q3_bytes + static_cast<size_t>(i) * MXFP4_EXP_BYTES
            );
            slots[n_q2_slots + n_q3_slots + i].fmt = FMT_MXFP4_RAW;
        }
        const size_t ilq_base_off = q2_bytes + q3_bytes + raw_ring_bytes;
        for (int i = 0; i < ILQ_MAX_SLOTS; ++i) {
            ilq_raw_slots[i] = IlqSlot{};
            ilq_q2_slots[i]  = IlqSlot{};
            ilq_q3_slots[i]  = IlqSlot{};
            uint64_t p_q2 = reinterpret_cast<uint64_t>(
                slab_base + ilq_base_off + static_cast<size_t>(i) * Q2_EXP_BYTES
            );
            uint64_t p_q3 = reinterpret_cast<uint64_t>(
                slab_base + ilq_base_off + ilq_q2_bytes + static_cast<size_t>(i) * Q3_EXP_BYTES
            );
            uint64_t p_raw_tmp = (opened_shards > 0)
                ? reinterpret_cast<uint64_t>(
                    slab_base + ilq_base_off + ilq_q2_bytes + ilq_q3_bytes + static_cast<size_t>(i) * MXFP4_EXP_BYTES
                  )
                : 0ULL;
            ilq_raw_tmp[i]              = p_raw_tmp;
            ilq_q2_slots[i].ptr         = ilq_q2_slots[i].fallback_ptr = p_q2;
            ilq_q2_slots[i].raw_tmp_ptr = p_raw_tmp;
            ilq_q2_slots[i].fmt         = FMT_Q2_G64;
            ilq_q3_slots[i].ptr         = ilq_q3_slots[i].fallback_ptr = p_q3;
            ilq_q3_slots[i].raw_tmp_ptr = p_raw_tmp;
            ilq_q3_slots[i].fmt         = FMT_Q3_G64;
        }
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                slot_map[li][e].store(-1, std::memory_order_relaxed);
            }
        }
        reset_stats();
        reset_ilq_stats();

        initialized = true;
        pred_thread = std::thread(&LookaheadNVMeEngine::predictor_loop, this);
        io_threads.reserve(static_cast<size_t>(n_io_threads));
        for (int t = 0; t < n_io_threads; ++t) {
            io_threads.emplace_back(&LookaheadNVMeEngine::io_worker_loop, this);
        }
        return opened_qbin + opened_shards;
#endif
    }

    void shutdown() {
        enabled.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk1(mtx);
            std::lock_guard<std::mutex> lk2(pred_mtx);
            stopping  = true;
            ilq_head  = ilq_tail = ilq_count = 0;
        }
        io_cv.notify_all();
        pred_cv.notify_all();
        ready_cv.notify_all();
        ilq_done_cv.notify_all();

        if (pred_thread.joinable()) pred_thread.join();
        for (auto& th : io_threads) {
            if (th.joinable()) th.join();
        }
        io_threads.clear();

#ifdef _WIN32
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
            if (layer_handles[li] != INVALID_HANDLE_VALUE) {
                CloseHandle(layer_handles[li]);
                layer_handles[li] = INVALID_HANDLE_VALUE;
            }
        }
        for (int s = 0; s < LA_MAX_SHARDS; ++s) {
            if (raw_shard_handles[s] != INVALID_HANDLE_VALUE) {
                CloseHandle(raw_shard_handles[s]);
                raw_shard_handles[s] = INVALID_HANDLE_VALUE;
            }
        }
        if (slab_base != nullptr) {
            VirtualFree(slab_base, 0, MEM_RELEASE);
            slab_base  = nullptr;
            slab_bytes = 0;
        }
#endif
        for (int li = 0; li < MAX_LAYERS_V10; ++li) {
            if (gate_w[li] != nullptr) {
                delete[] gate_w[li];
                gate_w[li] = nullptr;
            }
            gate_ready[li]   = false;
            layer_fmt[li]    = 0;
            layer_stride[li] = 0ULL;
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                slot_map[li][e].store(-1, std::memory_order_relaxed);
            }
        }
        {
            std::lock_guard<std::mutex> plk(prior_mtx);
            has_prompt_prior = false;
            prior_alpha.store(0.0f, std::memory_order_release);
        }
        for (int li = 0; li < NUM_LAYERS_V41; ++li) {
            for (int e = 0; e < MAX_EXPERTS_L; ++e) {
                for (int sl = 0; sl < LA_RAW_SLICES; ++sl) {
                    raw_shard_idx[li][e][sl] = -1;
                    raw_abs_off[li][e][sl]   = 0ULL;
                }
            }
        }
        memset(disk_bitmap, 0, sizeof(disk_bitmap));
        memset(layer_enq_tok, 0, sizeof(layer_enq_tok));
        memset(layer_enq_cnt, 0, sizeof(layer_enq_cnt));
        for (int i = 0; i < LA_MAX_SLOTS; ++i) {
            slots[i] = LaSlot{};
            slot_pinned[i].store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < ILQ_MAX_SLOTS; ++i) {
            ilq_raw_slots[i] = IlqSlot{};
            ilq_q2_slots[i]  = IlqSlot{};
            ilq_q3_slots[i]  = IlqSlot{};
            ilq_raw_tmp[i]   = 0ULL;
        }
        memset(miss_seen, 0, sizeof(miss_seen));
        for (int f = 0; f < ILQ_NUM_FMTS; ++f) ilq_zc_free_n[f] = 0;
        ilq_zc_prom_n  = 0;
        ilq_head = ilq_tail = ilq_count = 0;
        n_q2_slots     = 0;
        n_q3_slots     = 0;
        n_raw_slots        = 0;
        num_raw_shards     = 0;
        raw_mode           = false;
        raw_transcode_mode = false;
        hit_log_n          = 0;
        io_head = io_tail = io_count = 0;
        stopping    = false;
        initialized = false;
    }
};

static LookaheadNVMeEngine g_la;

static void la_shutdown_internal() {
    g_la.shutdown();
}

EXPORT_API int em_init_lookahead_store(
    const char* cache_dir_utf8,
    const uint8_t* fmts_40,
    const uint64_t* strides_40,
    const uint8_t* bitmap_40x384,
    int n_q2_slots, int n_q3_slots, int n_io_threads
) {
    return g_la.init(cache_dir_utf8, fmts_40, strides_40, bitmap_40x384, n_q2_slots, n_q3_slots, n_io_threads);
}

EXPORT_API int em_init_lookahead_mxfp4_raw(
    const char* const* shard_paths_utf8,
    int n_shards,
    const int16_t* shard_idx_40x384x6,
    const uint64_t* abs_off_40x384x6,
    int n_raw_slots,
    int n_io_threads
) {
    return g_la.init_mxfp4_raw(
        shard_paths_utf8, n_shards, shard_idx_40x384x6, abs_off_40x384x6,
        n_raw_slots, n_io_threads
    );
}

EXPORT_API int em_init_lookahead_q2q3_hybrid(
    const char* cache_dir_utf8,
    const uint8_t* fmts_40,
    const uint64_t* strides_40,
    const uint8_t* qbin_bitmap_40x384,
    const char* const* shard_paths_utf8,
    int n_shards,
    const int16_t* shard_idx_40x384x6,
    const uint64_t* abs_off_40x384x6,
    int n_q2_slots,
    int n_q3_slots,
    int n_io_threads
) {
    return g_la.init_q2q3_hybrid(
        cache_dir_utf8, fmts_40, strides_40, qbin_bitmap_40x384,
        shard_paths_utf8, n_shards, shard_idx_40x384x6, abs_off_40x384x6,
        n_q2_slots, n_q3_slots, n_io_threads
    );
}

EXPORT_API int em_read_mxfp4_raw_sync(int li, int eid, uint8_t* dst_buf) {
    return g_la.read_mxfp4_raw_sync(li, eid, dst_buf);
}

EXPORT_API int em_set_lookahead_gate(
    int layer_idx,
    const int8_t* w_int8_384x5120,
    const float* row_scale_384,
    const float* bias_384
) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS_V10) return -1;
    if (w_int8_384x5120 == nullptr || row_scale_384 == nullptr || bias_384 == nullptr) return -2;
    const size_t nbytes = static_cast<size_t>(MAX_EXPERTS_L) * D_HIDDEN;
    if (g_la.gate_w[layer_idx] == nullptr) {
        g_la.gate_w[layer_idx] = new int8_t[nbytes];
    }
    memcpy(g_la.gate_w[layer_idx], w_int8_384x5120, nbytes);
    for (int e = 0; e < MAX_EXPERTS_L; ++e) {
        g_la.gate_row_scale[layer_idx][e] = row_scale_384[e];
        g_la.gate_bias[layer_idx][e]      = bias_384[e];
        int32_t s = 0;
        const int8_t* row = g_la.gate_w[layer_idx] + static_cast<size_t>(e) * D_HIDDEN;
        for (int k = 0; k < D_HIDDEN; ++k) s += static_cast<int32_t>(row[k]);
        g_la.gate_row_sum[layer_idx][e] = static_cast<float>(s);
    }
    g_la.gate_ready[layer_idx] = true;
    return 0;
}

EXPORT_API void em_set_lookahead_config(
    int enabled, int lead_d1, int lead_d2, int lead_d3,
    int pred_k1, int pred_k2, int pred_k3, int max_enq_per_layer
) {
    {
        std::lock_guard<std::mutex> lk(g_la.pred_mtx);
        g_la.lead_d[0] = lead_d1; g_la.lead_d[1] = lead_d2; g_la.lead_d[2] = lead_d3;
        g_la.lead_d[3] = 0;       g_la.lead_d[4] = 0;       g_la.lead_d[5] = 0;
        g_la.pred_k[0] = pred_k1; g_la.pred_k[1] = pred_k2; g_la.pred_k[2] = pred_k3;
        g_la.pred_k[3] = 0;       g_la.pred_k[4] = 0;       g_la.pred_k[5] = 0;
        g_la.max_enq_per_layer = (max_enq_per_layer < 1) ? 1 : ((max_enq_per_layer > 6) ? 6 : max_enq_per_layer);
    }
    g_la.enabled.store((enabled != 0 && g_la.initialized) ? 1 : 0, std::memory_order_release);
}

EXPORT_API void em_set_lookahead_config_v2(
    int enabled, const int32_t* lead_d_6, const int32_t* pred_k_6, int max_enq_per_layer
) {
    {
        std::lock_guard<std::mutex> lk(g_la.pred_mtx);
        for (int h = 0; h < LA_MAX_HORIZONS; ++h) {
            int d = (lead_d_6 != nullptr) ? static_cast<int>(lead_d_6[h]) : 0;
            int k = (pred_k_6 != nullptr) ? static_cast<int>(pred_k_6[h]) : 0;
            if (d < 0) d = 0;
            if (k < 0) k = 0;
            if (k > 12) k = 12;
            g_la.lead_d[h] = d;
            g_la.pred_k[h] = k;
        }
        g_la.max_enq_per_layer = (max_enq_per_layer < 1) ? 1 : ((max_enq_per_layer > 12) ? 12 : max_enq_per_layer);
    }
    g_la.enabled.store((enabled != 0 && g_la.initialized) ? 1 : 0, std::memory_order_release);
}

EXPORT_API void em_set_lookahead_prompt_prior(const float* prior_40x384, float alpha) {
    std::lock_guard<std::mutex> lk(g_la.prior_mtx);
    if (prior_40x384 == nullptr || !(alpha > 0.0f)) {
        g_la.has_prompt_prior = false;
        g_la.prior_alpha.store(0.0f, std::memory_order_release);
        return;
    }
    memcpy(
        g_la.prompt_prior,
        prior_40x384,
        static_cast<size_t>(NUM_LAYERS_V41) * MAX_EXPERTS_L * sizeof(float)
    );
    g_la.has_prompt_prior = true;
    g_la.prior_alpha.store(alpha, std::memory_order_release);
}

EXPORT_API void em_lookahead_submit_layer_x(uint64_t tok_id, int src_li, const void* x_bf16_ptr) {
    g_la.cur_tok_id.store(tok_id, std::memory_order_release);
    g_la.cur_layer.store(src_li, std::memory_order_release);
    g_la.submit_layer_x(tok_id, src_li, x_bf16_ptr);
}

EXPORT_API int em_lookahead_try_resolve(
    int li, int eid, int wait_if_loading,
    uint64_t* out_ptr, uint8_t* out_fmt, int* out_slot_id
) {
    uint64_t ptr = 0ULL;
    uint8_t  fmt = 0u;
    int      sid = -1;
    if (!g_la.try_resolve(li, eid, wait_if_loading != 0, ptr, fmt, sid)) {
        return 0;
    }
    if (out_ptr != nullptr)     *out_ptr     = ptr;
    if (out_fmt != nullptr)     *out_fmt     = fmt;
    if (out_slot_id != nullptr) *out_slot_id = sid;
    return 1;
}

EXPORT_API void em_lookahead_unpin_slot(int slot_id) {
    g_la.unpin_slots(&slot_id, 1);
}

EXPORT_API void em_clear_lookahead_staging() {
    g_la.clear_staging();
}

EXPORT_API void em_reset_lookahead_stats() {
    g_la.reset_stats();
}

EXPORT_API void em_get_lookahead_stats(int64_t* out_stats_7) {
    if (out_stats_7 == nullptr) return;
    out_stats_7[0] = g_la.stat_enqueued.load(std::memory_order_relaxed);
    out_stats_7[1] = g_la.stat_completed.load(std::memory_order_relaxed);
    out_stats_7[2] = g_la.stat_stale_dropped.load(std::memory_order_relaxed);
    out_stats_7[3] = g_la.stat_hits_ready.load(std::memory_order_relaxed);
    out_stats_7[4] = g_la.stat_hits_waited.load(std::memory_order_relaxed);
    out_stats_7[5] = g_la.stat_evictions.load(std::memory_order_relaxed);
    out_stats_7[6] = g_la.stat_io_errors.load(std::memory_order_relaxed);
}

EXPORT_API int em_drain_lookahead_hits(int32_t* out_li, int32_t* out_eid, int max_n) {
    return g_la.drain_hits(out_li, out_eid, max_n);
}

EXPORT_API int em_copy_lookahead_slot(int layer_idx, int eid, void* dst_buf, size_t dst_bytes) {
    return g_la.copy_and_release_slot(layer_idx, eid, dst_buf, dst_bytes);
}

EXPORT_API void em_clear_ablation_mask() {
    memset(g_ablate_mask, 0, sizeof(g_ablate_mask));
    g_ablate_active.store(0, std::memory_order_release);
}

EXPORT_API void em_set_ablation_mask(const int32_t* layers, const int32_t* eids, int n_pairs) {
    memset(g_ablate_mask, 0, sizeof(g_ablate_mask));
    int cnt = 0;
    if (layers != nullptr && eids != nullptr && n_pairs > 0) {
        for (int i = 0; i < n_pairs; ++i) {
            int li = layers[i];
            int e  = eids[i];
            if (li >= 0 && li < MAX_LAYERS_V10 && e >= 0 && e < MAX_EXPERTS_L) {
                g_ablate_mask[li][e] = 1;
                ++cnt;
            }
        }
    }
    g_ablate_active.store(cnt > 0 ? 1 : 0, std::memory_order_release);
}

EXPORT_API void em_clear_gpu_hub_mask() {
    memset(g_gpu_hub_mask, 0, sizeof(g_gpu_hub_mask));
    memset(g_gpu_hub_layer_cnt, 0, sizeof(g_gpu_hub_layer_cnt));
    g_gpu_hub_active.store(0, std::memory_order_release);
}

EXPORT_API void em_set_gpu_hub_mask(int li, const int32_t* hub_ids, int n_hubs) {
    if (li < 0) {
        em_clear_gpu_hub_mask();
        return;
    }
    if (li >= MAX_LAYERS_V10) return;
    memset(g_gpu_hub_mask[li], 0, MAX_EXPERTS_L);
    int lcnt = 0;
    if (hub_ids != nullptr && n_hubs > 0) {
        for (int i = 0; i < n_hubs; ++i) {
            int e = hub_ids[i];
            if (e >= 0 && e < MAX_EXPERTS_L) {
                if (g_gpu_hub_mask[li][e] == 0) {
                    g_gpu_hub_mask[li][e] = 1;
                    ++lcnt;
                }
            }
        }
    }
    g_gpu_hub_layer_cnt[li] = lcnt;
    int any = 0;
    for (int l = 0; l < MAX_LAYERS_V10; ++l) {
        if (g_gpu_hub_layer_cnt[l] > 0) { any = 1; break; }
    }
    g_gpu_hub_active.store(any, std::memory_order_release);
}

EXPORT_API void em_shutdown_lookahead_store() {
    g_la.shutdown();
    em_clear_ablation_mask();
}

// ============================================================================
// INTRA-LAYER RAM-FIRST + ASYNC-SSD CONCURRENT QUEUE EXPORTS
// ============================================================================
EXPORT_API void em_set_intra_layer_queue(int enabled) {
    g_intra_layer_queue.store(enabled != 0 ? 1 : 0, std::memory_order_release);
}

EXPORT_API int em_get_intra_layer_queue() {
    return g_intra_layer_queue.load(std::memory_order_acquire);
}

EXPORT_API void em_set_ilq_promote_min_hits(int ilq_min, int la_min) {
    std::lock_guard<std::mutex> lk(g_la.mtx);
    g_la.promote_min_hits    = (ilq_min < 1) ? 1 : ((ilq_min > 255) ? 255 : ilq_min);
    g_la.la_promote_min_hits = (la_min  < 1) ? 1 : ((la_min  > 255) ? 255 : la_min);
}

EXPORT_API void em_reset_ilq_miss_seen() {
    std::lock_guard<std::mutex> lk(g_la.mtx);
    memset(g_la.miss_seen, 0, sizeof(g_la.miss_seen));
}

EXPORT_API void em_decay_ilq_miss_seen() {
    std::lock_guard<std::mutex> lk(g_la.mtx);
    for (int li = 0; li < NUM_LAYERS_V41; ++li) {
        for (int e = 0; e < MAX_EXPERTS_L; ++e) {
            g_la.miss_seen[li][e] >>= 1;
        }
    }
}

EXPORT_API int em_is_lookahead_initialized() {
    return g_la.initialized ? 1 : 0;
}

EXPORT_API void em_reset_ilq_stats() {
    g_la.reset_ilq_stats();
}

EXPORT_API void em_get_ilq_stats(int64_t* out_stats_6) {
    if (out_stats_6 == nullptr) return;
    out_stats_6[0] = g_la.stat_ilq_layers.load(std::memory_order_relaxed);
    out_stats_6[1] = g_la.stat_ilq_ram_experts.load(std::memory_order_relaxed);
    out_stats_6[2] = g_la.stat_ilq_ssd_experts.load(std::memory_order_relaxed);
    out_stats_6[3] = g_la.stat_ilq_la_waited.load(std::memory_order_relaxed);
    out_stats_6[4] = g_la.stat_ilq_zc_promoted.load(std::memory_order_relaxed);
    out_stats_6[5] = g_la.stat_ilq_io_errors.load(std::memory_order_relaxed);
}

EXPORT_API int em_ilq_push_free_slot(uint8_t fmt, uint64_t ptr) {
    return g_la.ilq_push_free_slot(fmt, ptr);
}

EXPORT_API int em_ilq_free_slot_count(uint8_t fmt) {
    return g_la.ilq_free_slot_count(fmt);
}

EXPORT_API int em_ilq_drain_promoted(
    int32_t* out_li, int32_t* out_eid, uint8_t* out_fmt, uint64_t* out_ptr, int max_n
) {
    return g_la.ilq_drain_promoted(out_li, out_eid, out_fmt, out_ptr, max_n);
}

EXPORT_API int em_ilq_reclaim_free_slots(uint8_t* out_fmt, uint64_t* out_ptr, int max_n) {
    return g_la.ilq_reclaim_free_slots(out_fmt, out_ptr, max_n);
}

EXPORT_API void em_get_last_routing(int32_t* out_idx, float* out_sc, int32_t* out_k, int n_layers) {
    int nl = (n_layers < MAX_LAYERS_V10) ? n_layers : MAX_LAYERS_V10;
    for (int li = 0; li < nl; ++li) {
        int k = g_v20_last_k[li];
        if (k < 0) k = 0;
        if (k > 6) k = 6;
        if (out_k) out_k[li] = k;
        if (out_idx) {
            for (int j = 0; j < 6; ++j) out_idx[li * 6 + j] = (j < k) ? g_v20_last_idx[li][j] : -1;
        }
        if (out_sc) {
            for (int j = 0; j < 6; ++j) out_sc[li * 6 + j] = (j < k) ? g_v20_last_sc[li][j] : 0.0f;
        }
    }
}

EXPORT_API void em_get_last_corridor_health(float* out_mass, int32_t* out_nsel, int n_layers) {
    int nl = (n_layers < MAX_LAYERS_V10) ? n_layers : MAX_LAYERS_V10;
    for (int li = 0; li < nl; ++li) {
        if (out_mass) out_mass[li] = g_v20_last_ram_mass[li];
        if (out_nsel) out_nsel[li] = g_v20_last_n_sel[li];
    }
}

EXPORT_API void em_get_last_skipped_routing(int32_t* out_idx, float* out_sc, int32_t* out_k, int n_layers) {
    int nl = (n_layers < MAX_LAYERS_V10) ? n_layers : MAX_LAYERS_V10;
    for (int li = 0; li < nl; ++li) {
        int k = g_v20_last_skip_k[li];
        if (k < 0) k = 0;
        if (k > 6) k = 6;
        if (out_k) out_k[li] = k;
        if (out_idx) {
            for (int j = 0; j < 6; ++j) out_idx[li * 6 + j] = (j < k) ? g_v20_last_skip_idx[li][j] : -1;
        }
        if (out_sc) {
            for (int j = 0; j < 6; ++j) out_sc[li * 6 + j] = (j < k) ? g_v20_last_skip_sc[li][j] : 0.0f;
        }
    }
}

EXPORT_API void em_set_elastic_routing(
    int enabled, int min_k, int max_k, const int32_t* per_layer_exact_n, int n_layers
) {
    g_v20_elastic.enabled = (enabled != 0) ? 1 : 0;
    g_v20_elastic.min_k = (min_k < 0) ? 0 : ((min_k > 6) ? 6 : min_k);
    const int mk_lo = (g_v20_elastic.min_k > 1) ? g_v20_elastic.min_k : 1;
    g_v20_elastic.max_k = (max_k < mk_lo) ? mk_lo : ((max_k > 6) ? 6 : max_k);
    for (int i = 0; i < MAX_LAYERS_V10; ++i) {
        int v = 1;
        if (per_layer_exact_n != nullptr && i < n_layers) {
            v = static_cast<int>(per_layer_exact_n[i]);
        }
        if (v < 0) v = 0;
        if (v > g_v20_elastic.max_k) v = g_v20_elastic.max_k;
        g_v20_elastic.exact_top_n[i] = v;
    }
}

EXPORT_API int em_get_elastic_enabled() {
    return g_v20_elastic.enabled;
}

EXPORT_API void em_set_elastic_mass_floor(float mass_floor) {
    if (!(mass_floor >= 0.0f)) mass_floor = 0.0f;
    if (mass_floor > 1.0f) mass_floor = 1.0f;
    g_v20_elastic.mass_floor = mass_floor;
}

EXPORT_API float em_get_elastic_mass_floor() {
    return g_v20_elastic.mass_floor;
}

// Shared S=1 Intra-Layer RAM-First + Async-SSD Concurrent Queue helper (100% bit-exact FP64 sum -> BF16 RNE)
static int run_s1_ilq_overlap(
    PersistentV10Pool* pool,
    const V13SegmentDesc& seg,
    int li,
    float full_denom,
    int n_ram,
    const int32_t* ram_idx, const float* ram_sc, const uint64_t* ram_ptrs, const uint8_t* ram_fmts,
    int n_true_miss,
    const int32_t* miss_idx, const float* miss_sc,
    int n_la_load,
    const int32_t* la_idx, const float* la_sc, const int* la_sids
) {
    if (n_ram < 0 || (n_true_miss <= 0 && n_la_load <= 0)) return -1;
    uint8_t ilq_fmt = 0;
    if (n_true_miss > 0) {
        if (!g_la.can_ilq_read_all(li, miss_idx, n_true_miss, ilq_fmt)) return -1;
        if (!g_la.ilq_dispatch_batch(li, miss_idx, n_true_miss, ilq_fmt)) return -1;
    }

    // Queue 1 (RAM + READY lookahead): compute IMMEDIATELY into exact FP64 while leaving 2-4 headroom CPUs
    // parked for NVMe worker threads (zero spin-barrier preemption convoy!)
    const float mul = seg.r_scale / full_denom;
    static alignas(64) double s_ilq_partial_f64[D_HIDDEN];
    static alignas(64) double s_ilq_miss_f64[D_HIDDEN];
    if (n_ram > 0) {
        float q1_wts[8];
        for (int q = 0; q < n_ram; ++q) {
            q1_wts[q] = ram_sc[q] * mul;
        }
        pool->run_s1_weighted_ptrs(
            li, g_plan.x_host_ptr, true,
            n_ram, ram_idx, q1_wts, ram_ptrs, ram_fmts,
            seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
            s_ilq_partial_f64, /*out_mode=*/4, false
        );
    }

    // Wait for Queue 2 NVMe reads (already overlapped behind Queue 1!)
    uint64_t ilq_ptrs[ILQ_MAX_SLOTS] = {0};
    uint8_t  ilq_fmts[ILQ_MAX_SLOTS] = {0};
    uint64_t la_ptrs[8] = {0};
    uint8_t  la_fmts[8] = {0};
    const bool ok_ilq = (n_true_miss == 0) || g_la.ilq_wait_batch(ilq_fmt, n_true_miss, ilq_ptrs, ilq_fmts);
    const bool ok_la  = (n_la_load == 0)   || g_la.wait_pinned_loading_batch(li, la_idx, la_sids, n_la_load, la_ptrs, la_fmts);
    if (!ok_ilq || !ok_la) {
        if (n_true_miss > 0) g_la.ilq_promote_and_release(li, ilq_fmt, n_true_miss, false);
        return -1;
    }

    // Assemble Queue 2 (urgent ILQ misses + resolved lookahead-loading misses)
    int32_t  q2_idx[8];
    float    q2_wts[8];
    uint64_t q2_ptrs[8];
    uint8_t  q2_fmts[8];
    int n_q2 = 0;
    for (int q = 0; q < n_true_miss; ++q) {
        q2_idx[n_q2]  = miss_idx[q];
        q2_wts[n_q2]  = miss_sc[q] * mul;
        q2_ptrs[n_q2] = ilq_ptrs[q];
        q2_fmts[n_q2] = ilq_fmts[q];
        ++n_q2;
    }
    for (int q = 0; q < n_la_load; ++q) {
        q2_idx[n_q2]  = la_idx[q];
        q2_wts[n_q2]  = la_sc[q] * mul;
        q2_ptrs[n_q2] = la_ptrs[q];
        q2_fmts[n_q2] = la_fmts[q];
        ++n_q2;
    }

    // Queue 2 compute: if n_ram > 0 combine exact FP64 -> BF16 RNE; if n_ram == 0 compute directly to BF16!
    if (n_ram > 0) {
        pool->run_s1_weighted_ptrs(
            li, g_plan.x_host_ptr, true,
            n_q2, q2_idx, q2_wts, q2_ptrs, q2_fmts,
            seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
            s_ilq_miss_f64, /*out_mode=*/3, false
        );
        sum_f64_to_bf16_rne_5120(
            s_ilq_partial_f64, s_ilq_miss_f64,
            static_cast<uint16_t*>(g_plan.out_host_ptr)
        );
        g_la.ilq_record_ram_touches(li, ram_idx, n_ram);
    } else {
        pool->run_s1_weighted_ptrs(
            li, g_plan.x_host_ptr, true,
            n_q2, q2_idx, q2_wts, q2_ptrs, q2_fmts,
            seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
            g_plan.out_host_ptr, /*out_mode=*/1, false
        );
    }
    if (n_true_miss > 0) {
        g_la.ilq_promote_and_release(li, ilq_fmt, n_true_miss, true);
    }

    // Update Module:A last-seen experts (all n_ram + n_q2 sorted ascending)
    if (li >= 0 && li < MAX_LAYERS_V10) {
        int32_t all_e[16];
        int nt = 0;
        for (int q = 0; q < n_ram && nt < 16; ++q) all_e[nt++] = ram_idx[q];
        for (int q = 0; q < n_q2  && nt < 16; ++q) all_e[nt++] = q2_idx[q];
        for (int a = 1; a < nt; ++a) {
            int32_t ke = all_e[a];
            int b = a - 1;
            while (b >= 0 && all_e[b] > ke) { all_e[b + 1] = all_e[b]; --b; }
            all_e[b + 1] = ke;
        }
        int pk = (nt < 8) ? nt : 8;
        for (int q = 0; q < pk; ++q) g_prev_eids[li][q] = all_e[q];
        g_prev_k[li] = pk;
    }

    g_la.stat_ilq_layers.fetch_add(1, std::memory_order_relaxed);
    g_la.stat_ilq_ram_experts.fetch_add(n_ram, std::memory_order_relaxed);
    g_la.stat_ilq_ssd_experts.fetch_add(n_true_miss, std::memory_order_relaxed);
    g_la.stat_ilq_la_waited.fetch_add(n_la_load, std::memory_order_relaxed);
    return 0;
}

EXPORT_API int em_run_all_segments_s1(
    int start_seg, int resume_cpu_first, int32_t token_seq,
    float adapt_tau, float adapt_r_min,
    int sync_mode, int h2d_mode, int sync_tail, int prefetch_l3_mode,
    double* out_timings_ms, int32_t* out_eff_k_pair
) {
    if (!g_cuda.ready || g_plan.n_segs <= 0) return -9999;
    uint64_t la_tok_id = g_la.cur_tok_id.load(std::memory_order_acquire);
    if (start_seg == 0 && resume_cpu_first == 0) {
        la_tok_id = g_la.cur_tok_id.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
        g_la.cur_layer.store(0, std::memory_order_release);
        if (g_la.enabled.load(std::memory_order_relaxed) != 0) {
            g_la.submit_token_start(la_tok_id, g_v20_last_idx, g_v20_last_k);
        }
        memset(g_v20_last_k, 0, sizeof(g_v20_last_k));
        memset(g_v20_last_skip_k, 0, sizeof(g_v20_last_skip_k));
        for (int li_r = 0; li_r < MAX_LAYERS_V10; ++li_r) {
            g_v20_last_ram_mass[li_r] = 1.0f;
            g_v20_last_n_sel[li_r]    = 6;
        }
    }
    PersistentV10Pool* pool = get_v10_pool();
    const bool do_prof = (out_timings_ms != nullptr);
    const double tick_to_ms = 1000.0 / static_cast<double>(pool->get_qpc_freq());
    const bool ilq_on = (g_intra_layer_queue.load(std::memory_order_relaxed) != 0);

    int64_t t_all0 = do_prof ? v13_qpc_now() : 0;
    int64_t ticks_gpu_wait = 0;
    int64_t ticks_cpu = 0;
    int64_t ticks_h2d_post = 0;
    int64_t ticks_tail = 0;
    int64_t ticks_sh_exp = 0;

    int32_t eff_k_sum = 0;
    int32_t eff_k_cnt = 0;

    void* const def_s = g_plan.def_stream;
    void* const sh_s  = g_plan.sh_stream;
    void* const ev_d  = g_plan.ev_d2h;
    void* const ev_sh = g_plan.ev_sh_done;
    void* const ev_tl = g_plan.ev_tail;

    for (int s = start_seg; s < g_plan.n_segs; ++s) {
        const V13SegmentDesc& seg = g_plan.segs[s];
        const bool is_par = (seg.seg_type == SEG_PARALLEL);

        if (!(s == start_seg && resume_cpu_first != 0)) {
            int64_t tg0 = do_prof ? v13_qpc_now() : 0;
            if (is_par) {
                int rc = g_cuda.graph_launch(seg.g_chain_exec, def_s);
                if (rc != 0) return -10000 - rc;
                rc = g_cuda.event_record(ev_d, def_s);
                if (rc != 0) return -11000 - rc;
                rc = g_cuda.graph_launch(seg.g_shared_exec, def_s);
                if (rc != 0) return -13000 - rc;
                rc = g_cuda.event_record(ev_sh, def_s);
                if (rc != 0) return -14000 - rc;
            } else {
                int rc = g_cuda.graph_launch(seg.g_chain_exec, def_s);
                if (rc != 0) return -10000 - rc;
                rc = g_cuda.event_record(ev_d, def_s);
                if (rc != 0) return -11000 - rc;
                rc = g_cuda.stream_wait_event(sh_s, ev_d, 0u);
                if (rc != 0) return -12000 - rc;
                rc = g_cuda.graph_launch(seg.g_shared_exec, sh_s);
                if (rc != 0) return -13000 - rc;
                rc = g_cuda.event_record(ev_sh, sh_s);
                if (rc != 0) return -14000 - rc;
            }

            bool pf_active = false;
            if (prefetch_l3_mode != 0 && !is_par) {
                (void)g_cuda.stream_query(def_s);
                pf_active = pool->begin_l3_prefetch(seg.layer_idx, seg.is_hash);
            }

            if (sync_mode == 0 && g_plan.flag_host_ptr != nullptr) {
                if (!pf_active) (void)g_cuda.stream_query(def_s);
                volatile int32_t* fp = g_plan.flag_host_ptr + s;
                int spins = 0;
                while (*fp != token_seq) {
                    _mm_pause();
                    if (++spins > 4000000) {
                        int rc = g_cuda.event_sync(ev_d);
                        if (rc != 0) { if (pf_active) pool->end_l3_prefetch(); return -15000 - rc; }
                        break;
                    }
                }
                _mm_lfence();
            } else if (sync_mode == 1) {
                if (!pf_active) (void)g_cuda.stream_query(def_s);
                while (true) {
                    int qrc = g_cuda.event_query(ev_d);
                    if (qrc == 0) break;
                    if (qrc != 600) { if (pf_active) pool->end_l3_prefetch(); return -16000 - qrc; }
                    _mm_pause();
                }
            } else {
                int rc = g_cuda.event_sync(ev_d);
                if (rc != 0) { if (pf_active) pool->end_l3_prefetch(); return -17000 - rc; }
            }
            if (pf_active) pool->end_l3_prefetch();
            if (do_prof) ticks_gpu_wait += (v13_qpc_now() - tg0);

            // Publish current layer & trigger async NVMe lookahead prefetch for L+d (non-blocking, < 1 us!)
            g_la.cur_layer.store(seg.layer_idx, std::memory_order_release);
            if (g_la.enabled.load(std::memory_order_relaxed) != 0 && seg.layer_idx >= 0 && seg.layer_idx < (NUM_LAYERS_V41 - 1)) {
                g_la.submit_layer_x(la_tok_id, seg.layer_idx, g_plan.x_host_ptr);
            }
        }

        int k_use = (seg.is_hash != 0)
            ? seg.k_raw
            : _select_adaptive_k_c(g_plan.sc_host_ptr, seg.k_min, seg.k_max, adapt_tau, adapt_r_min);

        int cpu_rc = 0;
        int64_t tc0 = do_prof ? v13_qpc_now() : 0;
        if (g_v20_elastic.enabled != 0 && seg.is_hash == 0 && seg.layer_idx >= 0 && seg.layer_idx < MAX_LAYERS_V10) {
            const int li = seg.layer_idx;
            const int k_raw_l = (seg.k_raw > 6) ? 6 : seg.k_raw;
            const int max_k_l = (g_v20_elastic.max_k < seg.k_max) ? g_v20_elastic.max_k : seg.k_max;
            // Strictly restrict elastic selection to true Top-max_k_l (never inject out-of-Top-K Rank-5/6 experts!)
            const int cand_k_l = (max_k_l < k_raw_l) ? max_k_l : k_raw_l;
            const int min_k_l = (g_v20_elastic.min_k < cand_k_l) ? g_v20_elastic.min_k : cand_k_l;
            int req_n = static_cast<int>(g_v20_elastic.exact_top_n[li]);
            if (req_n < 0) req_n = 0;
            if (req_n > cand_k_l) req_n = cand_k_l;

            // Compute exact Top-cand_k_l score sum BEFORE any miss compaction (used by mass_floor & MMSE Zero-Renorm!)
            static float g_v20_miss_full_denom[MAX_LAYERS_V10] = {0.0f};
            float full_denom = 1e-20f;
            bool is_resumed_compacted = false;
            for (int j = 0; j < cand_k_l; ++j) {
                if (g_plan.idx_host_ptr[j] < 0) is_resumed_compacted = true;
                else full_denom += g_plan.sc_host_ptr[j];
            }
            if (is_resumed_compacted && g_v20_miss_full_denom[li] > full_denom) {
                full_denom = g_v20_miss_full_denom[li];
            }

            int32_t  c_idx[8];
            float    c_sc[8];
            uint64_t c_ptrs[8];
            uint8_t  c_fmts[8];
            int      pinned_sids[8];
            int      n_pinned = 0;
            int      n_ch = 0;
            int      n_sel = 0; // total selected experts (CPU + GPU hot hubs)
            int      n_miss = 0;
            int32_t  sel_eids[8];
            int      n_sel_eids = 0;
            float    sel_score_sum = 0.0f;
            const bool la_on = (g_la.enabled.load(std::memory_order_relaxed) != 0);
            const bool abl_on = (g_ablate_active.load(std::memory_order_relaxed) != 0);
            const bool hub_on = (g_gpu_hub_active.load(std::memory_order_relaxed) != 0 && g_gpu_hub_layer_cnt[li] > 0);

            // Fast pre-check: if any mandatory Step-1 CPU expert is guaranteed missing (neither RAM nor staging),
            // avoid stalling on LOADING slots for sibling experts before returning to Python!
            bool step1_has_hard_miss = false;
            if (la_on && !ilq_on) {
                for (int j = 0; j < req_n && j < cand_k_l; ++j) {
                    const int32_t e = g_plan.idx_host_ptr[j];
                    if (e >= 0 && e < MAX_EXPERTS_L
                        && !(abl_on && g_ablate_mask[li][e] != 0)
                        && !(hub_on && g_gpu_hub_mask[li][e] != 0)
                        && g_expert_ptrs[li][e] == 0ULL
                        && g_la.slot_map[li][e].load(std::memory_order_acquire) < 0) {
                        step1_has_hard_miss = true;
                        break;
                    }
                }
            }

            // Step 1: Mandatory exact top-N (GPU hubs satisfy in-place; CPU checks RAM then lookahead staging!)
            for (int j = 0; j < req_n && j < cand_k_l; ++j) {
                const int32_t e = g_plan.idx_host_ptr[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[li][e] != 0) continue; // pure zero-ablation: output = 0.0, zero substitute!
                if (hub_on && g_gpu_hub_mask[li][e] != 0) {
                    sel_eids[n_sel_eids++] = e;
                    sel_score_sum += g_plan.sc_host_ptr[j];
                    ++n_sel;
                    continue; // GPU hot-hub handles this expert in parallel!
                }
                uint64_t p = g_expert_ptrs[li][e];
                uint8_t  f = g_expert_fmt[li][e];
                if (p == 0ULL && la_on) {
                    int sid = -1;
                    if (g_la.try_resolve(li, e, (!ilq_on && !step1_has_hard_miss), p, f, sid)) {
                        pinned_sids[n_pinned++] = sid;
                    }
                }
                sel_eids[n_sel_eids++] = e;
                sel_score_sum += g_plan.sc_host_ptr[j];
                c_idx[n_ch]  = e;
                c_sc[n_ch]   = g_plan.sc_host_ptr[j];
                c_ptrs[n_ch] = p;
                c_fmts[n_ch] = f;
                ++n_ch;
                ++n_sel;
                if (p == 0ULL) ++n_miss;
            }
            // Step 2: Fill remaining slots up to `cand_k_l` from GPU hubs, IN-RAM, OR READY-IN-STAGING hits (0 ms stall!)
            for (int j = req_n; j < cand_k_l && n_sel < cand_k_l; ++j) {
                const int32_t e = g_plan.idx_host_ptr[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[li][e] != 0) continue;
                bool dup = false;
                for (int q = 0; q < n_sel_eids; ++q) { if (sel_eids[q] == e) { dup = true; break; } }
                if (dup) continue;
                if (hub_on && g_gpu_hub_mask[li][e] != 0) {
                    sel_eids[n_sel_eids++] = e;
                    sel_score_sum += g_plan.sc_host_ptr[j];
                    ++n_sel;
                    continue;
                }
                uint64_t p = g_expert_ptrs[li][e];
                uint8_t  f = g_expert_fmt[li][e];
                if (p == 0ULL && la_on) {
                    int sid = -1;
                    if (g_la.try_resolve(li, e, false, p, f, sid, /*allow_promote=*/false)) {
                        pinned_sids[n_pinned++] = sid;
                    }
                }
                if (p != 0ULL) {
                    sel_eids[n_sel_eids++] = e;
                    sel_score_sum += g_plan.sc_host_ptr[j];
                    c_idx[n_ch]  = e;
                    c_sc[n_ch]   = g_plan.sc_host_ptr[j];
                    c_ptrs[n_ch] = p;
                    c_fmts[n_ch] = f;
                    ++n_ch;
                    ++n_sel;
                }
            }
            const bool periph_on = (g_periph_active.load(std::memory_order_relaxed) != 0);
            // Step 2.5: Optional Layer Weight-Mass Floor (default 0.0f -> 100% disabled)
            // If resident (CPU + GPU-hub + 0.5x periphery K256 credit) weight mass ratio < mass_floor,
            // promote highest-ranked unselected Top-K!
            const float m_floor = g_v20_elastic.mass_floor;
            if (m_floor > 0.0f && !is_resumed_compacted && full_denom > 1e-19f) {
                float periph_credit = 0.0f;
                if (periph_on && n_miss == 0) {
                    const int q2m_c = g_v19_q2_mode.load(std::memory_order_relaxed);
                    bool ok_q = (q2m_c == 1 || q2m_c == 3);
                    for (int q = 0; q < n_ch && ok_q; ++q) {
                        if (c_fmts[q] != FMT_Q2_G64 && c_fmts[q] != FMT_Q3_G64 && c_fmts[q] != FMT_Q3_K256) ok_q = false;
                    }
                    if (ok_q) {
                        for (int j = req_n; j < cand_k_l; ++j) {
                            const int32_t e = g_plan.idx_host_ptr[j];
                            if (e < 0 || e >= MAX_EXPERTS_L) continue;
                            if (abl_on && g_ablate_mask[li][e] != 0) continue;
                            bool dup = false;
                            for (int q = 0; q < n_sel_eids; ++q) { if (sel_eids[q] == e) { dup = true; break; } }
                            if (!dup && g_periph_ptrs[li][e] != 0ULL) {
                                periph_credit += 0.5f * g_plan.sc_host_ptr[j];
                            }
                        }
                    }
                }
                for (int j = req_n; j < cand_k_l && n_sel < cand_k_l && ((sel_score_sum + periph_credit) / full_denom) < m_floor; ++j) {
                    const int32_t e = g_plan.idx_host_ptr[j];
                    if (e < 0 || e >= MAX_EXPERTS_L) continue;
                    if (abl_on && g_ablate_mask[li][e] != 0) continue;
                    bool dup = false;
                    for (int q = 0; q < n_sel_eids; ++q) { if (sel_eids[q] == e) { dup = true; break; } }
                    if (dup) continue;
                    if (hub_on && g_gpu_hub_mask[li][e] != 0) {
                        sel_eids[n_sel_eids++] = e;
                        sel_score_sum += g_plan.sc_host_ptr[j];
                        ++n_sel;
                        continue;
                    }
                    uint64_t p = g_expert_ptrs[li][e];
                    uint8_t  f = g_expert_fmt[li][e];
                    if (p == 0ULL && la_on) {
                        int sid = -1;
                        if (g_la.try_resolve(li, e, (!ilq_on && n_miss == 0), p, f, sid)) {
                            pinned_sids[n_pinned++] = sid;
                        }
                    }
                    sel_eids[n_sel_eids++] = e;
                    sel_score_sum += g_plan.sc_host_ptr[j];
                    c_idx[n_ch]  = e;
                    c_sc[n_ch]   = g_plan.sc_host_ptr[j];
                    c_ptrs[n_ch] = p;
                    c_fmts[n_ch] = f;
                    ++n_ch;
                    ++n_sel;
                    if (p == 0ULL) { ++n_miss; periph_credit = 0.0f; }
                }
            }
            // Step 3: Guarantee at least `min_k_l` genuine Top-K experts run
            for (int j = req_n; j < cand_k_l && n_sel < min_k_l; ++j) {
                const int32_t e = g_plan.idx_host_ptr[j];
                if (e < 0 || e >= MAX_EXPERTS_L) continue;
                if (abl_on && g_ablate_mask[li][e] != 0) continue;
                bool dup = false;
                for (int q = 0; q < n_sel_eids; ++q) { if (sel_eids[q] == e) { dup = true; break; } }
                if (!dup) {
                    if (hub_on && g_gpu_hub_mask[li][e] != 0) {
                        sel_eids[n_sel_eids++] = e;
                        sel_score_sum += g_plan.sc_host_ptr[j];
                        ++n_sel;
                        continue;
                    }
                    uint64_t p = g_expert_ptrs[li][e];
                    uint8_t  f = g_expert_fmt[li][e];
                    if (p == 0ULL && la_on) {
                        int sid = -1;
                        if (g_la.try_resolve(li, e, (!ilq_on && n_miss == 0), p, f, sid)) {
                            pinned_sids[n_pinned++] = sid;
                        }
                    }
                    sel_eids[n_sel_eids++] = e;
                    sel_score_sum += g_plan.sc_host_ptr[j];
                    c_idx[n_ch]  = e;
                    c_sc[n_ch]   = g_plan.sc_host_ptr[j];
                    c_ptrs[n_ch] = p;
                    c_fmts[n_ch] = f;
                    ++n_ch;
                    ++n_sel;
                    if (p == 0ULL) ++n_miss;
                }
            }

            // Step 3.5: Zero-SSD Periphery K256 Fill (fast elastic pass ONLY when n_miss == 0,
            // guaranteeing K256 never enters Exact / Tier 1 / Tier 2 / ILQ / Python miss retry!)
            int32_t periph_eids[8];
            int n_periph_eids = 0;
            if (periph_on && n_miss == 0 && !is_resumed_compacted && n_sel < cand_k_l) {
                const int q2m_p = g_v19_q2_mode.load(std::memory_order_relaxed);
                const int pool_nt_p = pool->get_num_threads();
                bool all_c_q = (q2m_p == 1 || q2m_p == 3) && (pool_nt_p > 0);
                for (int q = 0; q < n_ch && all_c_q; ++q) {
                    if (c_fmts[q] != FMT_Q2_G64 && c_fmts[q] != FMT_Q3_G64 && c_fmts[q] != FMT_Q3_K256) all_c_q = false;
                }
                if (all_c_q) {
                    for (int j = req_n; j < cand_k_l && n_sel < cand_k_l && n_ch < pool_nt_p && n_ch < 6; ++j) {
                        const int32_t e = g_plan.idx_host_ptr[j];
                        if (e < 0 || e >= MAX_EXPERTS_L) continue;
                        if (abl_on && g_ablate_mask[li][e] != 0) continue;
                        bool dup = false;
                        for (int q = 0; q < n_sel_eids; ++q) { if (sel_eids[q] == e) { dup = true; break; } }
                        if (dup) continue;
                        const uint64_t pp = g_periph_ptrs[li][e];
                        if (pp != 0ULL) {
                            sel_eids[n_sel_eids++] = e;
                            periph_eids[n_periph_eids++] = e;
                            sel_score_sum += 0.5f * g_plan.sc_host_ptr[j];
                            c_idx[n_ch]  = e;
                            c_sc[n_ch]   = g_plan.sc_host_ptr[j];
                            c_ptrs[n_ch] = pp;
                            c_fmts[n_ch] = FMT_Q3_K256;
                            ++n_ch;
                            ++n_sel;
                        }
                    }
                    if (n_periph_eids > 0) {
                        g_periph_hits.fetch_add(n_periph_eids, std::memory_order_relaxed);
                    }
                }
            }

            k_use = n_sel;
            g_v20_last_ram_mass[li] = (full_denom > 1e-19f) ? (sel_score_sum / full_denom) : 1.0f;
            g_v20_last_n_sel[li]    = n_sel;
            if (!is_resumed_compacted) {
                int n_sk = 0;
                const float inv_fd = (full_denom > 1e-19f) ? (1.0f / full_denom) : 0.0f;
                for (int j = 0; j < cand_k_l && n_sk < 6; ++j) {
                    const int32_t e = g_plan.idx_host_ptr[j];
                    if (e < 0 || e >= MAX_EXPERTS_L) continue;
                    if (abl_on && g_ablate_mask[li][e] != 0) continue;
                    bool is_sel = false;
                    for (int q = 0; q < n_sel_eids; ++q) {
                        if (sel_eids[q] == e) { is_sel = true; break; }
                    }
                    bool is_per = false;
                    if (is_sel && n_periph_eids > 0) {
                        for (int q = 0; q < n_periph_eids; ++q) {
                            if (periph_eids[q] == e) { is_per = true; break; }
                        }
                    }
                    if (!is_sel || is_per) {
                        g_v20_last_skip_idx[li][n_sk] = e;
                        g_v20_last_skip_sc[li][n_sk]  = (is_per ? 0.5f : 1.0f) * g_plan.sc_host_ptr[j] * inv_fd;
                        ++n_sk;
                    }
                }
                g_v20_last_skip_k[li] = n_sk;
            }
            bool el_ilq_done = false;
            if (n_miss > 0 && (ilq_on || la_on)) {
                int32_t  ram_idx[8], miss_idx[8], la_idx[8];
                float    ram_sc[8],  miss_sc[8],  la_sc[8];
                uint64_t ram_ptrs[8];
                uint8_t  ram_fmts[8];
                int      la_sids[8];
                int n_ram = 0, n_true_miss = 0, n_la_load = 0;
                for (int q = 0; q < n_ch; ++q) {
                    if (c_ptrs[q] != 0ULL) {
                        ram_idx[n_ram]  = c_idx[q];
                        ram_sc[n_ram]   = c_sc[q];
                        ram_ptrs[n_ram] = c_ptrs[q];
                        ram_fmts[n_ram] = c_fmts[q];
                        ++n_ram;
                    } else {
                        uint64_t lp = 0ULL; uint8_t lf = 0; int lsid = -1; bool is_load = false;
                        if (la_on && g_la.try_resolve_or_pin_loading(li, c_idx[q], lp, lf, lsid, is_load)) {
                            pinned_sids[n_pinned++] = lsid;
                            if (!is_load) {
                                ram_idx[n_ram]  = c_idx[q];
                                ram_sc[n_ram]   = c_sc[q];
                                ram_ptrs[n_ram] = lp;
                                ram_fmts[n_ram] = lf;
                                ++n_ram;
                            } else {
                                la_idx[n_la_load]  = c_idx[q];
                                la_sc[n_la_load]   = c_sc[q];
                                la_sids[n_la_load] = lsid;
                                ++n_la_load;
                            }
                        } else {
                            miss_idx[n_true_miss] = c_idx[q];
                            miss_sc[n_true_miss]  = c_sc[q];
                            ++n_true_miss;
                        }
                    }
                }
                if (n_true_miss == 0 && n_la_load == 0) {
                    // All lookahead slots finished in the meantime!
                    for (int q = 0; q < n_ram; ++q) {
                        c_idx[q] = ram_idx[q]; c_sc[q] = ram_sc[q];
                        c_ptrs[q] = ram_ptrs[q]; c_fmts[q] = ram_fmts[q];
                    }
                    n_miss = 0;
                } else if (ilq_on && (n_ram > 0 || n_true_miss > 0)) {
                    if (run_s1_ilq_overlap(
                            pool, seg, li, full_denom,
                            n_ram, ram_idx, ram_sc, ram_ptrs, ram_fmts,
                            n_true_miss, miss_idx, miss_sc,
                            n_la_load, la_idx, la_sc, la_sids) == 0) {
                        g_v20_miss_full_denom[li] = 0.0f;
                        for (int q = 0; q < n_ch && q < 6; ++q) {
                            g_v20_last_idx[li][q] = c_idx[q];
                            g_v20_last_sc[li][q]  = c_sc[q];
                        }
                        g_v20_last_k[li] = (n_ch < 6) ? n_ch : 6;
                        if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                        cpu_rc = 0;
                        el_ilq_done = true;
                    }
                } else if (n_true_miss == 0 && n_la_load > 0) {
                    uint64_t lptrs[8] = {0}; uint8_t lfmts[8] = {0};
                    if (g_la.wait_pinned_loading_batch(li, la_idx, la_sids, n_la_load, lptrs, lfmts)) {
                        for (int q = 0; q < n_la_load; ++q) {
                            ram_idx[n_ram] = la_idx[q]; ram_sc[n_ram] = la_sc[q];
                            ram_ptrs[n_ram] = lptrs[q]; ram_fmts[n_ram] = lfmts[q];
                            ++n_ram;
                        }
                        for (int q = 0; q < n_ram; ++q) {
                            c_idx[q] = ram_idx[q]; c_sc[q] = ram_sc[q];
                            c_ptrs[q] = ram_ptrs[q]; c_fmts[q] = ram_fmts[q];
                        }
                        n_miss = 0;
                    }
                }
            }
            if (el_ilq_done) {
                // Already completed via Intra-Layer Queueing!
            } else if (n_miss > 0) {
                if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                g_v20_miss_full_denom[li] = full_denom;
                // Compact ONLY the chosen CPU experts into `idx_host_ptr[0..k_raw_l-1]` (padding tail with -1)
                // so the Python miss handler fetches ONLY the mandatory missing expert(s), never GPU hubs or cold tails!
                int32_t* w_idx = const_cast<int32_t*>(g_plan.idx_host_ptr);
                float*   w_sc  = const_cast<float*>(g_plan.sc_host_ptr);
                for (int q = 0; q < n_ch; ++q) {
                    w_idx[q] = c_idx[q];
                    w_sc[q]  = c_sc[q];
                }
                for (int q = n_ch; q < k_raw_l; ++q) {
                    w_idx[q] = -1;
                    w_sc[q]  = 0.0f;
                }
                cpu_rc = -1;
            } else {
                g_v20_miss_full_denom[li] = 0.0f;
                // MMSE Zero-Renorm: preserve each kept CPU expert's EXACT official Top-K weight
                // `sc[j] * (r_scale / full_denom)` (bit-identical between queued & non-queued paths!)
                const float mul = seg.r_scale / full_denom;
                float q_wts[8];
                for (int q = 0; q < n_ch; ++q) q_wts[q] = c_sc[q] * mul;

                for (int q = 0; q < n_ch && q < 6; ++q) {
                    g_v20_last_idx[li][q] = c_idx[q];
                    g_v20_last_sc[li][q]  = c_sc[q];
                }
                g_v20_last_k[li] = (n_ch < 6) ? n_ch : 6;
                if (n_ch == 0) {
                    memset(g_plan.out_host_ptr, 0, static_cast<size_t>(D_HIDDEN) * 2u);
                    cpu_rc = 0;
                } else {
                    pool->run_s1_weighted_ptrs(
                        li, g_plan.x_host_ptr, true,
                        n_ch, c_idx, q_wts, c_ptrs, c_fmts,
                        seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
                        g_plan.out_host_ptr, /*out_mode=*/1, /*record_prev=*/true
                    );
                    cpu_rc = 0;
                }
                if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
            }
        } else {
            const int li = seg.layer_idx;
            const bool abl_on = (seg.is_hash == 0 && li >= 0 && li < MAX_LAYERS_V10
                && g_ablate_active.load(std::memory_order_relaxed) != 0);
            const bool hub_on = (seg.is_hash == 0 && li >= 0 && li < MAX_LAYERS_V10
                && g_gpu_hub_active.load(std::memory_order_relaxed) != 0 && g_gpu_hub_layer_cnt[li] > 0);
            const bool la_on  = (g_la.enabled.load(std::memory_order_relaxed) != 0);
            if (seg.is_hash == 0 && li >= 0 && li < MAX_LAYERS_V10) {
                int kn = (k_use < 6) ? k_use : 6;
                for (int q = 0; q < kn; ++q) {
                    g_v20_last_idx[li][q] = g_plan.idx_host_ptr[q];
                    g_v20_last_sc[li][q]  = g_plan.sc_host_ptr[q];
                }
                g_v20_last_k[li] = kn;
            }
            const bool use_unified = (seg.is_hash == 0 && li >= 0 && li < MAX_LAYERS_V10
                && (abl_on || hub_on || la_on || (ilq_on && g_la.initialized)));
            if (use_unified) {
                // Unified Exact Top-K Path: honors Zero-Ablation, Orthogonal GPU-Hub CPU-Skip,
                // Async Lookahead staging, AND 100% Bit-Exact Intra-Layer RAM-First + Async-SSD Queueing!
                static float g_ex_abl_full_denom[MAX_LAYERS_V10] = {0.0f};
                const int k_eff = (k_use > seg.k_raw) ? seg.k_raw : k_use;
                float full_denom = 1e-20f;
                bool is_resumed = false;
                for (int j = 0; j < k_eff; ++j) {
                    if (g_plan.idx_host_ptr[j] < 0) is_resumed = true;
                    else full_denom += g_plan.sc_host_ptr[j];
                }
                if (is_resumed && g_ex_abl_full_denom[li] > full_denom) full_denom = g_ex_abl_full_denom[li];

                int32_t  all_idx[8], ram_idx[8], miss_idx[8], la_idx[8];
                float    all_sc[8],  ram_sc[8],  miss_sc[8],  la_sc[8];
                uint64_t ram_ptrs[8];
                uint8_t  ram_fmts[8];
                int      la_sids[8];
                int      pinned_sids[8];
                int n_all = 0, n_ram = 0, n_true_miss = 0, n_la_load = 0, n_pinned = 0;

                for (int j = 0; j < k_eff; ++j) {
                    const int32_t e = g_plan.idx_host_ptr[j];
                    if (e < 0 || e >= MAX_EXPERTS_L) continue;
                    if (abl_on && g_ablate_mask[li][e] != 0) continue;
                    if (hub_on && g_gpu_hub_mask[li][e] != 0) continue;
                    bool dup = false;
                    for (int q = 0; q < n_all; ++q) { if (all_idx[q] == e) { dup = true; break; } }
                    if (dup) continue;
                    const float sc_j = g_plan.sc_host_ptr[j];
                    all_idx[n_all] = e;
                    all_sc[n_all]  = sc_j;
                    ++n_all;

                    uint64_t p = g_expert_ptrs[li][e];
                    uint8_t  f = g_expert_fmt[li][e];
                    if (p != 0ULL) {
                        ram_idx[n_ram]  = e;
                        ram_sc[n_ram]   = sc_j;
                        ram_ptrs[n_ram] = p;
                        ram_fmts[n_ram] = f;
                        ++n_ram;
                    } else if (la_on) {
                        int sid = -1; bool is_load = false;
                        if (g_la.try_resolve_or_pin_loading(li, e, p, f, sid, is_load)) {
                            pinned_sids[n_pinned++] = sid;
                            if (!is_load) {
                                ram_idx[n_ram]  = e;
                                ram_sc[n_ram]   = sc_j;
                                ram_ptrs[n_ram] = p;
                                ram_fmts[n_ram] = f;
                                ++n_ram;
                            } else {
                                la_idx[n_la_load]  = e;
                                la_sc[n_la_load]   = sc_j;
                                la_sids[n_la_load] = sid;
                                ++n_la_load;
                            }
                        } else {
                            miss_idx[n_true_miss] = e;
                            miss_sc[n_true_miss]  = sc_j;
                            ++n_true_miss;
                        }
                    } else {
                        miss_idx[n_true_miss] = e;
                        miss_sc[n_true_miss]  = sc_j;
                        ++n_true_miss;
                    }
                }

                if (n_all == 0) {
                    g_ex_abl_full_denom[li] = 0.0f;
                    memset(g_plan.out_host_ptr, 0, static_cast<size_t>(D_HIDDEN) * 2u);
                    if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                    cpu_rc = 0;
                } else if (n_true_miss == 0 && n_la_load == 0) {
                    // 100% RAM/READY hit fast path (exact `sc[q] * (r_scale / full_denom)` matching ILQ!)
                    g_ex_abl_full_denom[li] = 0.0f;
                    const float mul = seg.r_scale / full_denom;
                    float q_wts[8];
                    for (int q = 0; q < n_ram; ++q) q_wts[q] = ram_sc[q] * mul;
                    pool->run_s1_weighted_ptrs(
                        li, g_plan.x_host_ptr, true,
                        n_ram, ram_idx, q_wts, ram_ptrs, ram_fmts,
                        seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
                        g_plan.out_host_ptr, /*out_mode=*/1, /*record_prev=*/true
                    );
                    cpu_rc = 0;
                    if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                } else if (ilq_on && (n_ram > 0 || n_true_miss > 0)
                           && run_s1_ilq_overlap(
                               pool, seg, li, full_denom,
                               n_ram, ram_idx, ram_sc, ram_ptrs, ram_fmts,
                               n_true_miss, miss_idx, miss_sc,
                               n_la_load, la_idx, la_sc, la_sids) == 0) {
                    g_ex_abl_full_denom[li] = 0.0f;
                    if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                    cpu_rc = 0;
                } else if (n_true_miss == 0 && n_la_load > 0) {
                    uint64_t lptrs[8] = {0}; uint8_t lfmts[8] = {0};
                    if (g_la.wait_pinned_loading_batch(li, la_idx, la_sids, n_la_load, lptrs, lfmts)) {
                        for (int q = 0; q < n_la_load; ++q) {
                            ram_idx[n_ram] = la_idx[q]; ram_sc[n_ram] = la_sc[q];
                            ram_ptrs[n_ram] = lptrs[q]; ram_fmts[n_ram] = lfmts[q];
                            ++n_ram;
                        }
                        g_ex_abl_full_denom[li] = 0.0f;
                        const float mul = seg.r_scale / full_denom;
                        float q_wts[8];
                        for (int q = 0; q < n_ram; ++q) q_wts[q] = ram_sc[q] * mul;
                        pool->run_s1_weighted_ptrs(
                            li, g_plan.x_host_ptr, true,
                            n_ram, ram_idx, q_wts, ram_ptrs, ram_fmts,
                            seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
                            g_plan.out_host_ptr, /*out_mode=*/1, /*record_prev=*/true
                        );
                        cpu_rc = 0;
                        if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                    } else {
                        if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                        if (abl_on || hub_on) {
                            g_ex_abl_full_denom[li] = full_denom;
                            int32_t* w_idx = const_cast<int32_t*>(g_plan.idx_host_ptr);
                            float*   w_sc  = const_cast<float*>(g_plan.sc_host_ptr);
                            for (int q = 0; q < n_all; ++q) { w_idx[q] = all_idx[q]; w_sc[q] = all_sc[q]; }
                            for (int q = n_all; q < seg.k_raw; ++q) { w_idx[q] = -1; w_sc[q] = 0.0f; }
                        }
                        cpu_rc = -1;
                    }
                } else {
                    if (n_pinned > 0) g_la.unpin_slots(pinned_sids, n_pinned);
                    if (abl_on || hub_on) {
                        g_ex_abl_full_denom[li] = full_denom;
                        int32_t* w_idx = const_cast<int32_t*>(g_plan.idx_host_ptr);
                        float*   w_sc  = const_cast<float*>(g_plan.sc_host_ptr);
                        for (int q = 0; q < n_all; ++q) { w_idx[q] = all_idx[q]; w_sc[q] = all_sc[q]; }
                        for (int q = n_all; q < seg.k_raw; ++q) { w_idx[q] = -1; w_sc[q] = 0.0f; }
                    }
                    cpu_rc = -1;
                }
            } else {
                cpu_rc = pool->run_s1_direct(
                    seg.layer_idx, g_plan.x_host_ptr, true,
                    g_plan.idx_host_ptr, g_plan.sc_host_ptr,
                    seg.k_raw, k_use, seg.is_hash != 0, seg.r_scale,
                    seg.swiglu_limit, seg.beta_r_s1, seg.beta_r_s2,
                    g_plan.out_host_ptr, true, nullptr
                );
            }
        }
        if (do_prof) ticks_cpu += (v13_qpc_now() - tc0);

        if (cpu_rc != 0) {
            if (out_eff_k_pair != nullptr) {
                out_eff_k_pair[0] += eff_k_sum;
                out_eff_k_pair[1] += eff_k_cnt;
            }
            if (do_prof) {
                out_timings_ms[0] += ticks_gpu_wait * tick_to_ms;
                out_timings_ms[1] += ticks_cpu * tick_to_ms;
                out_timings_ms[2] += ticks_h2d_post * tick_to_ms;
                out_timings_ms[3] += ticks_tail * tick_to_ms;
                out_timings_ms[4] += (v13_qpc_now() - t_all0) * tick_to_ms;
                out_timings_ms[5] += ticks_sh_exp * tick_to_ms;
            }
            return -(s + 1);
        }

        if (seg.is_hash == 0) {
            eff_k_sum += k_use;
            eff_k_cnt += 1;
        }

        _mm_sfence();

        int64_t th0 = do_prof ? v13_qpc_now() : 0;
        if (do_prof) {
            int sq = g_cuda.event_query(ev_sh);
            if (sq == 600) {
                int64_t tse0 = v13_qpc_now();
                (void)g_cuda.event_sync(ev_sh);
                ticks_sh_exp += (v13_qpc_now() - tse0);
            }
        }
        if (h2d_mode == 0) {
            int rc = g_cuda.memcpy_async(g_plan.mlp_gpu_ptr, g_plan.out_host_ptr, static_cast<size_t>(D_HIDDEN) * 2u, 1, def_s);
            if (rc != 0) return -18000 - rc;
        }
        if (!is_par) {
            int wrc = g_cuda.stream_wait_event(def_s, ev_sh, 0u);
            if (wrc != 0) return -19000 - wrc;
        }
        if (do_prof) ticks_h2d_post += (v13_qpc_now() - th0);
    }

    int64_t ttl0 = do_prof ? v13_qpc_now() : 0;
    if (g_plan.g_tail_exec != nullptr) {
        int rc = g_cuda.graph_launch(g_plan.g_tail_exec, def_s);
        if (rc != 0) return -20000 - rc;
        if (ev_tl != nullptr) {
            rc = g_cuda.event_record(ev_tl, def_s);
            if (rc != 0) return -21000 - rc;
        }
        (void)g_cuda.stream_query(def_s);
        if (sync_tail != 0) {
            if (ev_tl != nullptr && sync_mode <= 1) {
                while (true) {
                    int qrc = g_cuda.event_query(ev_tl);
                    if (qrc == 0) break;
                    if (qrc != 600) return -22000 - qrc;
                    _mm_pause();
                }
            } else if (ev_tl != nullptr) {
                rc = g_cuda.event_sync(ev_tl);
                if (rc != 0) return -23000 - rc;
            } else {
                rc = g_cuda.stream_sync(def_s);
                if (rc != 0) return -24000 - rc;
            }
        }
    }
    if (do_prof) {
        ticks_tail += (v13_qpc_now() - ttl0);
        out_timings_ms[0] += ticks_gpu_wait * tick_to_ms;
        out_timings_ms[1] += ticks_cpu * tick_to_ms;
        out_timings_ms[2] += ticks_h2d_post * tick_to_ms;
        out_timings_ms[3] += ticks_tail * tick_to_ms;
        out_timings_ms[4] += (v13_qpc_now() - t_all0) * tick_to_ms;
        out_timings_ms[5] += ticks_sh_exp * tick_to_ms;
    }
    if (out_eff_k_pair != nullptr) {
        out_eff_k_pair[0] += eff_k_sum;
        out_eff_k_pair[1] += eff_k_cnt;
    }
    return 0;
}


// ============================================================================
// V15 EXPORT: BATCH PER-SEGMENT LAYER-WISE BETA_S1 / BETA_S2 UPDATE
// ============================================================================
EXPORT_API void em_update_all_segment_betas(int n_segs, const float* br1_arr, const float* br2_arr) {
    if (br1_arr == nullptr || br2_arr == nullptr) return;
    int lim = std::min(n_segs, MAX_LAYERS_V10);
    for (int s = 0; s < lim; ++s) {
        g_plan.segs[s].beta_r_s1 = br1_arr[s];
        g_plan.segs[s].beta_r_s2 = br2_arr[s];
    }
}

// ============================================================================
// V19 EXPORTS: AVX-512 VNNI / AVX2 INT8 DOT + BATCH-MATRIX PREFILL + MICROBENCH
// ============================================================================

EXPORT_API int em_host_supports_avx512_vnni() {
#ifdef _WIN32
    if (!em_host_supports_avx512()) return 0;
    int ext[4] = {0, 0, 0, 0};
    __cpuidex(ext, 7, 0);
    // CPUID.(EAX=7, ECX=0):ECX.AVX512_VNNI[bit 11]
    return ((ext[2] & (1 << 11)) != 0) ? 1 : 0;
#else
    return 0;
#endif
}

EXPORT_API void em_set_q2_kernel_mode(int mode) {
    if (mode < 0) mode = 0;
    if (mode > 3) mode = 3;
    g_v19_q2_mode.store(mode, std::memory_order_release);
}

EXPORT_API int em_get_q2_kernel_mode() {
    return g_v19_q2_mode.load(std::memory_order_acquire);
}

EXPORT_API void em_set_fused_batch_enabled(int enable) {
    g_v41_fused_batch.store(enable != 0 ? 1 : 0, std::memory_order_release);
}

EXPORT_API int em_get_fused_batch_enabled() {
    return g_v41_fused_batch.load(std::memory_order_acquire);
}

EXPORT_API int em_q2q3_prefill_batch_vnni(
    int layer_idx, const void* x_ptr, int x_is_bf16, int S,
    const int32_t* idx_i32_ptr, const float* sc_f32_ptr,
    int k_raw, int k_use, int is_hash, float routed_scaling_factor,
    float swiglu_limit, float beta_r_s1, float beta_r_s2,
    void* out_ptr, int out_is_bf16,
    int32_t* missing_eids_out, int max_missing
) {
    return get_v10_pool()->run_prefill_layer_direct(
        layer_idx, x_ptr, x_is_bf16 != 0, S,
        idx_i32_ptr, sc_f32_ptr, k_raw, k_use, is_hash != 0, routed_scaling_factor,
        swiglu_limit, beta_r_s1, beta_r_s2,
        out_ptr, out_is_bf16,
        missing_eids_out, max_missing
    );
}

EXPORT_API int em_run_batch_fused_v41(
    int layer_idx, const void* x_ptr, int x_is_bf16, int S,
    const int32_t* idx_i32_ptr, const float* sc_f32_ptr,
    int k_raw, int k_use, int is_hash, float routed_scaling_factor,
    float swiglu_limit, float beta_r_s1, float beta_r_s2,
    void* out_ptr, int out_is_bf16,
    int32_t* missing_eids_out, int max_missing
) {
    return get_v10_pool()->run_prefill_layer_direct(
        layer_idx, x_ptr, x_is_bf16 != 0, S,
        idx_i32_ptr, sc_f32_ptr, k_raw, k_use, is_hash != 0, routed_scaling_factor,
        swiglu_limit, beta_r_s1, beta_r_s2,
        out_ptr, out_is_bf16,
        missing_eids_out, max_missing
    );
}


// ============================================================================
// ZERO-RAM ASYNC WINDOWS IOCP OVERLAPPED READFILE ENGRAM FETCHER (V4.1 L1/L14)
//   - Direct NVMe I/O: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED (with
//     automatic buffered FILE_FLAG_OVERLAPPED fallback when use_direct_io == 0)
//   - CreateIoCompletionPort + 128-slot VirtualAlloc 8KB-aligned bounce pool (1.0 MiB)
//   - Dedicated C++ I/O worker thread for S=1 async prefetch (L1 prioritized before L14)
//   - Streaming 64-row (128-IO QD) IOCP batch fetcher with within-batch dedup
//   - Bit-exact FP8-E4M3FN (`g_fp8_e4m3_lut`) * UE8M0 (`g_ue8m0_lut`) -> BF16 RNE
//   - Optional fixed VirtualAlloc 4-way set-associative hot N-gram cache (0..128 MiB)
// ============================================================================

static constexpr int    ENGRAM_NUM_TABLES    = 2;     // slot 0 = L1, slot 1 = L14
static constexpr int    ENGRAM_DIM           = 256;   // 256 FP8 weights -> 256 BF16 outputs
static constexpr int    ENGRAM_SCALES        = 8;     // 8 UE8M0 scales (group size 32)
static constexpr int    ENGRAM_ROWS_PER_TOK  = 24;    // 3 n-gram orders x 8 heads -> 6144 BF16
static constexpr int    ENGRAM_BOUNCE_SLOTS  = 128;   // 128 x 8 KiB = 1.0 MiB VirtualAlloc pool
static constexpr size_t ENGRAM_BOUNCE_STRIDE = 8192ULL;
static constexpr size_t ENGRAM_SECTOR_SIZE   = 4096ULL;
static constexpr int    ENGRAM_MAX_CONC_ROWS = ENGRAM_BOUNCE_SLOTS / 2; // 64 concurrent rows = 128 I/Os

static inline void dequant_engram_row_bf16(
    const uint8_t* __restrict w256,
    const uint8_t* __restrict s8,
    uint16_t* __restrict dst_bf16
) {
    for (int g = 0; g < ENGRAM_SCALES; ++g) {
        const float sc = g_ue8m0_lut[s8[g]];
        const uint8_t* wp = w256 + (g << 5);
        uint16_t* dp = dst_bf16 + (g << 5);
        for (int i = 0; i < 32; ++i) {
            dp[i] = f32_to_bf16_rne(g_fp8_e4m3_lut[wp[i]] * sc);
        }
    }
}

struct alignas(16) EngramCacheEntry {
    uint64_t tag;                   // bit 63 = valid, bit 62 = table slot (0/1), bits 0..61 = row_id
    uint8_t  w[ENGRAM_DIM];
    uint8_t  s[ENGRAM_SCALES];
};

struct alignas(16) EngramCacheSet {
    EngramCacheEntry ways[4];
    uint32_t         rr;
    uint32_t         pad[3];
};

struct EngramTableDesc {
#ifdef _WIN32
    HANDLE   hfile = INVALID_HANDLE_VALUE;
#endif
    uint64_t w_off     = 0ULL;
    uint64_t s_off     = 0ULL;
    uint64_t nrows     = 0ULL;
    bool     direct_io = false;
};

#ifdef _WIN32
struct EngramIoOp {
    OVERLAPPED ov;        // MUST remain first member for LPOVERLAPPED -> EngramIoOp* cast
    int        slot_id;   // bounce slot [0..127]
    int        row_idx;   // active row index ([0..47] for S=1, [0..63] for batch)
    int        is_scale;  // 0 = weight (256 B), 1 = scale (8 B)
    uint32_t   sub_off;   // byte offset inside bounce buffer
    uint32_t   need_len;  // 256 or 8
    uint32_t   req_len;   // ReadFile transfer size (4096/8192 for direct, 256/8 for buffered)
};
#endif

struct EngramS1Job {
    uint64_t  tok_seq = 0ULL;
    bool      has_slot[ENGRAM_NUM_TABLES] = { false, false };
    int64_t   ids[ENGRAM_NUM_TABLES][ENGRAM_ROWS_PER_TOK];
    uint16_t* dst[ENGRAM_NUM_TABLES] = { nullptr, nullptr };
};

class EngramIOCPEngine {
public:
    EngramIOCPEngine() {
#ifdef _WIN32
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        qpc_freq_ = (f.QuadPart > 0) ? f.QuadPart : 10000000LL;
#endif
        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            slot_active_tok_[t].store(UINT64_MAX, std::memory_order_relaxed);
            slot_done_tok_[t].store(UINT64_MAX - 1ULL, std::memory_order_relaxed);
            slot_err_[t].store(0, std::memory_order_relaxed);
        }
    }

    ~EngramIOCPEngine() {
        shutdown();
    }

    int init(
        const char* path_l1_utf8, uint64_t w_off1, uint64_t s_off1, uint64_t nrows1,
        const char* path_l14_utf8, uint64_t w_off14, uint64_t s_off14, uint64_t nrows14,
        int cache_mb, int use_direct_io
    ) {
        init_luts();
        shutdown();
#ifndef _WIN32
        (void)path_l1_utf8; (void)w_off1; (void)s_off1; (void)nrows1;
        (void)path_l14_utf8; (void)w_off14; (void)s_off14; (void)nrows14;
        (void)cache_mb; (void)use_direct_io;
        return -1;
#else
        if (cache_mb < 0) cache_mb = 0;
        if (cache_mb > 128) cache_mb = 128;

        iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (iocp_ == nullptr) {
            shutdown();
            return -2;
        }

        int opened = 0;
        if (path_l1_utf8 != nullptr && path_l1_utf8[0] != '\0') {
            if (!open_table(0, path_l1_utf8, w_off1, s_off1, nrows1, use_direct_io != 0)) {
                shutdown();
                return -3;
            }
            ++opened;
        }
        if (path_l14_utf8 != nullptr && path_l14_utf8[0] != '\0') {
            if (!open_table(1, path_l14_utf8, w_off14, s_off14, nrows14, use_direct_io != 0)) {
                shutdown();
                return -4;
            }
            ++opened;
        }
        if (opened == 0) {
            shutdown();
            return -5;
        }

        // Fixed 1.0 MiB (128 x 8 KiB) page-aligned VirtualAlloc bounce pool for Direct I/O
        bounce_bytes_ = static_cast<size_t>(ENGRAM_BOUNCE_SLOTS) * ENGRAM_BOUNCE_STRIDE;
        bounce_base_ = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, bounce_bytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        );
        if (bounce_base_ == nullptr) {
            shutdown();
            return -6;
        }

        // Optional fixed VirtualAlloc 4-way set-associative hot N-gram RAM cache (0..128 MiB)
        if (cache_mb > 0) {
            const size_t req_bytes = static_cast<size_t>(cache_mb) * 1024ULL * 1024ULL;
            const size_t n_sets = req_bytes / sizeof(EngramCacheSet);
            if (n_sets > 0) {
                const size_t alloc_bytes = n_sets * sizeof(EngramCacheSet);
                void* p = VirtualAlloc(nullptr, alloc_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (p == nullptr) {
                    shutdown();
                    return -7;
                }
                cache_sets_  = static_cast<EngramCacheSet*>(p);
                cache_nsets_ = n_sets;
                cache_bytes_ = alloc_bytes;
            }
        }

        reset_stats();
        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            slot_active_tok_[t].store(UINT64_MAX, std::memory_order_relaxed);
            slot_done_tok_[t].store(UINT64_MAX - 1ULL, std::memory_order_relaxed);
            slot_err_[t].store(0, std::memory_order_relaxed);
        }
        stopping_      = false;
        s1_pending_    = false;
        s1_inflight_   = false;
        batch_running_ = false;
        initialized_   = true;
        worker_ = std::thread(&EngramIOCPEngine::worker_loop, this);
        return 0;
#endif
    }

    int prefetch_s1(
        uint64_t tok_seq,
        const int64_t* ids_l1_24, void* dst_bf16_l1,
        const int64_t* ids_l14_24, void* dst_bf16_l14
    ) {
        if (!initialized_) return -1;
        std::unique_lock<std::mutex> lk(req_mtx_);
        idle_cv_.wait(lk, [&]() {
            return stopping_ || (!s1_pending_ && !s1_inflight_ && !batch_running_);
        });
        if (stopping_ || !initialized_) return -2;

        pending_job_.tok_seq = tok_seq;
        pending_job_.has_slot[0] = (ids_l1_24 != nullptr && dst_bf16_l1 != nullptr);
        pending_job_.has_slot[1] = (ids_l14_24 != nullptr && dst_bf16_l14 != nullptr);
        pending_job_.dst[0] = static_cast<uint16_t*>(dst_bf16_l1);
        pending_job_.dst[1] = static_cast<uint16_t*>(dst_bf16_l14);
        if (pending_job_.has_slot[0]) {
            memcpy(pending_job_.ids[0], ids_l1_24, ENGRAM_ROWS_PER_TOK * sizeof(int64_t));
        }
        if (pending_job_.has_slot[1]) {
            memcpy(pending_job_.ids[1], ids_l14_24, ENGRAM_ROWS_PER_TOK * sizeof(int64_t));
        }

        // Arm per-slot completion sentinels BEFORE releasing req_mtx_ so wait_s1 cannot race
        const uint64_t not_done_sentinel = tok_seq ^ 1ULL;
        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            slot_err_[t].store(0, std::memory_order_relaxed);
            slot_done_tok_[t].store(not_done_sentinel, std::memory_order_release);
            slot_active_tok_[t].store(tok_seq, std::memory_order_release);
        }

        s1_pending_ = true;
        lk.unlock();
        worker_cv_.notify_one();
        return 0;
    }

    int wait_s1(int slot_0_or_1, uint64_t tok_seq) {
        if (!initialized_ || slot_0_or_1 < 0 || slot_0_or_1 >= ENGRAM_NUM_TABLES) return -1;
        // 2-ns lock-free fast path when prefetch already completed behind GPU compute
        if (slot_done_tok_[slot_0_or_1].load(std::memory_order_acquire) == tok_seq) {
            return slot_err_[slot_0_or_1].load(std::memory_order_relaxed);
        }
        if (slot_active_tok_[slot_0_or_1].load(std::memory_order_acquire) != tok_seq) {
            return -2; // tok_seq was not submitted (or already superseded)
        }

        const int64_t t0 = qpc_now();
        {
            std::unique_lock<std::mutex> lk(wait_mtx_);
            wait_cv_.wait(lk, [&]() {
                return stopping_ ||
                       slot_done_tok_[slot_0_or_1].load(std::memory_order_acquire) == tok_seq ||
                       slot_active_tok_[slot_0_or_1].load(std::memory_order_acquire) != tok_seq;
            });
        }
        const int64_t dt = qpc_now() - t0;
        if (dt > 0) {
            const int64_t us = (dt * 1000000LL) / qpc_freq_;
            stat_wait_us_.fetch_add(us, std::memory_order_relaxed);
        }
        if (slot_done_tok_[slot_0_or_1].load(std::memory_order_acquire) != tok_seq) {
            return -3;
        }
        return slot_err_[slot_0_or_1].load(std::memory_order_relaxed);
    }

    int fetch_batch(int slot_0_or_1, const int64_t* ids_Sx24, int S, void* dst_bf16_Sx6144) {
        if (!initialized_ || slot_0_or_1 < 0 || slot_0_or_1 >= ENGRAM_NUM_TABLES) return -1;
        if (S <= 0) return 0;
        if (ids_Sx24 == nullptr || dst_bf16_Sx6144 == nullptr) return -2;

        {
            std::unique_lock<std::mutex> lk(req_mtx_);
            idle_cv_.wait(lk, [&]() {
                return stopping_ || (!s1_pending_ && !s1_inflight_ && !batch_running_);
            });
            if (stopping_ || !initialized_) return -3;
            batch_running_ = true;
        }

        int rc = execute_batch_job(slot_0_or_1, ids_Sx24, S, static_cast<uint16_t*>(dst_bf16_Sx6144));

        {
            std::lock_guard<std::mutex> lk(req_mtx_);
            batch_running_ = false;
        }
        idle_cv_.notify_all();
        return rc;
    }

    void get_stats(int64_t* out_stats_6) const {
        if (out_stats_6 == nullptr) return;
        out_stats_6[0] = stat_rows_req_.load(std::memory_order_relaxed);
        out_stats_6[1] = stat_cache_hits_.load(std::memory_order_relaxed);
        out_stats_6[2] = stat_nvme_reads_.load(std::memory_order_relaxed);
        out_stats_6[3] = stat_nvme_bytes_.load(std::memory_order_relaxed);
        out_stats_6[4] = stat_wait_us_.load(std::memory_order_relaxed);
        out_stats_6[5] = stat_io_errors_.load(std::memory_order_relaxed);
    }

    void reset_stats() {
        stat_rows_req_.store(0, std::memory_order_relaxed);
        stat_cache_hits_.store(0, std::memory_order_relaxed);
        stat_nvme_reads_.store(0, std::memory_order_relaxed);
        stat_nvme_bytes_.store(0, std::memory_order_relaxed);
        stat_wait_us_.store(0, std::memory_order_relaxed);
        stat_io_errors_.store(0, std::memory_order_relaxed);
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk1(req_mtx_);
            std::lock_guard<std::mutex> lk2(wait_mtx_);
            stopping_ = true;
        }
        worker_cv_.notify_all();
        wait_cv_.notify_all();
        idle_cv_.notify_all();

        if (worker_.joinable()) {
            worker_.join();
        }

#ifdef _WIN32
        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            if (tables_[t].hfile != INVALID_HANDLE_VALUE) {
                CloseHandle(tables_[t].hfile);
                tables_[t].hfile = INVALID_HANDLE_VALUE;
            }
            tables_[t].w_off     = 0ULL;
            tables_[t].s_off     = 0ULL;
            tables_[t].nrows     = 0ULL;
            tables_[t].direct_io = false;
        }
        if (iocp_ != nullptr) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (bounce_base_ != nullptr) {
            VirtualFree(bounce_base_, 0, MEM_RELEASE);
            bounce_base_  = nullptr;
            bounce_bytes_ = 0;
        }
        if (cache_sets_ != nullptr) {
            VirtualFree(cache_sets_, 0, MEM_RELEASE);
            cache_sets_  = nullptr;
            cache_nsets_ = 0;
            cache_bytes_ = 0;
        }
#endif
        s1_pending_    = false;
        s1_inflight_   = false;
        batch_running_ = false;
        stopping_      = false;
        initialized_   = false;
    }

private:
    static inline int64_t qpc_now() {
#ifdef _WIN32
        LARGE_INTEGER li;
        QueryPerformanceCounter(&li);
        return li.QuadPart;
#else
        return 0;
#endif
    }

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    static inline uint64_t make_cache_tag(int tbl, uint64_t rid) {
        return (1ULL << 63) | (static_cast<uint64_t>(tbl & 1) << 62) | (rid & 0x3FFFFFFFFFFFFFFFULL);
    }

    inline bool cache_lookup_dequant(int tbl, uint64_t rid, uint16_t* dst_bf16) const {
        if (cache_sets_ == nullptr || cache_nsets_ == 0) return false;
        const uint64_t tag = make_cache_tag(tbl, rid);
        const size_t sidx = static_cast<size_t>(mix64(tag) % cache_nsets_);
        const EngramCacheSet& st = cache_sets_[sidx];
        for (int w = 0; w < 4; ++w) {
            if (st.ways[w].tag == tag) {
                dequant_engram_row_bf16(st.ways[w].w, st.ways[w].s, dst_bf16);
                return true;
            }
        }
        return false;
    }

    inline void cache_insert(int tbl, uint64_t rid, const uint8_t* w256, const uint8_t* s8) {
        if (cache_sets_ == nullptr || cache_nsets_ == 0) return;
        const uint64_t tag = make_cache_tag(tbl, rid);
        const size_t sidx = static_cast<size_t>(mix64(tag) % cache_nsets_);
        EngramCacheSet& st = cache_sets_[sidx];
        int victim = -1;
        for (int w = 0; w < 4; ++w) {
            if (st.ways[w].tag == tag) {
                return; // already cached
            }
            if (st.ways[w].tag == 0ULL && victim < 0) {
                victim = w;
            }
        }
        if (victim < 0) {
            victim = static_cast<int>(st.rr & 3u);
            st.rr = (st.rr + 1u) & 3u;
        }
        EngramCacheEntry& e = st.ways[victim];
        e.tag = tag;
        memcpy(e.w, w256, ENGRAM_DIM);
        memcpy(e.s, s8, ENGRAM_SCALES);
    }

#ifdef _WIN32
    bool open_table(
        int slot, const char* path_utf8, uint64_t w_off, uint64_t s_off, uint64_t nrows, bool req_direct
    ) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path_utf8, -1, nullptr, 0);
        if (wlen <= 0) return false;
        std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
        MultiByteToWideChar(CP_UTF8, 0, path_utf8, -1, wpath.data(), wlen);

        HANDLE h = INVALID_HANDLE_VALUE;
        bool is_direct = false;
        if (req_direct) {
            h = CreateFileW(
                wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
            if (h != INVALID_HANDLE_VALUE) {
                is_direct = true;
            }
        }
        if (h == INVALID_HANDLE_VALUE) {
            h = CreateFileW(
                wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
            is_direct = false;
        }
        if (h == INVALID_HANDLE_VALUE) return false;

        if (CreateIoCompletionPort(h, iocp_, static_cast<ULONG_PTR>(slot + 1), 0) == nullptr) {
            CloseHandle(h);
            return false;
        }
        tables_[slot].hfile     = h;
        tables_[slot].w_off     = w_off;
        tables_[slot].s_off     = s_off;
        tables_[slot].nrows     = nrows;
        tables_[slot].direct_io = is_direct;
        return true;
    }

    inline bool submit_read_op(int bounce_slot, int row_idx, int tbl_slot, uint64_t rid, bool is_scale) {
        const EngramTableDesc& tbl = tables_[tbl_slot];
        EngramIoOp& op = ops_[bounce_slot];
        memset(&op.ov, 0, sizeof(OVERLAPPED));
        op.slot_id  = bounce_slot;
        op.row_idx  = row_idx;
        op.is_scale = is_scale ? 1 : 0;

        const uint64_t abs_off  = is_scale
            ? (tbl.s_off + rid * static_cast<uint64_t>(ENGRAM_SCALES))
            : (tbl.w_off + rid * static_cast<uint64_t>(ENGRAM_DIM));
        const uint32_t need_len = is_scale
            ? static_cast<uint32_t>(ENGRAM_SCALES)
            : static_cast<uint32_t>(ENGRAM_DIM);
        op.need_len = need_len;

        if (tbl.direct_io) {
            const uint64_t aligned_off = abs_off & ~(ENGRAM_SECTOR_SIZE - 1ULL);
            const uint32_t sub = static_cast<uint32_t>(abs_off - aligned_off);
            const uint32_t rlen = (sub + need_len <= ENGRAM_SECTOR_SIZE)
                ? static_cast<uint32_t>(ENGRAM_SECTOR_SIZE)
                : static_cast<uint32_t>(ENGRAM_SECTOR_SIZE * 2ULL);
            op.ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
            op.sub_off       = sub;
            op.req_len       = rlen;
        } else {
            op.ov.Offset     = static_cast<DWORD>(abs_off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(abs_off >> 32);
            op.sub_off       = 0u;
            op.req_len       = need_len;
        }

        uint8_t* dst_buf = bounce_base_ + static_cast<size_t>(bounce_slot) * ENGRAM_BOUNCE_STRIDE;
        DWORD nread_imm = 0;
        BOOL ok = ReadFile(tbl.hfile, dst_buf, op.req_len, &nread_imm, &op.ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        // Without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, BOTH ok==TRUE and ERROR_IO_PENDING
        // queue a completion packet onto iocp_.
        stat_nvme_reads_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    inline void publish_s1_slot_done(int t, uint64_t tok_seq, int err_code) {
        slot_err_[t].store(err_code, std::memory_order_relaxed);
        slot_done_tok_[t].store(tok_seq, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wait_mtx_);
        }
        wait_cv_.notify_all();
    }

    void execute_s1_job(const EngramS1Job& job) {
        constexpr int MAX_S1_ROWS = ENGRAM_NUM_TABLES * ENGRAM_ROWS_PER_TOK; // 48

        int      pending_tbl[ENGRAM_NUM_TABLES] = { 0, 0 };
        int      err_tbl[ENGRAM_NUM_TABLES]     = { 0, 0 };
        bool     published[ENGRAM_NUM_TABLES]   = { false, false };

        int      row_tbl[MAX_S1_ROWS];
        uint64_t row_rid[MAX_S1_ROWS];
        uint16_t* row_dst[MAX_S1_ROWS];
        int      row_w_slot[MAX_S1_ROWS];
        int      row_s_slot[MAX_S1_ROWS];
        int      row_parts[MAX_S1_ROWS];
        bool     row_failed[MAX_S1_ROWS];
        bool     row_orphaned[MAX_S1_ROWS];
        int      dup_head[MAX_S1_ROWS];
        int      dup_next[MAX_S1_ROWS];
        int      n_active_rows = 0;
        int      next_bounce   = 0;
        int      in_flight     = 0;

        for (int i = 0; i < MAX_S1_ROWS; ++i) {
            dup_head[i] = -1;
            dup_next[i] = -1;
            row_parts[i] = 0;
            row_failed[i] = false;
            row_orphaned[i] = false;
        }

        // Submit L1 (slot 0) FIRST for immediate NVMe priority, then L14 (slot 1) in the same wave!
        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            if (!job.has_slot[t]) {
                publish_s1_slot_done(t, job.tok_seq, 0);
                published[t] = true;
                continue;
            }
            if (tables_[t].hfile == INVALID_HANDLE_VALUE) {
                publish_s1_slot_done(t, job.tok_seq, -10 - t);
                published[t] = true;
                continue;
            }
            const int active_start_t = n_active_rows;
            uint16_t* dup_dst[ENGRAM_ROWS_PER_TOK];
            int dup_owner[ENGRAM_ROWS_PER_TOK];
            int n_dups_t = 0;

            for (int r = 0; r < ENGRAM_ROWS_PER_TOK; ++r) {
                stat_rows_req_.fetch_add(1, std::memory_order_relaxed);
                const int64_t rid_s = job.ids[t][r];
                uint16_t* dst = job.dst[t] + static_cast<size_t>(r) * ENGRAM_DIM;
                if (rid_s < 0 || static_cast<uint64_t>(rid_s) >= tables_[t].nrows) {
                    memset(dst, 0, ENGRAM_DIM * sizeof(uint16_t));
                    continue;
                }
                const uint64_t rid = static_cast<uint64_t>(rid_s);
                if (cache_lookup_dequant(t, rid, dst)) {
                    stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                // Coalesce identical row IDs within the same table request
                int found_owner = -1;
                for (int k = active_start_t; k < n_active_rows; ++k) {
                    if (row_rid[k] == rid) {
                        found_owner = k;
                        break;
                    }
                }
                if (found_owner >= 0) {
                    dup_dst[n_dups_t] = dst;
                    dup_owner[n_dups_t] = found_owner;
                    ++n_dups_t;
                    continue;
                }

                const int ridx = n_active_rows++;
                const int sw = next_bounce++;
                const int ss = next_bounce++;
                row_tbl[ridx]      = t;
                row_rid[ridx]      = rid;
                row_dst[ridx]      = dst;
                row_w_slot[ridx]   = sw;
                row_s_slot[ridx]   = ss;
                row_failed[ridx]   = false;
                row_orphaned[ridx] = false;

                bool ok_w = submit_read_op(sw, ridx, t, rid, false);
                bool ok_s = submit_read_op(ss, ridx, t, rid, true);
                if (ok_w && ok_s) {
                    row_parts[ridx] = 2;
                    in_flight += 2;
                    pending_tbl[t] += 1;
                } else {
                    err_tbl[t] = -4;
                    memset(dst, 0, ENGRAM_DIM * sizeof(uint16_t));
                    row_orphaned[ridx] = true;
                    row_failed[ridx]   = true;
                    if (ok_w) { row_parts[ridx] = 1; in_flight += 1; }
                    else if (ok_s) { row_parts[ridx] = 1; in_flight += 1; }
                    else { row_parts[ridx] = 0; }
                }
            }

            // Record duplicates into a compact linked list per owner row
            for (int d = 0; d < n_dups_t; ++d) {
                const int owner = dup_owner[d];
                if (row_orphaned[owner]) {
                    memset(dup_dst[d], 0, ENGRAM_DIM * sizeof(uint16_t));
                } else {
                    const int slot_d = t * ENGRAM_ROWS_PER_TOK + d;
                    // Store dst pointer in a side table keyed by slot_d
                    s1_dup_dst_[slot_d] = dup_dst[d];
                    dup_next[slot_d] = dup_head[owner];
                    dup_head[owner] = slot_d;
                }
            }

            if (pending_tbl[t] == 0 && !published[t]) {
                publish_s1_slot_done(t, job.tok_seq, err_tbl[t]);
                published[t] = true;
            }
        }

        // Reap all IOCP completions; publish L1 the instant pending_tbl[0] hits 0!
        while (in_flight > 0) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED lpov = nullptr;
            BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &lpov, INFINITE);
            if (lpov == nullptr) {
                stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
                    if (!published[t]) {
                        publish_s1_slot_done(t, job.tok_seq, -5);
                        published[t] = true;
                    }
                }
                break;
            }

            --in_flight;
            EngramIoOp* op = reinterpret_cast<EngramIoOp*>(lpov);
            const int ridx = op->row_idx;
            if (!ok || bytes < op->sub_off + op->need_len) {
                stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                row_failed[ridx] = true;
            } else {
                stat_nvme_bytes_.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
            }

            if (--row_parts[ridx] == 0 && !row_orphaned[ridx]) {
                const int t = row_tbl[ridx];
                uint16_t* dst = row_dst[ridx];
                if (!row_failed[ridx]) {
                    const int sw = row_w_slot[ridx];
                    const int ss = row_s_slot[ridx];
                    const uint8_t* w256 = bounce_base_ + static_cast<size_t>(sw) * ENGRAM_BOUNCE_STRIDE + ops_[sw].sub_off;
                    const uint8_t* s8   = bounce_base_ + static_cast<size_t>(ss) * ENGRAM_BOUNCE_STRIDE + ops_[ss].sub_off;
                    dequant_engram_row_bf16(w256, s8, dst);
                    cache_insert(t, row_rid[ridx], w256, s8);
                    for (int d = dup_head[ridx]; d >= 0; d = dup_next[d]) {
                        memcpy(s1_dup_dst_[d], dst, ENGRAM_DIM * sizeof(uint16_t));
                    }
                } else {
                    err_tbl[t] = -4;
                    memset(dst, 0, ENGRAM_DIM * sizeof(uint16_t));
                    for (int d = dup_head[ridx]; d >= 0; d = dup_next[d]) {
                        memset(s1_dup_dst_[d], 0, ENGRAM_DIM * sizeof(uint16_t));
                    }
                }
                if (--pending_tbl[t] == 0 && !published[t]) {
                    publish_s1_slot_done(t, job.tok_seq, err_tbl[t]);
                    published[t] = true;
                }
            }
        }

        for (int t = 0; t < ENGRAM_NUM_TABLES; ++t) {
            if (!published[t]) {
                publish_s1_slot_done(t, job.tok_seq, err_tbl[t]);
            }
        }
    }

    int execute_batch_job(int tbl_slot, const int64_t* ids_Sx24, int S, uint16_t* dst_bf16) {
        const EngramTableDesc& tbl = tables_[tbl_slot];
        if (tbl.hfile == INVALID_HANDLE_VALUE) return -10 - tbl_slot;

        const size_t total_rows = static_cast<size_t>(S) * ENGRAM_ROWS_PER_TOK;
        stat_rows_req_.fetch_add(static_cast<int64_t>(total_rows), std::memory_order_relaxed);

        struct MissItem {
            uint64_t rid;
            uint32_t out_idx;
        };
        std::vector<MissItem> misses;
        misses.reserve(total_rows);

        for (size_t i = 0; i < total_rows; ++i) {
            const int64_t rid_s = ids_Sx24[i];
            uint16_t* dst = dst_bf16 + i * ENGRAM_DIM;
            if (rid_s < 0 || static_cast<uint64_t>(rid_s) >= tbl.nrows) {
                memset(dst, 0, ENGRAM_DIM * sizeof(uint16_t));
                continue;
            }
            const uint64_t rid = static_cast<uint64_t>(rid_s);
            if (cache_lookup_dequant(tbl_slot, rid, dst)) {
                stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            misses.push_back({ rid, static_cast<uint32_t>(i) });
        }
        if (misses.empty()) return 0;

        // Sort ascending by row_id for exact dedup + NVMe file-offset locality
        std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
            return a.rid < b.rid;
        });

        struct UniqueReq {
            uint64_t rid;
            uint32_t begin_idx;
            uint32_t end_idx;
        };
        std::vector<UniqueReq> uniqs;
        uniqs.reserve(misses.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(misses.size()); ) {
            uint32_t j = i + 1;
            const uint64_t rid = misses[i].rid;
            while (j < static_cast<uint32_t>(misses.size()) && misses[j].rid == rid) ++j;
            uniqs.push_back({ rid, i, j });
            i = j;
        }

        // Streaming 64-row (128-IO QD) sliding-window IOCP pipeline
        int      free_pairs[ENGRAM_MAX_CONC_ROWS];
        int      free_top = ENGRAM_MAX_CONC_ROWS;
        for (int k = 0; k < ENGRAM_MAX_CONC_ROWS; ++k) {
            free_pairs[k] = ENGRAM_MAX_CONC_ROWS - 1 - k;
        }

        uint32_t pair_uidx[ENGRAM_MAX_CONC_ROWS];
        int      pair_parts[ENGRAM_MAX_CONC_ROWS];
        bool     pair_failed[ENGRAM_MAX_CONC_ROWS];
        bool     pair_orphaned[ENGRAM_MAX_CONC_ROWS];

        size_t next_u = 0;
        int in_flight = 0;
        int any_err   = 0;

        auto finish_pair = [&](int k) {
            const UniqueReq& u = uniqs[pair_uidx[k]];
            if (!pair_orphaned[k] && !pair_failed[k]) {
                const int sw = 2 * k;
                const int ss = 2 * k + 1;
                const uint8_t* w256 = bounce_base_ + static_cast<size_t>(sw) * ENGRAM_BOUNCE_STRIDE + ops_[sw].sub_off;
                const uint8_t* s8   = bounce_base_ + static_cast<size_t>(ss) * ENGRAM_BOUNCE_STRIDE + ops_[ss].sub_off;
                uint16_t* dst0 = dst_bf16 + static_cast<size_t>(misses[u.begin_idx].out_idx) * ENGRAM_DIM;
                dequant_engram_row_bf16(w256, s8, dst0);
                cache_insert(tbl_slot, u.rid, w256, s8);
                for (uint32_t m = u.begin_idx + 1; m < u.end_idx; ++m) {
                    memcpy(
                        dst_bf16 + static_cast<size_t>(misses[m].out_idx) * ENGRAM_DIM,
                        dst0,
                        ENGRAM_DIM * sizeof(uint16_t)
                    );
                }
            } else {
                any_err = -4;
                for (uint32_t m = u.begin_idx; m < u.end_idx; ++m) {
                    memset(
                        dst_bf16 + static_cast<size_t>(misses[m].out_idx) * ENGRAM_DIM,
                        0,
                        ENGRAM_DIM * sizeof(uint16_t)
                    );
                }
            }
            free_pairs[free_top++] = k;
        };

        while (next_u < uniqs.size() || in_flight > 0) {
            while (free_top > 0 && next_u < uniqs.size()) {
                const int k = free_pairs[--free_top];
                const uint32_t uid = static_cast<uint32_t>(next_u++);
                pair_uidx[k]     = uid;
                pair_failed[k]   = false;
                pair_orphaned[k] = false;

                const uint64_t rid = uniqs[uid].rid;
                bool ok_w = submit_read_op(2 * k,     k, tbl_slot, rid, false);
                bool ok_s = submit_read_op(2 * k + 1, k, tbl_slot, rid, true);
                if (ok_w && ok_s) {
                    pair_parts[k] = 2;
                    in_flight += 2;
                } else {
                    any_err = -4;
                    pair_failed[k]   = true;
                    pair_orphaned[k] = true;
                    if (ok_w || ok_s) {
                        pair_parts[k] = 1;
                        in_flight += 1;
                    } else {
                        pair_parts[k] = 0;
                        finish_pair(k);
                    }
                }
            }

            if (in_flight <= 0) break;

            // Block for at least one completion, then drain all ready completions non-blockingly
            DWORD timeout_ms = INFINITE;
            while (in_flight > 0) {
                DWORD bytes = 0;
                ULONG_PTR key = 0;
                LPOVERLAPPED lpov = nullptr;
                BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &lpov, timeout_ms);
                if (lpov == nullptr) {
                    if (timeout_ms == 0 && GetLastError() == WAIT_TIMEOUT) {
                        break; // drained all currently ready completions
                    }
                    stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                    return -5;
                }
                timeout_ms = 0; // subsequent polls in this wave are non-blocking
                --in_flight;
                EngramIoOp* op = reinterpret_cast<EngramIoOp*>(lpov);
                const int k = op->row_idx;
                if (!ok || bytes < op->sub_off + op->need_len) {
                    stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                    pair_failed[k] = true;
                } else {
                    stat_nvme_bytes_.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
                }
                if (--pair_parts[k] == 0) {
                    finish_pair(k);
                }
            }
        }
        return any_err;
    }
#else
    void execute_s1_job(const EngramS1Job& job) {
        (void)job;
    }
    int execute_batch_job(int tbl_slot, const int64_t* ids_Sx24, int S, uint16_t* dst_bf16) {
        (void)tbl_slot; (void)ids_Sx24; (void)S; (void)dst_bf16;
        return -1;
    }
#endif

    void worker_loop() {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        while (true) {
            EngramS1Job local_job;
            {
                std::unique_lock<std::mutex> lk(req_mtx_);
                worker_cv_.wait(lk, [&]() { return stopping_ || s1_pending_; });
                if (stopping_) break;
                local_job    = pending_job_;
                s1_pending_  = false;
                s1_inflight_ = true;
            }
            execute_s1_job(local_job);
            {
                std::lock_guard<std::mutex> lk(req_mtx_);
                s1_inflight_ = false;
            }
            idle_cv_.notify_all();
        }
    }

    std::mutex              req_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable idle_cv_;

    std::mutex              wait_mtx_;
    std::condition_variable wait_cv_;

    bool initialized_   = false;
    bool stopping_      = false;
    bool s1_pending_    = false;
    bool s1_inflight_   = false;
    bool batch_running_ = false;

    EngramS1Job pending_job_;
    std::atomic<uint64_t> slot_active_tok_[ENGRAM_NUM_TABLES];
    std::atomic<uint64_t> slot_done_tok_[ENGRAM_NUM_TABLES];
    std::atomic<int>      slot_err_[ENGRAM_NUM_TABLES];

    EngramTableDesc tables_[ENGRAM_NUM_TABLES];
#ifdef _WIN32
    HANDLE          iocp_ = nullptr;
    EngramIoOp      ops_[ENGRAM_BOUNCE_SLOTS];
#endif
    uint8_t*        bounce_base_  = nullptr;
    size_t          bounce_bytes_ = 0;
    uint16_t*       s1_dup_dst_[ENGRAM_NUM_TABLES * ENGRAM_ROWS_PER_TOK] = {};

    EngramCacheSet* cache_sets_  = nullptr;
    size_t          cache_nsets_ = 0;
    size_t          cache_bytes_ = 0;

    int64_t qpc_freq_ = 10000000LL;
    std::thread worker_;

    std::atomic<int64_t> stat_rows_req_{0};
    std::atomic<int64_t> stat_cache_hits_{0};
    std::atomic<int64_t> stat_nvme_reads_{0};
    std::atomic<int64_t> stat_nvme_bytes_{0};
    std::atomic<int64_t> stat_wait_us_{0};
    std::atomic<int64_t> stat_io_errors_{0};
};

static EngramIOCPEngine g_engram;

static void engram_shutdown_internal() {
    g_engram.shutdown();
}

EXPORT_API int em_engram_init(
    const char* path_l1_utf8, uint64_t w_off1, uint64_t s_off1, uint64_t nrows1,
    const char* path_l14_utf8, uint64_t w_off14, uint64_t s_off14, uint64_t nrows14,
    int cache_mb, int use_direct_io
) {
    return g_engram.init(
        path_l1_utf8, w_off1, s_off1, nrows1,
        path_l14_utf8, w_off14, s_off14, nrows14,
        cache_mb, use_direct_io
    );
}

EXPORT_API int em_engram_prefetch_s1(
    uint64_t tok_seq,
    const int64_t* ids_l1_24, void* dst_bf16_l1,
    const int64_t* ids_l14_24, void* dst_bf16_l14
) {
    return g_engram.prefetch_s1(tok_seq, ids_l1_24, dst_bf16_l1, ids_l14_24, dst_bf16_l14);
}

EXPORT_API int em_engram_wait_s1(int slot_0_or_1, uint64_t tok_seq) {
    return g_engram.wait_s1(slot_0_or_1, tok_seq);
}

EXPORT_API int em_engram_fetch_batch(
    int slot_0_or_1, const int64_t* ids_Sx24, int S, void* dst_bf16_Sx6144
) {
    return g_engram.fetch_batch(slot_0_or_1, ids_Sx24, S, dst_bf16_Sx6144);
}

EXPORT_API void em_engram_get_stats(int64_t* out_stats_6) {
    g_engram.get_stats(out_stats_6);
}

EXPORT_API void em_engram_shutdown() {
    g_engram.shutdown();
}
