#include <audio_dsp/simd.h>

#include <algorithm>
#include <atomic>
#include <cmath>

#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <cpuid.h>
    #endif
    #if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
        #include <emmintrin.h>
        #define AUDIO_DSP_HAS_SSE2_INTRINSICS 1
    #endif
#elif defined(AUDIO_DSP_ARCH_ARM64)
    #include <arm_neon.h>
    #define AUDIO_DSP_HAS_NEON_INTRINSICS 1
#endif

namespace audio_dsp::simd {

namespace {

#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
void queryCpuid(int leaf, int subleaf, unsigned int regs[4]) noexcept {
#if defined(_MSC_VER)
    int tmp[4] = {0, 0, 0, 0};
    __cpuidex(tmp, leaf, subleaf);
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<unsigned int>(tmp[i]);
#else
    __cpuid_count(static_cast<unsigned int>(leaf),
                  static_cast<unsigned int>(subleaf),
                  regs[0], regs[1], regs[2], regs[3]);
#endif
}

uint64_t readXcr0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t eax = 0;
    uint32_t edx = 0;
    asm volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}
#endif

CpuFeatures detectCpuFeaturesImpl() noexcept {
    CpuFeatures f{};
#if defined(AUDIO_DSP_ARCH_ARM64)
    f.neon = true;
    f.fma = true;
#elif defined(AUDIO_DSP_ARCH_X86_FAMILY)
    unsigned int regs[4] = {0, 0, 0, 0};
    queryCpuid(0, 0, regs);
    const unsigned int maxLeaf = regs[0];
    if (maxLeaf >= 1) {
        queryCpuid(1, 0, regs);
        f.sse2 = (regs[3] & (1u << 26)) != 0;
        f.sse41 = (regs[2] & (1u << 19)) != 0;
        const bool osxsave = (regs[2] & (1u << 27)) != 0;
        const bool cpuAvx = (regs[2] & (1u << 28)) != 0;
        const bool cpuFma = (regs[2] & (1u << 12)) != 0;
        if (osxsave && cpuAvx) {
            const uint64_t xcr0 = readXcr0();
            // Verify OS saves both XMM (bit 1) and YMM (bit 2) register state
            const bool osYmm = (xcr0 & 0x06ull) == 0x06ull;
            if (osYmm) {
                f.avx = true;
                f.fma = cpuFma;
                if (maxLeaf >= 7) {
                    queryCpuid(7, 0, regs);
                    f.avx2 = (regs[1] & (1u << 5)) != 0;
                    const bool osZmm = (xcr0 & 0xE6ull) == 0xE6ull;
                    if (osZmm) {
                        f.avx512f = (regs[1] & (1u << 16)) != 0;
                    }
                }
            }
        }
    }
#endif
    return f;
}

SimdLevel naturalSimdLevel() noexcept {
    const CpuFeatures& f = cpuFeatures();
#if defined(AUDIO_DSP_ARCH_ARM64)
    if (f.neon) return SimdLevel::Neon;
    return SimdLevel::Scalar;
#elif defined(AUDIO_DSP_ARCH_X86_FAMILY)
    if (f.avx2 && f.fma) return SimdLevel::Avx2Fma;
    #if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
    if (f.sse2) return SimdLevel::Sse2;
    #endif
    return SimdLevel::Scalar;
#else
    (void)f;
    return SimdLevel::Scalar;
#endif
}

std::atomic<int> gForcedLevel{-1};

bool isLevelSupported(SimdLevel level) noexcept {
    const CpuFeatures& f = cpuFeatures();
    switch (level) {
        case SimdLevel::Scalar:  return true;
        case SimdLevel::Sse2:
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
            return f.sse2;
#else
            return false;
#endif
        case SimdLevel::Avx2Fma:
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
            return f.avx2 && f.fma;
#else
            return false;
#endif
        case SimdLevel::Neon:
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
            return f.neon;
#else
            return false;
#endif
    }
    return false;
}

#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
float dotProductSse2(const float* a, const float* b, size_t count) noexcept {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    __m128 sum = _mm_add_ps(acc0, acc1);
    for (; i + 4 <= count; i += 4) {
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, sum);
    double total = static_cast<double>(lanes[0]) + lanes[1] + lanes[2] + lanes[3];
    for (; i < count; ++i) {
        total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(total);
}

double dotProductDoubleSse2(const double* a, const double* b, size_t count) noexcept {
    __m128d acc0 = _mm_setzero_pd();
    __m128d acc1 = _mm_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        acc0 = _mm_add_pd(acc0, _mm_mul_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        acc1 = _mm_add_pd(acc1, _mm_mul_pd(_mm_loadu_pd(a + i + 2), _mm_loadu_pd(b + i + 2)));
    }
    __m128d sum = _mm_add_pd(acc0, acc1);
    for (; i + 2 <= count; i += 2) {
        sum = _mm_add_pd(sum, _mm_mul_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
    }
    alignas(16) double lanes[2];
    _mm_store_pd(lanes, sum);
    double total = lanes[0] + lanes[1];
    for (; i < count; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

double sumSquaresSse2(const float* x, size_t count) noexcept {
    __m128d acc0 = _mm_setzero_pd();
    __m128d acc1 = _mm_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m128 v = _mm_loadu_ps(x + i);
        const __m128d lo = _mm_cvtps_pd(v);
        const __m128d hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
        acc0 = _mm_add_pd(acc0, _mm_mul_pd(lo, lo));
        acc1 = _mm_add_pd(acc1, _mm_mul_pd(hi, hi));
    }
    const __m128d sum = _mm_add_pd(acc0, acc1);
    alignas(16) double lanes[2];
    _mm_store_pd(lanes, sum);
    double total = lanes[0] + lanes[1];
    for (; i < count; ++i) {
        const double v = static_cast<double>(x[i]);
        total += v * v;
    }
    return total;
}

float findMaxAbsSse2(const float* x, size_t count) noexcept {
    const __m128 absMask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 vmax = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m128 v = _mm_and_ps(_mm_loadu_ps(x + i), absMask);
        // Filter out NaN/Inf via ordered comparison against finite max
        const __m128 finiteMask = _mm_cmple_ps(v, _mm_set1_ps(3.402823466e+38f));
        const __m128 clean = _mm_and_ps(v, finiteMask);
        vmax = _mm_max_ps(vmax, clean);
    }
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, vmax);
    float peak = std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
    for (; i < count; ++i) {
        if (std::isfinite(x[i])) {
            peak = std::max(peak, std::abs(x[i]));
        }
    }
    return peak;
}

void addScaledSse2(float* dst, const float* src, float scale, size_t count) noexcept {
    const __m128 s = _mm_set1_ps(scale);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m128 d = _mm_loadu_ps(dst + i);
        const __m128 v = _mm_loadu_ps(src + i);
        _mm_storeu_ps(dst + i, _mm_add_ps(d, _mm_mul_ps(v, s)));
    }
    for (; i < count; ++i) {
        dst[i] += src[i] * scale;
    }
}

void multiplyWindowSse2(float* dst, const float* src, const float* window, size_t count) noexcept {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        _mm_storeu_ps(dst + i, _mm_mul_ps(_mm_loadu_ps(src + i), _mm_loadu_ps(window + i)));
    }
    for (; i < count; ++i) {
        dst[i] = src[i] * window[i];
    }
}

void complexMulAccumulateSse2(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m128 ar = _mm_loadu_ps(aRe + i);
        const __m128 ai = _mm_loadu_ps(aIm + i);
        const __m128 br = _mm_loadu_ps(bRe + i);
        const __m128 bi = _mm_loadu_ps(bIm + i);
        const __m128 re = _mm_sub_ps(_mm_mul_ps(ar, br), _mm_mul_ps(ai, bi));
        const __m128 im = _mm_add_ps(_mm_mul_ps(ar, bi), _mm_mul_ps(ai, br));
        _mm_storeu_ps(accRe + i, _mm_add_ps(_mm_loadu_ps(accRe + i), re));
        _mm_storeu_ps(accIm + i, _mm_add_ps(_mm_loadu_ps(accIm + i), im));
    }
    for (; i < count; ++i) {
        accRe[i] += aRe[i] * bRe[i] - aIm[i] * bIm[i];
        accIm[i] += aRe[i] * bIm[i] + aIm[i] * bRe[i];
    }
}

void fftButterflyStageSse2(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    const size_t len = half << 1u;
    const __m128 vSign = _mm_set1_ps(sign);
    for (size_t i = 0; i < n; i += len) {
        float* uRe = re + i;
        float* uIm = im + i;
        float* vRe = uRe + half;
        float* vIm = uIm + half;
        size_t j = 0;
        for (; j + 4 <= half; j += 4) {
            const __m128 wr = _mm_loadu_ps(stageTwRe + j);
            const __m128 wi = _mm_mul_ps(_mm_loadu_ps(stageTwIm + j), vSign);
            const __m128 vr = _mm_loadu_ps(vRe + j);
            const __m128 vi = _mm_loadu_ps(vIm + j);
            const __m128 ur = _mm_loadu_ps(uRe + j);
            const __m128 ui = _mm_loadu_ps(uIm + j);

            const __m128 tr = _mm_sub_ps(_mm_mul_ps(vr, wr), _mm_mul_ps(vi, wi));
            const __m128 ti = _mm_add_ps(_mm_mul_ps(vr, wi), _mm_mul_ps(vi, wr));

            _mm_storeu_ps(uRe + j, _mm_add_ps(ur, tr));
            _mm_storeu_ps(uIm + j, _mm_add_ps(ui, ti));
            _mm_storeu_ps(vRe + j, _mm_sub_ps(ur, tr));
            _mm_storeu_ps(vIm + j, _mm_sub_ps(ui, ti));
        }
        for (; j < half; ++j) {
            const float wr = stageTwRe[j];
            const float wi = stageTwIm[j] * sign;
            const float vr = vRe[j];
            const float vi = vIm[j];
            const float tr = vr * wr - vi * wi;
            const float ti = vr * wi + vi * wr;
            const float ur = uRe[j];
            const float ui = uIm[j];
            uRe[j] = ur + tr;
            uIm[j] = ui + ti;
            vRe[j] = ur - tr;
            vIm[j] = ui - ti;
        }
    }
}
#endif

#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
float dotProductNeon(const float* a, const float* b, size_t count) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t sum = vaddq_f32(acc0, acc1);
    for (; i + 4 <= count; i += 4) {
        sum = vfmaq_f32(sum, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    double total = static_cast<double>(vaddvq_f32(sum));
    for (; i < count; ++i) {
        total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(total);
}

double dotProductDoubleNeon(const double* a, const double* b, size_t count) noexcept {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    float64x2_t sum = vaddq_f64(acc0, acc1);
    for (; i + 2 <= count; i += 2) {
        sum = vfmaq_f64(sum, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double total = vaddvq_f64(sum);
    for (; i < count; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

double sumSquaresNeon(const float* x, size_t count) noexcept {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
        const float64x2_t hi = vcvt_f64_f32(vget_high_f32(v));
        acc0 = vfmaq_f64(acc0, lo, lo);
        acc1 = vfmaq_f64(acc1, hi, hi);
    }
    double total = vaddvq_f64(vaddq_f64(acc0, acc1));
    for (; i < count; ++i) {
        const double v = static_cast<double>(x[i]);
        total += v * v;
    }
    return total;
}

float findMaxAbsNeon(const float* x, size_t count) noexcept {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    const float32x4_t fltMax = vdupq_n_f32(3.402823466e+38f);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const float32x4_t v = vabsq_f32(vld1q_f32(x + i));
        const uint32x4_t mask = vcleq_f32(v, fltMax);
        const float32x4_t clean = vbslq_f32(mask, v, vdupq_n_f32(0.0f));
        vmax = vmaxq_f32(vmax, clean);
    }
    float peak = vmaxvq_f32(vmax);
    for (; i < count; ++i) {
        if (std::isfinite(x[i])) {
            peak = std::max(peak, std::abs(x[i]));
        }
    }
    return peak;
}

void addScaledNeon(float* dst, const float* src, float scale, size_t count) noexcept {
    const float32x4_t s = vdupq_n_f32(scale);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), s));
    }
    for (; i < count; ++i) {
        dst[i] += src[i] * scale;
    }
}

void multiplyWindowNeon(float* dst, const float* src, const float* window, size_t count) noexcept {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vld1q_f32(window + i)));
    }
    for (; i < count; ++i) {
        dst[i] = src[i] * window[i];
    }
}

void complexMulAccumulateNeon(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const float32x4_t ar = vld1q_f32(aRe + i);
        const float32x4_t ai = vld1q_f32(aIm + i);
        const float32x4_t br = vld1q_f32(bRe + i);
        const float32x4_t bi = vld1q_f32(bIm + i);
        const float32x4_t cr = vfmsq_f32(vfmaq_f32(vld1q_f32(accRe + i), ar, br), ai, bi);
        const float32x4_t ci = vfmaq_f32(vfmaq_f32(vld1q_f32(accIm + i), ar, bi), ai, br);
        vst1q_f32(accRe + i, cr);
        vst1q_f32(accIm + i, ci);
    }
    for (; i < count; ++i) {
        accRe[i] += aRe[i] * bRe[i] - aIm[i] * bIm[i];
        accIm[i] += aRe[i] * bIm[i] + aIm[i] * bRe[i];
    }
}

void fftButterflyStageNeon(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    const size_t len = half << 1u;
    const float32x4_t vSign = vdupq_n_f32(sign);
    for (size_t i = 0; i < n; i += len) {
        float* uRe = re + i;
        float* uIm = im + i;
        float* vRe = uRe + half;
        float* vIm = uIm + half;
        size_t j = 0;
        for (; j + 4 <= half; j += 4) {
            const float32x4_t wr = vld1q_f32(stageTwRe + j);
            const float32x4_t wi = vmulq_f32(vld1q_f32(stageTwIm + j), vSign);
            const float32x4_t vr = vld1q_f32(vRe + j);
            const float32x4_t vi = vld1q_f32(vIm + j);
            const float32x4_t ur = vld1q_f32(uRe + j);
            const float32x4_t ui = vld1q_f32(uIm + j);

            const float32x4_t tr = vfmsq_f32(vmulq_f32(vr, wr), vi, wi);
            const float32x4_t ti = vfmaq_f32(vmulq_f32(vr, wi), vi, wr);

            vst1q_f32(uRe + j, vaddq_f32(ur, tr));
            vst1q_f32(uIm + j, vaddq_f32(ui, ti));
            vst1q_f32(vRe + j, vsubq_f32(ur, tr));
            vst1q_f32(vIm + j, vsubq_f32(ui, ti));
        }
        for (; j < half; ++j) {
            const float wr = stageTwRe[j];
            const float wi = stageTwIm[j] * sign;
            const float vr = vRe[j];
            const float vi = vIm[j];
            const float tr = vr * wr - vi * wi;
            const float ti = vr * wi + vi * wr;
            const float ur = uRe[j];
            const float ui = uIm[j];
            uRe[j] = ur + tr;
            uIm[j] = ui + ti;
            vRe[j] = ur - tr;
            vIm[j] = ui - ti;
        }
    }
}
#endif

} // namespace

namespace detail {

float dotProductScalar(const float* a, const float* b, size_t count) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(sum);
}

double dotProductDoubleScalar(const double* a, const double* b, size_t count) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

double sumSquaresScalar(const float* x, size_t count) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(x[i]);
        sum += v * v;
    }
    return sum;
}

float findMaxAbsScalar(const float* x, size_t count) noexcept {
    float peak = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        if (std::isfinite(x[i])) {
            peak = std::max(peak, std::abs(x[i]));
        }
    }
    return peak;
}

void addScaledScalar(float* dst, const float* src, float scale, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        dst[i] += src[i] * scale;
    }
}

void multiplyWindowScalar(float* dst, const float* src, const float* window, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = src[i] * window[i];
    }
}

void complexMulAccumulateScalar(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        accRe[i] += aRe[i] * bRe[i] - aIm[i] * bIm[i];
        accIm[i] += aRe[i] * bIm[i] + aIm[i] * bRe[i];
    }
}

void fftButterflyStageScalar(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    const size_t len = half << 1u;
    for (size_t i = 0; i < n; i += len) {
        float* uRe = re + i;
        float* uIm = im + i;
        float* vRe = uRe + half;
        float* vIm = uIm + half;
        for (size_t j = 0; j < half; ++j) {
            const float wr = stageTwRe[j];
            const float wi = stageTwIm[j] * sign;
            const float vr = vRe[j];
            const float vi = vIm[j];
            const float tr = vr * wr - vi * wi;
            const float ti = vr * wi + vi * wr;
            const float ur = uRe[j];
            const float ui = uIm[j];
            uRe[j] = ur + tr;
            uIm[j] = ui + ti;
            vRe[j] = ur - tr;
            vIm[j] = ui - ti;
        }
    }
}

} // namespace detail

const CpuFeatures& cpuFeatures() noexcept {
    static const CpuFeatures features = detectCpuFeaturesImpl();
    return features;
}

SimdLevel activeSimdLevel() noexcept {
    const int forced = gForcedLevel.load(std::memory_order_acquire);
    if (forced >= 0) {
        const auto lvl = static_cast<SimdLevel>(forced);
        if (isLevelSupported(lvl)) {
            return lvl;
        }
    }
    return naturalSimdLevel();
}

const char* simdLevelName(SimdLevel level) noexcept {
    switch (level) {
        case SimdLevel::Scalar:  return "Scalar";
        case SimdLevel::Sse2:    return "SSE2";
        case SimdLevel::Avx2Fma: return "AVX2+FMA";
        case SimdLevel::Neon:    return "ARM64-NEON";
    }
    return "Unknown";
}

void setForcedSimdLevel(SimdLevel level) noexcept {
    if (isLevelSupported(level)) {
        gForcedLevel.store(static_cast<int>(level), std::memory_order_release);
    } else {
        gForcedLevel.store(static_cast<int>(SimdLevel::Scalar), std::memory_order_release);
    }
}

void resetForcedSimdLevel() noexcept {
    gForcedLevel.store(-1, std::memory_order_release);
}

float dotProduct(const float* a, const float* b, size_t count) noexcept {
    if (!a || !b || count == 0) return 0.0f;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: return detail::dotProductAvx2(a, b, count);
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    return dotProductSse2(a, b, count);
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    return dotProductNeon(a, b, count);
#endif
        default:                 return detail::dotProductScalar(a, b, count);
    }
}

double dotProduct(const double* a, const double* b, size_t count) noexcept {
    if (!a || !b || count == 0) return 0.0;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: return detail::dotProductDoubleAvx2(a, b, count);
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    return dotProductDoubleSse2(a, b, count);
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    return dotProductDoubleNeon(a, b, count);
#endif
        default:                 return detail::dotProductDoubleScalar(a, b, count);
    }
}

double sumSquares(const float* x, size_t count) noexcept {
    if (!x || count == 0) return 0.0;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: return detail::sumSquaresAvx2(x, count);
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    return sumSquaresSse2(x, count);
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    return sumSquaresNeon(x, count);
#endif
        default:                 return detail::sumSquaresScalar(x, count);
    }
}

float findMaxAbs(const float* x, size_t count) noexcept {
    if (!x || count == 0) return 0.0f;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: return detail::findMaxAbsAvx2(x, count);
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    return findMaxAbsSse2(x, count);
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    return findMaxAbsNeon(x, count);
#endif
        default:                 return detail::findMaxAbsScalar(x, count);
    }
}

void addScaled(float* dst, const float* src, float scale, size_t count) noexcept {
    if (!dst || !src || count == 0) return;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: detail::addScaledAvx2(dst, src, scale, count); return;
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    addScaledSse2(dst, src, scale, count); return;
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    addScaledNeon(dst, src, scale, count); return;
#endif
        default:                 detail::addScaledScalar(dst, src, scale, count); return;
    }
}

void multiplyWindow(float* dst, const float* src, const float* window, size_t count) noexcept {
    if (!dst || !src || !window || count == 0) return;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma: detail::multiplyWindowAvx2(dst, src, window, count); return;
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:    multiplyWindowSse2(dst, src, window, count); return;
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:    multiplyWindowNeon(dst, src, window, count); return;
#endif
        default:                 detail::multiplyWindowScalar(dst, src, window, count); return;
    }
}

void applyGainRamp(float* data, float startGain, float endGain, size_t count) noexcept {
    if (!data || count == 0) return;
    if (count == 1) {
        data[0] *= startGain;
        return;
    }
    const double step = (static_cast<double>(endGain) - static_cast<double>(startGain)) /
                        static_cast<double>(count - 1);
    double g = static_cast<double>(startGain);
    for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<float>(static_cast<double>(data[i]) * g);
        g += step;
    }
}

void complexMulAccumulate(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    if (!accRe || !accIm || !aRe || !aIm || !bRe || !bIm || count == 0) return;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma:
            detail::complexMulAccumulateAvx2(accRe, accIm, aRe, aIm, bRe, bIm, count);
            return;
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:
            complexMulAccumulateSse2(accRe, accIm, aRe, aIm, bRe, bIm, count);
            return;
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:
            complexMulAccumulateNeon(accRe, accIm, aRe, aIm, bRe, bIm, count);
            return;
#endif
        default:
            detail::complexMulAccumulateScalar(accRe, accIm, aRe, aIm, bRe, bIm, count);
            return;
    }
}

void deinterleaveStereo(
    const float* interleaved, float* left, float* right, size_t frameCount) noexcept {
    if (!interleaved || !left || !right || frameCount == 0) return;
    size_t i = 0;
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
    for (; i + 4 <= frameCount; i += 4) {
        const float32x4x2_t lr = vld2q_f32(interleaved + i * 2);
        vst1q_f32(left + i, lr.val[0]);
        vst1q_f32(right + i, lr.val[1]);
    }
#elif defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
    for (; i + 4 <= frameCount; i += 4) {
        const __m128 v0 = _mm_loadu_ps(interleaved + i * 2);
        const __m128 v1 = _mm_loadu_ps(interleaved + i * 2 + 4);
        _mm_storeu_ps(left + i, _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0)));
        _mm_storeu_ps(right + i, _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1)));
    }
#endif
    for (; i < frameCount; ++i) {
        left[i] = interleaved[i * 2];
        right[i] = interleaved[i * 2 + 1];
    }
}

void interleaveStereo(
    const float* left, const float* right, float* interleaved, size_t frameCount) noexcept {
    if (!left || !right || !interleaved || frameCount == 0) return;
    size_t i = 0;
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
    for (; i + 4 <= frameCount; i += 4) {
        float32x4x2_t lr;
        lr.val[0] = vld1q_f32(left + i);
        lr.val[1] = vld1q_f32(right + i);
        vst2q_f32(interleaved + i * 2, lr);
    }
#elif defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
    for (; i + 4 <= frameCount; i += 4) {
        const __m128 l = _mm_loadu_ps(left + i);
        const __m128 r = _mm_loadu_ps(right + i);
        _mm_storeu_ps(interleaved + i * 2, _mm_unpacklo_ps(l, r));
        _mm_storeu_ps(interleaved + i * 2 + 4, _mm_unpackhi_ps(l, r));
    }
#endif
    for (; i < frameCount; ++i) {
        interleaved[i * 2] = left[i];
        interleaved[i * 2 + 1] = right[i];
    }
}

void deinterleave(
    const float* interleaved, float* const* planarChannels, size_t channelCount, size_t frameCount) noexcept {
    if (!interleaved || !planarChannels || channelCount == 0 || frameCount == 0) return;
    if (channelCount == 1 && planarChannels[0]) {
        std::copy(interleaved, interleaved + frameCount, planarChannels[0]);
        return;
    }
    if (channelCount == 2 && planarChannels[0] && planarChannels[1]) {
        deinterleaveStereo(interleaved, planarChannels[0], planarChannels[1], frameCount);
        return;
    }
    for (size_t ch = 0; ch < channelCount; ++ch) {
        float* dst = planarChannels[ch];
        if (!dst) continue;
        for (size_t i = 0; i < frameCount; ++i) {
            dst[i] = interleaved[i * channelCount + ch];
        }
    }
}

void interleave(
    const float* const* planarChannels, float* interleaved, size_t channelCount, size_t frameCount) noexcept {
    if (!planarChannels || !interleaved || channelCount == 0 || frameCount == 0) return;
    if (channelCount == 1 && planarChannels[0]) {
        std::copy(planarChannels[0], planarChannels[0] + frameCount, interleaved);
        return;
    }
    if (channelCount == 2 && planarChannels[0] && planarChannels[1]) {
        interleaveStereo(planarChannels[0], planarChannels[1], interleaved, frameCount);
        return;
    }
    for (size_t i = 0; i < frameCount; ++i) {
        float* frameOut = interleaved + i * channelCount;
        for (size_t ch = 0; ch < channelCount; ++ch) {
            frameOut[ch] = planarChannels[ch] ? planarChannels[ch][i] : 0.0f;
        }
    }
}

void fftButterflyStage(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    if (!re || !im || !stageTwRe || !stageTwIm || n < 2 || half == 0) return;
    switch (activeSimdLevel()) {
#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
        case SimdLevel::Avx2Fma:
            detail::fftButterflyStageAvx2(re, im, n, half, stageTwRe, stageTwIm, sign);
            return;
#endif
#if defined(AUDIO_DSP_HAS_SSE2_INTRINSICS)
        case SimdLevel::Sse2:
            fftButterflyStageSse2(re, im, n, half, stageTwRe, stageTwIm, sign);
            return;
#endif
#if defined(AUDIO_DSP_HAS_NEON_INTRINSICS)
        case SimdLevel::Neon:
            fftButterflyStageNeon(re, im, n, half, stageTwRe, stageTwIm, sign);
            return;
#endif
        default:
            detail::fftButterflyStageScalar(re, im, n, half, stageTwRe, stageTwIm, sign);
            return;
    }
}

void sanitizeBuffer(float* data, size_t count) noexcept {
    if (!data || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        const float v = data[i];
        if (!std::isfinite(v) || std::abs(v) < 1e-24f) {
            data[i] = 0.0f;
        }
    }
}

} // namespace audio_dsp::simd
