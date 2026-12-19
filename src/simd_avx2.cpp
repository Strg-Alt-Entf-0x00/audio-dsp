#include <audio_dsp/simd.h>

#if defined(AUDIO_DSP_ARCH_X86_FAMILY)

#include <algorithm>
#include <cmath>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
    #define AUDIO_DSP_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
    // On MSVC this translation unit is compiled with /arch:AVX2 in CMakeLists.txt
    #define AUDIO_DSP_AVX2_TARGET
#endif

namespace audio_dsp::simd::detail {

#if defined(_MSC_VER) && !defined(__AVX2__)
// Fallback when compiled without /arch:AVX2 on MSVC outside CMake
float dotProductAvx2(const float* a, const float* b, size_t count) noexcept {
    return dotProductScalar(a, b, count);
}
double dotProductDoubleAvx2(const double* a, const double* b, size_t count) noexcept {
    return dotProductDoubleScalar(a, b, count);
}
double sumSquaresAvx2(const float* x, size_t count) noexcept {
    return sumSquaresScalar(x, count);
}
float findMaxAbsAvx2(const float* x, size_t count) noexcept {
    return findMaxAbsScalar(x, count);
}
void addScaledAvx2(float* dst, const float* src, float scale, size_t count) noexcept {
    addScaledScalar(dst, src, scale, count);
}
void multiplyWindowAvx2(float* dst, const float* src, const float* window, size_t count) noexcept {
    multiplyWindowScalar(dst, src, window, count);
}
void complexMulAccumulateAvx2(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    complexMulAccumulateScalar(accRe, accIm, aRe, aIm, bRe, bIm, count);
}
void fftButterflyStageAvx2(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    fftButterflyStageScalar(re, im, n, half, stageTwRe, stageTwIm, sign);
}
#else

AUDIO_DSP_AVX2_TARGET
float dotProductAvx2(const float* a, const float* b, size_t count) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= count; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    double total = 0.0;
    for (int k = 0; k < 8; ++k) {
        total += static_cast<double>(lanes[k]);
    }
    for (; i < count; ++i) {
        total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(total);
}

AUDIO_DSP_AVX2_TARGET
double dotProductDoubleAvx2(const double* a, const double* b, size_t count) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    __m256d sum = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= count; i += 4) {
        sum = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), sum);
    }
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < count; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

AUDIO_DSP_AVX2_TARGET
double sumSquaresAvx2(const float* x, size_t count) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256d lo = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d hi = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        acc0 = _mm256_fmadd_pd(lo, lo, acc0);
        acc1 = _mm256_fmadd_pd(hi, hi, acc1);
    }
    __m256d sum = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= count; i += 4) {
        const __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        sum = _mm256_fmadd_pd(v, v, sum);
    }
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < count; ++i) {
        const double v = static_cast<double>(x[i]);
        total += v * v;
    }
    return total;
}

AUDIO_DSP_AVX2_TARGET
float findMaxAbsAvx2(const float* x, size_t count) noexcept {
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 fltMax = _mm256_set1_ps(3.402823466e+38f);
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 v = _mm256_and_ps(_mm256_loadu_ps(x + i), absMask);
        const __m256 finiteMask = _mm256_cmp_ps(v, fltMax, _CMP_LE_OQ);
        const __m256 clean = _mm256_and_ps(v, finiteMask);
        vmax = _mm256_max_ps(vmax, clean);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float peak = 0.0f;
    for (int k = 0; k < 8; ++k) {
        peak = std::max(peak, lanes[k]);
    }
    for (; i < count; ++i) {
        if (std::isfinite(x[i])) {
            peak = std::max(peak, std::abs(x[i]));
        }
    }
    return peak;
}

AUDIO_DSP_AVX2_TARGET
void addScaledAvx2(float* dst, const float* src, float scale, size_t count) noexcept {
    const __m256 s = _mm256_set1_ps(scale);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 d = _mm256_loadu_ps(dst + i);
        const __m256 v = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(v, s, d));
    }
    for (; i < count; ++i) {
        dst[i] += src[i] * scale;
    }
}

AUDIO_DSP_AVX2_TARGET
void multiplyWindowAvx2(float* dst, const float* src, const float* window, size_t count) noexcept {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(window + i)));
    }
    for (; i < count; ++i) {
        dst[i] = src[i] * window[i];
    }
}

AUDIO_DSP_AVX2_TARGET
void complexMulAccumulateAvx2(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 ar = _mm256_loadu_ps(aRe + i);
        const __m256 ai = _mm256_loadu_ps(aIm + i);
        const __m256 br = _mm256_loadu_ps(bRe + i);
        const __m256 bi = _mm256_loadu_ps(bIm + i);
        __m256 cr = _mm256_loadu_ps(accRe + i);
        __m256 ci = _mm256_loadu_ps(accIm + i);
        cr = _mm256_fnmadd_ps(ai, bi, _mm256_fmadd_ps(ar, br, cr));
        ci = _mm256_fmadd_ps(ai, br, _mm256_fmadd_ps(ar, bi, ci));
        _mm256_storeu_ps(accRe + i, cr);
        _mm256_storeu_ps(accIm + i, ci);
    }
    for (; i < count; ++i) {
        accRe[i] += aRe[i] * bRe[i] - aIm[i] * bIm[i];
        accIm[i] += aRe[i] * bIm[i] + aIm[i] * bRe[i];
    }
}

AUDIO_DSP_AVX2_TARGET
void fftButterflyStageAvx2(
    float* re, float* im,
    size_t n, size_t half,
    const float* stageTwRe, const float* stageTwIm,
    float sign) noexcept {
    const size_t len = half << 1u;
    const __m256 vSign = _mm256_set1_ps(sign);
    for (size_t i = 0; i < n; i += len) {
        float* uRe = re + i;
        float* uIm = im + i;
        float* vRe = uRe + half;
        float* vIm = uIm + half;
        size_t j = 0;
        for (; j + 8 <= half; j += 8) {
            const __m256 wr = _mm256_loadu_ps(stageTwRe + j);
            const __m256 wi = _mm256_mul_ps(_mm256_loadu_ps(stageTwIm + j), vSign);
            const __m256 vr = _mm256_loadu_ps(vRe + j);
            const __m256 vi = _mm256_loadu_ps(vIm + j);
            const __m256 ur = _mm256_loadu_ps(uRe + j);
            const __m256 ui = _mm256_loadu_ps(uIm + j);

            const __m256 tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
            const __m256 ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));

            _mm256_storeu_ps(uRe + j, _mm256_add_ps(ur, tr));
            _mm256_storeu_ps(uIm + j, _mm256_add_ps(ui, ti));
            _mm256_storeu_ps(vRe + j, _mm256_sub_ps(ur, tr));
            _mm256_storeu_ps(vIm + j, _mm256_sub_ps(ui, ti));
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

} // namespace audio_dsp::simd::detail

#endif // AUDIO_DSP_ARCH_X86_FAMILY
