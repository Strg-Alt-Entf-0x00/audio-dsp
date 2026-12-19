#pragma once

#include <audio_dsp/export.h>

#include <cstddef>
#include <cstdint>

namespace audio_dsp::simd {

enum class SimdLevel : uint8_t {
    Scalar = 0,
    Sse2,
    Avx2Fma,
    Neon,
};

struct CpuFeatures {
    bool sse2 = false;
    bool sse41 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool neon = false;
};

/** Detects hardware SIMD capabilities once via CPUID/XGETBV (x86/x64) or ARM64 NEON. */
AUDIO_DSP_API const CpuFeatures& cpuFeatures() noexcept;

/** Returns the active runtime-dispatched SIMD tier. */
AUDIO_DSP_API SimdLevel activeSimdLevel() noexcept;

/** Human-readable name for the SIMD tier ("Scalar", "SSE2", "AVX2+FMA", "ARM64-NEON"). */
AUDIO_DSP_API const char* simdLevelName(SimdLevel level) noexcept;

/**
 * Overrides active SIMD dispatch tier (e.g., to benchmark or verify bit/ULP parity
 * between Scalar, SSE2, and AVX2+FMA). Passing an unsupported level falls back safely.
 */
AUDIO_DSP_API void setForcedSimdLevel(SimdLevel level) noexcept;
AUDIO_DSP_API void resetForcedSimdLevel() noexcept;

/** Sum of products: sum_{i=0}^{n-1} a[i] * b[i] (accumulated in high precision). */
AUDIO_DSP_API float dotProduct(const float* a, const float* b, size_t count) noexcept;
AUDIO_DSP_API double dotProduct(const double* a, const double* b, size_t count) noexcept;

/** Sum of squares: sum_{i=0}^{n-1} x[i]^2. */
AUDIO_DSP_API double sumSquares(const float* x, size_t count) noexcept;

/** Maximum absolute value: max_{i=0}^{n-1} |x[i]| (ignores non-finite values safely). */
AUDIO_DSP_API float findMaxAbs(const float* x, size_t count) noexcept;

/** dst[i] += src[i] * scale. */
AUDIO_DSP_API void addScaled(float* dst, const float* src, float scale, size_t count) noexcept;

/** dst[i] = src[i] * window[i]. */
AUDIO_DSP_API void multiplyWindow(float* dst, const float* src, const float* window, size_t count) noexcept;

/** In-place linear gain ramp: data[i] *= (startGain + i * stepGain). */
AUDIO_DSP_API void applyGainRamp(float* data, float startGain, float endGain, size_t count) noexcept;

/** Complex multiply-accumulate (split real/imag arrays):
 *  accRe[i] += aRe[i]*bRe[i] - aIm[i]*bIm[i]
 *  accIm[i] += aRe[i]*bIm[i] + aIm[i]*bRe[i]
 */
AUDIO_DSP_API void complexMulAccumulate(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept;

/** Deinterleaves stereo [L0, R0, L1, R1, ...] into planar L[], R[]. */
AUDIO_DSP_API void deinterleaveStereo(
    const float* interleaved, float* left, float* right, size_t frameCount) noexcept;

/** Interleaves planar L[], R[] into stereo [L0, R0, L1, R1, ...]. */
AUDIO_DSP_API void interleaveStereo(
    const float* left, const float* right, float* interleaved, size_t frameCount) noexcept;

/** Sanitize buffer in-place: replaces NaN/Inf/subnormals (<1e-24) with 0.0f. */
AUDIO_DSP_API void sanitizeBuffer(float* data, size_t count) noexcept;

namespace detail {
// Internal backend declarations wired at runtime in simd.cpp
float dotProductScalar(const float* a, const float* b, size_t count) noexcept;
double dotProductDoubleScalar(const double* a, const double* b, size_t count) noexcept;
double sumSquaresScalar(const float* x, size_t count) noexcept;
float findMaxAbsScalar(const float* x, size_t count) noexcept;
void addScaledScalar(float* dst, const float* src, float scale, size_t count) noexcept;
void multiplyWindowScalar(float* dst, const float* src, const float* window, size_t count) noexcept;
void complexMulAccumulateScalar(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept;

#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
float dotProductAvx2(const float* a, const float* b, size_t count) noexcept;
double dotProductDoubleAvx2(const double* a, const double* b, size_t count) noexcept;
double sumSquaresAvx2(const float* x, size_t count) noexcept;
float findMaxAbsAvx2(const float* x, size_t count) noexcept;
void addScaledAvx2(float* dst, const float* src, float scale, size_t count) noexcept;
void multiplyWindowAvx2(float* dst, const float* src, const float* window, size_t count) noexcept;
void complexMulAccumulateAvx2(
    float* accRe, float* accIm,
    const float* aRe, const float* aIm,
    const float* bRe, const float* bIm,
    size_t count) noexcept;
#endif
} // namespace detail

} // namespace audio_dsp::simd
