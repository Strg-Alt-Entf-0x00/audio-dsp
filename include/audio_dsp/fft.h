#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>

#include <cstddef>
#include <vector>

namespace audio_dsp {

/**
 * Power-of-two Complex & Real-to-Complex (R2C / C2R) Fast Fourier Transform engine.
 *
 * Highlights:
 * - Precomputed double-precision twiddle tables (zero iterative phase drift).
 * - Radix-4 + Radix-2 iterative butterflies for high throughput and cache locality.
 * - Real-to-Complex packing via N/2 complex FFT (2x faster than full complex FFT).
 * - Zero heap allocations during forward/inverse execution after configure().
 * - Supported sizes: powers of two from 32 to 65536.
 */
template <typename T>
#if !defined(_MSC_VER)
class AUDIO_DSP_API FftEngine {
#else
class FftEngine {
#endif
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "FftEngine supports float or double");

public:
    FftEngine() = default;
    explicit FftEngine(size_t size) { configure(size); }

    /** Configures FFT size (must be power of two in [32, 65536]). Returns true on success. */
    bool configure(size_t size);

    [[nodiscard]] size_t size() const noexcept { return n_; }
    [[nodiscard]] size_t numBins() const noexcept { return n_ / 2 + 1; }
    [[nodiscard]] bool isConfigured() const noexcept { return n_ >= 32; }

    /**
     * In-place Complex-to-Complex FFT (size N).
     * If `inverse == true`, computes unnormalized inverse DFT divided by N.
     */
    void complexTransform(T* re, T* im, bool inverse) const noexcept;

    /**
     * Real-to-Complex FFT: N real samples -> (N/2 + 1) complex bins (split re/im).
     * Requires caller-provided workspace buffers `workRe`, `workIm` of length >= N/2
     * for thread-safe reentrant real-time execution with zero allocations.
     */
    void forwardReal(
        const T* timeInput,
        T* outRe,
        T* outIm,
        T* workRe,
        T* workIm) const noexcept;

    /**
     * Complex-to-Real Inverse FFT: (N/2 + 1) complex bins -> N real samples (normalized by 1/N).
     * Requires workspace buffers `workRe`, `workIm` of length >= N/2.
     */
    void inverseReal(
        const T* inRe,
        const T* inIm,
        T* timeOutput,
        T* workRe,
        T* workIm) const noexcept;

    /** Convenience stateful workspace for single-threaded real-time callers. */
    struct Workspace {
        AlignedBuffer<T> workRe;
        AlignedBuffer<T> workIm;
        void prepare(size_t fftSize) {
            workRe.resize(fftSize / 2);
            workIm.resize(fftSize / 2);
        }
    };

    void forwardReal(const T* timeInput, T* outRe, T* outIm, Workspace& ws) const noexcept {
        forwardReal(timeInput, outRe, outIm, ws.workRe.data(), ws.workIm.data());
    }

    void inverseReal(const T* inRe, const T* inIm, T* timeOutput, Workspace& ws) const noexcept {
        inverseReal(inRe, inIm, timeOutput, ws.workRe.data(), ws.workIm.data());
    }

private:
    void complexTransformImpl(
        size_t n,
        const std::vector<size_t>& bitRev,
        const std::vector<T>& stageTwRe,
        const std::vector<T>& stageTwIm,
        T* re,
        T* im,
        bool inverse) const noexcept;

    size_t n_ = 0;
    size_t half_ = 0;

    // Bit-reversal and contiguous per-stage twiddle tables for size N and size N/2 (for R2C/C2R)
    std::vector<size_t> bitRevN_;
    std::vector<T> stageTwNRe_;
    std::vector<T> stageTwNIm_;

    std::vector<size_t> bitRevHalf_;
    std::vector<T> stageTwHalfRe_;
    std::vector<T> stageTwHalfIm_;

    // R2C / C2R unpack twiddles: W_N^k = cos(2*pi*k/N) - j*sin(2*pi*k/N), k = 0..N/2-1
    std::vector<T> r2cCos_;
    std::vector<T> r2cSin_;
};

#if defined(_MSC_VER) && defined(AUDIO_DSP_SHARED) && !defined(AUDIO_DSP_BUILDING)
extern template class AUDIO_DSP_API FftEngine<float>;
extern template class AUDIO_DSP_API FftEngine<double>;
#else
extern template class FftEngine<float>;
extern template class FftEngine<double>;
#endif

using FftFloat = FftEngine<float>;
using FftDouble = FftEngine<double>;

} // namespace audio_dsp
