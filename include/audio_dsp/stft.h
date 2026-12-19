#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>
#include <audio_dsp/fft.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace audio_dsp {

enum class WindowType : uint8_t {
    Hann = 0,
    SqrtHann,
    Hamming,
    BlackmanHarris4,
    Kaiser,
    FlatTop,
};

/**
 * Generates an exact periodic (DFT-even, COLA-compliant) or symmetric window.
 * For `WindowType::Kaiser`, `kaiserBeta` controls sidelobe suppression (e.g. 8.0 => ~80 dB).
 */
AUDIO_DSP_API void generateWindow(
    WindowType type,
    float* output,
    size_t length,
    bool periodic = true,
    double kaiserBeta = 8.6) noexcept;

/** Returns the coherent gain (mean value) of a generated window. */
AUDIO_DSP_API double windowCoherentGain(const float* window, size_t length) noexcept;

/**
 * Reusable Short-Time Fourier Transform (STFT / ISTFT) analysis-synthesis helper
 * with COLA-normalized overlap-add reconstruction.
 */
class AUDIO_DSP_API StftFrameProcessor {
public:
    StftFrameProcessor() = default;

    bool configure(size_t fftSize, size_t hopSize, WindowType windowType = WindowType::SqrtHann);
    void reset() noexcept;

    [[nodiscard]] size_t fftSize() const noexcept { return fft_.size(); }
    [[nodiscard]] size_t hopSize() const noexcept { return hopSize_; }
    [[nodiscard]] size_t numBins() const noexcept { return fft_.numBins(); }

    /** Windows `timeFrame` (length fftSize) and computes R2C spectrum into `outRe`/`outIm` (length numBins). */
    void analyzeFrame(const float* timeFrame, float* outRe, float* outIm) noexcept;

    /** Computes C2R IFFT, applies synthesis window + COLA scale, and overlap-adds into `outHop` (length hopSize). */
    void synthesizeHop(const float* inRe, const float* inIm, float* outHop) noexcept;

private:
    FftFloat fft_{};
    FftFloat::Workspace ws_{};
    size_t hopSize_ = 0;
    float colaScale_ = 1.0f;
    AlignedBuffer<float> window_{};
    AlignedBuffer<float> scratchTime_{};
    AlignedBuffer<float> overlapBuffer_{};
};

} // namespace audio_dsp
