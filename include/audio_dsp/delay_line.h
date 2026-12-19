#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

/**
 * Interpolation kernels for FractionalDelayLine.
 */
enum class DelayInterpolation : uint8_t {
    Nearest = 0,     ///< Integer-sample delay (lowest CPU, zippering on modulation)
    Linear,          ///< 2-point linear interpolation (low CPU, slight HF rolloff)
    Hermite3,        ///< 4-point cubic Catmull-Rom / Hermite interpolation (smooth modulation)
    Lagrange3,       ///< 4-point 3rd-order Lagrange interpolation (maximally flat passband)
    AllpassThiran1   ///< 1st-order Thiran allpass fractional delay (unity magnitude at all frequencies)
};

/**
 * Hard-Real-Time Fractional Delay Line (zero allocations after prepare()).
 *
 * Designed as a reusable DSP building block for Doppler simulation, early reflections,
 * modulated delays, binaural ITD decoupling, and FDN reverberators.
 */
class AUDIO_DSP_API FractionalDelayLine {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    FractionalDelayLine() = default;

    /** Allocates power-of-two internal ring buffer holding at least `maxDelaySamples`. */
    bool prepare(size_t maxDelaySamples, DelayInterpolation interp = DelayInterpolation::Lagrange3);

    void setInterpolation(DelayInterpolation interp) noexcept { interp_ = interp; }
    [[nodiscard]] DelayInterpolation interpolation() const noexcept { return interp_; }
    [[nodiscard]] size_t maxDelaySamples() const noexcept { return maxDelay_; }

    void reset() noexcept;

    /** Writes one input sample into the delay line (sanitizes NaN/Inf/subnormals). */
    void pushSample(float sample) noexcept;

    /**
     * Reads a fractional delayed sample at `delaySamples` samples behind the most recently
     * pushed sample (`delaySamples == 0.0` returns the most recent sample).
     */
    [[nodiscard]] float readSample(double delaySamples) noexcept;

    /** Combined push + read convenience helper for single-tap processing. */
    [[nodiscard]] float processSample(float input, double delaySamples) noexcept;

    /** Processes an entire block with fixed or smoothly ramping delay time. */
    void processBlock(const float* input, float* output, size_t frameCount, double delaySamples) noexcept;

private:
    AlignedBuffer<double> buffer_{};
    size_t mask_ = 0;
    size_t maxDelay_ = 0;
    size_t writePos_ = 0;
    DelayInterpolation interp_ = DelayInterpolation::Lagrange3;
    double thiranPrevIn_ = 0.0;
    double thiranPrevOut_ = 0.0;
};

struct DelayTap {
    double delayMs = 0.0;
    float gain = 0.0f;
    float pan = 0.0f;     ///< -1 = full left, 0 = center, +1 = full right
    bool enabled = false;
};

/**
 * Hard-Real-Time Stereo Multitap Delay with per-tap stereo placement, feedback, and
 * 1-pole low-pass damping filter (zero allocations after prepare()).
 */
class AUDIO_DSP_API MultitapDelay {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxTaps = 16;

    MultitapDelay() = default;

    bool prepare(double sampleRateHz, double maxDelayMs = 2000.0);
    void reset() noexcept;

    void setTap(size_t tapIndex, const DelayTap& tap) noexcept;
    [[nodiscard]] DelayTap tap(size_t tapIndex) const noexcept;
    void setFeedback(float feedback) noexcept;
    void setDampingHz(double dampingHz) noexcept;
    void setDryWetMix(float wetMix) noexcept;

    void processStereo(float* left, float* right, size_t frameCount) noexcept;

private:
    double sampleRateHz_ = 48000.0;
    double maxDelayMs_ = 2000.0;
    float feedback_ = 0.0f;
    double dampingAlpha_ = 1.0;
    float wetMix_ = 0.5f;

    std::array<DelayTap, kMaxTaps> taps_{};
    FractionalDelayLine lineL_{};
    FractionalDelayLine lineR_{};
    double dampStateL_ = 0.0;
    double dampStateR_ = 0.0;
};

} // namespace audio_dsp
