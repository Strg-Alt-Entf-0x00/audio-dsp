#pragma once

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/export.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

/**
 * 64-bit precision DC blocker (1st-order high-pass with exact corner frequency).
 */
class AUDIO_DSP_API DcBlocker {
public:
    DcBlocker() = default;

    void configure(double sampleRateHz, double cutoffHz = 10.0) noexcept;
    void reset() noexcept;

    [[nodiscard]] inline double processSampleDouble(double x) noexcept {
        if (!std::isfinite(x)) x = 0.0;
        const double y = x - x1_ + r_ * y1_;
        x1_ = x;
        y1_ = (std::abs(y) < 1e-24) ? 0.0 : y;
        return y;
    }

    [[nodiscard]] inline float processSample(float x) noexcept {
        return static_cast<float>(processSampleDouble(static_cast<double>(x)));
    }

    void processBlock(float* samples, size_t frameCount) noexcept;

private:
    double r_ = 0.9985;
    double x1_ = 0.0;
    double y1_ = 0.0;
};

/**
 * Higher-order Butterworth Low-Pass / High-Pass filter cascade (even orders 2..12: 12..72 dB/oct).
 * Uses 64-bit ZDF-SVF sections with exact analytical Butterworth pole Q factors.
 */
class AUDIO_DSP_API ButterworthFilter {
public:
    static constexpr size_t kMaxSections = 6; // Up to 12th order (72 dB/oct)

    ButterworthFilter() = default;

    /** Configures an even-order (2, 4, 6, 8, 10, 12) Butterworth LowPass or HighPass. */
    void configure(bool highPass, size_t order, double sampleRateHz, double cutoffHz);
    void reset() noexcept;

    [[nodiscard]] double processSampleDouble(double x) noexcept;
    [[nodiscard]] float processSample(float x) noexcept {
        return static_cast<float>(processSampleDouble(static_cast<double>(x)));
    }
    void processBlock(float* samples, size_t frameCount) noexcept;

    [[nodiscard]] double magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept;
    [[nodiscard]] size_t order() const noexcept { return sectionCount_ * 2; }

private:
    std::array<BiquadFilter, kMaxSections> sections_{};
    size_t sectionCount_ = 1;
};

enum class LinkwitzRileyOrder : uint8_t {
    LR2 = 2,   // 12 dB/oct (requires polarity inversion on high band for flat sum)
    LR4 = 4,   // 24 dB/oct (in-phase flat sum!)
    LR8 = 8,   // 48 dB/oct (in-phase flat sum!)
    LR12 = 12, // 72 dB/oct (requires polarity inversion on high band for flat sum)
};

/**
 * Phase-coherent Linkwitz-Riley 2-way crossover (LR2, LR4, LR8, LR12).
 *
 * Mathematically guaranteed: |H_low(jw) + H_high(jw)| == 1.0 (0.000 dB flat all-pass sum)
 * across the entire frequency spectrum, with -6.02 dB at the crossover frequency.
 */
class AUDIO_DSP_API LinkwitzRileyCrossover {
public:
    LinkwitzRileyCrossover() = default;

    void configure(LinkwitzRileyOrder order, double sampleRateHz, double crossoverHz);
    void reset() noexcept;

    inline void splitSample(double input, double& outLow, double& outHigh) noexcept {
        if (!std::isfinite(input)) input = 0.0;
        double lp = input;
        double hp = input;
        for (size_t i = 0; i < cascadeSections_; ++i) {
            lp = lowFilters_[i].processSampleDouble(lp);
            hp = highFilters_[i].processSampleDouble(hp);
        }
        outLow = lp;
        outHigh = invertHigh_ ? -hp : hp;
    }

    void processBlock(const float* input, float* outLow, float* outHigh, size_t frameCount) noexcept;

    [[nodiscard]] double lowMagnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept;
    [[nodiscard]] double highMagnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept;

private:
    static constexpr size_t kMaxCascade = 6; // LR12 = two 6th-order Butterworth = 6 biquads
    std::array<BiquadFilter, kMaxCascade> lowFilters_{};
    std::array<BiquadFilter, kMaxCascade> highFilters_{};
    size_t cascadeSections_ = 2;
    bool invertHigh_ = false;
};

} // namespace audio_dsp
