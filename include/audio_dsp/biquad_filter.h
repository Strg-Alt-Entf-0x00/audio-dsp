#pragma once

#include <audio_dsp/export.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace audio_dsp {

enum class BiquadType : uint8_t {
    Bypass = 0,
    LowShelf,
    Peaking,
    HighShelf,
    LowPass,
    HighPass,
    Notch,
    BandPass,
    AllPass,
    TiltShelf,
};

enum class FilterTopology : uint8_t {
    /** 64-bit Cytomic Zero-Delay-Feedback State-Variable Filter (optimal for live modulation). */
    ZdfSvf = 0,
    /** Matched analog-response second-order filter (zero Nyquist cramping at 1x sample rate). */
    MatchedAnalog,
};

/**
 * 64-bit Precision Second-Order Filter supporting both:
 *  1) Cytomic Zero-Delay-Feedback State-Variable Filter (TPT / ZDF-SVF) for click-free modulation
 *  2) Matched-Response Analog Biquad (zero bilinear frequency cramping at 1x sample rate)
 *
 * All internal state and arithmetic run in IEEE-754 64-bit double precision with
 * subnormal flushing, NaN/Inf sanitization, and exact analytical magnitude response.
 */
class AUDIO_DSP_API BiquadFilter {
public:
    BiquadFilter() = default;

    /**
     * Configures target filter coefficients.
     * When `immediate == true` (or on first activation), coefficients snap
     * immediately; otherwise they slew smoothly over ~4 ms to prevent clicks
     * during live parameter changes.
     */
    void configure(
        BiquadType type,
        double sampleRateHz,
        double frequencyHz,
        double q,
        double gainDb,
        bool immediate = true,
        FilterTopology topology = FilterTopology::ZdfSvf
    );

    void reset() noexcept;

    /** Full 64-bit internal-bus sample processing (zero float truncation between cascaded bands). */
    [[nodiscard]] inline double processSampleDouble(double v0) noexcept {
        if (!std::isfinite(v0)) {
            v0 = 0.0;
        }
        if (bypass_ && !slewing_) {
            return v0;
        }

        if (topology_ == FilterTopology::MatchedAnalog) {
            if (slewing_) {
                stepMatchedSmoothing();
                if (bypass_ && !slewing_) {
                    return v0;
                }
            }
            // Transposed Direct Form II in 64-bit double
            const double y = b0_ * v0 + ic1eq_;
            ic1eq_ = b1_ * v0 - a1_ * y + ic2eq_;
            ic2eq_ = b2_ * v0 - a2_ * y;

            if (std::abs(ic1eq_) < 1e-24) ic1eq_ = 0.0;
            if (std::abs(ic2eq_) < 1e-24) ic2eq_ = 0.0;

            if (!std::isfinite(y) ||
                std::abs(y) > static_cast<double>(std::numeric_limits<float>::max())) {
                reset();
                return 0.0;
            }
            return y;
        }

        if (slewing_) {
            stepSmoothing();
            if (bypass_ && !slewing_) {
                return v0;
            }
        }

        const double v3 = v0 - ic2eq_;
        const double v1 = a1_ * ic1eq_ + a2_ * v3;
        const double v2 = ic2eq_ + a2_ * ic1eq_ + a3_ * v3;
        ic1eq_ = 2.0 * v1 - ic1eq_;
        ic2eq_ = 2.0 * v2 - ic2eq_;

        if (std::abs(ic1eq_) < 1e-24) ic1eq_ = 0.0;
        if (std::abs(ic2eq_) < 1e-24) ic2eq_ = 0.0;

        const double y = m0_ * v0 + m1_ * v1 + m2_ * v2;
        if (!std::isfinite(y) ||
            std::abs(y) > static_cast<double>(std::numeric_limits<float>::max())) {
            reset();
            return 0.0;
        }
        return y;
    }

    [[nodiscard]] inline float processSample(float input) noexcept {
        return static_cast<float>(processSampleDouble(static_cast<double>(input)));
    }

    /** Processes a contiguous mono float buffer in-place. */
    void processBlock(float* samples, size_t frameCount) noexcept;

    /** Processes a contiguous mono double buffer in-place. */
    void processBlock(double* samples, size_t frameCount) noexcept;

    /**
     * Evaluates exact theoretical magnitude response in dB at `frequencyHz`
     * using the target coefficients.
     */
    [[nodiscard]] double magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept;

    [[nodiscard]] bool isBypassed() const noexcept { return bypass_; }
    [[nodiscard]] FilterTopology topology() const noexcept { return topology_; }

private:
    inline void stepSmoothing() noexcept {
        const double s = smoothAlpha_;
        g_  += (targetG_  - g_)  * s;
        k_  += (targetK_  - k_)  * s;
        m0_ += (targetM0_ - m0_) * s;
        m1_ += (targetM1_ - m1_) * s;
        m2_ += (targetM2_ - m2_) * s;

        a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
        a2_ = g_ * a1_;
        a3_ = g_ * a2_;

        const double err = std::abs(targetG_  - g_)
                         + std::abs(targetK_  - k_)
                         + std::abs(targetM0_ - m0_)
                         + std::abs(targetM1_ - m1_)
                         + std::abs(targetM2_ - m2_);
        if (err < 1e-7) {
            g_  = targetG_;
            k_  = targetK_;
            m0_ = targetM0_;
            m1_ = targetM1_;
            m2_ = targetM2_;
            a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
            a2_ = g_ * a1_;
            a3_ = g_ * a2_;
            slewing_ = false;
        }
    }

    inline void stepMatchedSmoothing() noexcept {
        const double s = smoothAlpha_;
        b0_ += (targetB0_ - b0_) * s;
        b1_ += (targetB1_ - b1_) * s;
        b2_ += (targetB2_ - b2_) * s;
        a1_ += (targetA1_ - a1_) * s;
        a2_ += (targetA2_ - a2_) * s;

        const double err = std::abs(targetB0_ - b0_)
                         + std::abs(targetB1_ - b1_)
                         + std::abs(targetB2_ - b2_)
                         + std::abs(targetA1_ - a1_)
                         + std::abs(targetA2_ - a2_);
        if (err < 1e-7) {
            b0_ = targetB0_;
            b1_ = targetB1_;
            b2_ = targetB2_;
            a1_ = targetA1_;
            a2_ = targetA2_;
            slewing_ = false;
        }
    }

    FilterTopology topology_ = FilterTopology::ZdfSvf;

    // Active ZDF-SVF coefficients (a1_, a2_ shared with MatchedAnalog denominator)
    double g_ = 0.0;
    double k_ = 1.4142135623730951;
    double a1_ = 1.0;
    double a2_ = 0.0;
    double a3_ = 0.0;
    double m0_ = 1.0;
    double m1_ = 0.0;
    double m2_ = 0.0;

    // Matched-analog DF2T numerator coefficients
    double b0_ = 1.0;
    double b1_ = 0.0;
    double b2_ = 0.0;

    // Target ZDF-SVF coefficients
    double targetG_ = 0.0;
    double targetK_ = 1.4142135623730951;
    double targetM0_ = 1.0;
    double targetM1_ = 0.0;
    double targetM2_ = 0.0;

    // Target Matched-analog coefficients
    double targetB0_ = 1.0;
    double targetB1_ = 0.0;
    double targetB2_ = 0.0;
    double targetA1_ = 0.0;
    double targetA2_ = 0.0;

    double smoothAlpha_ = 0.01;
    bool slewing_ = false;

    // Filter states (64-bit double)
    double ic1eq_ = 0.0;
    double ic2eq_ = 0.0;

    bool bypass_ = true;
    bool initialized_ = false;
};

} // namespace audio_dsp
