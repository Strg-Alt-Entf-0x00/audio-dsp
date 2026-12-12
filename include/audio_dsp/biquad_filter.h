#pragma once

#include <cmath>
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
};

/**
 * 64-bit Cytomic Zero-Delay-Feedback State-Variable Filter (TPT / ZDF-SVF).
 *
 * Implements a trapezoidal-integrated SVF topology in double precision with
 * smooth per-sample coefficient interpolation for parameter changes. Inputs
 * and coefficient ranges are validated to avoid non-finite filter state.
 */
class BiquadFilter {
public:
    BiquadFilter() = default;

    /**
     * Configures target filter coefficients.
     * When `immediate == true` (or on first activation), coefficients snap
     * immediately; otherwise they slew smoothly over ~4 ms to prevent clicks
     * during live UI dragging. Callers changing sample rate should request an
     * immediate update.
     */
    void configure(
        BiquadType type,
        double sampleRateHz,
        double frequencyHz,
        double q,
        double gainDb,
        bool immediate = true
    );

    void reset() noexcept;

    [[nodiscard]] inline float processSample(float input) noexcept {
        if (!std::isfinite(input)) {
            input = 0.0f;
        }
        if (bypass_ && !slewing_) {
            return input;
        }

        if (slewing_) {
            stepSmoothing();
            if (bypass_ && !slewing_) {
                return input;
            }
        }

        const double v0 = static_cast<double>(input);
        const double v3 = v0 - ic2eq_;
        const double v1 = a1_ * ic1eq_ + a2_ * v3;
        const double v2 = ic2eq_ + a2_ * ic1eq_ + a3_ * v3;
        ic1eq_ = 2.0 * v1 - ic1eq_;
        ic2eq_ = 2.0 * v2 - ic2eq_;

        // Flush subnormals to zero to prevent x86 CPU pipeline stalls on silence.
        if (std::abs(ic1eq_) < 1e-24) ic1eq_ = 0.0;
        if (std::abs(ic2eq_) < 1e-24) ic2eq_ = 0.0;

        const double y = m0_ * v0 + m1_ * v1 + m2_ * v2;
        if (!std::isfinite(y) ||
            std::abs(y) > static_cast<double>(std::numeric_limits<float>::max())) {
            reset();
            return 0.0f;
        }
        return static_cast<float>(y);
    }

    /**
     * Evaluates exact theoretical magnitude response in dB at `frequencyHz`
     * using the target coefficients (for OLED curve rendering & unit verification).
     */
    [[nodiscard]] double magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept;

    [[nodiscard]] bool isBypassed() const noexcept { return bypass_; }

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

    // Active audio-thread ZDF-SVF coefficients
    double g_ = 0.0;
    double k_ = 1.4142135623730951;
    double a1_ = 1.0;
    double a2_ = 0.0;
    double a3_ = 0.0;
    double m0_ = 1.0;
    double m1_ = 0.0;
    double m2_ = 0.0;

    // Target ZDF-SVF coefficients (for smooth click-free slewing & exact curve eval)
    double targetG_ = 0.0;
    double targetK_ = 1.4142135623730951;
    double targetM0_ = 1.0;
    double targetM1_ = 0.0;
    double targetM2_ = 0.0;

    double smoothAlpha_ = 0.01;
    bool slewing_ = false;

    // Trapezoidal integrator states (64-bit double)
    double ic1eq_ = 0.0;
    double ic2eq_ = 0.0;

    bool bypass_ = true;
    bool initialized_ = false;
};

} // namespace audio_dsp
