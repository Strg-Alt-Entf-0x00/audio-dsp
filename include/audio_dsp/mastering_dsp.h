#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

/**
 * Clean-room 64-bit Elliptic Polyphase IIR Halfband 2x Oversampler (stereo).
 *
 * Uses two parallel 4th-order allpass branches (8 allpass poles total) yielding
 * >100 dB stopband attenuation and <0.001 dB passband ripple up to 0.45 * Fs,
 * with ultra-low group delay (~5 samples) and zero heap allocations.
 *
 * Running the Equalizer filter bank at 2x sample rate eliminates bilinear
 * Nyquist frequency cramping on 8 kHz / 16 kHz / high-shelf bands at 44.1/48 kHz.
 */
class PolyphaseHalfband2x {
public:
    PolyphaseHalfband2x() = default;

    void reset() noexcept;

    /** Upsamples one stereo frame (L, R) into two 2x frames (outL0/1, outR0/1). */
    inline void upsampleFrame(
        float inL, float inR,
        float& outL0, float& outR0,
        float& outL1, float& outR1) noexcept {
        upL_.upsample(static_cast<double>(inL), outL0, outL1);
        upR_.upsample(static_cast<double>(inR), outR0, outR1);
    }

    /** Downsamples two 2x stereo frames back into one 1x stereo frame. */
    inline void downsampleFrame(
        float inL0, float inR0,
        float inL1, float inR1,
        float& outL, float& outR) noexcept {
        outL = static_cast<float>(downL_.downsample(static_cast<double>(inL0), static_cast<double>(inL1)));
        outR = static_cast<float>(downR_.downsample(static_cast<double>(inR0), static_cast<double>(inR1)));
    }

private:
    // Halfband elliptic allpass coefficients (transition band 0.05*Fs, >100 dB stopband)
    static constexpr std::array<double, 4> kBranchA = {
        0.04189399199765617,
        0.16890348243995201,
        0.39056077292116603,
        0.74389574826847926
    };
    static constexpr std::array<double, 4> kBranchB = {
        0.00918461183422449,
        0.09700956108210474,
        0.26401173866466706,
        0.55310002840834636
    };

    struct AllpassStage {
        double x1 = 0.0;
        double y1 = 0.0;

        inline double process(double x, double c) noexcept {
            const double y = c * (x - y1) + x1;
            x1 = x;
            y1 = (y > -1e-24 && y < 1e-24) ? 0.0 : y;
            return y;
        }
        void reset() noexcept { x1 = 0.0; y1 = 0.0; }
    };

    struct ChannelUp {
        std::array<AllpassStage, 4> a{};
        std::array<AllpassStage, 4> b{};

        inline void upsample(double x, float& out0, float& out1) noexcept {
            double ya = x;
            double yb = x;
            for (size_t i = 0; i < 4; ++i) {
                ya = a[i].process(ya, kBranchA[i]);
                yb = b[i].process(yb, kBranchB[i]);
            }
            // BranchB has +0.5 sample (1x rate) greater group delay than BranchA,
            // so yb produces the earlier 2x sample (t = n) and ya produces (t = n + 0.5).
            out0 = static_cast<float>(yb);
            out1 = static_cast<float>(ya);
        }
        void reset() noexcept {
            for (auto& s : a) s.reset();
            for (auto& s : b) s.reset();
        }
    };

    struct ChannelDown {
        std::array<AllpassStage, 4> a{};
        std::array<AllpassStage, 4> b{};

        inline double downsample(double x0, double x1) noexcept {
            // x0 (t = n) gets shorter delay (BranchA), x1 (t = n + 0.5) gets +0.5 longer delay (BranchB)
            double ya = x0;
            double yb = x1;
            for (size_t i = 0; i < 4; ++i) {
                ya = a[i].process(ya, kBranchA[i]);
                yb = b[i].process(yb, kBranchB[i]);
            }
            return 0.5 * (ya + yb);
        }
        void reset() noexcept {
            for (auto& s : a) s.reset();
            for (auto& s : b) s.reset();
        }
    };

    ChannelUp upL_{};
    ChannelUp upR_{};
    ChannelDown downL_{};
    ChannelDown downR_{};
};

/**
 * Real-time-safe Mastering Stereo True-Peak Lookahead Limiter (-0.3 dBTP).
 *
 * - 8x windowed-sinc inter-sample peak detector in the sidechain
 * - Short lookahead (~1.5 ms at standard rates), never shorter than detector
 *   group delay, in fixed storage (zero heap allocations)
 * - Unity gain whenever the signal stays below the configured ceiling
 * - Lookahead attack and a smoothed 60 ms release
 * - Lock-free atomic gain-reduction meter for UI LED telemetry
 */
class TruePeakLimiter {
public:
    static constexpr size_t kMaxLookaheadFrames = 576; // Fixed storage for rates up to 384 kHz
    static constexpr size_t kOversamplingFactor = 8;
    static constexpr size_t kTruePeakFilterTaps = 49;
    static constexpr size_t kTruePeakGroupDelayFrames = 24;

    TruePeakLimiter();

    void setSampleRate(double sampleRateHz) noexcept;
    void setEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isEnabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

    void setCeilingDb(double ceilingDb) noexcept;
    [[nodiscard]] double ceilingDb() const noexcept { return ceilingDb_.load(std::memory_order_acquire); }

    /** Current gain reduction in dB (<= 0.0, e.g. -2.4 dB when catching peaks). */
    [[nodiscard]] float gainReductionDb() const noexcept { return lastGainReductionDb_.load(std::memory_order_relaxed); }

    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

private:
    [[nodiscard]] double estimateTruePeak8x(
        const std::array<double, kTruePeakFilterTaps>& history) const noexcept;

    std::atomic<bool> enabled_{true};
    std::atomic<double> ceilingDb_{-0.3};
    std::atomic<float> lastGainReductionDb_{0.0f};

    size_t lookaheadFrames_ = 64;
    double releaseCoeff_ = 0.001;
    double currentGain_ = 1.0;

    std::array<std::array<double, kTruePeakFilterTaps>, kOversamplingFactor> truePeakCoefficients_{};
    std::array<double, kTruePeakFilterTaps> histL_{};
    std::array<double, kTruePeakFilterTaps> histR_{};

    // Fixed circular delay and monotonic maximum queue (zero heap allocation).
    std::array<float, kMaxLookaheadFrames> delayL_{};
    std::array<float, kMaxLookaheadFrames> delayR_{};
    std::array<uint64_t, kMaxLookaheadFrames> peakIndices_{};
    std::array<double, kMaxLookaheadFrames> peakValues_{};
    size_t writePos_ = 0;
    size_t peakHead_ = 0;
    size_t peakCount_ = 0;
    uint64_t frameCounter_ = 0;
};

} // namespace audio_dsp
