#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

/**
 * 64-bit elliptic IIR 2x oversampler (stereo).
 *
 * The interpolation and decimation filters have a passband through 0.45 * Fs
 * and a stopband from 0.55 * Fs, with less than 0.001 dB combined passband
 * ripple and 100 dB design stopband attenuation. Processing uses fixed
 * storage and performs no heap allocations.
 *
 * Running the Equalizer filter bank at 2x sample rate reduces Nyquist-frequency
 * cramping on upper bands within the oversampler passband.
 */
class EllipticOversampler2x {
public:
    EllipticOversampler2x() = default;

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
    // 12th-order elliptic low-pass SOS, designed for 0.45/0.55 * Fs edges.
    static constexpr std::array<std::array<double, 5>, 6> kSections = {{
        {0.00261390893331847, 0.00502924044622845, 0.00261390893331847,
         -0.6069942010258265, 0.11459577827445172},
        {1.0, 1.4560338628914467, 0.9999999999999998,
         -0.5237691541813426, 0.24827190597488386},
        {1.0, 0.9345866640181982, 1.0,
         -0.40335540038417145, 0.44673439589346897},
        {1.0, 0.5688105452621505, 0.9999999999999999,
         -0.2937811397611862, 0.6405869726363338},
        {1.0, 0.35981009700553707, 1.0,
         -0.21925340791194645, 0.8012997275597519},
        {1.0, 0.26747462186298626, 0.9999999999999999,
         -0.18636715536046206, 0.9353378940384646}
    }};

    struct IirState {
        std::array<double, 6> z1{};
        std::array<double, 6> z2{};

        inline double process(double input) noexcept {
            for (size_t i = 0; i < kSections.size(); ++i) {
                const auto& c = kSections[i];
                const double output = c[0] * input + z1[i];
                z1[i] = c[1] * input - c[3] * output + z2[i];
                z2[i] = c[2] * input - c[4] * output;
                input = output;
            }
            return input;
        }

        void reset() noexcept { z1.fill(0.0); z2.fill(0.0); }
    };

    struct ChannelUp {
        IirState filter{};

        inline void upsample(double x, float& out0, float& out1) noexcept {
            out0 = static_cast<float>(filter.process(2.0 * x));
            out1 = static_cast<float>(filter.process(0.0));
        }

        void reset() noexcept { filter.reset(); }
    };

    struct ChannelDown {
        IirState filter{};

        inline double downsample(double x0, double x1) noexcept {
            const double output = filter.process(x0);
            (void)filter.process(x1);
            return output;
        }

        void reset() noexcept { filter.reset(); }
    };

    ChannelUp upL_{};
    ChannelUp upR_{};
    ChannelDown downL_{};
    ChannelDown downR_{};
};

using PolyphaseHalfband2x = EllipticOversampler2x;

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
    /** State is reset on the next processing call when the enabled state changes. */
    void setEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isEnabled() const noexcept {
        return (enabledState_.load(std::memory_order_acquire) & 1u) != 0;
    }

    void setCeilingDb(double ceilingDb) noexcept;
    [[nodiscard]] double ceilingDb() const noexcept { return ceilingDb_.load(std::memory_order_acquire); }

    /** Current gain reduction in dB (<= 0.0, e.g. -2.4 dB when catching peaks). */
    [[nodiscard]] float gainReductionDb() const noexcept { return lastGainReductionDb_.load(std::memory_order_relaxed); }

    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

private:
    [[nodiscard]] double estimateTruePeak8x(
        const std::array<double, kTruePeakFilterTaps>& history) const noexcept;

    // Low bit stores enabled; upper bits count state transitions atomically.
    std::atomic<uint64_t> enabledState_{1};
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
    uint64_t processedEnabledGeneration_ = 0;
};

} // namespace audio_dsp
