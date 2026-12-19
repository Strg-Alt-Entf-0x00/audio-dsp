#pragma once

#include <audio_dsp/export.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

/**
 * 64-bit elliptic IIR 2x oversampler (stereo) with subnormal-safe state.
 *
 * Passband through 0.45 * Fs, stopband from 0.55 * Fs, < 0.001 dB combined
 * passband ripple, and 100 dB design stopband attenuation. Zero heap allocations.
 */
class AUDIO_DSP_API EllipticOversampler2x {
public:
    EllipticOversampler2x() = default;

    void reset() noexcept;

    /** Upsamples one stereo frame (L, R) into two 2x frames (float interface). */
    inline void upsampleFrame(
        float inL, float inR,
        float& outL0, float& outR0,
        float& outL1, float& outR1) noexcept {
        double l0 = 0.0, l1 = 0.0, r0 = 0.0, r1 = 0.0;
        upsampleFrameDouble(static_cast<double>(inL), static_cast<double>(inR), l0, r0, l1, r1);
        outL0 = static_cast<float>(l0);
        outR0 = static_cast<float>(r0);
        outL1 = static_cast<float>(l1);
        outR1 = static_cast<float>(r1);
    }

    /** Full 64-bit double stereo upsampling (zero truncation in 64-bit EQ bus). */
    inline void upsampleFrameDouble(
        double inL, double inR,
        double& outL0, double& outR0,
        double& outL1, double& outR1) noexcept {
        upL_.upsampleDouble(inL, outL0, outL1);
        upR_.upsampleDouble(inR, outR0, outR1);
    }

    /** Downsamples two 2x stereo frames back into one 1x stereo frame (float interface). */
    inline void downsampleFrame(
        float inL0, float inR0,
        float inL1, float inR1,
        float& outL, float& outR) noexcept {
        double l = 0.0, r = 0.0;
        downsampleFrameDouble(
            static_cast<double>(inL0), static_cast<double>(inR0),
            static_cast<double>(inL1), static_cast<double>(inR1),
            l, r);
        outL = static_cast<float>(l);
        outR = static_cast<float>(r);
    }

    /** Full 64-bit double stereo downsampling. */
    inline void downsampleFrameDouble(
        double inL0, double inR0,
        double inL1, double inR1,
        double& outL, double& outR) noexcept {
        outL = downL_.downsample(inL0, inL1);
        outR = downR_.downsample(inR0, inR1);
    }

private:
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
                double nextZ1 = c[1] * input - c[3] * output + z2[i];
                double nextZ2 = c[2] * input - c[4] * output;
                if (std::abs(nextZ1) < 1e-28) nextZ1 = 0.0;
                if (std::abs(nextZ2) < 1e-28) nextZ2 = 0.0;
                z1[i] = nextZ1;
                z2[i] = nextZ2;
                input = output;
            }
            return input;
        }

        void reset() noexcept { z1.fill(0.0); z2.fill(0.0); }
    };

    struct ChannelUp {
        IirState filter{};

        inline void upsampleDouble(double x, double& out0, double& out1) noexcept {
            out0 = filter.process(2.0 * x);
            out1 = filter.process(0.0);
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

enum class LimiterStyle : uint8_t {
    /** Low-THD mastering limiter with smooth lookahead attack ramp & dual-stage release. */
    Transparent = 0,
    /** Faster transient recovery for drums/modern loudness while controlling bass pumping. */
    Punchy,
    /** Conservative broadcast-strict ceiling control (EBU R128 / ITU-R BS.1770). */
    BroadcastStrict,
};

/**
 * Real-time-safe Mastering Stereo True-Peak Lookahead Limiter (-0.3 dBTP default).
 *
 * Upgrades in v0.2:
 * - SIMD-accelerated 8x 49-tap Kaiser-windowed sinc ISP detector with zero O(N) history shifts
 * - Smooth lookahead gain-attack ramp (eliminates step-click distortion on transients)
 * - Program-dependent dual-stage release (fast transient recovery + slow sustain anti-pump)
 * - Selectable styles (Transparent, Punchy, BroadcastStrict) & configurable release/stereo link
 * - Fixed storage (zero heap allocations) and lock-free atomic gain-reduction meter
 */
class AUDIO_DSP_API TruePeakLimiter {
public:
    static constexpr size_t kMaxLookaheadFrames = 576;
    static constexpr size_t kOversamplingFactor = 8;
    static constexpr size_t kTruePeakFilterTaps = 49;
    static constexpr size_t kTruePeakGroupDelayFrames = 24;
    static constexpr size_t kMaxAttackSmoothFrames = 48;

    TruePeakLimiter();

    void setSampleRate(double sampleRateHz) noexcept;
    void setEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isEnabled() const noexcept {
        return (enabledState_.load(std::memory_order_acquire) & 1u) != 0;
    }

    void setCeilingDb(double ceilingDb) noexcept;
    [[nodiscard]] double ceilingDb() const noexcept { return ceilingDb_.load(std::memory_order_acquire); }

    void setStyle(LimiterStyle style) noexcept;
    [[nodiscard]] LimiterStyle style() const noexcept { return style_.load(std::memory_order_acquire); }

    void setReleaseMs(double releaseMs) noexcept;
    [[nodiscard]] double releaseMs() const noexcept { return releaseMs_.load(std::memory_order_acquire); }

    [[nodiscard]] size_t latencyFrames() const noexcept { return lookaheadFrames_; }

    /** Current gain reduction in dB (<= 0.0, e.g. -2.4 dB when catching peaks). */
    [[nodiscard]] float gainReductionDb() const noexcept { return lastGainReductionDb_.load(std::memory_order_relaxed); }

    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

private:
    [[nodiscard]] double estimateTruePeak8x(const double* contiguousHistory) const noexcept;
    void updateTimeConstants(double sampleRateHz) noexcept;

    std::atomic<uint64_t> enabledState_{1};
    std::atomic<double> ceilingDb_{-0.3};
    std::atomic<double> releaseMs_{60.0};
    std::atomic<LimiterStyle> style_{LimiterStyle::Transparent};
    std::atomic<float> lastGainReductionDb_{0.0f};

    double sampleRateHz_ = 48000.0;
    size_t lookaheadFrames_ = 72;
    size_t attackSmoothLen_ = 16;
    double fastReleaseCoeff_ = 0.001;
    double slowReleaseCoeff_ = 0.0002;
    double fastGain_ = 1.0;
    double slowGain_ = 1.0;

    // 8x polyphase Kaiser-sinc coefficients (phase 0 is identity center tap; phases 1..7 are SIMD dot products)
    std::array<std::array<double, kTruePeakFilterTaps>, kOversamplingFactor> truePeakCoefficients_{};
    // Double-mirrored circular history buffers (eliminates O(N) per-sample shifts)
    std::array<double, kTruePeakFilterTaps * 2> histL_{};
    std::array<double, kTruePeakFilterTaps * 2> histR_{};
    size_t histPos_ = 0;

    // Smooth lookahead gain-attack FIR ring buffer
    std::array<double, kMaxAttackSmoothFrames> gainSmoothRing_{};
    double gainSmoothSum_ = 1.0;
    size_t gainSmoothPos_ = 0;

    // Fixed circular audio delay & O(1) monotonic maximum queue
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
