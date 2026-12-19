#pragma once

#include <array>
#include <cstddef>

#include "audio_dsp/crossover.h"
#include "audio_dsp/export.h"

namespace audio_dsp {

enum class MidSideNorm {
    /// Standard DAW convention: M = 0.5*(L+R), S = 0.5*(L-R); L = M+S, R = M-S.
    HalfSum,
    /// Orthonormal energy-preserving: M = (L+R)/sqrt(2), S = (L-R)/sqrt(2).
    EnergyPreserving
};

class AUDIO_DSP_API MidSideProcessor {
public:
    static void encode(const float* left,
                       const float* right,
                       float* mid,
                       float* side,
                       std::size_t numFrames,
                       MidSideNorm norm = MidSideNorm::HalfSum) noexcept;

    static void decode(const float* mid,
                       const float* side,
                       float* left,
                       float* right,
                       std::size_t numFrames,
                       MidSideNorm norm = MidSideNorm::HalfSum) noexcept;

    /// Apply stereo width (0 = mono, 1 = unchanged, 2 = double side) and mid/side trim gains (dB).
    static void processWidthStereo(float* left,
                                   float* right,
                                   std::size_t numFrames,
                                   float width,
                                   float midGainDb = 0.0f,
                                   float sideGainDb = 0.0f) noexcept;
};

class AUDIO_DSP_API BassMonoizer {
public:
    BassMonoizer();

    void configure(double sampleRate,
                   double crossoverHz = 120.0,
                   LinkwitzRileyOrder order = LinkwitzRileyOrder::LR4,
                   float lowBandWidth = 0.0f);
    void setLowBandWidth(float width) noexcept;
    void reset() noexcept;

    void processStereo(float* left, float* right, std::size_t numFrames) noexcept;

    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }
    [[nodiscard]] double crossoverHz() const noexcept { return crossoverHz_; }
    [[nodiscard]] float lowBandWidth() const noexcept { return lowBandWidth_; }

private:
    double sampleRate_ = 48000.0;
    double crossoverHz_ = 120.0;
    LinkwitzRileyOrder order_ = LinkwitzRileyOrder::LR4;
    float lowBandWidth_ = 0.0f;
    LinkwitzRileyCrossover crossoverL_;
    LinkwitzRileyCrossover crossoverR_;
};

enum class PanLaw {
    ConstantPower3dB,   ///< -3.01 dB at center (cos/sin)
    Compensated4_5dB,   ///< -4.5 dB at center
    Linear0dB,          ///< 0 dB at center (balance-style)
    StereoBalance       ///< Standard stereo balance attenuating opposite channel
};

class AUDIO_DSP_API ConstantPowerPanner {
public:
    static void computeGains(float pan, PanLaw law, float& gainL, float& gainR) noexcept;

    static void processMonoToStereo(const float* monoIn,
                                    float* leftOut,
                                    float* rightOut,
                                    std::size_t numFrames,
                                    float pan,
                                    PanLaw law = PanLaw::ConstantPower3dB) noexcept;

    static void processStereoInPlace(float* left,
                                     float* right,
                                     std::size_t numFrames,
                                     float pan,
                                     PanLaw law = PanLaw::StereoBalance) noexcept;
};

struct CrossfeedConfig {
    double sampleRate = 48000.0;
    double cutoffHz = 700.0;        ///< Acoustic head-shadowing low-pass cutoff (Hz)
    double feedLevelDb = -6.0;      ///< Crossfeed attenuation (dB), typically -9 to -4.5 dB
    double delayUs = 260.0;         ///< Interaural time delay in microseconds (~200-350 us)
    double wetMix = 1.0;            ///< 0 = bypass, 1 = full crossfeed
};

class AUDIO_DSP_API HeadphoneCrossfeed {
public:
    HeadphoneCrossfeed();

    void configure(const CrossfeedConfig& config);
    void reset() noexcept;

    void processStereo(float* left, float* right, std::size_t numFrames) noexcept;

    [[nodiscard]] const CrossfeedConfig& config() const noexcept { return config_; }

private:
    static constexpr std::size_t kMaxDelaySamples = 256;

    CrossfeedConfig config_{};
    double lpAlpha_ = 0.0;
    double feedGain_ = 0.5;
    double directCompensation_ = 1.0;
    double delaySamples_ = 12.0;

    std::array<double, 2> lpState_{};
    std::array<std::array<double, kMaxDelaySamples>, 2> delayLines_{};
    std::size_t writePos_ = 0;
};

}  // namespace audio_dsp
