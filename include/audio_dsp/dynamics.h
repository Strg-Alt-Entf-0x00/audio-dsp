#pragma once

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/crossover.h>
#include <audio_dsp/export.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

enum class DetectionMode : uint8_t {
    Peak = 0,
    Rms,
};

enum class CompressorTopology : uint8_t {
    FeedForward = 0,
    FeedBack,
};

struct CompressorParams {
    double thresholdDb = -18.0;
    double ratio = 4.0;          // 1.0 (off) .. 20.0 (heavy) .. 100.0 (limiting)
    double kneeDb = 6.0;         // Soft-knee width in dB (0 = hard knee)
    double attackMs = 10.0;
    double releaseMs = 100.0;
    double makeupGainDb = 0.0;
    double stereoLink = 1.0;     // 0.0 = dual mono, 1.0 = fully stereo-linked
    double sidechainHpfHz = 0.0; // 0 = disabled, e.g. 80 Hz prevents bass pumping
    DetectionMode detection = DetectionMode::Peak;
    CompressorTopology topology = CompressorTopology::FeedForward;
    bool autoMakeup = false;
};

/**
 * Precision 64-bit Studio Stereo Compressor (Feed-Forward / Feed-Back, Peak / RMS,
 * quadratic Soft-Knee, sidechain HPF, stereo link, zero heap allocations).
 */
class AUDIO_DSP_API Compressor {
public:
    Compressor() = default;

    void setSampleRate(double sampleRateHz) noexcept;
    void setParams(const CompressorParams& params) noexcept;
    [[nodiscard]] const CompressorParams& params() const noexcept { return params_; }
    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

    [[nodiscard]] float gainReductionDb() const noexcept {
        return lastGainReductionDb_.load(std::memory_order_relaxed);
    }

private:
    [[nodiscard]] double computeGainReductionDb(double levelDb) const noexcept;
    void updateCoefficients() noexcept;

    double sampleRateHz_ = 48000.0;
    CompressorParams params_{};

    double attackCoeff_ = 0.01;
    double releaseCoeff_ = 0.001;
    double rmsCoeff_ = 0.01;
    double envL_ = 0.0;
    double envR_ = 0.0;
    double fbGainL_ = 1.0;
    double fbGainR_ = 1.0;
    BiquadFilter scHpfL_{};
    BiquadFilter scHpfR_{};
    std::atomic<float> lastGainReductionDb_{0.0f};
};

struct GateParams {
    double thresholdDb = -40.0;
    double hysteresisDb = 4.0;   // Close threshold = thresholdDb - hysteresisDb
    double ratio = 8.0;          // Downward expansion ratio (large = hard gate)
    double rangeDb = -60.0;      // Maximum attenuation floor
    double attackMs = 2.0;
    double holdMs = 30.0;
    double releaseMs = 120.0;
};

/**
 * Hysteresis-stabilized Stereo Noise Gate & Downward Expander (zero heap allocations).
 */
class AUDIO_DSP_API NoiseGateExpander {
public:
    NoiseGateExpander() = default;

    void setSampleRate(double sampleRateHz) noexcept;
    void setParams(const GateParams& params) noexcept;
    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;
    [[nodiscard]] float gainReductionDb() const noexcept {
        return lastGainReductionDb_.load(std::memory_order_relaxed);
    }

private:
    void updateCoefficients() noexcept;

    double sampleRateHz_ = 48000.0;
    GateParams params_{};
    double attackCoeff_ = 0.1;
    double releaseCoeff_ = 0.001;
    size_t holdFrames_ = 0;
    size_t holdRemaining_ = 0;
    bool gateOpen_ = false;
    double currentGain_ = 1.0;
    std::atomic<float> lastGainReductionDb_{0.0f};
};

/**
 * Phase-Coherent 3-Band Linkwitz-Riley (LR4) Stereo Multiband Compressor.
 * Zero allocations during processing; flat 0.000 dB magnitude sum when bands are flat.
 */
class AUDIO_DSP_API MultibandDynamics {
public:
    static constexpr size_t kBandCount = 3;

    MultibandDynamics();

    void setSampleRate(double sampleRateHz) noexcept;
    void setCrossovers(double lowMidHz, double midHighHz) noexcept;
    void setBandParams(size_t bandIndex, const CompressorParams& params) noexcept;
    void setBandEnabled(size_t bandIndex, bool enabled) noexcept;
    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;
    [[nodiscard]] float bandGainReductionDb(size_t bandIndex) const noexcept;

private:
    void reconfigureCrossovers() noexcept;

    double sampleRateHz_ = 48000.0;
    double lowMidHz_ = 200.0;
    double midHighHz_ = 2500.0;

    // Stereo LR4 splitters + all-pass phase compensation on high-split low band
    LinkwitzRileyCrossover lowSplitL_{};
    LinkwitzRileyCrossover lowSplitR_{};
    LinkwitzRileyCrossover highSplitL_{};
    LinkwitzRileyCrossover highSplitR_{};
    BiquadFilter lowPhaseMatchL_{};
    BiquadFilter lowPhaseMatchR_{};

    std::array<Compressor, kBandCount> bands_{};
    std::array<bool, kBandCount> bandEnabled_{true, true, true};
};

} // namespace audio_dsp
