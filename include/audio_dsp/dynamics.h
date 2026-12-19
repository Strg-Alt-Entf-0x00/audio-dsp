#pragma once

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/core.h>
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
    double ratio = 4.0;            // 1.0 (off) .. 20.0 (heavy) .. 100.0 (limiting)
    double kneeDb = 6.0;           // Soft-knee width in dB (0 = hard knee)
    double attackMs = 10.0;
    double releaseMs = 100.0;
    double makeupGainDb = 0.0;
    double stereoLink = 1.0;       // 0.0 = dual mono, 1.0 = fully stereo-linked
    double sidechainHpfHz = 0.0;   // 0 = disabled, e.g. 80 Hz prevents bass pumping
    DetectionMode detection = DetectionMode::Peak;
    CompressorTopology topology = CompressorTopology::FeedForward;
    bool autoMakeup = false;
    double lookaheadMs = 0.0;      // Optional lookahead [0, 20] ms (delays audio path relative to detector)
    bool upward = false;           // False = classic downward compression; true = upward compression below threshold
    double maxUpwardBoostDb = 18.0;// Safety ceiling for upward boost (dB)
};

/**
 * Hard-Real-Time 64-bit Studio Compressor (Feed-Forward / Feed-Back, Peak / RMS,
 * quadratic Soft-Knee, sidechain HPF, optional external sidechain, lookahead,
 * downward/upward modes, stereo & multi-channel planar, zero heap allocations in process*()).
 */
class AUDIO_DSP_API Compressor {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxLookaheadSamples = 8192; // Supports 20 ms up to 384 kHz

    Compressor() = default;

    void setSampleRate(double sampleRateHz) noexcept;
    void setParams(const CompressorParams& params) noexcept;
    [[nodiscard]] const CompressorParams& params() const noexcept { return params_; }
    [[nodiscard]] size_t latencyFrames() const noexcept { return lookaheadFrames_; }
    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

    /** Stereo compression keyed by an independent interleaved stereo sidechain signal (e.g. ducking). */
    void processInterleavedStereoWithSidechain(
        float* interleavedSamples,
        const float* interleavedSidechain,
        size_t frameCount) noexcept;

    /** Multi-channel linked planar compression (1..64 channels, optional external planar sidechain). */
    void processPlanar(
        const PlanarAudioView<float>& audio,
        const PlanarAudioView<const float>* sidechain = nullptr) noexcept;

    [[nodiscard]] float gainReductionDb() const noexcept {
        return lastGainReductionDb_.load(std::memory_order_relaxed);
    }

private:
    [[nodiscard]] double computeGainChangeDb(double levelDb) const noexcept;
    void updateCoefficients() noexcept;

    double sampleRateHz_ = 48000.0;
    CompressorParams params_{};

    double attackCoeff_ = 0.01;
    double releaseCoeff_ = 0.001;
    double rmsCoeff_ = 0.01;
    size_t lookaheadFrames_ = 0;

    double envL_ = 0.0;
    double envR_ = 0.0;
    double envLinked_ = 0.0;
    double fbGainL_ = 1.0;
    double fbGainR_ = 1.0;
    BiquadFilter scHpfL_{};
    BiquadFilter scHpfR_{};

    // Preallocated fixed lookahead delay line for stereo hard-RT processing
    std::array<float, kMaxLookaheadSamples> delayL_{};
    std::array<float, kMaxLookaheadSamples> delayR_{};
    size_t delayWritePos_ = 0;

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
 * Hard-Real-Time Hysteresis-stabilized Stereo Noise Gate & Downward Expander.
 */
class AUDIO_DSP_API NoiseGateExpander {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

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

struct TransientShaperParams {
    double attackDb = 0.0;       ///< Transient attack boost/cut in [-18, +18] dB
    double sustainDb = 0.0;      ///< Sustain/body boost/cut in [-18, +18] dB
    double fastAttackMs = 1.0;   ///< Fast detector rise time (ms)
    double slowAttackMs = 35.0;  ///< Slow detector rise time (ms)
    double releaseMs = 180.0;    ///< Shared detector release time (ms)
    double outputTrimDb = 0.0;   ///< Output trim in [-24, +24] dB
};

/**
 * Hard-Real-Time Differential Dual-Envelope Transient Shaper (stereo & multi-channel planar).
 * Independently shapes percussive attack transients and sustained body/decay with zero latency.
 */
class AUDIO_DSP_API TransientShaper {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    TransientShaper() = default;

    void setSampleRate(double sampleRateHz) noexcept;
    void setParams(const TransientShaperParams& params) noexcept;
    [[nodiscard]] const TransientShaperParams& params() const noexcept { return params_; }
    void reset() noexcept;

    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;
    void processPlanar(const PlanarAudioView<float>& audio) noexcept;

private:
    void updateCoefficients() noexcept;
    [[nodiscard]] double stepEnvelopeAndGain(double detectorLevel) noexcept;

    double sampleRateHz_ = 48000.0;
    TransientShaperParams params_{};
    double fastAttackCoeff_ = 0.02;
    double slowAttackCoeff_ = 0.001;
    double fastReleaseCoeff_ = 0.002;
    double slowReleaseCoeff_ = 0.0002;
    double trimLin_ = 1.0;

    double envPeak_ = 0.0;
    double attackFastEnv_ = 0.0;
    double attackSlowEnv_ = 0.0;
    double sustainFastEnv_ = 0.0;
    double sustainSlowEnv_ = 0.0;
    double smoothGain_ = 1.0;
};

/**
 * Hard-Real-Time Phase-Coherent 3-Band Linkwitz-Riley (LR4) Stereo Multiband Compressor.
 * Flat 0.000 dB magnitude sum when bands are flat.
 */
class AUDIO_DSP_API MultibandDynamics {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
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
