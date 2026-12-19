#pragma once

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/core.h>
#include <audio_dsp/crossover.h>
#include <audio_dsp/export.h>
#include <audio_dsp/resampler.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace audio_dsp {

enum class NonlinearCurve : uint8_t {
    HardClip = 0,       ///< clamp(x, -1, 1)
    SoftClipCubic,      ///< Unity-slope C1 cubic soft clipper on [-1.5, 1.5]
    Tanh,               ///< Symmetric hyperbolic tangent saturation
    Arctan,             ///< Smooth arctan saturation (unity slope at 0)
    TubeAsymmetric,     ///< Warm asymmetric triode-style even+odd harmonic bias
    TapeSaturation      ///< Algebraic soft knee x / sqrt(1 + x^2)
};

enum class AntialiasMode : uint8_t {
    None = 0,           ///< Direct memoryless evaluation (fastest, aliases at 1x)
    Adaa1,              ///< 1st-Order Antiderivative Antialiasing (0.5-sample latency)
    Adaa2               ///< 2nd-Order Antiderivative Antialiasing (1.0-sample latency, deeper suppression)
};

struct WaveshaperConfig {
    double sampleRateHz = 48000.0;
    size_t channels = 2;
    NonlinearCurve curve = NonlinearCurve::Tanh;
    AntialiasMode antialias = AntialiasMode::Adaa1;
    size_t oversamplingFactor = 2;   ///< 1, 2, 4, 8, or 16
    OversamplingMode oversampleMode = OversamplingMode::MinimumPhaseIir;
    double driveDb = 0.0;            ///< Input drive in [-24, +36] dB
    double outputTrimDb = 0.0;       ///< Output trim in [-24, +24] dB
    double wetMix = 1.0;             ///< Dry/wet parallel mix in [0, 1]
    bool dcBlock = true;             ///< Removes DC offset from asymmetric saturation
};

/**
 * Hard-Real-Time Antialiased Nonlinear Waveshaper / Saturator (1..8 channels).
 *
 * Combines exact closed-form 1st/2nd-order Antiderivative Antialiasing (ADAA) with
 * optional polyphase oversampling (1x-16x) and post-saturation DC blocking.
 * Strictly zero heap allocations during process*().
 */
class AUDIO_DSP_API Waveshaper {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxChannels = 8;

    Waveshaper() = default;

    bool configure(const WaveshaperConfig& config);
    void setDriveDb(double driveDb) noexcept;
    void setOutputTrimDb(double outputTrimDb) noexcept;
    void setWetMix(double wetMix) noexcept;
    void setCurve(NonlinearCurve curve) noexcept { config_.curve = curve; }
    void reset() noexcept;

    [[nodiscard]] const WaveshaperConfig& config() const noexcept { return config_; }
    [[nodiscard]] double latencySamples() const noexcept;

    void processInterleaved(float* interleavedSamples, size_t frameCount) noexcept;
    void processPlanar(const PlanarAudioView<float>& view) noexcept;

private:
    struct AdaaChannelState {
        double x1 = 0.0;
        double x2 = 0.0;
        double f1Prev = 0.0;
        double f2Prev = 0.0;
        double d1Prev = 0.0;
        bool initialized = false;
        void reset() noexcept {
            x1 = x2 = f1Prev = f2Prev = d1Prev = 0.0;
            initialized = false;
        }
    };

    [[nodiscard]] double evalCurve(double x) const noexcept;
    [[nodiscard]] double evalF1(double x) const noexcept;
    [[nodiscard]] double evalF2(double x) const noexcept;
    [[nodiscard]] double processAdaaSample(double x, AdaaChannelState& st) const noexcept;

    WaveshaperConfig config_{};
    double driveLin_ = 1.0;
    double trimLin_ = 1.0;

    std::array<AdaaChannelState, kMaxChannels> adaa_{};
    MultirateOversampler oversampler_{};
    std::array<DcBlocker, kMaxChannels> dcBlockers_{};

    // Fixed scratch buffer for zero-allocation block oversampling
    static constexpr size_t kChunkFrames = 256;
    AlignedBuffer<float> chunkIn_{};
    AlignedBuffer<float> chunkOs_{};
    AlignedBuffer<float> chunkOut_{};
};

} // namespace audio_dsp
