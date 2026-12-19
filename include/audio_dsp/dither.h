#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "audio_dsp/export.h"

namespace audio_dsp {

enum class DitherMode {
    None,
    Rpdf,
    Tpdf,
    HighPassTpdf
};

enum class NoiseShapingMode {
    None,
    FirstOrder,
    FWeighted,
    EWeighted
};

struct WordLengthConfig {
    int targetBits = 16;
    DitherMode dither = DitherMode::HighPassTpdf;
    NoiseShapingMode shaping = NoiseShapingMode::FWeighted;
    double sampleRate = 48000.0;
    std::size_t numChannels = 2;
    std::uint64_t seed = 0x51A7E2D9C4B8F103ULL;
};

class AUDIO_DSP_API WordLengthReducer {
public:
    static constexpr std::size_t kMaxChannels = 8;
    static constexpr std::size_t kMaxOrder = 9;

    WordLengthReducer();

    void configure(const WordLengthConfig& config);
    void reset();

    [[nodiscard]] const WordLengthConfig& config() const noexcept { return config_; }
    [[nodiscard]] int shapingOrder() const noexcept { return order_; }

    /// Returns the active error-feedback coefficients c_1..c_M such that
    /// the Noise Transfer Function is NTF(z) = 1 - sum_{k=1..M} c_k * z^-k.
    [[nodiscard]] const std::array<double, kMaxOrder>& feedbackCoeffs() const noexcept { return coeffs_; }

    /// Process a single sample on channel `channel` (0-indexed), returning quantized float in [-1, 1].
    [[nodiscard]] float processSample(std::size_t channel, float input) noexcept;

    /// Process planar multichannel audio in-place or out-of-place.
    void processPlanar(const float* const* inputs,
                       float* const* outputs,
                       std::size_t numChannels,
                       std::size_t numFrames) noexcept;

    /// Process interleaved multichannel audio in-place or out-of-place.
    void processInterleaved(const float* input,
                            float* output,
                            std::size_t numChannels,
                            std::size_t numFrames) noexcept;

    /// Process stereo planar audio in-place.
    void processStereoInPlace(float* left, float* right, std::size_t numFrames) noexcept;

private:
    struct ChannelState {
        std::uint64_t rngState = 1;
        double prevUniform = 0.0;
        std::array<double, kMaxOrder> errorHistory{};
    };

    void designShapingFilter();
    void designPsychoacousticShaper(int order, double contrastDb);
    [[nodiscard]] double nextUniform(ChannelState& st) noexcept;

    WordLengthConfig config_{};
    int order_ = 0;
    double quantScale_ = 32768.0;
    double invQuantScale_ = 1.0 / 32768.0;
    double maxCode_ = 32767.0;
    double minCode_ = -32768.0;
    std::array<double, kMaxOrder> coeffs_{};
    std::array<ChannelState, kMaxChannels> states_{};
};

}  // namespace audio_dsp
