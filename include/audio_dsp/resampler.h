#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace audio_dsp {

/**
 * Clean-room 64-bit Polyphase Allpass Halfband IIR 2x Upsampler / Downsampler.
 *
 * Uses exact Jacobian-elliptic / Landen-transformation allpass pole computation
 * (Valenzuela & Constantinides / Ansari & Liu / Lutovac halfband theory):
 * - Two parallel branches of 1st-order allpass sections in z^-2.
 * - Power-complementary: >120 dB stopband attenuation with < 1e-10 dB passband ripple!
 * - Zero wasted multiplications on zero-stuffed samples.
 * - Ultra-low latency & real-time safe (zero heap allocations during processing).
 */
class AUDIO_DSP_API PolyphaseHalfbandIir2x {
public:
    static constexpr size_t kMaxStagesPerBranch = 8; // Up to 16 allpass coeffs (33rd-order elliptic!)

    PolyphaseHalfbandIir2x();

    /**
     * Designs the polyphase halfband IIR filter for normalized transition bandwidth
     * (passband edge = 0.5 - transitionWidth at 1x rate, e.g. 0.045 => 0.455 * Fs1x)
     * and total number of allpass sections (even number in [4, 16]; default 12 => >125 dB).
     */
    void configure(size_t totalSections = 12, double transitionWidth = 0.045) noexcept;

    void reset() noexcept;

    /** Upsamples one 1x sample into two 2x samples (zero wasted MACs). */
    inline void upsampleSample(double x, double& out0, double& out1) noexcept {
        out0 = processBranch(x, coeffA_, stateA_, branchSize_);
        out1 = processBranch(x, coeffB_, stateB_, branchSize_);
    }

    /** Downsamples two 2x samples into one 1x sample (H(z) = 0.5*(A0(z^2) + z^-1*A1(z^2))). */
    inline double downsampleSample(double x0, double x1) noexcept {
        const double yA = processBranch(x1, coeffA_, stateA_, branchSize_);
        const double yB = processBranch(x0, coeffB_, stateB_, branchSize_);
        return 0.5 * (yA + yB);
    }

    void upsampleBlock(const float* in, float* out2x, size_t inFrames) noexcept;
    void downsampleBlock(const float* in2x, float* out, size_t outFrames) noexcept;

    [[nodiscard]] size_t totalSections() const noexcept { return branchSize_ * 2; }

private:
    static inline double processBranch(
        double x,
        const std::array<double, kMaxStagesPerBranch>& coeffs,
        std::array<double, kMaxStagesPerBranch>& state,
        size_t count) noexcept {
        double v = x;
        for (size_t i = 0; i < count; ++i) {
            const double c = coeffs[i];
            // Exact 1st-order allpass H(z) = (c + z^-1) / (1 + c*z^-1)
            const double dPrev = state[i];
            const double w = v - c * dPrev;
            const double out = c * w + dPrev;
            state[i] = (std::abs(w) < 1e-28) ? 0.0 : w;
            v = out;
        }
        return v;
    }

    std::array<double, kMaxStagesPerBranch> coeffA_{};
    std::array<double, kMaxStagesPerBranch> coeffB_{};
    std::array<double, kMaxStagesPerBranch> stateA_{};
    std::array<double, kMaxStagesPerBranch> stateB_{};
    size_t branchSize_ = 6;
};

/**
 * Clean-room Linear-Phase Polyphase Halfband FIR 2x Upsampler / Downsampler.
 *
 * Uses symmetric Kaiser-windowed halfband sinc (exact zero phase distortion,
 * every alternate tap identically zero => 2x fewer MACs, >120 dB stopband).
 */
class AUDIO_DSP_API LinearPhaseHalfbandFir2x {
public:
    LinearPhaseHalfbandFir2x();

    /** Configures halfband FIR with `halfTaps` non-zero pairs (total taps = 4*halfTaps - 1). */
    void configure(size_t halfTaps = 24, double stopbandDb = 125.0);
    void reset() noexcept;

    void upsampleSample(double x, double& out0, double& out1) noexcept;
    [[nodiscard]] double downsampleSample(double x0, double x1) noexcept;

    void upsampleBlock(const float* in, float* out2x, size_t inFrames) noexcept;
    void downsampleBlock(const float* in2x, float* out, size_t outFrames) noexcept;

    /** Group delay in 1x-rate frames (roundtrip up+down = 2 * latency1xFrames()). */
    [[nodiscard]] size_t latency1xFrames() const noexcept { return halfTaps_ - 1; }

private:
    size_t halfTaps_ = 24;
    std::vector<double> oddCoeffs_; // symmetric pairs h[1], h[3], ..., h[2*halfTaps-1]
    // Circular history for 1x-rate polyphase filtering (double-mirrored for branchless SIMD)
    std::vector<double> histUp_;
    std::vector<double> histDownEven_;
    std::vector<double> histDownOdd_;
    size_t posUp_ = 0;
    size_t posDown_ = 0;
};

enum class OversamplingMode : uint8_t {
    MinimumPhaseIir = 0, // Ultra-low latency polyphase allpass halfband cascade
    LinearPhaseFir,      // Zero phase distortion symmetric halfband FIR cascade
};

/**
 * Multi-stage 1x / 2x / 4x / 8x / 16x Oversampler supporting both Minimum-Phase IIR
 * and Linear-Phase FIR topologies for arbitrary channel counts (1..8).
 */
class AUDIO_DSP_API MultirateOversampler {
public:
    MultirateOversampler() = default;

    /** factor must be 1, 2, 4, 8, or 16. */
    bool configure(size_t channels, size_t factor, OversamplingMode mode, size_t maxBlockFrames = 4096);
    void reset() noexcept;

    /** Upsamples `inFrames` of planar channel `ch` into `out` (length = inFrames * factor). */
    void upsampleChannel(size_t channel, const float* in, float* out, size_t inFrames) noexcept;

    /** Downsamples `outFrames * factor` samples of planar channel `ch` into `out` (length = outFrames). */
    void downsampleChannel(size_t channel, const float* inOversampled, float* out, size_t outFrames) noexcept;

    [[nodiscard]] size_t factor() const noexcept { return factor_; }
    [[nodiscard]] size_t channels() const noexcept { return channels_; }
    [[nodiscard]] OversamplingMode mode() const noexcept { return mode_; }
    [[nodiscard]] double latency1xFrames() const noexcept;

private:
    static constexpr size_t kMaxStages = 4; // 2^4 = 16x

    struct ChannelStages {
        std::array<PolyphaseHalfbandIir2x, kMaxStages> iirUp{};
        std::array<PolyphaseHalfbandIir2x, kMaxStages> iirDown{};
        std::array<LinearPhaseHalfbandFir2x, kMaxStages> firUp{};
        std::array<LinearPhaseHalfbandFir2x, kMaxStages> firDown{};
    };

    size_t channels_ = 0;
    size_t factor_ = 1;
    size_t numStages_ = 0;
    OversamplingMode mode_ = OversamplingMode::MinimumPhaseIir;
    std::vector<ChannelStages> channelStages_;
    AlignedBuffer<float> ping_;
    AlignedBuffer<float> pong_;
};

enum class ResamplerQuality : uint8_t {
    Fast = 0,      // ~95 dB stopband, 32 taps, ultra-fast real-time
    High,          // ~125 dB stopband, 64 taps, studio default
    Mastering,     // >145 dB stopband, 128 taps, mastering/archival grade
};

/**
 * Clean-room High-Precision Arbitrary-Ratio Polyphase Kaiser-Sinc Sample Rate Converter.
 *
 * Supports arbitrary input/output sample rates (8 kHz - 384 kHz) and dynamic ratios
 * (e.g., for varispeed / pitch shifting) across 1-8 interleaved channels.
 * Uses linearly-interpolated high-density polyphase Kaiser-Sinc filter banks
 * accelerated by runtime-dispatched SIMD dot products (SSE2 / AVX2+FMA / NEON).
 */
class AUDIO_DSP_API SampleRateConverter {
public:
    SampleRateConverter() = default;

    bool configure(
        double inputRateHz,
        double outputRateHz,
        size_t channels,
        ResamplerQuality quality = ResamplerQuality::High);

    void setRatio(double outputOverInputRatio) noexcept;
    void reset() noexcept;

    /**
     * Converts `inFrames` of interleaved float PCM into `outSamples` (capacity `maxOutFrames`).
     * Returns number of output frames written. Also updates `framesConsumed` if non-null.
     */
    size_t processInterleaved(
        const float* inSamples,
        size_t inFrames,
        float* outSamples,
        size_t maxOutFrames,
        size_t* framesConsumed = nullptr) noexcept;

    /** Convenience offline helper that converts a full interleaved buffer cleanly including filter tail. */
    std::vector<float> processOffline(const float* inSamples, size_t inFrames);

    [[nodiscard]] double ratio() const noexcept { return ratio_; }
    [[nodiscard]] size_t channels() const noexcept { return channels_; }
    [[nodiscard]] double latencyInputFrames() const noexcept { return static_cast<double>(halfTaps_); }

private:
    void buildFilterBank();

    double ratio_ = 1.0; // outRate / inRate
    size_t channels_ = 2;
    ResamplerQuality quality_ = ResamplerQuality::High;

    size_t taps_ = 64;
    size_t halfTaps_ = 32;
    size_t numPhases_ = 512;
    double cutoffRatio_ = 1.0;

    // Polyphase table: (numPhases_ + 1) rows x taps_ columns (padded for linear phase interpolation)
    std::vector<double> phaseTable_;

    // Planar per-channel sliding history for SIMD-friendly contiguous dot products
    std::vector<AlignedBuffer<double>> history_;
    size_t histFill_ = 0;
    double srcPos_ = 0.0;
};

} // namespace audio_dsp
