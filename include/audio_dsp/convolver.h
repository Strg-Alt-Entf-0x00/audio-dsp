#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>
#include <audio_dsp/fft.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace audio_dsp {

enum class ConvolutionMode : uint8_t {
    Uniform = 0,     ///< Uniform Overlap-Save partitions (best for short/medium IRs <= ~16k taps)
    NonUniform       ///< Gardner escalating power-of-two partitions (best for long hall/BRIR IRs)
};

/**
 * Hard-Real-Time Zero-Latency Partitioned FFT Convolver (1..8 channels).
 *
 * Hybrid architecture:
 * - First `partitionSize` taps execute via SIMD-accelerated direct time-domain FIR
 *   for exact 0-sample algorithmic latency regardless of audio callback block size.
 * - Remaining impulse response taps execute via either Uniform or Non-Uniform Gardner
 *   escalating-block Overlap-Save FFT partitions (SIMD complex multiply-accumulate).
 * - Zero heap allocations during `processChannel()`, `processInterleavedStereo()`, or `processPlanar()`.
 */
class AUDIO_DSP_API PartitionedConvolver {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    PartitionedConvolver() = default;

    /**
     * Loads a mono impulse response (shared across `channels` independent channel states).
     * `partitionSize` must be a power of two in [64, 2048] (default 256).
     */
    bool loadImpulseResponse(
        const float* ir,
        size_t irLength,
        size_t channels = 2,
        size_t partitionSize = 256,
        ConvolutionMode mode = ConvolutionMode::Uniform);

    /**
     * Loads independent impulse responses per channel (e.g. true stereo L/R room/HRIR/BRIR).
     */
    bool loadMultiChannelImpulseResponse(
        const std::vector<std::vector<float>>& channelIrs,
        size_t partitionSize = 256,
        ConvolutionMode mode = ConvolutionMode::Uniform);

    void reset() noexcept;

    /** Processes a single channel in-place (zero allocations, 0 samples latency). */
    void processChannel(size_t channel, float* samples, size_t frameCount) noexcept;

    /** Processes interleaved stereo float PCM in-place. */
    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

    /** Processes multi-channel planar float PCM in-place. */
    void processPlanar(const PlanarAudioView<float>& view) noexcept;

    [[nodiscard]] bool isLoaded() const noexcept { return !channelStates_.empty(); }
    [[nodiscard]] size_t channels() const noexcept { return channelStates_.size(); }
    [[nodiscard]] size_t irLength() const noexcept { return irLength_; }
    [[nodiscard]] size_t partitionSize() const noexcept { return blockSize_; }
    [[nodiscard]] ConvolutionMode mode() const noexcept { return mode_; }
    [[nodiscard]] size_t stageCount() const noexcept { return stages_.size(); }

private:
    struct StagePlan {
        size_t blockSize = 0;
        size_t fftSize = 0;
        size_t numBins = 0;
        size_t irOffset = 0;
        size_t numPartitions = 0;
        FftFloat fft{};
        FftFloat::Workspace fftWs{};
        AlignedBuffer<float> fftTimeScratch{};
        AlignedBuffer<float> accumRe{};
        AlignedBuffer<float> accumIm{};
    };

    struct StageChannelState {
        std::vector<AlignedBuffer<float>> irPartRe;
        std::vector<AlignedBuffer<float>> irPartIm;
        std::vector<AlignedBuffer<float>> fdlRe;
        std::vector<AlignedBuffer<float>> fdlIm;
        size_t fdlHead = 0;

        AlignedBuffer<float> prevInputBlock{};
        AlignedBuffer<float> curInputBlock{};
        AlignedBuffer<float> tailOutBlock{};
        size_t blockFill = 0;
    };

    struct ChannelState {
        AlignedBuffer<float> headIrRev{};
        AlignedBuffer<float> headHist{};
        size_t headWritePos = 0;
        std::vector<StageChannelState> stages;
    };

    void computeStageBlock(StagePlan& plan, StageChannelState& st) noexcept;

    size_t blockSize_ = 256;
    size_t irLength_ = 0;
    ConvolutionMode mode_ = ConvolutionMode::Uniform;

    std::vector<StagePlan> stages_;
    std::vector<ChannelState> channelStates_;
};

} // namespace audio_dsp
