#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>
#include <audio_dsp/fft.h>

#include <cstddef>
#include <vector>

namespace audio_dsp {

/**
 * Clean-room Zero-Latency Partitioned FFT Convolver (mono or multi-channel).
 *
 * Hybrid architecture:
 * - First `partitionSize` taps execute via SIMD-accelerated direct time-domain FIR
 *   for exact 0-sample algorithmic latency regardless of audio callback block size.
 * - Remaining impulse response taps execute via uniform Overlap-Save partitioned
 *   frequency-domain convolution (R2C FFT + SIMD complex multiply-accumulate).
 * - Zero heap allocations during `processChannel()` / `processInterleavedStereo()`.
 */
class AUDIO_DSP_API PartitionedConvolver {
public:
    PartitionedConvolver() = default;

    /**
     * Loads a mono impulse response (shared across `channels` independent channel states).
     * `partitionSize` must be a power of two in [64, 2048] (default 256).
     */
    bool loadImpulseResponse(
        const float* ir,
        size_t irLength,
        size_t channels = 2,
        size_t partitionSize = 256);

    /**
     * Loads independent impulse responses per channel (e.g. true stereo L/R room/headphone FIR).
     */
    bool loadMultiChannelImpulseResponse(
        const std::vector<std::vector<float>>& channelIrs,
        size_t partitionSize = 256);

    void reset() noexcept;

    /** Processes a single channel in-place (zero allocations, 0 samples latency). */
    void processChannel(size_t channel, float* samples, size_t frameCount) noexcept;

    /** Processes interleaved stereo float PCM in-place. */
    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

    [[nodiscard]] bool isLoaded() const noexcept { return !channelStates_.empty(); }
    [[nodiscard]] size_t channels() const noexcept { return channelStates_.size(); }
    [[nodiscard]] size_t irLength() const noexcept { return irLength_; }
    [[nodiscard]] size_t partitionSize() const noexcept { return blockSize_; }

private:
    struct ChannelState {
        // Reversed head IR for direct SIMD dot product (length = blockSize_)
        AlignedBuffer<float> headIrRev{};
        // Double-mirrored circular history for direct head FIR (length = 2 * blockSize_)
        AlignedBuffer<float> headHist{};
        size_t headWritePos = 0;

        // Tail IR partitions in frequency domain: numTailPartitions x numBins
        std::vector<AlignedBuffer<float>> irPartRe;
        std::vector<AlignedBuffer<float>> irPartIm;

        // Frequency-domain delay line (FDL) of past input blocks
        std::vector<AlignedBuffer<float>> fdlRe;
        std::vector<AlignedBuffer<float>> fdlIm;
        size_t fdlHead = 0;

        // Overlap-Save time-domain input accumulator (length = 2 * blockSize_)
        AlignedBuffer<float> prevInputBlock{};
        AlignedBuffer<float> curInputBlock{};
        AlignedBuffer<float> tailOutBlock{};
        size_t blockFill = 0;
    };

    void computeTailBlock(ChannelState& st) noexcept;

    size_t blockSize_ = 256;
    size_t fftSize_ = 512;
    size_t numBins_ = 257;
    size_t irLength_ = 0;
    size_t numTailPartitions_ = 0;

    FftFloat fft_{};
    FftFloat::Workspace fftWs_{};
    AlignedBuffer<float> fftTimeScratch_{};
    AlignedBuffer<float> accumRe_{};
    AlignedBuffer<float> accumIm_{};

    std::vector<ChannelState> channelStates_;
};

} // namespace audio_dsp
