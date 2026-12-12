#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace audio_dsp {

inline constexpr double kMinPlaybackSpeed = 0.5;
inline constexpr double kMaxPlaybackSpeed = 2.0;

/**
 * 100% self-owned native C++20 stereo-linked WSOLA (Waveform Similarity
 * Overlap-Add) time-stretcher.
 *
 * Changes playback speed (0.50x – 2.00x) without intentionally changing pitch.
 *
 * Design highlights:
 * - Constant-Overlap-Add (COLA) 50%-overlap Hann window reconstruction (unity gain).
 * - Coarse-to-fine Normalized Cross-Correlation (NCC) waveform phase matching on
 *   mono sum, applied identically to all channels for phase-locked stereo imaging.
 * - Exact passthrough for ordinary finite PCM samples when speed == 1.0x.
 * - Hardened against NaN/Inf/subnormals, arbitrary chunk sizes, and dynamic mid-stream
 *   speed sweeps.
 */
class TimeStretcher {
public:
    TimeStretcher() = default;

    /**
     * Configures sample rate (8 kHz – 384 kHz) and channel count (1 – 8).
     * Allocates working buffers up front so steady-state streaming avoids churn.
     */
    void configure(int sampleRateHz, int channelCount);

    /**
     * Sets playback tempo factor in [0.5, 2.0] (1.0 = normal, 1.5 = 50% faster,
     * 0.5 = half speed). Non-finite values are clamped safely to 1.0.
     */
    void setSpeed(double speed) noexcept;

    [[nodiscard]] double speed() const noexcept { return speed_; }
    [[nodiscard]] int sampleRate() const noexcept { return sampleRateHz_; }
    [[nodiscard]] int channels() const noexcept { return channels_; }
    [[nodiscard]] bool isBypass() const noexcept { return isBypassSpeed(speed_); }

    /**
     * Pushes interleaved float PCM frames into the stretcher and synthesizes
     * as many output frames as ready.
     */
    void pushInterleaved(const float* samples, size_t frameCount);

    /**
     * Number of synthesized interleaved frames currently ready to pop.
     */
    [[nodiscard]] size_t availableFrames() const noexcept;

    /**
     * Pops up to `maxFrames` synthesized interleaved frames into `outSamples`.
     * Returns the exact number of frames written.
     */
    size_t popInterleaved(float* outSamples, size_t maxFrames) noexcept;

    /**
     * Drains remaining overlap tail and residual buffered frames at end-of-stream.
     * Short clips use a reduced WSOLA window; clips shorter than 24 frames use
     * linear interpolation, which changes pitch.
     */
    void flush();

    /**
     * Clears internal FIFOs and overlap state (call on track switch or seek).
     */
    void reset() noexcept;

    static double clampSpeed(double speed) noexcept;
    static bool isBypassSpeed(double speed) noexcept;

private:
    void synthesizeAvailable();
    void setWindowParameters(size_t windowFrames);
    int64_t findBestLag(int64_t centerFrame, size_t totalInFrames) const noexcept;
    double computeNcc(int64_t candidateFrame) const noexcept;
    void compactInputIfNeeded();
    void compactOutputIfNeeded() noexcept;

    int sampleRateHz_ = 44100;
    int channels_ = 2;
    double speed_ = 1.0;

    size_t windowFrames_ = 2048; // ~46-64 ms, always even
    size_t hopSynth_ = 1024;     // windowFrames_ / 2 (exact 50% COLA overlap)
    size_t searchRadius_ = 512;  // ~11-12 ms phase search tolerance
    size_t configuredWindowFrames_ = 2048;
    size_t configuredSearchRadius_ = 512;

    std::vector<float> hannWindow_;     // length = windowFrames_
    std::vector<float> overlapTail_;    // length = hopSynth_ * channels_
    std::vector<float> naturalRefMono_; // length = hopSynth_ (mono reference for NCC)

    std::vector<float> inputBuf_;       // interleaved float FIFO
    size_t inputReadFrame_ = 0;         // base frame offset into inputBuf_
    double analysisCursor_ = 0.0;       // fractional frame cursor relative to inputReadFrame_
    bool primed_ = false;               // true once first WSOLA frame has seeded overlapTail_

    std::vector<float> outputBuf_;      // interleaved float FIFO
    size_t outputReadFrame_ = 0;
    double targetOutputFrames_ = 0.0;
    size_t poppedOutputFrames_ = 0;
};

} // namespace audio_dsp
