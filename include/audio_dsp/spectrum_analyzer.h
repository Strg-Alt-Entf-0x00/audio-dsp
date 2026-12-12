#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <vector>

namespace audio_dsp {

/**
 * Self-contained native radix-2 Cooley-Tukey FFT spectrum analyzer.
 * Zero external FFT library dependencies.
 *
 * Audio thread calls `pushInterleaved()` without locking; an analysis thread calls
 * `computeBands()` at 30–60 FPS to read logarithmically spaced normalized [0, 1]
 * spectrum bars with smooth decay.
 */
class SpectrumAnalyzer {
public:
    static constexpr size_t kFftSize = 2048;
    static constexpr size_t kRingSize = 4096; // power of two

    SpectrumAnalyzer();

    void setSampleRate(double sampleRateHz) noexcept;
    void reset() noexcept;

    /**
     * Feeds interleaved PCM samples (mono or multi-channel) from audio thread.
     * Does not allocate or acquire a mutex. One producer may run concurrently
     * with analysis calls. Stereo channel powers are averaged so opposite-polarity
     * channels do not cancel; channel layouts with more than two channels are
     * averaged to mono.
     */
    void pushInterleaved(const float* samples, size_t frameCount, int channels) noexcept;

    /**
     * Computes logarithmically spaced bands from 25 Hz to at most 19.5 kHz,
     * normalized to [0.0, 1.0]. Thread-safe against one concurrent
     * `pushInterleaved()` producer.
     */
    [[nodiscard]] std::vector<float> computeBands(size_t bandCount, float smoothing = 0.72f);

    /**
     * Returns dominant peak frequency in Hz from the latest FFT frame (useful for
     * diagnostics and DSP unit tests).
     */
    [[nodiscard]] double dominantFrequencyHz() const;

private:
    using SampleRing = std::array<std::atomic<float>, kRingSize>;

    void computeMagnitudeSpectrum(std::array<float, kFftSize / 2>& outMagnitudes) const;
    void computeSingleChannelSpectrum(
        size_t channelIndex,
        size_t endPos,
        std::array<float, kFftSize / 2>& outMagnitudes) const;

    std::atomic<double> sampleRateHz_{44100.0};
    std::array<SampleRing, 2> ring_{};
    std::atomic<size_t> writePos_{0};
    mutable std::mutex bandsMutex_;

    std::array<float, kFftSize> hannWindow_{};
    std::array<size_t, kFftSize> bitReverse_{};
    std::vector<float> smoothedBands_;
};

} // namespace audio_dsp
