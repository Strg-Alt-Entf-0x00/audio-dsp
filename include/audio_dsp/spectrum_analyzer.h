#pragma once

#include <audio_dsp/export.h>
#include <audio_dsp/fft.h>
#include <audio_dsp/stft.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <vector>

namespace audio_dsp {

/**
 * Self-contained native Real-to-Complex FFT spectrum analyzer.
 * Zero external FFT library dependencies.
 *
 * Audio thread calls `pushInterleaved()` without locking or allocating;
 * analysis threads call `computeBands()`, `computeOctaveBands()`,
 * `dominantFrequencyHz()`, or `stereoCorrelation()` safely concurrently.
 */
class AUDIO_DSP_API SpectrumAnalyzer {
public:
    static constexpr size_t kFftSize = 2048;
    static constexpr size_t kMaxFftSize = 8192;
    static constexpr size_t kRingSize = 16384; // power of two (>= 2 * kMaxFftSize)

    SpectrumAnalyzer();

    void setSampleRate(double sampleRateHz) noexcept;
    [[nodiscard]] double sampleRate() const noexcept { return sampleRateHz_.load(std::memory_order_acquire); }

    /** Configures FFT size (power of two in [256, 8192]; default 2048). Control-thread method. */
    bool setFftSize(size_t fftSize);
    [[nodiscard]] size_t fftSize() const noexcept { return activeFftSize_.load(std::memory_order_acquire); }

    /** Selects analysis window (default Hann; BlackmanHarris4 / FlatTop for precision metrology). */
    void setWindowType(WindowType type);

    void reset() noexcept;

    /**
     * Feeds interleaved PCM samples (mono or multi-channel) from audio thread.
     * Does not allocate or acquire a mutex. Stereo channel powers are averaged so
     * opposite-polarity channels do not cancel.
     */
    void pushInterleaved(const float* samples, size_t frameCount, int channels) noexcept;

    /**
     * Computes logarithmically spaced bands from 25 Hz to at most 19.5 kHz,
     * normalized to [0.0, 1.0]. Thread-safe against one concurrent producer.
     */
    [[nodiscard]] std::vector<float> computeBands(size_t bandCount, float smoothing = 0.72f);

    /**
     * Computes fractional-octave RTA spectrum in dBFS (e.g. bandsPerOctave = 3 for ISO 1/3-octave
     * from 20 Hz to min(20 kHz, 0.48 * Fs)).
     */
    [[nodiscard]] std::vector<float> computeOctaveBandsDb(size_t bandsPerOctave = 3) const;

    /**
     * Returns dominant peak frequency in Hz from the latest FFT frame using parabolic
     * log-magnitude sub-bin interpolation.
     */
    [[nodiscard]] double dominantFrequencyHz() const;

    /**
     * Returns stereo phase correlation in [-1.0, +1.0] (+1 = mono/in-phase, 0 = decorrelated,
     * -1 = opposite polarity) over the latest analysis window.
     */
    [[nodiscard]] double stereoCorrelation() const noexcept;

private:
    using SampleRing = std::array<std::atomic<float>, kRingSize>;

    void rebuildWindowLocked(size_t fftSize, WindowType type);
    void computeMagnitudeSpectrumLocked(std::vector<float>& outMagnitudes) const;

    std::atomic<double> sampleRateHz_{44100.0};
    std::atomic<size_t> activeFftSize_{kFftSize};
    std::array<SampleRing, 2> ring_{};
    std::atomic<size_t> writePos_{0};
    mutable std::mutex analysisMutex_;

    FftFloat fft_{};
    WindowType windowType_ = WindowType::Hann;
    std::vector<float> window_;
    float windowScale_ = 1.0f;
    std::vector<float> smoothedBands_;
};

} // namespace audio_dsp
