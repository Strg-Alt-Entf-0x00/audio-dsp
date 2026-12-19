#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "audio_dsp/export.h"
#include "audio_dsp/fft.h"

namespace audio_dsp {

inline constexpr double kMinPlaybackSpeed = 0.5;
inline constexpr double kMaxPlaybackSpeed = 2.0;
inline constexpr double kMinExtendedPlaybackSpeed = 0.25;
inline constexpr double kMaxExtendedPlaybackSpeed = 4.0;

enum class TimeStretchMode {
    /// Fast, low-latency stereo-linked WSOLA with SIMD-accelerated NCC.
    Wsola,
    /// Studio polyphonic Phase Vocoder with Harmonic-Percussive separation (HPSS),
    /// Laroche-Dolson identity phase locking, and stereo phase coherence.
    PhaseVocoderHpss
};

/**
 * Native C++20 stereo-linked Time-Stretcher supporting both:
 * - WSOLA (Waveform Similarity Overlap-Add) with SIMD-accelerated NCC (default, v0.1.0 compatible)
 * - PhaseVocoderHpss (HPSS + Identity Phase-Locked Vocoder for polyphonic music)
 *
 * Design highlights:
 * - Constant-Overlap-Add (COLA) unity-gain window reconstruction.
 * - Phase-locked stereo imaging across all channels (1 – 8).
 * - Exact passthrough for ordinary finite PCM samples when speed == 1.0x.
 * - Hardened against NaN/Inf/subnormals, arbitrary chunk sizes, and dynamic mid-stream
 *   speed sweeps.
 */
class AUDIO_DSP_API TimeStretcher {
public:
    TimeStretcher() = default;

    /**
     * Configures sample rate (8 kHz – 384 kHz) and channel count (1 – 8).
     * Allocates working buffers up front so steady-state streaming avoids churn.
     */
    void configure(int sampleRateHz, int channelCount);

    /**
     * Configures sample rate, channel count, and synthesis algorithm mode.
     */
    void configure(int sampleRateHz, int channelCount, TimeStretchMode mode);

    /**
     * Switches time-stretching algorithm mode (resets internal buffers).
     */
    void setMode(TimeStretchMode mode);
    [[nodiscard]] TimeStretchMode mode() const noexcept { return mode_; }

    /**
     * Sets playback tempo factor in [0.5, 2.0] (1.0 = normal, 1.5 = 50% faster,
     * 0.5 = half speed). Non-finite values are clamped safely to 1.0.
     */
    void setSpeed(double speed) noexcept;

    /**
     * Sets playback tempo factor in extended range [0.25, 4.0] (used e.g. by PitchShifter).
     */
    void setExtendedSpeed(double speed) noexcept;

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
    static double clampExtendedSpeed(double speed) noexcept;
    static bool isBypassSpeed(double speed) noexcept;

private:
    void setSpeedInternal(double clampedSpeed) noexcept;
    void synthesizeAvailable();
    void synthesizeWsola();
    void synthesizePhaseVocoder();
    void configurePhaseVocoder();
    void setWindowParameters(size_t windowFrames);
    int64_t findBestLag(int64_t centerFrame, size_t totalInFrames) const noexcept;
    double computeNcc(int64_t candidateFrame) const noexcept;
    void compactInputIfNeeded();
    void compactOutputIfNeeded() noexcept;

    int sampleRateHz_ = 44100;
    int channels_ = 2;
    double speed_ = 1.0;
    TimeStretchMode mode_ = TimeStretchMode::Wsola;

    // WSOLA parameters & state
    size_t windowFrames_ = 2048; // ~46-64 ms, always even
    size_t hopSynth_ = 1024;     // windowFrames_ / 2 (exact 50% COLA overlap)
    size_t searchRadius_ = 512;  // ~11-12 ms phase search tolerance
    size_t configuredWindowFrames_ = 2048;
    size_t configuredSearchRadius_ = 512;

    std::vector<float> hannWindow_;     // length = windowFrames_
    std::vector<float> overlapTail_;    // length = hopSynth_ * channels_
    std::vector<float> naturalRefMono_; // length = hopSynth_ (mono reference for NCC)

    // Parallel mono shadow buffer for SIMD-accelerated NCC
    std::vector<float> inputMonoBuf_;

    std::vector<float> inputBuf_;       // interleaved float FIFO
    size_t inputReadFrame_ = 0;         // base frame offset into inputBuf_
    double analysisCursor_ = 0.0;       // fractional frame cursor relative to inputReadFrame_
    bool primed_ = false;               // true once first frame has seeded overlap state

    std::vector<float> outputBuf_;      // interleaved float FIFO
    size_t outputReadFrame_ = 0;
    double targetOutputFrames_ = 0.0;
    size_t poppedOutputFrames_ = 0;

    // Phase Vocoder + HPSS state
    static constexpr size_t kHpssTimeFrames = 5;
    size_t pvFftSize_ = 2048;
    size_t pvHopSynth_ = 512;
    size_t pvBins_ = 1025;
    float pvColaScale_ = 1.0f;
    FftFloat pvFft_;
    FftFloat::Workspace pvFftWs_;
    std::vector<float> pvWindow_;
    std::vector<float> pvTimeWork_;
    std::vector<float> pvOutAccum_;     // pvFftSize_ * channels_ overlap-add accumulator
    std::vector<std::vector<float>> pvSpecRe_;
    std::vector<std::vector<float>> pvSpecIm_;
    std::vector<float> pvMonoMagCurr_;
    std::vector<float> pvMonoPhaseCurr_;
    std::vector<float> pvMonoPhasePrev_;
    std::vector<float> pvSynthPhasePrev_;
    std::vector<float> pvSynthPhaseCurr_;
    std::vector<float> pvHarmonicMask_;
    std::vector<std::vector<float>> pvMagHistory_;
    size_t pvMagHistWrite_ = 0;
    size_t pvFramesProcessed_ = 0;
    double pvPrevHopAnalysis_ = 512.0;
};

} // namespace audio_dsp
