#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/export.h>
#include <audio_dsp/fft.h>
#include <audio_dsp/stft.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace audio_dsp {

// ============================================================================
// Multi-Channel Peak / RMS / Crest / VU / PPM Level Meter (Hard-Real-Time)
// ============================================================================

struct ChannelLevelMetrics {
    double peakDbfs = -160.0;      ///< Instantaneous / release-ballistic peak (dBFS)
    double peakHoldDbfs = -160.0;  ///< Latched peak hold (dBFS)
    double rmsDbfs = -160.0;       ///< Exponentially smoothed RMS (dBFS)
    double crestFactorDb = 0.0;    ///< Peak - RMS (dB)
};

class AUDIO_DSP_API LevelMeter {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxChannels = 64;

    LevelMeter() = default;

    bool configure(double sampleRateHz, size_t channels = 2, double rmsWindowMs = 300.0, double peakReleaseMs = 300.0);
    void reset() noexcept;
    void resetPeakHold() noexcept;

    void processInterleaved(const float* samples, size_t frameCount) noexcept;
    void processPlanar(const PlanarAudioView<const float>& view) noexcept;

    [[nodiscard]] size_t channels() const noexcept { return channels_; }
    [[nodiscard]] ChannelLevelMetrics channelMetrics(size_t channel) const noexcept;

private:
    double sampleRateHz_ = 48000.0;
    size_t channels_ = 2;
    double rmsAlpha_ = 0.001;
    double peakReleaseCoeff_ = 0.999;

    std::array<double, kMaxChannels> rmsSq_{};
    std::array<double, kMaxChannels> peakEnv_{};
    std::array<double, kMaxChannels> peakHold_{};
};

// ============================================================================
// Hilbert Transform (Analytic Signal & Single-Sideband Frequency Shifter)
// ============================================================================

/**
 * 8th-order polyphase IIR allpass-pair Hilbert transform (Hard-Real-Time).
 * Produces an analytic signal pair (real, imag) with 90 +/- 0.5 deg quadrature
 * across [0.002*Fs, 0.498*Fs] (approx 96 Hz .. 23.9 kHz @ 48 kHz) and unity gain.
 */
class AUDIO_DSP_API HilbertTransform {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    HilbertTransform() = default;
    void reset() noexcept;

    /** Computes analytic pair (re, im) for one sample (im lags re by 90 deg). */
    void processSample(float input, float& outRe, float& outIm) noexcept;

    /** Computes instantaneous envelope sqrt(re^2 + im^2) for a block. */
    void computeEnvelope(const float* input, float* outEnvelope, size_t frameCount) noexcept;

    /** Single-sideband (SSB) frequency shifter: shifts every frequency by +shiftHz. */
    void processFrequencyShift(
        const float* input,
        float* output,
        size_t frameCount,
        double sampleRateHz,
        double shiftHz) noexcept;

private:
    struct Allpass2 {
        double a = 0.0;
        double x1 = 0.0, x2 = 0.0;
        double y1 = 0.0, y2 = 0.0;
        inline double process(double x) noexcept {
            // Exact Niemitalo real-axis 2nd-order allpass: H(z) = (z^-2 - a) / (1 - a*z^-2)
            const double y = a * (y2 - x) + x2;
            x2 = x1; x1 = x;
            y2 = y1; y1 = (std::abs(y) < 1e-28) ? 0.0 : y;
            return y;
        }
        void reset() noexcept { x1 = x2 = y1 = y2 = 0.0; }
    };

    // Exact squared Niemitalo polyphase allpass coefficients (a = c^2)
    std::array<Allpass2, 4> branchA_{{{0.47940086558884}, {0.87621849353931}, {0.97659758950820}, {0.99749925593555}}};
    std::array<Allpass2, 4> branchB_{{{0.16175849836770}, {0.73302893234149}, {0.94534970032911}, {0.99059915668453}}};
    double delayA_ = 0.0;
    double oscPhase_ = 0.0;
};

// ============================================================================
// Spectral Feature Extractor (Scientific Audio Descriptors)
// ============================================================================

struct SpectralFeatures {
    double zeroCrossingRate = 0.0;    ///< Crossings per sample in [0, 1]
    double spectralCentroidHz = 0.0;  ///< Center of mass of power spectrum (Hz)
    double spectralBandwidthHz = 0.0; ///< Standard deviation around centroid (Hz)
    double spectralFlatness = 0.0;    ///< Wiener entropy (geom/arith mean) in [0, 1]
    double spectralRolloffHz = 0.0;   ///< Frequency below which rolloffRatio (85%) energy lies
    double spectralFlux = 0.0;        ///< L2 half-wave rectified spectral change vs previous frame
    double spectralCrest = 0.0;       ///< Peak-to-mean magnitude ratio
};

class AUDIO_DSP_API SpectralFeatureExtractor {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    SpectralFeatureExtractor() = default;

    bool configure(double sampleRateHz, size_t fftSize = 2048, double rolloffRatio = 0.85);
    void reset() noexcept;

    /** Analyzes one time-domain frame of length `fftSize()` with zero heap allocations. */
    [[nodiscard]] SpectralFeatures analyzeFrame(const float* samples) noexcept;

    [[nodiscard]] size_t fftSize() const noexcept { return fft_.size(); }

private:
    double sampleRateHz_ = 48000.0;
    double rolloffRatio_ = 0.85;
    FftFloat fft_{};
    FftFloat::Workspace ws_{};
    AlignedBuffer<float> window_{};
    AlignedBuffer<float> windowed_{};
    AlignedBuffer<float> re_{};
    AlignedBuffer<float> im_{};
    AlignedBuffer<float> prevMag_{};
    bool hasPrevFrame_ = false;
};

// ============================================================================
// Scientific Distortion Analyzer (THD, THD+N, SINAD, SNR)
// ============================================================================

struct DistortionMetrics {
    double fundamentalHz = 0.0;
    double fundamentalLevelDbfs = -160.0;
    double thdPercent = 0.0;
    double thdDb = -160.0;
    double thdPlusNPercent = 0.0;
    double thdPlusNDb = -160.0;
    double sinadDb = 0.0;
    double snrDb = 0.0;
    std::array<double, 9> harmonicDbc{}; ///< H2..H10 relative to fundamental (dBc)
};

/**
 * High-precision FFT-based THD / THD+N / SINAD / SNR analyzer (Offline/Analysis).
 * Uses a 4-term Blackman-Harris window (-92 dB sidelobe floor) for accurate distortion
 * separation down to ~-100 dB without coherent sampling requirements.
 */
class AUDIO_DSP_API DistortionAnalyzer {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::OfflineOrControl;

    /**
     * Analyzes `frameCount` samples (uses largest power-of-two <= min(frameCount, 65536)).
     * If `expectedFundamentalHz <= 0`, automatically locates the dominant fundamental.
     */
    [[nodiscard]] static DistortionMetrics analyze(
        const float* samples,
        size_t frameCount,
        double sampleRateHz,
        double expectedFundamentalHz = 0.0,
        size_t maxHarmonicOrder = 10);
};

// ============================================================================
// Dual-Channel Transfer Function (FRF) & Coherence Analyzer (Welch Method)
// ============================================================================

class AUDIO_DSP_API TransferFunctionAnalyzer {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    TransferFunctionAnalyzer() = default;

    bool configure(double sampleRateHz, size_t fftSize = 2048);
    void reset() noexcept;

    /** Accumulates one frame of length `fftSize()` from reference input `x` and system output `y`. */
    void accumulateFrame(const float* refX, const float* outY) noexcept;

    [[nodiscard]] size_t fftSize() const noexcept { return fft_.size(); }
    [[nodiscard]] size_t numBins() const noexcept { return fft_.numBins(); }
    [[nodiscard]] size_t frameCount() const noexcept { return frameCount_; }
    [[nodiscard]] double binFrequencyHz(size_t bin) const noexcept;

    /** Returns FRF magnitude |H(f)| in dB, phase in radians [-pi, pi], and coherence gamma^2 in [0, 1]. */
    void computeResults(float* outMagDb, float* outPhaseRad, float* outCoherence) const noexcept;

private:
    double sampleRateHz_ = 48000.0;
    size_t frameCount_ = 0;

    FftDouble fft_{};
    FftDouble::Workspace ws_{};
    AlignedBuffer<double> window_{};
    AlignedBuffer<double> bufX_{};
    AlignedBuffer<double> bufY_{};
    AlignedBuffer<double> xRe_{}, xIm_{};
    AlignedBuffer<double> yRe_{}, yIm_{};

    AlignedBuffer<double> sxx_{};
    AlignedBuffer<double> syy_{};
    AlignedBuffer<double> sxyRe_{};
    AlignedBuffer<double> sxyIm_{};
};

} // namespace audio_dsp
