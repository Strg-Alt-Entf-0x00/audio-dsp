#pragma once

#include <cstddef>
#include <vector>

#include "audio_dsp/export.h"
#include "audio_dsp/fft.h"
#include "audio_dsp/resampler.h"
#include "audio_dsp/time_stretcher.h"

namespace audio_dsp {

struct PitchShiftConfig {
    int sampleRateHz = 48000;
    int channels = 2;
    TimeStretchMode stretchMode = TimeStretchMode::PhaseVocoderHpss;
    ResamplerQuality resamplerQuality = ResamplerQuality::High;
    bool preserveFormants = false;
};

/**
 * High-precision multichannel Pitch Shifter (±24 semitones) preserving exact
 * clip duration by combining TimeStretcher (WSOLA or HPSS Phase Vocoder) with
 * SIMD Kaiser-Sinc SampleRateConverter, plus optional real-cepstrum vocal/instrument
 * formant preservation.
 */
class AUDIO_DSP_API PitchShifter {
public:
    PitchShifter() = default;

    void configure(const PitchShiftConfig& config);
    void setSemitones(double semitones);
    void setPitchRatio(double ratio);

    [[nodiscard]] double semitones() const noexcept { return semitones_; }
    [[nodiscard]] double pitchRatio() const noexcept { return pitchRatio_; }
    [[nodiscard]] const PitchShiftConfig& config() const noexcept { return config_; }

    void pushInterleaved(const float* samples, std::size_t frameCount);
    [[nodiscard]] std::size_t availableFrames() const noexcept;
    std::size_t popInterleaved(float* outSamples, std::size_t maxFrames) noexcept;
    void flush();
    void reset() noexcept;

private:
    void drainStretcherToResampler();
    void applyCepstralFormantPreservation(std::vector<float>& shiftedInterleaved,
                                          const std::vector<float>& origInterleaved);
    void computeCepstralEnvelope(const float* timeFrame,
                                 std::size_t fftSize,
                                 std::vector<float>& outLogEnv);

    PitchShiftConfig config_{};
    double semitones_ = 0.0;
    double pitchRatio_ = 1.0;

    TimeStretcher stretcher_;
    SampleRateConverter resampler_;
    bool configured_ = false;

    std::vector<float> stretchedTemp_;
    std::vector<float> resampledTemp_;
    std::vector<float> origHistory_;   // Used when preserveFormants == true
    std::vector<float> outputBuf_;
    std::size_t outputReadFrame_ = 0;

    // Cepstral formant transfer workspace
    FftFloat cepFft_;
    FftFloat::Workspace cepFftWs_;
    std::size_t cepFftSize_ = 1024;
    std::vector<float> cepWindow_;
    std::vector<float> cepSpecRe_;
    std::vector<float> cepSpecIm_;
    std::vector<float> cepReal_;
    std::vector<float> cepOrigEnv_;
    std::vector<float> cepShiftEnv_;
};

}  // namespace audio_dsp
