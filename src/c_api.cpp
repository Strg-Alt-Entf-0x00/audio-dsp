#include "audio_dsp/c_api.h"

#include <cmath>
#include <cstring>
#include <new>

#include "audio_dsp/biquad_filter.h"
#include "audio_dsp/equalizer.h"
#include "audio_dsp/loudness.h"
#include "audio_dsp/mastering_dsp.h"
#include "audio_dsp/resampler.h"
#include "audio_dsp/simd.h"
#include "audio_dsp/time_stretcher.h"

struct adsp_biquad {
    audio_dsp::BiquadFilter impl;
};

struct adsp_equalizer {
    audio_dsp::Equalizer impl;
};

struct adsp_limiter {
    audio_dsp::TruePeakLimiter impl;
};

struct adsp_loudness {
    audio_dsp::LoudnessMeter impl;
};

struct adsp_resampler {
    audio_dsp::SampleRateConverter impl;
};

struct adsp_stretcher {
    audio_dsp::TimeStretcher impl;
};

namespace {

audio_dsp::BiquadType mapBiquadType(adsp_biquad_type t) noexcept {
    switch (t) {
        case ADSP_BIQUAD_LOWPASS:   return audio_dsp::BiquadType::LowPass;
        case ADSP_BIQUAD_HIGHPASS:  return audio_dsp::BiquadType::HighPass;
        case ADSP_BIQUAD_BANDPASS:  return audio_dsp::BiquadType::BandPass;
        case ADSP_BIQUAD_NOTCH:     return audio_dsp::BiquadType::Notch;
        case ADSP_BIQUAD_PEAKING:   return audio_dsp::BiquadType::Peaking;
        case ADSP_BIQUAD_LOWSHELF:  return audio_dsp::BiquadType::LowShelf;
        case ADSP_BIQUAD_HIGHSHELF: return audio_dsp::BiquadType::HighShelf;
        case ADSP_BIQUAD_ALLPASS:   return audio_dsp::BiquadType::AllPass;
        case ADSP_BIQUAD_TILTSHELF: return audio_dsp::BiquadType::TiltShelf;
    }
    return audio_dsp::BiquadType::Peaking;
}

audio_dsp::ResamplerQuality mapQuality(adsp_resampler_quality q) noexcept {
    switch (q) {
        case ADSP_RESAMPLER_FAST:      return audio_dsp::ResamplerQuality::Fast;
        case ADSP_RESAMPLER_HIGH:      return audio_dsp::ResamplerQuality::High;
        case ADSP_RESAMPLER_MASTERING: return audio_dsp::ResamplerQuality::Mastering;
    }
    return audio_dsp::ResamplerQuality::High;
}

}  // namespace

extern "C" {

const char* adsp_version_string(void) {
    return "0.2.0";
}

adsp_simd_level adsp_active_simd_level(void) {
    switch (audio_dsp::simd::activeSimdLevel()) {
        case audio_dsp::simd::SimdLevel::Scalar:  return ADSP_SIMD_SCALAR;
        case audio_dsp::simd::SimdLevel::Sse2:    return ADSP_SIMD_SSE2;
        case audio_dsp::simd::SimdLevel::Avx2Fma: return ADSP_SIMD_AVX2_FMA;
        case audio_dsp::simd::SimdLevel::Neon:    return ADSP_SIMD_NEON;
    }
    return ADSP_SIMD_SCALAR;
}

const char* adsp_simd_level_name(adsp_simd_level level) {
    switch (level) {
        case ADSP_SIMD_SCALAR:   return "Scalar";
        case ADSP_SIMD_SSE2:     return "SSE2";
        case ADSP_SIMD_AVX2_FMA: return "AVX2+FMA";
        case ADSP_SIMD_NEON:     return "ARM64 NEON";
    }
    return "Unknown";
}

/* Biquad */
adsp_biquad* adsp_biquad_create(void) {
    return new (std::nothrow) adsp_biquad{};
}

void adsp_biquad_destroy(adsp_biquad* handle) {
    delete handle;
}

adsp_status adsp_biquad_configure(adsp_biquad* handle,
                                  adsp_biquad_type type,
                                  double sample_rate,
                                  double freq_hz,
                                  double q,
                                  double gain_db,
                                  int use_matched_analog) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        handle->impl.configure(
            mapBiquadType(type),
            sample_rate,
            freq_hz,
            q,
            gain_db,
            true,
            use_matched_analog ? audio_dsp::FilterTopology::MatchedAnalog
                               : audio_dsp::FilterTopology::ZdfSvf);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

float adsp_biquad_process_sample(adsp_biquad* handle, float input) {
    if (!handle) {
        return 0.0f;
    }
    return handle->impl.processSample(input);
}

adsp_status adsp_biquad_process_block(adsp_biquad* handle,
                                      const float* input,
                                      float* output,
                                      size_t num_frames) {
    if (!handle || (!input && num_frames > 0) || (!output && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    if (num_frames == 0) {
        return ADSP_OK;
    }
    if (input != output) {
        std::memcpy(output, input, num_frames * sizeof(float));
    }
    handle->impl.processBlock(output, num_frames);
    return ADSP_OK;
}

void adsp_biquad_reset(adsp_biquad* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Equalizer */
adsp_equalizer* adsp_equalizer_create(void) {
    return new (std::nothrow) adsp_equalizer{};
}

void adsp_equalizer_destroy(adsp_equalizer* handle) {
    delete handle;
}

adsp_status adsp_equalizer_set_sample_rate(adsp_equalizer* handle, double sample_rate) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSampleRate(sample_rate);
    return ADSP_OK;
}

adsp_status adsp_equalizer_set_enabled(adsp_equalizer* handle, int enabled) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setEnabled(enabled != 0);
    return ADSP_OK;
}

adsp_status adsp_equalizer_set_band_gain(adsp_equalizer* handle, int band_index, float gain_db) {
    if (!handle || band_index < 0) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setBandGain(static_cast<size_t>(band_index), gain_db);
    return ADSP_OK;
}

adsp_status adsp_equalizer_set_preamp(adsp_equalizer* handle, float preamp_db) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setPreampDb(preamp_db);
    return ADSP_OK;
}

adsp_status adsp_equalizer_process_stereo(adsp_equalizer* handle,
                                          float* interleaved_stereo,
                                          size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

void adsp_equalizer_reset(adsp_equalizer* handle) {
    if (handle) {
        handle->impl.resetState();
    }
}

/* Limiter */
adsp_limiter* adsp_limiter_create(void) {
    return new (std::nothrow) adsp_limiter{};
}

void adsp_limiter_destroy(adsp_limiter* handle) {
    delete handle;
}

adsp_status adsp_limiter_prepare(adsp_limiter* handle, double sample_rate) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSampleRate(sample_rate);
    return ADSP_OK;
}

adsp_status adsp_limiter_set_ceiling_db(adsp_limiter* handle, float ceiling_db) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setCeilingDb(static_cast<double>(ceiling_db));
    return ADSP_OK;
}

size_t adsp_limiter_latency_frames(const adsp_limiter* handle) {
    return handle ? handle->impl.latencyFrames() : 0;
}

adsp_status adsp_limiter_process_stereo(adsp_limiter* handle,
                                        float* interleaved_stereo,
                                        size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

void adsp_limiter_reset(adsp_limiter* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Loudness */
adsp_loudness* adsp_loudness_create(void) {
    return new (std::nothrow) adsp_loudness{};
}

void adsp_loudness_destroy(adsp_loudness* handle) {
    delete handle;
}

adsp_status adsp_loudness_configure(adsp_loudness* handle,
                                    double sample_rate,
                                    size_t num_channels) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        return handle->impl.configure(sample_rate, num_channels) ? ADSP_OK : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_loudness_process_interleaved(adsp_loudness* handle,
                                              const float* interleaved,
                                              size_t num_frames) {
    if (!handle || (!interleaved && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleaved(interleaved, num_frames);
    return ADSP_OK;
}

adsp_status adsp_loudness_get_snapshot(const adsp_loudness* handle,
                                       adsp_loudness_snapshot* out_snapshot) {
    if (!handle || !out_snapshot) {
        return ADSP_ERR_INVALID_ARG;
    }
    const auto s = handle->impl.metrics();
    out_snapshot->momentary_lufs = s.momentaryLufs;
    out_snapshot->short_term_lufs = s.shortTermLufs;
    out_snapshot->integrated_lufs = s.integratedLufs;
    out_snapshot->loudness_range_lu = s.loudnessRangeLu;
    out_snapshot->true_peak_dbtp = s.truePeakDbtp;
    out_snapshot->sample_peak_dbfs = s.samplePeakDbfs;
    out_snapshot->stereo_correlation = s.stereoCorrelation;
    return ADSP_OK;
}

void adsp_loudness_reset(adsp_loudness* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Resampler */
adsp_resampler* adsp_resampler_create(void) {
    return new (std::nothrow) adsp_resampler{};
}

void adsp_resampler_destroy(adsp_resampler* handle) {
    delete handle;
}

adsp_status adsp_resampler_configure(adsp_resampler* handle,
                                     double input_rate,
                                     double output_rate,
                                     size_t num_channels,
                                     adsp_resampler_quality quality) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        return handle->impl.configure(input_rate, output_rate, num_channels, mapQuality(quality))
            ? ADSP_OK
            : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

size_t adsp_resampler_max_output_frames(const adsp_resampler* handle, size_t input_frames) {
    if (!handle) {
        return 0;
    }
    return static_cast<size_t>(std::ceil(static_cast<double>(input_frames) * handle->impl.ratio())) + 64;
}

size_t adsp_resampler_process_interleaved(adsp_resampler* handle,
                                          const float* input,
                                          size_t input_frames,
                                          float* output,
                                          size_t max_output_frames) {
    if (!handle) {
        return 0;
    }
    return handle->impl.processInterleaved(input, input_frames, output, max_output_frames);
}

void adsp_resampler_reset(adsp_resampler* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* TimeStretcher */
adsp_stretcher* adsp_stretcher_create(void) {
    return new (std::nothrow) adsp_stretcher{};
}

void adsp_stretcher_destroy(adsp_stretcher* handle) {
    delete handle;
}

adsp_status adsp_stretcher_configure(adsp_stretcher* handle,
                                     int sample_rate_hz,
                                     int channels,
                                     adsp_stretch_mode mode) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        handle->impl.configure(
            sample_rate_hz,
            channels,
            (mode == ADSP_STRETCH_PHASE_VOCODER_HPSS)
                ? audio_dsp::TimeStretchMode::PhaseVocoderHpss
                : audio_dsp::TimeStretchMode::Wsola);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_stretcher_set_speed(adsp_stretcher* handle, double speed) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSpeed(speed);
    return ADSP_OK;
}

adsp_status adsp_stretcher_push_interleaved(adsp_stretcher* handle,
                                            const float* samples,
                                            size_t num_frames) {
    if (!handle || (!samples && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        handle->impl.pushInterleaved(samples, num_frames);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

size_t adsp_stretcher_available_frames(const adsp_stretcher* handle) {
    return handle ? handle->impl.availableFrames() : 0;
}

size_t adsp_stretcher_pop_interleaved(adsp_stretcher* handle,
                                      float* out_samples,
                                      size_t max_frames) {
    if (!handle) {
        return 0;
    }
    return handle->impl.popInterleaved(out_samples, max_frames);
}

adsp_status adsp_stretcher_flush(adsp_stretcher* handle) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        handle->impl.flush();
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

void adsp_stretcher_reset(adsp_stretcher* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

}  // extern "C"
