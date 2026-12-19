#include "audio_dsp/c_api.h"

#include <cmath>
#include <cstring>
#include <new>

#include "audio_dsp/analysis.h"
#include "audio_dsp/binaural.h"
#include "audio_dsp/biquad_filter.h"
#include "audio_dsp/convolver.h"
#include "audio_dsp/dither.h"
#include "audio_dsp/dynamics.h"
#include "audio_dsp/equalizer.h"
#include "audio_dsp/loudness.h"
#include "audio_dsp/mastering_dsp.h"
#include "audio_dsp/nonlinear.h"
#include "audio_dsp/pitch_shifter.h"
#include "audio_dsp/resampler.h"
#include "audio_dsp/reverb.h"
#include "audio_dsp/simd.h"
#include "audio_dsp/spatial_3d.h"
#include "audio_dsp/time_stretcher.h"

struct adsp_biquad { audio_dsp::BiquadFilter impl; };
struct adsp_equalizer { audio_dsp::Equalizer impl; };
struct adsp_limiter { audio_dsp::TruePeakLimiter impl; };
struct adsp_loudness { audio_dsp::LoudnessMeter impl; };
struct adsp_resampler { audio_dsp::SampleRateConverter impl; };
struct adsp_stretcher { audio_dsp::TimeStretcher impl; };
struct adsp_compressor { audio_dsp::Compressor impl; };
struct adsp_transient_shaper { audio_dsp::TransientShaper impl; };
struct adsp_waveshaper { audio_dsp::Waveshaper impl; };
struct adsp_convolver { audio_dsp::PartitionedConvolver impl; };
struct adsp_pitch_shifter { audio_dsp::PitchShifter impl; };
struct adsp_dither { audio_dsp::WordLengthReducer impl; };
struct adsp_reverb { audio_dsp::Reverb impl; };
struct adsp_binaural { audio_dsp::BinauralRenderer impl; };
struct adsp_level_meter { audio_dsp::LevelMeter impl; };
struct adsp_ambi_rotator { audio_dsp::AmbisonicRotator impl; };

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

audio_dsp::NonlinearCurve mapCurve(adsp_nonlinear_curve c) noexcept {
    switch (c) {
        case ADSP_CURVE_HARD_CLIP:       return audio_dsp::NonlinearCurve::HardClip;
        case ADSP_CURVE_SOFT_CLIP_CUBIC: return audio_dsp::NonlinearCurve::SoftClipCubic;
        case ADSP_CURVE_TANH:            return audio_dsp::NonlinearCurve::Tanh;
        case ADSP_CURVE_ARCTAN:          return audio_dsp::NonlinearCurve::Arctan;
        case ADSP_CURVE_TUBE_ASYMMETRIC: return audio_dsp::NonlinearCurve::TubeAsymmetric;
        case ADSP_CURVE_TAPE_SATURATION: return audio_dsp::NonlinearCurve::TapeSaturation;
    }
    return audio_dsp::NonlinearCurve::Tanh;
}

audio_dsp::AntialiasMode mapAaMode(adsp_antialias_mode m) noexcept {
    switch (m) {
        case ADSP_AA_NONE:  return audio_dsp::AntialiasMode::None;
        case ADSP_AA_ADAA1: return audio_dsp::AntialiasMode::Adaa1;
        case ADSP_AA_ADAA2: return audio_dsp::AntialiasMode::Adaa2;
    }
    return audio_dsp::AntialiasMode::Adaa1;
}

audio_dsp::DitherMode mapDither(adsp_dither_mode d) noexcept {
    switch (d) {
        case ADSP_DITHER_NONE:          return audio_dsp::DitherMode::None;
        case ADSP_DITHER_RPDF:          return audio_dsp::DitherMode::Rpdf;
        case ADSP_DITHER_TPDF:          return audio_dsp::DitherMode::Tpdf;
        case ADSP_DITHER_HIGHPASS_TPDF: return audio_dsp::DitherMode::HighPassTpdf;
    }
    return audio_dsp::DitherMode::HighPassTpdf;
}

audio_dsp::NoiseShapingMode mapShaping(adsp_noise_shaping_mode s) noexcept {
    switch (s) {
        case ADSP_SHAPING_NONE:        return audio_dsp::NoiseShapingMode::None;
        case ADSP_SHAPING_FIRST_ORDER: return audio_dsp::NoiseShapingMode::FirstOrder;
        case ADSP_SHAPING_F_WEIGHTED:  return audio_dsp::NoiseShapingMode::FWeighted;
        case ADSP_SHAPING_E_WEIGHTED:  return audio_dsp::NoiseShapingMode::EWeighted;
    }
    return audio_dsp::NoiseShapingMode::FWeighted;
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

/* Studio Compressor */
adsp_compressor* adsp_compressor_create(void) {
    return new (std::nothrow) adsp_compressor{};
}

void adsp_compressor_destroy(adsp_compressor* handle) {
    delete handle;
}

adsp_status adsp_compressor_prepare(adsp_compressor* handle, double sample_rate) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSampleRate(sample_rate);
    return ADSP_OK;
}

adsp_status adsp_compressor_set_params(adsp_compressor* handle, const adsp_compressor_params* params) {
    if (!handle || !params) {
        return ADSP_ERR_INVALID_ARG;
    }
    audio_dsp::CompressorParams p{};
    p.thresholdDb = params->threshold_db;
    p.ratio = params->ratio;
    p.kneeDb = params->knee_db;
    p.attackMs = params->attack_ms;
    p.releaseMs = params->release_ms;
    p.makeupGainDb = params->makeup_gain_db;
    p.stereoLink = params->stereo_link;
    p.sidechainHpfHz = params->sidechain_hpf_hz;
    p.lookaheadMs = params->lookahead_ms;
    p.detection = params->rms_detection ? audio_dsp::DetectionMode::Rms : audio_dsp::DetectionMode::Peak;
    p.topology = params->feedback_topology ? audio_dsp::CompressorTopology::FeedBack
                                           : audio_dsp::CompressorTopology::FeedForward;
    p.autoMakeup = params->auto_makeup != 0;
    p.upward = params->upward != 0;
    p.maxUpwardBoostDb = params->max_upward_boost_db;
    handle->impl.setParams(p);
    return ADSP_OK;
}

size_t adsp_compressor_latency_frames(const adsp_compressor* handle) {
    return handle ? handle->impl.latencyFrames() : 0;
}

float adsp_compressor_gain_reduction_db(const adsp_compressor* handle) {
    return handle ? handle->impl.gainReductionDb() : 0.0f;
}

adsp_status adsp_compressor_process_stereo(adsp_compressor* handle,
                                           float* interleaved_stereo,
                                           size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

adsp_status adsp_compressor_process_stereo_sidechain(adsp_compressor* handle,
                                                     float* interleaved_stereo,
                                                     const float* interleaved_sidechain,
                                                     size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0) || (!interleaved_sidechain && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereoWithSidechain(interleaved_stereo, interleaved_sidechain, num_frames);
    return ADSP_OK;
}

void adsp_compressor_reset(adsp_compressor* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Transient Shaper */
adsp_transient_shaper* adsp_transient_shaper_create(void) {
    return new (std::nothrow) adsp_transient_shaper{};
}

void adsp_transient_shaper_destroy(adsp_transient_shaper* handle) {
    delete handle;
}

adsp_status adsp_transient_shaper_configure(adsp_transient_shaper* handle,
                                            double sample_rate,
                                            double attack_db,
                                            double sustain_db) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSampleRate(sample_rate);
    audio_dsp::TransientShaperParams p{};
    p.attackDb = attack_db;
    p.sustainDb = sustain_db;
    handle->impl.setParams(p);
    return ADSP_OK;
}

adsp_status adsp_transient_shaper_process_stereo(adsp_transient_shaper* handle,
                                                 float* interleaved_stereo,
                                                 size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

void adsp_transient_shaper_reset(adsp_transient_shaper* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Waveshaper */
adsp_waveshaper* adsp_waveshaper_create(void) {
    return new (std::nothrow) adsp_waveshaper{};
}

void adsp_waveshaper_destroy(adsp_waveshaper* handle) {
    delete handle;
}

adsp_status adsp_waveshaper_configure(adsp_waveshaper* handle,
                                      double sample_rate,
                                      size_t num_channels,
                                      adsp_nonlinear_curve curve,
                                      adsp_antialias_mode aa_mode,
                                      size_t oversampling_factor,
                                      double drive_db,
                                      double wet_mix,
                                      int dc_block) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        audio_dsp::WaveshaperConfig cfg{};
        cfg.sampleRateHz = sample_rate;
        cfg.channels = num_channels;
        cfg.curve = mapCurve(curve);
        cfg.antialias = mapAaMode(aa_mode);
        cfg.oversamplingFactor = oversampling_factor;
        cfg.driveDb = drive_db;
        cfg.wetMix = wet_mix;
        cfg.dcBlock = (dc_block != 0);
        return handle->impl.configure(cfg) ? ADSP_OK : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_waveshaper_process_interleaved(adsp_waveshaper* handle,
                                                float* interleaved,
                                                size_t num_frames) {
    if (!handle || (!interleaved && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleaved(interleaved, num_frames);
    return ADSP_OK;
}

void adsp_waveshaper_reset(adsp_waveshaper* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Partitioned Convolver */
adsp_convolver* adsp_convolver_create(void) {
    return new (std::nothrow) adsp_convolver{};
}

void adsp_convolver_destroy(adsp_convolver* handle) {
    delete handle;
}

adsp_status adsp_convolver_load_ir(adsp_convolver* handle,
                                   const float* ir,
                                   size_t ir_length,
                                   size_t num_channels,
                                   size_t partition_size,
                                   adsp_convolution_mode mode) {
    if (!handle || !ir || ir_length == 0) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        const auto m = (mode == ADSP_CONV_NON_UNIFORM) ? audio_dsp::ConvolutionMode::NonUniform
                                                       : audio_dsp::ConvolutionMode::Uniform;
        return handle->impl.loadImpulseResponse(ir, ir_length, num_channels, partition_size, m)
            ? ADSP_OK
            : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_convolver_process_stereo(adsp_convolver* handle,
                                          float* interleaved_stereo,
                                          size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

void adsp_convolver_reset(adsp_convolver* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Pitch Shifter */
adsp_pitch_shifter* adsp_pitch_shifter_create(void) {
    return new (std::nothrow) adsp_pitch_shifter{};
}

void adsp_pitch_shifter_destroy(adsp_pitch_shifter* handle) {
    delete handle;
}

adsp_status adsp_pitch_shifter_configure(adsp_pitch_shifter* handle,
                                         int sample_rate_hz,
                                         int channels,
                                         int preserve_formants) {
    if (!handle || sample_rate_hz <= 0 || channels <= 0) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        audio_dsp::PitchShiftConfig cfg{};
        cfg.sampleRateHz = sample_rate_hz;
        cfg.channels = channels;
        cfg.preserveFormants = (preserve_formants != 0);
        handle->impl.configure(cfg);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_pitch_shifter_set_semitones(adsp_pitch_shifter* handle, double semitones) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        handle->impl.setSemitones(semitones);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_pitch_shifter_push_interleaved(adsp_pitch_shifter* handle,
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

size_t adsp_pitch_shifter_available_frames(const adsp_pitch_shifter* handle) {
    return handle ? handle->impl.availableFrames() : 0;
}

size_t adsp_pitch_shifter_pop_interleaved(adsp_pitch_shifter* handle,
                                          float* out_samples,
                                          size_t max_frames) {
    return handle ? handle->impl.popInterleaved(out_samples, max_frames) : 0;
}

adsp_status adsp_pitch_shifter_flush(adsp_pitch_shifter* handle) {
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

void adsp_pitch_shifter_reset(adsp_pitch_shifter* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* WordLengthReducer / Dither */
adsp_dither* adsp_dither_create(void) {
    return new (std::nothrow) adsp_dither{};
}

void adsp_dither_destroy(adsp_dither* handle) {
    delete handle;
}

adsp_status adsp_dither_configure(adsp_dither* handle,
                                  int target_bits,
                                  adsp_dither_mode dither,
                                  adsp_noise_shaping_mode shaping,
                                  double sample_rate,
                                  size_t num_channels) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        audio_dsp::WordLengthConfig cfg{};
        cfg.targetBits = target_bits;
        cfg.dither = mapDither(dither);
        cfg.shaping = mapShaping(shaping);
        cfg.sampleRate = sample_rate;
        cfg.numChannels = num_channels;
        handle->impl.configure(cfg);
        return ADSP_OK;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_dither_process_interleaved(adsp_dither* handle,
                                            const float* input,
                                            float* output,
                                            size_t num_channels,
                                            size_t num_frames) {
    if (!handle || (!input && num_frames > 0) || (!output && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleaved(input, output, num_channels, num_frames);
    return ADSP_OK;
}

void adsp_dither_reset(adsp_dither* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* 16-Channel FDN Reverb */
adsp_reverb* adsp_reverb_create(void) {
    return new (std::nothrow) adsp_reverb{};
}

void adsp_reverb_destroy(adsp_reverb* handle) {
    delete handle;
}

adsp_status adsp_reverb_configure(adsp_reverb* handle, const adsp_reverb_params* params) {
    if (!handle || !params) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        audio_dsp::ReverbConfig cfg{};
        cfg.sampleRateHz = params->sample_rate_hz;
        cfg.rt60LowSeconds = params->rt60_low_seconds;
        cfg.rt60HighSeconds = params->rt60_high_seconds;
        cfg.dampingCrossoverHz = params->damping_crossover_hz;
        cfg.roomSize = params->room_size;
        cfg.preDelayMs = params->pre_delay_ms;
        cfg.diffusion = params->diffusion;
        cfg.modulationDepth = params->modulation_depth;
        cfg.earlyLevel = params->early_level;
        cfg.lateLevel = params->late_level;
        cfg.wetMix = params->wet_mix;
        cfg.stereoWidth = params->stereo_width;
        return handle->impl.configure(cfg) ? ADSP_OK : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_reverb_process_stereo(adsp_reverb* handle,
                                       float* interleaved_stereo,
                                       size_t num_frames) {
    if (!handle || (!interleaved_stereo && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleavedStereo(interleaved_stereo, num_frames);
    return ADSP_OK;
}

void adsp_reverb_reset(adsp_reverb* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Binaural / HRTF Renderer */
adsp_binaural* adsp_binaural_create(void) {
    return new (std::nothrow) adsp_binaural{};
}

void adsp_binaural_destroy(adsp_binaural* handle) {
    delete handle;
}

adsp_status adsp_binaural_configure_default(adsp_binaural* handle,
                                            double sample_rate,
                                            size_t hrir_length) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    try {
        return handle->impl.configureDefault(sample_rate, hrir_length) ? ADSP_OK : ADSP_ERR_INVALID_ARG;
    } catch (...) {
        return ADSP_ERR_INTERNAL;
    }
}

adsp_status adsp_binaural_set_direction(adsp_binaural* handle,
                                        double azimuth_rad,
                                        double elevation_rad) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setSourceDirection(azimuth_rad, elevation_rad);
    return ADSP_OK;
}

adsp_status adsp_binaural_process_mono_to_stereo(adsp_binaural* handle,
                                                 const float* mono_in,
                                                 float* left_out,
                                                 float* right_out,
                                                 size_t num_frames) {
    if (!handle || ((!mono_in || !left_out || !right_out) && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processMonoToStereo(mono_in, left_out, right_out, num_frames);
    return ADSP_OK;
}

void adsp_binaural_reset(adsp_binaural* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Multi-Channel Level Meter */
adsp_level_meter* adsp_level_meter_create(void) {
    return new (std::nothrow) adsp_level_meter{};
}

void adsp_level_meter_destroy(adsp_level_meter* handle) {
    delete handle;
}

adsp_status adsp_level_meter_configure(adsp_level_meter* handle,
                                       double sample_rate,
                                       size_t num_channels,
                                       double rms_window_ms,
                                       double peak_release_ms) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    return handle->impl.configure(sample_rate, num_channels, rms_window_ms, peak_release_ms)
        ? ADSP_OK
        : ADSP_ERR_INVALID_ARG;
}

adsp_status adsp_level_meter_process_interleaved(adsp_level_meter* handle,
                                                 const float* interleaved,
                                                 size_t num_frames) {
    if (!handle || (!interleaved && num_frames > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.processInterleaved(interleaved, num_frames);
    return ADSP_OK;
}

adsp_status adsp_level_meter_get_channel(const adsp_level_meter* handle,
                                         size_t channel,
                                         adsp_channel_level* out_level) {
    if (!handle || !out_level || channel >= handle->impl.channels()) {
        return ADSP_ERR_INVALID_ARG;
    }
    const auto m = handle->impl.channelMetrics(channel);
    out_level->peak_dbfs = m.peakDbfs;
    out_level->peak_hold_dbfs = m.peakHoldDbfs;
    out_level->rms_dbfs = m.rmsDbfs;
    out_level->crest_factor_db = m.crestFactorDb;
    return ADSP_OK;
}

void adsp_level_meter_reset(adsp_level_meter* handle) {
    if (handle) {
        handle->impl.reset();
    }
}

/* Ambisonics */
adsp_status adsp_ambi_evaluate_basis(size_t order,
                                     double azimuth_rad,
                                     double elevation_rad,
                                     int use_n3d,
                                     float* out_weights) {
    if (!out_weights || order > audio_dsp::Ambisonics::kMaxOrder) {
        return ADSP_ERR_INVALID_ARG;
    }
    audio_dsp::Ambisonics::evaluateBasis(
        order,
        azimuth_rad,
        elevation_rad,
        use_n3d ? audio_dsp::AmbisonicNorm::N3D : audio_dsp::AmbisonicNorm::SN3D,
        out_weights);
    return ADSP_OK;
}

adsp_ambi_rotator* adsp_ambi_rotator_create(void) {
    return new (std::nothrow) adsp_ambi_rotator{};
}

void adsp_ambi_rotator_destroy(adsp_ambi_rotator* handle) {
    delete handle;
}

adsp_status adsp_ambi_rotator_configure(adsp_ambi_rotator* handle, size_t order, int use_n3d) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    return handle->impl.configure(
               order, use_n3d ? audio_dsp::AmbisonicNorm::N3D : audio_dsp::AmbisonicNorm::SN3D)
        ? ADSP_OK
        : ADSP_ERR_INVALID_ARG;
}

adsp_status adsp_ambi_rotator_set_ypr(adsp_ambi_rotator* handle,
                                      double yaw_rad,
                                      double pitch_rad,
                                      double roll_rad) {
    if (!handle) {
        return ADSP_ERR_INVALID_ARG;
    }
    handle->impl.setYawPitchRoll(yaw_rad, pitch_rad, roll_rad);
    return ADSP_OK;
}

adsp_status adsp_ambi_rotator_process_planar(adsp_ambi_rotator* handle,
                                             float* const* channel_ptrs,
                                             size_t num_channels,
                                             size_t num_frames) {
    if (!handle || (!channel_ptrs && num_channels > 0)) {
        return ADSP_ERR_INVALID_ARG;
    }
    audio_dsp::PlanarAudioView<float> view{channel_ptrs, num_channels, num_frames};
    handle->impl.processPlanar(view);
    return ADSP_OK;
}

}  // extern "C"
