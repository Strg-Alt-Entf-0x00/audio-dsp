#ifndef AUDIO_DSP_C_API_H
#define AUDIO_DSP_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "audio_dsp/export.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum adsp_status {
    ADSP_OK = 0,
    ADSP_ERR_INVALID_ARG = 1,
    ADSP_ERR_ALLOC = 2,
    ADSP_ERR_INTERNAL = 3
} adsp_status;

typedef enum adsp_simd_level {
    ADSP_SIMD_SCALAR = 0,
    ADSP_SIMD_SSE2 = 1,
    ADSP_SIMD_AVX2_FMA = 2,
    ADSP_SIMD_NEON = 3
} adsp_simd_level;

typedef enum adsp_biquad_type {
    ADSP_BIQUAD_LOWPASS = 0,
    ADSP_BIQUAD_HIGHPASS = 1,
    ADSP_BIQUAD_BANDPASS = 2,
    ADSP_BIQUAD_NOTCH = 3,
    ADSP_BIQUAD_PEAKING = 4,
    ADSP_BIQUAD_LOWSHELF = 5,
    ADSP_BIQUAD_HIGHSHELF = 6,
    ADSP_BIQUAD_ALLPASS = 7,
    ADSP_BIQUAD_TILTSHELF = 8
} adsp_biquad_type;

typedef enum adsp_resampler_quality {
    ADSP_RESAMPLER_FAST = 0,
    ADSP_RESAMPLER_HIGH = 1,
    ADSP_RESAMPLER_MASTERING = 2
} adsp_resampler_quality;

typedef enum adsp_stretch_mode {
    ADSP_STRETCH_WSOLA = 0,
    ADSP_STRETCH_PHASE_VOCODER_HPSS = 1
} adsp_stretch_mode;

typedef enum adsp_convolution_mode {
    ADSP_CONV_UNIFORM = 0,
    ADSP_CONV_NON_UNIFORM = 1
} adsp_convolution_mode;

typedef enum adsp_nonlinear_curve {
    ADSP_CURVE_HARD_CLIP = 0,
    ADSP_CURVE_SOFT_CLIP_CUBIC = 1,
    ADSP_CURVE_TANH = 2,
    ADSP_CURVE_ARCTAN = 3,
    ADSP_CURVE_TUBE_ASYMMETRIC = 4,
    ADSP_CURVE_TAPE_SATURATION = 5
} adsp_nonlinear_curve;

typedef enum adsp_antialias_mode {
    ADSP_AA_NONE = 0,
    ADSP_AA_ADAA1 = 1,
    ADSP_AA_ADAA2 = 2
} adsp_antialias_mode;

typedef enum adsp_dither_mode {
    ADSP_DITHER_NONE = 0,
    ADSP_DITHER_RPDF = 1,
    ADSP_DITHER_TPDF = 2,
    ADSP_DITHER_HIGHPASS_TPDF = 3
} adsp_dither_mode;

typedef enum adsp_noise_shaping_mode {
    ADSP_SHAPING_NONE = 0,
    ADSP_SHAPING_FIRST_ORDER = 1,
    ADSP_SHAPING_F_WEIGHTED = 2,
    ADSP_SHAPING_E_WEIGHTED = 3
} adsp_noise_shaping_mode;

typedef struct adsp_biquad adsp_biquad;
typedef struct adsp_equalizer adsp_equalizer;
typedef struct adsp_limiter adsp_limiter;
typedef struct adsp_loudness adsp_loudness;
typedef struct adsp_resampler adsp_resampler;
typedef struct adsp_stretcher adsp_stretcher;
typedef struct adsp_compressor adsp_compressor;
typedef struct adsp_transient_shaper adsp_transient_shaper;
typedef struct adsp_waveshaper adsp_waveshaper;
typedef struct adsp_convolver adsp_convolver;
typedef struct adsp_pitch_shifter adsp_pitch_shifter;
typedef struct adsp_dither adsp_dither;
typedef struct adsp_reverb adsp_reverb;
typedef struct adsp_binaural adsp_binaural;
typedef struct adsp_level_meter adsp_level_meter;
typedef struct adsp_ambi_rotator adsp_ambi_rotator;

typedef struct adsp_loudness_snapshot {
    double momentary_lufs;
    double short_term_lufs;
    double integrated_lufs;
    double loudness_range_lu;
    double true_peak_dbtp;
    double sample_peak_dbfs;
    double stereo_correlation;
} adsp_loudness_snapshot;

typedef struct adsp_compressor_params {
    double threshold_db;
    double ratio;
    double knee_db;
    double attack_ms;
    double release_ms;
    double makeup_gain_db;
    double stereo_link;
    double sidechain_hpf_hz;
    double lookahead_ms;
    int rms_detection;
    int feedback_topology;
    int auto_makeup;
    int upward;
    double max_upward_boost_db;
} adsp_compressor_params;

typedef struct adsp_channel_level {
    double peak_dbfs;
    double peak_hold_dbfs;
    double rms_dbfs;
    double crest_factor_db;
} adsp_channel_level;

typedef struct adsp_reverb_params {
    double sample_rate_hz;
    double rt60_low_seconds;
    double rt60_high_seconds;
    double damping_crossover_hz;
    double room_size;
    double pre_delay_ms;
    double diffusion;
    double modulation_depth;
    double early_level;
    double late_level;
    double wet_mix;
    double stereo_width;
} adsp_reverb_params;

/* Library metadata & runtime SIMD inspection */
AUDIO_DSP_API const char* adsp_version_string(void);
AUDIO_DSP_API adsp_simd_level adsp_active_simd_level(void);
AUDIO_DSP_API const char* adsp_simd_level_name(adsp_simd_level level);

/* Biquad filter */
AUDIO_DSP_API adsp_biquad* adsp_biquad_create(void);
AUDIO_DSP_API void adsp_biquad_destroy(adsp_biquad* handle);
AUDIO_DSP_API adsp_status adsp_biquad_configure(adsp_biquad* handle,
                                                adsp_biquad_type type,
                                                double sample_rate,
                                                double freq_hz,
                                                double q,
                                                double gain_db,
                                                int use_matched_analog);
AUDIO_DSP_API float adsp_biquad_process_sample(adsp_biquad* handle, float input);
AUDIO_DSP_API adsp_status adsp_biquad_process_block(adsp_biquad* handle,
                                                    const float* input,
                                                    float* output,
                                                    size_t num_frames);
AUDIO_DSP_API void adsp_biquad_reset(adsp_biquad* handle);

/* Equalizer */
AUDIO_DSP_API adsp_equalizer* adsp_equalizer_create(void);
AUDIO_DSP_API void adsp_equalizer_destroy(adsp_equalizer* handle);
AUDIO_DSP_API adsp_status adsp_equalizer_set_sample_rate(adsp_equalizer* handle, double sample_rate);
AUDIO_DSP_API adsp_status adsp_equalizer_set_enabled(adsp_equalizer* handle, int enabled);
AUDIO_DSP_API adsp_status adsp_equalizer_set_band_gain(adsp_equalizer* handle, int band_index, float gain_db);
AUDIO_DSP_API adsp_status adsp_equalizer_set_preamp(adsp_equalizer* handle, float preamp_db);
AUDIO_DSP_API adsp_status adsp_equalizer_process_stereo(adsp_equalizer* handle,
                                                        float* interleaved_stereo,
                                                        size_t num_frames);
AUDIO_DSP_API void adsp_equalizer_reset(adsp_equalizer* handle);

/* True-Peak Limiter */
AUDIO_DSP_API adsp_limiter* adsp_limiter_create(void);
AUDIO_DSP_API void adsp_limiter_destroy(adsp_limiter* handle);
AUDIO_DSP_API adsp_status adsp_limiter_prepare(adsp_limiter* handle, double sample_rate);
AUDIO_DSP_API adsp_status adsp_limiter_set_ceiling_db(adsp_limiter* handle, float ceiling_db);
AUDIO_DSP_API size_t adsp_limiter_latency_frames(const adsp_limiter* handle);
AUDIO_DSP_API adsp_status adsp_limiter_process_stereo(adsp_limiter* handle,
                                                      float* interleaved_stereo,
                                                      size_t num_frames);
AUDIO_DSP_API void adsp_limiter_reset(adsp_limiter* handle);

/* ITU-R BS.1770-5 / EBU R128 Loudness Meter */
AUDIO_DSP_API adsp_loudness* adsp_loudness_create(void);
AUDIO_DSP_API void adsp_loudness_destroy(adsp_loudness* handle);
AUDIO_DSP_API adsp_status adsp_loudness_configure(adsp_loudness* handle,
                                                  double sample_rate,
                                                  size_t num_channels);
AUDIO_DSP_API adsp_status adsp_loudness_process_interleaved(adsp_loudness* handle,
                                                            const float* interleaved,
                                                            size_t num_frames);
AUDIO_DSP_API adsp_status adsp_loudness_get_snapshot(const adsp_loudness* handle,
                                                     adsp_loudness_snapshot* out_snapshot);
AUDIO_DSP_API void adsp_loudness_reset(adsp_loudness* handle);

/* Sample-Rate Converter */
AUDIO_DSP_API adsp_resampler* adsp_resampler_create(void);
AUDIO_DSP_API void adsp_resampler_destroy(adsp_resampler* handle);
AUDIO_DSP_API adsp_status adsp_resampler_configure(adsp_resampler* handle,
                                                   double input_rate,
                                                   double output_rate,
                                                   size_t num_channels,
                                                   adsp_resampler_quality quality);
AUDIO_DSP_API size_t adsp_resampler_max_output_frames(const adsp_resampler* handle,
                                                      size_t input_frames);
AUDIO_DSP_API size_t adsp_resampler_process_interleaved(adsp_resampler* handle,
                                                        const float* input,
                                                        size_t input_frames,
                                                        float* output,
                                                        size_t max_output_frames);
AUDIO_DSP_API void adsp_resampler_reset(adsp_resampler* handle);

/* Time Stretcher */
AUDIO_DSP_API adsp_stretcher* adsp_stretcher_create(void);
AUDIO_DSP_API void adsp_stretcher_destroy(adsp_stretcher* handle);
AUDIO_DSP_API adsp_status adsp_stretcher_configure(adsp_stretcher* handle,
                                                   int sample_rate_hz,
                                                   int channels,
                                                   adsp_stretch_mode mode);
AUDIO_DSP_API adsp_status adsp_stretcher_set_speed(adsp_stretcher* handle, double speed);
AUDIO_DSP_API adsp_status adsp_stretcher_push_interleaved(adsp_stretcher* handle,
                                                          const float* samples,
                                                          size_t num_frames);
AUDIO_DSP_API size_t adsp_stretcher_available_frames(const adsp_stretcher* handle);
AUDIO_DSP_API size_t adsp_stretcher_pop_interleaved(adsp_stretcher* handle,
                                                    float* out_samples,
                                                    size_t max_frames);
AUDIO_DSP_API adsp_status adsp_stretcher_flush(adsp_stretcher* handle);
AUDIO_DSP_API void adsp_stretcher_reset(adsp_stretcher* handle);

/* Studio Compressor (Downward/Upward, Lookahead, External Sidechain) */
AUDIO_DSP_API adsp_compressor* adsp_compressor_create(void);
AUDIO_DSP_API void adsp_compressor_destroy(adsp_compressor* handle);
AUDIO_DSP_API adsp_status adsp_compressor_prepare(adsp_compressor* handle, double sample_rate);
AUDIO_DSP_API adsp_status adsp_compressor_set_params(adsp_compressor* handle,
                                                     const adsp_compressor_params* params);
AUDIO_DSP_API size_t adsp_compressor_latency_frames(const adsp_compressor* handle);
AUDIO_DSP_API float adsp_compressor_gain_reduction_db(const adsp_compressor* handle);
AUDIO_DSP_API adsp_status adsp_compressor_process_stereo(adsp_compressor* handle,
                                                         float* interleaved_stereo,
                                                         size_t num_frames);
AUDIO_DSP_API adsp_status adsp_compressor_process_stereo_sidechain(adsp_compressor* handle,
                                                                   float* interleaved_stereo,
                                                                   const float* interleaved_sidechain,
                                                                   size_t num_frames);
AUDIO_DSP_API void adsp_compressor_reset(adsp_compressor* handle);

/* Transient Shaper */
AUDIO_DSP_API adsp_transient_shaper* adsp_transient_shaper_create(void);
AUDIO_DSP_API void adsp_transient_shaper_destroy(adsp_transient_shaper* handle);
AUDIO_DSP_API adsp_status adsp_transient_shaper_configure(adsp_transient_shaper* handle,
                                                          double sample_rate,
                                                          double attack_db,
                                                          double sustain_db);
AUDIO_DSP_API adsp_status adsp_transient_shaper_process_stereo(adsp_transient_shaper* handle,
                                                               float* interleaved_stereo,
                                                               size_t num_frames);
AUDIO_DSP_API void adsp_transient_shaper_reset(adsp_transient_shaper* handle);

/* Antialiased Waveshaper / Saturator (ADAA1/ADAA2 + Oversampling) */
AUDIO_DSP_API adsp_waveshaper* adsp_waveshaper_create(void);
AUDIO_DSP_API void adsp_waveshaper_destroy(adsp_waveshaper* handle);
AUDIO_DSP_API adsp_status adsp_waveshaper_configure(adsp_waveshaper* handle,
                                                    double sample_rate,
                                                    size_t num_channels,
                                                    adsp_nonlinear_curve curve,
                                                    adsp_antialias_mode aa_mode,
                                                    size_t oversampling_factor,
                                                    double drive_db,
                                                    double wet_mix,
                                                    int dc_block);
AUDIO_DSP_API adsp_status adsp_waveshaper_process_interleaved(adsp_waveshaper* handle,
                                                              float* interleaved,
                                                              size_t num_frames);
AUDIO_DSP_API void adsp_waveshaper_reset(adsp_waveshaper* handle);

/* Zero-Latency Partitioned Convolver (Uniform & Non-Uniform Gardner) */
AUDIO_DSP_API adsp_convolver* adsp_convolver_create(void);
AUDIO_DSP_API void adsp_convolver_destroy(adsp_convolver* handle);
AUDIO_DSP_API adsp_status adsp_convolver_load_ir(adsp_convolver* handle,
                                                 const float* ir,
                                                 size_t ir_length,
                                                 size_t num_channels,
                                                 size_t partition_size,
                                                 adsp_convolution_mode mode);
AUDIO_DSP_API adsp_status adsp_convolver_process_stereo(adsp_convolver* handle,
                                                        float* interleaved_stereo,
                                                        size_t num_frames);
AUDIO_DSP_API void adsp_convolver_reset(adsp_convolver* handle);

/* Pitch Shifter (with optional Formant Preservation) */
AUDIO_DSP_API adsp_pitch_shifter* adsp_pitch_shifter_create(void);
AUDIO_DSP_API void adsp_pitch_shifter_destroy(adsp_pitch_shifter* handle);
AUDIO_DSP_API adsp_status adsp_pitch_shifter_configure(adsp_pitch_shifter* handle,
                                                       int sample_rate_hz,
                                                       int channels,
                                                       int preserve_formants);
AUDIO_DSP_API adsp_status adsp_pitch_shifter_set_semitones(adsp_pitch_shifter* handle, double semitones);
AUDIO_DSP_API adsp_status adsp_pitch_shifter_push_interleaved(adsp_pitch_shifter* handle,
                                                              const float* samples,
                                                              size_t num_frames);
AUDIO_DSP_API size_t adsp_pitch_shifter_available_frames(const adsp_pitch_shifter* handle);
AUDIO_DSP_API size_t adsp_pitch_shifter_pop_interleaved(adsp_pitch_shifter* handle,
                                                        float* out_samples,
                                                        size_t max_frames);
AUDIO_DSP_API adsp_status adsp_pitch_shifter_flush(adsp_pitch_shifter* handle);
AUDIO_DSP_API void adsp_pitch_shifter_reset(adsp_pitch_shifter* handle);

/* Mastering Dither & Psychoacoustic Noise Shaping */
AUDIO_DSP_API adsp_dither* adsp_dither_create(void);
AUDIO_DSP_API void adsp_dither_destroy(adsp_dither* handle);
AUDIO_DSP_API adsp_status adsp_dither_configure(adsp_dither* handle,
                                                int target_bits,
                                                adsp_dither_mode dither,
                                                adsp_noise_shaping_mode shaping,
                                                double sample_rate,
                                                size_t num_channels);
AUDIO_DSP_API adsp_status adsp_dither_process_interleaved(adsp_dither* handle,
                                                          const float* input,
                                                          float* output,
                                                          size_t num_channels,
                                                          size_t num_frames);
AUDIO_DSP_API void adsp_dither_reset(adsp_dither* handle);

/* 16-Channel Hadamard FDN Algorithmic Reverb */
AUDIO_DSP_API adsp_reverb* adsp_reverb_create(void);
AUDIO_DSP_API void adsp_reverb_destroy(adsp_reverb* handle);
AUDIO_DSP_API adsp_status adsp_reverb_configure(adsp_reverb* handle, const adsp_reverb_params* params);
AUDIO_DSP_API adsp_status adsp_reverb_process_stereo(adsp_reverb* handle,
                                                     float* interleaved_stereo,
                                                     size_t num_frames);
AUDIO_DSP_API void adsp_reverb_reset(adsp_reverb* handle);

/* Binaural / HRTF Spatial Renderer */
AUDIO_DSP_API adsp_binaural* adsp_binaural_create(void);
AUDIO_DSP_API void adsp_binaural_destroy(adsp_binaural* handle);
AUDIO_DSP_API adsp_status adsp_binaural_configure_default(adsp_binaural* handle,
                                                          double sample_rate,
                                                          size_t hrir_length);
AUDIO_DSP_API adsp_status adsp_binaural_set_direction(adsp_binaural* handle,
                                                      double azimuth_rad,
                                                      double elevation_rad);
AUDIO_DSP_API adsp_status adsp_binaural_process_mono_to_stereo(adsp_binaural* handle,
                                                               const float* mono_in,
                                                               float* left_out,
                                                               float* right_out,
                                                               size_t num_frames);
AUDIO_DSP_API void adsp_binaural_reset(adsp_binaural* handle);

/* Multi-Channel Peak / RMS / Crest Level Meter */
AUDIO_DSP_API adsp_level_meter* adsp_level_meter_create(void);
AUDIO_DSP_API void adsp_level_meter_destroy(adsp_level_meter* handle);
AUDIO_DSP_API adsp_status adsp_level_meter_configure(adsp_level_meter* handle,
                                                     double sample_rate,
                                                     size_t num_channels,
                                                     double rms_window_ms,
                                                     double peak_release_ms);
AUDIO_DSP_API adsp_status adsp_level_meter_process_interleaved(adsp_level_meter* handle,
                                                               const float* interleaved,
                                                               size_t num_frames);
AUDIO_DSP_API adsp_status adsp_level_meter_get_channel(const adsp_level_meter* handle,
                                                       size_t channel,
                                                       adsp_channel_level* out_level);
AUDIO_DSP_API void adsp_level_meter_reset(adsp_level_meter* handle);

/* Ambisonics (ACN/SN3D Basis + Ivanic-Ruedenberg 3D Sound-Field Rotator) */
AUDIO_DSP_API adsp_status adsp_ambi_evaluate_basis(size_t order,
                                                   double azimuth_rad,
                                                   double elevation_rad,
                                                   int use_n3d,
                                                   float* out_weights);
AUDIO_DSP_API adsp_ambi_rotator* adsp_ambi_rotator_create(void);
AUDIO_DSP_API void adsp_ambi_rotator_destroy(adsp_ambi_rotator* handle);
AUDIO_DSP_API adsp_status adsp_ambi_rotator_configure(adsp_ambi_rotator* handle, size_t order, int use_n3d);
AUDIO_DSP_API adsp_status adsp_ambi_rotator_set_ypr(adsp_ambi_rotator* handle,
                                                    double yaw_rad,
                                                    double pitch_rad,
                                                    double roll_rad);
AUDIO_DSP_API adsp_status adsp_ambi_rotator_process_planar(adsp_ambi_rotator* handle,
                                                           float* const* channel_ptrs,
                                                           size_t num_channels,
                                                           size_t num_frames);

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_DSP_C_API_H */
