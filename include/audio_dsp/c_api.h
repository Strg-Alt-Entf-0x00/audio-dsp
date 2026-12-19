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

typedef struct adsp_biquad adsp_biquad;
typedef struct adsp_equalizer adsp_equalizer;
typedef struct adsp_limiter adsp_limiter;
typedef struct adsp_loudness adsp_loudness;
typedef struct adsp_resampler adsp_resampler;
typedef struct adsp_stretcher adsp_stretcher;

typedef struct adsp_loudness_snapshot {
    double momentary_lufs;
    double short_term_lufs;
    double integrated_lufs;
    double loudness_range_lu;
    double true_peak_dbtp;
    double sample_peak_dbfs;
    double stereo_correlation;
} adsp_loudness_snapshot;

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

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_DSP_C_API_H */
