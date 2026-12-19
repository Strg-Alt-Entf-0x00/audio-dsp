#include <audio_dsp/c_api.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define C_EXPECT(cond)                                                          \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            return 1;                                                           \
        }                                                                       \
    } while (0)

int main(void) {
    C_EXPECT(adsp_version_string() != NULL);
    C_EXPECT(strcmp(adsp_version_string(), "0.2.0") == 0);

    adsp_simd_level lvl = adsp_active_simd_level();
    C_EXPECT(adsp_simd_level_name(lvl) != NULL);

    /* Biquad C ABI test */
    adsp_biquad* bq = adsp_biquad_create();
    C_EXPECT(bq != NULL);
    C_EXPECT(adsp_biquad_configure(bq, ADSP_BIQUAD_PEAKING, 48000.0, 1000.0, 1.41, 6.0, 1) == ADSP_OK);
    float in_buf[256];
    float out_buf[256];
    for (size_t i = 0; i < 256; ++i) {
        in_buf[i] = sinf(2.0f * 3.14159265f * 1000.0f * (float)i / 48000.0f) * 0.25f;
    }
    C_EXPECT(adsp_biquad_process_block(bq, in_buf, out_buf, 256) == ADSP_OK);
    float peak = 0.0f;
    for (size_t i = 128; i < 256; ++i) {
        C_EXPECT(isfinite(out_buf[i]));
        float a = fabsf(out_buf[i]);
        if (a > peak) peak = a;
    }
    /* +6 dB boost on 0.25 amplitude sine should approach ~0.50 */
    C_EXPECT(peak > 0.45f && peak < 0.55f);
    adsp_biquad_destroy(bq);

    /* Equalizer + Limiter + Loudness C ABI test */
    adsp_equalizer* eq = adsp_equalizer_create();
    adsp_limiter* lim = adsp_limiter_create();
    adsp_loudness* loud = adsp_loudness_create();
    C_EXPECT(eq != NULL && lim != NULL && loud != NULL);

    C_EXPECT(adsp_equalizer_set_sample_rate(eq, 48000.0) == ADSP_OK);
    C_EXPECT(adsp_equalizer_set_band_gain(eq, 5, 3.0f) == ADSP_OK);
    C_EXPECT(adsp_equalizer_set_enabled(eq, 1) == ADSP_OK);
    C_EXPECT(adsp_limiter_prepare(lim, 48000.0) == ADSP_OK);
    C_EXPECT(adsp_limiter_set_ceiling_db(lim, -1.0f) == ADSP_OK);
    C_EXPECT(adsp_limiter_latency_frames(lim) > 0);
    C_EXPECT(adsp_loudness_configure(loud, 48000.0, 2) == ADSP_OK);

    const size_t nframes = 48000;
    float* stereo = (float*)malloc(nframes * 2 * sizeof(float));
    C_EXPECT(stereo != NULL);
    for (size_t i = 0; i < nframes; ++i) {
        float s = sinf(2.0f * 3.14159265f * 1000.0f * (float)i / 48000.0f) * 1.5f;
        stereo[2 * i] = s;
        stereo[2 * i + 1] = s;
    }

    C_EXPECT(adsp_equalizer_process_stereo(eq, stereo, nframes) == ADSP_OK);
    C_EXPECT(adsp_limiter_process_stereo(lim, stereo, nframes) == ADSP_OK);
    C_EXPECT(adsp_loudness_process_interleaved(loud, stereo, nframes) == ADSP_OK);

    adsp_loudness_snapshot snap;
    C_EXPECT(adsp_loudness_get_snapshot(loud, &snap) == ADSP_OK);
    C_EXPECT(isfinite(snap.integrated_lufs));
    C_EXPECT(snap.true_peak_dbtp <= -0.85); /* Limited to -1.0 dBTP */
    C_EXPECT(snap.stereo_correlation > 0.99);

    /* Resampler C ABI test */
    adsp_resampler* src = adsp_resampler_create();
    C_EXPECT(src != NULL);
    C_EXPECT(adsp_resampler_configure(src, 44100.0, 48000.0, 2, ADSP_RESAMPLER_HIGH) == ADSP_OK);
    size_t max_out = adsp_resampler_max_output_frames(src, 2048);
    float* resampled = (float*)malloc(max_out * 2 * sizeof(float));
    C_EXPECT(resampled != NULL);
    size_t out_n = adsp_resampler_process_interleaved(src, stereo, 2048, resampled, max_out);
    C_EXPECT(out_n > 2000 && out_n <= max_out);
    free(resampled);
    adsp_resampler_destroy(src);

    /* Stretcher C ABI test */
    adsp_stretcher* ts = adsp_stretcher_create();
    C_EXPECT(ts != NULL);
    C_EXPECT(adsp_stretcher_configure(ts, 48000, 2, ADSP_STRETCH_PHASE_VOCODER_HPSS) == ADSP_OK);
    C_EXPECT(adsp_stretcher_set_speed(ts, 1.25) == ADSP_OK);
    C_EXPECT(adsp_stretcher_push_interleaved(ts, stereo, 8192) == ADSP_OK);
    C_EXPECT(adsp_stretcher_flush(ts) == ADSP_OK);
    size_t avail = adsp_stretcher_available_frames(ts);
    C_EXPECT(avail > 6000 && avail < 7000);
    adsp_stretcher_destroy(ts);

    /* Null-pointer error safety checks */
    C_EXPECT(adsp_biquad_configure(NULL, ADSP_BIQUAD_LOWPASS, 48000.0, 1000.0, 0.7, 0.0, 0) == ADSP_ERR_INVALID_ARG);
    C_EXPECT(adsp_loudness_get_snapshot(loud, NULL) == ADSP_ERR_INVALID_ARG);

    free(stereo);
    adsp_loudness_destroy(loud);
    adsp_limiter_destroy(lim);
    adsp_equalizer_destroy(eq);

    printf("[PASS] C11 ABI Test Suite (SIMD: %s)\n", adsp_simd_level_name(lvl));
    return 0;
}
