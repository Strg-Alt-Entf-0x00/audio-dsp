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

    /* Studio Compressor C ABI test */
    adsp_compressor* comp = adsp_compressor_create();
    C_EXPECT(comp != NULL);
    C_EXPECT(adsp_compressor_prepare(comp, 48000.0) == ADSP_OK);
    adsp_compressor_params cparams = {
        -18.0, 4.0, 6.0, 2.0, 50.0, 0.0, 1.0, 0.0, 5.0, 0, 0, 0, 0, 12.0
    };
    C_EXPECT(adsp_compressor_set_params(comp, &cparams) == ADSP_OK);
    C_EXPECT(adsp_compressor_latency_frames(comp) == 240);
    C_EXPECT(adsp_compressor_process_stereo(comp, stereo, 2048) == ADSP_OK);
    C_EXPECT(adsp_compressor_gain_reduction_db(comp) < -1.0f);
    adsp_compressor_destroy(comp);

    /* Transient Shaper C ABI test */
    adsp_transient_shaper* tsh = adsp_transient_shaper_create();
    C_EXPECT(tsh != NULL);
    C_EXPECT(adsp_transient_shaper_configure(tsh, 48000.0, 6.0, -3.0) == ADSP_OK);
    C_EXPECT(adsp_transient_shaper_process_stereo(tsh, stereo, 1024) == ADSP_OK);
    adsp_transient_shaper_destroy(tsh);

    /* Antialiased Waveshaper C ABI test */
    adsp_waveshaper* ws = adsp_waveshaper_create();
    C_EXPECT(ws != NULL);
    C_EXPECT(adsp_waveshaper_configure(ws, 48000.0, 2, ADSP_CURVE_TANH, ADSP_AA_ADAA2, 2, 12.0, 1.0, 1) == ADSP_OK);
    C_EXPECT(adsp_waveshaper_process_interleaved(ws, stereo, 1024) == ADSP_OK);
    adsp_waveshaper_destroy(ws);

    /* Non-Uniform Gardner Convolver C ABI test */
    adsp_convolver* conv = adsp_convolver_create();
    C_EXPECT(conv != NULL);
    float ir_buf[2048];
    memset(ir_buf, 0, sizeof(ir_buf));
    ir_buf[0] = 0.8f;
    ir_buf[1000] = 0.2f;
    C_EXPECT(adsp_convolver_load_ir(conv, ir_buf, 2048, 2, 128, ADSP_CONV_NON_UNIFORM) == ADSP_OK);
    C_EXPECT(adsp_convolver_process_stereo(conv, stereo, 1024) == ADSP_OK);
    adsp_convolver_destroy(conv);

    /* Pitch Shifter C ABI test */
    adsp_pitch_shifter* ps = adsp_pitch_shifter_create();
    C_EXPECT(ps != NULL);
    C_EXPECT(adsp_pitch_shifter_configure(ps, 48000, 2, 0) == ADSP_OK);
    C_EXPECT(adsp_pitch_shifter_set_semitones(ps, 4.0) == ADSP_OK);
    C_EXPECT(adsp_pitch_shifter_push_interleaved(ps, stereo, 4096) == ADSP_OK);
    C_EXPECT(adsp_pitch_shifter_flush(ps) == ADSP_OK);
    C_EXPECT(adsp_pitch_shifter_available_frames(ps) > 3000);
    adsp_pitch_shifter_destroy(ps);

    /* Dither C ABI test */
    adsp_dither* dith = adsp_dither_create();
    C_EXPECT(dith != NULL);
    C_EXPECT(adsp_dither_configure(dith, 16, ADSP_DITHER_HIGHPASS_TPDF, ADSP_SHAPING_F_WEIGHTED, 48000.0, 2) == ADSP_OK);
    C_EXPECT(adsp_dither_process_interleaved(dith, stereo, stereo, 2, 1024) == ADSP_OK);
    adsp_dither_destroy(dith);

    /* 16-ch FDN Reverb C ABI test */
    adsp_reverb* rev = adsp_reverb_create();
    C_EXPECT(rev != NULL);
    adsp_reverb_params rparams = {48000.0, 1.8, 0.9, 4000.0, 1.0, 10.0, 0.7, 0.3, 0.4, 0.8, 0.5, 1.0};
    C_EXPECT(adsp_reverb_configure(rev, &rparams) == ADSP_OK);
    C_EXPECT(adsp_reverb_process_stereo(rev, stereo, 2048) == ADSP_OK);
    adsp_reverb_destroy(rev);

    /* Binaural HRTF Renderer C ABI test */
    adsp_binaural* bin = adsp_binaural_create();
    C_EXPECT(bin != NULL);
    C_EXPECT(adsp_binaural_configure_default(bin, 48000.0, 128) == ADSP_OK);
    C_EXPECT(adsp_binaural_set_direction(bin, 1.5707963, 0.0) == ADSP_OK);
    float b_out_l[256], b_out_r[256];
    C_EXPECT(adsp_binaural_process_mono_to_stereo(bin, in_buf, b_out_l, b_out_r, 256) == ADSP_OK);
    C_EXPECT(isfinite(b_out_l[200]) && isfinite(b_out_r[200]));
    adsp_binaural_destroy(bin);

    /* Multi-Channel Level Meter C ABI test */
    adsp_level_meter* lm = adsp_level_meter_create();
    C_EXPECT(lm != NULL);
    C_EXPECT(adsp_level_meter_configure(lm, 48000.0, 2, 300.0, 300.0) == ADSP_OK);
    C_EXPECT(adsp_level_meter_process_interleaved(lm, stereo, 2048) == ADSP_OK);
    adsp_channel_level ch_lvl;
    C_EXPECT(adsp_level_meter_get_channel(lm, 0, &ch_lvl) == ADSP_OK);
    C_EXPECT(isfinite(ch_lvl.rms_dbfs) && isfinite(ch_lvl.peak_dbfs));
    adsp_level_meter_destroy(lm);

    /* Ambisonics C ABI test */
    float ambi_w[4];
    C_EXPECT(adsp_ambi_evaluate_basis(1, 0.0, 0.0, 0, ambi_w) == ADSP_OK);
    C_EXPECT(fabsf(ambi_w[0] - 1.0f) < 1e-5f);
    adsp_ambi_rotator* arot = adsp_ambi_rotator_create();
    C_EXPECT(arot != NULL);
    C_EXPECT(adsp_ambi_rotator_configure(arot, 1, 0) == ADSP_OK);
    C_EXPECT(adsp_ambi_rotator_set_ypr(arot, 0.5, 0.1, -0.2) == ADSP_OK);
    float a0[16] = {1.0f}, a1[16] = {0.0f}, a2[16] = {0.0f}, a3[16] = {1.0f};
    float* a_ptrs[4] = {a0, a1, a2, a3};
    C_EXPECT(adsp_ambi_rotator_process_planar(arot, a_ptrs, 4, 16) == ADSP_OK);
    C_EXPECT(isfinite(a3[0]));
    adsp_ambi_rotator_destroy(arot);

    /* Null-pointer error safety checks */
    C_EXPECT(adsp_biquad_configure(NULL, ADSP_BIQUAD_LOWPASS, 48000.0, 1000.0, 0.7, 0.0, 0) == ADSP_ERR_INVALID_ARG);
    C_EXPECT(adsp_loudness_get_snapshot(loud, NULL) == ADSP_ERR_INVALID_ARG);
    C_EXPECT(adsp_compressor_set_params(NULL, &cparams) == ADSP_ERR_INVALID_ARG);

    free(stereo);
    adsp_loudness_destroy(loud);
    adsp_limiter_destroy(lim);
    adsp_equalizer_destroy(eq);

    printf("[PASS] C11 ABI Test Suite (SIMD: %s)\n", adsp_simd_level_name(lvl));
    return 0;
}
