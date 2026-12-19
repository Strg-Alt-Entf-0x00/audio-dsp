#include "test_runner.h"

#include <audio_dsp/audio_dsp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <thread>
#include <vector>

using namespace audio_dsp;

namespace {

constexpr double kPi = std::numbers::pi_v<double>;
constexpr double kTwoPi = 2.0 * kPi;

double rmsOf(const float* data, size_t n) {
    if (!data || n == 0) return 0.0;
    double sumSq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(data[i]);
        sumSq += v * v;
    }
    return std::sqrt(sumSq / static_cast<double>(n));
}

void testAudioBufferSpscAndLayoutConversion() {
    // ChannelLayout counts
    CHECK(channelCountForLayout(ChannelLayout::Mono) == 1);
    CHECK(channelCountForLayout(ChannelLayout::Stereo) == 2);
    CHECK(channelCountForLayout(ChannelLayout::Surround51) == 6);
    CHECK(channelCountForLayout(ChannelLayout::Surround71) == 8);
    CHECK(channelCountForLayout(ChannelLayout::Atmos714) == 12);
    CHECK(channelCountForLayout(ChannelLayout::AmbisonicHoa3) == 16);
    CHECK(channelCountForLayout(ChannelLayout::AmbisonicHoa5) == 36);

    // Owning planar AudioBuffer + SIMD interleave/deinterleave roundtrip (6 channels)
    AudioBuffer<float> buf;
    buf.resize(ChannelLayout::Surround51, 257);
    CHECK(buf.channelCount() == 6 && buf.frameCount() == 257);

    std::vector<float> interleaved(6 * 257);
    for (size_t f = 0; f < 257; ++f) {
        for (size_t c = 0; c < 6; ++c) {
            interleaved[f * 6 + c] = static_cast<float>(c + 1) * 0.1f + static_cast<float>(f) * 1e-4f;
        }
    }
    buf.copyFromInterleaved(interleaved.data(), 6, 257);
    std::vector<float> roundtrip(6 * 257, 0.0f);
    buf.copyToInterleaved(roundtrip.data(), 6, 257);
    double maxDiff = 0.0;
    for (size_t i = 0; i < interleaved.size(); ++i) {
        maxDiff = std::max(maxDiff, std::abs(static_cast<double>(interleaved[i] - roundtrip[i])));
    }
    CHECK_NEAR(maxDiff, 0.0, 1e-6);

    // Wait-free SpscRingBuffer single-threaded + multi-threaded integrity
    SpscRingBuffer<float> rb;
    CHECK(rb.configure(1024));
    std::vector<float> src(300), dst(300, 0.0f);
    for (size_t i = 0; i < 300; ++i) src[i] = static_cast<float>(i) * 0.5f;
    CHECK(rb.push(src.data(), 300) == 300);
    CHECK(rb.availableToRead() == 300);
    CHECK(rb.pop(dst.data(), 300) == 300);
    for (size_t i = 0; i < 300; ++i) CHECK_NEAR(dst[i], src[i], 1e-6);

    // Multi-threaded producer/consumer stream check (also verified by TSan)
    rb.reset();
    constexpr size_t kTotal = 50000;
    std::vector<float> received;
    received.reserve(kTotal);

    std::thread prod([&] {
        size_t sent = 0;
        std::array<float, 64> chunk{};
        while (sent < kTotal) {
            const size_t n = std::min<size_t>(chunk.size(), kTotal - sent);
            for (size_t i = 0; i < n; ++i) chunk[i] = static_cast<float>(sent + i);
            sent += rb.push(chunk.data(), n);
        }
    });
    std::thread cons([&] {
        std::array<float, 47> chunk{};
        while (received.size() < kTotal) {
            const size_t got = rb.pop(chunk.data(), chunk.size());
            for (size_t i = 0; i < got; ++i) received.push_back(chunk[i]);
        }
    });
    prod.join();
    cons.join();

    CHECK(received.size() == kTotal);
    bool exactOrder = true;
    for (size_t i = 0; i < kTotal; ++i) {
        if (std::abs(received[i] - static_cast<float>(i)) > 1e-4f) {
            exactOrder = false;
            break;
        }
    }
    CHECK(exactOrder);
}

void testDelayLines() {
    // Sub-sample fractional delay phase accuracy for Lagrange3 & Hermite3 & Thiran1 unity gain
    constexpr double fs = 48000.0;
    constexpr double f0 = 1000.0;
    constexpr double targetDelay = 13.35;
    constexpr size_t N = 2048;

    std::vector<float> sine(N);
    for (size_t i = 0; i < N; ++i) {
        sine[i] = static_cast<float>(std::sin(kTwoPi * f0 * static_cast<double>(i) / fs));
    }

    for (DelayInterpolation mode : {DelayInterpolation::Hermite3, DelayInterpolation::Lagrange3, DelayInterpolation::AllpassThiran1}) {
        FractionalDelayLine dl;
        CHECK(dl.prepare(256, mode));
        std::vector<float> out(N);
        dl.processBlock(sine.data(), out.data(), N, targetDelay);

        double maxErr = 0.0;
        double sumSqOut = 0.0;
        double sumSqIn = 0.0;
        for (size_t i = 256; i < N; ++i) {
            const double expected = std::sin(kTwoPi * f0 * (static_cast<double>(i) - targetDelay) / fs);
            maxErr = std::max(maxErr, std::abs(static_cast<double>(out[i]) - expected));
            sumSqOut += static_cast<double>(out[i]) * static_cast<double>(out[i]);
            sumSqIn += static_cast<double>(sine[i]) * static_cast<double>(sine[i]);
        }
        const double gainDb = 10.0 * std::log10(sumSqOut / sumSqIn);
        CHECK_NEAR(gainDb, 0.0, 0.05);
        CHECK(maxErr < 0.01);
    }

    // MultitapDelay: impulse at t=0 produces stereo taps at expected sample offsets
    MultitapDelay mt;
    CHECK(mt.prepare(48000.0, 500.0));
    mt.setDryWetMix(1.0f);
    mt.setFeedback(0.0f);
    mt.setDampingHz(20000.0);
    mt.setTap(0, DelayTap{10.0, 1.0f, -1.0f, true}); // 480 samples, full left
    mt.setTap(1, DelayTap{20.0, 0.8f, +1.0f, true}); // 960 samples, full right

    std::vector<float> l(2048, 0.0f), r(2048, 0.0f);
    l[0] = 1.0f;
    r[0] = 1.0f;
    mt.processStereo(l.data(), r.data(), l.size());
    CHECK(std::abs(l[480]) > 0.9f && std::abs(r[480]) < 0.05f);
    CHECK(std::abs(r[960]) > 0.7f && std::abs(l[960]) < 0.05f);
}

void testSimdFftParity() {
    const size_t sizes[] = {32, 128, 512, 2048, 8192};
    for (size_t n : sizes) {
        std::vector<float> input(n);
        for (size_t i = 0; i < n; ++i) {
            input[i] = 0.6f * std::sin(static_cast<float>(kTwoPi * 7.0 * i / n))
                     + 0.3f * std::cos(static_cast<float>(kTwoPi * 23.0 * i / n))
                     + 0.1f * std::sin(static_cast<float>(kTwoPi * 113.0 * i / n));
        }

        FftFloat fft;
        CHECK(fft.configure(n));
        FftFloat::Workspace ws;
        ws.prepare(n);

        const size_t bins = fft.numBins();
        std::vector<float> reScalar(bins), imScalar(bins), backScalar(n);
        std::vector<float> reSimd(bins), imSimd(bins), backSimd(n);

        simd::setForcedSimdLevel(simd::SimdLevel::Scalar);
        fft.forwardReal(input.data(), reScalar.data(), imScalar.data(), ws);
        fft.inverseReal(reScalar.data(), imScalar.data(), backScalar.data(), ws);

        simd::resetForcedSimdLevel();
        fft.forwardReal(input.data(), reSimd.data(), imSimd.data(), ws);
        fft.inverseReal(reSimd.data(), imSimd.data(), backSimd.data(), ws);

        double maxSpecDiff = 0.0;
        for (size_t k = 0; k < bins; ++k) {
            maxSpecDiff = std::max(maxSpecDiff, std::abs(static_cast<double>(reScalar[k] - reSimd[k])));
            maxSpecDiff = std::max(maxSpecDiff, std::abs(static_cast<double>(imScalar[k] - imSimd[k])));
        }
        double maxRoundtripDiff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            maxRoundtripDiff = std::max(maxRoundtripDiff, std::abs(static_cast<double>(backSimd[i] - input[i])));
        }
        CHECK(maxSpecDiff < 1e-3);
        CHECK(maxRoundtripDiff < 1e-4);
    }
}

void testScientificAnalysisSuite() {
    constexpr double fs = 48000.0;

    // 1. LevelMeter: 0 dBFS sine -> Peak = 0 dBFS, RMS = -3.0103 dBFS, Crest = +3.0103 dB
    LevelMeter lm;
    CHECK(lm.configure(fs, 6, 300.0, 500.0));
    AudioBuffer<float> multi;
    multi.resize(ChannelLayout::Surround51, 48000);
    for (size_t i = 0; i < 48000; ++i) {
        const float s = static_cast<float>(std::sin(kTwoPi * 1000.0 * static_cast<double>(i) / fs));
        multi.channelData(0)[i] = s;
        multi.channelData(1)[i] = 0.5f * s; // -6.02 dB
    }
    lm.processPlanar(multi.constPlanarView());
    const auto m0 = lm.channelMetrics(0);
    const auto m1 = lm.channelMetrics(1);
    CHECK_NEAR(m0.peakDbfs, 0.0, 0.15);
    CHECK_NEAR(m0.rmsDbfs, -3.0103, 0.2);
    CHECK_NEAR(m0.crestFactorDb, 3.0103, 0.25);
    CHECK_NEAR(m1.rmsDbfs, -9.0309, 0.2);

    // 2. HilbertTransform: 90 deg quadrature, flat analytic envelope, SSB +500 Hz shift
    HilbertTransform hilb;
    constexpr size_t N = 4096;
    std::vector<float> sine1k(N);
    std::vector<float> re(N), im(N), env(N), shifted(N);
    for (size_t i = 0; i < N; ++i) {
        sine1k[i] = static_cast<float>(std::sin(kTwoPi * 1000.0 * static_cast<double>(i) / fs));
        hilb.processSample(sine1k[i], re[i], im[i]);
    }
    // Check dot product (orthogonality) & envelope flatness after startup transient
    double dot = 0.0, normRe = 0.0, normIm = 0.0, maxEnvErr = 0.0;
    for (size_t i = 512; i < N; ++i) {
        dot += static_cast<double>(re[i]) * static_cast<double>(im[i]);
        normRe += static_cast<double>(re[i]) * static_cast<double>(re[i]);
        normIm += static_cast<double>(im[i]) * static_cast<double>(im[i]);
        const double e = std::hypot(static_cast<double>(re[i]), static_cast<double>(im[i]));
        maxEnvErr = std::max(maxEnvErr, std::abs(e - 1.0));
    }
    const double cosAngle = dot / std::sqrt(normRe * normIm);
    const double phaseErrDeg = std::abs(std::acos(std::clamp(cosAngle, -1.0, 1.0)) * 180.0 / kPi - 90.0);
    CHECK(phaseErrDeg < 1.0);
    CHECK(maxEnvErr < 0.02);

    hilb.reset();
    hilb.processFrequencyShift(sine1k.data(), shifted.data(), N, fs, 500.0);
    const auto shiftDist = DistortionAnalyzer::analyze(shifted.data() + 512, 2048, fs);
    CHECK_NEAR(shiftDist.fundamentalHz, 1500.0, 25.0);

    // 3. SpectralFeatureExtractor: pure 2 kHz tone vs white noise
    SpectralFeatureExtractor sfe;
    CHECK(sfe.configure(fs, 2048, 0.85));
    std::vector<float> tone2k(2048), noise(2048);
    uint64_t rng = 123456789ULL;
    for (size_t i = 0; i < 2048; ++i) {
        tone2k[i] = static_cast<float>(std::sin(kTwoPi * 2000.0 * static_cast<double>(i) / fs));
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const double u = static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        noise[i] = static_cast<float>(u);
    }
    const auto fTone = sfe.analyzeFrame(tone2k.data());
    const auto fNoise = sfe.analyzeFrame(noise.data());
    CHECK_NEAR(fTone.spectralCentroidHz, 2000.0, 80.0);
    CHECK(fTone.spectralFlatness < 0.05);
    CHECK(fNoise.spectralFlatness > 0.45);
    CHECK(fNoise.spectralCentroidHz > 8000.0);
    CHECK(fTone.spectralCrest > fNoise.spectralCrest * 3.0);

    // 4. DistortionAnalyzer: pure sine (< -85 dB THD) vs injected -20 dBc H2 + -30 dBc H3
    std::vector<float> pureSine(16384), distSine(16384);
    for (size_t i = 0; i < 16384; ++i) {
        const double t = static_cast<double>(i) / fs;
        pureSine[i] = static_cast<float>(0.8 * std::sin(kTwoPi * 997.0 * t));
        distSine[i] = static_cast<float>(
            0.8 * std::sin(kTwoPi * 997.0 * t)
            + 0.08 * std::sin(kTwoPi * 1994.0 * t)   // -20 dBc H2
            + 0.0252982 * std::sin(kTwoPi * 2991.0 * t)); // -30 dBc H3
    }
    const auto mPure = DistortionAnalyzer::analyze(pureSine.data(), pureSine.size(), fs, 997.0);
    const auto mDist = DistortionAnalyzer::analyze(distSine.data(), distSine.size(), fs, 997.0);
    CHECK(mPure.thdDb < -85.0);
    CHECK(mPure.snrDb > 80.0);
    CHECK_NEAR(mDist.harmonicDbc[0], -20.0, 0.35);
    CHECK_NEAR(mDist.harmonicDbc[1], -30.0, 0.35);
    // Expected THD = sqrt(0.1^2 + 0.03162^2) = 10.488% (~ -19.59 dB)
    CHECK_NEAR(mDist.thdPercent, 10.488, 0.4);

    // 5. TransferFunctionAnalyzer: verify 1 kHz Butterworth LP magnitude & coherence
    BiquadFilter lp;
    lp.configure(BiquadType::LowPass, fs, 1000.0, 0.70710678, 0.0, true, FilterTopology::ZdfSvf);
    TransferFunctionAnalyzer tfa;
    CHECK(tfa.configure(fs, 1024));
    std::vector<float> xFrame(1024), yFrame(1024);
    for (int blk = 0; blk < 64; ++blk) {
        for (size_t i = 0; i < 1024; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const float v = static_cast<float>(
                static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (2.0 / 9007199254740992.0) - 1.0);
            xFrame[i] = v;
            yFrame[i] = lp.processSample(v);
        }
        if (blk >= 2) tfa.accumulateFrame(xFrame.data(), yFrame.data());
    }
    std::vector<float> magDb(tfa.numBins()), phaseRad(tfa.numBins()), coh(tfa.numBins());
    tfa.computeResults(magDb.data(), phaseRad.data(), coh.data());
    // Bin near 1000 Hz: bin = round(1000 * 1024 / 48000) = 21 (~984 Hz)
    const size_t bin1k = static_cast<size_t>(std::llround(1000.0 * 1024.0 / fs));
    const double fBin = tfa.binFrequencyHz(bin1k);
    const double ratio = std::tan(kPi * fBin / fs) / std::tan(kPi * 1000.0 / fs);
    const double exactMag1k = -10.0 * std::log10(1.0 + ratio * ratio * ratio * ratio);
    CHECK_NEAR(magDb[bin1k], exactMag1k, 0.4);
    CHECK(coh[bin1k] > 0.99);
}

void testAdaaWaveshaperAndDynamicsV2() {
    constexpr double fs = 48000.0;
    // Quantitative aliasing test: high-frequency 5100 Hz sine heavily driven (+18 dB) through HardClip
    // Compare total non-harmonic alias floor of Naive (1x, None) vs ADAA2 (1x) vs ADAA2 (4x OS)
    constexpr size_t N = 16384;
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) {
        src[i] = static_cast<float>(std::sin(kTwoPi * 5100.0 * static_cast<double>(i) / fs));
    }

    auto measureNonHarmonicAliasDb = [&](AntialiasMode aa, size_t os) {
        Waveshaper ws;
        WaveshaperConfig cfg{};
        cfg.sampleRateHz = fs;
        cfg.channels = 1;
        cfg.curve = NonlinearCurve::HardClip;
        cfg.antialias = aa;
        cfg.oversamplingFactor = os;
        cfg.driveDb = 18.0;
        cfg.dcBlock = false;
        CHECK(ws.configure(cfg));
        std::vector<float> buf = src;
        ws.processInterleaved(buf.data(), N);

        // Compute FFT over last 8192 samples (steady state)
        FftDouble fft;
        fft.configure(8192);
        FftDouble::Workspace fws;
        fws.prepare(8192);
        std::vector<double> wbuf(8192), re(4097), im(4097);
        for (size_t i = 0; i < 8192; ++i) {
            const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / 8191.0));
            wbuf[i] = static_cast<double>(buf[N - 8192 + i]) * w;
        }
        fft.forwardReal(wbuf.data(), re.data(), im.data(), fws);
        // True harmonics below Nyquist for 5100 Hz @ 48 kHz are 5100, 10200, 15300, 20400 Hz
        double fundPwr = 0.0;
        double aliasPwr = 0.0;
        for (size_t k = 5; k < 4096; ++k) {
            const double f = static_cast<double>(k) * fs / 8192.0;
            const double p = re[k] * re[k] + im[k] * im[k];
            bool nearHarmonic = false;
            for (int h = 1; h <= 4; ++h) {
                if (std::abs(f - 5100.0 * h) < 80.0) {
                    nearHarmonic = true;
                    if (h == 1) fundPwr += p;
                }
            }
            if (!nearHarmonic) aliasPwr += p;
        }
        return 10.0 * std::log10(std::max(aliasPwr, 1e-30) / std::max(fundPwr, 1e-30));
    };

    const double aliasNaive = measureNonHarmonicAliasDb(AntialiasMode::None, 1);
    const double aliasAdaa1 = measureNonHarmonicAliasDb(AntialiasMode::Adaa1, 1);
    const double aliasAdaa2 = measureNonHarmonicAliasDb(AntialiasMode::Adaa2, 1);
    const double aliasAdaa2Os4 = measureNonHarmonicAliasDb(AntialiasMode::Adaa2, 4);
    std::cout << "  [info] HardClip +18dB @ 5.1kHz alias floor (dBc): Naive=" << aliasNaive
              << ", ADAA1=" << aliasAdaa1 << ", ADAA2=" << aliasAdaa2
              << ", ADAA2+4xOS=" << aliasAdaa2Os4 << "\n";
    CHECK(aliasAdaa1 < aliasNaive - 6.0);
    CHECK(aliasAdaa2 < aliasAdaa1 - 5.0);
    CHECK(aliasAdaa2Os4 < aliasNaive - 55.0);

    // TubeAsymmetric DC blocker test
    Waveshaper tube;
    WaveshaperConfig tcfg{};
    tcfg.sampleRateHz = fs;
    tcfg.channels = 2;
    tcfg.curve = NonlinearCurve::TubeAsymmetric;
    tcfg.antialias = AntialiasMode::Adaa2;
    tcfg.oversamplingFactor = 2;
    tcfg.driveDb = 12.0;
    tcfg.dcBlock = true;
    CHECK(tube.configure(tcfg));
    std::vector<float> stereo(48000 * 2);
    for (size_t i = 0; i < 48000; ++i) {
        const float s = static_cast<float>(0.6 * std::sin(kTwoPi * 440.0 * static_cast<double>(i) / fs));
        stereo[2 * i] = stereo[2 * i + 1] = s;
    }
    tube.processInterleaved(stereo.data(), 48000);
    double dcMean = 0.0;
    for (size_t i = 24000; i < 48000; ++i) dcMean += stereo[2 * i];
    dcMean /= 24000.0;
    CHECK(std::abs(dcMean) < 1e-3);

    // Compressor v2: Lookahead, External Sidechain Ducking, Upward Compression, and 6-ch Planar
    Compressor comp;
    comp.setSampleRate(fs);
    CompressorParams cp{};
    cp.thresholdDb = -20.0;
    cp.ratio = 10.0;
    cp.kneeDb = 0.0;
    cp.attackMs = 1.0;
    cp.releaseMs = 50.0;
    cp.lookaheadMs = 5.0;
    comp.setParams(cp);
    CHECK(comp.latencyFrames() == 240);

    // Sidechain ducking: quiet target audio (-24 dBFS) ducked by loud sidechain (-3 dBFS)
    std::vector<float> audio(4096 * 2), sc(4096 * 2);
    for (size_t i = 0; i < 4096; ++i) {
        audio[2 * i] = audio[2 * i + 1] = 0.063f; // ~ -24 dBFS
        sc[2 * i] = sc[2 * i + 1] = 0.707f;       // ~ -3 dBFS
    }
    comp.processInterleavedStereoWithSidechain(audio.data(), sc.data(), 4096);
    CHECK(comp.gainReductionDb() < -10.0f);
    CHECK(std::abs(audio[4000 * 2]) < 0.02f);

    // Upward compression boosts quiet signal below threshold
    Compressor upComp;
    upComp.setSampleRate(fs);
    CompressorParams up{};
    up.thresholdDb = -18.0;
    up.ratio = 2.0;
    up.kneeDb = 0.0;
    up.attackMs = 2.0;
    up.releaseMs = 40.0;
    up.upward = true;
    up.maxUpwardBoostDb = 12.0;
    upComp.setParams(up);
    std::vector<float> quiet(4096 * 2, 0.02f); // -34 dBFS -> 16 dB below threshold -> +8 dB boost
    upComp.processInterleavedStereo(quiet.data(), 4096);
    CHECK(std::abs(quiet[4000 * 2]) > 0.045f); // boosted > +7 dB

    // 6-channel planar compression
    AudioBuffer<float> surr;
    surr.resize(ChannelLayout::Surround51, 2048);
    for (size_t c = 0; c < 6; ++c) {
        std::fill_n(surr.channelData(c), 2048, 0.8f);
    }
    comp.reset();
    comp.processPlanar(surr.planarView());
    CHECK(std::abs(surr.channelData(5)[2000]) < 0.35f);

    // TransientShaper: boosts percussive burst onset and cuts sustain
    TransientShaper ts;
    ts.setSampleRate(fs);
    TransientShaperParams tsp{};
    tsp.attackDb = +12.0;
    tsp.sustainDb = -12.0;
    ts.setParams(tsp);
    std::vector<float> burst(8192 * 2, 0.0f);
    for (size_t i = 512; i < 6000; ++i) {
        const float envStep = (i < 1000) ? 0.4f : 0.4f * std::exp(-static_cast<float>(i - 1000) / 1500.0f);
        const float s = envStep * static_cast<float>(std::sin(kTwoPi * 800.0 * static_cast<double>(i) / fs));
        burst[2 * i] = burst[2 * i + 1] = s;
    }
    std::vector<float> dryBurst = burst;
    ts.processInterleavedStereo(burst.data(), 8192);
    const double onsetDry = rmsOf(dryBurst.data() + 512 * 2, 400);
    const double onsetWet = rmsOf(burst.data() + 512 * 2, 400);
    const double tailDry = rmsOf(dryBurst.data() + 2500 * 2, 2000);
    const double tailWet = rmsOf(burst.data() + 2500 * 2, 2000);
    CHECK(onsetWet > onsetDry * 1.25);
    CHECK(tailWet < tailDry * 0.85);
}

void testNonUniformGardnerConvolver() {
    // 12,000-tap non-trivial IR: compare Direct Convolution vs Uniform vs NonUniform Gardner!
    constexpr size_t kIrLen = 12000;
    constexpr size_t kSigLen = 16000;
    std::vector<float> ir(kIrLen);
    std::vector<float> sig(kSigLen);

    uint64_t rng = 0xCAFEBABE1234ULL;
    auto nextRand = [&] {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<float>(
            static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (2.0 / 9007199254740992.0) - 1.0);
    };
    for (size_t i = 0; i < kIrLen; ++i) {
        ir[i] = nextRand() * std::exp(-static_cast<float>(i) / 2500.0f) * 0.05f;
    }
    ir[0] = 0.8f;
    for (size_t i = 0; i < kSigLen; ++i) {
        sig[i] = nextRand() * 0.5f;
    }

    PartitionedConvolver convU, convNU;
    CHECK(convU.loadImpulseResponse(ir.data(), kIrLen, 1, 256, ConvolutionMode::Uniform));
    CHECK(convNU.loadImpulseResponse(ir.data(), kIrLen, 1, 256, ConvolutionMode::NonUniform));
    CHECK(convNU.stageCount() >= 3);

    std::vector<float> outU = sig;
    std::vector<float> outNU = sig;
    // Process in irregular callback block sizes (e.g. 73, 191, 512)
    size_t pos = 0;
    const size_t chunks[] = {73, 191, 512, 17, 1024, 333};
    size_t cIdx = 0;
    while (pos < kSigLen) {
        const size_t n = std::min(chunks[cIdx++ % 6], kSigLen - pos);
        convU.processChannel(0, outU.data() + pos, n);
        convNU.processChannel(0, outNU.data() + pos, n);
        pos += n;
    }

    // Compare Uniform vs NonUniform across all 16,000 samples (exact zero-latency parity)
    double maxDiffUNU = 0.0;
    for (size_t i = 0; i < kSigLen; ++i) {
        maxDiffUNU = std::max(maxDiffUNU, std::abs(static_cast<double>(outU[i] - outNU[i])));
    }
    CHECK(maxDiffUNU < 1e-4);

    // Verify against exact naive direct convolution at sampled indices across head and deep tail
    double maxDirectErr = 0.0;
    for (size_t n : {0u, 1u, 63u, 255u, 256u, 511u, 512u, 1024u, 2500u, 7777u, 14999u}) {
        double ref = 0.0;
        const size_t kMax = std::min<size_t>(n + 1, kIrLen);
        for (size_t k = 0; k < kMax; ++k) {
            ref += static_cast<double>(sig[n - k]) * static_cast<double>(ir[k]);
        }
        maxDirectErr = std::max(maxDirectErr, std::abs(static_cast<double>(outNU[n]) - ref));
    }
    CHECK(maxDirectErr < 1e-4);
}

void testSpatial3DAmbisonicsAndPanner() {
    // 1. Coordinate & Quaternion round-trip
    const Vec3 front = sphericalToCartesian(0.0, 0.0, 1.0);
    const Vec3 left = sphericalToCartesian(kPi * 0.5, 0.0, 1.0);
    const Vec3 up = sphericalToCartesian(0.0, kPi * 0.5, 1.0);
    CHECK_NEAR(front.z, -1.0, 1e-9);
    CHECK_NEAR(left.x, -1.0, 1e-9);
    CHECK_NEAR(up.y, 1.0, 1e-9);

    const SphericalCoord scBack = cartesianToSpherical(sphericalToCartesian(0.73, -0.41, 2.5));
    CHECK_NEAR(scBack.azimuthRad, 0.73, 1e-9);
    CHECK_NEAR(scBack.elevationRad, -0.41, 1e-9);
    CHECK_NEAR(scBack.distanceM, 2.5, 1e-9);

    // 2. SpatialSourceProcessor: distance attenuation, cardioid directivity, Doppler
    SpatialSourceProcessor ssp;
    CHECK(ssp.prepare(48000.0, 200.0));
    ListenerState listener{};
    SpatialSourceState srcNear{};
    srcNear.position = {0.0, 0.0, -1.0};
    SpatialSourceState srcFar = srcNear;
    srcFar.position = {0.0, 0.0, -4.0};
    CHECK_NEAR(ssp.computeAttenuationGain(srcNear, listener), 1.0, 1e-6);
    CHECK_NEAR(ssp.computeAttenuationGain(srcFar, listener), 0.25, 1e-6);

    // Cardioid facing away from listener attenuates strongly
    SpatialSourceState srcAway = srcNear;
    srcAway.directivity.pattern = 0.5;
    srcAway.forward = {0.0, 0.0, -1.0}; // facing away from origin (origin is at +Z from source)
    CHECK(ssp.computeAttenuationGain(srcAway, listener) < 0.05);

    // 3. Exact Ivanic-Ruedenberg HOA Rotation Invariance for Orders 1, 3, and 5!
    // Identity: Rotate(Encode(v), q) == Encode(q.rotate(v))
    const Quat q = Quat::fromYawPitchRoll(0.65, -0.38, 0.52);
    const Vec3 v0 = sphericalToCartesian(0.42, 0.31, 1.0);
    const Vec3 vRot = q.rotate(v0);
    const SphericalCoord scRot = cartesianToSpherical(vRot);

    for (size_t order : {1u, 3u, 5u}) {
        const size_t nCh = Ambisonics::channelCount(order);
        std::vector<float> wOrig(nCh), wExpected(nCh);
        Ambisonics::evaluateBasis(order, 0.42, 0.31, AmbisonicNorm::SN3D, wOrig.data());
        Ambisonics::evaluateBasis(order, scRot.azimuthRad, scRot.elevationRad, AmbisonicNorm::SN3D, wExpected.data());

        AudioBuffer<float> ambiBuf;
        ambiBuf.resize(nCh, 4);
        for (size_t c = 0; c < nCh; ++c) {
            for (size_t f = 0; f < 4; ++f) ambiBuf.channelData(c)[f] = wOrig[c];
        }

        AmbisonicRotator rot;
        CHECK(rot.configure(order, AmbisonicNorm::SN3D));
        rot.setRotation(q);
        rot.processPlanar(ambiBuf.planarView());

        double maxErr = 0.0;
        for (size_t c = 0; c < nCh; ++c) {
            maxErr = std::max(maxErr, std::abs(static_cast<double>(ambiBuf.channelData(c)[0] - wExpected[c])));
        }
        CHECK(maxErr < 1e-4);
    }

    // SN3D <-> N3D exact round-trip
    AudioBuffer<float> normBuf;
    normBuf.resize(ChannelLayout::AmbisonicHoa3, 16);
    std::vector<float> monoUnit(16, 1.0f);
    Ambisonics::encodeMonoAdd(monoUnit.data(), normBuf.planarView(), 3, 0.5, 0.2, 1.0f, AmbisonicNorm::SN3D);
    const float acn15Before = normBuf.channelData(15)[0];
    Ambisonics::convertNormalization(normBuf.planarView(), 3, AmbisonicNorm::SN3D, AmbisonicNorm::N3D);
    CHECK_NEAR(normBuf.channelData(15)[0], acn15Before * std::sqrt(7.0), 1e-5);
    Ambisonics::convertNormalization(normBuf.planarView(), 3, AmbisonicNorm::N3D, AmbisonicNorm::SN3D);
    CHECK_NEAR(normBuf.channelData(15)[0], acn15Before, 1e-5);

    // 4. SpeakerPanner: 2D (5.1) & 3D (7.1.4) VBAP & DBAP constant power (sum g^2 == 1)
    for (ChannelLayout layout : {ChannelLayout::Surround51, ChannelLayout::Atmos714}) {
        for (PanningAlgorithm algo : {PanningAlgorithm::Vbap, PanningAlgorithm::Dbap}) {
            SpeakerPanner panner;
            CHECK(panner.configure(layout, algo));
            std::vector<float> gains(panner.speakerCount(), 0.0f);
            panner.computeGains(30.0 * kPi / 180.0, (layout == ChannelLayout::Atmos714 ? 20.0 : 0.0) * kPi / 180.0, gains.data());
            double power = 0.0;
            for (float g : gains) {
                CHECK(g >= -1e-6f);
                power += static_cast<double>(g) * static_cast<double>(g);
            }
            CHECK_NEAR(power, 1.0, 1e-4);
        }
    }

    // Ambisonic FOA -> 5.1 decoding localization check (source at front-left +30 deg peaks on FL ch 0)
    SpeakerPanner dec51;
    CHECK(dec51.configure(ChannelLayout::Surround51, PanningAlgorithm::Vbap));
    CHECK(dec51.configureAmbisonicDecoder(1, AmbisonicNorm::SN3D, true));
    AudioBuffer<float> foaIn, spkOut;
    foaIn.resize(ChannelLayout::AmbisonicFoa, 64);
    spkOut.resize(ChannelLayout::Surround51, 64);
    std::vector<float> imp(64, 1.0f);
    Ambisonics::encodeMonoAdd(imp.data(), foaIn.planarView(), 1, 30.0 * kPi / 180.0, 0.0, 1.0f, AmbisonicNorm::SN3D);
    dec51.decodeAmbisonics(foaIn.constPlanarView(), spkOut.planarView());
    CHECK(spkOut.channelData(0)[0] > spkOut.channelData(1)[0]); // Front-Left > Front-Right
    CHECK(spkOut.channelData(0)[0] > spkOut.channelData(5)[0]); // Front-Left > Rear-Right
    CHECK_NEAR(spkOut.channelData(3)[0], 0.0, 1e-6);            // LFE untouched by directional decoder

    // 5. SurroundTools::downmix (5.1 -> Stereo) + BassManager (LR4 LFE routing)
    AudioBuffer<float> in51, outStereo;
    in51.resize(ChannelLayout::Surround51, 4096);
    outStereo.resize(ChannelLayout::Stereo, 4096);
    for (size_t i = 0; i < 4096; ++i) {
        in51.channelData(2)[i] = 1.0f; // Center channel only
    }
    CHECK(SurroundTools::downmix(in51.constPlanarView(), ChannelLayout::Surround51, outStereo.planarView(), ChannelLayout::Stereo));
    CHECK_NEAR(outStereo.channelData(0)[0], 0.70710678, 1e-5);
    CHECK_NEAR(outStereo.channelData(1)[0], 0.70710678, 1e-5);

    BassManager bm;
    CHECK(bm.configure(48000.0, ChannelLayout::Surround51, 80.0));
    AudioBuffer<float> bmBuf;
    bmBuf.resize(ChannelLayout::Surround51, 8192);
    for (size_t i = 0; i < 8192; ++i) {
        bmBuf.channelData(0)[i] = static_cast<float>(std::sin(kTwoPi * 40.0 * static_cast<double>(i) / 48000.0));
    }
    bm.processPlanar(bmBuf.planarView());
    const double lfeRms = rmsOf(bmBuf.channelData(3) + 2048, 6144);
    const double mainRms = rmsOf(bmBuf.channelData(0) + 2048, 6144);
    CHECK(lfeRms > mainRms * 5.0); // 40 Hz routed overwhelmingly into LFE channel 3
}

void testBinauralAndReverb() {
    constexpr double fs = 48000.0;

    // 1. BinauralRenderer: source at +90 deg (Left) must arrive earlier & louder at Left ear
    BinauralRenderer bin;
    CHECK(bin.configureDefault(fs, 128));
    bin.setSourceDirection(+kPi * 0.5, 0.0); // Full left
    CHECK(bin.currentItdSamples() > 20.0);   // ~0.65 ms @ 48 kHz = ~31 samples (right delayed relative to left)

    std::vector<float> mono(2048, 0.0f), outL(2048, 0.0f), outR(2048, 0.0f);
    for (size_t i = 0; i < 2048; ++i) {
        mono[i] = static_cast<float>(0.5 * std::sin(kTwoPi * 3000.0 * static_cast<double>(i) / fs));
    }
    bin.processMonoToStereo(mono.data(), outL.data(), outR.data(), 2048);
    const double rmsL = rmsOf(outL.data() + 512, 1536);
    const double rmsR = rmsOf(outR.data() + 512, 1536);
    CHECK(rmsL > rmsR * 1.4); // Clear ILD head shadow at 3 kHz

    // Head-tracking: source fixed in world at Front (-Z); listener yaws +90 deg Left -> source now on Right!
    ListenerState head{};
    head.orientation = Quat::fromYawPitchRoll(+kPi * 0.5, 0.0, 0.0);
    bin.setWorldPose({0.0, 0.0, -2.0}, head);
    CHECK(bin.currentItdSamples() < -20.0); // Now left ear is delayed (source is on listener's right)
    bin.processMonoToStereo(mono.data(), outL.data(), outR.data(), 2048);
    const double rmsLRot = rmsOf(outL.data() + 512, 1536);
    const double rmsRRot = rmsOf(outR.data() + 512, 1536);
    CHECK(rmsRRot > rmsLRot * 1.4);

    // 2. 16-Channel Hadamard FDN Reverb: stability, calibrated RT60 decay, stereo decorrelation
    Reverb rev;
    ReverbConfig rcfg{};
    rcfg.sampleRateHz = fs;
    rcfg.rt60LowSeconds = 2.0;
    rcfg.rt60HighSeconds = 0.7;
    rcfg.preDelayMs = 10.0;
    rcfg.wetMix = 1.0;
    rcfg.stereoWidth = 1.0;
    CHECK(rev.configure(rcfg));

    constexpr size_t kRevFrames = 96000; // 2.0 seconds
    std::vector<float> revL(kRevFrames, 0.0f), revR(kRevFrames, 0.0f);
    revL[0] = 1.0f;
    revR[0] = 1.0f;
    rev.processStereo(revL.data(), revR.data(), kRevFrames);

    // Verify finite & bounded (unconditional stability)
    float maxAbs = 0.0f;
    bool allFin = true;
    for (size_t i = 0; i < kRevFrames; ++i) {
        if (!std::isfinite(revL[i]) || !std::isfinite(revR[i])) allFin = false;
        maxAbs = std::max(maxAbs, std::max(std::abs(revL[i]), std::abs(revR[i])));
    }
    CHECK(allFin);
    CHECK(maxAbs < 2.0f);

    // Monotonic decay from early window [0.1s..0.3s] to mid [0.8s..1.0s] to late [1.7s..1.9s]
    const double earlyRms = rmsOf(revL.data() + 4800, 9600);
    const double midRms = rmsOf(revL.data() + 38400, 9600);
    const double lateRms = rmsOf(revL.data() + 81600, 9600);
    CHECK(earlyRms > midRms * 2.0);
    CHECK(midRms > lateRms * 2.0);
    const double decayDb = 20.0 * std::log10(std::max(lateRms, 1e-12) / std::max(earlyRms, 1e-12));
    // Over 1.6 seconds with RT60_low=2.0s / RT60_high=0.7s, broadband impulse should decay ~35..75 dB
    CHECK(decayDb < -30.0 && decayDb > -85.0);

    // Stereo decorrelation: correlation between revL and revR in diffuse tail should be < 0.5
    double dotLR = 0.0, pL = 0.0, pR = 0.0;
    for (size_t i = 9600; i < 48000; ++i) {
        dotLR += static_cast<double>(revL[i]) * static_cast<double>(revR[i]);
        pL += static_cast<double>(revL[i]) * static_cast<double>(revL[i]);
        pR += static_cast<double>(revR[i]) * static_cast<double>(revR[i]);
    }
    const double stereoCorr = dotLR / std::sqrt(std::max(pL * pR, 1e-24));
    CHECK(std::abs(stereoCorr) < 0.5);
}

} // namespace

int main() {
    std::cout << "Running v0.3 Core, Analysis, ADAA, Gardner Convolver, 3D Spatial, Binaural & FDN Reverb Suite...\n";
    testAudioBufferSpscAndLayoutConversion();
    testDelayLines();
    testSimdFftParity();
    testScientificAnalysisSuite();
    testAdaaWaveshaperAndDynamicsV2();
    testNonUniformGardnerConvolver();
    testSpatial3DAmbisonicsAndPanner();
    testBinauralAndReverb();
    return audio_dsp::test::finishSuite("v0.3 & Spatial 3D DSP Suite");
}
