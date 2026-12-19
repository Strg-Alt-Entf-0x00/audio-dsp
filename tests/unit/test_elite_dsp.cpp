#include "test_runner.h"

#include <audio_dsp/audio_dsp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace audio_dsp;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

double measureToneGainDb(const std::vector<float>& signal,
                         double sampleRate,
                         double freqHz,
                         std::size_t skipFrames) {
    if (signal.size() <= skipFrames + 64) {
        return -200.0;
    }
    double re = 0.0;
    double im = 0.0;
    const std::size_t n = signal.size() - skipFrames;
    const double w = kTwoPi * freqHz / sampleRate;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(signal[skipFrames + i]);
        const double ang = w * static_cast<double>(skipFrames + i);
        re += x * std::cos(ang);
        im -= x * std::sin(ang);
    }
    const double amp = 2.0 * std::hypot(re, im) / static_cast<double>(n);
    return 20.0 * std::log10(std::max(amp, 1e-12));
}

double findDominantFreqHz(const std::vector<float>& signal, double sampleRate) {
    const std::size_t n = 4096;
    if (signal.size() < n) {
        return 0.0;
    }
    FftDouble fft;
    fft.configure(n);
    FftDouble::Workspace ws;
    ws.prepare(n);
    std::vector<double> windowed(n);
    const std::size_t offset = (signal.size() - n) / 2;
    for (std::size_t i = 0; i < n; ++i) {
        const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(n)));
        windowed[i] = static_cast<double>(signal[offset + i]) * w;
    }
    std::vector<double> specRe(n / 2 + 1), specIm(n / 2 + 1);
    fft.forwardReal(windowed.data(), specRe.data(), specIm.data(), ws);

    std::size_t bestBin = 1;
    double bestMag = 0.0;
    for (std::size_t k = 2; k + 2 < specRe.size(); ++k) {
        const double m = std::hypot(specRe[k], specIm[k]);
        if (m > bestMag) {
            bestMag = m;
            bestBin = k;
        }
    }
    const double m0 = std::log(std::max(std::hypot(specRe[bestBin - 1], specIm[bestBin - 1]), 1e-18));
    const double m1 = std::log(std::max(std::hypot(specRe[bestBin], specIm[bestBin]), 1e-18));
    const double m2 = std::log(std::max(std::hypot(specRe[bestBin + 1], specIm[bestBin + 1]), 1e-18));
    const double denom = (m0 - 2.0 * m1 + m2);
    const double delta = (std::abs(denom) > 1e-12) ? 0.5 * (m0 - m2) / denom : 0.0;
    return (static_cast<double>(bestBin) + delta) * sampleRate / static_cast<double>(n);
}

void testSimdParityAndCore() {
    ScopedNoDenormals noDenormals;

#if defined(AUDIO_DSP_ARCH_ARM64) && defined(_MSC_VER)
    unsigned int previousControl = 0;
    unsigned int currentControl = 0;
    _controlfp_s(&previousControl, 0, 0);
    _controlfp_s(&currentControl, _DN_SAVE, _MCW_DN);
    {
        ScopedNoDenormals armNoDenormals;
        _controlfp_s(&currentControl, 0, 0);
        CHECK((currentControl & _MCW_DN) == _DN_FLUSH);
    }
    _controlfp_s(&currentControl, 0, 0);
    CHECK((currentControl & _MCW_DN) == _DN_SAVE);
    _controlfp_s(&currentControl, previousControl, _MCW_DN);
#endif

    TripleBuffer<int> tb(10);
    CHECK(tb.consume() == 10);
    tb.publish(42);
    CHECK(tb.consume() == 42);
    tb.publish(99);
    CHECK(tb.consume() == 99);

    AlignedBuffer<float, 32> aligned(257);
    CHECK(aligned.size() == 257);
    CHECK(reinterpret_cast<std::uintptr_t>(aligned.data()) % 32 == 0);

    bool oversizedBufferRejected = false;
    try {
        AlignedBuffer<float> oversized;
        oversized.resize(std::numeric_limits<std::size_t>::max());
    } catch (const std::length_error&) {
        oversizedBufferRejected = true;
    }
    CHECK(oversizedBufferRejected);

    const std::array<std::size_t, 6> lengths{0, 1, 7, 15, 63, 1021};
    const auto activeLevel = simd::activeSimdLevel();
    std::cout << "  [info] Active SIMD level: " << simd::simdLevelName(activeLevel) << "\n";

    for (std::size_t n : lengths) {
        std::vector<float> a(n), b(n), win(n);
        std::vector<double> ad(n), bd(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = std::sin(0.13f * static_cast<float>(i)) * 0.9f;
            b[i] = std::cos(0.27f * static_cast<float>(i)) * 0.8f;
            win[i] = 0.5f + 0.5f * std::sin(0.05f * static_cast<float>(i));
            ad[i] = static_cast<double>(a[i]);
            bd[i] = static_cast<double>(b[i]);
        }

        simd::setForcedSimdLevel(simd::SimdLevel::Scalar);
        const float dotRef = simd::dotProduct(a.data(), b.data(), n);
        const double dotDRef = simd::dotProduct(ad.data(), bd.data(), n);
        const double sumSqRef = simd::sumSquares(a.data(), n);
        const float maxRef = simd::findMaxAbs(a.data(), n);
        std::vector<float> accRef = a;
        simd::addScaled(accRef.data(), b.data(), 0.37f, n);
        std::vector<float> mulRef(n);
        simd::multiplyWindow(mulRef.data(), a.data(), win.data(), n);
        std::vector<float> rampRef = a;
        simd::applyGainRamp(rampRef.data(), 0.25f, 1.5f, n);

        std::vector<float> cRe(n, 0.1f), cIm(n, -0.2f);
        simd::complexMulAccumulate(cRe.data(), cIm.data(), a.data(), b.data(), win.data(), a.data(), n);

        std::vector<float> stereo(n * 2), deL(n), deR(n), reInter(n * 2);
        for (std::size_t i = 0; i < n; ++i) {
            stereo[2 * i] = a[i];
            stereo[2 * i + 1] = b[i];
        }
        simd::deinterleaveStereo(stereo.data(), deL.data(), deR.data(), n);
        simd::interleaveStereo(deL.data(), deR.data(), reInter.data(), n);

        simd::resetForcedSimdLevel();
        const float dotSimd = simd::dotProduct(a.data(), b.data(), n);
        const double dotDSimd = simd::dotProduct(ad.data(), bd.data(), n);
        const double sumSqSimd = simd::sumSquares(a.data(), n);
        const float maxSimd = simd::findMaxAbs(a.data(), n);
        std::vector<float> accSimd = a;
        simd::addScaled(accSimd.data(), b.data(), 0.37f, n);
        std::vector<float> mulSimd(n);
        simd::multiplyWindow(mulSimd.data(), a.data(), win.data(), n);
        std::vector<float> rampSimd = a;
        simd::applyGainRamp(rampSimd.data(), 0.25f, 1.5f, n);

        std::vector<float> cReSimd(n, 0.1f), cImSimd(n, -0.2f);
        simd::complexMulAccumulate(cReSimd.data(), cImSimd.data(), a.data(), b.data(), win.data(), a.data(), n);

        std::vector<float> deLS(n), deRS(n), reInterS(n * 2);
        simd::deinterleaveStereo(stereo.data(), deLS.data(), deRS.data(), n);
        simd::interleaveStereo(deLS.data(), deRS.data(), reInterS.data(), n);

        CHECK_NEAR(dotSimd, dotRef, 1e-4);
        CHECK_NEAR(dotDSimd, dotDRef, 1e-11);
        CHECK_NEAR(sumSqSimd, sumSqRef, 1e-4);
        CHECK_NEAR(maxSimd, maxRef, 1e-6);

        for (std::size_t i = 0; i < n; ++i) {
            CHECK_NEAR(accSimd[i], accRef[i], 1e-5);
            CHECK_NEAR(mulSimd[i], mulRef[i], 1e-5);
            CHECK_NEAR(rampSimd[i], rampRef[i], 1e-5);
            CHECK_NEAR(cReSimd[i], cRe[i], 1e-5);
            CHECK_NEAR(cImSimd[i], cIm[i], 1e-5);
            CHECK_NEAR(deLS[i], a[i], 1e-6);
            CHECK_NEAR(deRS[i], b[i], 1e-6);
            CHECK_NEAR(reInterS[2 * i], stereo[2 * i], 1e-6);
            CHECK_NEAR(reInterS[2 * i + 1], stereo[2 * i + 1], 1e-6);
        }
    }
}

void testFftAndStftAndSpectrum() {
    const std::array<std::size_t, 5> sizes{32, 256, 2048, 8192, 65536};
    for (std::size_t n : sizes) {
        FftFloat fftF;
        FftDouble fftD;
        CHECK(fftF.configure(n));
        CHECK(fftD.configure(n));
        FftFloat::Workspace wsF;
        FftDouble::Workspace wsD;
        wsF.prepare(n);
        wsD.prepare(n);

        std::vector<float> inF(n), outF(n);
        std::vector<double> inD(n), outD(n);
        double timeEnergyD = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double v = 0.6 * std::sin(kTwoPi * 7.0 * static_cast<double>(i) / static_cast<double>(n)) +
                             0.35 * std::cos(kTwoPi * 13.0 * static_cast<double>(i) / static_cast<double>(n));
            inD[i] = v;
            inF[i] = static_cast<float>(v);
            timeEnergyD += v * v;
        }

        std::vector<float> reF(n / 2 + 1), imF(n / 2 + 1);
        std::vector<double> reD(n / 2 + 1), imD(n / 2 + 1);
        fftF.forwardReal(inF.data(), reF.data(), imF.data(), wsF);
        fftF.inverseReal(reF.data(), imF.data(), outF.data(), wsF);
        fftD.forwardReal(inD.data(), reD.data(), imD.data(), wsD);
        fftD.inverseReal(reD.data(), imD.data(), outD.data(), wsD);

        double maxErrF = 0.0;
        double maxErrD = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            maxErrF = std::max(maxErrF, std::abs(static_cast<double>(outF[i] - inF[i])));
            maxErrD = std::max(maxErrD, std::abs(outD[i] - inD[i]));
        }
        CHECK(maxErrF < 2e-5);
        CHECK(maxErrD < 1e-12);

        // Parseval's theorem on double R2C spectrum
        auto binNorm = [&](std::size_t k) { return reD[k] * reD[k] + imD[k] * imD[k]; };
        double freqEnergy = binNorm(0) + binNorm(n / 2);
        for (std::size_t k = 1; k < n / 2; ++k) {
            freqEnergy += 2.0 * binNorm(k);
        }
        freqEnergy /= static_cast<double>(n);
        CHECK_NEAR(freqEnergy, timeEnergyD, 1e-9 * std::max(1.0, timeEnergyD));
    }

    // STFT COLA Identity Perfect Reconstruction
    StftFrameProcessor stft;
    CHECK(stft.configure(1024, 256, WindowType::SqrtHann));
    const std::size_t totalLen = 8192;
    std::vector<float> sig(totalLen), recon(totalLen, 0.0f);
    for (std::size_t i = 0; i < totalLen; ++i) {
        sig[i] = 0.7f * std::sin(static_cast<float>(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
    }
    std::vector<float> specRe(stft.numBins()), specIm(stft.numBins());
    std::size_t outPos = 0;
    for (std::size_t pos = 0; pos + stft.fftSize() <= totalLen; pos += stft.hopSize()) {
        stft.analyzeFrame(sig.data() + pos, specRe.data(), specIm.data());
        stft.synthesizeHop(specRe.data(), specIm.data(), recon.data() + outPos);
        outPos += stft.hopSize();
    }
    // Check steady-state COLA reconstruction (overlap-add aligns directly with input indices!)
    double stftErr = 0.0;
    for (std::size_t i = stft.fftSize(); i + stft.fftSize() < outPos; ++i) {
        stftErr = std::max(stftErr, std::abs(static_cast<double>(recon[i] - sig[i])));
    }
    CHECK(stftErr < 1e-4);

    // SpectrumAnalyzer v2 single-FFT stereo packing, RTA, and correlation
    SpectrumAnalyzer sa;
    sa.setSampleRate(48000.0);
    CHECK(sa.setFftSize(2048));
    sa.setWindowType(WindowType::Hann);
    std::vector<float> stereoInPhase(4096 * 2);
    std::vector<float> stereoOutPhase(4096 * 2);
    for (std::size_t i = 0; i < 4096; ++i) {
        const float s = 0.8f * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
        stereoInPhase[2 * i] = s;
        stereoInPhase[2 * i + 1] = s;
        stereoOutPhase[2 * i] = s;
        stereoOutPhase[2 * i + 1] = -s;
    }
    sa.pushInterleaved(stereoInPhase.data(), 4096, 2);
    CHECK_NEAR(sa.stereoCorrelation(), 1.0, 0.02);
    CHECK_NEAR(sa.dominantFrequencyHz(), 1000.0, 8.0);
    const auto rta = sa.computeOctaveBandsDb(3);
    CHECK(!rta.empty());

    sa.reset();
    sa.pushInterleaved(stereoOutPhase.data(), 4096, 2);
    CHECK_NEAR(sa.stereoCorrelation(), -1.0, 0.02);
    CHECK_NEAR(sa.dominantFrequencyHz(), 1000.0, 8.0);
}

void testMatchedBiquadAndCrossovers() {
    const double fs = 44100.0;
    BiquadFilter matchedBoost, matchedCut, zdfBoost;

    matchedBoost.configure(BiquadType::Peaking, fs, 16000.0, 1.5, 6.0, true, FilterTopology::MatchedAnalog);
    matchedCut.configure(BiquadType::Peaking, fs, 16000.0, 1.5, -6.0, true, FilterTopology::MatchedAnalog);
    zdfBoost.configure(BiquadType::Peaking, fs, 16000.0, 1.5, 6.0, true, FilterTopology::ZdfSvf);

    CHECK_NEAR(matchedBoost.magnitudeDbAt(16000.0, fs), 6.0, 0.05);
    const double matchedHigh = matchedBoost.magnitudeDbAt(20000.0, fs);
    const double zdfHigh = zdfBoost.magnitudeDbAt(20000.0, fs);
    std::cout << "  [info] 16kHz +6dB peaking @ 20kHz (44.1kFs): MatchedAnalog=" << matchedHigh
              << " dB vs ZdfSvf=" << zdfHigh << " dB\n";
    CHECK(matchedHigh > zdfHigh + 0.5);

    for (double f : {100.0, 1000.0, 8000.0, 16000.0, 20000.0}) {
        const double combinedDb = matchedBoost.magnitudeDbAt(f, fs) + matchedCut.magnitudeDbAt(f, fs);
        CHECK_NEAR(combinedDb, 0.0, 0.02);
    }

    BiquadFilter ap;
    ap.configure(BiquadType::AllPass, 48000.0, 1500.0, 0.707, 0.0, true, FilterTopology::ZdfSvf);
    for (double f : {50.0, 500.0, 1500.0, 10000.0, 20000.0}) {
        CHECK_NEAR(ap.magnitudeDbAt(f, 48000.0), 0.0, 0.02);
    }

    BiquadFilter tilt;
    tilt.configure(BiquadType::TiltShelf, 48000.0, 1000.0, 0.707, 6.0, true, FilterTopology::ZdfSvf);
    CHECK_NEAR(tilt.magnitudeDbAt(1000.0, 48000.0), 0.0, 0.2);
    CHECK(tilt.magnitudeDbAt(10000.0, 48000.0) > 2.5);
    CHECK(tilt.magnitudeDbAt(100.0, 48000.0) < -2.5);

    // ButterworthFilter exact -3.01 dB at cutoff
    for (size_t order : {2u, 4u, 8u}) {
        ButterworthFilter bw;
        bw.configure(false, order, 48000.0, 2000.0);
        std::vector<float> out(4096);
        for (std::size_t i = 0; i < out.size(); ++i) {
            const double x = std::sin(kTwoPi * 2000.0 * static_cast<double>(i) / 48000.0);
            out[i] = static_cast<float>(bw.processSampleDouble(x));
        }
        CHECK_NEAR(measureToneGainDb(out, 48000.0, 2000.0, 1024), -3.01, 0.15);
    }

    // Linkwitz-Riley Crossover flat sum across LR2, LR4, LR8, LR12
    for (LinkwitzRileyOrder ord : {LinkwitzRileyOrder::LR2, LinkwitzRileyOrder::LR4,
                                   LinkwitzRileyOrder::LR8, LinkwitzRileyOrder::LR12}) {
        LinkwitzRileyCrossover xover;
        xover.configure(ord, 48000.0, 1000.0);

        std::vector<float> lpOut(8192), hpOut(8192), sumOut(8192);
        for (std::size_t i = 0; i < 8192; ++i) {
            const double x = std::sin(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0);
            double lo = 0.0, hi = 0.0;
            xover.splitSample(x, lo, hi);
            lpOut[i] = static_cast<float>(lo);
            hpOut[i] = static_cast<float>(hi);
            sumOut[i] = static_cast<float>(lo + hi);
        }
        CHECK_NEAR(measureToneGainDb(lpOut, 48000.0, 1000.0, 2048), -6.02, 0.15);
        CHECK_NEAR(measureToneGainDb(hpOut, 48000.0, 1000.0, 2048), -6.02, 0.15);
        CHECK_NEAR(measureToneGainDb(sumOut, 48000.0, 1000.0, 2048), 0.0, 0.05);
    }

    DcBlocker dc;
    dc.configure(48000.0, 10.0);
    double sumDc = 0.0;
    for (int i = 0; i < 24000; ++i) {
        const double y = dc.processSampleDouble(0.5);
        if (i >= 20000) sumDc += std::abs(y);
    }
    CHECK((sumDc / 4000.0) < 1e-4);
}

void testMultirateAndSampleRateConverter() {
    // 1. PolyphaseHalfbandIir2x stopband & passband check
    {
        PolyphaseHalfbandIir2x iirUp, iirDown;
        iirUp.configure(12, 0.045);
        iirDown.configure(12, 0.045);
        const std::size_t n = 4096;
        std::vector<float> in(n), down(n);
        for (std::size_t i = 0; i < n; ++i) {
            in[i] = std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
        }
        for (std::size_t i = 0; i < n; ++i) {
            double y0 = 0.0, y1 = 0.0;
            iirUp.upsampleSample(in[i], y0, y1);
            down[i] = static_cast<float>(iirDown.downsampleSample(y0, y1));
        }
        CHECK_NEAR(measureToneGainDb(down, 48000.0, 1000.0, 512), 0.0, 0.02);

        // Stopband rejection: 40 kHz @ 96 kHz downsampled to 48 kHz (aliases to 8 kHz if unfiltered)
        PolyphaseHalfbandIir2x iirStop;
        iirStop.configure(12, 0.045);
        std::vector<float> aliased(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double x0 = std::sin(kTwoPi * 40000.0 * static_cast<double>(2 * i) / 96000.0);
            const double x1 = std::sin(kTwoPi * 40000.0 * static_cast<double>(2 * i + 1) / 96000.0);
            aliased[i] = static_cast<float>(iirStop.downsampleSample(x0, x1));
        }
        const double stopDb = measureToneGainDb(aliased, 48000.0, 8000.0, 1024);
        std::cout << "  [info] PolyphaseHalfbandIir2x stopband @ 40kHz/96kHz: " << stopDb << " dB\n";
        CHECK(stopDb < -110.0);
    }

    // 2. LinearPhaseHalfbandFir2x stopband & passband check
    {
        LinearPhaseHalfbandFir2x fir;
        fir.configure(24, 125.0);
        const std::size_t n = 4096;
        std::vector<float> down(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double x0 = std::sin(kTwoPi * 40000.0 * static_cast<double>(2 * i) / 96000.0);
            const double x1 = std::sin(kTwoPi * 40000.0 * static_cast<double>(2 * i + 1) / 96000.0);
            down[i] = static_cast<float>(fir.downsampleSample(x0, x1));
        }
        const double stopDb = measureToneGainDb(down, 48000.0, 8000.0, 1024);
        std::cout << "  [info] LinearPhaseHalfbandFir2x stopband @ 40kHz/96kHz: " << stopDb << " dB\n";
        CHECK(stopDb < -110.0);
    }

    // 3. MultirateOversampler 4x roundtrip (both MinimumPhaseIir and LinearPhaseFir)
    for (OversamplingMode mode : {OversamplingMode::MinimumPhaseIir, OversamplingMode::LinearPhaseFir}) {
        MultirateOversampler os;
        CHECK(os.configure(2, 4, mode, 512));
        std::vector<float> inL(2048), inR(2048), outL(2048), outR(2048);
        std::vector<float> osBuf(512 * 4);
        for (std::size_t i = 0; i < 2048; ++i) {
            inL[i] = std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
            inR[i] = std::cos(static_cast<float>(kTwoPi * 2500.0 * static_cast<double>(i) / 48000.0));
        }
        for (std::size_t pos = 0; pos < 2048; pos += 512) {
            os.upsampleChannel(0, inL.data() + pos, osBuf.data(), 512);
            os.downsampleChannel(0, osBuf.data(), outL.data() + pos, 512);
            os.upsampleChannel(1, inR.data() + pos, osBuf.data(), 512);
            os.downsampleChannel(1, osBuf.data(), outR.data() + pos, 512);
        }
        CHECK_NEAR(measureToneGainDb(outL, 48000.0, 1000.0, 512), 0.0, 0.05);
        CHECK_NEAR(measureToneGainDb(outR, 48000.0, 2500.0, 512), 0.0, 0.05);
    }

    // 4. SampleRateConverter 44.1 kHz -> 48 kHz High & Mastering quality
    for (ResamplerQuality q : {ResamplerQuality::High, ResamplerQuality::Mastering}) {
        SampleRateConverter src;
        CHECK(src.configure(44100.0, 48000.0, 1, q));
        const std::size_t inN = 16384;
        std::vector<float> in(inN);
        for (std::size_t i = 0; i < inN; ++i) {
            in[i] = std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 44100.0));
        }
        std::vector<float> out = src.processOffline(in.data(), inN);
        CHECK(out.size() > 17500 && out.size() < 18200);
        const double toneDb = measureToneGainDb(out, 48000.0, 1000.0, 2048);
        CHECK_NEAR(toneDb, 0.0, 0.05);
        const double domHz = findDominantFreqHz(out, 48000.0);
        CHECK_NEAR(domHz, 1000.0, 2.0);
    }
}

void testPartitionedConvolverZeroLatency() {
    const std::size_t irLen = 2048;
    const std::size_t sigLen = 4096;
    std::vector<float> ir(irLen);
    std::vector<float> sig(sigLen);
    for (std::size_t i = 0; i < irLen; ++i) {
        ir[i] = std::exp(-static_cast<float>(i) / 300.0f) *
                std::cos(0.17f * static_cast<float>(i));
    }
    for (std::size_t i = 0; i < sigLen; ++i) {
        sig[i] = std::sin(0.09f * static_cast<float>(i)) +
                 0.5f * std::cos(0.31f * static_cast<float>(i));
    }

    std::vector<float> ref(sigLen, 0.0f);
    for (std::size_t n = 0; n < sigLen; ++n) {
        double sum = 0.0;
        const std::size_t kMax = std::min(n + 1, irLen);
        for (std::size_t k = 0; k < kMax; ++k) {
            sum += static_cast<double>(sig[n - k]) * static_cast<double>(ir[k]);
        }
        ref[n] = static_cast<float>(sum);
    }

    PartitionedConvolver conv;
    CHECK(conv.loadImpulseResponse(ir.data(), irLen, 1, 128));

    std::vector<float> out = sig;
    const std::array<std::size_t, 5> chunks{37, 128, 255, 64, 513};
    std::size_t pos = 0;
    std::size_t ci = 0;
    while (pos < sigLen) {
        const std::size_t blk = std::min(chunks[ci % chunks.size()], sigLen - pos);
        conv.processChannel(0, out.data() + pos, blk);
        pos += blk;
        ++ci;
    }

    double maxErr = 0.0;
    for (std::size_t i = 0; i < sigLen; ++i) {
        maxErr = std::max(maxErr, std::abs(static_cast<double>(out[i] - ref[i])));
    }
    std::cout << "  [info] PartitionedConvolver max abs error vs direct ref: " << maxErr << "\n";
    CHECK(maxErr < 5e-4);
}

void testEqualizerV2AndDynamics() {
    // 1. Equalizer LinearPhaseFir mode
    Equalizer eqLin;
    eqLin.setSampleRate(48000.0);
    eqLin.setPhaseMode(EqPhaseMode::LinearPhaseFir);
    eqLin.setAutoGain(false);
    eqLin.setBandGain(5, 6.0f);  // 1 kHz +6 dB
    eqLin.setEnabled(true);
    CHECK(eqLin.linearPhaseLatencyFrames() > 0);

    std::vector<float> stereo(16384 * 2);
    for (std::size_t i = 0; i < 16384; ++i) {
        const float s = 0.2f * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
        stereo[2 * i] = s;
        stereo[2 * i + 1] = s;
    }
    eqLin.processInterleavedStereo(stereo.data(), 16384);
    std::vector<float> left(16384);
    for (std::size_t i = 0; i < 16384; ++i) left[i] = stereo[2 * i];
    const double linGainDb = measureToneGainDb(left, 48000.0, 1000.0, 4096) - 20.0 * std::log10(0.2);
    CHECK_NEAR(linGainDb, 6.0, 0.35);

    // 2. Equalizer Dynamic EQ via ParametricBand
    Equalizer eqDyn;
    eqDyn.setSampleRate(48000.0);
    eqDyn.setAutoGain(false);
    eqDyn.setEnabled(true);
    AutoEqProfile dynProf;
    dynProf.name = "DynTest";
    ParametricBand dynBand;
    dynBand.enabled = true;
    dynBand.type = BiquadType::Peaking;
    dynBand.frequencyHz = 1000.0;
    dynBand.q = 1.41;
    dynBand.gainDb = 0.0;
    dynBand.dynamic.enabled = true;
    dynBand.dynamic.thresholdDb = -20.0;
    dynBand.dynamic.ratio = 4.0;
    dynBand.dynamic.maxRangeDb = 9.0;
    dynBand.dynamic.attackMs = 2.0;
    dynBand.dynamic.releaseMs = 40.0;
    dynProf.bands.push_back(dynBand);
    eqDyn.setParametricProfile(dynProf);
    eqDyn.setParametricEnabled(true);

    std::vector<float> loud(8192 * 2), quiet(8192 * 2);
    for (std::size_t i = 0; i < 8192; ++i) {
        const float s = std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
        loud[2 * i] = loud[2 * i + 1] = s * 0.8f;
        quiet[2 * i] = quiet[2 * i + 1] = s * 0.02f;
    }
    eqDyn.processInterleavedStereo(quiet.data(), 8192);
    std::vector<float> qL(8192);
    for (std::size_t i = 0; i < 8192; ++i) qL[i] = quiet[2 * i];
    const double quietGain = measureToneGainDb(qL, 48000.0, 1000.0, 2048) - 20.0 * std::log10(0.02);
    CHECK_NEAR(quietGain, 0.0, 0.35);

    eqDyn.resetState();
    eqDyn.processInterleavedStereo(loud.data(), 8192);
    std::vector<float> lL(8192);
    for (std::size_t i = 0; i < 8192; ++i) lL[i] = loud[2 * i];
    const double loudGain = measureToneGainDb(lL, 48000.0, 1000.0, 2048) - 20.0 * std::log10(0.8);
    CHECK(loudGain < -3.0);

    // 3. Compressor FeedForward accuracy
    Compressor comp;
    comp.setSampleRate(48000.0);
    CompressorParams cp;
    cp.thresholdDb = -20.0;
    cp.ratio = 4.0;
    cp.kneeDb = 0.0;
    cp.attackMs = 1.0;
    cp.releaseMs = 50.0;
    cp.detection = DetectionMode::Peak;
    cp.topology = CompressorTopology::FeedForward;
    comp.setParams(cp);

    std::vector<float> cInter(8192 * 2);
    const float amp = static_cast<float>(math::dbToLinear(-8.0));
    for (std::size_t i = 0; i < 8192; ++i) {
        cInter[2 * i] = cInter[2 * i + 1] =
            amp * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
    }
    comp.processInterleavedStereo(cInter.data(), 8192);
    // gainReductionDb() is negative (e.g. -9 dB) or positive? Let's check abs!
    CHECK(std::abs(comp.gainReductionDb()) > 7.0 && std::abs(comp.gainReductionDb()) < 11.0);

    // 4. NoiseGateExpander attenuates silence
    NoiseGateExpander gate;
    gate.setSampleRate(48000.0);
    GateParams gp;
    gp.thresholdDb = -30.0;
    gp.rangeDb = -60.0;
    gp.attackMs = 1.0;
    gp.holdMs = 5.0;
    gp.releaseMs = 10.0;
    gate.setParams(gp);
    std::vector<float> gInter(4096 * 2, 0.001f);
    gate.processInterleavedStereo(gInter.data(), 4096);
    CHECK(std::abs(gInter.back()) < 0.0001f);

    // 5. MultibandDynamics unity passthrough when ratios = 1.0
    MultibandDynamics mb;
    mb.setSampleRate(48000.0);
    mb.setCrossovers(200.0, 3000.0);
    CompressorParams flatBand;
    flatBand.ratio = 1.0;
    flatBand.makeupGainDb = 0.0;
    for (std::size_t b = 0; b < 3; ++b) {
        mb.setBandParams(b, flatBand);
    }
    std::vector<float> mbInter(8192 * 2);
    for (std::size_t i = 0; i < 8192; ++i) {
        mbInter[2 * i] = mbInter[2 * i + 1] =
            0.5f * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
    }
    mb.processInterleavedStereo(mbInter.data(), 8192);
    std::vector<float> mbL(8192);
    for (std::size_t i = 0; i < 8192; ++i) mbL[i] = mbInter[2 * i];
    const double mbGainDb = measureToneGainDb(mbL, 48000.0, 1000.0, 2048) - 20.0 * std::log10(0.5);
    CHECK_NEAR(mbGainDb, 0.0, 0.15);

    // 6. TruePeakLimiter v2 all 3 styles enforce ceiling cleanly
    for (LimiterStyle st : {LimiterStyle::Transparent, LimiterStyle::Punchy, LimiterStyle::BroadcastStrict}) {
        TruePeakLimiter lim;
        lim.setSampleRate(48000.0);
        lim.setCeilingDb(-1.0);
        lim.setStyle(st);
        std::vector<float> hot(8192 * 2);
        for (std::size_t i = 0; i < 8192; ++i) {
            const float s = 2.0f * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / 48000.0));
            hot[2 * i] = hot[2 * i + 1] = s;
        }
        lim.processInterleavedStereo(hot.data(), 8192);
        const float maxAllowed = static_cast<float>(math::dbToLinear(-0.85));
        for (std::size_t i = 200; i < 8192; ++i) {
            CHECK(std::abs(hot[2 * i]) <= maxAllowed);
        }
    }
}

void testLoudnessDitherAndSpatial() {
    // 1. ITU-R BS.1770-5 calibration across 44.1, 48, and 96 kHz
    for (double fs : {44100.0, 48000.0, 96000.0}) {
        LoudnessMeter meter;
        CHECK(meter.configure(fs, 2));
        const std::size_t n = static_cast<std::size_t>(fs * 2.0);
        std::vector<float> buf(n * 2);
        const float amp = 0.1f;  // -20.0 dBFS peak stereo 1 kHz sine => -20.691 LUFS
        for (std::size_t i = 0; i < n; ++i) {
            const float s = amp * std::sin(static_cast<float>(kTwoPi * 1000.0 * static_cast<double>(i) / fs));
            buf[2 * i] = s;
            buf[2 * i + 1] = s;
        }
        meter.processInterleaved(buf.data(), n);
        const auto m = meter.metrics();
        // At 1 kHz, ITU-R BS.1770-5 K-weighting pre-shelf has +0.64 dB gain =>
        // -20.0 dBFS peak stereo 1 kHz sine: -0.691 + (-20.0) + 0.641 = -20.05 LUFS across all sample rates!
        std::cout << "  [info] BS.1770-5 @ " << fs << " Hz (-20dBFS peak stereo 1kHz): "
                  << m.integratedLufs << " LUFS, TP=" << m.truePeakDbtp << " dBTP\n";
        CHECK_NEAR(m.integratedLufs, -20.05, 0.10);
        CHECK_NEAR(m.momentaryLufs, -20.05, 0.10);
        CHECK_NEAR(m.truePeakDbtp, -20.0, 0.1);
        CHECK_NEAR(m.stereoCorrelation, 1.0, 0.02);
    }

    // Inter-sample True-Peak detection test
    {
        LoudnessMeter tpMeter;
        CHECK(tpMeter.configure(48000.0, 2));
        std::vector<float> isp(4096 * 2);
        for (std::size_t i = 0; i < 4096; ++i) {
            const float s = static_cast<float>(std::sin(0.5 * kPi * static_cast<double>(i) + 0.25 * kPi));
            isp[2 * i] = isp[2 * i + 1] = s;
        }
        tpMeter.processInterleaved(isp.data(), 4096);
        const auto m = tpMeter.metrics();
        CHECK_NEAR(m.samplePeakDbfs, -3.01, 0.05);
        CHECK(m.truePeakDbtp > -0.2);
    }

    // 2. WordLengthReducer: psychoacoustic shaping lowers in-band (2–5 kHz) noise floor vs unshaped TPDF
    {
        const std::size_t n = 16384;
        std::vector<float> input(n, 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
            input[i] = 0.001f * std::sin(static_cast<float>(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
        }

        auto measureInBandNoiseDb = [&](DitherMode dm, NoiseShapingMode nm) {
            WordLengthReducer r;
            r.configure(WordLengthConfig{16, dm, nm, 48000.0, 1, 12345ULL});
            std::vector<double> wErr(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(n)));
                wErr[i] = static_cast<double>(r.processSample(0, input[i]) - input[i]) * w;
            }
            FftDouble fft;
            fft.configure(n);
            FftDouble::Workspace ws;
            ws.prepare(n);
            std::vector<double> re(n / 2 + 1), im(n / 2 + 1);
            fft.forwardReal(wErr.data(), re.data(), im.data(), ws);
            const std::size_t kLo = static_cast<std::size_t>(2000.0 * static_cast<double>(n) / 48000.0);
            const std::size_t kHi = static_cast<std::size_t>(5000.0 * static_cast<double>(n) / 48000.0);
            double bandPower = 0.0;
            for (std::size_t k = kLo; k <= kHi; ++k) {
                bandPower += re[k] * re[k] + im[k] * im[k];
            }
            return 10.0 * std::log10(std::max(bandPower, 1e-24));
        };

        const double tpdfBand = measureInBandNoiseDb(DitherMode::Tpdf, NoiseShapingMode::None);
        const double fWeightBand = measureInBandNoiseDb(DitherMode::HighPassTpdf, NoiseShapingMode::FWeighted);
        const double eWeightBand = measureInBandNoiseDb(DitherMode::HighPassTpdf, NoiseShapingMode::EWeighted);
        std::cout << "  [info] Dither 2-5kHz noise energy (dB rel): TPDF=" << tpdfBand
                  << ", F-Weighted=" << fWeightBand << ", E-Weighted=" << eWeightBand << "\n";
        CHECK(fWeightBand < tpdfBand - 4.0);
        CHECK(eWeightBand < fWeightBand - 2.0);
    }

    // 3. Spatial utilities
    {
        std::array<float, 64> l{}, r{}, m{}, s{}, l2{}, r2{};
        for (std::size_t i = 0; i < 64; ++i) {
            l[i] = 0.7f * std::sin(0.2f * static_cast<float>(i));
            r[i] = -0.4f * std::cos(0.3f * static_cast<float>(i));
        }
        MidSideProcessor::encode(l.data(), r.data(), m.data(), s.data(), 64, MidSideNorm::EnergyPreserving);
        MidSideProcessor::decode(m.data(), s.data(), l2.data(), r2.data(), 64, MidSideNorm::EnergyPreserving);
        for (std::size_t i = 0; i < 64; ++i) {
            CHECK_NEAR(l2[i], l[i], 1e-5);
            CHECK_NEAR(r2[i], r[i], 1e-5);
        }

        BassMonoizer bm;
        bm.configure(48000.0, 150.0, LinkwitzRileyOrder::LR4, 0.0f);
        std::vector<float> bmL(8192), bmR(8192);
        for (std::size_t i = 0; i < 8192; ++i) {
            const float low = 0.5f * std::sin(static_cast<float>(kTwoPi * 60.0 * static_cast<double>(i) / 48000.0));
            const float high = 0.5f * std::sin(static_cast<float>(kTwoPi * 2000.0 * static_cast<double>(i) / 48000.0));
            bmL[i] = low + high;
            bmR[i] = -low - high;
        }
        bm.processStereo(bmL.data(), bmR.data(), 8192);
        std::vector<float> sideAfter(8192);
        for (std::size_t i = 0; i < 8192; ++i) sideAfter[i] = 0.5f * (bmL[i] - bmR[i]);
        CHECK(measureToneGainDb(sideAfter, 48000.0, 60.0, 2048) < -30.0);
        CHECK_NEAR(measureToneGainDb(sideAfter, 48000.0, 2000.0, 2048), 20.0 * std::log10(0.5), 0.25);

        for (float p : {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f}) {
            float gL = 0.0f, gR = 0.0f;
            ConstantPowerPanner::computeGains(p, PanLaw::ConstantPower3dB, gL, gR);
            CHECK_NEAR(gL * gL + gR * gR, 1.0, 1e-5);
        }

        HeadphoneCrossfeed cf;
        cf.configure(CrossfeedConfig{48000.0, 700.0, -6.0, 260.0, 1.0});
        std::vector<float> cfL(4096, 0.5f), cfR(4096, 0.5f);
        cf.processStereo(cfL.data(), cfR.data(), 4096);
        CHECK_NEAR(cfL.back(), 0.5, 0.01);
        CHECK_NEAR(cfR.back(), 0.5, 0.01);
    }
}

void testPhaseVocoderAndPitchShifter() {
    for (double speed : {0.75, 1.4}) {
        TimeStretcher ts;
        ts.configure(48000, 2, TimeStretchMode::PhaseVocoderHpss);
        ts.setSpeed(speed);
        const std::size_t inFrames = 24000;
        std::vector<float> in(inFrames * 2);
        for (std::size_t i = 0; i < inFrames; ++i) {
            const float s = 0.6f * std::sin(static_cast<float>(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
            in[2 * i] = s;
            in[2 * i + 1] = s;
        }
        ts.pushInterleaved(in.data(), inFrames);
        ts.flush();
        const std::size_t avail = ts.availableFrames();
        const std::size_t expected = static_cast<std::size_t>(std::llround(static_cast<double>(inFrames) / speed));
        CHECK(avail == expected);

        std::vector<float> out(avail * 2);
        CHECK(ts.popInterleaved(out.data(), avail) == avail);
        std::vector<float> outL(avail);
        for (std::size_t i = 0; i < avail; ++i) outL[i] = out[2 * i];
        const double domHz = findDominantFreqHz(outL, 48000.0);
        std::cout << "  [info] PhaseVocoderHpss speed=" << speed << " -> dominant=" << domHz << " Hz\n";
        CHECK_NEAR(domHz, 440.0, 12.0);
    }

    for (double semis : {7.0, -5.0}) {
        PitchShifter ps;
        PitchShiftConfig cfg;
        cfg.sampleRateHz = 48000;
        cfg.channels = 2;
        cfg.stretchMode = TimeStretchMode::PhaseVocoderHpss;
        cfg.preserveFormants = false;
        ps.configure(cfg);
        ps.setSemitones(semis);

        const std::size_t inFrames = 24000;
        std::vector<float> in(inFrames * 2);
        for (std::size_t i = 0; i < inFrames; ++i) {
            const float s = 0.6f * std::sin(static_cast<float>(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
            in[2 * i] = s;
            in[2 * i + 1] = s;
        }
        ps.pushInterleaved(in.data(), inFrames);
        ps.flush();
        const std::size_t avail = ps.availableFrames();
        CHECK(avail > inFrames * 8 / 10);

        std::vector<float> out(avail * 2);
        (void)ps.popInterleaved(out.data(), avail);
        std::vector<float> outL(avail);
        for (std::size_t i = 0; i < avail; ++i) outL[i] = out[2 * i];

        const double expectedHz = 440.0 * std::pow(2.0, semis / 12.0);
        const double domHz = findDominantFreqHz(outL, 48000.0);
        std::cout << "  [info] PitchShifter " << semis << " st -> dominant=" << domHz
                  << " Hz (expected " << expectedHz << " Hz)\n";
        CHECK_NEAR(domHz, expectedHz, 20.0);
    }

    {
        PitchShifter ps;
        PitchShiftConfig cfg;
        cfg.sampleRateHz = 48000;
        cfg.channels = 1;
        cfg.stretchMode = TimeStretchMode::PhaseVocoderHpss;
        cfg.preserveFormants = true;
        ps.configure(cfg);
        ps.setSemitones(5.0);

        std::vector<float> in(16384);
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = 0.4f * std::sin(static_cast<float>(kTwoPi * 220.0 * static_cast<double>(i) / 48000.0)) +
                    0.3f * std::sin(static_cast<float>(kTwoPi * 880.0 * static_cast<double>(i) / 48000.0));
        }
        ps.pushInterleaved(in.data(), in.size());
        ps.flush();
        const std::size_t avail = ps.availableFrames();
        CHECK(avail > 10000);
        std::vector<float> out(avail);
        (void)ps.popInterleaved(out.data(), avail);
        bool allFinite = true;
        for (float v : out) {
            if (!std::isfinite(v)) allFinite = false;
        }
        CHECK(allFinite);
    }
}

}  // namespace

int main() {
    std::cout << "Running Elite Scientific DSP Verification Suite...\n";
    testSimdParityAndCore();
    testFftAndStftAndSpectrum();
    testMatchedBiquadAndCrossovers();
    testMultirateAndSampleRateConverter();
    testPartitionedConvolverZeroLatency();
    testEqualizerV2AndDynamics();
    testLoudnessDitherAndSpatial();
    testPhaseVocoderAndPitchShifter();
    return audio_dsp::test::finishSuite("Elite Scientific DSP Suite");
}
