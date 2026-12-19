#include <audio_dsp/audio_dsp.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct BenchResult {
    std::string name;
    double msElapsed = 0.0;
    double mSamplesPerSec = 0.0;
    double realtimeCpuPct48kStereo = 0.0;
};

template <typename Fn>
BenchResult runBench(const std::string& name, std::size_t totalFrames, std::size_t channels, int iters, Fn&& fn) {
    fn();

    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = Clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double totalSamples = static_cast<double>(totalFrames * channels) * static_cast<double>(iters);
    const double msps = (totalSamples / secs) * 1e-6;
    const double audioDurationSecs = (static_cast<double>(totalFrames) * static_cast<double>(iters)) / 48000.0;
    const double rtPct = (secs / audioDurationSecs) * 100.0;

    return BenchResult{name, secs * 1000.0, msps, rtPct};
}

void printResult(const BenchResult& r) {
    std::cout << std::left << std::setw(44) << r.name
              << " | " << std::right << std::setw(8) << std::fixed << std::setprecision(2) << r.mSamplesPerSec << " MS/s"
              << " | " << std::setw(6) << std::fixed << std::setprecision(3) << r.realtimeCpuPct48kStereo << "% RT (48kHz stereo)"
              << "\n";
}

}  // namespace

int main() {
    using namespace audio_dsp;

    std::cout << "=== audio-dsp v0.2.0 Performance Benchmarks ===\n";
    std::cout << "Active SIMD level: " << simd::simdLevelName(simd::activeSimdLevel()) << "\n\n";

    constexpr std::size_t kFrames = 48000;
    std::vector<float> stereoSrc(kFrames * 2);
    std::vector<float> work(kFrames * 2);
    std::vector<float> vecA(4096), vecB(4096);
    for (std::size_t i = 0; i < kFrames; ++i) {
        const float s = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * static_cast<float>(i) / 48000.0f) +
                        0.3f * std::sin(2.0f * std::numbers::pi_v<float> * 3100.0f * static_cast<float>(i) / 48000.0f);
        stereoSrc[2 * i] = s;
        stereoSrc[2 * i + 1] = s * 0.85f;
    }
    for (std::size_t i = 0; i < vecA.size(); ++i) {
        vecA[i] = stereoSrc[i];
        vecB[i] = stereoSrc[i + 1];
    }

    // 1. SIMD dotProduct Scalar vs Active
    volatile float sink = 0.0f;
    simd::setForcedSimdLevel(simd::SimdLevel::Scalar);
    const auto rDotScalar = runBench("SIMD dotProduct (Scalar, N=4096)", 4096, 1, 20000, [&] {
        sink = simd::dotProduct(vecA.data(), vecB.data(), vecA.size());
    });
    simd::resetForcedSimdLevel();
    const auto rDotActive = runBench(
        std::string("SIMD dotProduct (") + simd::simdLevelName(simd::activeSimdLevel()) + ", N=4096)",
        4096, 1, 20000, [&] {
            sink = simd::dotProduct(vecA.data(), vecB.data(), vecA.size());
        });
    (void)sink;
    printResult(rDotScalar);
    printResult(rDotActive);
    std::cout << "  -> SIMD dotProduct speedup: " << std::fixed << std::setprecision(2)
              << (rDotActive.mSamplesPerSec / std::max(rDotScalar.mSamplesPerSec, 1e-6)) << "x\n\n";

    // 2. FFT 2048 float R2C + C2R: Scalar vs Active SIMD
    FftFloat fft2048;
    fft2048.configure(2048);
    FftFloat::Workspace ws2048;
    ws2048.prepare(2048);
    std::vector<float> fftTime(2048);
    std::vector<float> fftRe(1025), fftIm(1025);
    std::copy_n(vecA.begin(), 2048, fftTime.begin());

    simd::setForcedSimdLevel(simd::SimdLevel::Scalar);
    const auto rFftScalar = runBench("FFT R2C+C2R float Scalar (N=2048)", 2048, 1, 2000, [&] {
        fft2048.forwardReal(fftTime.data(), fftRe.data(), fftIm.data(), ws2048);
        fft2048.inverseReal(fftRe.data(), fftIm.data(), fftTime.data(), ws2048);
    });
    simd::resetForcedSimdLevel();
    const auto rFftActive = runBench(
        std::string("FFT R2C+C2R float ") + simd::simdLevelName(simd::activeSimdLevel()) + " (N=2048)",
        2048, 1, 2000, [&] {
            fft2048.forwardReal(fftTime.data(), fftRe.data(), fftIm.data(), ws2048);
            fft2048.inverseReal(fftRe.data(), fftIm.data(), fftTime.data(), ws2048);
        });
    printResult(rFftScalar);
    printResult(rFftActive);
    std::cout << "  -> SIMD FFT speedup: " << std::fixed << std::setprecision(2)
              << (rFftActive.mSamplesPerSec / std::max(rFftScalar.mSamplesPerSec, 1e-6)) << "x\n\n";

    // 3. Equalizer 10-band (ZeroLatencyMatched)
    Equalizer eq;
    eq.setSampleRate(48000.0);
    eq.setPhaseMode(EqPhaseMode::ZeroLatencyMatched);
    eq.setEnabled(true);
    for (size_t b = 0; b < 10; ++b) {
        eq.setBandGain(b, (b % 2 == 0) ? 2.5f : -2.0f);
    }
    printResult(runBench("Equalizer 10-band Matched (64-bit bus)", kFrames, 2, 10, [&] {
        work = stereoSrc;
        eq.processInterleavedStereo(work.data(), kFrames);
    }));

    // 4. Equalizer Linear-Phase FIR
    Equalizer eqLin;
    eqLin.setSampleRate(48000.0);
    eqLin.setPhaseMode(EqPhaseMode::LinearPhaseFir);
    eqLin.setEnabled(true);
    eqLin.setBandGain(2, 4.0f);
    eqLin.setBandGain(7, -3.0f);
    printResult(runBench("Equalizer Linear-Phase FIR (1024-tap)", kFrames, 2, 5, [&] {
        work = stereoSrc;
        eqLin.processInterleavedStereo(work.data(), kFrames);
    }));

    // 5. TruePeakLimiter v2
    TruePeakLimiter lim;
    lim.setSampleRate(48000.0);
    lim.setCeilingDb(-1.0);
    printResult(runBench("TruePeakLimiter v2 (8x SIMD ISP)", kFrames, 2, 10, [&] {
        work = stereoSrc;
        lim.processInterleavedStereo(work.data(), kFrames);
    }));

    // 6. LoudnessMeter BS.1770-5
    LoudnessMeter meter;
    meter.configure(48000.0, 2);
    printResult(runBench("LoudnessMeter ITU-R BS.1770-5 + 4x TP", kFrames, 2, 10, [&] {
        meter.processInterleaved(stereoSrc.data(), kFrames);
    }));

    // 7. SampleRateConverter 44.1k -> 48k High
    SampleRateConverter src;
    src.configure(44100.0, 48000.0, 2, ResamplerQuality::High);
    const std::size_t maxSrcOut = static_cast<std::size_t>(std::ceil(kFrames * src.ratio())) + 64;
    std::vector<float> srcOut(maxSrcOut * 2);
    printResult(runBench("SampleRateConverter 44.1->48k (High)", kFrames, 2, 5, [&] {
        (void)src.processInterleaved(stereoSrc.data(), kFrames, srcOut.data(), maxSrcOut);
    }));

    // 8. PartitionedConvolver (16384-sample stereo IR, 0-latency)
    PartitionedConvolver conv;
    std::vector<float> ir(16384, 0.0f);
    ir[0] = 1.0f;
    for (std::size_t i = 1; i < ir.size(); ++i) {
        ir[i] = 0.001f * std::exp(-static_cast<float>(i) / 3000.0f);
    }
    conv.loadImpulseResponse(ir.data(), ir.size(), 2, 256);
    printResult(runBench("PartitionedConvolver 16k IR (0-lat)", kFrames, 2, 5, [&] {
        work = stereoSrc;
        conv.processInterleavedStereo(work.data(), kFrames);
    }));

    // 9. TimeStretcher WSOLA vs PhaseVocoderHpss
    TimeStretcher tsWsola;
    tsWsola.configure(48000, 2, TimeStretchMode::Wsola);
    tsWsola.setSpeed(1.25);
    std::vector<float> tsOut(kFrames * 2);
    printResult(runBench("TimeStretcher WSOLA (SIMD NCC, 1.25x)", kFrames, 2, 3, [&] {
        tsWsola.reset();
        tsWsola.pushInterleaved(stereoSrc.data(), kFrames);
        tsWsola.flush();
        (void)tsWsola.popInterleaved(tsOut.data(), kFrames);
    }));

    TimeStretcher tsPv;
    tsPv.configure(48000, 2, TimeStretchMode::PhaseVocoderHpss);
    tsPv.setSpeed(1.25);
    printResult(runBench("TimeStretcher PhaseVocoderHpss (1.25x)", kFrames, 2, 3, [&] {
        tsPv.reset();
        tsPv.pushInterleaved(stereoSrc.data(), kFrames);
        tsPv.flush();
        (void)tsPv.popInterleaved(tsOut.data(), kFrames);
    }));

    // 10. WordLengthReducer 16-bit E-Weighted
    WordLengthReducer dither;
    dither.configure(WordLengthConfig{16, DitherMode::HighPassTpdf, NoiseShapingMode::EWeighted, 48000.0, 2, 42ULL});
    printResult(runBench("WordLengthReducer 16-bit E-Weighted", kFrames, 2, 10, [&] {
        dither.processInterleaved(stereoSrc.data(), work.data(), 2, kFrames);
    }));

    // 11. PartitionedConvolver 65536-tap (1.36s hall IR): Uniform vs Non-Uniform Gardner
    std::vector<float> longIr(65536, 0.0f);
    longIr[0] = 1.0f;
    for (std::size_t i = 1; i < longIr.size(); ++i) {
        longIr[i] = 0.0005f * std::exp(-static_cast<float>(i) / 14000.0f);
    }
    PartitionedConvolver convUniform64k, convGardner64k;
    convUniform64k.loadImpulseResponse(longIr.data(), longIr.size(), 2, 256, ConvolutionMode::Uniform);
    convGardner64k.loadImpulseResponse(longIr.data(), longIr.size(), 2, 256, ConvolutionMode::NonUniform);
    printResult(runBench("Convolver 65k IR Uniform (256-blk)", kFrames, 2, 3, [&] {
        work = stereoSrc;
        convUniform64k.processInterleavedStereo(work.data(), kFrames);
    }));
    printResult(runBench("Convolver 65k IR Gardner NonUniform", kFrames, 2, 3, [&] {
        work = stereoSrc;
        convGardner64k.processInterleavedStereo(work.data(), kFrames);
    }));

    // 12. Waveshaper ADAA2 + 2x Oversampling (Stereo)
    Waveshaper ws;
    WaveshaperConfig wcfg{};
    wcfg.sampleRateHz = 48000.0;
    wcfg.channels = 2;
    wcfg.curve = NonlinearCurve::Tanh;
    wcfg.antialias = AntialiasMode::Adaa2;
    wcfg.oversamplingFactor = 2;
    wcfg.driveDb = 12.0;
    ws.configure(wcfg);
    printResult(runBench("Waveshaper Tanh ADAA2 + 2x OS", kFrames, 2, 5, [&] {
        work = stereoSrc;
        ws.processInterleaved(work.data(), kFrames);
    }));

    // 13. AmbisonicRotator HOA Order 3 (16 channels planar)
    AmbisonicRotator hoaRot;
    hoaRot.configure(3, AmbisonicNorm::SN3D);
    hoaRot.setYawPitchRoll(0.5, 0.2, -0.3);
    AudioBuffer<float> hoaBuf;
    hoaBuf.resize(ChannelLayout::AmbisonicHoa3, kFrames);
    printResult(runBench("AmbisonicRotator HOA Order 3 (16ch)", kFrames, 16, 5, [&] {
        hoaRot.processPlanar(hoaBuf.planarView());
    }));

    // 14. BinauralRenderer (128-tap analytical HRTF + ITD)
    BinauralRenderer bin;
    bin.configureDefault(48000.0, 128);
    bin.setSourceDirection(0.8, 0.2);
    std::vector<float> monoIn(kFrames), binL(kFrames), binR(kFrames);
    for (std::size_t i = 0; i < kFrames; ++i) monoIn[i] = stereoSrc[2 * i];
    printResult(runBench("BinauralRenderer HRTF (128-tap)", kFrames, 2, 10, [&] {
        bin.processMonoToStereo(monoIn.data(), binL.data(), binR.data(), kFrames);
    }));

    // 15. 16-Channel Hadamard FDN Reverb (Stereo)
    Reverb rev;
    ReverbConfig rcfg{};
    rcfg.sampleRateHz = 48000.0;
    rev.configure(rcfg);
    printResult(runBench("Reverb 16-ch Hadamard FDN (Stereo)", kFrames, 2, 5, [&] {
        work = stereoSrc;
        rev.processInterleavedStereo(work.data(), kFrames);
    }));

    return 0;
}
