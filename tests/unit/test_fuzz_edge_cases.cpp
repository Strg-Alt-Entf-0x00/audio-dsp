#include "test_runner.h"

#include <audio_dsp/audio_dsp.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using namespace audio_dsp;

namespace {

class FastRng {
public:
    explicit FastRng(std::uint64_t seed) : state_(seed) {}

    std::uint64_t nextU64() noexcept {
        std::uint64_t x = state_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state_ = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    double uniform(double lo, double hi) noexcept {
        const double u = static_cast<double>(nextU64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + u * (hi - lo);
    }

    float adversarialSample() noexcept {
        const std::uint64_t r = nextU64() % 20;
        switch (r) {
            case 0: return std::numeric_limits<float>::quiet_NaN();
            case 1: return std::numeric_limits<float>::infinity();
            case 2: return -std::numeric_limits<float>::infinity();
            case 3: return std::numeric_limits<float>::denorm_min();
            case 4: return -std::numeric_limits<float>::denorm_min();
            case 5: return 1e-40f;
            case 6: return -0.0f;
            case 7: return std::numeric_limits<float>::max();
            case 8: return -std::numeric_limits<float>::max();
            case 9: return 1e20f;
            default: return static_cast<float>(uniform(-4.0, 4.0));
        }
    }

private:
    std::uint64_t state_;
};

bool allFinite(const float* data, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

void fuzzBiquadAndCrossovers(FastRng& rng) {
    BiquadFilter bq;
    DcBlocker dc;
    ButterworthFilter bw;
    LinkwitzRileyCrossover lr;

    const BiquadType types[] = {
        BiquadType::LowPass, BiquadType::HighPass, BiquadType::BandPass,
        BiquadType::Notch, BiquadType::Peaking, BiquadType::LowShelf,
        BiquadType::HighShelf, BiquadType::AllPass, BiquadType::TiltShelf
    };
    const LinkwitzRileyOrder lrOrders[] = {
        LinkwitzRileyOrder::LR2, LinkwitzRileyOrder::LR4,
        LinkwitzRileyOrder::LR8, LinkwitzRileyOrder::LR12
    };

    for (int iter = 0; iter < 400; ++iter) {
        const double fs = (iter % 7 == 0) ? rng.adversarialSample() : rng.uniform(4000.0, 400000.0);
        const double freq = (iter % 9 == 0) ? rng.adversarialSample() : rng.uniform(-100.0, 250000.0);
        const double q = (iter % 11 == 0) ? rng.adversarialSample() : rng.uniform(-5.0, 50.0);
        const double gain = (iter % 13 == 0) ? rng.adversarialSample() : rng.uniform(-100.0, 100.0);

        bq.configure(types[iter % 9], fs, freq, q, gain, true,
                     (iter & 1) ? FilterTopology::MatchedAnalog : FilterTopology::ZdfSvf);

        std::vector<float> buf(37);
        for (float& v : buf) v = rng.adversarialSample();
        bq.processBlock(buf.data(), buf.size());
        CHECK(allFinite(buf.data(), buf.size()));

        dc.configure(fs, freq);
        bw.configure((iter & 1) != 0, static_cast<size_t>((iter % 6 + 1) * 2), fs, freq);
        lr.configure(lrOrders[iter % 4], fs, freq);

        for (std::size_t i = 0; i < 16; ++i) {
            const double x = static_cast<double>(rng.adversarialSample());
            const double d = dc.processSampleDouble(x);
            const double b = bw.processSampleDouble(x);
            double lo = 0.0, hi = 0.0;
            lr.splitSample(x, lo, hi);
            CHECK(std::isfinite(d) && std::isfinite(b) && std::isfinite(lo) && std::isfinite(hi));
        }
    }
}

void fuzzEqualizerLimiterAndDynamics(FastRng& rng) {
    Equalizer eq;
    TruePeakLimiter lim;
    Compressor comp;
    NoiseGateExpander gate;
    MultibandDynamics mb;
    LoudnessMeter meter;
    WordLengthReducer dither;
    BassMonoizer bm;
    HeadphoneCrossfeed cf;

    // Null / zero-frame boundary checks
    eq.processInterleavedStereo(nullptr, 0);
    eq.processInterleavedStereo(nullptr, 128);
    lim.processInterleavedStereo(nullptr, 0);
    comp.processInterleavedStereo(nullptr, 128);
    gate.processInterleavedStereo(nullptr, 128);
    mb.processInterleavedStereo(nullptr, 128);
    meter.processInterleaved(nullptr, 128);
    dither.processInterleaved(nullptr, nullptr, 2, 128);
    bm.processStereo(nullptr, nullptr, 128);
    cf.processStereo(nullptr, nullptr, 128);

    const std::size_t blockSizes[] = {1, 2, 3, 7, 13, 63, 64, 127, 257};
    const LinkwitzRileyOrder lrOrders[] = {
        LinkwitzRileyOrder::LR2, LinkwitzRileyOrder::LR4,
        LinkwitzRileyOrder::LR8, LinkwitzRileyOrder::LR12
    };

    for (int iter = 0; iter < 80; ++iter) {
        const double fs = (iter % 5 == 0) ? 8000.0
                        : (iter % 5 == 1 ? 44100.0
                        : (iter % 5 == 2 ? 48000.0
                        : (iter % 5 == 3 ? 96000.0 : 192000.0)));
        const std::size_t n = blockSizes[iter % 9];

        eq.setSampleRate(fs);
        eq.setEnabled(true);
        eq.setPhaseMode(static_cast<EqPhaseMode>(iter % 4));
        eq.setChannelRouting(static_cast<EqChannelRouting>(iter % 5));
        eq.setBandGain(static_cast<size_t>(iter % 10), static_cast<float>(rng.uniform(-30.0, 30.0)));
        eq.setPreampDb(static_cast<float>(rng.uniform(-30.0, 30.0)));

        lim.setSampleRate(fs);
        lim.setCeilingDb(rng.uniform(-24.0, 6.0));
        lim.setStyle(static_cast<LimiterStyle>(iter % 3));

        comp.setSampleRate(fs);
        CompressorParams cp;
        cp.thresholdDb = rng.uniform(-60.0, 0.0);
        cp.ratio = rng.uniform(0.5, 40.0);
        cp.kneeDb = rng.uniform(-5.0, 24.0);
        cp.topology = (iter & 1) ? CompressorTopology::FeedBack : CompressorTopology::FeedForward;
        cp.detection = (iter & 2) ? DetectionMode::Rms : DetectionMode::Peak;
        comp.setParams(cp);

        gate.setSampleRate(fs);
        GateParams gp;
        gp.thresholdDb = rng.uniform(-80.0, -5.0);
        gate.setParams(gp);

        mb.setSampleRate(fs);
        mb.setCrossovers(rng.uniform(50.0, 800.0), rng.uniform(1000.0, 12000.0));
        mb.setBandParams(0, cp);

        meter.configure(fs, 2);
        dither.configure(WordLengthConfig{
            8 + (iter % 17),
            static_cast<DitherMode>(iter % 4),
            static_cast<NoiseShapingMode>(iter % 4),
            fs, 2, rng.nextU64()
        });
        bm.configure(fs, rng.uniform(20.0, 500.0), lrOrders[iter % 4],
                     static_cast<float>(rng.uniform(-1.0, 3.0)));
        cf.configure(CrossfeedConfig{fs, rng.uniform(100.0, 5000.0), rng.uniform(-30.0, 5.0),
                                     rng.uniform(-10.0, 1500.0), rng.uniform(-1.0, 2.0)});

        std::vector<float> inter(n * 2);
        std::vector<float> l(n), r(n);
        for (std::size_t i = 0; i < n; ++i) {
            inter[2 * i] = l[i] = rng.adversarialSample();
            inter[2 * i + 1] = r[i] = rng.adversarialSample();
        }

        eq.processInterleavedStereo(inter.data(), n);
        CHECK(allFinite(inter.data(), n * 2));

        lim.processInterleavedStereo(inter.data(), n);
        CHECK(allFinite(inter.data(), n * 2));

        comp.processInterleavedStereo(inter.data(), n);
        CHECK(allFinite(inter.data(), n * 2));

        gate.processInterleavedStereo(inter.data(), n);
        CHECK(allFinite(inter.data(), n * 2));

        mb.processInterleavedStereo(inter.data(), n);
        CHECK(allFinite(inter.data(), n * 2));

        meter.processInterleaved(inter.data(), n);
        const auto m = meter.metrics();
        CHECK(std::isfinite(m.momentaryLufs) && std::isfinite(m.truePeakDbtp));

        dither.processInterleaved(inter.data(), inter.data(), 2, n);
        CHECK(allFinite(inter.data(), n * 2));

        bm.processStereo(l.data(), r.data(), n);
        CHECK(allFinite(l.data(), n) && allFinite(r.data(), n));

        cf.processStereo(l.data(), r.data(), n);
        CHECK(allFinite(l.data(), n) && allFinite(r.data(), n));
    }
}

void fuzzResamplerConvolverAndTimeStretch(FastRng& rng) {
    SampleRateConverter src;
    for (int iter = 0; iter < 30; ++iter) {
        const double inFs = rng.uniform(8000.0, 192000.0);
        const double outFs = rng.uniform(8000.0, 192000.0);
        const std::size_t ch = 1 + (iter % 4);
        CHECK(src.configure(inFs, outFs, ch, static_cast<ResamplerQuality>(iter % 3)));
        const std::size_t inN = 1 + (iter * 37 % 512);
        std::vector<float> in(inN * ch);
        for (float& v : in) v = rng.adversarialSample();
        const std::size_t maxOut =
            static_cast<std::size_t>(std::ceil(static_cast<double>(inN) * src.ratio())) + 64;
        std::vector<float> out(maxOut * ch, 0.0f);
        const std::size_t produced = src.processInterleaved(in.data(), inN, out.data(), maxOut);
        CHECK(produced <= maxOut);
        CHECK(allFinite(out.data(), produced * ch));
    }

    PartitionedConvolver conv;
    std::vector<std::vector<float>> irs(2, std::vector<float>(333));
    for (std::size_t i = 0; i < 333; ++i) {
        irs[0][i] = rng.adversarialSample();
        irs[1][i] = rng.adversarialSample();
    }
    CHECK(conv.loadMultiChannelImpulseResponse(irs, 64));
    std::vector<float> stereo(199 * 2);
    for (float& v : stereo) v = rng.adversarialSample();
    conv.processInterleavedStereo(stereo.data(), 199);
    CHECK(allFinite(stereo.data(), stereo.size()));

    for (TimeStretchMode mode : {TimeStretchMode::Wsola, TimeStretchMode::PhaseVocoderHpss}) {
        TimeStretcher ts;
        ts.configure(48000, 2, mode);
        for (int iter = 0; iter < 15; ++iter) {
            ts.setSpeed(rng.uniform(0.3, 2.5));
            const std::size_t n = 1 + (iter * 211 % 1024);
            std::vector<float> in(n * 2);
            for (float& v : in) v = rng.adversarialSample();
            ts.pushInterleaved(in.data(), n);
            const std::size_t avail = ts.availableFrames();
            if (avail > 0) {
                std::vector<float> out(avail * 2);
                const std::size_t got = ts.popInterleaved(out.data(), avail);
                CHECK(allFinite(out.data(), got * 2));
            }
        }
        ts.flush();
        const std::size_t rem = ts.availableFrames();
        std::vector<float> out(rem * 2);
        const std::size_t got = ts.popInterleaved(out.data(), rem);
        CHECK(allFinite(out.data(), got * 2));
    }
}

void testConcurrentThreadSafety() {
    Equalizer eq;
    eq.setSampleRate(48000.0);
    eq.setEnabled(true);
    std::atomic<bool> stop{false};

    std::thread audioThread([&] {
        std::vector<float> buf(256 * 2, 0.25f);
        for (int i = 0; i < 400; ++i) {
            eq.processInterleavedStereo(buf.data(), 256);
            CHECK(allFinite(buf.data(), 256 * 2));
        }
        stop.store(true, std::memory_order_release);
    });

    std::thread controlThread([&] {
        int iter = 0;
        while (!stop.load(std::memory_order_acquire)) {
            eq.setBandGain(static_cast<size_t>(iter % 10), static_cast<float>((iter % 13) - 6));
            eq.setPreampDb(static_cast<float>((iter % 7) - 3));
            eq.setPhaseMode((iter & 1) ? EqPhaseMode::ZeroLatencyMatched : EqPhaseMode::ZeroLatencyZdf);
            eq.setChannelRouting(static_cast<EqChannelRouting>(iter % 5));
            if (iter % 10 == 0) {
                AutoEqProfile prof;
                prof.name = "Concurrent";
                ParametricBand b;
                b.enabled = true;
                b.frequencyHz = 1000.0 + static_cast<double>((iter % 5) * 200);
                b.gainDb = -2.0;
                b.dynamic.enabled = ((iter / 10) % 2 == 0);
                prof.bands.push_back(b);
                eq.setParametricProfile(prof);
                eq.setParametricEnabled(true);
            }
            ++iter;
        }
    });

    audioThread.join();
    controlThread.join();

    SpectrumAnalyzer sa;
    sa.setSampleRate(48000.0);
    CHECK(sa.setFftSize(2048));
    std::atomic<bool> stopSa{false};

    std::thread producer([&] {
        std::vector<float> chunk(512 * 2, 0.3f);
        for (int i = 0; i < 300; ++i) {
            sa.pushInterleaved(chunk.data(), 512, 2);
        }
        stopSa.store(true, std::memory_order_release);
    });

    std::thread consumer([&] {
        while (!stopSa.load(std::memory_order_acquire)) {
            auto bands = sa.computeBands(32);
            auto rta = sa.computeOctaveBandsDb(3);
            const double corr = sa.stereoCorrelation();
            CHECK(bands.size() == 32);
            CHECK(!rta.empty());
            CHECK(std::isfinite(corr));
        }
    });

    producer.join();
    consumer.join();
}

void fuzzNewModulesAndSpatial3D(FastRng& rng) {
    FractionalDelayLine dl;
    CHECK(dl.prepare(256, DelayInterpolation::Lagrange3));
    MultitapDelay mt;
    CHECK(mt.prepare(48000.0, 200.0));
    LevelMeter lm;
    CHECK(lm.configure(48000.0, 6));
    HilbertTransform hilb;
    SpectralFeatureExtractor sfe;
    CHECK(sfe.configure(48000.0, 512));
    TransferFunctionAnalyzer tfa;
    CHECK(tfa.configure(48000.0, 512));
    Waveshaper ws;
    TransientShaper tsh;
    tsh.setSampleRate(48000.0);
    SpatialSourceProcessor ssp;
    CHECK(ssp.prepare(48000.0, 100.0));
    AmbisonicRotator rot;
    CHECK(rot.configure(3, AmbisonicNorm::SN3D));
    SpeakerPanner panner;
    CHECK(panner.configure(ChannelLayout::Atmos714, PanningAlgorithm::Vbap));
    CHECK(panner.configureAmbisonicDecoder(3, AmbisonicNorm::SN3D, true));
    BassManager bmgr;
    CHECK(bmgr.configure(48000.0, ChannelLayout::Surround51, 80.0));
    BinauralRenderer bin;
    CHECK(bin.configureDefault(48000.0, 128));
    Reverb rev;
    ReverbConfig rcfg{};
    rcfg.sampleRateHz = 48000.0;
    CHECK(rev.configure(rcfg));
    PartitionedConvolver convNU;
    std::vector<float> ir(2048);
    for (float& v : ir) v = rng.adversarialSample();
    CHECK(convNU.loadImpulseResponse(ir.data(), ir.size(), 2, 128, ConvolutionMode::NonUniform));

    for (int iter = 0; iter < 40; ++iter) {
        const size_t n = 1 + static_cast<size_t>((iter * 73) % 257);
        std::vector<float> mono(n), outA(n), outB(n), stereo(n * 2);
        for (size_t i = 0; i < n; ++i) {
            mono[i] = rng.adversarialSample();
            stereo[2 * i] = rng.adversarialSample();
            stereo[2 * i + 1] = rng.adversarialSample();
        }

        dl.setInterpolation(static_cast<DelayInterpolation>(iter % 5));
        dl.processBlock(mono.data(), outA.data(), n, rng.uniform(-50.0, 500.0));
        CHECK(allFinite(outA.data(), n));

        mt.setTap(static_cast<size_t>(iter % 16), DelayTap{rng.uniform(-10.0, 300.0), static_cast<float>(rng.uniform(-2.0, 2.0)), static_cast<float>(rng.uniform(-2.0, 2.0)), true});
        mt.setFeedback(static_cast<float>(rng.uniform(-2.0, 2.0)));
        outA = mono;
        outB = mono;
        mt.processStereo(outA.data(), outB.data(), n);
        CHECK(allFinite(outA.data(), n) && allFinite(outB.data(), n));

        WaveshaperConfig wcfg{};
        wcfg.sampleRateHz = 48000.0;
        wcfg.channels = 2;
        wcfg.curve = static_cast<NonlinearCurve>(iter % 6);
        wcfg.antialias = static_cast<AntialiasMode>(iter % 3);
        wcfg.oversamplingFactor = (iter % 3 == 0) ? 1 : ((iter % 3 == 1) ? 2 : 4);
        wcfg.driveDb = rng.uniform(-30.0, 40.0);
        wcfg.dcBlock = (iter & 1) != 0;
        CHECK(ws.configure(wcfg));
        std::vector<float> wsBuf = stereo;
        ws.processInterleaved(wsBuf.data(), n);
        CHECK(allFinite(wsBuf.data(), wsBuf.size()));

        TransientShaperParams tsp{};
        tsp.attackDb = rng.uniform(-24.0, 24.0);
        tsp.sustainDb = rng.uniform(-24.0, 24.0);
        tsh.setParams(tsp);
        std::vector<float> tsBuf = stereo;
        tsh.processInterleavedStereo(tsBuf.data(), n);
        CHECK(allFinite(tsBuf.data(), tsBuf.size()));

        std::vector<float> convBuf = stereo;
        convNU.processInterleavedStereo(convBuf.data(), n);
        CHECK(allFinite(convBuf.data(), convBuf.size()));

        hilb.computeEnvelope(mono.data(), outA.data(), n);
        CHECK(allFinite(outA.data(), n));
        hilb.processFrequencyShift(mono.data(), outB.data(), n, 48000.0, rng.uniform(-10000.0, 10000.0));
        CHECK(allFinite(outB.data(), n));

        SpatialSourceState ss{};
        ss.position = {rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0)};
        ss.enableDoppler = (iter & 1) != 0;
        ListenerState ls{};
        ls.orientation = Quat::fromYawPitchRoll(rng.uniform(-4.0, 4.0), rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0));
        outA = mono;
        ssp.processMono(outA.data(), n, ss, ls);
        CHECK(allFinite(outA.data(), n));

        bin.setWorldPose(ss.position, ls);
        bin.processMonoToStereo(mono.data(), outA.data(), outB.data(), n);
        CHECK(allFinite(outA.data(), n) && allFinite(outB.data(), n));

        rcfg.rt60LowSeconds = rng.uniform(0.01, 30.0);
        rcfg.rt60HighSeconds = rng.uniform(0.01, 30.0);
        rcfg.roomSize = rng.uniform(0.1, 4.0);
        rev.setParams(rcfg);
        std::vector<float> revBuf = stereo;
        rev.processInterleavedStereo(revBuf.data(), n);
        CHECK(allFinite(revBuf.data(), revBuf.size()));

        AudioBuffer<float> hoaBuf;
        hoaBuf.resize(ChannelLayout::AmbisonicHoa3, n);
        for (size_t c = 0; c < 16; ++c) {
            for (size_t i = 0; i < n; ++i) hoaBuf.channelData(c)[i] = rng.adversarialSample();
        }
        rot.setRotation(ls.orientation);
        rot.processPlanar(hoaBuf.planarView());
        for (size_t c = 0; c < 16; ++c) CHECK(allFinite(hoaBuf.channelData(c), n));

        AudioBuffer<float> spkOut;
        spkOut.resize(ChannelLayout::Atmos714, n);
        panner.decodeAmbisonics(hoaBuf.constPlanarView(), spkOut.planarView());
        for (size_t c = 0; c < 12; ++c) CHECK(allFinite(spkOut.channelData(c), n));

        AudioBuffer<float> surr51;
        surr51.resize(ChannelLayout::Surround51, n);
        for (size_t c = 0; c < 6; ++c) {
            for (size_t i = 0; i < n; ++i) surr51.channelData(c)[i] = rng.adversarialSample();
        }
        lm.processPlanar(surr51.constPlanarView());
        bmgr.processPlanar(surr51.planarView());
        for (size_t c = 0; c < 6; ++c) CHECK(allFinite(surr51.channelData(c), n));
    }

    // Spectral analysis / DistortionAnalyzer on adversarial buffers
    std::vector<float> advFrame(512);
    for (float& v : advFrame) v = rng.adversarialSample();
    const auto sf = sfe.analyzeFrame(advFrame.data());
    CHECK(std::isfinite(sf.spectralCentroidHz) && std::isfinite(sf.spectralFlatness));
    tfa.accumulateFrame(advFrame.data(), advFrame.data());
    std::vector<float> mDb(tfa.numBins()), ph(tfa.numBins()), coh(tfa.numBins());
    tfa.computeResults(mDb.data(), ph.data(), coh.data());
    CHECK(allFinite(mDb.data(), mDb.size()) && allFinite(coh.data(), coh.size()));
    const auto dm = DistortionAnalyzer::analyze(advFrame.data(), advFrame.size(), 48000.0);
    CHECK(std::isfinite(dm.thdDb) && std::isfinite(dm.snrDb));
}

}  // namespace

int main() {
    std::cout << "Running Deterministic Fuzz, Edge-Case & Concurrency Suite...\n";
    FastRng rng(0xDEADBEEF12345678ULL);
    fuzzBiquadAndCrossovers(rng);
    fuzzEqualizerLimiterAndDynamics(rng);
    fuzzResamplerConvolverAndTimeStretch(rng);
    fuzzNewModulesAndSpatial3D(rng);
    testConcurrentThreadSafety();
    return audio_dsp::test::finishSuite("Deterministic Fuzz & Concurrency Suite");
}
