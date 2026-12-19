#include "test_runner.h"

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/equalizer.h>
#include <audio_dsp/spectrum_analyzer.h>
#include <audio_dsp/time_stretcher.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace audio_dsp;

namespace {

double measureRms(const std::vector<float>& samples, size_t startIdx, size_t stride = 1) {
    double sumSq = 0.0;
    size_t count = 0;
    for (size_t i = startIdx; i < samples.size(); i += stride) {
        const double v = static_cast<double>(samples[i]);
        sumSq += v * v;
        ++count;
    }
    return count > 0 ? std::sqrt(sumSq / static_cast<double>(count)) : 0.0;
}

double sinc(double x) {
    if (std::abs(x) < 1e-12) {
        return 1.0;
    }
    const double angle = std::numbers::pi * x;
    return std::sin(angle) / angle;
}

double measureWindowedSincTruePeak(const std::vector<float>& interleavedStereo) {
    constexpr size_t kChannels = 2;
    constexpr size_t kOversample = 16;
    constexpr int kRadius = 24;
    constexpr int kTapCount = 2 * kRadius;
    constexpr int kFirstOffset = -kRadius + 1;
    const size_t frameCount = interleavedStereo.size() / kChannels;

    std::array<std::array<double, kTapCount>, kOversample> coefficients{};
    for (size_t phase = 0; phase < kOversample; ++phase) {
        const double fractionalFrame = static_cast<double>(phase) / static_cast<double>(kOversample);
        double coefficientSum = 0.0;
        for (int tap = 0; tap < kTapCount; ++tap) {
            const double distance = fractionalFrame - static_cast<double>(kFirstOffset + tap);
            const double window = (std::abs(distance) < static_cast<double>(kRadius))
                ? 0.5 * (1.0 + std::cos(std::numbers::pi * distance / static_cast<double>(kRadius)))
                : 0.0;
            coefficients[phase][static_cast<size_t>(tap)] = sinc(distance) * window;
            coefficientSum += coefficients[phase][static_cast<size_t>(tap)];
        }
        for (double& coefficient : coefficients[phase]) {
            coefficient /= coefficientSum;
        }
    }

    double peak = 0.0;
    for (size_t frame = static_cast<size_t>(kRadius);
         frame + static_cast<size_t>(kRadius) < frameCount;
         ++frame) {
        for (size_t phase = 0; phase < kOversample; ++phase) {
            for (size_t channel = 0; channel < kChannels; ++channel) {
                double interpolated = 0.0;
                for (int tap = 0; tap < kTapCount; ++tap) {
                    const size_t sampleFrame = static_cast<size_t>(
                        static_cast<int64_t>(frame) + kFirstOffset + tap);
                    interpolated += static_cast<double>(interleavedStereo[sampleFrame * kChannels + channel]) *
                                   coefficients[phase][static_cast<size_t>(tap)];
                }
                peak = std::max(peak, std::abs(interpolated));
            }
        }
    }
    return peak;
}

void testBiquadAccuracyAndHardening() {
    constexpr double kSr = 48000.0;
    constexpr double kFreq = 1000.0;
    constexpr size_t kFrames = 16384;

    BiquadFilter f;
    f.configure(BiquadType::Peaking, kSr, kFreq, 1.41, 6.0);
    CHECK(!f.isBypassed());
    CHECK_NEAR(f.magnitudeDbAt(kFreq, kSr), 6.0, 0.05);

    // Drive filter with 1 kHz sine and measure steady-state gain in dB
    std::vector<float> in(kFrames);
    std::vector<float> out(kFrames);
    for (size_t i = 0; i < kFrames; ++i) {
        in[i] = static_cast<float>(0.25 * std::sin(2.0 * std::numbers::pi * kFreq * static_cast<double>(i) / kSr));
        out[i] = f.processSample(in[i]);
    }
    const double rmsIn = measureRms(in, kFrames / 2);
    const double rmsOut = measureRms(out, kFrames / 2);
    const double measuredDb = 20.0 * std::log10(rmsOut / rmsIn);
    CHECK_NEAR(measuredDb, 6.0, 0.15);

    // LowShelf & HighShelf response sanity
    BiquadFilter lowShelf;
    lowShelf.configure(BiquadType::LowShelf, kSr, 100.0, 1.0, -6.0);
    CHECK(lowShelf.magnitudeDbAt(20.0, kSr) < -5.0);
    CHECK(std::abs(lowShelf.magnitudeDbAt(4000.0, kSr)) < 0.25);

    BiquadFilter highShelf;
    highShelf.configure(BiquadType::HighShelf, kSr, 8000.0, 1.0, 6.0);
    CHECK(highShelf.magnitudeDbAt(16000.0, kSr) > 4.5);
    CHECK(std::abs(highShelf.magnitudeDbAt(200.0, kSr)) < 0.25);

    // NaN / Inf sanitization & recovery
    const float nanOut = f.processSample(std::numeric_limits<float>::quiet_NaN());
    const float infOut = f.processSample(std::numeric_limits<float>::infinity());
    CHECK(std::isfinite(nanOut));
    CHECK(std::isfinite(infOut));
    const float postRecovery = f.processSample(0.25f);
    CHECK(std::isfinite(postRecovery));

    CHECK_NEAR(f.magnitudeDbAt(std::numeric_limits<double>::quiet_NaN(), kSr), 0.0, 0.0);
    CHECK_NEAR(f.magnitudeDbAt(1000.0, std::numeric_limits<double>::infinity()), 0.0, 0.0);

    BiquadFilter extreme;
    extreme.configure(BiquadType::HighShelf, kSr, 12000.0, 1.0, 24.0);
    float extremeOutput = 0.0f;
    for (int i = 0; i < 128; ++i) {
        extremeOutput = extreme.processSample(std::numeric_limits<float>::max());
        CHECK(std::isfinite(extremeOutput));
    }
    BiquadFilter invalidType;
    invalidType.configure(static_cast<BiquadType>(255), kSr, 1000.0, 1.0, 3.0);
    CHECK(invalidType.isBypassed());
}

void testAutoGainHighQPeakAccuracy() {
    Equalizer eq;
    eq.setSampleRate(48000.0);
    AutoEqProfile profile;
    profile.name = "High-Q headroom regression";
    profile.bands.push_back({true, BiquadType::Peaking, 1000.0, 12.0, 18.0});
    eq.setParametricProfile(profile);
    eq.setEnabled(true);
    CHECK_NEAR(eq.compositeMagnitudeDbAt(1000.0), 12.0, 0.05);
    eq.setPreampDb(-6.0f);
    eq.setAutoGain(true);

    CHECK_NEAR(eq.compositeMagnitudeDbAt(1000.0), 0.0, 0.15);
    CHECK_NEAR(eq.autoGainCompensationDb(), -6.0, 0.15);

    eq.setPreampDb(0.0f);
    CHECK_NEAR(eq.compositeMagnitudeDbAt(1000.0), 0.0, 0.15);
    CHECK_NEAR(eq.autoGainCompensationDb(), -12.0, 0.15);

    eq.setTruePeakLimiter(false);
    constexpr size_t kToneFrames = 16384;
    std::vector<float> compensatedTone(kToneFrames * 2);
    for (size_t frame = 0; frame < kToneFrames; ++frame) {
        const float sample = static_cast<float>(
            0.1 * std::sin(2.0 * std::numbers::pi * 1000.0 *
                           static_cast<double>(frame) / 48000.0));
        compensatedTone[frame * 2] = sample;
        compensatedTone[frame * 2 + 1] = sample;
    }
    const double inputRms = measureRms(compensatedTone, kToneFrames / 2);
    eq.processInterleavedStereo(compensatedTone.data(), kToneFrames);
    const double outputRms = measureRms(compensatedTone, kToneFrames / 2);
    CHECK_NEAR(20.0 * std::log10(outputRms / inputRms), 0.0, 0.15);

    for (double sampleRateHz : {8000.0, 44100.0, 48000.0, 96000.0, 192000.0, 384000.0}) {
        Equalizer rateEq;
        rateEq.setSampleRate(sampleRateHz);
        const double frequencyHz = sampleRateHz * 0.35;
        AutoEqProfile rateProfile;
        rateProfile.bands.push_back({true, BiquadType::Peaking, frequencyHz, 12.0, 18.0});
        rateEq.setParametricProfile(rateProfile);
        rateEq.setEnabled(true);
        rateEq.setAutoGain(true);

        CHECK_NEAR(rateEq.autoGainCompensationDb(), -12.0, 0.15);
        CHECK_NEAR(rateEq.compositeMagnitudeDbAt(frequencyHz), 0.0, 0.15);
    }

    for (BiquadType shelfType : {BiquadType::LowShelf, BiquadType::HighShelf}) {
        Equalizer shelfEq;
        shelfEq.setSampleRate(48000.0);
        const double frequencyHz = shelfType == BiquadType::LowShelf ? 31.0 : 10000.0;
        AutoEqProfile shelfProfile;
        shelfProfile.bands.push_back({true, shelfType, frequencyHz, 12.0, 1.0});
        shelfEq.setParametricProfile(shelfProfile);
        shelfEq.setEnabled(true);
        shelfEq.setAutoGain(true);

        const double peakFrequencyHz = shelfType == BiquadType::LowShelf ? 1.0 : 23000.0;
        CHECK_NEAR(shelfEq.autoGainCompensationDb(), -12.0, 0.15);
        CHECK_NEAR(shelfEq.compositeMagnitudeDbAt(peakFrequencyHz), 0.0, 0.15);
    }

    Equalizer rateChangeEq;
    rateChangeEq.setSampleRate(32000.0);
    rateChangeEq.setBandGain(9, 12.0f);
    rateChangeEq.setAutoGain(true);
    const float compensationAt32k = rateChangeEq.autoGainCompensationDb();
    rateChangeEq.setSampleRate(96000.0);
    CHECK(rateChangeEq.autoGainCompensationDb() < compensationAt32k - 2.0f);
}

void testLimiterAgainstWindowedSincReference() {
    constexpr double kSampleRateHz = 48000.0;
    constexpr size_t kFrameCount = 8192;
    constexpr double kCeilingDb = -1.0;
    std::vector<float> signal(kFrameCount * 2);

    std::mt19937 random(0xA0D510U);
    std::uniform_real_distribution<float> distribution(-0.9f, 0.9f);
    for (size_t frame = 0; frame < kFrameCount; ++frame) {
        const double n = static_cast<double>(frame);
        const float tone = static_cast<float>(
            0.82 * std::sin(2.0 * std::numbers::pi * 997.0 * n / kSampleRateHz) +
            0.31 * std::sin(2.0 * std::numbers::pi * 11317.0 * n / kSampleRateHz + 0.37) +
            0.17 * std::sin(2.0 * std::numbers::pi * 17903.0 * n / kSampleRateHz + 1.21));
        const float noise = distribution(random) * 0.35f;
        signal[frame * 2] = tone + noise;
        signal[frame * 2 + 1] = tone - noise;
    }

    const std::vector<float> unprocessedSignal = signal;
    TruePeakLimiter limiter;
    limiter.setSampleRate(kSampleRateHz);
    limiter.setCeilingDb(kCeilingDb);
    limiter.processInterleavedStereo(signal.data(), kFrameCount);

    const double measuredPeak = measureWindowedSincTruePeak(signal);
    CHECK_NEAR(20.0 * std::log10(measuredPeak), kCeilingDb, 0.1);
    CHECK(std::isfinite(measuredPeak));

    std::vector<float> chunkedSignal = unprocessedSignal;
    TruePeakLimiter chunkedLimiter;
    chunkedLimiter.setSampleRate(kSampleRateHz);
    chunkedLimiter.setCeilingDb(kCeilingDb);
    constexpr std::array<size_t, 5> kChunkSizes = {1, 17, 256, 31, 1024};
    size_t processedFrames = 0;
    size_t chunkIndex = 0;
    while (processedFrames < kFrameCount) {
        const size_t chunkFrames = std::min(
            kChunkSizes[chunkIndex % kChunkSizes.size()], kFrameCount - processedFrames);
        chunkedLimiter.processInterleavedStereo(
            chunkedSignal.data() + processedFrames * 2, chunkFrames);
        processedFrames += chunkFrames;
        ++chunkIndex;
    }
    CHECK(chunkedSignal == signal);

    for (double frequencyHz : {31.0, 997.0, 12000.0, 19000.0, 23500.0}) {
        std::vector<float> tone(kFrameCount * 2);
        for (size_t frame = 0; frame < kFrameCount; ++frame) {
            const double phase = 2.0 * std::numbers::pi * frequencyHz *
                                 static_cast<double>(frame) / kSampleRateHz + 0.23;
            const float sample = static_cast<float>(0.95 * std::sin(phase));
            tone[frame * 2] = sample;
            tone[frame * 2 + 1] = -sample;
        }

        TruePeakLimiter toneLimiter;
        toneLimiter.setSampleRate(kSampleRateHz);
        toneLimiter.setCeilingDb(kCeilingDb);
        toneLimiter.processInterleavedStereo(tone.data(), kFrameCount);
        const double tonePeak = measureWindowedSincTruePeak(tone);
        CHECK_NEAR(20.0 * std::log10(tonePeak), kCeilingDb, 0.1);
    }

    std::vector<float> impulse(kFrameCount * 2);
    impulse[(kFrameCount / 2) * 2] = 1.0f;
    impulse[(kFrameCount / 2) * 2 + 1] = 1.0f;
    TruePeakLimiter impulseLimiter;
    impulseLimiter.setSampleRate(kSampleRateHz);
    impulseLimiter.setCeilingDb(kCeilingDb);
    impulseLimiter.processInterleavedStereo(impulse.data(), kFrameCount);
    const double impulsePeak = measureWindowedSincTruePeak(impulse);
    CHECK_NEAR(20.0 * std::log10(impulsePeak), kCeilingDb, 0.1);

    for (double sampleRateHz : {8000.0, 384000.0}) {
        constexpr double kCyclesPerFrame = 0.47;
        std::vector<float> tone(kFrameCount * 2);
        for (size_t frame = 0; frame < kFrameCount; ++frame) {
            const double phase = 2.0 * std::numbers::pi * kCyclesPerFrame *
                                 static_cast<double>(frame) + 0.23;
            const float sample = static_cast<float>(0.95 * std::sin(phase));
            tone[frame * 2] = sample;
            tone[frame * 2 + 1] = sample;
        }

        TruePeakLimiter rateLimiter;
        rateLimiter.setSampleRate(sampleRateHz);
        rateLimiter.setCeilingDb(kCeilingDb);
        rateLimiter.processInterleavedStereo(tone.data(), kFrameCount);
        const double ratePeak = measureWindowedSincTruePeak(tone);
        if (sampleRateHz == 8000.0) {
            CHECK_NEAR(20.0 * std::log10(ratePeak), kCeilingDb, 0.1);
        } else {
            CHECK_NEAR(20.0 * std::log10(ratePeak),
                       kCeilingDb, 0.1);
        }
    }
}

void testHalfbandOversamplerPassbandAndImageRejection() {
    constexpr size_t kInputFrames = 24000;
    constexpr size_t kWarmupFrames = 2000;
    constexpr std::array<double, 6> kFrequencies = {0.01, 0.05, 0.10, 0.20, 0.30, 0.45};

    for (const double inputFrequency : kFrequencies) {
        EllipticOversampler2x oversampler;
        std::vector<float> output;
        output.reserve(kInputFrames * 2);

        for (size_t frame = 0; frame < kInputFrames; ++frame) {
            const float input = static_cast<float>(
                std::sin(2.0 * std::numbers::pi * inputFrequency * static_cast<double>(frame)));
            float left0 = 0.0f;
            float right0 = 0.0f;
            float left1 = 0.0f;
            float right1 = 0.0f;
            oversampler.upsampleFrame(input, input, left0, right0, left1, right1);
            output.push_back(left0);
            output.push_back(left1);
        }

        const size_t start = kWarmupFrames * 2;
        const size_t count = (kInputFrames - kWarmupFrames) * 2;
        const auto measureAmplitude = [&](double frequency) {
            double real = 0.0;
            double imaginary = 0.0;
            for (size_t i = 0; i < count; ++i) {
                const double phase = 2.0 * std::numbers::pi * frequency * static_cast<double>(i);
                const double sample = static_cast<double>(output[start + i]);
                real += sample * std::cos(phase);
                imaginary -= sample * std::sin(phase);
            }
            return 2.0 * std::hypot(real, imaginary) / static_cast<double>(count);
        };

        const double passbandDb = 20.0 * std::log10(measureAmplitude(inputFrequency / 2.0));
        const double imageDb = 20.0 * std::log10(measureAmplitude(0.5 - inputFrequency / 2.0));
        CHECK_NEAR(passbandDb, 0.0, 0.001);
        CHECK(imageDb < -99.0);
    }
}

void testLimiterEnableTransitionDoesNotReplayBufferedAudio() {
    constexpr size_t kFrameCount = 128;
    TruePeakLimiter limiter;
    limiter.setSampleRate(48000.0);

    std::vector<float> initial(kFrameCount * 2, 0.5f);
    limiter.processInterleavedStereo(initial.data(), kFrameCount);

    limiter.setEnabled(false);
    std::vector<float> bypass(16 * 2, 0.25f);
    const std::vector<float> originalBypass = bypass;
    limiter.processInterleavedStereo(bypass.data(), 16);
    CHECK(bypass == originalBypass);

    limiter.setEnabled(true);
    std::vector<float> resumed(kFrameCount * 2, 0.2f);
    limiter.processInterleavedStereo(resumed.data(), kFrameCount);
    CHECK_NEAR(resumed[0], 0.0, 0.0);
    CHECK_NEAR(resumed[1], 0.0, 0.0);
}

void testEqualizerBypassPresetsAndConcurrency() {
    Equalizer eq;
    eq.setSampleRate(48000.0);
    eq.setEnabled(false);

    // Disabled EQ must be bit-exact passthrough
    std::vector<float> buf(512 * 2);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<float>(std::sin(0.1 * static_cast<double>(i))) * 0.5f;
    }
    const std::vector<float> original = buf;
    eq.processInterleavedStereo(buf.data(), 512);
    CHECK(buf == original);

    Equalizer transitionEq;
    transitionEq.setSampleRate(48000.0);
    transitionEq.setEnabled(true);
    transitionEq.setTruePeakLimiter(true);
    std::vector<float> initial(128 * 2, 0.5f);
    transitionEq.processInterleavedStereo(initial.data(), 128);
    transitionEq.setEnabled(false);
    std::vector<float> bypass(16 * 2, 0.25f);
    transitionEq.processInterleavedStereo(bypass.data(), 16);
    CHECK_NEAR(bypass[0], 0.25, 0.0);
    transitionEq.setEnabled(true);
    std::vector<float> resumed(128 * 2, 0.2f);
    transitionEq.processInterleavedStereo(resumed.data(), 128);
    CHECK_NEAR(resumed[0], 0.0, 0.0);
    CHECK_NEAR(resumed[1], 0.0, 0.0);

    Equalizer filterTransitionEq;
    filterTransitionEq.setSampleRate(48000.0);
    filterTransitionEq.setOversampling2x(false);
    filterTransitionEq.setTruePeakLimiter(false);
    filterTransitionEq.setBandGain(5, 9.0f);
    filterTransitionEq.setEnabled(true);
    std::vector<float> filteredTone(512 * 2);
    for (size_t frame = 0; frame < 512; ++frame) {
        const float sample = static_cast<float>(
            0.5 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(frame) / 48000.0));
        filteredTone[frame * 2] = sample;
        filteredTone[frame * 2 + 1] = sample;
    }
    filterTransitionEq.processInterleavedStereo(filteredTone.data(), 512);
    filterTransitionEq.setEnabled(false);
    std::vector<float> silentBypass(16 * 2, 0.0f);
    filterTransitionEq.processInterleavedStereo(silentBypass.data(), 16);
    filterTransitionEq.setEnabled(true);
    std::vector<float> resumedSilence(128 * 2, 0.0f);
    filterTransitionEq.processInterleavedStereo(resumedSilence.data(), 128);
    CHECK_NEAR(resumedSilence[0], 0.0, 0.0);
    CHECK_NEAR(resumedSilence[1], 0.0, 0.0);

    // Verify built-in presets exist and apply cleanly (6 classic + 4 audiophile studio curves)
    const auto& presets = Equalizer::builtInPresets();
    CHECK(presets.size() >= 10);
    EqPreset electronic;
    CHECK(Equalizer::findBuiltInPreset("Electronic", electronic));
    EqPreset harman;
    CHECK(Equalizer::findBuiltInPreset("Harman Target", harman));
    eq.setAllGains(electronic.gainsDb);
    eq.setEnabled(true);
    CHECK(eq.compositeMagnitudeDbAt(62.0) > 2.5);
    CHECK(eq.compositeMagnitudeDbAt(8000.0) > 2.5);

    // Thread-safety stress: UI thread mutating gains while audio thread renders blocks
    std::atomic<bool> stopFlag{false};
    std::thread uiThread([&]() {
        for (int iter = 0; iter < 500; ++iter) {
            eq.setBandGain(static_cast<size_t>(iter % kEqBandCount), static_cast<float>((iter % 25) - 12));
            eq.setPreampDb(static_cast<float>((iter % 9) - 4));
        }
        stopFlag.store(true, std::memory_order_release);
    });

    std::vector<float> audioBlock(256 * 2, 0.1f);
    while (!stopFlag.load(std::memory_order_acquire)) {
        eq.processInterleavedStereo(audioBlock.data(), 256);
        for (float s : audioBlock) {
            CHECK(std::isfinite(s));
        }
    }
    uiThread.join();

    AutoEqProfile profile;
    profile.name = "Concurrent profile";
    profile.bands.push_back({true, BiquadType::Peaking, 1000.0, 3.0, 1.0});
    eq.setParametricProfile(profile);

    std::atomic<bool> stopAudio{false};
    std::thread audioThread([&]() {
        std::vector<float> block(128 * 2, 0.1f);
        while (!stopAudio.load(std::memory_order_acquire)) {
            eq.processInterleavedStereo(block.data(), 128);
        }
    });
    for (int iter = 0; iter < 500; ++iter) {
        profile.bands[0].gainDb = static_cast<double>((iter % 25) - 12);
        eq.setParametricProfile(profile);
        CHECK(std::isfinite(eq.compositeMagnitudeDbAt(1000.0)));
    }
    stopAudio.store(true, std::memory_order_release);
    audioThread.join();
}

void testMasteringEqualizerAndAutoEq() {
    constexpr double kSr = 44100.0;

    // 1. Extended ZDF-SVF filter types: LowPass, HighPass, Notch
    {
        BiquadFilter lp, hp, notch;
        lp.configure(BiquadType::LowPass, kSr, 1000.0, 0.7071, 0.0, true);
        CHECK(std::abs(lp.magnitudeDbAt(100.0, kSr)) < 0.05);
        CHECK(lp.magnitudeDbAt(10000.0, kSr) < -30.0);

        hp.configure(BiquadType::HighPass, kSr, 1000.0, 0.7071, 0.0, true);
        CHECK(hp.magnitudeDbAt(100.0, kSr) < -30.0);
        CHECK(std::abs(hp.magnitudeDbAt(10000.0, kSr)) < 0.05);

        notch.configure(BiquadType::Notch, kSr, 2000.0, 4.0, 0.0, true);
        CHECK(notch.magnitudeDbAt(2000.0, kSr) < -40.0);
        CHECK(std::abs(notch.magnitudeDbAt(200.0, kSr)) < 0.1);
    }

    // 2. Elliptic 2x oversampling: flat passband and accurate 16 kHz shelf
    {
        Equalizer eq;
        eq.setSampleRate(kSr);
        eq.setEnabled(true);
        eq.setTruePeakLimiter(false);
        eq.setOversampling2x(true);

        auto measureGain = [&](double freqHz) {
            constexpr size_t kN = 16384;
            std::vector<float> buf(kN * 2);
            double inSq = 0.0, outSq = 0.0;
            for (size_t i = 0; i < kN; ++i) {
                const float s = static_cast<float>(0.25 * std::sin(2.0 * std::numbers::pi * freqHz * static_cast<double>(i) / kSr));
                buf[i * 2] = s;
                buf[i * 2 + 1] = s;
                if (i >= kN / 2) inSq += static_cast<double>(s) * static_cast<double>(s);
            }
            eq.resetState();
            eq.processInterleavedStereo(buf.data(), kN);
            for (size_t i = kN / 2; i < kN; ++i) {
                outSq += static_cast<double>(buf[i * 2]) * static_cast<double>(buf[i * 2]);
            }
            return 10.0 * std::log10(outSq / inSq);
        };

        for (double f : {50.0, 1000.0, 10000.0, 16000.0, 19000.0, 19500.0}) {
            CHECK_NEAR(measureGain(f), 0.0, 0.02);
        }

        eq.setBandGain(9, 6.0f); // 16 kHz HighShelf +6 dB
        for (double f : {16000.0, 19000.0, 19500.0}) {
            CHECK_NEAR(measureGain(f), eq.compositeMagnitudeDbAt(f), 0.15);
        }
    }

    // 3. Auto-Gain Headroom Compensation & True-Peak Limiter (-0.3 dBTP)
    {
        Equalizer eq;
        eq.setSampleRate(48000.0);
        eq.setEnabled(true);
        eq.setBandGain(5, 10.0f); // +10 dB @ 1 kHz
        eq.setAutoGain(true);
        CHECK(eq.autoGainCompensationDb() < -9.0f);
        CHECK_NEAR(eq.compositeMagnitudeDbAt(1000.0), 0.0, 0.35);

        // Disable Auto-Gain & engage True-Peak Limiter under heavy +12 dB overdrive
        eq.setAutoGain(false);
        eq.setBandGain(5, 12.0f);
        eq.setTruePeakLimiter(true);
        std::vector<float> hot(8192 * 2);
        for (size_t i = 0; i < 8192; ++i) {
            const float s = static_cast<float>(0.6 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(i) / 48000.0));
            hot[i * 2] = s;
            hot[i * 2 + 1] = s;
        }
        eq.processInterleavedStereo(hot.data(), 8192);
        float maxPeak = 0.0f;
        for (float s : hot) {
            CHECK(std::isfinite(s));
            maxPeak = std::max(maxPeak, std::abs(s));
        }
        CHECK(maxPeak <= 0.967f); // <= -0.29 dBFS (-0.3 dBTP ceiling)
        CHECK(eq.limiterGainReductionDb() < -5.0f);

        // Verify limiter stays transparent (0 dB GR) on clean -12 dBFS signal
        eq.setBandGain(5, 0.0f);
        eq.resetState();
        std::vector<float> quiet(4096 * 2);
        for (size_t i = 0; i < 4096; ++i) {
            const float s = static_cast<float>(0.25 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(i) / 48000.0));
            quiet[i * 2] = s;
            quiet[i * 2 + 1] = s;
        }
        eq.processInterleavedStereo(quiet.data(), 4096);
        CHECK_NEAR(eq.limiterGainReductionDb(), 0.0f, 0.01f);
    }

    // 4. Clean-room AutoEq .txt parser, serialization round-trip & composite curve accuracy
    {
        const std::string sampleTxt =
            "\xEF\xBB\xBF"
            "# Name: Sennheiser HD 650 (Oratory1990)\r\n"
            "Preamp: -5,4 dB\r\n"
            "Filter 1: ON LSC Fc 105 Hz Gain 5.5 dB Q 0.71\r\n"
            "Filter 2: ON PK Fc 210 Hz Gain -2.4 dB Q 1.40\r\n"
            "Filter 3: OFF PK Fc 500 Hz Gain 6.0 dB Q 2.00\r\n"
            "Filter 4: ON HSC Fc 10000 Hz Gain 1.8 dB Q 0.70\r\n";

        AutoEqProfile prof;
        CHECK(Equalizer::parseAutoEqText(sampleTxt, "Fallback", prof));
        CHECK(prof.name == "Sennheiser HD 650 (Oratory1990)");
        CHECK_NEAR(prof.preampDb, -5.4f, 0.01f);
        CHECK(prof.bands.size() == 4);
        CHECK(prof.bands[0].type == BiquadType::LowShelf && prof.bands[0].enabled);
        CHECK(prof.bands[1].type == BiquadType::Peaking && prof.bands[1].enabled);
        CHECK(!prof.bands[2].enabled);
        CHECK(prof.bands[3].type == BiquadType::HighShelf && prof.bands[3].enabled);

        // Round-trip serialize -> re-parse
        const std::string serialized = Equalizer::serializeAutoEqText(prof);
        AutoEqProfile roundTrip;
        CHECK(Equalizer::parseAutoEqText(serialized, "X", roundTrip));
        CHECK(roundTrip.name == prof.name);
        CHECK(roundTrip.bands.size() == prof.bands.size());
        CHECK_NEAR(roundTrip.preampDb, prof.preampDb, 0.01f);

        AutoEqProfile unchanged;
        unchanged.name = "unchanged";
        CHECK(!Equalizer::parseAutoEqText("not an AutoEq profile", "Fallback", unchanged));
        CHECK(unchanged.name == "unchanged");
        CHECK(!Equalizer::parseAutoEqText(
            "Filter 1: ON PK Fc 100Hz Gain 1 dB Q 1", "Fallback", unchanged));
        CHECK(unchanged.name == "unchanged");

        Equalizer eq;
        eq.setSampleRate(48000.0);
        eq.setEnabled(true);
        eq.setParametricProfile(prof);
        CHECK(eq.isParametricEnabled());
        CHECK(eq.parametricBandCount() == 4);
        // At 210 Hz, preamp (-5.4) + -2.4 dB notch should pull well below -6 dB
        CHECK(eq.compositeMagnitudeDbAt(210.0) < -6.5);
        // At 30 Hz, preamp (-5.4) + +5.5 dB low shelf should sit near 0 dB
        CHECK_NEAR(eq.compositeMagnitudeDbAt(30.0), 0.0, 0.8);
    }
}

void testWsolaTimeStretcherPitchAndDuration() {
    constexpr int kSr = 48000;
    constexpr int kCh = 2;
    constexpr size_t kInputFrames = kSr * 2; // 2.0 seconds
    constexpr double kToneHz = 440.0;

    // Generate clean 2-second 440 Hz stereo sine wave (phase-locked L=R)
    std::vector<float> input(kInputFrames * kCh);
    for (size_t i = 0; i < kInputFrames; ++i) {
        const float s = static_cast<float>(0.6 * std::sin(2.0 * std::numbers::pi * kToneHz * static_cast<double>(i) / kSr));
        input[i * 2] = s;
        input[i * 2 + 1] = s * 0.5f; // verify stereo amplitude ratio preserved
    }

    // 1. Bit-exact 1.0x bypass
    {
        TimeStretcher ts;
        ts.configure(kSr, kCh);
        ts.setSpeed(1.0);
        CHECK(ts.isBypass());
        ts.pushInterleaved(input.data(), 4096);
        std::vector<float> out(4096 * kCh);
        const size_t popped = ts.popInterleaved(out.data(), 4096);
        CHECK(popped == 4096);
        bool exact = true;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] != input[i]) { exact = false; break; }
        }
        CHECK(exact);
    }

    // 2. Duration ratio & pitch preservation across 0.50x, 0.75x, 1.50x, 2.00x
    const double testSpeeds[] = {0.50, 0.75, 1.50, 2.00};
    for (double spd : testSpeeds) {
        TimeStretcher ts;
        ts.configure(kSr, kCh);
        ts.setSpeed(spd);
        CHECK(!ts.isBypass());

        std::vector<float> output;
        output.reserve(static_cast<size_t>(static_cast<double>(kInputFrames) / spd * 1.2) * kCh);
        std::vector<float> chunk(2048 * kCh);

        // Stream in realistic 1024-frame chunks
        for (size_t pos = 0; pos < kInputFrames; pos += 1024) {
            const size_t n = std::min<size_t>(1024, kInputFrames - pos);
            ts.pushInterleaved(input.data() + pos * kCh, n);
            while (ts.availableFrames() > 0) {
                const size_t got = ts.popInterleaved(chunk.data(), 2048);
                output.insert(output.end(), chunk.begin(), chunk.begin() + static_cast<ptrdiff_t>(got * kCh));
            }
        }
        ts.flush();
        while (ts.availableFrames() > 0) {
            const size_t got = ts.popInterleaved(chunk.data(), 2048);
            output.insert(output.end(), chunk.begin(), chunk.begin() + static_cast<ptrdiff_t>(got * kCh));
        }

        const size_t outFrames = output.size() / kCh;
        const double expectedFrames = static_cast<double>(kInputFrames) / spd;
        CHECK(outFrames == static_cast<size_t>(std::llround(expectedFrames)));

        // Verify no NaN/Inf and stereo L/R balance preserved (R ~= 0.5 * L)
        double maxStereoDiff = 0.0;
        for (size_t f = 0; f < outFrames; ++f) {
            const float l = output[f * 2];
            const float r = output[f * 2 + 1];
            CHECK(std::isfinite(l) && std::isfinite(r));
            maxStereoDiff = std::max(maxStereoDiff, std::abs(static_cast<double>(r) - 0.5 * static_cast<double>(l)));
        }
        CHECK(maxStereoDiff < 1e-4);
        CHECK(measureRms(output, (outFrames - 1024) * kCh, kCh) > 0.05);

        // Verify pitch is preserved at 440 Hz (not shifted to 440*spd!)
        SpectrumAnalyzer fft;
        fft.setSampleRate(kSr);
        const size_t midStart = (outFrames / 3);
        const size_t midLen = std::min<size_t>(4096, outFrames - midStart);
        fft.pushInterleaved(output.data() + midStart * kCh, midLen, kCh);
        const double peakHz = fft.dominantFrequencyHz();
        CHECK_NEAR(peakHz, kToneHz, 12.0);

        SpectrumAnalyzer tailFft;
        tailFft.setSampleRate(kSr);
        tailFft.pushInterleaved(output.data() + (outFrames - 4096) * kCh, 4096, kCh);
        CHECK_NEAR(tailFft.dominantFrequencyHz(), kToneHz, 20.0);
    }

    for (const size_t clipFrames : {12u, 24u, 128u, 480u, 960u, 2400u}) {
        for (const double speed : {0.50, 0.75, 1.50, 2.00}) {
            TimeStretcher ts;
            ts.configure(kSr, kCh);
            ts.setSpeed(speed);

            std::vector<float> clip(clipFrames * kCh);
            for (size_t frame = 0; frame < clipFrames; ++frame) {
                const float sample = static_cast<float>(
                    0.5 * std::sin(2.0 * std::numbers::pi * kToneHz * static_cast<double>(frame) / kSr));
                clip[frame * kCh] = sample;
                clip[frame * kCh + 1] = -sample;
            }
            ts.pushInterleaved(clip.data(), clipFrames);
            ts.flush();

            const size_t expectedFrames =
                static_cast<size_t>(std::llround(static_cast<double>(clipFrames) / speed));
            CHECK(ts.availableFrames() == expectedFrames);
            std::vector<float> output(expectedFrames * kCh);
            CHECK(ts.popInterleaved(output.data(), expectedFrames) == expectedFrames);
            for (const float sample : output) {
                CHECK(std::isfinite(sample));
            }
            if (clipFrames == 2400 && speed == 0.5) {
                SpectrumAnalyzer analyzer;
                analyzer.setSampleRate(kSr);
                const size_t analysisStart = (expectedFrames - 4096) / 2;
                analyzer.pushInterleaved(output.data() + analysisStart * kCh, 4096, kCh);
                CHECK_NEAR(analyzer.dominantFrequencyHz(), kToneHz, 35.0);
                for (size_t frame = 0; frame < expectedFrames; ++frame) {
                    CHECK_NEAR(output[frame * kCh + 1], -output[frame * kCh], 1e-5);
                }
            }
        }
    }

    {
        TimeStretcher ts;
        ts.configure(kSr, kCh);
        std::vector<float> clip(4800 * kCh, 0.1f);
        ts.setSpeed(0.5);
        ts.pushInterleaved(clip.data(), 4800);
        ts.setSpeed(1.5);
        ts.pushInterleaved(clip.data(), 4800);
        ts.flush();
        CHECK(ts.availableFrames() == 12800);
    }
}

void testSpectrumAnalyzer() {
    constexpr double kSr = 48000.0;
    SpectrumAnalyzer fft;
    fft.setSampleRate(kSr);
    CHECK_NEAR(fft.dominantFrequencyHz(), 0.0, 0.0);
    CHECK(fft.computeBands(0).empty());

    std::vector<float> tone(4096 * 2);
    for (size_t i = 0; i < 4096; ++i) {
        const float s = static_cast<float>(0.8 * std::sin(2.0 * std::numbers::pi * 2000.0 * static_cast<double>(i) / kSr));
        tone[i * 2] = s;
        tone[i * 2 + 1] = s;
    }

    fft.pushInterleaved(tone.data(), 4096, 2);
    CHECK_NEAR(fft.dominantFrequencyHz(), 2000.0, 15.0);

    const auto bands = fft.computeBands(48, 0.0f);
    CHECK(bands.size() == 48);
    float peakVal = 0.0f;
    for (float b : bands) {
        CHECK(std::isfinite(b) && b >= 0.0f && b <= 1.0f);
        peakVal = std::max(peakVal, b);
    }
    CHECK(peakVal > 0.35f);

    fft.reset();
    for (size_t i = 0; i < 4096; ++i) {
        tone[i * 2 + 1] = -tone[i * 2];
    }
    fft.pushInterleaved(tone.data(), 4096, 2);
    CHECK_NEAR(fft.dominantFrequencyHz(), 2000.0, 15.0);
    const auto oppositePhaseBands = fft.computeBands(48, 0.0f);
    CHECK(*std::max_element(oppositePhaseBands.begin(), oppositePhaseBands.end()) > 0.35f);
}

void testSpectrumAnalyzerConcurrentProducer() {
    SpectrumAnalyzer analyzer;
    analyzer.setSampleRate(48000.0);
    std::vector<float> block(256 * 2);
    for (size_t frame = 0; frame < 256; ++frame) {
        const float sample = static_cast<float>(
            0.5 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(frame) / 48000.0));
        block[frame * 2] = sample;
        block[frame * 2 + 1] = sample;
    }

    std::atomic<bool> done{false};
    std::thread producer([&]() {
        for (int i = 0; i < 400; ++i) {
            analyzer.pushInterleaved(block.data(), 256, 2);
        }
        done.store(true, std::memory_order_release);
    });

    do {
        const auto bands = analyzer.computeBands(48, std::numeric_limits<float>::quiet_NaN());
        CHECK(bands.size() == 48);
        for (const float band : bands) {
            CHECK(std::isfinite(band) && band >= 0.0f && band <= 1.0f);
        }
    } while (!done.load(std::memory_order_acquire));
    producer.join();
}

void testEqualizerNanInfSanitizationNoOversampling() {
    Equalizer eq;
    eq.setSampleRate(48000.0);
    eq.setOversampling2x(false);
    eq.setTruePeakLimiter(true);
    eq.setBandGain(2, 4.5f);
    eq.setEnabled(true);

    std::vector<float> buf(64 * 2, 0.25f);
    buf[4] = std::numeric_limits<float>::quiet_NaN();
    buf[5] = std::numeric_limits<float>::infinity();
    buf[6] = -std::numeric_limits<float>::infinity();
    buf[7] = std::numeric_limits<float>::quiet_NaN();

    eq.processInterleavedStereo(buf.data(), 64);
    for (float s : buf) {
        CHECK(std::isfinite(s));
    }

    // Subsequent clean audio block must stay finite and unpoisoned
    std::vector<float> clean(64 * 2, 0.2f);
    eq.processInterleavedStereo(clean.data(), 64);
    for (float s : clean) {
        CHECK(std::isfinite(s));
    }
}

} // namespace

int main() {
    testBiquadAccuracyAndHardening();
    testAutoGainHighQPeakAccuracy();
    testLimiterAgainstWindowedSincReference();
    testHalfbandOversamplerPassbandAndImageRejection();
    testLimiterEnableTransitionDoesNotReplayBufferedAudio();
    testEqualizerBypassPresetsAndConcurrency();
    testMasteringEqualizerAndAutoEq();
    testWsolaTimeStretcherPitchAndDuration();
    testSpectrumAnalyzer();
    testSpectrumAnalyzerConcurrentProducer();
    testEqualizerNanInfSanitizationNoOversampling();
    return audio_dsp::test::finishSuite("DSP & Native WSOLA Suite");
}
