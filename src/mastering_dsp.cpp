#include <audio_dsp/mastering_dsp.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

namespace {

double sinc(double x) noexcept {
    if (std::abs(x) < 1e-12) {
        return 1.0;
    }
    const double angle = std::numbers::pi * x;
    return std::sin(angle) / angle;
}

} // namespace

void EllipticOversampler2x::reset() noexcept {
    upL_.reset();
    upR_.reset();
    downL_.reset();
    downR_.reset();
}

TruePeakLimiter::TruePeakLimiter() {
    constexpr double kWindowRadius = static_cast<double>(kTruePeakFilterTaps) * 0.5;
    for (size_t phase = 0; phase < kOversamplingFactor; ++phase) {
        const double fractionalFrame =
            static_cast<double>(phase) / static_cast<double>(kOversamplingFactor);
        double coefficientSum = 0.0;
        for (size_t tap = 0; tap < kTruePeakFilterTaps; ++tap) {
            const double distance = static_cast<double>(tap) -
                                   static_cast<double>(kTruePeakGroupDelayFrames) +
                                   fractionalFrame;
            const double window = (std::abs(distance) < kWindowRadius)
                ? 0.5 * (1.0 + std::cos(std::numbers::pi * distance / kWindowRadius))
                : 0.0;
            truePeakCoefficients_[phase][tap] = sinc(distance) * window;
            coefficientSum += truePeakCoefficients_[phase][tap];
        }
        for (double& coefficient : truePeakCoefficients_[phase]) {
            coefficient /= coefficientSum;
        }
    }
    setSampleRate(48000.0);
    reset();
}

void TruePeakLimiter::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return;
    }
    // Target 1.5 ms, but keep at least one frame beyond the detector delay.
    const size_t desired = static_cast<size_t>(std::round(sampleRateHz * 0.0015));
    const size_t minimumLookahead = kTruePeakGroupDelayFrames + 1;
    lookaheadFrames_ = std::clamp<size_t>(desired, minimumLookahead, kMaxLookaheadFrames - 1);

    // Smooth 60 ms musical release.
    releaseCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz * 0.060));
    reset();
}

void TruePeakLimiter::setEnabled(bool enabled) noexcept {
    uint64_t state = enabledState_.load(std::memory_order_relaxed);
    while (((state & 1u) != 0) != enabled) {
        const uint64_t nextState = ((state & ~uint64_t{1}) + 2u) | (enabled ? 1u : 0u);
        if (enabledState_.compare_exchange_weak(
                state, nextState, std::memory_order_release, std::memory_order_relaxed)) {
            break;
        }
    }
    if (!enabled) {
        lastGainReductionDb_.store(0.0f, std::memory_order_relaxed);
    }
}

void TruePeakLimiter::setCeilingDb(double ceilingDb) noexcept {
    if (!std::isfinite(ceilingDb)) return;
    ceilingDb_.store(std::clamp(ceilingDb, -6.0, -0.05), std::memory_order_release);
}

void TruePeakLimiter::reset() noexcept {
    currentGain_ = 1.0;
    histL_.fill(0.0);
    histR_.fill(0.0);
    delayL_.fill(0.0f);
    delayR_.fill(0.0f);
    writePos_ = 0;
    peakIndices_.fill(0);
    peakValues_.fill(0.0);
    peakHead_ = 0;
    peakCount_ = 0;
    frameCounter_ = 0;
    lastGainReductionDb_.store(0.0f, std::memory_order_relaxed);
}

double TruePeakLimiter::estimateTruePeak8x(
    const std::array<double, kTruePeakFilterTaps>& history) const noexcept {
    double peak = 0.0;
    for (size_t phase = 0; phase < kOversamplingFactor; ++phase) {
        double interpolated = 0.0;
        for (size_t tap = 0; tap < kTruePeakFilterTaps; ++tap) {
            interpolated += history[tap] * truePeakCoefficients_[phase][tap];
        }
        peak = std::max(peak, std::abs(interpolated));
    }
    return peak;
}

void TruePeakLimiter::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) {
        return;
    }
    const uint64_t enabledState = enabledState_.load(std::memory_order_acquire);
    const uint64_t enabledGeneration = enabledState >> 1;
    if (enabledGeneration != processedEnabledGeneration_) {
        reset();
        processedEnabledGeneration_ = enabledGeneration;
    }
    if ((enabledState & 1u) == 0) {
        lastGainReductionDb_.store(0.0f, std::memory_order_relaxed);
        return;
    }

    const double ceilingLin = std::pow(10.0, ceilingDb_.load(std::memory_order_acquire) / 20.0);
    const size_t ringLen = lookaheadFrames_;
    double minGainBlock = 1.0;

    for (size_t f = 0; f < frameCount; ++f) {
        float inL = interleavedSamples[f * 2];
        float inR = interleavedSamples[f * 2 + 1];
        if (!std::isfinite(inL)) inL = 0.0f;
        if (!std::isfinite(inR)) inR = 0.0f;

        for (size_t i = kTruePeakFilterTaps - 1; i > 0; --i) {
            histL_[i] = histL_[i - 1];
            histR_[i] = histR_[i - 1];
        }
        histL_[0] = static_cast<double>(inL);
        histR_[0] = static_cast<double>(inR);

        const double tpL = estimateTruePeak8x(histL_);
        const double tpR = estimateTruePeak8x(histR_);
        const double stereoTruePeak = std::max(tpL, tpR);

        // Read delayed output frame (aligned with lookahead window)
        const float delayedL = delayL_[writePos_];
        const float delayedR = delayR_[writePos_];

        // Store incoming frame and its delayed inter-sample peak estimate.
        delayL_[writePos_] = inL;
        delayR_[writePos_] = inR;

        writePos_ = (writePos_ + 1) % ringLen;

        while (peakCount_ > 0 &&
               peakIndices_[peakHead_] + static_cast<uint64_t>(ringLen) <= frameCounter_) {
            peakHead_ = (peakHead_ + 1) % kMaxLookaheadFrames;
            --peakCount_;
        }

        while (peakCount_ > 0) {
            const size_t tail = (peakHead_ + peakCount_ - 1) % kMaxLookaheadFrames;
            if (peakValues_[tail] > stereoTruePeak) {
                break;
            }
            --peakCount_;
        }
        const size_t insertAt = (peakHead_ + peakCount_) % kMaxLookaheadFrames;
        peakIndices_[insertAt] = frameCounter_;
        peakValues_[insertAt] = stereoTruePeak;
        ++peakCount_;

        const double windowPeak = peakValues_[peakHead_];
        const double targetGain = (windowPeak > ceilingLin) ? (ceilingLin / windowPeak) : 1.0;
        if (targetGain < currentGain_) {
            currentGain_ = targetGain;
        } else {
            currentGain_ += (targetGain - currentGain_) * releaseCoeff_;
            if (currentGain_ > 0.99999 && targetGain >= 1.0) {
                currentGain_ = 1.0;
            }
        }

        // Guarantee hard brickwall safety against extreme step spikes
        const double sampleAbs = std::max(std::abs(static_cast<double>(delayedL)),
                                          std::abs(static_cast<double>(delayedR)));
        double appliedGain = currentGain_;
        if (sampleAbs * appliedGain > ceilingLin && sampleAbs > 1e-12) {
            appliedGain = ceilingLin / sampleAbs;
            currentGain_ = std::min(currentGain_, appliedGain);
        }

        minGainBlock = std::min(minGainBlock, appliedGain);

        interleavedSamples[f * 2]     = static_cast<float>(static_cast<double>(delayedL) * appliedGain);
        interleavedSamples[f * 2 + 1] = static_cast<float>(static_cast<double>(delayedR) * appliedGain);
        ++frameCounter_;
    }

    const float grDb = (minGainBlock < 0.9999)
        ? static_cast<float>(20.0 * std::log10(std::max(1e-6, minGainBlock)))
        : 0.0f;
    lastGainReductionDb_.store(grDb, std::memory_order_relaxed);
}

} // namespace audio_dsp
