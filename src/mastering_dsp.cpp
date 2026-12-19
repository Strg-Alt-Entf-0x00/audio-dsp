#include <audio_dsp/mastering_dsp.h>
#include <audio_dsp/core.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

void EllipticOversampler2x::reset() noexcept {
    upL_.reset();
    upR_.reset();
    downL_.reset();
    downR_.reset();
}

TruePeakLimiter::TruePeakLimiter() {
    // Design 8x 49-tap Kaiser-windowed sinc polyphase bank (beta = 5.0 => ~55 dB sidelobes,
    // < 0.01 dB passband droop even at 0.47*Fs near Nyquist)
    constexpr double kBeta = 5.0;
    const double invI0 = 1.0 / math::besselI0(kBeta);
    constexpr double kWindowRadius = static_cast<double>(kTruePeakFilterTaps) * 0.5;

    for (size_t phase = 0; phase < kOversamplingFactor; ++phase) {
        const double fractionalFrame =
            static_cast<double>(phase) / static_cast<double>(kOversamplingFactor);
        double coefficientSum = 0.0;
        for (size_t tap = 0; tap < kTruePeakFilterTaps; ++tap) {
            // Reversed tap ordering so contiguous oldest->newest history dots directly via SIMD
            const size_t logicalTap = kTruePeakFilterTaps - 1 - tap;
            const double distance = static_cast<double>(logicalTap) -
                                   static_cast<double>(kTruePeakGroupDelayFrames) +
                                   fractionalFrame;
            const double r = std::abs(distance) / kWindowRadius;
            const double window = (r < 1.0)
                ? math::besselI0(kBeta * std::sqrt(1.0 - r * r)) * invI0
                : 0.0;
            truePeakCoefficients_[phase][tap] = math::sinc(distance) * window;
            coefficientSum += truePeakCoefficients_[phase][tap];
        }
        if (std::abs(coefficientSum) > 1e-12) {
            for (double& coefficient : truePeakCoefficients_[phase]) {
                coefficient /= coefficientSum;
            }
        }
    }

    setSampleRate(48000.0);
    reset();
}

void TruePeakLimiter::updateTimeConstants(double sampleRateHz) noexcept {
    const LimiterStyle st = style_.load(std::memory_order_acquire);
    const double baseRelMs = std::clamp(releaseMs_.load(std::memory_order_acquire), 5.0, 1000.0);

    double fastMs = baseRelMs;
    double slowMs = baseRelMs * 4.0;
    if (st == LimiterStyle::Punchy) {
        fastMs = std::max(8.0, baseRelMs * 0.45);
        slowMs = std::max(60.0, baseRelMs * 3.0);
    } else if (st == LimiterStyle::BroadcastStrict) {
        fastMs = std::max(30.0, baseRelMs * 1.25);
        slowMs = std::max(120.0, baseRelMs * 5.0);
    }

    fastReleaseCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz * fastMs * 0.001));
    slowReleaseCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz * slowMs * 0.001));
}

void TruePeakLimiter::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return;
    }
    sampleRateHz_ = sampleRateHz;

    // Target 1.5 ms lookahead, strictly > detector group delay (24 frames)
    const size_t desired = static_cast<size_t>(std::round(sampleRateHz * 0.0015));
    const size_t minimumLookahead = kTruePeakGroupDelayFrames + 1;
    lookaheadFrames_ = std::clamp<size_t>(desired, minimumLookahead, kMaxLookaheadFrames - 1);

    // Smooth lookahead gain-attack ramp fits strictly inside spare lookahead margin
    const size_t spare = lookaheadFrames_ - kTruePeakGroupDelayFrames;
    const size_t targetAttack = static_cast<size_t>(std::round(sampleRateHz * 0.0004)); // ~0.4 ms smooth ramp
    attackSmoothLen_ = std::clamp<size_t>(targetAttack, 1, std::min(spare, kMaxAttackSmoothFrames));

    updateTimeConstants(sampleRateHz);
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
    ceilingDb_.store(std::clamp(ceilingDb, -12.0, -0.05), std::memory_order_release);
}

void TruePeakLimiter::setStyle(LimiterStyle style) noexcept {
    style_.store(style, std::memory_order_release);
}

void TruePeakLimiter::setReleaseMs(double releaseMs) noexcept {
    if (!std::isfinite(releaseMs)) return;
    releaseMs_.store(std::clamp(releaseMs, 5.0, 1000.0), std::memory_order_release);
}

void TruePeakLimiter::reset() noexcept {
    fastGain_ = 1.0;
    slowGain_ = 1.0;
    histL_.fill(0.0);
    histR_.fill(0.0);
    histPos_ = 0;
    gainSmoothRing_.fill(1.0);
    gainSmoothSum_ = static_cast<double>(attackSmoothLen_);
    gainSmoothPos_ = 0;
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

double TruePeakLimiter::estimateTruePeak8x(const double* contiguousHistory) const noexcept {
    // Phase 0 is exact integer sample at center tap (zero MACs required!)
    double peak = std::abs(contiguousHistory[kTruePeakGroupDelayFrames]);
    for (size_t phase = 1; phase < kOversamplingFactor; ++phase) {
        const double interpolated = simd::dotProduct(
            contiguousHistory, truePeakCoefficients_[phase].data(), kTruePeakFilterTaps);
        peak = std::max(peak, std::abs(interpolated));
    }
    return peak;
}

void TruePeakLimiter::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) {
        return;
    }

    ScopedNoDenormals noDenormals;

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

    updateTimeConstants(sampleRateHz_);
    const double ceilingLin = std::pow(10.0, ceilingDb_.load(std::memory_order_acquire) / 20.0);
    const size_t ringLen = lookaheadFrames_;
    const double invSmoothLen = 1.0 / static_cast<double>(attackSmoothLen_);
    double minGainBlock = 1.0;

    for (size_t f = 0; f < frameCount; ++f) {
        float inL = interleavedSamples[f * 2];
        float inR = interleavedSamples[f * 2 + 1];
        if (!std::isfinite(inL)) inL = 0.0f;
        if (!std::isfinite(inR)) inR = 0.0f;

        // O(1) double-mirrored ring write (zero 49-element shifts)
        const size_t hPos = histPos_;
        histL_[hPos] = static_cast<double>(inL);
        histL_[hPos + kTruePeakFilterTaps] = static_cast<double>(inL);
        histR_[hPos] = static_cast<double>(inR);
        histR_[hPos + kTruePeakFilterTaps] = static_cast<double>(inR);
        const double* winL = histL_.data() + hPos + 1;
        const double* winR = histR_.data() + hPos + 1;
        histPos_ = (hPos + 1 == kTruePeakFilterTaps) ? 0 : (hPos + 1);

        const double tpL = estimateTruePeak8x(winL);
        const double tpR = estimateTruePeak8x(winR);
        const double stereoTruePeak = std::max(tpL, tpR);

        // Read lookahead-delayed audio frame
        const float delayedL = delayL_[writePos_];
        const float delayedR = delayR_[writePos_];
        delayL_[writePos_] = inL;
        delayR_[writePos_] = inR;
        writePos_ = (writePos_ + 1 == ringLen) ? 0 : (writePos_ + 1);

        // Maintain O(1) amortized sliding window maximum over lookahead horizon
        while (peakCount_ > 0 &&
               peakIndices_[peakHead_] + static_cast<uint64_t>(ringLen) <= frameCounter_) {
            peakHead_ = (peakHead_ + 1 == kMaxLookaheadFrames) ? 0 : (peakHead_ + 1);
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

        // Dual-stage program-dependent release:
        // Fast stage handles brief transients; slow stage prevents pumping on sustained material.
        if (targetGain < fastGain_) {
            fastGain_ = targetGain;
        } else {
            fastGain_ += (targetGain - fastGain_) * fastReleaseCoeff_;
            if (fastGain_ > 0.99999 && targetGain >= 1.0) fastGain_ = 1.0;
        }

        // Slow stage tracks sustained attenuation gently (only engages on continuous limiting)
        if (targetGain < slowGain_) {
            slowGain_ += (targetGain - slowGain_) * (fastReleaseCoeff_ * 1.5);
        } else {
            slowGain_ += (targetGain - slowGain_) * slowReleaseCoeff_;
            if (slowGain_ > 0.99999 && targetGain >= 1.0) slowGain_ = 1.0;
        }

        const double combinedGain = std::min(fastGain_, slowGain_);

        // Smooth lookahead attack ramp via O(1) moving-average FIR over attackSmoothLen_ frames
        gainSmoothSum_ -= gainSmoothRing_[gainSmoothPos_];
        gainSmoothRing_[gainSmoothPos_] = combinedGain;
        gainSmoothSum_ += combinedGain;
        gainSmoothPos_ = (gainSmoothPos_ + 1 == attackSmoothLen_) ? 0 : (gainSmoothPos_ + 1);
        double appliedGain = std::clamp(gainSmoothSum_ * invSmoothLen, 0.0, 1.0);

        // Hard brickwall safety guarantee against extreme sample-step spikes
        const double sampleAbs = std::max(std::abs(static_cast<double>(delayedL)),
                                          std::abs(static_cast<double>(delayedR)));
        if (sampleAbs * appliedGain > ceilingLin && sampleAbs > 1e-12) {
            appliedGain = ceilingLin / sampleAbs;
            fastGain_ = std::min(fastGain_, appliedGain);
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
