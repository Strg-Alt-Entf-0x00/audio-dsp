#include <audio_dsp/delay_line.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

bool FractionalDelayLine::prepare(size_t maxDelaySamples, DelayInterpolation interp) {
    if (maxDelaySamples == 0 || maxDelaySamples > (size_t{1} << 24)) {
        return false;
    }
    interp_ = interp;
    maxDelay_ = maxDelaySamples;
    // Extra guard samples for 4-point cubic/Lagrange stencils (need index + 2 and - 1)
    size_t cap = 8;
    while (cap < maxDelaySamples + 8) {
        cap <<= 1u;
    }
    buffer_.resize(cap);
    mask_ = cap - 1;
    reset();
    return true;
}

void FractionalDelayLine::reset() noexcept {
    buffer_.clear();
    writePos_ = 0;
    thiranPrevIn_ = 0.0;
    thiranPrevOut_ = 0.0;
}

void FractionalDelayLine::pushSample(float sample) noexcept {
    if (mask_ == 0) return;
    const double clean = std::clamp(static_cast<double>(math::sanitizeSample(sample)), -1e6, 1e6);
    writePos_ = (writePos_ + 1) & mask_;
    buffer_[writePos_] = clean;
}

float FractionalDelayLine::readSample(double delaySamples) noexcept {
    if (mask_ == 0) return 0.0f;
    const double maxD = static_cast<double>(maxDelay_);
    const double d = std::clamp(std::isfinite(delaySamples) ? delaySamples : 0.0, 0.0, maxD);

    switch (interp_) {
        case DelayInterpolation::Nearest: {
            const size_t intD = static_cast<size_t>(std::llround(d));
            return static_cast<float>(buffer_[(writePos_ - intD) & mask_]);
        }
        case DelayInterpolation::Linear: {
            const size_t i0 = static_cast<size_t>(std::floor(d));
            const double frac = d - static_cast<double>(i0);
            const double x0 = buffer_[(writePos_ - i0) & mask_];
            const double x1 = buffer_[(writePos_ - (i0 + 1)) & mask_];
            return static_cast<float>(x0 + frac * (x1 - x0));
        }
        case DelayInterpolation::Hermite3: {
            // 4-point Catmull-Rom / Hermite centered between x0 and x1; requires delay >= 1 for causal xm1
            if (d < 1.0) {
                const double x0 = buffer_[writePos_];
                const double x1 = buffer_[(writePos_ - 1) & mask_];
                return static_cast<float>(x0 + d * (x1 - x0));
            }
            const size_t i0 = static_cast<size_t>(std::floor(d));
            const double t = d - static_cast<double>(i0);
            const double xm1 = buffer_[(writePos_ - (i0 - 1)) & mask_];
            const double x0  = buffer_[(writePos_ - i0) & mask_];
            const double x1  = buffer_[(writePos_ - (i0 + 1)) & mask_];
            const double x2  = buffer_[(writePos_ - (i0 + 2)) & mask_];

            const double c0 = x0;
            const double c1 = 0.5 * (x1 - xm1);
            const double c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
            const double c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
            return static_cast<float>(((c3 * t + c2) * t + c1) * t + c0);
        }
        case DelayInterpolation::Lagrange3: {
            if (d < 1.0) {
                const double x0 = buffer_[writePos_];
                const double x1 = buffer_[(writePos_ - 1) & mask_];
                return static_cast<float>(x0 + d * (x1 - x0));
            }
            const size_t i0 = static_cast<size_t>(std::floor(d));
            const double t = d - static_cast<double>(i0);
            // Nodes at -1, 0, 1, 2
            const double ym1 = buffer_[(writePos_ - (i0 - 1)) & mask_];
            const double y0  = buffer_[(writePos_ - i0) & mask_];
            const double y1  = buffer_[(writePos_ - (i0 + 1)) & mask_];
            const double y2  = buffer_[(writePos_ - (i0 + 2)) & mask_];

            const double tm1 = t + 1.0;
            const double t0 = t;
            const double t1 = t - 1.0;
            const double t2 = t - 2.0;

            const double wm1 = -(t0 * t1 * t2) / 6.0;
            const double w0  =  (tm1 * t1 * t2) * 0.5;
            const double w1  = -(tm1 * t0 * t2) * 0.5;
            const double w2  =  (tm1 * t0 * t1) / 6.0;
            return static_cast<float>(wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2);
        }
        case DelayInterpolation::AllpassThiran1: {
            // Optimal 1st-order Thiran allpass operates in delta in [0.5, 1.5] to avoid pole near -1
            double intPart = std::floor(d);
            double frac = d - intPart;
            if (intPart >= 1.0 && frac < 0.5) {
                intPart -= 1.0;
                frac += 1.0;
            }
            const size_t i0 = static_cast<size_t>(std::max(0.0, intPart));
            const double x = buffer_[(writePos_ - i0) & mask_];
            const double a = (1.0 - frac) / (1.0 + frac);
            const double y = a * x + thiranPrevIn_ - a * thiranPrevOut_;
            thiranPrevIn_ = x;
            thiranPrevOut_ = (std::abs(y) < 1e-28) ? 0.0 : y;
            return static_cast<float>(thiranPrevOut_);
        }
    }
    return 0.0f;
}

float FractionalDelayLine::processSample(float input, double delaySamples) noexcept {
    pushSample(input);
    return readSample(delaySamples);
}

void FractionalDelayLine::processBlock(
    const float* input,
    float* output,
    size_t frameCount,
    double delaySamples) noexcept {
    if (!input || !output || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < frameCount; ++i) {
        output[i] = processSample(input[i], delaySamples);
    }
}

// ============================================================================
// MultitapDelay
// ============================================================================

bool MultitapDelay::prepare(double sampleRateHz, double maxDelayMs) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    if (!std::isfinite(maxDelayMs) || maxDelayMs < 1.0 || maxDelayMs > 30000.0) {
        return false;
    }
    sampleRateHz_ = sampleRateHz;
    maxDelayMs_ = maxDelayMs;
    const size_t maxSamples = static_cast<size_t>(std::ceil(sampleRateHz * maxDelayMs * 0.001)) + 8;
    if (!lineL_.prepare(maxSamples, DelayInterpolation::Lagrange3) ||
        !lineR_.prepare(maxSamples, DelayInterpolation::Lagrange3)) {
        return false;
    }
    setDampingHz(8000.0);
    reset();
    return true;
}

void MultitapDelay::reset() noexcept {
    lineL_.reset();
    lineR_.reset();
    dampStateL_ = 0.0;
    dampStateR_ = 0.0;
}

void MultitapDelay::setTap(size_t tapIndex, const DelayTap& tap) noexcept {
    if (tapIndex >= kMaxTaps) return;
    DelayTap clean = tap;
    clean.delayMs = std::clamp(std::isfinite(tap.delayMs) ? tap.delayMs : 0.0, 0.0, maxDelayMs_);
    clean.gain = std::clamp(std::isfinite(tap.gain) ? tap.gain : 0.0f, -2.0f, 2.0f);
    clean.pan = std::clamp(std::isfinite(tap.pan) ? tap.pan : 0.0f, -1.0f, 1.0f);
    taps_[tapIndex] = clean;
}

DelayTap MultitapDelay::tap(size_t tapIndex) const noexcept {
    if (tapIndex >= kMaxTaps) return DelayTap{};
    return taps_[tapIndex];
}

void MultitapDelay::setFeedback(float feedback) noexcept {
    feedback_ = std::clamp(std::isfinite(feedback) ? feedback : 0.0f, 0.0f, 0.95f);
}

void MultitapDelay::setDampingHz(double dampingHz) noexcept {
    const double fc = std::clamp(
        std::isfinite(dampingHz) ? dampingHz : 8000.0,
        100.0,
        sampleRateHz_ * 0.45);
    dampingAlpha_ = 1.0 - std::exp((-2.0 * std::numbers::pi * fc) / sampleRateHz_);
}

void MultitapDelay::setDryWetMix(float wetMix) noexcept {
    wetMix_ = std::clamp(std::isfinite(wetMix) ? wetMix : 0.5f, 0.0f, 1.0f);
}

void MultitapDelay::processStereo(float* left, float* right, size_t frameCount) noexcept {
    if (!left || !right || frameCount == 0 || lineL_.maxDelaySamples() == 0) return;
    ScopedNoDenormals noDenormals;

    const double msToSamples = sampleRateHz_ * 0.001;
    const double dry = 1.0 - static_cast<double>(wetMix_);
    const double wet = static_cast<double>(wetMix_);
    const double fb = static_cast<double>(feedback_);

    // Find longest enabled tap for feedback return
    double maxTapDelaySamples = 0.0;
    for (const auto& t : taps_) {
        if (t.enabled) {
            maxTapDelaySamples = std::max(maxTapDelaySamples, t.delayMs * msToSamples);
        }
    }

    for (size_t i = 0; i < frameCount; ++i) {
        const double inL = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double inR = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);

        const double fbL = (maxTapDelaySamples >= 1.0)
            ? static_cast<double>(lineL_.readSample(maxTapDelaySamples))
            : 0.0;
        const double fbR = (maxTapDelaySamples >= 1.0)
            ? static_cast<double>(lineR_.readSample(maxTapDelaySamples))
            : 0.0;

        dampStateL_ += dampingAlpha_ * (fbL - dampStateL_);
        dampStateR_ += dampingAlpha_ * (fbR - dampStateR_);

        lineL_.pushSample(static_cast<float>(inL + dampStateL_ * fb));
        lineR_.pushSample(static_cast<float>(inR + dampStateR_ * fb));

        double sumL = 0.0;
        double sumR = 0.0;
        for (const auto& t : taps_) {
            if (!t.enabled || std::abs(t.gain) < 1e-7f) continue;
            const double dSamp = t.delayMs * msToSamples;
            const double tapL = static_cast<double>(lineL_.readSample(dSamp));
            const double tapR = static_cast<double>(lineR_.readSample(dSamp));
            const double angle = (static_cast<double>(t.pan) + 1.0) * (0.25 * std::numbers::pi);
            const double gL = std::cos(angle) * std::numbers::sqrt2 * 0.5;
            const double gR = std::sin(angle) * std::numbers::sqrt2 * 0.5;
            // Preserve stereo spread when centered (pan=0 => gL=gR=0.5 -> 2x scale = 1.0)
            const double mono = 0.5 * (tapL + tapR);
            const double pAbs = std::abs(static_cast<double>(t.pan));
            const double sL = (1.0 - pAbs) * tapL + pAbs * (mono * 2.0 * gL);
            const double sR = (1.0 - pAbs) * tapR + pAbs * (mono * 2.0 * gR);
            sumL += sL * static_cast<double>(t.gain);
            sumR += sR * static_cast<double>(t.gain);
        }

        const double outL = dry * inL + wet * sumL;
        const double outR = dry * inR + wet * sumR;
        left[i] = std::isfinite(outL) ? static_cast<float>(std::clamp(outL, -1e6, 1e6)) : 0.0f;
        right[i] = std::isfinite(outR) ? static_cast<float>(std::clamp(outR, -1e6, 1e6)) : 0.0f;
    }
}

} // namespace audio_dsp
