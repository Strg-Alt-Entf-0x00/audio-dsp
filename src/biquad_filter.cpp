#include <audio_dsp/biquad_filter.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

void BiquadFilter::configure(
    BiquadType type,
    double sampleRateHz,
    double frequencyHz,
    double q,
    double gainDb,
    bool immediate) {

    const auto setIdentity = [&](bool snap) {
        targetG_  = (g_ > 1e-6) ? g_ : 0.1;
        targetK_  = 1.4142135623730951;
        targetM0_ = 1.0;
        targetM1_ = 0.0;
        targetM2_ = 0.0;
        bypass_ = true;
        if (snap || !initialized_) {
            g_  = targetG_;
            k_  = targetK_;
            m0_ = targetM0_;
            m1_ = targetM1_;
            m2_ = targetM2_;
            a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
            a2_ = g_ * a1_;
            a3_ = g_ * a2_;
            slewing_ = false;
            initialized_ = true;
        } else {
            slewing_ = true;
        }
    };

    const bool knownType = type == BiquadType::Bypass || type == BiquadType::LowShelf ||
                           type == BiquadType::Peaking || type == BiquadType::HighShelf ||
                           type == BiquadType::LowPass || type == BiquadType::HighPass ||
                           type == BiquadType::Notch || type == BiquadType::BandPass;
    if (!knownType || type == BiquadType::Bypass ||
        !std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0 ||
        !std::isfinite(frequencyHz) || frequencyHz <= 1.0 ||
        !std::isfinite(q) || q <= 0.05 ||
        !std::isfinite(gainDb)) {
        setIdentity(immediate);
        return;
    }

    // ~4 ms smoothing time constant for click-free live slider modulation
    smoothAlpha_ = 1.0 - std::exp(-1.0 / std::max(1.0, 0.004 * sampleRateHz));

    const bool usesGain = (type == BiquadType::Peaking ||
                           type == BiquadType::LowShelf ||
                           type == BiquadType::HighShelf);
    const double clampedGain = std::clamp(gainDb, -24.0, 24.0);
    if (usesGain && std::abs(clampedGain) < 1e-4) {
        setIdentity(immediate);
        return;
    }

    // Clamp frequency safely below Nyquist to keep tan(pi*fc/fs) finite and stable.
    const double nyquist = sampleRateHz * 0.485;
    const double clampedFreq = std::clamp(frequencyHz, 5.0, nyquist);
    const double clampedQ = std::clamp(q, 0.1, 18.0);

    const double gBase = std::tan(std::numbers::pi * clampedFreq / sampleRateHz);
    const double A = std::pow(10.0, clampedGain / 40.0);

    double g = gBase;
    double k = 1.0 / clampedQ;
    double m0 = 1.0;
    double m1 = 0.0;
    double m2 = 0.0;

    switch (type) {
        case BiquadType::Peaking: {
            // Cytomic Bell / Peaking EQ (constant-Q symmetrical boost/cut)
            g = gBase;
            k = 1.0 / (clampedQ * A);
            m0 = 1.0;
            m1 = k * (A * A - 1.0);
            m2 = 0.0;
            break;
        }
        case BiquadType::LowShelf: {
            // Cytomic Low Shelf (Q = 1/sqrt(2) corresponds to classic S = 1.0 Butterworth shelf)
            const double shelfQ = (std::abs(clampedQ - 1.0) < 1e-3) ? std::numbers::sqrt2 * 0.5 : clampedQ;
            g = gBase / std::sqrt(A);
            k = 1.0 / shelfQ;
            m0 = 1.0;
            m1 = k * (A - 1.0);
            m2 = A * A - 1.0;
            break;
        }
        case BiquadType::HighShelf: {
            const double shelfQ = (std::abs(clampedQ - 1.0) < 1e-3) ? std::numbers::sqrt2 * 0.5 : clampedQ;
            g = gBase * std::sqrt(A);
            k = 1.0 / shelfQ;
            m0 = A * A;
            m1 = k * (1.0 - A) * A;
            m2 = 1.0 - A * A;
            break;
        }
        case BiquadType::LowPass: {
            g = gBase;
            k = 1.0 / clampedQ;
            m0 = 0.0;
            m1 = 0.0;
            m2 = 1.0;
            break;
        }
        case BiquadType::HighPass: {
            g = gBase;
            k = 1.0 / clampedQ;
            m0 = 1.0;
            m1 = -k;
            m2 = -1.0;
            break;
        }
        case BiquadType::Notch: {
            g = gBase;
            k = 1.0 / clampedQ;
            m0 = 1.0;
            m1 = -k;
            m2 = 0.0;
            break;
        }
        case BiquadType::BandPass: {
            g = gBase;
            k = 1.0 / clampedQ;
            m0 = 0.0;
            m1 = 1.0;
            m2 = 0.0;
            break;
        }
        case BiquadType::Bypass:
            break;
    }

    if (!std::isfinite(g) || !std::isfinite(k) || !std::isfinite(m0) || !std::isfinite(m1) || !std::isfinite(m2)) {
        setIdentity(true);
        return;
    }

    const bool wasBypassed = bypass_;
    targetG_  = g;
    targetK_  = k;
    targetM0_ = m0;
    targetM1_ = m1;
    targetM2_ = m2;
    bypass_ = false;

    if (immediate || !initialized_) {
        g_  = targetG_;
        k_  = targetK_;
        m0_ = targetM0_;
        m1_ = targetM1_;
        m2_ = targetM2_;
        a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
        a2_ = g_ * a1_;
        a3_ = g_ * a2_;
        slewing_ = false;
        initialized_ = true;
    } else {
        if (wasBypassed) {
            // Start smoothly from unity gain at the target cutoff so frequency doesn't sweep in from old corner
            g_  = targetG_;
            k_  = targetK_;
            m0_ = 1.0;
            m1_ = 0.0;
            m2_ = 0.0;
            a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
            a2_ = g_ * a1_;
            a3_ = g_ * a2_;
        }
        slewing_ = true;
    }
}

void BiquadFilter::reset() noexcept {
    ic1eq_ = 0.0;
    ic2eq_ = 0.0;
}

double BiquadFilter::magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept {
    if (bypass_ || !std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 ||
        sampleRateHz > 384000.0 || !std::isfinite(frequencyHz) ||
        frequencyHz <= 0.0 || frequencyHz >= sampleRateHz * 0.4999) {
        return 0.0;
    }

    // Exact frequency response on the unit circle via bilinear pre-warped variable j*Omega = j*tan(pi*f/fs):
    //   H(jW) = [ m0*(g^2 - W^2) + m2*g^2 + j*(m0*k + m1)*g*W ] / [ (g^2 - W^2) + j*(k*g*W) ]
    const double w = std::tan(std::numbers::pi * frequencyHz / sampleRateHz);
    const double g2 = targetG_ * targetG_;
    const double w2 = w * w;
    const double g2MinusW2 = g2 - w2;
    const double gw = targetG_ * w;

    const double numRe = targetM0_ * g2MinusW2 + targetM2_ * g2;
    const double numIm = (targetM0_ * targetK_ + targetM1_) * gw;
    const double denRe = g2MinusW2;
    const double denIm = targetK_ * gw;

    const double numMagSq = numRe * numRe + numIm * numIm;
    const double denMagSq = std::max(1e-24, denRe * denRe + denIm * denIm);
    const double magnitudeDb = 10.0 * std::log10(std::max(1e-24, numMagSq / denMagSq));
    return std::isfinite(magnitudeDb) ? magnitudeDb : 0.0;
}

} // namespace audio_dsp
