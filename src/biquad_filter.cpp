#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/core.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

namespace {

struct MatchedCoeffs {
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;
};

/**
 * Computes impulse-invariant second-order poles for analog s^2 + (w0/Q)s + w0^2.
 */
void computeMatchedPoles(double w0, double q, double& a1, double& a2) noexcept {
    const double damping = 1.0 / (2.0 * q);
    if (damping <= 1.0) {
        a1 = -2.0 * std::exp(-damping * w0) * std::cos(std::sqrt(std::max(0.0, 1.0 - damping * damping)) * w0);
    } else {
        a1 = -2.0 * std::exp(-damping * w0) * std::cosh(std::sqrt(damping * damping - 1.0) * w0);
    }
    a2 = std::exp(-2.0 * damping * w0);
}

/**
 * Recovers minimum-phase b0, b1, b2 from squared-magnitude basis (B0, B1, B2)
 * where |B(e^{jw})|^2 = B0*phi0 + B1*phi1 + B2*phi2, phi1 = sin^2(w/2), phi0 = 1-phi1, phi2 = 4*phi0*phi1.
 */
bool solveNumeratorFromBasis(double B0, double B1, double B2, double& b0, double& b1, double& b2) noexcept {
    if (B0 < 0.0 || B1 < 0.0) return false;
    const double s0 = std::sqrt(B0);
    const double s1 = std::sqrt(B1);
    const double W = 0.5 * (s0 + s1);
    b1 = 0.5 * (s0 - s1);
    const double disc = W * W + B2;
    const double root = std::sqrt(std::max(0.0, disc));
    b0 = 0.5 * (W + root);
    b2 = W - b0;
    return std::isfinite(b0) && std::isfinite(b1) && std::isfinite(b2) && b0 > 1e-12;
}

/**
 * Exact analog-matched second-order filter design (Vicanek 2016 basis method)
 * eliminating bilinear frequency cramping near Nyquist at 1x sample rate.
 */
bool designMatchedBiquad(
    BiquadType type,
    double sampleRateHz,
    double frequencyHz,
    double q,
    double gainDb,
    MatchedCoeffs& out) noexcept {
    const double w0 = 2.0 * std::numbers::pi * frequencyHz / sampleRateHz;
    const double sHalf = std::sin(0.5 * w0);
    const double phi1 = sHalf * sHalf;
    const double phi0 = 1.0 - phi1;
    const double phi2 = 4.0 * phi0 * phi1;
    if (phi2 < 1e-15) return false;

    constexpr double kPi = std::numbers::pi;
    const double w0Sq = w0 * w0;
    const double piSq = kPi * kPi;

    auto invertFilter = [](MatchedCoeffs& c) noexcept -> bool {
        if (std::abs(c.b0) < 1e-12) return false;
        const double invB0 = 1.0 / c.b0;
        const double nb0 = invB0;
        const double nb1 = c.a1 * invB0;
        const double nb2 = c.a2 * invB0;
        const double na1 = c.b1 * invB0;
        const double na2 = c.b2 * invB0;
        c.b0 = nb0;
        c.b1 = nb1;
        c.b2 = nb2;
        c.a1 = na1;
        c.a2 = na2;
        return true;
    };

    switch (type) {
        case BiquadType::Peaking: {
            const bool isCut = (gainDb < 0.0);
            const double G = std::pow(10.0, std::abs(gainDb) / 20.0);
            const double sqrtG = std::sqrt(G);
            const double qDen = q * sqrtG; // Constant-Q symmetrical bell denominator
            computeMatchedPoles(w0, qDen, out.a1, out.a2);

            const double A0 = (1.0 + out.a1 + out.a2) * (1.0 + out.a1 + out.a2);
            const double A1 = (1.0 - out.a1 + out.a2) * (1.0 - out.a1 + out.a2);
            const double A2 = -4.0 * out.a2;

            // Exact analog peaking response at Nyquist (s = j*pi)
            const double diff = w0Sq - piSq;
            const double numNyq = diff * diff + (kPi * w0 * sqrtG / q) * (kPi * w0 * sqrtG / q);
            const double denNyq = diff * diff + (kPi * w0 / (q * sqrtG)) * (kPi * w0 / (q * sqrtG));
            const double R1 = numNyq / std::max(1e-24, denNyq);

            const double B0 = A0;
            const double B1 = R1 * A1;
            const double AatW0 = A0 * phi0 + A1 * phi1 + A2 * phi2;
            const double B2 = (G * G * AatW0 - B0 * phi0 - B1 * phi1) / phi2;

            if (!solveNumeratorFromBasis(B0, B1, B2, out.b0, out.b1, out.b2)) {
                return false;
            }
            if (isCut && !invertFilter(out)) {
                return false;
            }
            return true;
        }
        case BiquadType::LowPass: {
            computeMatchedPoles(w0, q, out.a1, out.a2);
            const double A0 = (1.0 + out.a1 + out.a2) * (1.0 + out.a1 + out.a2);
            const double A1 = (1.0 - out.a1 + out.a2) * (1.0 - out.a1 + out.a2);
            const double A2 = -4.0 * out.a2;

            const double diff = w0Sq - piSq;
            const double R1 = (w0Sq * w0Sq) / (diff * diff + (kPi * w0 / q) * (kPi * w0 / q));

            const double B0 = A0;
            const double B1 = R1 * A1;
            const double AatW0 = A0 * phi0 + A1 * phi1 + A2 * phi2;
            const double B2 = (q * q * AatW0 - B0 * phi0 - B1 * phi1) / phi2;
            return solveNumeratorFromBasis(B0, B1, B2, out.b0, out.b1, out.b2);
        }
        case BiquadType::HighPass: {
            computeMatchedPoles(w0, q, out.a1, out.a2);
            const double A0 = (1.0 + out.a1 + out.a2) * (1.0 + out.a1 + out.a2);
            const double A1 = (1.0 - out.a1 + out.a2) * (1.0 - out.a1 + out.a2);
            const double A2 = -4.0 * out.a2;

            const double diff = w0Sq - piSq;
            const double R1 = (piSq * piSq) / (diff * diff + (kPi * w0 / q) * (kPi * w0 / q));

            const double B0 = 0.0; // Exact DC zero
            const double B1 = R1 * A1;
            const double AatW0 = A0 * phi0 + A1 * phi1 + A2 * phi2;
            const double B2 = (q * q * AatW0 - B1 * phi1) / phi2;
            return solveNumeratorFromBasis(B0, B1, B2, out.b0, out.b1, out.b2);
        }
        case BiquadType::LowShelf: {
            const bool isCut = (gainDb < 0.0);
            const double G = std::pow(10.0, std::abs(gainDb) / 20.0);
            const double sqrtG = std::sqrt(G);
            const double shelfQ = std::max(0.1, q * (std::numbers::sqrt2 * 0.5));
            const double wPole = w0 / std::sqrt(sqrtG);
            computeMatchedPoles(wPole, shelfQ, out.a1, out.a2);

            const double A0 = (1.0 + out.a1 + out.a2) * (1.0 + out.a1 + out.a2);
            const double A1 = (1.0 - out.a1 + out.a2) * (1.0 - out.a1 + out.a2);
            const double A2 = -4.0 * out.a2;

            // Exact analog 2nd-order low shelf at Nyquist
            const double A = sqrtG;
            const double u = kPi / w0;
            const double u2 = u * u;
            const double nRe = A - u2;
            const double nIm = (std::sqrt(A) / shelfQ) * u;
            const double dRe = 1.0 - A * u2;
            const double dIm = (std::sqrt(A) / shelfQ) * u;
            const double R1 = (A * A * (nRe * nRe + nIm * nIm)) / std::max(1e-24, (dRe * dRe + dIm * dIm));

            const double B0 = G * G * A0;
            const double B1 = R1 * A1;
            const double AatW0 = A0 * phi0 + A1 * phi1 + A2 * phi2;
            // At w0, analog shelf magnitude is exactly sqrt(G) => |H(jw0)|^2 = G
            const double B2 = (G * AatW0 - B0 * phi0 - B1 * phi1) / phi2;
            if (!solveNumeratorFromBasis(B0, B1, B2, out.b0, out.b1, out.b2)) {
                return false;
            }
            if (isCut && !invertFilter(out)) {
                return false;
            }
            return true;
        }
        case BiquadType::HighShelf: {
            const bool isCut = (gainDb < 0.0);
            const double G = std::pow(10.0, std::abs(gainDb) / 20.0);
            const double sqrtG = std::sqrt(G);
            const double shelfQ = std::max(0.1, q * (std::numbers::sqrt2 * 0.5));
            const double wPole = std::min(kPi * 0.99, w0 * std::sqrt(sqrtG));
            computeMatchedPoles(wPole, shelfQ, out.a1, out.a2);

            const double A0 = (1.0 + out.a1 + out.a2) * (1.0 + out.a1 + out.a2);
            const double A1 = (1.0 - out.a1 + out.a2) * (1.0 - out.a1 + out.a2);
            const double A2 = -4.0 * out.a2;

            // Exact analog 2nd-order high shelf at Nyquist
            const double A = sqrtG;
            const double u = kPi / w0;
            const double u2 = u * u;
            const double nRe = 1.0 - A * u2;
            const double nIm = (std::sqrt(A) / shelfQ) * u;
            const double dRe = A - u2;
            const double dIm = (std::sqrt(A) / shelfQ) * u;
            const double R1 = (A * A * (nRe * nRe + nIm * nIm)) / std::max(1e-24, (dRe * dRe + dIm * dIm));

            const double B0 = A0;
            const double B1 = R1 * A1;
            const double AatW0 = A0 * phi0 + A1 * phi1 + A2 * phi2;
            const double B2 = (G * AatW0 - B0 * phi0 - B1 * phi1) / phi2;
            if (!solveNumeratorFromBasis(B0, B1, B2, out.b0, out.b1, out.b2)) {
                return false;
            }
            if (isCut && !invertFilter(out)) {
                return false;
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

void BiquadFilter::configure(
    BiquadType type,
    double sampleRateHz,
    double frequencyHz,
    double q,
    double gainDb,
    bool immediate,
    FilterTopology topology) {

    const auto setIdentity = [&](bool snap) {
        targetG_  = (g_ > 1e-6) ? g_ : 0.1;
        targetK_  = 1.4142135623730951;
        targetM0_ = 1.0;
        targetM1_ = 0.0;
        targetM2_ = 0.0;
        targetB0_ = 1.0;
        targetB1_ = 0.0;
        targetB2_ = 0.0;
        targetA1_ = 0.0;
        targetA2_ = 0.0;
        bypass_ = true;
        if (snap || !initialized_) {
            g_  = targetG_;
            k_  = targetK_;
            m0_ = targetM0_;
            m1_ = targetM1_;
            m2_ = targetM2_;
            b0_ = 1.0;
            b1_ = 0.0;
            b2_ = 0.0;
            if (topology_ == FilterTopology::MatchedAnalog) {
                a1_ = 0.0;
                a2_ = 0.0;
            } else {
                a1_ = 1.0 / (1.0 + g_ * (g_ + k_));
                a2_ = g_ * a1_;
                a3_ = g_ * a2_;
            }
            slewing_ = false;
            initialized_ = true;
        } else {
            slewing_ = true;
        }
    };

    const bool knownType = type == BiquadType::Bypass || type == BiquadType::LowShelf ||
                           type == BiquadType::Peaking || type == BiquadType::HighShelf ||
                           type == BiquadType::LowPass || type == BiquadType::HighPass ||
                           type == BiquadType::Notch || type == BiquadType::BandPass ||
                           type == BiquadType::AllPass || type == BiquadType::TiltShelf;
    if (!knownType || type == BiquadType::Bypass ||
        !std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0 ||
        !std::isfinite(frequencyHz) || frequencyHz <= 1.0 ||
        !std::isfinite(q) || q <= 0.05 ||
        !std::isfinite(gainDb)) {
        setIdentity(immediate);
        return;
    }

    smoothAlpha_ = 1.0 - std::exp(-1.0 / std::max(1.0, 0.004 * sampleRateHz));

    const bool usesGain = (type == BiquadType::Peaking ||
                           type == BiquadType::LowShelf ||
                           type == BiquadType::HighShelf ||
                           type == BiquadType::TiltShelf);
    const double clampedGain = std::clamp(gainDb, -24.0, 24.0);
    if (usesGain && std::abs(clampedGain) < 1e-4) {
        setIdentity(immediate);
        return;
    }

    const double nyquist = sampleRateHz * 0.485;
    const double clampedFreq = std::clamp(frequencyHz, 5.0, nyquist);
    const double clampedQ = std::clamp(q, 0.1, 18.0);

    // Try MatchedAnalog topology when requested and supported for this filter type
    if (topology == FilterTopology::MatchedAnalog) {
        MatchedCoeffs mc{};
        if (designMatchedBiquad(type, sampleRateHz, clampedFreq, clampedQ, clampedGain, mc)) {
            const bool topologyChanged = (topology_ != FilterTopology::MatchedAnalog);
            topology_ = FilterTopology::MatchedAnalog;
            const bool wasBypassed = bypass_;
            targetB0_ = mc.b0;
            targetB1_ = mc.b1;
            targetB2_ = mc.b2;
            targetA1_ = mc.a1;
            targetA2_ = mc.a2;
            bypass_ = false;
            if (immediate || !initialized_ || topologyChanged) {
                if (topologyChanged) reset();
                b0_ = targetB0_;
                b1_ = targetB1_;
                b2_ = targetB2_;
                a1_ = targetA1_;
                a2_ = targetA2_;
                slewing_ = false;
                initialized_ = true;
            } else {
                if (wasBypassed) {
                    b0_ = 1.0; b1_ = 0.0; b2_ = 0.0;
                    a1_ = 0.0; a2_ = 0.0;
                }
                slewing_ = true;
            }
            return;
        }
    }

    const bool topologyChanged = (topology_ != FilterTopology::ZdfSvf);
    topology_ = FilterTopology::ZdfSvf;

    const double gBase = std::tan(std::numbers::pi * clampedFreq / sampleRateHz);
    const double A = std::pow(10.0, clampedGain / 40.0);

    double g = gBase;
    double k = 1.0 / clampedQ;
    double m0 = 1.0;
    double m1 = 0.0;
    double m2 = 0.0;

    switch (type) {
        case BiquadType::Peaking: {
            g = gBase;
            k = 1.0 / (clampedQ * A);
            m0 = 1.0;
            m1 = k * (A * A - 1.0);
            m2 = 0.0;
            break;
        }
        case BiquadType::LowShelf: {
            // Smooth, continuous shelf-Q mapping: Q=1.0 maps to classic Butterworth shelf (1/sqrt(2)).
            const double shelfQ = std::max(0.1, clampedQ * (std::numbers::sqrt2 * 0.5));
            g = gBase / std::sqrt(A);
            k = 1.0 / shelfQ;
            m0 = 1.0;
            m1 = k * (A - 1.0);
            m2 = A * A - 1.0;
            break;
        }
        case BiquadType::HighShelf: {
            const double shelfQ = std::max(0.1, clampedQ * (std::numbers::sqrt2 * 0.5));
            g = gBase * std::sqrt(A);
            k = 1.0 / shelfQ;
            m0 = A * A;
            m1 = k * (1.0 - A) * A;
            m2 = 1.0 - A * A;
            break;
        }
        case BiquadType::TiltShelf: {
            // Exact symmetrical 2nd-order tilt around fc:
            // H_tilt(s) = (1 / A) * H_HighShelf(s; gain = A^2)
            // => |H(0)| = 1/A (-gainDb/2), |H(fc)| = 1.0 (0.000 dB), |H(Nyq)| = A (+gainDb/2).
            const double tiltA = std::pow(10.0, clampedGain / 40.0);
            const double shelfQ = std::max(0.1, clampedQ * (std::numbers::sqrt2 * 0.5));
            g = gBase * std::sqrt(tiltA);
            k = 1.0 / shelfQ;
            m0 = tiltA;
            m1 = k * (1.0 - tiltA);
            m2 = (1.0 / tiltA) - tiltA;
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
        case BiquadType::AllPass: {
            // H(s) = (s^2 - k*s + 1) / (s^2 + k*s + 1) => unit magnitude, 360-deg phase shift
            g = gBase;
            k = 1.0 / clampedQ;
            m0 = 1.0;
            m1 = -2.0 * k;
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

    if (immediate || !initialized_ || topologyChanged) {
        if (topologyChanged) reset();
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

void BiquadFilter::processBlock(float* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    if (bypass_ && !slewing_) {
        for (size_t i = 0; i < frameCount; ++i) {
            if (!std::isfinite(samples[i])) samples[i] = 0.0f;
        }
        return;
    }
    for (size_t i = 0; i < frameCount; ++i) {
        samples[i] = processSample(samples[i]);
    }
}

void BiquadFilter::processBlock(double* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    if (bypass_ && !slewing_) {
        for (size_t i = 0; i < frameCount; ++i) {
            if (!std::isfinite(samples[i])) samples[i] = 0.0;
        }
        return;
    }
    for (size_t i = 0; i < frameCount; ++i) {
        samples[i] = processSampleDouble(samples[i]);
    }
}

double BiquadFilter::magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept {
    if (bypass_ || !std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 ||
        sampleRateHz > 384000.0 || !std::isfinite(frequencyHz) ||
        frequencyHz <= 0.0 || frequencyHz >= sampleRateHz * 0.4999) {
        return 0.0;
    }

    if (topology_ == FilterTopology::MatchedAnalog) {
        const double w = 2.0 * std::numbers::pi * frequencyHz / sampleRateHz;
        const double s = std::sin(0.5 * w);
        const double phi1 = s * s;
        const double phi0 = 1.0 - phi1;
        const double phi2 = 4.0 * phi0 * phi1;

        const double B0 = (targetB0_ + targetB1_ + targetB2_) * (targetB0_ + targetB1_ + targetB2_);
        const double B1 = (targetB0_ - targetB1_ + targetB2_) * (targetB0_ - targetB1_ + targetB2_);
        const double B2 = -4.0 * targetB0_ * targetB2_;

        const double A0 = (1.0 + targetA1_ + targetA2_) * (1.0 + targetA1_ + targetA2_);
        const double A1 = (1.0 - targetA1_ + targetA2_) * (1.0 - targetA1_ + targetA2_);
        const double A2 = -4.0 * targetA2_;

        const double numSq = std::max(1e-24, B0 * phi0 + B1 * phi1 + B2 * phi2);
        const double denSq = std::max(1e-24, A0 * phi0 + A1 * phi1 + A2 * phi2);
        const double db = 10.0 * std::log10(numSq / denSq);
        return std::isfinite(db) ? db : 0.0;
    }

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
