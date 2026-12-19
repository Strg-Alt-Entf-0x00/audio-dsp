#include <audio_dsp/crossover.h>
#include <audio_dsp/core.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

void DcBlocker::configure(double sampleRateHz, double cutoffHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0) {
        r_ = 0.9985;
        return;
    }
    const double fc = std::clamp(std::isfinite(cutoffHz) ? cutoffHz : 10.0, 0.5, sampleRateHz * 0.1);
    r_ = std::exp(-2.0 * std::numbers::pi * fc / sampleRateHz);
    reset();
}

void DcBlocker::reset() noexcept {
    x1_ = 0.0;
    y1_ = 0.0;
}

void DcBlocker::processBlock(float* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < frameCount; ++i) {
        samples[i] = processSample(samples[i]);
    }
}

void ButterworthFilter::configure(bool highPass, size_t order, double sampleRateHz, double cutoffHz) {
    const size_t clampedOrder = std::clamp<size_t>((order + 1) & ~size_t{1}, 2, kMaxSections * 2);
    sectionCount_ = clampedOrder / 2;
    const BiquadType type = highPass ? BiquadType::HighPass : BiquadType::LowPass;

    // Exact Butterworth pole Qs for even order N: Q_k = 1 / (2 * cos((2k + 1) * pi / (2N)))
    for (size_t k = 0; k < sectionCount_; ++k) {
        const double angle = (2.0 * static_cast<double>(k) + 1.0) * std::numbers::pi /
                             (2.0 * static_cast<double>(clampedOrder));
        const double q = 1.0 / (2.0 * std::cos(angle));
        sections_[k].configure(type, sampleRateHz, cutoffHz, q, 0.0, true, FilterTopology::ZdfSvf);
    }
    reset();
}

void ButterworthFilter::reset() noexcept {
    for (size_t i = 0; i < sectionCount_; ++i) {
        sections_[i].reset();
    }
}

double ButterworthFilter::processSampleDouble(double x) noexcept {
    double v = x;
    for (size_t i = 0; i < sectionCount_; ++i) {
        v = sections_[i].processSampleDouble(v);
    }
    return v;
}

void ButterworthFilter::processBlock(float* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < frameCount; ++i) {
        samples[i] = processSample(samples[i]);
    }
}

double ButterworthFilter::magnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept {
    double db = 0.0;
    for (size_t i = 0; i < sectionCount_; ++i) {
        db += sections_[i].magnitudeDbAt(frequencyHz, sampleRateHz);
    }
    return db;
}

void LinkwitzRileyCrossover::configure(
    LinkwitzRileyOrder order, double sampleRateHz, double crossoverHz) {
    // Linkwitz-Riley order 2*N = cascade of two identical N-th order Butterworth filters.
    // For LR2 (two 1st-order poles => one 2nd-order section with Q = 0.5),
    // LR4 (two 2nd-order Butterworth with Q = 1/sqrt(2)),
    // LR8 (two 4th-order Butterworth), LR12 (two 6th-order Butterworth).
    invertHigh_ = false;
    switch (order) {
        case LinkwitzRileyOrder::LR2: {
            cascadeSections_ = 1;
            invertHigh_ = true;
            lowFilters_[0].configure(BiquadType::LowPass, sampleRateHz, crossoverHz, 0.5, 0.0, true);
            highFilters_[0].configure(BiquadType::HighPass, sampleRateHz, crossoverHz, 0.5, 0.0, true);
            break;
        }
        case LinkwitzRileyOrder::LR4: {
            cascadeSections_ = 2;
            constexpr double kButterQ = std::numbers::sqrt2 * 0.5;
            for (size_t i = 0; i < 2; ++i) {
                lowFilters_[i].configure(BiquadType::LowPass, sampleRateHz, crossoverHz, kButterQ, 0.0, true);
                highFilters_[i].configure(BiquadType::HighPass, sampleRateHz, crossoverHz, kButterQ, 0.0, true);
            }
            break;
        }
        case LinkwitzRileyOrder::LR8: {
            cascadeSections_ = 4;
            // Two identical 4th-order Butterworths (Q1 = 1/(2*cos(pi/8)), Q2 = 1/(2*cos(3*pi/8)))
            const double q0 = 1.0 / (2.0 * std::cos(std::numbers::pi / 8.0));
            const double q1 = 1.0 / (2.0 * std::cos(3.0 * std::numbers::pi / 8.0));
            const std::array<double, 4> qs = {q0, q1, q0, q1};
            for (size_t i = 0; i < 4; ++i) {
                lowFilters_[i].configure(BiquadType::LowPass, sampleRateHz, crossoverHz, qs[i], 0.0, true);
                highFilters_[i].configure(BiquadType::HighPass, sampleRateHz, crossoverHz, qs[i], 0.0, true);
            }
            break;
        }
        case LinkwitzRileyOrder::LR12: {
            cascadeSections_ = 6;
            invertHigh_ = false;
            // Two identical 6th-order Butterworths (phase diff = 6*180 deg = 0 deg mod 360)
            const double q0 = 1.0 / (2.0 * std::cos(std::numbers::pi / 12.0));
            const double q1 = 1.0 / (2.0 * std::cos(3.0 * std::numbers::pi / 12.0));
            const double q2 = 1.0 / (2.0 * std::cos(5.0 * std::numbers::pi / 12.0));
            const std::array<double, 6> qs = {q0, q1, q2, q0, q1, q2};
            for (size_t i = 0; i < 6; ++i) {
                lowFilters_[i].configure(BiquadType::LowPass, sampleRateHz, crossoverHz, qs[i], 0.0, true);
                highFilters_[i].configure(BiquadType::HighPass, sampleRateHz, crossoverHz, qs[i], 0.0, true);
            }
            break;
        }
    }
    reset();
}

void LinkwitzRileyCrossover::reset() noexcept {
    for (size_t i = 0; i < cascadeSections_; ++i) {
        lowFilters_[i].reset();
        highFilters_[i].reset();
    }
}

void LinkwitzRileyCrossover::processBlock(
    const float* input, float* outLow, float* outHigh, size_t frameCount) noexcept {
    if (!input || !outLow || !outHigh || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < frameCount; ++i) {
        double lo = 0.0;
        double hi = 0.0;
        splitSample(static_cast<double>(input[i]), lo, hi);
        outLow[i] = static_cast<float>(lo);
        outHigh[i] = static_cast<float>(hi);
    }
}

double LinkwitzRileyCrossover::lowMagnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept {
    double db = 0.0;
    for (size_t i = 0; i < cascadeSections_; ++i) {
        db += lowFilters_[i].magnitudeDbAt(frequencyHz, sampleRateHz);
    }
    return db;
}

double LinkwitzRileyCrossover::highMagnitudeDbAt(double frequencyHz, double sampleRateHz) const noexcept {
    double db = 0.0;
    for (size_t i = 0; i < cascadeSections_; ++i) {
        db += highFilters_[i].magnitudeDbAt(frequencyHz, sampleRateHz);
    }
    return db;
}

} // namespace audio_dsp
