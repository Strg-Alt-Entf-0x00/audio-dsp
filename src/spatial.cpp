#include "audio_dsp/spatial.h"

#include <algorithm>
#include <cmath>

#include "audio_dsp/core.h"

namespace audio_dsp {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

}  // namespace

void MidSideProcessor::encode(const float* left,
                              const float* right,
                              float* mid,
                              float* side,
                              std::size_t numFrames,
                              MidSideNorm norm) noexcept {
    if (!left || !right || !mid || !side || numFrames == 0) {
        return;
    }
    const double scale = (norm == MidSideNorm::EnergyPreserving) ? static_cast<double>(kInvSqrt2) : 0.5;
    for (std::size_t i = 0; i < numFrames; ++i) {
        const double l = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double r = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);
        mid[i] = static_cast<float>((l + r) * scale);
        side[i] = static_cast<float>((l - r) * scale);
    }
}

void MidSideProcessor::decode(const float* mid,
                              const float* side,
                              float* left,
                              float* right,
                              std::size_t numFrames,
                              MidSideNorm norm) noexcept {
    if (!mid || !side || !left || !right || numFrames == 0) {
        return;
    }
    const double scale = (norm == MidSideNorm::EnergyPreserving) ? static_cast<double>(kInvSqrt2) : 1.0;
    for (std::size_t i = 0; i < numFrames; ++i) {
        const double m = std::clamp(static_cast<double>(math::sanitizeSample(mid[i])), -1e6, 1e6);
        const double s = std::clamp(static_cast<double>(math::sanitizeSample(side[i])), -1e6, 1e6);
        left[i] = static_cast<float>((m + s) * scale);
        right[i] = static_cast<float>((m - s) * scale);
    }
}

void MidSideProcessor::processWidthStereo(float* left,
                                          float* right,
                                          std::size_t numFrames,
                                          float width,
                                          float midGainDb,
                                          float sideGainDb) noexcept {
    if (!left || !right || numFrames == 0) {
        return;
    }
    const double w = std::clamp(std::isfinite(width) ? static_cast<double>(width) : 1.0, 0.0, 4.0);
    const double mGain = math::dbToLinear(std::clamp(
        std::isfinite(midGainDb) ? static_cast<double>(midGainDb) : 0.0, -60.0, 24.0));
    const double sGain = math::dbToLinear(std::clamp(
        std::isfinite(sideGainDb) ? static_cast<double>(sideGainDb) : 0.0, -60.0, 24.0)) * w;

    for (std::size_t i = 0; i < numFrames; ++i) {
        const double l = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double r = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);
        const double m = 0.5 * (l + r) * mGain;
        const double s = 0.5 * (l - r) * sGain;
        left[i] = static_cast<float>(m + s);
        right[i] = static_cast<float>(m - s);
    }
}

// ============================================================================
// BassMonoizer
// ============================================================================

BassMonoizer::BassMonoizer() {
    configure(48000.0, 120.0, LinkwitzRileyOrder::LR4, 0.0f);
}

void BassMonoizer::configure(double sampleRate,
                             double crossoverHz,
                             LinkwitzRileyOrder order,
                             float lowBandWidth) {
    sampleRate_ = std::clamp(std::isfinite(sampleRate) ? sampleRate : 48000.0, 8000.0, 384000.0);
    crossoverHz_ = std::clamp(std::isfinite(crossoverHz) ? crossoverHz : 120.0,
                              20.0, std::min(1000.0, sampleRate_ * 0.4));
    order_ = order;
    lowBandWidth_ = std::clamp(std::isfinite(lowBandWidth) ? lowBandWidth : 0.0f, 0.0f, 2.0f);
    crossoverL_.configure(order_, sampleRate_, crossoverHz_);
    crossoverR_.configure(order_, sampleRate_, crossoverHz_);
}

void BassMonoizer::setLowBandWidth(float width) noexcept {
    lowBandWidth_ = std::clamp(std::isfinite(width) ? width : 0.0f, 0.0f, 2.0f);
}

void BassMonoizer::reset() noexcept {
    crossoverL_.reset();
    crossoverR_.reset();
}

void BassMonoizer::processStereo(float* left, float* right, std::size_t numFrames) noexcept {
    if (!left || !right || numFrames == 0) {
        return;
    }
    ScopedNoDenormals noDenormals;
    const double w = static_cast<double>(lowBandWidth_);
    for (std::size_t i = 0; i < numFrames; ++i) {
        const double lIn = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double rIn = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);

        double loL = 0.0, hiL = 0.0;
        double loR = 0.0, hiR = 0.0;
        crossoverL_.splitSample(lIn, loL, hiL);
        crossoverR_.splitSample(rIn, loR, hiR);

        const double loMid = 0.5 * (loL + loR);
        const double loSide = 0.5 * (loL - loR) * w;

        const double outL = loMid + loSide + hiL;
        const double outR = loMid - loSide + hiR;
        left[i] = std::isfinite(outL) ? static_cast<float>(std::clamp(outL, -1e6, 1e6)) : 0.0f;
        right[i] = std::isfinite(outR) ? static_cast<float>(std::clamp(outR, -1e6, 1e6)) : 0.0f;
    }
}

// ============================================================================
// ConstantPowerPanner
// ============================================================================

void ConstantPowerPanner::computeGains(float pan, PanLaw law, float& gainL, float& gainR) noexcept {
    const double p = std::clamp(std::isfinite(pan) ? static_cast<double>(pan) : 0.0, -1.0, 1.0);
    const double t = 0.5 * (p + 1.0);  // [0, 1]

    switch (law) {
        case PanLaw::ConstantPower3dB: {
            const double angle = t * (0.5 * kPi);
            gainL = static_cast<float>(std::cos(angle));
            gainR = static_cast<float>(std::sin(angle));
            break;
        }
        case PanLaw::Compensated4_5dB: {
            const double angle = t * (0.5 * kPi);
            // Compromise between linear and constant power: pow(cos/sin, 1.5) gives -4.5 dB at center
            gainL = static_cast<float>(std::pow(std::max(0.0, std::cos(angle)), 1.5));
            gainR = static_cast<float>(std::pow(std::max(0.0, std::sin(angle)), 1.5));
            break;
        }
        case PanLaw::Linear0dB:
            gainL = static_cast<float>(1.0 - t);
            gainR = static_cast<float>(t);
            break;
        case PanLaw::StereoBalance:
            gainL = (p <= 0.0) ? 1.0f : static_cast<float>(1.0 - p);
            gainR = (p >= 0.0) ? 1.0f : static_cast<float>(1.0 + p);
            break;
    }
}

void ConstantPowerPanner::processMonoToStereo(const float* monoIn,
                                              float* leftOut,
                                              float* rightOut,
                                              std::size_t numFrames,
                                              float pan,
                                              PanLaw law) noexcept {
    if (!monoIn || !leftOut || !rightOut || numFrames == 0) {
        return;
    }
    float gL = 1.0f, gR = 1.0f;
    computeGains(pan, law, gL, gR);
    for (std::size_t i = 0; i < numFrames; ++i) {
        const float x = math::sanitizeSample(monoIn[i]);
        leftOut[i] = x * gL;
        rightOut[i] = x * gR;
    }
}

void ConstantPowerPanner::processStereoInPlace(float* left,
                                               float* right,
                                               std::size_t numFrames,
                                               float pan,
                                               PanLaw law) noexcept {
    if (!left || !right || numFrames == 0) {
        return;
    }
    float gL = 1.0f, gR = 1.0f;
    computeGains(pan, law, gL, gR);
    for (std::size_t i = 0; i < numFrames; ++i) {
        left[i] = math::sanitizeSample(left[i]) * gL;
        right[i] = math::sanitizeSample(right[i]) * gR;
    }
}

// ============================================================================
// HeadphoneCrossfeed
// ============================================================================

HeadphoneCrossfeed::HeadphoneCrossfeed() {
    configure(CrossfeedConfig{});
}

void HeadphoneCrossfeed::configure(const CrossfeedConfig& config) {
    config_ = config;
    config_.sampleRate = std::clamp(
        std::isfinite(config_.sampleRate) ? config_.sampleRate : 48000.0, 8000.0, 384000.0);
    config_.cutoffHz = std::clamp(
        std::isfinite(config_.cutoffHz) ? config_.cutoffHz : 700.0, 200.0, 4000.0);
    config_.feedLevelDb = std::clamp(
        std::isfinite(config_.feedLevelDb) ? config_.feedLevelDb : -6.0, -24.0, -1.0);
    config_.delayUs = std::clamp(
        std::isfinite(config_.delayUs) ? config_.delayUs : 260.0, 0.0, 1000.0);
    config_.wetMix = std::clamp(
        std::isfinite(config_.wetMix) ? config_.wetMix : 1.0, 0.0, 1.0);

    // 1-pole head-shadowing low-pass coefficient
    lpAlpha_ = 1.0 - std::exp((-2.0 * kPi * config_.cutoffHz) / config_.sampleRate);
    feedGain_ = math::dbToLinear(config_.feedLevelDb);

    // Normalize overall low-frequency mono sum so DC/bass energy remains unity:
    // direct + feed = 1.0 => scale both by 1 / (1 + feedGain)
    directCompensation_ = 1.0 / (1.0 + feedGain_);

    delaySamples_ = std::clamp(
        (config_.delayUs * 1e-6) * config_.sampleRate,
        0.0,
        static_cast<double>(kMaxDelaySamples - 2));

    reset();
}

void HeadphoneCrossfeed::reset() noexcept {
    lpState_.fill(0.0);
    for (auto& dl : delayLines_) {
        dl.fill(0.0);
    }
    writePos_ = 0;
}

void HeadphoneCrossfeed::processStereo(float* left, float* right, std::size_t numFrames) noexcept {
    if (!left || !right || numFrames == 0) {
        return;
    }
    ScopedNoDenormals noDenormals;

    const double wet = config_.wetMix;
    const double dry = 1.0 - wet;
    const double directGain = directCompensation_;
    const double crossGain = feedGain_ * directCompensation_;

    const std::size_t intDelay = static_cast<std::size_t>(std::floor(delaySamples_));
    const double frac = delaySamples_ - static_cast<double>(intDelay);

    for (std::size_t i = 0; i < numFrames; ++i) {
        const double lIn = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double rIn = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);

        // Head-shadowing low-pass filter on each channel before cross-injection
        lpState_[0] += lpAlpha_ * (lIn - lpState_[0]);
        lpState_[1] += lpAlpha_ * (rIn - lpState_[1]);

        delayLines_[0][writePos_] = lpState_[0];
        delayLines_[1][writePos_] = lpState_[1];

        // Fractional-delay linear interpolation read
        const std::size_t idx0 = (writePos_ + kMaxDelaySamples - intDelay) & (kMaxDelaySamples - 1);
        const std::size_t idx1 = (idx0 + kMaxDelaySamples - 1) & (kMaxDelaySamples - 1);

        const double crossFromR = delayLines_[1][idx0] + frac * (delayLines_[1][idx1] - delayLines_[1][idx0]);
        const double crossFromL = delayLines_[0][idx0] + frac * (delayLines_[0][idx1] - delayLines_[0][idx0]);

        const double lWet = lIn * directGain + crossFromR * crossGain;
        const double rWet = rIn * directGain + crossFromL * crossGain;

        left[i] = static_cast<float>(dry * lIn + wet * lWet);
        right[i] = static_cast<float>(dry * rIn + wet * rWet);

        writePos_ = (writePos_ + 1) & (kMaxDelaySamples - 1);
    }
}

}  // namespace audio_dsp
