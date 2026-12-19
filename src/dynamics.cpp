#include <audio_dsp/dynamics.h>
#include <audio_dsp/core.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

// ============================================================================
// Compressor
// ============================================================================

void Compressor::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return;
    }
    sampleRateHz_ = sampleRateHz;
    updateCoefficients();
    reset();
}

void Compressor::setParams(const CompressorParams& params) noexcept {
    params_ = params;
    params_.thresholdDb = std::clamp(std::isfinite(params_.thresholdDb) ? params_.thresholdDb : -18.0, -80.0, 0.0);
    params_.ratio = std::clamp(std::isfinite(params_.ratio) ? params_.ratio : 4.0, 1.0, 100.0);
    params_.kneeDb = std::clamp(std::isfinite(params_.kneeDb) ? params_.kneeDb : 6.0, 0.0, 24.0);
    params_.attackMs = std::clamp(std::isfinite(params_.attackMs) ? params_.attackMs : 10.0, 0.05, 500.0);
    params_.releaseMs = std::clamp(std::isfinite(params_.releaseMs) ? params_.releaseMs : 100.0, 5.0, 4000.0);
    params_.makeupGainDb = std::clamp(std::isfinite(params_.makeupGainDb) ? params_.makeupGainDb : 0.0, -24.0, 36.0);
    params_.stereoLink = std::clamp(std::isfinite(params_.stereoLink) ? params_.stereoLink : 1.0, 0.0, 1.0);
    params_.sidechainHpfHz = std::clamp(std::isfinite(params_.sidechainHpfHz) ? params_.sidechainHpfHz : 0.0, 0.0, 1000.0);
    updateCoefficients();
}

void Compressor::updateCoefficients() noexcept {
    attackCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * params_.attackMs * 0.001));
    releaseCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * params_.releaseMs * 0.001));
    rmsCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * 0.010)); // 10 ms RMS integration
    if (params_.sidechainHpfHz >= 10.0) {
        scHpfL_.configure(BiquadType::HighPass, sampleRateHz_, params_.sidechainHpfHz, 0.7071, 0.0, true);
        scHpfR_.configure(BiquadType::HighPass, sampleRateHz_, params_.sidechainHpfHz, 0.7071, 0.0, true);
    } else {
        scHpfL_.configure(BiquadType::Bypass, sampleRateHz_, 80.0, 0.7071, 0.0, true);
        scHpfR_.configure(BiquadType::Bypass, sampleRateHz_, 80.0, 0.7071, 0.0, true);
    }
}

void Compressor::reset() noexcept {
    envL_ = 0.0;
    envR_ = 0.0;
    fbGainL_ = 1.0;
    fbGainR_ = 1.0;
    scHpfL_.reset();
    scHpfR_.reset();
    lastGainReductionDb_.store(0.0f, std::memory_order_relaxed);
}

double Compressor::computeGainReductionDb(double levelDb) const noexcept {
    const double T = params_.thresholdDb;
    const double R = params_.ratio;
    const double W = params_.kneeDb;
    const double slope = 1.0 - 1.0 / R;
    const double diff = levelDb - T;

    if (W <= 1e-6) {
        return (diff > 0.0) ? (-diff * slope) : 0.0;
    }
    const double halfW = 0.5 * W;
    if (diff <= -halfW) {
        return 0.0;
    }
    if (diff >= halfW) {
        return -diff * slope;
    }
    // Exact C1-continuous quadratic soft-knee transition
    const double x = diff + halfW;
    return -slope * (x * x) / (2.0 * W);
}

void Compressor::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;

    double makeupDb = params_.makeupGainDb;
    if (params_.autoMakeup) {
        // Approximate perceptual makeup for steady-state threshold & ratio
        makeupDb += -params_.thresholdDb * (1.0 - 1.0 / params_.ratio) * 0.45;
    }
    const double makeupLin = math::dbToLinear(makeupDb);
    const double link = params_.stereoLink;
    double minGrDb = 0.0;

    for (size_t f = 0; f < frameCount; ++f) {
        double inL = std::isfinite(interleavedSamples[f * 2]) ? static_cast<double>(interleavedSamples[f * 2]) : 0.0;
        double inR = std::isfinite(interleavedSamples[f * 2 + 1]) ? static_cast<double>(interleavedSamples[f * 2 + 1]) : 0.0;

        double detL = (params_.topology == CompressorTopology::FeedBack) ? (inL * fbGainL_) : inL;
        double detR = (params_.topology == CompressorTopology::FeedBack) ? (inR * fbGainR_) : inR;

        if (!scHpfL_.isBypassed()) {
            detL = scHpfL_.processSampleDouble(detL);
            detR = scHpfR_.processSampleDouble(detR);
        }

        if (params_.detection == DetectionMode::Rms) {
            const double sqL = detL * detL;
            const double sqR = detR * detR;
            envL_ += (sqL - envL_) * ((sqL > envL_) ? attackCoeff_ : releaseCoeff_);
            envR_ += (sqR - envR_) * ((sqR > envR_) ? attackCoeff_ : releaseCoeff_);
        } else {
            const double absL = std::abs(detL);
            const double absR = std::abs(detR);
            envL_ += (absL - envL_) * ((absL > envL_) ? attackCoeff_ : releaseCoeff_);
            envR_ += (absR - envR_) * ((absR > envR_) ? attackCoeff_ : releaseCoeff_);
        }
        if (envL_ < 1e-24) envL_ = 0.0;
        if (envR_ < 1e-24) envR_ = 0.0;

        const double lvlLinL = (params_.detection == DetectionMode::Rms) ? std::sqrt(envL_) : envL_;
        const double lvlLinR = (params_.detection == DetectionMode::Rms) ? std::sqrt(envR_) : envR_;
        const double linked = std::max(lvlLinL, lvlLinR);
        const double effL = lvlLinL + (linked - lvlLinL) * link;
        const double effR = lvlLinR + (linked - lvlLinR) * link;

        const double grDbL = computeGainReductionDb(math::linearToDb(effL, -140.0));
        const double grDbR = computeGainReductionDb(math::linearToDb(effR, -140.0));
        minGrDb = std::min(minGrDb, std::min(grDbL, grDbR));

        const double gainL = math::dbToLinear(grDbL);
        const double gainR = math::dbToLinear(grDbR);
        fbGainL_ = gainL;
        fbGainR_ = gainR;

        interleavedSamples[f * 2]     = static_cast<float>(inL * gainL * makeupLin);
        interleavedSamples[f * 2 + 1] = static_cast<float>(inR * gainR * makeupLin);
    }

    lastGainReductionDb_.store(static_cast<float>(minGrDb), std::memory_order_relaxed);
}

// ============================================================================
// NoiseGateExpander
// ============================================================================

void NoiseGateExpander::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) return;
    sampleRateHz_ = sampleRateHz;
    updateCoefficients();
    reset();
}

void NoiseGateExpander::setParams(const GateParams& params) noexcept {
    params_ = params;
    params_.thresholdDb = std::clamp(std::isfinite(params_.thresholdDb) ? params_.thresholdDb : -40.0, -96.0, 0.0);
    params_.hysteresisDb = std::clamp(std::isfinite(params_.hysteresisDb) ? params_.hysteresisDb : 4.0, 0.0, 24.0);
    params_.ratio = std::clamp(std::isfinite(params_.ratio) ? params_.ratio : 8.0, 1.0, 100.0);
    params_.rangeDb = std::clamp(std::isfinite(params_.rangeDb) ? params_.rangeDb : -60.0, -120.0, 0.0);
    params_.attackMs = std::clamp(std::isfinite(params_.attackMs) ? params_.attackMs : 2.0, 0.1, 200.0);
    params_.holdMs = std::clamp(std::isfinite(params_.holdMs) ? params_.holdMs : 30.0, 0.0, 2000.0);
    params_.releaseMs = std::clamp(std::isfinite(params_.releaseMs) ? params_.releaseMs : 120.0, 5.0, 4000.0);
    updateCoefficients();
}

void NoiseGateExpander::updateCoefficients() noexcept {
    attackCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * params_.attackMs * 0.001));
    releaseCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * params_.releaseMs * 0.001));
    holdFrames_ = static_cast<size_t>(std::round(sampleRateHz_ * params_.holdMs * 0.001));
}

void NoiseGateExpander::reset() noexcept {
    gateOpen_ = false;
    holdRemaining_ = 0;
    currentGain_ = 1.0;
    lastGainReductionDb_.store(0.0f, std::memory_order_relaxed);
}

void NoiseGateExpander::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;

    const double openThresh = params_.thresholdDb;
    const double closeThresh = openThresh - params_.hysteresisDb;
    const double minGainLin = math::dbToLinear(params_.rangeDb);
    double minGain = 1.0;

    for (size_t f = 0; f < frameCount; ++f) {
        const double l = std::isfinite(interleavedSamples[f * 2]) ? static_cast<double>(interleavedSamples[f * 2]) : 0.0;
        const double r = std::isfinite(interleavedSamples[f * 2 + 1]) ? static_cast<double>(interleavedSamples[f * 2 + 1]) : 0.0;
        const double lvlDb = math::linearToDb(std::max(std::abs(l), std::abs(r)), -140.0);

        if (lvlDb >= openThresh) {
            gateOpen_ = true;
            holdRemaining_ = holdFrames_;
        } else if (lvlDb < closeThresh) {
            if (holdRemaining_ > 0) {
                --holdRemaining_;
            } else {
                gateOpen_ = false;
            }
        }

        double targetGain = 1.0;
        if (!gateOpen_) {
            const double belowDb = closeThresh - lvlDb;
            const double attenDb = std::max(params_.rangeDb, -belowDb * (params_.ratio - 1.0));
            targetGain = std::max(minGainLin, math::dbToLinear(attenDb));
        }

        const double coeff = (targetGain > currentGain_) ? attackCoeff_ : releaseCoeff_;
        currentGain_ += (targetGain - currentGain_) * coeff;
        minGain = std::min(minGain, currentGain_);

        interleavedSamples[f * 2] = static_cast<float>(l * currentGain_);
        interleavedSamples[f * 2 + 1] = static_cast<float>(r * currentGain_);
    }

    lastGainReductionDb_.store(static_cast<float>(math::linearToDb(minGain, -120.0)), std::memory_order_relaxed);
}

// ============================================================================
// MultibandDynamics (3-Band LR4)
// ============================================================================

MultibandDynamics::MultibandDynamics() {
    setSampleRate(48000.0);
}

void MultibandDynamics::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) return;
    sampleRateHz_ = sampleRateHz;
    for (auto& b : bands_) {
        b.setSampleRate(sampleRateHz_);
    }
    reconfigureCrossovers();
}

void MultibandDynamics::setCrossovers(double lowMidHz, double midHighHz) noexcept {
    if (!std::isfinite(lowMidHz) || !std::isfinite(midHighHz)) return;
    lowMidHz_ = std::clamp(lowMidHz, 30.0, sampleRateHz_ * 0.25);
    midHighHz_ = std::clamp(midHighHz, lowMidHz_ * 1.5, sampleRateHz_ * 0.45);
    reconfigureCrossovers();
}

void MultibandDynamics::reconfigureCrossovers() noexcept {
    lowSplitL_.configure(LinkwitzRileyOrder::LR4, sampleRateHz_, lowMidHz_);
    lowSplitR_.configure(LinkwitzRileyOrder::LR4, sampleRateHz_, lowMidHz_);
    highSplitL_.configure(LinkwitzRileyOrder::LR4, sampleRateHz_, midHighHz_);
    highSplitR_.configure(LinkwitzRileyOrder::LR4, sampleRateHz_, midHighHz_);
    // All-pass phase alignment on the low band matching the LR4 mid/high split phase!
    // An LR4 split (H_lp + H_hp) has the exact phase of a 2nd-order Butterworth AllPass (Q = 1/sqrt(2))!
    constexpr double kButterQ = std::numbers::sqrt2 * 0.5;
    lowPhaseMatchL_.configure(BiquadType::AllPass, sampleRateHz_, midHighHz_, kButterQ, 0.0, true);
    lowPhaseMatchR_.configure(BiquadType::AllPass, sampleRateHz_, midHighHz_, kButterQ, 0.0, true);
}

void MultibandDynamics::setBandParams(size_t bandIndex, const CompressorParams& params) noexcept {
    if (bandIndex < kBandCount) {
        bands_[bandIndex].setParams(params);
    }
}

void MultibandDynamics::setBandEnabled(size_t bandIndex, bool enabled) noexcept {
    if (bandIndex < kBandCount) {
        bandEnabled_[bandIndex] = enabled;
    }
}

void MultibandDynamics::reset() noexcept {
    lowSplitL_.reset();
    lowSplitR_.reset();
    highSplitL_.reset();
    highSplitR_.reset();
    lowPhaseMatchL_.reset();
    lowPhaseMatchR_.reset();
    for (auto& b : bands_) b.reset();
}

void MultibandDynamics::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;

    constexpr size_t kChunk = 256;
    alignas(32) float bandBuf[kBandCount][kChunk * 2];

    size_t offset = 0;
    while (offset < frameCount) {
        const size_t n = std::min(kChunk, frameCount - offset);
        float* ptr = interleavedSamples + offset * 2;

        for (size_t i = 0; i < n; ++i) {
            const double inL = std::isfinite(ptr[i * 2]) ? static_cast<double>(ptr[i * 2]) : 0.0;
            const double inR = std::isfinite(ptr[i * 2 + 1]) ? static_cast<double>(ptr[i * 2 + 1]) : 0.0;

            double loL = 0.0, upperL = 0.0;
            double loR = 0.0, upperR = 0.0;
            lowSplitL_.splitSample(inL, loL, upperL);
            lowSplitR_.splitSample(inR, loR, upperR);

            double midL = 0.0, hiL = 0.0;
            double midR = 0.0, hiR = 0.0;
            highSplitL_.splitSample(upperL, midL, hiL);
            highSplitR_.splitSample(upperR, midR, hiR);

            // Phase-align low band with the exact 2nd-order all-pass of the mid/high LR4 split
            loL = lowPhaseMatchL_.processSampleDouble(loL);
            loR = lowPhaseMatchR_.processSampleDouble(loR);

            bandBuf[0][i * 2]     = static_cast<float>(loL);
            bandBuf[0][i * 2 + 1] = static_cast<float>(loR);
            bandBuf[1][i * 2]     = static_cast<float>(midL);
            bandBuf[1][i * 2 + 1] = static_cast<float>(midR);
            bandBuf[2][i * 2]     = static_cast<float>(hiL);
            bandBuf[2][i * 2 + 1] = static_cast<float>(hiR);
        }

        for (size_t b = 0; b < kBandCount; ++b) {
            if (bandEnabled_[b]) {
                bands_[b].processInterleavedStereo(bandBuf[b], n);
            }
        }

        for (size_t i = 0; i < n * 2; ++i) {
            ptr[i] = bandBuf[0][i] + bandBuf[1][i] + bandBuf[2][i];
        }
        offset += n;
    }
}

float MultibandDynamics::bandGainReductionDb(size_t bandIndex) const noexcept {
    if (bandIndex >= kBandCount) return 0.0f;
    return bands_[bandIndex].gainReductionDb();
}

} // namespace audio_dsp
