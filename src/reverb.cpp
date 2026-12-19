#include <audio_dsp/reverb.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;

// 16 mutually prime delay lengths at 48 kHz (spanning ~23 ms .. ~89 ms)
constexpr std::array<size_t, 16> kBasePrimes48k = {
    1103, 1277, 1451, 1627, 1811, 2003, 2207, 2417,
    2633, 2857, 3089, 3329, 3581, 3833, 4099, 4289
};

constexpr std::array<size_t, 4> kDiffuserPrimesL48k = {149, 223, 331, 467};
constexpr std::array<size_t, 4> kDiffuserPrimesR48k = {163, 241, 353, 491};

constexpr std::array<double, 8> kEarlyTapMs = {4.3, 7.9, 11.7, 16.1, 21.3, 27.8, 34.6, 42.1};
constexpr std::array<double, 8> kEarlyTapGain = {0.78, 0.69, 0.62, 0.55, 0.48, 0.42, 0.36, 0.31};
constexpr std::array<double, 8> kEarlyTapPan = {-0.7, 0.65, -0.45, 0.5, -0.85, 0.8, -0.3, 0.35};

/** Exact orthonormal 16x16 Fast Walsh-Hadamard Transform (H * H^T = I, norm = 1/4). */
inline void fwht16Normalized(std::array<double, 16>& x) noexcept {
    for (size_t len = 1; len < 16; len <<= 1u) {
        const size_t step = len << 1u;
        for (size_t i = 0; i < 16; i += step) {
            for (size_t j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr double kNorm = 0.25; // 1 / sqrt(16)
    for (double& v : x) v *= kNorm;
}

} // namespace

bool Reverb::AllpassDiffuser::prepare(size_t maxSamples) {
    size_t cap = 16;
    while (cap < maxSamples + 8) cap <<= 1u;
    buf.resize(cap);
    mask = cap - 1;
    delaySamples = std::min(maxSamples, cap - 2);
    reset();
    return true;
}

bool Reverb::configure(const ReverbConfig& config) {
    if (!std::isfinite(config.sampleRateHz) || config.sampleRateHz < 8000.0 || config.sampleRateHz > 384000.0) {
        return false;
    }

    config_ = config;
    const double fsScale = config_.sampleRateHz / 48000.0;

    // Pre-delay (up to 200 ms)
    const size_t maxPreDelay = static_cast<size_t>(std::ceil(config_.sampleRateHz * 0.205)) + 8;
    if (!preDelayL_.prepare(maxPreDelay, DelayInterpolation::Linear) ||
        !preDelayR_.prepare(maxPreDelay, DelayInterpolation::Linear)) {
        return false;
    }

    // Input allpass diffusers
    for (size_t i = 0; i < 4; ++i) {
        const size_t dL = std::max<size_t>(8, static_cast<size_t>(std::llround(kDiffuserPrimesL48k[i] * fsScale)));
        const size_t dR = std::max<size_t>(8, static_cast<size_t>(std::llround(kDiffuserPrimesR48k[i] * fsScale)));
        if (!diffL_[i].prepare(dL) || !diffR_[i].prepare(dR)) return false;
        diffL_[i].delaySamples = dL;
        diffR_[i].delaySamples = dR;
    }

    // Early reflection delay lines (up to 120 ms * maxRoomSize 2.5)
    const size_t maxEr = static_cast<size_t>(std::ceil(config_.sampleRateHz * 0.15)) + 16;
    if (!erLineL_.prepare(maxEr, DelayInterpolation::Linear) ||
        !erLineR_.prepare(maxEr, DelayInterpolation::Linear)) {
        return false;
    }

    // 16 FDN delay lines sized for max roomSize = 2.5 + modulation headroom
    for (size_t k = 0; k < kFdnOrder; ++k) {
        const size_t maxSamples = static_cast<size_t>(std::ceil(kBasePrimes48k[k] * fsScale * 2.6)) + 32;
        if (!fdnLines_[k].prepare(maxSamples, DelayInterpolation::Linear)) {
            return false;
        }
    }

    lfoInc_ = (kTwoPi * 0.65) / config_.sampleRateHz; // 0.65 Hz gentle chorus modulation
    prepared_ = true;
    setParams(config);
    reset();
    return true;
}

void Reverb::setParams(const ReverbConfig& config) noexcept {
    const double sr = prepared_ ? config_.sampleRateHz : 48000.0;
    config_ = config;
    config_.sampleRateHz = sr;
    config_.rt60LowSeconds = std::clamp(std::isfinite(config.rt60LowSeconds) ? config.rt60LowSeconds : 2.0, 0.08, 20.0);
    config_.rt60HighSeconds = std::clamp(std::isfinite(config.rt60HighSeconds) ? config.rt60HighSeconds : 1.0, 0.05, 20.0);
    config_.dampingCrossoverHz = std::clamp(
        std::isfinite(config.dampingCrossoverHz) ? config.dampingCrossoverHz : 4000.0,
        300.0,
        sr * 0.45);
    config_.roomSize = std::clamp(std::isfinite(config.roomSize) ? config.roomSize : 1.0, 0.4, 2.5);
    config_.preDelayMs = std::clamp(std::isfinite(config.preDelayMs) ? config.preDelayMs : 15.0, 0.0, 200.0);
    config_.diffusion = std::clamp(std::isfinite(config.diffusion) ? config.diffusion : 0.7, 0.0, 0.88);
    config_.modulationDepth = std::clamp(std::isfinite(config.modulationDepth) ? config.modulationDepth : 0.35, 0.0, 1.0);
    config_.earlyLevel = std::clamp(std::isfinite(config.earlyLevel) ? config.earlyLevel : 0.4, 0.0, 1.0);
    config_.lateLevel = std::clamp(std::isfinite(config.lateLevel) ? config.lateLevel : 0.8, 0.0, 1.0);
    config_.wetMix = std::clamp(std::isfinite(config.wetMix) ? config.wetMix : 0.3, 0.0, 1.0);
    config_.stereoWidth = std::clamp(std::isfinite(config.stereoWidth) ? config.stereoWidth : 1.0, 0.0, 1.0);

    if (prepared_) {
        updateDecayFilters();
    }
}

void Reverb::updateDecayFilters() noexcept {
    const double fs = config_.sampleRateHz;
    const double fsScale = fs / 48000.0;
    dampAlpha_ = 1.0 - std::exp((-kTwoPi * config_.dampingCrossoverHz) / fs);

    for (size_t k = 0; k < kFdnOrder; ++k) {
        const double d = std::clamp(
            static_cast<double>(kBasePrimes48k[k]) * fsScale * config_.roomSize,
            16.0,
            static_cast<double>(fdnLines_[k].maxDelaySamples() - 16));
        baseDelaySamples_[k] = d;
        // Exact per-line exponential decay factor: g = 10^(-3 * D / (Fs * RT60))
        // Guarantees unconditional stability (g < 0.9998) and accurate RT60 across room sizes.
        gainDc_[k] = std::min(0.9995, std::pow(10.0, (-3.0 * d) / (fs * config_.rt60LowSeconds)));
        gainHf_[k] = std::min(0.9995, std::pow(10.0, (-3.0 * d) / (fs * config_.rt60HighSeconds)));
    }
}

void Reverb::reset() noexcept {
    preDelayL_.reset();
    preDelayR_.reset();
    for (auto& d : diffL_) d.reset();
    for (auto& d : diffR_) d.reset();
    erLineL_.reset();
    erLineR_.reset();
    for (auto& l : fdnLines_) l.reset();
    dampLpState_.fill(0.0);
    lfoPhase_ = 0.0;
}

void Reverb::processStereo(float* left, float* right, size_t frameCount) noexcept {
    if (!prepared_ || !left || !right || frameCount == 0) return;
    ScopedNoDenormals noDenormals;

    const double preDelaySamp = config_.preDelayMs * 0.001 * config_.sampleRateHz;
    const double diffG = config_.diffusion;
    const double modSamples = config_.modulationDepth * 8.0 * (config_.sampleRateHz / 48000.0);
    const double erScale = config_.roomSize * 0.001 * config_.sampleRateHz;
    const double earlyLvl = config_.earlyLevel;
    const double lateLvl = config_.lateLevel;
    const double wet = config_.wetMix;
    const double dry = 1.0 - wet;
    const double width = config_.stereoWidth;
    const double alpha = dampAlpha_;

    std::array<double, kFdnOrder> fdnOut{};

    for (size_t i = 0; i < frameCount; ++i) {
        const double dryL = std::clamp(static_cast<double>(math::sanitizeSample(left[i])), -1e6, 1e6);
        const double dryR = std::clamp(static_cast<double>(math::sanitizeSample(right[i])), -1e6, 1e6);

        const double preL = static_cast<double>(preDelayL_.processSample(static_cast<float>(dryL), preDelaySamp));
        const double preR = static_cast<double>(preDelayR_.processSample(static_cast<float>(dryR), preDelaySamp));

        // 1. Parametric Early Reflections
        erLineL_.pushSample(static_cast<float>(preL));
        erLineR_.pushSample(static_cast<float>(preR));
        double erL = 0.0;
        double erR = 0.0;
        if (earlyLvl > 1e-6) {
            for (size_t t = 0; t < kEarlyTapMs.size(); ++t) {
                const double d = std::min(kEarlyTapMs[t] * erScale,
                                          static_cast<double>(erLineL_.maxDelaySamples() - 2));
                const double sL = static_cast<double>(erLineL_.readSample(d));
                const double sR = static_cast<double>(erLineR_.readSample(d));
                const double p = kEarlyTapPan[t];
                const double mono = 0.5 * (sL + sR);
                erL += kEarlyTapGain[t] * (0.5 * sL + 0.5 * mono * (1.0 - p));
                erR += kEarlyTapGain[t] * (0.5 * sR + 0.5 * mono * (1.0 + p));
            }
            erL *= 0.28;
            erR *= 0.28;
        }

        // 2. Input Allpass Diffusion
        double inL = preL;
        double inR = preR;
        if (diffG > 1e-4) {
            for (size_t d = 0; d < 4; ++d) {
                inL = diffL_[d].process(inL, diffG);
                inR = diffR_[d].process(inR, diffG);
            }
        }

        // 3. 16-Channel Hadamard FDN with per-line exact RT60 shelf damping & subtle modulation
        const double sLfo = std::sin(lfoPhase_);
        const double cLfo = std::cos(lfoPhase_);
        lfoPhase_ += lfoInc_;
        if (lfoPhase_ >= kTwoPi) lfoPhase_ -= kTwoPi;

        for (size_t k = 0; k < kFdnOrder; ++k) {
            double mod = 0.0;
            if (modSamples > 1e-4) {
                // Quadrature phase spread across lines
                if ((k & 3u) == 0) mod = sLfo * modSamples;
                else if ((k & 3u) == 1) mod = cLfo * modSamples;
                else if ((k & 3u) == 2) mod = -sLfo * modSamples;
                else mod = -cLfo * modSamples;
            }
            const double tap = static_cast<double>(fdnLines_[k].readSample(baseDelaySamples_[k] + mod));
            // 1-pole frequency-dependent decay shelf: low frequencies decay at gainDc_, high at gainHf_
            dampLpState_[k] += alpha * (tap - dampLpState_[k]);
            if (std::abs(dampLpState_[k]) < 1e-28) dampLpState_[k] = 0.0;
            const double lo = dampLpState_[k];
            const double hi = tap - lo;
            fdnOut[k] = lo * gainDc_[k] + hi * gainHf_[k];
        }

        // Decorrelated stereo tap-out (alternating signs cancel common-mode coloration)
        double lateL = 0.0;
        double lateR = 0.0;
        for (size_t k = 0; k < kFdnOrder; ++k) {
            const double sign = ((k & 2u) == 0) ? 1.0 : -1.0;
            if ((k & 1u) == 0) lateL += sign * fdnOut[k];
            else lateR += sign * fdnOut[k];
        }
        constexpr double kOutNorm = 0.35355339059327376; // 1 / sqrt(8)
        lateL *= kOutNorm;
        lateR *= kOutNorm;

        // Orthonormal 16x16 Hadamard feedback mixing
        fwht16Normalized(fdnOut);

        // Inject diffused stereo input across all 16 channels (normalized by 1/sqrt(16))
        constexpr double kInNorm = 0.25;
        for (size_t k = 0; k < kFdnOrder; ++k) {
            const double inject = ((k & 1u) == 0) ? inL : inR;
            const double sign = ((k & 2u) == 0) ? 1.0 : -1.0;
            fdnLines_[k].pushSample(static_cast<float>(fdnOut[k] + sign * inject * kInNorm));
        }

        // Combine early + late with stereo width control
        const double wetRawL = erL * earlyLvl + lateL * lateLvl;
        const double wetRawR = erR * earlyLvl + lateR * lateLvl;
        const double wetM = 0.5 * (wetRawL + wetRawR);
        const double wetS = 0.5 * (wetRawL - wetRawR) * width;

        const double outL = dry * dryL + wet * (wetM + wetS);
        const double outR = dry * dryR + wet * (wetM - wetS);
        left[i] = std::isfinite(outL) ? static_cast<float>(std::clamp(outL, -1e6, 1e6)) : 0.0f;
        right[i] = std::isfinite(outR) ? static_cast<float>(std::clamp(outR, -1e6, 1e6)) : 0.0f;
    }
}

void Reverb::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!prepared_ || !interleavedSamples || frameCount == 0) return;
    constexpr size_t kChunk = 256;
    alignas(32) float left[kChunk];
    alignas(32) float right[kChunk];
    size_t offset = 0;
    while (offset < frameCount) {
        const size_t n = std::min(kChunk, frameCount - offset);
        float* ptr = interleavedSamples + offset * 2;
        for (size_t i = 0; i < n; ++i) {
            left[i] = ptr[i * 2];
            right[i] = ptr[i * 2 + 1];
        }
        processStereo(left, right, n);
        for (size_t i = 0; i < n; ++i) {
            ptr[i * 2] = left[i];
            ptr[i * 2 + 1] = right[i];
        }
        offset += n;
    }
}

} // namespace audio_dsp
