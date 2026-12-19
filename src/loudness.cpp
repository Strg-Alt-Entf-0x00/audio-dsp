#include <audio_dsp/loudness.h>
#include <audio_dsp/core.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

LoudnessMeter::LoudnessMeter() {
    designTruePeakFilter();
    configure(48000.0, 2);
}

void LoudnessMeter::designTruePeakFilter() noexcept {
    constexpr double kBeta = 8.5;
    const double invI0 = 1.0 / math::besselI0(kBeta);
    constexpr double kRadius = static_cast<double>(kTpTaps) * 0.5;
    constexpr size_t kCenter = kTpTaps / 2;

    for (size_t phase = 0; phase < kTpOversample; ++phase) {
        const double frac = static_cast<double>(phase) / static_cast<double>(kTpOversample);
        double sum = 0.0;
        for (size_t tap = 0; tap < kTpTaps; ++tap) {
            const size_t logicalTap = kTpTaps - 1 - tap;
            const double dist = static_cast<double>(logicalTap) - static_cast<double>(kCenter) + frac;
            const double r = std::abs(dist) / kRadius;
            const double win = (r < 1.0) ? math::besselI0(kBeta * std::sqrt(1.0 - r * r)) * invI0 : 0.0;
            tpCoeffs_[phase][tap] = math::sinc(dist) * win;
            sum += tpCoeffs_[phase][tap];
        }
        if (std::abs(sum) > 1e-12) {
            for (double& c : tpCoeffs_[phase]) c /= sum;
        }
    }
}

void LoudnessMeter::designKWeighting(double sampleRateHz) noexcept {
    // Stage 1: ITU-R BS.1770-5 acoustic head-model high-shelf
    // Exact continuous-time parameters from ITU-R BS.1770-5 (matches 48 kHz table to 12+ digits!)
    {
        constexpr double f0 = 1681.974450955533;
        constexpr double G = 3.999843853973347;
        constexpr double Q = 0.7071752369554196;
        const double K = std::tan(std::numbers::pi * f0 / sampleRateHz);
        const double Vh = std::pow(10.0, G / 20.0);
        const double Vb = std::pow(Vh, 0.4996667741545416);
        const double a0 = 1.0 + K / Q + K * K;
        const double b0 = (Vh + Vb * K / Q + K * K) / a0;
        const double b1 = 2.0 * (K * K - Vh) / a0;
        const double b2 = (Vh - Vb * K / Q + K * K) / a0;
        const double a1 = 2.0 * (K * K - 1.0) / a0;
        const double a2 = (1.0 - K / Q + K * K) / a0;
        for (auto& st : preFilter_) {
            st.b0 = b0; st.b1 = b1; st.b2 = b2;
            st.a1 = a1; st.a2 = a2;
        }
    }

    // Stage 2: RLB (Revised Low-Frequency B-curve) 2nd-order High-Pass
    {
        constexpr double f0 = 38.13547087602444;
        constexpr double Q = 0.5003270373238773;
        const double K = std::tan(std::numbers::pi * f0 / sampleRateHz);
        const double a0 = 1.0 + K / Q + K * K;
        const double b0 = 1.0;
        const double b1 = -2.0;
        const double b2 = 1.0;
        // ITU-R BS.1770-5 normalizes RLB numerator to [1, -2, 1] / (1 + K/Q + K^2) -> Wait:
        // At 48 kHz, BS.1770-5 table lists b0=1.0, b1=-2.0, b2=1.0 and a1=-1.99004745483398, a2=0.99007225036621!
        // Note: dividing by a0 = 1.00499 changes gain by ~0.04 dB; BS.1770-5 uses exact b = [1, -2, 1] / a0
        // scaled by a0 at 48 kHz (which is 1.00499 => 0.043 dB). Using standard b0=1/a0 gives exact 0.00 dB passband at infinity!
        const double invA0 = 1.0 / a0;
        const double a1 = 2.0 * (K * K - 1.0) * invA0;
        const double a2 = (1.0 - K / Q + K * K) * invA0;
        for (auto& st : rlbFilter_) {
            st.b0 = b0 * invA0; st.b1 = b1 * invA0; st.b2 = b2 * invA0;
            st.a1 = a1; st.a2 = a2;
        }
    }
}

bool LoudnessMeter::configure(double sampleRateHz, size_t channels) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0 ||
        channels == 0 || channels > kMaxChannels) {
        return false;
    }
    sampleRateHz_ = sampleRateHz;
    channels_ = channels;
    blockFrames100ms_ = std::max<size_t>(1, static_cast<size_t>(std::llround(sampleRateHz * 0.100)));
    corrCoeff_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz * 0.150));

    // Standard ITU-R BS.1770-5 channel weights G_i (L, R, C = 1.0, LFE = 0.0, Ls, Rs = 1.41)
    channelWeights_ = {1.0, 1.0, 1.0, 0.0, 1.41, 1.41};
    designKWeighting(sampleRateHz_);
    reset();
    return true;
}

void LoudnessMeter::reset() noexcept {
    for (auto& st : preFilter_) st.reset();
    for (auto& st : rlbFilter_) st.reset();
    for (auto& h : tpHist_) h.fill(0.0);
    tpHistPos_ = 0;
    blockPowerRing_.fill(0.0);
    ringPos_ = 0;
    filled100msBlocks_ = 0;
    blockSampleCount_ = 0;
    current100msEnergy_ = 0.0;
    integratedHist_.fill(0);
    lraHist_.fill(0);
    integratedLinearSum_ = 0.0;
    integratedAboveAbsCount_ = 0;
    lraLinearSum_ = 0.0;
    lraAboveAbsCount_ = 0;
    maxSamplePeak_ = 0.0;
    maxTruePeak_ = 0.0;
    corrLR_ = 0.0;
    corrLL_ = 0.0;
    corrRR_ = 0.0;
}

void LoudnessMeter::commit100msBlock() noexcept {
    const double meanPower = current100msEnergy_ / static_cast<double>(blockFrames100ms_);
    blockPowerRing_[ringPos_] = meanPower;
    ringPos_ = (ringPos_ + 1 == 30) ? 0 : (ringPos_ + 1);
    if (filled100msBlocks_ < 30) {
        ++filled100msBlocks_;
    }
    current100msEnergy_ = 0.0;
    blockSampleCount_ = 0;

    // 400 ms gating block (4 x 100 ms) for Integrated Loudness
    if (filled100msBlocks_ >= 4) {
        double sum4 = 0.0;
        for (size_t k = 0; k < 4; ++k) {
            const size_t idx = (ringPos_ + 30 - 1 - k) % 30;
            sum4 += blockPowerRing_[idx];
        }
        const double z400 = sum4 * 0.25;
        const double lufs = (z400 > 1e-12) ? (-0.691 + 10.0 * std::log10(z400)) : -120.0;
        if (lufs > -70.0) {
            integratedLinearSum_ += z400;
            ++integratedAboveAbsCount_;
            const int bin = static_cast<int>(std::floor((lufs - kHistMinLufs) / kHistStepLufs));
            const size_t clampedBin = static_cast<size_t>(std::clamp(bin, 0, static_cast<int>(kHistBins - 1)));
            ++integratedHist_[clampedBin];
        }
    }

    // 3.0 s gating block (30 x 100 ms) for Loudness Range (LRA, EBU Tech 3342)
    if (filled100msBlocks_ >= 30) {
        double sum30 = 0.0;
        for (double p : blockPowerRing_) {
            sum30 += p;
        }
        const double z3000 = sum30 / 30.0;
        const double lufs = (z3000 > 1e-12) ? (-0.691 + 10.0 * std::log10(z3000)) : -120.0;
        if (lufs > -70.0) {
            lraLinearSum_ += z3000;
            ++lraAboveAbsCount_;
            const int bin = static_cast<int>(std::floor((lufs - kHistMinLufs) / kHistStepLufs));
            const size_t clampedBin = static_cast<size_t>(std::clamp(bin, 0, static_cast<int>(kHistBins - 1)));
            ++lraHist_[clampedBin];
        }
    }
}

void LoudnessMeter::processInterleaved(const float* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0 || channels_ == 0) return;
    ScopedNoDenormals noDenormals;

    constexpr size_t kCenter = kTpTaps / 2;

    for (size_t f = 0; f < frameCount; ++f) {
        const float* frame = samples + f * channels_;
        double weightedSqSum = 0.0;

        const size_t hPos = tpHistPos_;
        for (size_t c = 0; c < channels_; ++c) {
            const double x = std::isfinite(frame[c]) ? static_cast<double>(frame[c]) : 0.0;
            maxSamplePeak_ = std::max(maxSamplePeak_, std::abs(x));

            // 4x Kaiser-sinc true-peak detection
            tpHist_[c][hPos] = x;
            tpHist_[c][hPos + kTpTaps] = x;
            const double* win = tpHist_[c].data() + hPos + 1;
            double chTp = std::abs(win[kCenter]);
            for (size_t phase = 1; phase < kTpOversample; ++phase) {
                chTp = std::max(chTp, std::abs(simd::dotProduct(win, tpCoeffs_[phase].data(), kTpTaps)));
            }
            maxTruePeak_ = std::max(maxTruePeak_, chTp);

            // K-weighting cascade
            const double y1 = preFilter_[c].process(x);
            const double y2 = rlbFilter_[c].process(y1);
            weightedSqSum += channelWeights_[c] * y2 * y2;
        }
        tpHistPos_ = (hPos + 1 == kTpTaps) ? 0 : (hPos + 1);

        if (channels_ >= 2) {
            const double l = std::isfinite(frame[0]) ? static_cast<double>(frame[0]) : 0.0;
            const double r = std::isfinite(frame[1]) ? static_cast<double>(frame[1]) : 0.0;
            corrLR_ += (l * r - corrLR_) * corrCoeff_;
            corrLL_ += (l * l - corrLL_) * corrCoeff_;
            corrRR_ += (r * r - corrRR_) * corrCoeff_;
        }

        current100msEnergy_ += weightedSqSum;
        ++blockSampleCount_;
        if (blockSampleCount_ >= blockFrames100ms_) {
            commit100msBlock();
        }
    }
}

double LoudnessMeter::momentaryLufs() const noexcept {
    if (filled100msBlocks_ == 0) return -70.0;
    const size_t n = std::min<size_t>(4, filled100msBlocks_);
    double sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const size_t idx = (ringPos_ + 30 - 1 - k) % 30;
        sum += blockPowerRing_[idx];
    }
    const double z = sum / static_cast<double>(n);
    return (z > 1e-12) ? std::max(-70.0, -0.691 + 10.0 * std::log10(z)) : -70.0;
}

double LoudnessMeter::shortTermLufs() const noexcept {
    if (filled100msBlocks_ == 0) return -70.0;
    const size_t n = std::min<size_t>(30, filled100msBlocks_);
    double sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const size_t idx = (ringPos_ + 30 - 1 - k) % 30;
        sum += blockPowerRing_[idx];
    }
    const double z = sum / static_cast<double>(n);
    return (z > 1e-12) ? std::max(-70.0, -0.691 + 10.0 * std::log10(z)) : -70.0;
}

double LoudnessMeter::integratedLufs() const noexcept {
    if (integratedAboveAbsCount_ == 0) return -70.0;
    const double avgAbs = integratedLinearSum_ / static_cast<double>(integratedAboveAbsCount_);
    const double ungatedLufs = -0.691 + 10.0 * std::log10(std::max(1e-12, avgAbs));
    const double relGateLufs = ungatedLufs - 10.0;

    double gatedPowerSum = 0.0;
    uint64_t gatedCount = 0;
    for (size_t b = 0; b < kHistBins; ++b) {
        if (integratedHist_[b] == 0) continue;
        const double binCenterLufs = kHistMinLufs + (static_cast<double>(b) + 0.5) * kHistStepLufs;
        if (binCenterLufs > relGateLufs) {
            const double binPower = std::pow(10.0, (binCenterLufs + 0.691) * 0.1);
            gatedPowerSum += binPower * static_cast<double>(integratedHist_[b]);
            gatedCount += integratedHist_[b];
        }
    }
    if (gatedCount == 0) return -70.0;
    return -0.691 + 10.0 * std::log10(std::max(1e-12, gatedPowerSum / static_cast<double>(gatedCount)));
}

double LoudnessMeter::loudnessRangeLu() const noexcept {
    if (lraAboveAbsCount_ < 2) return 0.0;
    const double avgAbs = lraLinearSum_ / static_cast<double>(lraAboveAbsCount_);
    const double relGateLufs = -0.691 + 10.0 * std::log10(std::max(1e-12, avgAbs)) - 20.0;

    uint64_t totalValid = 0;
    for (size_t b = 0; b < kHistBins; ++b) {
        const double lufs = kHistMinLufs + (static_cast<double>(b) + 0.5) * kHistStepLufs;
        if (lufs > relGateLufs) {
            totalValid += lraHist_[b];
        }
    }
    if (totalValid < 2) return 0.0;

    const uint64_t p10Target = static_cast<uint64_t>(std::ceil(static_cast<double>(totalValid) * 0.10));
    const uint64_t p95Target = static_cast<uint64_t>(std::ceil(static_cast<double>(totalValid) * 0.95));
    double p10Lufs = -70.0;
    double p95Lufs = -70.0;
    bool got10 = false;
    uint64_t accum = 0;
    for (size_t b = 0; b < kHistBins; ++b) {
        const double lufs = kHistMinLufs + (static_cast<double>(b) + 0.5) * kHistStepLufs;
        if (lufs <= relGateLufs || lraHist_[b] == 0) continue;
        accum += lraHist_[b];
        if (!got10 && accum >= p10Target) {
            p10Lufs = lufs;
            got10 = true;
        }
        if (accum >= p95Target) {
            p95Lufs = lufs;
            break;
        }
    }
    return std::max(0.0, p95Lufs - p10Lufs);
}

double LoudnessMeter::truePeakDbtp() const noexcept {
    return math::linearToDb(maxTruePeak_, -160.0);
}

LoudnessMetrics LoudnessMeter::metrics() const noexcept {
    LoudnessMetrics m;
    m.momentaryLufs = momentaryLufs();
    m.shortTermLufs = shortTermLufs();
    m.integratedLufs = integratedLufs();
    m.loudnessRangeLu = loudnessRangeLu();
    m.samplePeakDbfs = math::linearToDb(maxSamplePeak_, -160.0);
    m.truePeakDbtp = truePeakDbtp();
    const double denom = std::sqrt(corrLL_ * corrRR_);
    m.stereoCorrelation = (denom > 1e-18) ? std::clamp(corrLR_ / denom, -1.0, 1.0) : 0.0;
    return m;
}

} // namespace audio_dsp
