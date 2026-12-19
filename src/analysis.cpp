#include <audio_dsp/analysis.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

// ============================================================================
// LevelMeter
// ============================================================================

bool LevelMeter::configure(
    double sampleRateHz,
    size_t channels,
    double rmsWindowMs,
    double peakReleaseMs) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    if (channels == 0 || channels > kMaxChannels) {
        return false;
    }
    sampleRateHz_ = sampleRateHz;
    channels_ = channels;
    const double rmsSec = std::clamp(std::isfinite(rmsWindowMs) ? rmsWindowMs : 300.0, 1.0, 10000.0) * 0.001;
    const double relSec = std::clamp(std::isfinite(peakReleaseMs) ? peakReleaseMs : 300.0, 1.0, 10000.0) * 0.001;
    rmsAlpha_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz_ * rmsSec));
    peakReleaseCoeff_ = std::exp(-1.0 / std::max(1.0, sampleRateHz_ * relSec));
    reset();
    return true;
}

void LevelMeter::reset() noexcept {
    rmsSq_.fill(0.0);
    peakEnv_.fill(0.0);
    peakHold_.fill(0.0);
}

void LevelMeter::resetPeakHold() noexcept {
    peakHold_.fill(0.0);
}

void LevelMeter::processInterleaved(const float* samples, size_t frameCount) noexcept {
    if (!samples || frameCount == 0 || channels_ == 0) return;
    ScopedNoDenormals noDenormals;

    for (size_t i = 0; i < frameCount; ++i) {
        const float* frame = samples + i * channels_;
        for (size_t ch = 0; ch < channels_; ++ch) {
            const double x = std::clamp(static_cast<double>(math::sanitizeSample(frame[ch])), -1e6, 1e6);
            const double ax = std::abs(x);
            rmsSq_[ch] += rmsAlpha_ * (x * x - rmsSq_[ch]);
            if (ax >= peakEnv_[ch]) {
                peakEnv_[ch] = ax;
            } else {
                peakEnv_[ch] *= peakReleaseCoeff_;
            }
            if (ax > peakHold_[ch]) {
                peakHold_[ch] = ax;
            }
        }
    }
}

void LevelMeter::processPlanar(const PlanarAudioView<const float>& view) noexcept {
    if (!view.valid()) return;
    ScopedNoDenormals noDenormals;

    const size_t chCount = std::min(view.channelCount, channels_);
    for (size_t ch = 0; ch < chCount; ++ch) {
        const float* data = view.channels[ch];
        if (!data) continue;
        double rms = rmsSq_[ch];
        double pEnv = peakEnv_[ch];
        double pHold = peakHold_[ch];
        for (size_t i = 0; i < view.frameCount; ++i) {
            const double x = std::clamp(static_cast<double>(math::sanitizeSample(data[i])), -1e6, 1e6);
            const double ax = std::abs(x);
            rms += rmsAlpha_ * (x * x - rms);
            pEnv = (ax >= pEnv) ? ax : (pEnv * peakReleaseCoeff_);
            if (ax > pHold) pHold = ax;
        }
        rmsSq_[ch] = rms;
        peakEnv_[ch] = pEnv;
        peakHold_[ch] = pHold;
    }
}

ChannelLevelMetrics LevelMeter::channelMetrics(size_t channel) const noexcept {
    ChannelLevelMetrics m{};
    if (channel >= channels_) return m;
    const double peak = peakEnv_[channel];
    const double hold = peakHold_[channel];
    const double rms = std::sqrt(std::max(0.0, rmsSq_[channel]));
    m.peakDbfs = math::linearToDb(peak, -160.0);
    m.peakHoldDbfs = math::linearToDb(hold, -160.0);
    m.rmsDbfs = math::linearToDb(rms, -160.0);
    m.crestFactorDb = (rms > 1e-12 && peak > 1e-12) ? std::max(0.0, m.peakDbfs - m.rmsDbfs) : 0.0;
    return m;
}

// ============================================================================
// HilbertTransform
// ============================================================================

void HilbertTransform::reset() noexcept {
    for (auto& s : branchA_) s.reset();
    for (auto& s : branchB_) s.reset();
    delayA_ = 0.0;
    oscPhase_ = 0.0;
}

void HilbertTransform::processSample(float input, float& outRe, float& outIm) noexcept {
    const double x = std::clamp(static_cast<double>(math::sanitizeSample(input)), -1e6, 1e6);
    double a = x;
    for (auto& sec : branchA_) {
        a = sec.process(a);
    }
    double b = x;
    for (auto& sec : branchB_) {
        b = sec.process(b);
    }
    // 1-sample delay on branch A makes outIm lag outRe (branch B) by exact 90 deg across [0.002*Fs, 0.498*Fs]
    const double aDelayed = delayA_;
    delayA_ = a;

    outRe = static_cast<float>(b);
    outIm = static_cast<float>(aDelayed);
}

void HilbertTransform::computeEnvelope(const float* input, float* outEnvelope, size_t frameCount) noexcept {
    if (!input || !outEnvelope || frameCount == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < frameCount; ++i) {
        float re = 0.0f;
        float im = 0.0f;
        processSample(input[i], re, im);
        outEnvelope[i] = std::hypot(re, im);
    }
}

void HilbertTransform::processFrequencyShift(
    const float* input,
    float* output,
    size_t frameCount,
    double sampleRateHz,
    double shiftHz) noexcept {
    if (!input || !output || frameCount == 0) return;
    if (!std::isfinite(sampleRateHz) || sampleRateHz <= 0.0) return;
    ScopedNoDenormals noDenormals;

    const double clampedShift = std::clamp(
        std::isfinite(shiftHz) ? shiftHz : 0.0,
        -sampleRateHz * 0.45,
        sampleRateHz * 0.45);
    const double phaseInc = (2.0 * std::numbers::pi * clampedShift) / sampleRateHz;

    for (size_t i = 0; i < frameCount; ++i) {
        float re = 0.0f;
        float im = 0.0f;
        processSample(input[i], re, im);
        // For x(t) = sin(wt): outRe = sin(wt + phi), outIm = sin(wt + phi - pi/2) = -cos(wt + phi).
        // Therefore re*cos(d*t) - im*sin(d*t) = sin((w + d)*t + phi) (exact +shiftHz SSB shift).
        const double y = static_cast<double>(re) * std::cos(oscPhase_) -
                         static_cast<double>(im) * std::sin(oscPhase_);
        output[i] = static_cast<float>(y);
        oscPhase_ += phaseInc;
        if (oscPhase_ >= 2.0 * std::numbers::pi) {
            oscPhase_ -= 2.0 * std::numbers::pi;
        } else if (oscPhase_ < 0.0) {
            oscPhase_ += 2.0 * std::numbers::pi;
        }
    }
}

// ============================================================================
// SpectralFeatureExtractor
// ============================================================================

bool SpectralFeatureExtractor::configure(double sampleRateHz, size_t fftSize, double rolloffRatio) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    if (!fft_.configure(fftSize)) {
        return false;
    }
    sampleRateHz_ = sampleRateHz;
    rolloffRatio_ = std::clamp(std::isfinite(rolloffRatio) ? rolloffRatio : 0.85, 0.1, 0.99);
    ws_.prepare(fftSize);
    window_.resize(fftSize);
    windowed_.resize(fftSize);
    generateWindow(WindowType::Hann, window_.data(), fftSize, true);

    const size_t bins = fft_.numBins();
    re_.resize(bins);
    im_.resize(bins);
    prevMag_.resize(bins);
    reset();
    return true;
}

void SpectralFeatureExtractor::reset() noexcept {
    prevMag_.clear();
    hasPrevFrame_ = false;
}

SpectralFeatures SpectralFeatureExtractor::analyzeFrame(const float* samples) noexcept {
    SpectralFeatures feat{};
    if (!samples || !fft_.isConfigured()) return feat;
    ScopedNoDenormals noDenormals;

    const size_t n = fft_.size();
    const size_t bins = fft_.numBins();

    // 1. Zero-crossing rate + sanitized windowed input
    size_t crossings = 0;
    float prev = math::sanitizeSample(samples[0]);
    windowed_[0] = prev * window_[0];
    for (size_t i = 1; i < n; ++i) {
        const float cur = std::clamp(math::sanitizeSample(samples[i]), -1e6f, 1e6f);
        if ((cur >= 0.0f && prev < 0.0f) || (cur < 0.0f && prev >= 0.0f)) {
            ++crossings;
        }
        prev = cur;
        windowed_[i] = cur * window_[i];
    }
    feat.zeroCrossingRate = static_cast<double>(crossings) / static_cast<double>(n - 1);

    fft_.forwardReal(windowed_.data(), re_.data(), im_.data(), ws_);

    const double binHz = sampleRateHz_ / static_cast<double>(n);
    double magSum = 0.0;
    double powerSum = 0.0;
    double weightedFreqSum = 0.0;
    double logPowerSum = 0.0;
    double maxMag = 0.0;
    double fluxSqSum = 0.0;

    // Exclude DC bin (k=0) from spectral shape descriptors
    const size_t activeBins = (bins > 1) ? (bins - 1) : 1;
    for (size_t k = 1; k < bins; ++k) {
        const double r = static_cast<double>(re_[k]);
        const double imv = static_cast<double>(im_[k]);
        const double p = r * r + imv * imv;
        const double m = std::sqrt(p);
        const double f = static_cast<double>(k) * binHz;

        magSum += m;
        powerSum += p;
        weightedFreqSum += f * m;
        logPowerSum += std::log(std::max(p, 1e-30));
        if (m > maxMag) maxMag = m;

        if (hasPrevFrame_) {
            const double diff = m - static_cast<double>(prevMag_[k]);
            if (diff > 0.0) {
                fluxSqSum += diff * diff;
            }
        }
        prevMag_[k] = static_cast<float>(m);
    }
    hasPrevFrame_ = true;

    if (magSum > 1e-18) {
        feat.spectralCentroidHz = weightedFreqSum / magSum;
        double varSum = 0.0;
        for (size_t k = 1; k < bins; ++k) {
            const double m = static_cast<double>(prevMag_[k]);
            const double df = static_cast<double>(k) * binHz - feat.spectralCentroidHz;
            varSum += m * df * df;
        }
        feat.spectralBandwidthHz = std::sqrt(std::max(0.0, varSum / magSum));
        feat.spectralCrest = maxMag / (magSum / static_cast<double>(activeBins));
    }

    if (powerSum > 1e-24) {
        const double arithMean = powerSum / static_cast<double>(activeBins);
        const double geomMean = std::exp(logPowerSum / static_cast<double>(activeBins));
        feat.spectralFlatness = std::clamp(geomMean / std::max(arithMean, 1e-30), 0.0, 1.0);

        const double targetPower = powerSum * rolloffRatio_;
        double accum = 0.0;
        feat.spectralRolloffHz = sampleRateHz_ * 0.5;
        for (size_t k = 1; k < bins; ++k) {
            const double m = static_cast<double>(prevMag_[k]);
            accum += m * m;
            if (accum >= targetPower) {
                feat.spectralRolloffHz = static_cast<double>(k) * binHz;
                break;
            }
        }
    }

    feat.spectralFlux = std::sqrt(fluxSqSum);
    return feat;
}

// ============================================================================
// DistortionAnalyzer
// ============================================================================

DistortionMetrics DistortionAnalyzer::analyze(
    const float* samples,
    size_t frameCount,
    double sampleRateHz,
    double expectedFundamentalHz,
    size_t maxHarmonicOrder) {
    DistortionMetrics res{};
    res.harmonicDbc.fill(-160.0);

    if (!samples || frameCount < 256 || !std::isfinite(sampleRateHz) || sampleRateHz < 8000.0) {
        return res;
    }

    // Choose largest power-of-two FFT size <= min(frameCount, 65536)
    size_t n = 256;
    const size_t limit = std::min<size_t>(frameCount, 65536);
    while ((n << 1u) <= limit) {
        n <<= 1u;
    }

    FftDouble fft;
    if (!fft.configure(n)) return res;
    FftDouble::Workspace ws;
    ws.prepare(n);

    // 4-term Blackman-Harris window (-92 dB sidelobes, 7-bin mainlobe)
    std::vector<double> windowed(n);
    double winSum = 0.0;
    const size_t offset = (frameCount - n) / 2;
    for (size_t i = 0; i < n; ++i) {
        const double t = (2.0 * std::numbers::pi * static_cast<double>(i)) / static_cast<double>(n);
        const double w = 0.35875 - 0.48829 * std::cos(t) +
                         0.14128 * std::cos(2.0 * t) - 0.01168 * std::cos(3.0 * t);
        winSum += w;
        const double x = std::clamp(static_cast<double>(math::sanitizeSample(samples[offset + i])), -1e6, 1e6);
        windowed[i] = x * w;
    }

    const size_t bins = fft.numBins();
    std::vector<double> re(bins), im(bins), power(bins);
    fft.forwardReal(windowed.data(), re.data(), im.data(), ws);

    for (size_t k = 0; k < bins; ++k) {
        power[k] = re[k] * re[k] + im[k] * im[k];
    }

    const double binHz = sampleRateHz / static_cast<double>(n);

    // Locate fundamental bin
    size_t fundBin = 4;
    if (expectedFundamentalHz > 0.0 && expectedFundamentalHz < sampleRateHz * 0.48) {
        const size_t center = static_cast<size_t>(std::llround(expectedFundamentalHz / binHz));
        const size_t lo = (center > 4) ? (center - 4) : 2;
        const size_t hi = std::min(bins - 2, center + 4);
        double bestP = -1.0;
        for (size_t k = lo; k <= hi; ++k) {
            if (power[k] > bestP) {
                bestP = power[k];
                fundBin = k;
            }
        }
    } else {
        double bestP = -1.0;
        for (size_t k = 4; k + 4 < bins; ++k) {
            if (power[k] > bestP) {
                bestP = power[k];
                fundBin = k;
            }
        }
    }

    // Parabolic interpolation on log power for exact fundamental frequency
    double exactFundBin = static_cast<double>(fundBin);
    if (fundBin > 1 && fundBin + 1 < bins) {
        const double l0 = std::log(std::max(power[fundBin - 1], 1e-30));
        const double l1 = std::log(std::max(power[fundBin], 1e-30));
        const double l2 = std::log(std::max(power[fundBin + 1], 1e-30));
        const double denom = l0 - 2.0 * l1 + l2;
        if (std::abs(denom) > 1e-12) {
            exactFundBin += 0.5 * (l0 - l2) / denom;
        }
    }
    res.fundamentalHz = exactFundBin * binHz;

    // Integrate power in mainlobe (+/- 4 bins around each harmonic)
    constexpr size_t kMainlobeHalfWidth = 4;
    std::vector<uint8_t> isSignalBin(bins, 0);
    // Exclude DC mainlobe (bins 0..3) from noise calculation
    for (size_t k = 0; k < std::min<size_t>(4, bins); ++k) {
        isSignalBin[k] = 2;
    }

    auto integrateAround = [&](double centerBin, uint8_t tag) -> double {
        const int c = static_cast<int>(std::llround(centerBin));
        const int lo = std::max(1, c - static_cast<int>(kMainlobeHalfWidth));
        const int hi = std::min(static_cast<int>(bins) - 1, c + static_cast<int>(kMainlobeHalfWidth));
        double pSum = 0.0;
        for (int k = lo; k <= hi; ++k) {
            if (isSignalBin[static_cast<size_t>(k)] == 0) {
                pSum += power[static_cast<size_t>(k)];
                isSignalBin[static_cast<size_t>(k)] = tag;
            }
        }
        return pSum;
    };

    const double fundPower = integrateAround(exactFundBin, 1);
    if (fundPower <= 1e-30) {
        return res;
    }

    // Calibrate fundamental level (dBFS) for unit-amplitude sine: peak = 2 * sqrt(fundPower) / winSum
    // (Account for Blackman-Harris ENBW by taking sqrt(sum(w^2)) calibration)
    double winSqSum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double t = (2.0 * std::numbers::pi * static_cast<double>(i)) / static_cast<double>(n);
        const double w = 0.35875 - 0.48829 * std::cos(t) +
                         0.14128 * std::cos(2.0 * t) - 0.01168 * std::cos(3.0 * t);
        winSqSum += w * w;
    }
    // For a cosine A*cos(wt), sum of DFT bin power across mainlobe = (A^2 / 4) * n * winSqSum
    const double estAmp = 2.0 * std::sqrt(fundPower / std::max(static_cast<double>(n) * winSqSum, 1e-30));
    res.fundamentalLevelDbfs = math::linearToDb(estAmp, -160.0);
    (void)winSum;

    const size_t maxOrder = std::clamp<size_t>(maxHarmonicOrder, 2, 10);
    double harmPowerSum = 0.0;
    for (size_t h = 2; h <= maxOrder; ++h) {
        const double hBin = exactFundBin * static_cast<double>(h);
        if (hBin + kMainlobeHalfWidth >= static_cast<double>(bins)) break;
        const double hp = integrateAround(hBin, 3);
        harmPowerSum += hp;
        res.harmonicDbc[h - 2] = 10.0 * std::log10(std::max(hp / fundPower, 1e-16));
    }

    double noisePowerSum = 0.0;
    for (size_t k = 4; k < bins; ++k) {
        if (isSignalBin[k] == 0) {
            noisePowerSum += power[k];
        }
    }

    const double thdRatio = std::sqrt(std::max(0.0, harmPowerSum / fundPower));
    const double thdNRatio = std::sqrt(std::max(0.0, (harmPowerSum + noisePowerSum) / fundPower));
    res.thdPercent = thdRatio * 100.0;
    res.thdDb = math::linearToDb(thdRatio, -160.0);
    res.thdPlusNPercent = thdNRatio * 100.0;
    res.thdPlusNDb = math::linearToDb(thdNRatio, -160.0);
    res.sinadDb = 10.0 * std::log10(fundPower / std::max(harmPowerSum + noisePowerSum, 1e-30));
    res.snrDb = 10.0 * std::log10(fundPower / std::max(noisePowerSum, 1e-30));
    return res;
}

// ============================================================================
// TransferFunctionAnalyzer
// ============================================================================

bool TransferFunctionAnalyzer::configure(double sampleRateHz, size_t fftSize) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    if (!fft_.configure(fftSize)) return false;

    sampleRateHz_ = sampleRateHz;
    ws_.prepare(fftSize);
    window_.resize(fftSize);
    bufX_.resize(fftSize);
    bufY_.resize(fftSize);
    for (size_t i = 0; i < fftSize; ++i) {
        window_[i] = 0.5 * (1.0 - std::cos((2.0 * std::numbers::pi * static_cast<double>(i)) /
                                           static_cast<double>(fftSize)));
    }

    const size_t bins = fft_.numBins();
    xRe_.resize(bins); xIm_.resize(bins);
    yRe_.resize(bins); yIm_.resize(bins);
    sxx_.resize(bins); syy_.resize(bins);
    sxyRe_.resize(bins); sxyIm_.resize(bins);
    reset();
    return true;
}

void TransferFunctionAnalyzer::reset() noexcept {
    sxx_.clear();
    syy_.clear();
    sxyRe_.clear();
    sxyIm_.clear();
    frameCount_ = 0;
}

void TransferFunctionAnalyzer::accumulateFrame(const float* refX, const float* outY) noexcept {
    if (!refX || !outY || !fft_.isConfigured()) return;
    ScopedNoDenormals noDenormals;

    const size_t n = fft_.size();
    for (size_t i = 0; i < n; ++i) {
        bufX_[i] = std::clamp(static_cast<double>(math::sanitizeSample(refX[i])), -1e6, 1e6) * window_[i];
        bufY_[i] = std::clamp(static_cast<double>(math::sanitizeSample(outY[i])), -1e6, 1e6) * window_[i];
    }

    fft_.forwardReal(bufX_.data(), xRe_.data(), xIm_.data(), ws_);
    fft_.forwardReal(bufY_.data(), yRe_.data(), yIm_.data(), ws_);

    const size_t bins = fft_.numBins();
    for (size_t k = 0; k < bins; ++k) {
        const double xr = xRe_[k], xi = xIm_[k];
        const double yr = yRe_[k], yi = yIm_[k];
        sxx_[k] += xr * xr + xi * xi;
        syy_[k] += yr * yr + yi * yi;
        // S_xy = conj(X) * Y = (xr - j*xi) * (yr + j*yi)
        sxyRe_[k] += xr * yr + xi * yi;
        sxyIm_[k] += xr * yi - xi * yr;
    }
    ++frameCount_;
}

double TransferFunctionAnalyzer::binFrequencyHz(size_t bin) const noexcept {
    if (!fft_.isConfigured() || bin >= fft_.numBins()) return 0.0;
    return (static_cast<double>(bin) * sampleRateHz_) / static_cast<double>(fft_.size());
}

void TransferFunctionAnalyzer::computeResults(
    float* outMagDb,
    float* outPhaseRad,
    float* outCoherence) const noexcept {
    if (!fft_.isConfigured()) return;
    const size_t bins = fft_.numBins();
    for (size_t k = 0; k < bins; ++k) {
        const double sx = sxx_[k];
        const double sy = syy_[k];
        const double cRe = sxyRe_[k];
        const double cIm = sxyIm_[k];
        const double cMagSq = cRe * cRe + cIm * cIm;

        if (sx > 1e-24) {
            const double hRe = cRe / sx;
            const double hIm = cIm / sx;
            if (outMagDb) {
                outMagDb[k] = static_cast<float>(math::linearToDb(std::hypot(hRe, hIm), -160.0));
            }
            if (outPhaseRad) {
                outPhaseRad[k] = static_cast<float>(std::atan2(hIm, hRe));
            }
        } else {
            if (outMagDb) outMagDb[k] = -160.0f;
            if (outPhaseRad) outPhaseRad[k] = 0.0f;
        }

        if (outCoherence) {
            const double denom = sx * sy;
            outCoherence[k] = (denom > 1e-30)
                ? static_cast<float>(std::clamp(cMagSq / denom, 0.0, 1.0))
                : 0.0f;
        }
    }
}

} // namespace audio_dsp
