#include <audio_dsp/spectrum_analyzer.h>
#include <audio_dsp/core.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

SpectrumAnalyzer::SpectrumAnalyzer() {
    rebuildWindowLocked(kFftSize, WindowType::Hann);
}

void SpectrumAnalyzer::rebuildWindowLocked(size_t fftSize, WindowType type) {
    fft_.configure(fftSize);
    windowType_ = type;
    window_.resize(fftSize);
    generateWindow(type, window_.data(), fftSize, true);
    const double cg = std::max(1e-6, windowCoherentGain(window_.data(), fftSize));
    // Single-sided amplitude scaling: 2 / (N * coherentGain)
    windowScale_ = static_cast<float>(2.0 / (static_cast<double>(fftSize) * cg));
    activeFftSize_.store(fftSize, std::memory_order_release);
}

bool SpectrumAnalyzer::setFftSize(size_t fftSize) {
    if (fftSize < 256 || fftSize > kMaxFftSize || (fftSize & (fftSize - 1)) != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(analysisMutex_);
    rebuildWindowLocked(fftSize, windowType_);
    return true;
}

void SpectrumAnalyzer::setWindowType(WindowType type) {
    std::lock_guard<std::mutex> lock(analysisMutex_);
    rebuildWindowLocked(fft_.size(), type);
}

void SpectrumAnalyzer::setSampleRate(double sampleRateHz) noexcept {
    if (std::isfinite(sampleRateHz) && sampleRateHz >= 8000.0 && sampleRateHz <= 384000.0) {
        sampleRateHz_.store(sampleRateHz, std::memory_order_release);
    }
}

void SpectrumAnalyzer::reset() noexcept {
    for (auto& channel : ring_) {
        for (auto& sample : channel) {
            sample.store(0.0f, std::memory_order_relaxed);
        }
    }
    writePos_.store(0, std::memory_order_release);
    std::lock_guard<std::mutex> lock(analysisMutex_);
    std::fill(smoothedBands_.begin(), smoothedBands_.end(), 0.0f);
}

void SpectrumAnalyzer::pushInterleaved(const float* samples, size_t frameCount, int channels) noexcept {
    if (!samples || frameCount == 0 || channels <= 0) {
        return;
    }

    const size_t ch = static_cast<size_t>(channels);
    size_t pos = writePos_.load(std::memory_order_relaxed);

    for (size_t f = 0; f < frameCount; ++f) {
        const float* frame = samples + f * ch;
        double left = 0.0;
        double right = 0.0;
        if (ch == 1) {
            if (std::isfinite(frame[0])) {
                left = frame[0];
            }
            right = left;
        } else if (ch == 2) {
            left = std::isfinite(frame[0]) ? frame[0] : 0.0;
            right = std::isfinite(frame[1]) ? frame[1] : 0.0;
        } else {
            for (size_t c = 0; c < ch; ++c) {
                const double sample = std::isfinite(frame[c]) ? frame[c] : 0.0;
                left += sample;
            }
            left /= static_cast<double>(ch);
            right = left;
        }
        const size_t ringIndex = pos & (kRingSize - 1);
        ring_[0][ringIndex].store(static_cast<float>(std::clamp(left, -4.0, 4.0)), std::memory_order_relaxed);
        ring_[1][ringIndex].store(static_cast<float>(std::clamp(right, -4.0, 4.0)), std::memory_order_relaxed);
        ++pos;
    }

    writePos_.store(pos, std::memory_order_release);
}

void SpectrumAnalyzer::computeMagnitudeSpectrumLocked(std::vector<float>& outMagnitudes) const {
    const size_t n = fft_.size();
    const size_t half = n / 2;
    const size_t endPos = writePos_.load(std::memory_order_acquire);
    const size_t startPos = endPos - n;

    // Pack stereo L (real) and R (imag) into ONE N-point complex FFT (2x faster than 2 FFTs)
    // and separate via Hermitian symmetry:
    //   X_L[k] = 0.5 * (Z[k] + conj(Z[N-k]))
    //   X_R[k] = -0.5j * (Z[k] - conj(Z[N-k]))
    std::vector<float> re(n);
    std::vector<float> im(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t idx = (startPos + i) & (kRingSize - 1);
        const float w = window_[i];
        re[i] = ring_[0][idx].load(std::memory_order_relaxed) * w;
        im[i] = ring_[1][idx].load(std::memory_order_relaxed) * w;
    }

    fft_.complexTransform(re.data(), im.data(), false);

    outMagnitudes.resize(half);
    const float scale = windowScale_;
    // DC bin (k = 0)
    {
        const float l0 = re[0] * scale;
        const float r0 = im[0] * scale;
        outMagnitudes[0] = std::sqrt(0.5f * (l0 * l0 + r0 * r0));
    }
    for (size_t k = 1; k < half; ++k) {
        const size_t nk = n - k;
        const float z1r = re[k];
        const float z1i = im[k];
        const float z2r = re[nk];
        const float z2i = im[nk];

        const float lr = 0.5f * (z1r + z2r);
        const float li = 0.5f * (z1i - z2i);
        const float rr = 0.5f * (z1i + z2i);
        const float ri = 0.5f * (z2r - z1r);

        const float magSqL = lr * lr + li * li;
        const float magSqR = rr * rr + ri * ri;
        outMagnitudes[k] = std::sqrt(0.5f * (magSqL + magSqR)) * scale;
    }
}

std::vector<float> SpectrumAnalyzer::computeBands(size_t bandCount, float smoothing) {
    if (bandCount == 0) {
        return {};
    }
    bandCount = std::min<size_t>(bandCount, 128);
    if (!std::isfinite(smoothing)) {
        smoothing = 0.72f;
    }
    smoothing = std::clamp(smoothing, 0.0f, 0.96f);

    std::lock_guard<std::mutex> lock(analysisMutex_);
    if (smoothedBands_.size() != bandCount) {
        smoothedBands_.assign(bandCount, 0.0f);
    }

    std::vector<float> mags;
    computeMagnitudeSpectrumLocked(mags);
    const size_t half = mags.size();

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    const double minFreq = 25.0;
    const double maxFreq = std::min(19500.0, sr * 0.48);
    const double logRatio = std::log(maxFreq / minFreq);
    const double binHz = sr / static_cast<double>(fft_.size());

    constexpr float kMinDb = -72.0f;
    constexpr float kMaxDb = 0.0f;

    for (size_t b = 0; b < bandCount; ++b) {
        const double f0 = minFreq * std::exp(logRatio * (static_cast<double>(b) / static_cast<double>(bandCount)));
        const double f1 = minFreq * std::exp(logRatio * (static_cast<double>(b + 1) / static_cast<double>(bandCount)));

        size_t bin0 = static_cast<size_t>(std::floor(f0 / binHz));
        size_t bin1 = static_cast<size_t>(std::ceil(f1 / binHz));
        bin0 = std::clamp<size_t>(bin0, 1, half - 1);
        bin1 = std::clamp<size_t>(std::max(bin0 + 1, bin1), bin0 + 1, half);

        float peakMag = 0.0f;
        for (size_t k = bin0; k < bin1; ++k) {
            peakMag = std::max(peakMag, mags[k]);
        }

        const float db = 20.0f * std::log10(std::max(1e-7f, peakMag));
        const float norm = std::clamp((db - kMinDb) / (kMaxDb - kMinDb), 0.0f, 1.0f);

        const float prev = smoothedBands_[b];
        smoothedBands_[b] = (norm > prev) ? (prev * 0.25f + norm * 0.75f)
                                          : (prev * smoothing + norm * (1.0f - smoothing));
    }

    return smoothedBands_;
}

std::vector<float> SpectrumAnalyzer::computeOctaveBandsDb(size_t bandsPerOctave) const {
    bandsPerOctave = std::clamp<size_t>(bandsPerOctave, 1, 12);
    std::lock_guard<std::mutex> lock(analysisMutex_);

    std::vector<float> mags;
    computeMagnitudeSpectrumLocked(mags);
    const size_t half = mags.size();

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    const double binHz = sr / static_cast<double>(fft_.size());
    const double maxFreq = std::min(20000.0, sr * 0.48);
    const double factor = std::pow(2.0, 1.0 / static_cast<double>(bandsPerOctave));
    const double halfFactor = std::sqrt(factor);

    std::vector<float> outDb;
    for (double fc = 20.0; fc <= maxFreq; fc *= factor) {
        const double f0 = fc / halfFactor;
        const double f1 = fc * halfFactor;
        size_t bin0 = static_cast<size_t>(std::floor(f0 / binHz));
        size_t bin1 = static_cast<size_t>(std::ceil(f1 / binHz));
        bin0 = std::clamp<size_t>(bin0, 1, half - 1);
        bin1 = std::clamp<size_t>(std::max(bin0 + 1, bin1), bin0 + 1, half);

        double energy = 0.0;
        for (size_t k = bin0; k < bin1; ++k) {
            const double m = static_cast<double>(mags[k]);
            energy += m * m;
        }
        const double rms = std::sqrt(energy / static_cast<double>(bin1 - bin0));
        outDb.push_back(static_cast<float>(math::linearToDb(rms, -120.0)));
    }
    return outDb;
}

double SpectrumAnalyzer::dominantFrequencyHz() const {
    std::lock_guard<std::mutex> lock(analysisMutex_);
    std::vector<float> mags;
    computeMagnitudeSpectrumLocked(mags);
    const size_t half = mags.size();
    if (half < 3) return 0.0;

    size_t bestBin = 1;
    float bestMag = mags[1];
    for (size_t k = 2; k < half - 1; ++k) {
        if (mags[k] > bestMag) {
            bestMag = mags[k];
            bestBin = k;
        }
    }
    if (bestMag <= 1e-12f) {
        return 0.0;
    }

    // Parabolic interpolation in log-magnitude domain (exact for Gaussian, highly accurate for Hann)
    const double alpha = std::log(std::max(1e-12, static_cast<double>(mags[bestBin - 1])));
    const double beta = std::log(std::max(1e-12, static_cast<double>(mags[bestBin])));
    const double gamma = std::log(std::max(1e-12, static_cast<double>(mags[bestBin + 1])));
    const double denom = alpha - 2.0 * beta + gamma;
    const double delta = (std::abs(denom) > 1e-12) ? 0.5 * (alpha - gamma) / denom : 0.0;

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    return (static_cast<double>(bestBin) + std::clamp(delta, -0.5, 0.5)) * sr /
           static_cast<double>(fft_.size());
}

double SpectrumAnalyzer::stereoCorrelation() const noexcept {
    const size_t n = activeFftSize_.load(std::memory_order_acquire);
    const size_t endPos = writePos_.load(std::memory_order_acquire);
    const size_t startPos = endPos - n;

    double sumLR = 0.0;
    double sumLL = 0.0;
    double sumRR = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t idx = (startPos + i) & (kRingSize - 1);
        const double l = static_cast<double>(ring_[0][idx].load(std::memory_order_relaxed));
        const double r = static_cast<double>(ring_[1][idx].load(std::memory_order_relaxed));
        sumLR += l * r;
        sumLL += l * l;
        sumRR += r * r;
    }
    const double denom = std::sqrt(sumLL * sumRR);
    if (denom < 1e-18) {
        return 0.0;
    }
    return std::clamp(sumLR / denom, -1.0, 1.0);
}

} // namespace audio_dsp
