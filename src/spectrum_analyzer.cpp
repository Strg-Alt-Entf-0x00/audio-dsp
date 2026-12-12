#include <audio_dsp/spectrum_analyzer.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

SpectrumAnalyzer::SpectrumAnalyzer() {
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(kFftSize);
    for (size_t i = 0; i < kFftSize; ++i) {
        hannWindow_[i] = static_cast<float>(0.5 * (1.0 - std::cos(twoPiOverN * static_cast<double>(i))));
    }

    // Precompute bit-reversal indices for kFftSize (2048 = 2^11).
    size_t bits = 0;
    while ((size_t{1} << bits) < kFftSize) {
        ++bits;
    }
    for (size_t i = 0; i < kFftSize; ++i) {
        size_t rev = 0;
        size_t x = i;
        for (size_t b = 0; b < bits; ++b) {
            rev = (rev << 1u) | (x & 1u);
            x >>= 1u;
        }
        bitReverse_[i] = rev;
    }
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
    std::lock_guard<std::mutex> lock(bandsMutex_);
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

void SpectrumAnalyzer::computeSingleChannelSpectrum(
    size_t channelIndex,
    size_t endPos,
    std::array<float, kFftSize / 2>& outMagnitudes) const {
    std::array<float, kFftSize> re{};
    std::array<float, kFftSize> im{};

    const size_t startPos = endPos - kFftSize;
    for (size_t i = 0; i < kFftSize; ++i) {
        const float sample = ring_[channelIndex][(startPos + i) & (kRingSize - 1)]
                                 .load(std::memory_order_relaxed);
        re[bitReverse_[i]] = sample * hannWindow_[i];
    }

    // Iterative radix-2 Cooley-Tukey FFT
    for (size_t len = 2; len <= kFftSize; len <<= 1u) {
        const double angle = -2.0 * std::numbers::pi / static_cast<double>(len);
        const float wLenRe = static_cast<float>(std::cos(angle));
        const float wLenIm = static_cast<float>(std::sin(angle));
        const size_t half = len >> 1u;

        for (size_t i = 0; i < kFftSize; i += len) {
            float wRe = 1.0f;
            float wIm = 0.0f;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;

                const float tRe = re[v] * wRe - im[v] * wIm;
                const float tIm = re[v] * wIm + im[v] * wRe;

                re[v] = re[u] - tRe;
                im[v] = im[u] - tIm;
                re[u] += tRe;
                im[u] += tIm;

                const float nextWRe = wRe * wLenRe - wIm * wLenIm;
                wIm = wRe * wLenIm + wIm * wLenRe;
                wRe = nextWRe;
            }
        }
    }

    // Scale to single-sided amplitude spectrum (Hann coherent gain = 0.5)
    const float scale = 4.0f / static_cast<float>(kFftSize);
    for (size_t k = 0; k < kFftSize / 2; ++k) {
        outMagnitudes[k] = std::hypot(re[k], im[k]) * scale;
    }
}

void SpectrumAnalyzer::computeMagnitudeSpectrum(std::array<float, kFftSize / 2>& outMagnitudes) const {
    const size_t endPos = writePos_.load(std::memory_order_acquire);
    std::array<float, kFftSize / 2> leftMagnitudes{};
    std::array<float, kFftSize / 2> rightMagnitudes{};
    computeSingleChannelSpectrum(0, endPos, leftMagnitudes);
    computeSingleChannelSpectrum(1, endPos, rightMagnitudes);

    for (size_t k = 0; k < outMagnitudes.size(); ++k) {
        outMagnitudes[k] = std::sqrt(
            0.5f * (leftMagnitudes[k] * leftMagnitudes[k] +
                    rightMagnitudes[k] * rightMagnitudes[k]));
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

    std::lock_guard<std::mutex> lock(bandsMutex_);
    if (smoothedBands_.size() != bandCount) {
        smoothedBands_.assign(bandCount, 0.0f);
    }

    std::array<float, kFftSize / 2> mags{};
    computeMagnitudeSpectrum(mags);

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    const double minFreq = 25.0;
    const double maxFreq = std::min(19500.0, sr * 0.48);
    const double logRatio = std::log(maxFreq / minFreq);
    const double binHz = sr / static_cast<double>(kFftSize);

    constexpr float kMinDb = -72.0f;
    constexpr float kMaxDb = 0.0f;

    for (size_t b = 0; b < bandCount; ++b) {
        const double f0 = minFreq * std::exp(logRatio * (static_cast<double>(b) / static_cast<double>(bandCount)));
        const double f1 = minFreq * std::exp(logRatio * (static_cast<double>(b + 1) / static_cast<double>(bandCount)));

        size_t bin0 = static_cast<size_t>(std::floor(f0 / binHz));
        size_t bin1 = static_cast<size_t>(std::ceil(f1 / binHz));
        bin0 = std::clamp<size_t>(bin0, 1, kFftSize / 2 - 1);
        bin1 = std::clamp<size_t>(std::max(bin0 + 1, bin1), bin0 + 1, kFftSize / 2);

        float peakMag = 0.0f;
        for (size_t k = bin0; k < bin1; ++k) {
            peakMag = std::max(peakMag, mags[k]);
        }

        const float db = 20.0f * std::log10(std::max(1e-7f, peakMag));
        const float norm = std::clamp((db - kMinDb) / (kMaxDb - kMinDb), 0.0f, 1.0f);

        // Fast attack, smooth exponential decay
        const float prev = smoothedBands_[b];
        smoothedBands_[b] = (norm > prev) ? (prev * 0.25f + norm * 0.75f) : (prev * smoothing + norm * (1.0f - smoothing));
    }

    return smoothedBands_;
}

double SpectrumAnalyzer::dominantFrequencyHz() const {
    std::array<float, kFftSize / 2> mags{};
    computeMagnitudeSpectrum(mags);

    size_t bestBin = 1;
    float bestMag = mags[1];
    for (size_t k = 2; k < kFftSize / 2 - 1; ++k) {
        if (mags[k] > bestMag) {
            bestMag = mags[k];
            bestBin = k;
        }
    }
    if (bestMag <= 1e-12f) {
        return 0.0;
    }

    // Parabolic interpolation around peak bin for sub-bin frequency precision
    const float alpha = mags[bestBin - 1];
    const float beta = mags[bestBin];
    const float gamma = mags[bestBin + 1];
    const float denom = alpha - 2.0f * beta + gamma;
    const double delta = (std::abs(denom) > 1e-12f) ? 0.5 * static_cast<double>(alpha - gamma) / static_cast<double>(denom) : 0.0;

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    return (static_cast<double>(bestBin) + std::clamp(delta, -0.5, 0.5)) * sr / static_cast<double>(kFftSize);
}

} // namespace audio_dsp
