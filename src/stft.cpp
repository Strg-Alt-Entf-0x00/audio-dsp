#include <audio_dsp/stft.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace audio_dsp {

void generateWindow(
    WindowType type,
    float* output,
    size_t length,
    bool periodic,
    double kaiserBeta) noexcept {
    if (!output || length == 0) return;
    if (length == 1) {
        output[0] = 1.0f;
        return;
    }

    const double denom = static_cast<double>(periodic ? length : (length - 1));
    const double twoPiOverN = 2.0 * std::numbers::pi / denom;

    switch (type) {
        case WindowType::Hann: {
            for (size_t i = 0; i < length; ++i) {
                const double w = 0.5 * (1.0 - std::cos(twoPiOverN * static_cast<double>(i)));
                output[i] = static_cast<float>(w);
            }
            break;
        }
        case WindowType::SqrtHann: {
            for (size_t i = 0; i < length; ++i) {
                const double w = std::sin(std::numbers::pi * static_cast<double>(i) / denom);
                output[i] = static_cast<float>(std::max(0.0, w));
            }
            break;
        }
        case WindowType::Hamming: {
            for (size_t i = 0; i < length; ++i) {
                const double w = 0.54 - 0.46 * std::cos(twoPiOverN * static_cast<double>(i));
                output[i] = static_cast<float>(w);
            }
            break;
        }
        case WindowType::BlackmanHarris4: {
            // 4-term minimum Blackman-Harris (-92 dB peak sidelobe)
            constexpr double a0 = 0.35875;
            constexpr double a1 = 0.48829;
            constexpr double a2 = 0.14128;
            constexpr double a3 = 0.01168;
            for (size_t i = 0; i < length; ++i) {
                const double p = twoPiOverN * static_cast<double>(i);
                const double w = a0 - a1 * std::cos(p) + a2 * std::cos(2.0 * p) - a3 * std::cos(3.0 * p);
                output[i] = static_cast<float>(std::max(0.0, w));
            }
            break;
        }
        case WindowType::Kaiser: {
            const double beta = std::clamp(std::isfinite(kaiserBeta) ? kaiserBeta : 8.6, 0.0, 25.0);
            const double invI0 = 1.0 / math::besselI0(beta);
            const double halfN = 0.5 * denom;
            for (size_t i = 0; i < length; ++i) {
                const double r = (static_cast<double>(i) - halfN) / halfN;
                const double arg = std::max(0.0, 1.0 - r * r);
                output[i] = static_cast<float>(math::besselI0(beta * std::sqrt(arg)) * invI0);
            }
            break;
        }
        case WindowType::FlatTop: {
            // ISO 18431-2 5-term Flat-Top window (amplitude accuracy < 0.01 dB across bins)
            constexpr double a0 = 0.21557895;
            constexpr double a1 = 0.41663158;
            constexpr double a2 = 0.277263158;
            constexpr double a3 = 0.083578947;
            constexpr double a4 = 0.006947368;
            for (size_t i = 0; i < length; ++i) {
                const double p = twoPiOverN * static_cast<double>(i);
                const double w = a0 - a1 * std::cos(p) + a2 * std::cos(2.0 * p)
                               - a3 * std::cos(3.0 * p) + a4 * std::cos(4.0 * p);
                output[i] = static_cast<float>(w);
            }
            break;
        }
    }
}

double windowCoherentGain(const float* window, size_t length) noexcept {
    if (!window || length == 0) return 1.0;
    double sum = 0.0;
    for (size_t i = 0; i < length; ++i) {
        sum += static_cast<double>(window[i]);
    }
    return sum / static_cast<double>(length);
}

bool StftFrameProcessor::configure(size_t fftSize, size_t hopSize, WindowType windowType) {
    if (!fft_.configure(fftSize) || hopSize == 0 || hopSize > fftSize) {
        return false;
    }
    hopSize_ = hopSize;
    ws_.prepare(fftSize);
    window_.resize(fftSize);
    scratchTime_.resize(fftSize);
    overlapBuffer_.resize(fftSize);

    generateWindow(windowType, window_.data(), fftSize, true);

    // Compute exact COLA overlap normalization factor for analysis*synthesis window sum
    double maxCola = 0.0;
    for (size_t offset = 0; offset < hopSize_; ++offset) {
        double sumSq = 0.0;
        for (size_t pos = offset; pos < fftSize; pos += hopSize_) {
            const double w = static_cast<double>(window_[pos]);
            sumSq += w * w;
        }
        maxCola = std::max(maxCola, sumSq);
    }
    colaScale_ = (maxCola > 1e-9) ? static_cast<float>(1.0 / maxCola) : 1.0f;
    reset();
    return true;
}

void StftFrameProcessor::reset() noexcept {
    overlapBuffer_.clear();
    scratchTime_.clear();
}

void StftFrameProcessor::analyzeFrame(
    const float* timeFrame, float* outRe, float* outIm) noexcept {
    if (!fft_.isConfigured() || !timeFrame || !outRe || !outIm) return;
    simd::multiplyWindow(scratchTime_.data(), timeFrame, window_.data(), fft_.size());
    fft_.forwardReal(scratchTime_.data(), outRe, outIm, ws_);
}

void StftFrameProcessor::synthesizeHop(
    const float* inRe, const float* inIm, float* outHop) noexcept {
    if (!fft_.isConfigured() || !inRe || !inIm || !outHop) return;
    const size_t n = fft_.size();
    fft_.inverseReal(inRe, inIm, scratchTime_.data(), ws_);
    simd::multiplyWindow(scratchTime_.data(), scratchTime_.data(), window_.data(), n);
    simd::addScaled(overlapBuffer_.data(), scratchTime_.data(), colaScale_, n);

    std::memcpy(outHop, overlapBuffer_.data(), hopSize_ * sizeof(float));
    const size_t tail = n - hopSize_;
    if (tail > 0) {
        std::memmove(overlapBuffer_.data(), overlapBuffer_.data() + hopSize_, tail * sizeof(float));
    }
    std::memset(overlapBuffer_.data() + tail, 0, hopSize_ * sizeof(float));
}

} // namespace audio_dsp
