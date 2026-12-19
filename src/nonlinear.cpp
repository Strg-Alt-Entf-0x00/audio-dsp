#include <audio_dsp/nonlinear.h>

#include <algorithm>
#include <cmath>

namespace audio_dsp {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTubeBias = 0.25;
constexpr double kAdaaTol = 1e-5;

inline double logCoshSafe(double x) noexcept {
    const double ax = std::abs(x);
    return ax + std::log1p(std::exp(-2.0 * ax)) - 0.69314718055994530942;
}

} // namespace

bool Waveshaper::configure(const WaveshaperConfig& config) {
    if (!std::isfinite(config.sampleRateHz) || config.sampleRateHz < 8000.0 || config.sampleRateHz > 384000.0) {
        return false;
    }
    if (config.channels == 0 || config.channels > kMaxChannels) {
        return false;
    }

    config_ = config;
    config_.driveDb = std::clamp(std::isfinite(config.driveDb) ? config.driveDb : 0.0, -24.0, 36.0);
    config_.outputTrimDb = std::clamp(std::isfinite(config.outputTrimDb) ? config.outputTrimDb : 0.0, -24.0, 24.0);
    config_.wetMix = std::clamp(std::isfinite(config.wetMix) ? config.wetMix : 1.0, 0.0, 1.0);

    // Snap oversampling factor to valid power-of-two in {1, 2, 4, 8, 16}
    size_t os = 1;
    if (config.oversamplingFactor >= 16) os = 16;
    else if (config.oversamplingFactor >= 8) os = 8;
    else if (config.oversamplingFactor >= 4) os = 4;
    else if (config.oversamplingFactor >= 2) os = 2;
    config_.oversamplingFactor = os;

    driveLin_ = math::dbToLinear(config_.driveDb);
    trimLin_ = math::dbToLinear(config_.outputTrimDb);

    if (!oversampler_.configure(config_.channels, os, config_.oversampleMode, kChunkFrames)) {
        return false;
    }
    for (size_t ch = 0; ch < config_.channels; ++ch) {
        dcBlockers_[ch].configure(config_.sampleRateHz, 12.0);
    }

    chunkIn_.resize(kChunkFrames);
    chunkOs_.resize(kChunkFrames * os);
    chunkOut_.resize(kChunkFrames);
    reset();
    return true;
}

void Waveshaper::setDriveDb(double driveDb) noexcept {
    config_.driveDb = std::clamp(std::isfinite(driveDb) ? driveDb : 0.0, -24.0, 36.0);
    driveLin_ = math::dbToLinear(config_.driveDb);
}

void Waveshaper::setOutputTrimDb(double outputTrimDb) noexcept {
    config_.outputTrimDb = std::clamp(std::isfinite(outputTrimDb) ? outputTrimDb : 0.0, -24.0, 24.0);
    trimLin_ = math::dbToLinear(config_.outputTrimDb);
}

void Waveshaper::setWetMix(double wetMix) noexcept {
    config_.wetMix = std::clamp(std::isfinite(wetMix) ? wetMix : 1.0, 0.0, 1.0);
}

void Waveshaper::reset() noexcept {
    oversampler_.reset();
    for (size_t ch = 0; ch < config_.channels; ++ch) {
        adaa_[ch].reset();
        dcBlockers_[ch].reset();
    }
}

double Waveshaper::latencySamples() const noexcept {
    double lat = (config_.channels > 0) ? oversampler_.latency1xFrames() : 0.0;
    const double os = static_cast<double>(std::max<size_t>(1, config_.oversamplingFactor));
    if (config_.antialias == AntialiasMode::Adaa1) {
        lat += 0.5 / os;
    } else if (config_.antialias == AntialiasMode::Adaa2) {
        lat += 1.0 / os;
    }
    return lat;
}

double Waveshaper::evalCurve(double x) const noexcept {
    switch (config_.curve) {
        case NonlinearCurve::HardClip:
            return std::clamp(x, -1.0, 1.0);
        case NonlinearCurve::SoftClipCubic:
            if (x <= -1.5) return -1.0;
            if (x >= 1.5) return 1.0;
            return x - (4.0 / 27.0) * x * x * x;
        case NonlinearCurve::Tanh:
            return std::tanh(x);
        case NonlinearCurve::Arctan:
            return (2.0 / kPi) * std::atan(kHalfPi * x);
        case NonlinearCurve::TubeAsymmetric:
            return std::tanh(x + kTubeBias) - std::tanh(kTubeBias);
        case NonlinearCurve::TapeSaturation:
            return x / std::sqrt(1.0 + x * x);
    }
    return x;
}

double Waveshaper::evalF1(double x) const noexcept {
    switch (config_.curve) {
        case NonlinearCurve::HardClip: {
            const double ax = std::abs(x);
            return (ax <= 1.0) ? (0.5 * x * x) : (ax - 0.5);
        }
        case NonlinearCurve::SoftClipCubic: {
            const double ax = std::abs(x);
            if (ax <= 1.5) {
                const double x2 = x * x;
                return 0.5 * x2 - (1.0 / 27.0) * x2 * x2;
            }
            return ax - (9.0 / 16.0);
        }
        case NonlinearCurve::Tanh:
            return logCoshSafe(x);
        case NonlinearCurve::Arctan: {
            const double u = kHalfPi * x;
            return (4.0 / (kPi * kPi)) * (u * std::atan(u) - 0.5 * std::log1p(u * u));
        }
        case NonlinearCurve::TubeAsymmetric:
            return logCoshSafe(x + kTubeBias) - x * std::tanh(kTubeBias) - logCoshSafe(kTubeBias);
        case NonlinearCurve::TapeSaturation:
            return std::sqrt(1.0 + x * x) - 1.0;
    }
    return 0.5 * x * x;
}

double Waveshaper::evalF2(double x) const noexcept {
    switch (config_.curve) {
        case NonlinearCurve::HardClip: {
            const double ax = std::abs(x);
            if (ax <= 1.0) {
                return (1.0 / 6.0) * x * x * x;
            }
            const double sgn = (x >= 0.0) ? 1.0 : -1.0;
            return sgn * (0.5 * x * x - 0.5 * ax + (1.0 / 6.0));
        }
        case NonlinearCurve::SoftClipCubic: {
            const double ax = std::abs(x);
            if (ax <= 1.5) {
                const double x2 = x * x;
                return (1.0 / 6.0) * x2 * x - (1.0 / 135.0) * x2 * x2 * x;
            }
            const double sgn = (x >= 0.0) ? 1.0 : -1.0;
            return sgn * (0.5 * x * x - (9.0 / 16.0) * ax + (9.0 / 40.0));
        }
        case NonlinearCurve::Arctan: {
            const double u = kHalfPi * x;
            const double g2 = 0.5 * (u * u - 1.0) * std::atan(u) + 0.5 * u * (1.0 - std::log1p(u * u));
            return (8.0 / (kPi * kPi * kPi)) * g2;
        }
        case NonlinearCurve::TapeSaturation: {
            return 0.5 * (x * std::sqrt(1.0 + x * x) + std::asinh(x)) - x;
        }
        case NonlinearCurve::Tanh:
        case NonlinearCurve::TubeAsymmetric: {
            // High-precision 4-point Gauss-Legendre integration of F1 from 0 to x
            // Nodes & weights on [0, 1]
            static constexpr double kNodes[4] = {
                0.06943184420297371, 0.33000947820757187,
                0.66999052179242813, 0.93056815579702629
            };
            static constexpr double kWeights[4] = {
                0.17392742256872693, 0.32607257743127307,
                0.32607257743127307, 0.17392742256872693
            };
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) {
                acc += kWeights[k] * evalF1(x * kNodes[k]);
            }
            return x * acc;
        }
    }
    return 0.0;
}

double Waveshaper::processAdaaSample(double x, AdaaChannelState& st) const noexcept {
    if (config_.antialias == AntialiasMode::None) {
        return evalCurve(x);
    }

    if (!st.initialized) {
        st.x1 = x;
        st.x2 = x;
        st.f1Prev = evalF1(x);
        st.f2Prev = (config_.antialias == AntialiasMode::Adaa2) ? evalF2(x) : 0.0;
        st.d1Prev = evalCurve(x);
        st.initialized = true;
        return evalCurve(x);
    }

    const double f1Cur = evalF1(x);
    if (config_.antialias == AntialiasMode::Adaa1) {
        const double dx = x - st.x1;
        const double y = (std::abs(dx) < kAdaaTol)
            ? evalCurve(0.5 * (x + st.x1))
            : (f1Cur - st.f1Prev) / dx;
        st.x1 = x;
        st.f1Prev = f1Cur;
        return y;
    }

    // 2nd-Order ADAA (Parker et al., DAFx 2016):
    // D1(x_n, x_{n-1}) = (F2(x_n) - F2(x_{n-1})) / (x_n - x_{n-1})
    // y_n = 2 / (x_n - x_{n-2}) * (D1(x_n, x_{n-1}) - D1(x_{n-1}, x_{n-2}))
    const double f2Cur = evalF2(x);
    const double dx01 = x - st.x1;
    const double d1Cur = (std::abs(dx01) < kAdaaTol)
        ? evalF1(0.5 * (x + st.x1))
        : (f2Cur - st.f2Prev) / dx01;

    const double dx02 = x - st.x2;
    double y = 0.0;
    if (std::abs(dx02) >= kAdaaTol) {
        y = (2.0 / dx02) * (d1Cur - st.d1Prev);
    } else {
        // Numerically stable midpoint fallback when x_n ~= x_{n-2}
        const double xm = 0.5 * (x + st.x2);
        const double dxm = xm - st.x1;
        if (std::abs(dxm) >= kAdaaTol) {
            y = (2.0 / (dxm * dxm)) * (evalF2(xm) - st.f2Prev - st.f1Prev * dxm);
        } else {
            y = evalCurve(0.5 * (xm + st.x1));
        }
    }

    st.x2 = st.x1;
    st.x1 = x;
    st.f1Prev = f1Cur;
    st.f2Prev = f2Cur;
    st.d1Prev = d1Cur;
    return y;
}

void Waveshaper::processPlanar(const PlanarAudioView<float>& view) noexcept {
    if (!view.valid() || config_.channels == 0) return;
    ScopedNoDenormals noDenormals;

    const size_t chCount = std::min(view.channelCount, config_.channels);
    const size_t os = std::max<size_t>(1, config_.oversamplingFactor);
    const double wet = config_.wetMix;
    const double dry = 1.0 - wet;

    for (size_t ch = 0; ch < chCount; ++ch) {
        float* channelBuf = view.channels[ch];
        if (!channelBuf) continue;

        auto& st = adaa_[ch];
        auto& dc = dcBlockers_[ch];

        size_t offset = 0;
        while (offset < view.frameCount) {
            const size_t chunk = std::min(kChunkFrames, view.frameCount - offset);
            for (size_t i = 0; i < chunk; ++i) {
                chunkIn_[i] = static_cast<float>(
                    std::clamp(static_cast<double>(math::sanitizeSample(channelBuf[offset + i])), -1e6, 1e6));
            }

            if (os == 1) {
                for (size_t i = 0; i < chunk; ++i) {
                    const double xDry = static_cast<double>(chunkIn_[i]);
                    double yWet = processAdaaSample(xDry * driveLin_, st) * trimLin_;
                    if (config_.dcBlock) {
                        yWet = static_cast<double>(dc.processSample(static_cast<float>(yWet)));
                    }
                    const double out = dry * xDry + wet * yWet;
                    channelBuf[offset + i] = std::isfinite(out) ? static_cast<float>(std::clamp(out, -1e6, 1e6)) : 0.0f;
                }
            } else {
                const size_t osCount = chunk * os;
                oversampler_.upsampleChannel(ch, chunkIn_.data(), chunkOs_.data(), chunk);
                for (size_t i = 0; i < osCount; ++i) {
                    const double xOs = std::clamp(static_cast<double>(chunkOs_[i]) * driveLin_, -1e6, 1e6);
                    chunkOs_[i] = static_cast<float>(processAdaaSample(xOs, st) * trimLin_);
                }
                oversampler_.downsampleChannel(ch, chunkOs_.data(), chunkOut_.data(), chunk);
                for (size_t i = 0; i < chunk; ++i) {
                    const double xDry = static_cast<double>(chunkIn_[i]);
                    double yWet = static_cast<double>(chunkOut_[i]);
                    if (config_.dcBlock) {
                        yWet = static_cast<double>(dc.processSample(static_cast<float>(yWet)));
                    }
                    const double out = dry * xDry + wet * yWet;
                    channelBuf[offset + i] = std::isfinite(out) ? static_cast<float>(std::clamp(out, -1e6, 1e6)) : 0.0f;
                }
            }

            offset += chunk;
        }
    }
}

void Waveshaper::processInterleaved(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0 || config_.channels == 0) return;
    ScopedNoDenormals noDenormals;

    // Process in chunks using temporary channel deinterleaving into stack/chunk buffers
    const size_t chCount = config_.channels;
    std::array<std::array<float, kChunkFrames>, kMaxChannels> planarChunk{};
    std::array<float*, kMaxChannels> ptrs{};
    for (size_t ch = 0; ch < chCount; ++ch) ptrs[ch] = planarChunk[ch].data();

    size_t offset = 0;
    while (offset < frameCount) {
        const size_t chunk = std::min(kChunkFrames, frameCount - offset);
        for (size_t i = 0; i < chunk; ++i) {
            for (size_t ch = 0; ch < chCount; ++ch) {
                planarChunk[ch][i] = interleavedSamples[(offset + i) * chCount + ch];
            }
        }
        PlanarAudioView<float> view{ptrs.data(), chCount, chunk};
        processPlanar(view);
        for (size_t i = 0; i < chunk; ++i) {
            for (size_t ch = 0; ch < chCount; ++ch) {
                interleavedSamples[(offset + i) * chCount + ch] = planarChunk[ch][i];
            }
        }
        offset += chunk;
    }
}

} // namespace audio_dsp
