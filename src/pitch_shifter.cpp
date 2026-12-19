#include "audio_dsp/pitch_shifter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

#include "audio_dsp/core.h"

namespace audio_dsp {

void PitchShifter::configure(const PitchShiftConfig& config) {
    config_ = config;
    config_.sampleRateHz = std::clamp(config_.sampleRateHz, 8000, 384000);
    config_.channels = std::clamp(config_.channels, 1, 8);

    stretcher_.configure(config_.sampleRateHz, config_.channels, config_.stretchMode);

    cepFftSize_ = (config_.sampleRateHz >= 88200) ? 2048 : 1024;
    cepFft_.configure(cepFftSize_);
    cepFftWs_.prepare(cepFftSize_);
    cepWindow_.resize(cepFftSize_);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(cepFftSize_);
    for (std::size_t i = 0; i < cepFftSize_; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(twoPiOverN * static_cast<double>(i)));
        cepWindow_[i] = static_cast<float>(std::sqrt(std::max(0.0, hann)));
    }
    cepSpecRe_.assign(cepFftSize_ / 2 + 1, 0.0f);
    cepSpecIm_.assign(cepFftSize_ / 2 + 1, 0.0f);
    cepReal_.assign(cepFftSize_, 0.0f);
    cepOrigEnv_.assign(cepFftSize_ / 2 + 1, 0.0f);
    cepShiftEnv_.assign(cepFftSize_ / 2 + 1, 0.0f);

    configured_ = true;
    setPitchRatio(pitchRatio_);
    reset();
}

void PitchShifter::setSemitones(double semitones) {
    const double s = std::clamp(std::isfinite(semitones) ? semitones : 0.0, -24.0, 24.0);
    semitones_ = s;
    setPitchRatio(std::pow(2.0, s / 12.0));
}

void PitchShifter::setPitchRatio(double ratio) {
    const double r = std::clamp(std::isfinite(ratio) ? ratio : 1.0, 0.25, 4.0);
    pitchRatio_ = r;
    semitones_ = 12.0 * std::log2(r);

    if (!configured_) {
        return;
    }

    // To shift pitch by factor `r` while preserving exact duration:
    // 1. Time-stretch at speed = 1/r (duration becomes r * original, pitch unchanged)
    // 2. Resample from (sampleRate * r) -> sampleRate (duration becomes 1/r * r = original,
    //    pitch multiplies by r!).
    stretcher_.setExtendedSpeed(1.0 / pitchRatio_);
    resampler_.configure(
        static_cast<double>(config_.sampleRateHz) * pitchRatio_,
        static_cast<double>(config_.sampleRateHz),
        static_cast<std::size_t>(config_.channels),
        config_.resamplerQuality);
}

void PitchShifter::reset() noexcept {
    stretcher_.reset();
    resampler_.reset();
    outputBuf_.clear();
    origHistory_.clear();
    outputReadFrame_ = 0;
}

void PitchShifter::pushInterleaved(const float* samples, std::size_t frameCount) {
    if (!samples || frameCount == 0) {
        return;
    }
    if (!configured_) {
        configure(PitchShiftConfig{});
    }

    ScopedNoDenormals noDenormals;
    const std::size_t ch = static_cast<std::size_t>(config_.channels);

    // Exact bypass when pitchRatio ~= 1.0
    if (std::abs(pitchRatio_ - 1.0) < 1e-4) {
        const std::size_t prev = outputBuf_.size();
        outputBuf_.resize(prev + frameCount * ch);
        for (std::size_t i = 0; i < frameCount * ch; ++i) {
            outputBuf_[prev + i] = math::sanitizeSample(samples[i]);
        }
        return;
    }

    if (config_.preserveFormants) {
        const std::size_t prev = origHistory_.size();
        origHistory_.resize(prev + frameCount * ch);
        for (std::size_t i = 0; i < frameCount * ch; ++i) {
            origHistory_[prev + i] = math::sanitizeSample(samples[i]);
        }
    }

    stretcher_.pushInterleaved(samples, frameCount);
    drainStretcherToResampler();
}

void PitchShifter::drainStretcherToResampler() {
    const std::size_t ch = static_cast<std::size_t>(config_.channels);
    const std::size_t avail = stretcher_.availableFrames();
    if (avail == 0) {
        return;
    }

    stretchedTemp_.resize(avail * ch);
    const std::size_t popped = stretcher_.popInterleaved(stretchedTemp_.data(), avail);
    if (popped == 0) {
        return;
    }

    const std::size_t maxOut =
        static_cast<std::size_t>(std::ceil(static_cast<double>(popped) * resampler_.ratio())) + 64;
    resampledTemp_.resize(maxOut * ch);
    const std::size_t produced = resampler_.processInterleaved(
        stretchedTemp_.data(), popped, resampledTemp_.data(), maxOut);

    if (produced > 0) {
        const std::size_t prev = outputBuf_.size();
        outputBuf_.resize(prev + produced * ch);
        std::memcpy(outputBuf_.data() + prev, resampledTemp_.data(), produced * ch * sizeof(float));
    }
}

void PitchShifter::computeCepstralEnvelope(const float* timeFrame,
                                           std::size_t fftSize,
                                           std::vector<float>& outLogEnv) {
    const std::size_t bins = fftSize / 2 + 1;
    cepFft_.forwardReal(timeFrame, cepSpecRe_.data(), cepSpecIm_.data(), cepFftWs_);

    // Log magnitude spectrum -> symmetric real-even spectrum for real cepstrum
    for (std::size_t k = 0; k < bins; ++k) {
        const float mag = std::hypot(cepSpecRe_[k], cepSpecIm_[k]);
        cepSpecRe_[k] = std::log(std::max(mag, 1e-6f));
        cepSpecIm_[k] = 0.0f;
    }

    // Inverse real FFT yields the real cepstrum
    cepFft_.inverseReal(cepSpecRe_.data(), cepSpecIm_.data(), cepReal_.data(), cepFftWs_);

    // Low-pass lifter keeping smooth vocal/instrument formant quefrencies (< ~1.5 ms)
    const std::size_t lifterOrder = std::clamp<std::size_t>(
        static_cast<std::size_t>(std::round(static_cast<double>(config_.sampleRateHz) / 700.0)),
        12,
        fftSize / 8);

    for (std::size_t q = lifterOrder + 1; q < fftSize - lifterOrder; ++q) {
        cepReal_[q] = 0.0f;
    }
    // Smooth cosine taper at lifter boundary to avoid Gibbs ringing
    const std::size_t taper = std::min<std::size_t>(4, lifterOrder / 2);
    for (std::size_t t = 0; t < taper; ++t) {
        const float w = 0.5f * (1.0f + std::cos(static_cast<float>(std::numbers::pi) *
                                                static_cast<float>(t + 1) / static_cast<float>(taper + 1)));
        const std::size_t qPos = lifterOrder - taper + 1 + t;
        cepReal_[qPos] *= w;
        cepReal_[fftSize - qPos] *= w;
    }

    // Forward real FFT returns the smooth log spectral envelope!
    cepFft_.forwardReal(cepReal_.data(), cepSpecRe_.data(), cepSpecIm_.data(), cepFftWs_);
    for (std::size_t k = 0; k < bins; ++k) {
        outLogEnv[k] = cepSpecRe_[k];
    }
}

void PitchShifter::applyCepstralFormantPreservation(std::vector<float>& shiftedInterleaved,
                                                    const std::vector<float>& origInterleaved) {
    const std::size_t ch = static_cast<std::size_t>(config_.channels);
    const std::size_t totalFrames = std::min(shiftedInterleaved.size(), origInterleaved.size()) / ch;
    if (totalFrames < cepFftSize_) {
        return;
    }

    const std::size_t hop = cepFftSize_ / 4;
    const std::size_t bins = cepFftSize_ / 2 + 1;
    // Exact COLA scale for 75% overlap Sqrt-Hann^2 (= 2.0)
    const float colaScale = 0.5f;

    std::vector<float> accum(totalFrames * ch, 0.0f);
    std::vector<float> origFrame(cepFftSize_, 0.0f);
    std::vector<float> shiftFrame(cepFftSize_, 0.0f);
    std::vector<float> outFrame(cepFftSize_, 0.0f);

    for (std::size_t pos = 0; pos + cepFftSize_ <= totalFrames; pos += hop) {
        for (std::size_t c = 0; c < ch; ++c) {
            for (std::size_t i = 0; i < cepFftSize_; ++i) {
                origFrame[i] = origInterleaved[(pos + i) * ch + c] * cepWindow_[i];
                shiftFrame[i] = shiftedInterleaved[(pos + i) * ch + c] * cepWindow_[i];
            }

            computeCepstralEnvelope(origFrame.data(), cepFftSize_, cepOrigEnv_);
            computeCepstralEnvelope(shiftFrame.data(), cepFftSize_, cepShiftEnv_);

            cepFft_.forwardReal(shiftFrame.data(), cepSpecRe_.data(), cepSpecIm_.data(), cepFftWs_);
            for (std::size_t k = 0; k < bins; ++k) {
                // Bounded formant transfer ratio exp(E_orig - E_shift) clamped to ±15 dB
                const float diff = std::clamp(cepOrigEnv_[k] - cepShiftEnv_[k], -1.73f, 1.73f);
                const float gain = std::exp(diff);
                cepSpecRe_[k] *= gain;
                cepSpecIm_[k] *= gain;
            }
            cepFft_.inverseReal(cepSpecRe_.data(), cepSpecIm_.data(), outFrame.data(), cepFftWs_);

            for (std::size_t i = 0; i < cepFftSize_; ++i) {
                accum[(pos + i) * ch + c] += outFrame[i] * cepWindow_[i] * colaScale;
            }
        }
    }

    // Preserve edges where 75% overlap is incomplete
    const std::size_t edge = cepFftSize_;
    if (totalFrames > 2 * edge) {
        std::memcpy(
            shiftedInterleaved.data() + edge * ch,
            accum.data() + edge * ch,
            (totalFrames - 2 * edge) * ch * sizeof(float));
    }
}

void PitchShifter::flush() {
    if (!configured_ || std::abs(pitchRatio_ - 1.0) < 1e-4) {
        return;
    }

    ScopedNoDenormals noDenormals;
    stretcher_.flush();
    drainStretcherToResampler();

    const std::size_t ch = static_cast<std::size_t>(config_.channels);
    const std::size_t latency = static_cast<std::size_t>(std::ceil(resampler_.latencyInputFrames()));
    if (latency > 0) {
        const std::size_t padFrames = latency * 2 + 32;
        stretchedTemp_.assign(padFrames * ch, 0.0f);
        const std::size_t maxOut =
            static_cast<std::size_t>(std::ceil(static_cast<double>(padFrames) * resampler_.ratio())) + 64;
        resampledTemp_.resize(maxOut * ch);
        const std::size_t produced = resampler_.processInterleaved(
            stretchedTemp_.data(), padFrames, resampledTemp_.data(), maxOut);
        if (produced > 0) {
            const std::size_t prev = outputBuf_.size();
            outputBuf_.resize(prev + produced * ch);
            std::memcpy(outputBuf_.data() + prev, resampledTemp_.data(), produced * ch * sizeof(float));
        }
    }

    if (config_.preserveFormants && !origHistory_.empty() && outputBuf_.size() > outputReadFrame_ * ch) {
        const std::size_t targetFrames = origHistory_.size() / ch;
        const std::size_t curFrames = (outputBuf_.size() / ch) - outputReadFrame_;
        if (curFrames > targetFrames) {
            outputBuf_.resize((outputReadFrame_ + targetFrames) * ch);
        }
        std::vector<float> activeOut(
            outputBuf_.begin() + static_cast<std::ptrdiff_t>(outputReadFrame_ * ch),
            outputBuf_.end());
        applyCepstralFormantPreservation(activeOut, origHistory_);
        std::memcpy(
            outputBuf_.data() + outputReadFrame_ * ch,
            activeOut.data(),
            activeOut.size() * sizeof(float));
        origHistory_.clear();
    }
}

std::size_t PitchShifter::availableFrames() const noexcept {
    if (!configured_ || config_.channels <= 0) {
        return 0;
    }
    const std::size_t ch = static_cast<std::size_t>(config_.channels);
    const std::size_t total = outputBuf_.size() / ch;
    return (total > outputReadFrame_) ? (total - outputReadFrame_) : 0;
}

std::size_t PitchShifter::popInterleaved(float* outSamples, std::size_t maxFrames) noexcept {
    if (!outSamples || maxFrames == 0 || !configured_ || config_.channels <= 0) {
        return 0;
    }
    const std::size_t avail = availableFrames();
    const std::size_t toCopy = std::min(avail, maxFrames);
    if (toCopy == 0) {
        return 0;
    }
    const std::size_t ch = static_cast<std::size_t>(config_.channels);
    std::memcpy(outSamples, outputBuf_.data() + outputReadFrame_ * ch, toCopy * ch * sizeof(float));
    outputReadFrame_ += toCopy;
    if (outputReadFrame_ == outputBuf_.size() / ch) {
        outputBuf_.clear();
        outputReadFrame_ = 0;
    }
    return toCopy;
}

}  // namespace audio_dsp
