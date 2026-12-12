#include <audio_dsp/time_stretcher.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>

namespace audio_dsp {

namespace {

inline float sanitizeSample(float v) noexcept {
    if (!std::isfinite(v) || std::abs(v) < 1e-24f) {
        return 0.0f;
    }
    return std::clamp(v, -8.0f, 8.0f);
}

} // namespace

double TimeStretcher::clampSpeed(double speed) noexcept {
    if (!std::isfinite(speed)) {
        return 1.0;
    }
    return std::clamp(speed, kMinPlaybackSpeed, kMaxPlaybackSpeed);
}

bool TimeStretcher::isBypassSpeed(double speed) noexcept {
    return std::abs(speed - 1.0) < 1e-4;
}

void TimeStretcher::configure(int sampleRateHz, int channelCount) {
    sampleRateHz_ = std::clamp(sampleRateHz, 8000, 384000);
    channels_ = std::clamp(channelCount, 1, 8);

    // ~60 ms analysis window (forced even for exact 50% COLA Hann overlap).
    size_t win = static_cast<size_t>(std::round(static_cast<double>(sampleRateHz_) * 0.060));
    win = std::clamp<size_t>(win, 512, 8192);
    if ((win & 1u) != 0u) {
        ++win;
    }

    configuredWindowFrames_ = win;
    configuredSearchRadius_ = std::clamp<size_t>(
        static_cast<size_t>(std::round(static_cast<double>(sampleRateHz_) * 0.012)),
        64,
        win / 4
    );
    setWindowParameters(configuredWindowFrames_);

    inputBuf_.reserve(windowFrames_ * 8 * static_cast<size_t>(channels_));
    outputBuf_.reserve(windowFrames_ * 8 * static_cast<size_t>(channels_));

    reset();
}

void TimeStretcher::setWindowParameters(size_t windowFrames) {
    windowFrames_ = std::clamp<size_t>(windowFrames, 16, 8192);
    if ((windowFrames_ & 1u) != 0u) {
        ++windowFrames_;
    }
    hopSynth_ = windowFrames_ / 2;
    searchRadius_ = std::min(configuredSearchRadius_, hopSynth_ / 2);

    hannWindow_.resize(windowFrames_);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(windowFrames_);
    for (size_t i = 0; i < windowFrames_; ++i) {
        hannWindow_[i] = static_cast<float>(0.5 * (1.0 - std::cos(twoPiOverN * static_cast<double>(i))));
    }

    overlapTail_.assign(hopSynth_ * static_cast<size_t>(channels_), 0.0f);
    naturalRefMono_.assign(hopSynth_, 0.0f);
}

void TimeStretcher::setSpeed(double speed) noexcept {
    const double clamped = clampSpeed(speed);
    if (std::abs(clamped - speed_) < 1e-6) {
        return;
    }

    const bool wasBypass = isBypassSpeed(speed_);
    const bool nowBypass = isBypassSpeed(clamped);
    speed_ = clamped;

    // Transition cleanly between passthrough and WSOLA without leaving stale primed state.
    if (wasBypass != nowBypass && nowBypass) {
        // Flush any remaining WSOLA overlap tail cleanly on next push/drain.
        if (primed_) {
            const size_t ch = static_cast<size_t>(channels_);
            const size_t availIn = (inputBuf_.size() / ch) - inputReadFrame_;
            const size_t cursorInt = static_cast<size_t>(std::max(0.0, std::floor(analysisCursor_)));
            if (cursorInt < availIn) {
                inputReadFrame_ += cursorInt;
            } else {
                inputReadFrame_ = inputBuf_.size() / ch;
            }
            analysisCursor_ = 0.0;
            primed_ = false;
        }
    }
}

void TimeStretcher::reset() noexcept {
    inputBuf_.clear();
    inputReadFrame_ = 0;
    analysisCursor_ = 0.0;
    primed_ = false;
    outputBuf_.clear();
    outputReadFrame_ = 0;
    targetOutputFrames_ = 0.0;
    poppedOutputFrames_ = 0;
    std::fill(overlapTail_.begin(), overlapTail_.end(), 0.0f);
    std::fill(naturalRefMono_.begin(), naturalRefMono_.end(), 0.0f);
}

void TimeStretcher::pushInterleaved(const float* samples, size_t frameCount) {
    if (!samples || frameCount == 0 || channels_ <= 0) {
        return;
    }

    if (hannWindow_.empty()) {
        configure(sampleRateHz_, channels_);
    }

    const size_t ch = static_cast<size_t>(channels_);
    const double effectiveSpeed = isBypassSpeed(speed_) ? 1.0 : speed_;
    targetOutputFrames_ += static_cast<double>(frameCount) / effectiveSpeed;
    const size_t sampleCount = frameCount * ch;

    // Fast path: 1.0x speed passthrough with zero latency and exact sample preservation.
    if (isBypassSpeed(speed_) && !primed_ && (inputBuf_.size() / ch) == inputReadFrame_) {
        const size_t prevSize = outputBuf_.size();
        outputBuf_.resize(prevSize + sampleCount);
        for (size_t i = 0; i < sampleCount; ++i) {
            outputBuf_[prevSize + i] = sanitizeSample(samples[i]);
        }
        return;
    }

    const size_t prevIn = inputBuf_.size();
    inputBuf_.resize(prevIn + sampleCount);
    for (size_t i = 0; i < sampleCount; ++i) {
        inputBuf_[prevIn + i] = sanitizeSample(samples[i]);
    }

    if (isBypassSpeed(speed_) && !primed_) {
        // Drain any residual input directly into output FIFO at 1.0x speed.
        const size_t availFrames = (inputBuf_.size() / ch) - inputReadFrame_;
        const size_t prevOut = outputBuf_.size();
        outputBuf_.resize(prevOut + availFrames * ch);
        std::memcpy(
            outputBuf_.data() + prevOut,
            inputBuf_.data() + inputReadFrame_ * ch,
            availFrames * ch * sizeof(float)
        );
        inputBuf_.clear();
        inputReadFrame_ = 0;
        analysisCursor_ = 0.0;
        return;
    }

    synthesizeAvailable();
    compactInputIfNeeded();
}

void TimeStretcher::synthesizeAvailable() {
    const size_t ch = static_cast<size_t>(channels_);
    const float invCh = 1.0f / static_cast<float>(ch);

    while (true) {
        const size_t totalInFrames = (inputBuf_.size() / ch) - inputReadFrame_;

        if (!primed_) {
            // Need one full window + one natural continuation hop to prime WSOLA cleanly.
            if (totalInFrames < windowFrames_ + hopSynth_) {
                break;
            }

            const float* base = inputBuf_.data() + inputReadFrame_ * ch;

            // Emit initial first half directly (unattenuated attack) and cache windowed tail.
            const size_t outStart = outputBuf_.size();
            outputBuf_.resize(outStart + hopSynth_ * ch);
            std::memcpy(outputBuf_.data() + outStart, base, hopSynth_ * ch * sizeof(float));

            for (size_t f = 0; f < hopSynth_; ++f) {
                const float w = hannWindow_[hopSynth_ + f];
                const float* src = base + (hopSynth_ + f) * ch;
                float mono = 0.0f;
                for (size_t c = 0; c < ch; ++c) {
                    overlapTail_[f * ch + c] = src[c] * w;
                    mono += src[c];
                }
                naturalRefMono_[f] = mono * invCh;
            }

            analysisCursor_ = static_cast<double>(hopSynth_) * speed_;
            primed_ = true;
            continue;
        }

        const int64_t center = static_cast<int64_t>(std::llround(analysisCursor_));
        const int64_t maxNeeded = center + static_cast<int64_t>(searchRadius_) +
                                  static_cast<int64_t>(windowFrames_) +
                                  static_cast<int64_t>(hopSynth_);

        if (maxNeeded < 0 || static_cast<size_t>(maxNeeded) > totalInFrames) {
            break;
        }

        const int64_t bestStart = findBestLag(center, totalInFrames);
        const float* base = inputBuf_.data() + (inputReadFrame_ + static_cast<size_t>(bestStart)) * ch;

        // Overlap-add synthesis: previous windowed second half + new windowed first half.
        const size_t outStart = outputBuf_.size();
        outputBuf_.resize(outStart + hopSynth_ * ch);
        float* outPtr = outputBuf_.data() + outStart;

        for (size_t f = 0; f < hopSynth_; ++f) {
            const float wIn = hannWindow_[f];
            const float* srcFirst = base + f * ch;
            for (size_t c = 0; c < ch; ++c) {
                outPtr[f * ch + c] = overlapTail_[f * ch + c] + srcFirst[c] * wIn;
            }
        }

        // Store second half of chosen frame as next overlap tail & natural continuation reference.
        for (size_t f = 0; f < hopSynth_; ++f) {
            const float wTail = hannWindow_[hopSynth_ + f];
            const float* srcSecond = base + (hopSynth_ + f) * ch;
            float mono = 0.0f;
            for (size_t c = 0; c < ch; ++c) {
                overlapTail_[f * ch + c] = srcSecond[c] * wTail;
                mono += srcSecond[c];
            }
            naturalRefMono_[f] = mono * invCh;
        }

        analysisCursor_ += static_cast<double>(hopSynth_) * speed_;
    }
}

double TimeStretcher::computeNcc(int64_t candidateFrame) const noexcept {
    const size_t ch = static_cast<size_t>(channels_);
    const float invCh = 1.0f / static_cast<float>(ch);
    const float* base = inputBuf_.data() + (inputReadFrame_ + static_cast<size_t>(candidateFrame)) * ch;

    double dot = 0.0;
    double normRef = 0.0;
    double normCand = 0.0;

    // Stride by 2 during correlation for 2x throughput with negligible quality impact.
    for (size_t f = 0; f < hopSynth_; f += 2) {
        const float* frame = base + f * ch;
        float mono = 0.0f;
        for (size_t c = 0; c < ch; ++c) {
            mono += frame[c];
        }
        mono *= invCh;

        const double r = static_cast<double>(naturalRefMono_[f]);
        const double x = static_cast<double>(mono);
        dot += r * x;
        normRef += r * r;
        normCand += x * x;
    }

    const double denom = std::sqrt(normRef * normCand);
    if (denom < 1e-12) {
        return 0.0;
    }
    return dot / denom;
}

int64_t TimeStretcher::findBestLag(int64_t centerFrame, size_t totalInFrames) const noexcept {
    const int64_t maxStart = static_cast<int64_t>(totalInFrames) -
                             static_cast<int64_t>(windowFrames_) -
                             static_cast<int64_t>(hopSynth_);
    const int64_t minPos = std::max<int64_t>(0, centerFrame - static_cast<int64_t>(searchRadius_));
    const int64_t maxPos = std::min<int64_t>(maxStart, centerFrame + static_cast<int64_t>(searchRadius_));

    if (minPos >= maxPos) {
        return std::clamp<int64_t>(centerFrame, 0, std::max<int64_t>(0, maxStart));
    }

    // Coarse pass (step 4 frames)
    int64_t bestPos = std::clamp<int64_t>(centerFrame, minPos, maxPos);
    double bestScore = -2.0;
    for (int64_t pos = minPos; pos <= maxPos; pos += 4) {
        const double score = computeNcc(pos);
        if (score > bestScore) {
            bestScore = score;
            bestPos = pos;
        }
    }

    // Fine pass (±4 frames around coarse winner)
    const int64_t fineMin = std::max(minPos, bestPos - 4);
    const int64_t fineMax = std::min(maxPos, bestPos + 4);
    for (int64_t pos = fineMin; pos <= fineMax; ++pos) {
        const double score = computeNcc(pos);
        if (score > bestScore) {
            bestScore = score;
            bestPos = pos;
        }
    }

    return bestPos;
}

void TimeStretcher::compactInputIfNeeded() {
    const size_t ch = static_cast<size_t>(channels_);
    const int64_t safeConsume =
        static_cast<int64_t>(std::floor(analysisCursor_)) - static_cast<int64_t>(searchRadius_) - 16;

    if (safeConsume > static_cast<int64_t>(windowFrames_)) {
        inputReadFrame_ += static_cast<size_t>(safeConsume);
        analysisCursor_ -= static_cast<double>(safeConsume);
    }

    if (inputReadFrame_ >= windowFrames_ * 2) {
        const size_t totalFrames = inputBuf_.size() / ch;
        const size_t remainingFrames = (inputReadFrame_ < totalFrames) ? (totalFrames - inputReadFrame_) : 0;
        if (remainingFrames > 0) {
            std::memmove(
                inputBuf_.data(),
                inputBuf_.data() + inputReadFrame_ * ch,
                remainingFrames * ch * sizeof(float)
            );
        }
        inputBuf_.resize(remainingFrames * ch);
        inputReadFrame_ = 0;
    }
}

void TimeStretcher::compactOutputIfNeeded() noexcept {
    const size_t ch = static_cast<size_t>(channels_);
    const size_t totalFrames = outputBuf_.size() / ch;
    if (outputReadFrame_ == totalFrames) {
        outputBuf_.clear();
        outputReadFrame_ = 0;
    } else if (outputReadFrame_ >= windowFrames_ * 2) {
        const size_t remainingFrames = totalFrames - outputReadFrame_;
        std::memmove(
            outputBuf_.data(),
            outputBuf_.data() + outputReadFrame_ * ch,
            remainingFrames * ch * sizeof(float)
        );
        outputBuf_.resize(remainingFrames * ch);
        outputReadFrame_ = 0;
    }
}

size_t TimeStretcher::availableFrames() const noexcept {
    if (channels_ <= 0) {
        return 0;
    }
    const size_t total = outputBuf_.size() / static_cast<size_t>(channels_);
    const size_t buffered = (total > outputReadFrame_) ? (total - outputReadFrame_) : 0;
    const size_t targetTotal = static_cast<size_t>(std::floor(targetOutputFrames_));
    const size_t targetRemaining =
        (targetTotal > poppedOutputFrames_) ? targetTotal - poppedOutputFrames_ : 0;
    return std::min(buffered, targetRemaining);
}

size_t TimeStretcher::popInterleaved(float* outSamples, size_t maxFrames) noexcept {
    if (!outSamples || maxFrames == 0 || channels_ <= 0) {
        return 0;
    }

    const size_t avail = availableFrames();
    const size_t toCopy = std::min(avail, maxFrames);
    if (toCopy == 0) {
        return 0;
    }

    const size_t ch = static_cast<size_t>(channels_);
    std::memcpy(
        outSamples,
        outputBuf_.data() + outputReadFrame_ * ch,
        toCopy * ch * sizeof(float)
    );
    outputReadFrame_ += toCopy;
    poppedOutputFrames_ += toCopy;
    compactOutputIfNeeded();
    return toCopy;
}

void TimeStretcher::flush() {
    const size_t ch = static_cast<size_t>(channels_);
    if (ch == 0) {
        return;
    }

    const size_t targetTotal = static_cast<size_t>(std::llround(targetOutputFrames_));
    targetOutputFrames_ = static_cast<double>(targetTotal);
    const size_t targetRemaining =
        (targetTotal > poppedOutputFrames_) ? targetTotal - poppedOutputFrames_ : 0;

    std::array<float, 8> finalInputFrame{};
    bool hasFinalInputFrame = false;
    size_t totalInFrames = inputBuf_.size() / ch;
    size_t remainingInputFrames =
        (totalInFrames > inputReadFrame_) ? totalInFrames - inputReadFrame_ : 0;
    if (remainingInputFrames > 0) {
        const size_t frameOffset = (totalInFrames - 1) * ch;
        std::copy_n(inputBuf_.data() + frameOffset, ch, finalInputFrame.data());
        hasFinalInputFrame = true;
    }

    bool usedShortClipFallback = false;
    bool usedAdaptiveWindow = false;
    if (isBypassSpeed(speed_)) {
        if (remainingInputFrames > 0) {
            const size_t outStart = outputBuf_.size();
            outputBuf_.resize(outStart + remainingInputFrames * ch);
            std::memcpy(
                outputBuf_.data() + outStart,
                inputBuf_.data() + inputReadFrame_ * ch,
                remainingInputFrames * ch * sizeof(float)
            );
        }
    } else {
        if (!primed_ && remainingInputFrames > 0 &&
            remainingInputFrames < windowFrames_ + hopSynth_) {
            if (remainingInputFrames < 24) {
                const size_t totalOutFrames = outputBuf_.size() / ch;
                const size_t bufferedOutput =
                    (totalOutFrames > outputReadFrame_) ? totalOutFrames - outputReadFrame_ : 0;
                const size_t outputFrames =
                    (targetRemaining > bufferedOutput) ? targetRemaining - bufferedOutput : 0;
                if (outputFrames > 0) {
                    const size_t outStart = outputBuf_.size();
                    outputBuf_.resize(outStart + outputFrames * ch);
                    for (size_t frame = 0; frame < outputFrames; ++frame) {
                        const double sourcePosition = (outputFrames == 1)
                            ? 0.0
                            : static_cast<double>(frame) *
                                  static_cast<double>(remainingInputFrames - 1) /
                                  static_cast<double>(outputFrames - 1);
                        const size_t sourceFrame = static_cast<size_t>(sourcePosition);
                        const size_t nextFrame = std::min(sourceFrame + 1, remainingInputFrames - 1);
                        const float fraction = static_cast<float>(sourcePosition - static_cast<double>(sourceFrame));
                        const float* source0 =
                            inputBuf_.data() + (inputReadFrame_ + sourceFrame) * ch;
                        const float* source1 =
                            inputBuf_.data() + (inputReadFrame_ + nextFrame) * ch;
                        float* destination = outputBuf_.data() + outStart + frame * ch;
                        for (size_t channel = 0; channel < ch; ++channel) {
                            destination[channel] =
                                source0[channel] + (source1[channel] - source0[channel]) * fraction;
                        }
                    }
                }
                usedShortClipFallback = true;
            } else {
                size_t adaptiveWindow = (remainingInputFrames * 2 / 3) & ~size_t{1};
                adaptiveWindow = std::clamp<size_t>(
                    adaptiveWindow, 16, configuredWindowFrames_);
                setWindowParameters(adaptiveWindow);
                usedAdaptiveWindow = true;
            }
        }

        if (!usedShortClipFallback) {
            synthesizeAvailable();
            size_t attempts = 0;
            const size_t maxAttempts = targetRemaining / std::max<size_t>(hopSynth_, 1) + 4;
            while (primed_ && availableFrames() < targetRemaining && attempts < maxAttempts) {
                const size_t paddingFrames = searchRadius_ + windowFrames_ + hopSynth_ +
                    static_cast<size_t>(std::ceil(static_cast<double>(hopSynth_) * speed_)) + 1;
                totalInFrames = inputBuf_.size() / ch;
                const size_t tailFrames = std::min(windowFrames_, totalInFrames);
                const size_t tailStart = totalInFrames - tailFrames;
                const size_t oldSize = inputBuf_.size();
                inputBuf_.resize(oldSize + paddingFrames * ch);

                for (size_t frame = 0; frame < paddingFrames; ++frame) {
                    float* destination = inputBuf_.data() + oldSize + frame * ch;
                    if (tailFrames == 0) {
                        std::fill_n(destination, ch, 0.0f);
                        continue;
                    }
                    size_t sourceOffset = 0;
                    if (tailFrames > 1) {
                        const size_t period = 2 * tailFrames - 2;
                        const size_t phase = frame % period;
                        sourceOffset = (phase < tailFrames)
                            ? tailFrames - 1 - phase
                            : phase - (tailFrames - 1);
                    }
                    const size_t sourceFrame = tailStart + sourceOffset;
                    std::copy_n(
                        inputBuf_.data() + sourceFrame * ch,
                        ch,
                        destination
                    );
                }

                const size_t oldOutputSize = outputBuf_.size();
                synthesizeAvailable();
                ++attempts;
                if (outputBuf_.size() == oldOutputSize && !primed_) {
                    break;
                }
            }

            if (primed_) {
                const size_t outStart = outputBuf_.size();
                outputBuf_.resize(outStart + hopSynth_ * ch);
                std::memcpy(
                    outputBuf_.data() + outStart,
                    overlapTail_.data(),
                    hopSynth_ * ch * sizeof(float)
                );
            }
        }
    }

    totalInFrames = inputBuf_.size() / ch;
    remainingInputFrames =
        (totalInFrames > inputReadFrame_) ? totalInFrames - inputReadFrame_ : 0;
    if (remainingInputFrames > 0) {
        const size_t frameOffset = (totalInFrames - 1) * ch;
        std::copy_n(inputBuf_.data() + frameOffset, ch, finalInputFrame.data());
        hasFinalInputFrame = true;
    }

    const size_t totalOutFrames = outputBuf_.size() / ch;
    const size_t physicalAvailable =
        (totalOutFrames > outputReadFrame_) ? totalOutFrames - outputReadFrame_ : 0;
    if (physicalAvailable > targetRemaining) {
        outputBuf_.resize((outputReadFrame_ + targetRemaining) * ch);
    } else if (physicalAvailable < targetRemaining) {
        const size_t missingFrames = targetRemaining - physicalAvailable;
        const size_t outStart = outputBuf_.size();
        outputBuf_.resize(outStart + missingFrames * ch);
        std::array<float, 8> lastOutputFrame{};
        bool hasLastOutputFrame = false;
        if (physicalAvailable > 0) {
            const size_t offset = (outputReadFrame_ + physicalAvailable - 1) * ch;
            std::copy_n(outputBuf_.data() + offset, ch, lastOutputFrame.data());
            hasLastOutputFrame = true;
        } else if (hasFinalInputFrame) {
            lastOutputFrame = finalInputFrame;
            hasLastOutputFrame = true;
        }
        for (size_t frame = 0; frame < missingFrames; ++frame) {
            const float fade = static_cast<float>(missingFrames - frame - 1) /
                               static_cast<float>(missingFrames);
            float* destination = outputBuf_.data() + outStart + frame * ch;
            for (size_t channel = 0; channel < ch; ++channel) {
                destination[channel] = hasLastOutputFrame ? lastOutputFrame[channel] * fade : 0.0f;
            }
        }
    }

    inputBuf_.clear();
    inputReadFrame_ = 0;
    analysisCursor_ = 0.0;
    primed_ = false;
    std::fill(overlapTail_.begin(), overlapTail_.end(), 0.0f);
    std::fill(naturalRefMono_.begin(), naturalRefMono_.end(), 0.0f);
    if (usedAdaptiveWindow) {
        setWindowParameters(configuredWindowFrames_);
    }
}

} // namespace audio_dsp
