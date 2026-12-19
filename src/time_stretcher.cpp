#include <audio_dsp/time_stretcher.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>

#include <audio_dsp/core.h>
#include <audio_dsp/simd.h>

namespace audio_dsp {

namespace {

inline float sanitizeSampleLocal(float v) noexcept {
    if (!std::isfinite(v) || std::abs(v) < 1e-24f) {
        return 0.0f;
    }
    return std::clamp(v, -8.0f, 8.0f);
}

inline double wrapPhase(double phase) noexcept {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    phase = std::fmod(phase + std::numbers::pi, kTwoPi);
    if (phase < 0.0) {
        phase += kTwoPi;
    }
    return phase - std::numbers::pi;
}

inline float median5(float a, float b, float c, float d, float e) noexcept {
    std::array<float, 5> v{a, b, c, d, e};
    std::nth_element(v.begin(), v.begin() + 2, v.end());
    return v[2];
}

inline float median7(std::array<float, 7>& v) noexcept {
    std::nth_element(v.begin(), v.begin() + 3, v.end());
    return v[3];
}

} // namespace

double TimeStretcher::clampSpeed(double speed) noexcept {
    if (!std::isfinite(speed)) {
        return 1.0;
    }
    return std::clamp(speed, kMinPlaybackSpeed, kMaxPlaybackSpeed);
}

double TimeStretcher::clampExtendedSpeed(double speed) noexcept {
    if (!std::isfinite(speed)) {
        return 1.0;
    }
    return std::clamp(speed, kMinExtendedPlaybackSpeed, kMaxExtendedPlaybackSpeed);
}

bool TimeStretcher::isBypassSpeed(double speed) noexcept {
    return std::abs(speed - 1.0) < 1e-4;
}

void TimeStretcher::configure(int sampleRateHz, int channelCount) {
    configure(sampleRateHz, channelCount, mode_);
}

void TimeStretcher::configure(int sampleRateHz, int channelCount, TimeStretchMode mode) {
    sampleRateHz_ = std::clamp(sampleRateHz, 8000, 384000);
    channels_ = std::clamp(channelCount, 1, 8);
    mode_ = mode;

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
    configurePhaseVocoder();

    const size_t reserveFrames = std::max(windowFrames_, pvFftSize_) * 8;
    inputBuf_.reserve(reserveFrames * static_cast<size_t>(channels_));
    inputMonoBuf_.reserve(reserveFrames);
    outputBuf_.reserve(reserveFrames * static_cast<size_t>(channels_));

    reset();
}

void TimeStretcher::setMode(TimeStretchMode mode) {
    if (mode_ == mode) {
        return;
    }
    mode_ = mode;
    if (pvWindow_.empty()) {
        configurePhaseVocoder();
    }
    reset();
}

void TimeStretcher::configurePhaseVocoder() {
    if (sampleRateHz_ <= 24000) {
        pvFftSize_ = 1024;
    } else if (sampleRateHz_ >= 88200) {
        pvFftSize_ = 4096;
    } else {
        pvFftSize_ = 2048;
    }
    pvHopSynth_ = pvFftSize_ / 4; // 75% overlap
    pvBins_ = pvFftSize_ / 2 + 1;

    pvFft_.configure(pvFftSize_);
    pvFftWs_.prepare(pvFftSize_);
    pvWindow_.resize(pvFftSize_);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(pvFftSize_);
    double colaSqSum = 0.0;
    for (size_t i = 0; i < pvFftSize_; ++i) {
        const double hann = 0.5 * (1.0 - std::cos(twoPiOverN * static_cast<double>(i)));
        pvWindow_[i] = static_cast<float>(std::sqrt(std::max(0.0, hann)));
    }
    // Exact COLA normalization for 4x overlap of Sqrt-Hann analysis * Sqrt-Hann synthesis:
    // sum_{m=0..3} w[i + m*H]^2 = sum hann = 2.0 at 75% overlap.
    for (size_t m = 0; m < pvFftSize_; m += pvHopSynth_) {
        const double w = static_cast<double>(pvWindow_[m]);
        colaSqSum += w * w;
    }
    pvColaScale_ = (colaSqSum > 1e-9) ? static_cast<float>(1.0 / colaSqSum) : 0.5f;

    const size_t ch = static_cast<size_t>(channels_);
    pvTimeWork_.assign(pvFftSize_, 0.0f);
    pvOutAccum_.assign(pvFftSize_ * ch, 0.0f);
    pvSpecRe_.assign(ch, std::vector<float>(pvBins_, 0.0f));
    pvSpecIm_.assign(ch, std::vector<float>(pvBins_, 0.0f));
    pvMonoMagCurr_.assign(pvBins_, 0.0f);
    pvMonoPhaseCurr_.assign(pvBins_, 0.0f);
    pvMonoPhasePrev_.assign(pvBins_, 0.0f);
    pvSynthPhasePrev_.assign(pvBins_, 0.0f);
    pvSynthPhaseCurr_.assign(pvBins_, 0.0f);
    pvHarmonicMask_.assign(pvBins_, 1.0f);
    pvMagHistory_.assign(kHpssTimeFrames, std::vector<float>(pvBins_, 0.0f));
    pvMagHistWrite_ = 0;
    pvFramesProcessed_ = 0;
    pvPrevHopAnalysis_ = static_cast<double>(pvHopSynth_);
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

void TimeStretcher::setSpeedInternal(double clamped) noexcept {
    if (std::abs(clamped - speed_) < 1e-6) {
        return;
    }

    const bool wasBypass = isBypassSpeed(speed_);
    const bool nowBypass = isBypassSpeed(clamped);
    speed_ = clamped;

    // Transition cleanly between passthrough and stretching without leaving stale primed state.
    if (wasBypass != nowBypass && nowBypass) {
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
            std::fill(pvOutAccum_.begin(), pvOutAccum_.end(), 0.0f);
            pvFramesProcessed_ = 0;
        }
    }
}

void TimeStretcher::setSpeed(double speed) noexcept {
    setSpeedInternal(clampSpeed(speed));
}

void TimeStretcher::setExtendedSpeed(double speed) noexcept {
    setSpeedInternal(clampExtendedSpeed(speed));
}

void TimeStretcher::reset() noexcept {
    inputBuf_.clear();
    inputMonoBuf_.clear();
    inputReadFrame_ = 0;
    analysisCursor_ = 0.0;
    primed_ = false;
    outputBuf_.clear();
    outputReadFrame_ = 0;
    targetOutputFrames_ = 0.0;
    poppedOutputFrames_ = 0;
    std::fill(overlapTail_.begin(), overlapTail_.end(), 0.0f);
    std::fill(naturalRefMono_.begin(), naturalRefMono_.end(), 0.0f);
    std::fill(pvOutAccum_.begin(), pvOutAccum_.end(), 0.0f);
    std::fill(pvMonoPhasePrev_.begin(), pvMonoPhasePrev_.end(), 0.0f);
    std::fill(pvSynthPhasePrev_.begin(), pvSynthPhasePrev_.end(), 0.0f);
    std::fill(pvHarmonicMask_.begin(), pvHarmonicMask_.end(), 1.0f);
    for (auto& h : pvMagHistory_) {
        std::fill(h.begin(), h.end(), 0.0f);
    }
    pvMagHistWrite_ = 0;
    pvFramesProcessed_ = 0;
    pvPrevHopAnalysis_ = static_cast<double>(pvHopSynth_);
}

void TimeStretcher::pushInterleaved(const float* samples, size_t frameCount) {
    if (!samples || frameCount == 0 || channels_ <= 0) {
        return;
    }

    if (hannWindow_.empty()) {
        configure(sampleRateHz_, channels_, mode_);
    }

    ScopedNoDenormals noDenormals;

    const size_t ch = static_cast<size_t>(channels_);
    const float invCh = 1.0f / static_cast<float>(ch);
    const double effectiveSpeed = isBypassSpeed(speed_) ? 1.0 : speed_;
    targetOutputFrames_ += static_cast<double>(frameCount) / effectiveSpeed;
    const size_t sampleCount = frameCount * ch;

    // Fast path: 1.0x speed passthrough with zero latency and exact sample preservation.
    if (isBypassSpeed(speed_) && !primed_ && (inputBuf_.size() / ch) == inputReadFrame_) {
        const size_t prevSize = outputBuf_.size();
        outputBuf_.resize(prevSize + sampleCount);
        for (size_t i = 0; i < sampleCount; ++i) {
            outputBuf_[prevSize + i] = sanitizeSampleLocal(samples[i]);
        }
        return;
    }

    const size_t prevIn = inputBuf_.size();
    const size_t prevFrames = inputMonoBuf_.size();
    inputBuf_.resize(prevIn + sampleCount);
    inputMonoBuf_.resize(prevFrames + frameCount);
    for (size_t f = 0; f < frameCount; ++f) {
        float mono = 0.0f;
        const size_t base = f * ch;
        for (size_t c = 0; c < ch; ++c) {
            const float s = sanitizeSampleLocal(samples[base + c]);
            inputBuf_[prevIn + base + c] = s;
            mono += s;
        }
        inputMonoBuf_[prevFrames + f] = mono * invCh;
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
        inputMonoBuf_.clear();
        inputReadFrame_ = 0;
        analysisCursor_ = 0.0;
        return;
    }

    synthesizeAvailable();
    compactInputIfNeeded();
}

void TimeStretcher::synthesizeAvailable() {
    if (mode_ == TimeStretchMode::PhaseVocoderHpss) {
        synthesizePhaseVocoder();
    } else {
        synthesizeWsola();
    }
}

void TimeStretcher::synthesizeWsola() {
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

void TimeStretcher::synthesizePhaseVocoder() {
    const size_t ch = static_cast<size_t>(channels_);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(pvFftSize_);

    while (true) {
        const size_t totalInFrames = (inputBuf_.size() / ch) - inputReadFrame_;
        const int64_t frameStart = static_cast<int64_t>(std::llround(analysisCursor_));
        if (frameStart < 0 || static_cast<size_t>(frameStart) + pvFftSize_ > totalInFrames) {
            break;
        }

        const float* base = inputBuf_.data() + (inputReadFrame_ + static_cast<size_t>(frameStart)) * ch;

        // 1. Window and forward R2C FFT for each channel, plus mono-sum spectrum for HPSS & phase locking.
        for (size_t c = 0; c < ch; ++c) {
            for (size_t i = 0; i < pvFftSize_; ++i) {
                pvTimeWork_[i] = base[i * ch + c] * pvWindow_[i];
            }
            pvFft_.forwardReal(pvTimeWork_.data(), pvSpecRe_[c].data(), pvSpecIm_[c].data(), pvFftWs_);
        }

        const float invCh = 1.0f / static_cast<float>(ch);
        for (size_t k = 0; k < pvBins_; ++k) {
            float sumRe = 0.0f;
            float sumIm = 0.0f;
            float magSqSum = 0.0f;
            for (size_t c = 0; c < ch; ++c) {
                const float re = pvSpecRe_[c][k];
                const float im = pvSpecIm_[c][k];
                sumRe += re;
                sumIm += im;
                magSqSum += re * re + im * im;
            }
            const float avgRe = sumRe * invCh;
            const float avgIm = sumIm * invCh;
            // Use RMS magnitude across channels so anti-phase stereo still has strong magnitude
            pvMonoMagCurr_[k] = std::sqrt(magSqSum * invCh);
            pvMonoPhaseCurr_[k] = std::atan2(avgIm, avgRe);
        }

        // 2. Update HPSS magnitude history ring & compute soft harmonic/percussive mask
        std::copy(pvMonoMagCurr_.begin(), pvMonoMagCurr_.end(), pvMagHistory_[pvMagHistWrite_].begin());
        pvMagHistWrite_ = (pvMagHistWrite_ + 1) % kHpssTimeFrames;

        double harmonicEnergy = 0.0;
        double percussiveEnergy = 0.0;
        if (pvFramesProcessed_ >= kHpssTimeFrames) {
            for (size_t k = 0; k < pvBins_; ++k) {
                const float hMed = median5(
                    pvMagHistory_[0][k],
                    pvMagHistory_[1][k],
                    pvMagHistory_[2][k],
                    pvMagHistory_[3][k],
                    pvMagHistory_[4][k]);

                std::array<float, 7> freqWin{};
                for (int d = -3; d <= 3; ++d) {
                    const int idx = std::clamp(static_cast<int>(k) + d, 0, static_cast<int>(pvBins_) - 1);
                    freqWin[static_cast<size_t>(d + 3)] = pvMonoMagCurr_[static_cast<size_t>(idx)];
                }
                const float pMed = median7(freqWin);

                const float h2 = hMed * hMed;
                const float p2 = pMed * pMed;
                const float maskH = (h2 + p2 > 1e-18f) ? (h2 / (h2 + p2)) : 1.0f;
                pvHarmonicMask_[k] = maskH;
                const double e = static_cast<double>(pvMonoMagCurr_[k]) * static_cast<double>(pvMonoMagCurr_[k]);
                harmonicEnergy += e * static_cast<double>(maskH);
                percussiveEnergy += e * static_cast<double>(1.0f - maskH);
            }
        } else {
            std::fill(pvHarmonicMask_.begin(), pvHarmonicMask_.end(), 1.0f);
        }

        const bool isBroadbandTransient =
            (pvFramesProcessed_ >= kHpssTimeFrames) &&
            (percussiveEnergy > 1.35 * (harmonicEnergy + 1e-12));

        // 3. Phase propagation with Laroche-Dolson Identity Phase Locking + transient phase reset
        const double hopAnalysis = std::max(1.0, pvPrevHopAnalysis_);
        if (!primed_ || isBroadbandTransient) {
            // Reset synthesis phase to analysis phase on initial frame or sharp broadband transient
            pvSynthPhaseCurr_ = pvMonoPhaseCurr_;
        } else {
            // Find local magnitude peaks on mono spectrum
            std::vector<size_t> peaks;
            peaks.reserve(128);
            for (size_t k = 1; k + 1 < pvBins_; ++k) {
                const float m = pvMonoMagCurr_[k];
                if (m >= pvMonoMagCurr_[k - 1] && m > pvMonoMagCurr_[k + 1] && m > 1e-9f) {
                    peaks.push_back(k);
                }
            }

            // Advance phase at each peak using exact unwrapped instantaneous frequency
            std::vector<double> peakRotations(peaks.size(), 0.0);
            for (size_t pi = 0; pi < peaks.size(); ++pi) {
                const size_t k = peaks[pi];
                const double expectedAdvance = twoPiOverN * static_cast<double>(k) * hopAnalysis;
                const double rawDelta = static_cast<double>(pvMonoPhaseCurr_[k]) -
                                        static_cast<double>(pvMonoPhasePrev_[k]) - expectedAdvance;
                const double instFreq = twoPiOverN * static_cast<double>(k) + wrapPhase(rawDelta) / hopAnalysis;
                const double newSynthPhase = wrapPhase(
                    static_cast<double>(pvSynthPhasePrev_[k]) + instFreq * static_cast<double>(pvHopSynth_));
                pvSynthPhaseCurr_[k] = static_cast<float>(newSynthPhase);
                peakRotations[pi] = wrapPhase(newSynthPhase - static_cast<double>(pvMonoPhaseCurr_[k]));
            }

            // Apply identity phase-locking across each peak's region of influence
            if (peaks.empty()) {
                pvSynthPhaseCurr_ = pvMonoPhaseCurr_;
            } else {
                size_t peakIdx = 0;
                for (size_t k = 0; k < pvBins_; ++k) {
                    while (peakIdx + 1 < peaks.size() &&
                           (k > (peaks[peakIdx] + peaks[peakIdx + 1]) / 2)) {
                        ++peakIdx;
                    }

                    // Percussive bins reset towards analysis phase; harmonic bins follow locked peak rotation
                    const float maskH = pvHarmonicMask_[k];
                    if (maskH < 0.35f) {
                        pvSynthPhaseCurr_[k] = pvMonoPhaseCurr_[k];
                    } else {
                        const double rot = peakRotations[peakIdx];
                        pvSynthPhaseCurr_[k] = static_cast<float>(
                            wrapPhase(static_cast<double>(pvMonoPhaseCurr_[k]) + rot));
                    }
                }
            }
        }

        // 4. Rotate all channels by the SAME per-bin phase delta to preserve exact stereo imaging,
        //    inverse FFT, window, and overlap-add into accumulator.
        for (size_t k = 1; k + 1 < pvBins_; ++k) {
            const double delta = static_cast<double>(pvSynthPhaseCurr_[k]) -
                                 static_cast<double>(pvMonoPhaseCurr_[k]);
            const float cosD = static_cast<float>(std::cos(delta));
            const float sinD = static_cast<float>(std::sin(delta));
            for (size_t c = 0; c < ch; ++c) {
                const float re = pvSpecRe_[c][k];
                const float im = pvSpecIm_[c][k];
                pvSpecRe_[c][k] = re * cosD - im * sinD;
                pvSpecIm_[c][k] = re * sinD + im * cosD;
            }
        }

        for (size_t c = 0; c < ch; ++c) {
            pvFft_.inverseReal(pvSpecRe_[c].data(), pvSpecIm_[c].data(), pvTimeWork_.data(), pvFftWs_);
            for (size_t i = 0; i < pvFftSize_; ++i) {
                pvOutAccum_[i * ch + c] += pvTimeWork_[i] * pvWindow_[i] * pvColaScale_;
            }
        }

        // Emit pvHopSynth_ completed frames (skip initial priming latency until overlap is full?
        // Actually emitting immediately after 2 overlap hops avoids leading silence while staying smooth,
        // or emitting every hop after priming gives exact COLA!).
        if (pvFramesProcessed_ >= 3) {
            const size_t outStart = outputBuf_.size();
            outputBuf_.resize(outStart + pvHopSynth_ * ch);
            std::memcpy(
                outputBuf_.data() + outStart,
                pvOutAccum_.data(),
                pvHopSynth_ * ch * sizeof(float));
        }

        // Shift overlap-add accumulator left by pvHopSynth_ frames
        const size_t remainSamples = (pvFftSize_ - pvHopSynth_) * ch;
        std::memmove(
            pvOutAccum_.data(),
            pvOutAccum_.data() + pvHopSynth_ * ch,
            remainSamples * sizeof(float));
        std::fill_n(pvOutAccum_.data() + remainSamples, pvHopSynth_ * ch, 0.0f);

        pvMonoPhasePrev_ = pvMonoPhaseCurr_;
        pvSynthPhasePrev_ = pvSynthPhaseCurr_;
        pvPrevHopAnalysis_ = static_cast<double>(pvHopSynth_) * speed_;
        analysisCursor_ += pvPrevHopAnalysis_;
        primed_ = true;
        ++pvFramesProcessed_;
    }
}

double TimeStretcher::computeNcc(int64_t candidateFrame) const noexcept {
    const float* cand = inputMonoBuf_.data() + inputReadFrame_ + static_cast<size_t>(candidateFrame);
    const float* ref = naturalRefMono_.data();
    const size_t n = hopSynth_;

    const double dot = static_cast<double>(simd::dotProduct(ref, cand, n));
    const double normRef = static_cast<double>(simd::sumSquares(ref, n));
    const double normCand = static_cast<double>(simd::sumSquares(cand, n));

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
    const size_t guard = (mode_ == TimeStretchMode::PhaseVocoderHpss) ? pvFftSize_ : (searchRadius_ + 16);
    const int64_t safeConsume =
        static_cast<int64_t>(std::floor(analysisCursor_)) - static_cast<int64_t>(guard);

    const size_t thresh = std::max(windowFrames_, pvFftSize_);
    if (safeConsume > static_cast<int64_t>(thresh)) {
        inputReadFrame_ += static_cast<size_t>(safeConsume);
        analysisCursor_ -= static_cast<double>(safeConsume);
    }

    if (inputReadFrame_ >= thresh * 2) {
        const size_t totalFrames = inputBuf_.size() / ch;
        const size_t remainingFrames = (inputReadFrame_ < totalFrames) ? (totalFrames - inputReadFrame_) : 0;
        if (remainingFrames > 0) {
            std::memmove(
                inputBuf_.data(),
                inputBuf_.data() + inputReadFrame_ * ch,
                remainingFrames * ch * sizeof(float)
            );
            std::memmove(
                inputMonoBuf_.data(),
                inputMonoBuf_.data() + inputReadFrame_,
                remainingFrames * sizeof(float)
            );
        }
        inputBuf_.resize(remainingFrames * ch);
        inputMonoBuf_.resize(remainingFrames);
        inputReadFrame_ = 0;
    }
}

void TimeStretcher::compactOutputIfNeeded() noexcept {
    const size_t ch = static_cast<size_t>(channels_);
    const size_t totalFrames = outputBuf_.size() / ch;
    if (outputReadFrame_ == totalFrames) {
        outputBuf_.clear();
        outputReadFrame_ = 0;
    } else if (outputReadFrame_ >= std::max(windowFrames_, pvFftSize_) * 2) {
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

    ScopedNoDenormals noDenormals;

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
    const size_t activeHop = (mode_ == TimeStretchMode::PhaseVocoderHpss) ? pvHopSynth_ : hopSynth_;
    const size_t activeWin = (mode_ == TimeStretchMode::PhaseVocoderHpss) ? pvFftSize_ : windowFrames_;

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
    } else if (mode_ == TimeStretchMode::PhaseVocoderHpss) {
        // Pad input tail with reflection/zeros so PhaseVocoder finishes draining exact targetRemaining.
        synthesizePhaseVocoder();
        size_t attempts = 0;
        const size_t maxAttempts = targetRemaining / std::max<size_t>(pvHopSynth_, 1) + 12;
        while (availableFrames() < targetRemaining && attempts < maxAttempts) {
            const size_t padFrames = pvFftSize_ +
                static_cast<size_t>(std::ceil(static_cast<double>(pvHopSynth_) * speed_)) + 1;
            const size_t oldSize = inputBuf_.size();
            const size_t oldMono = inputMonoBuf_.size();
            inputBuf_.resize(oldSize + padFrames * ch, 0.0f);
            inputMonoBuf_.resize(oldMono + padFrames, 0.0f);
            synthesizePhaseVocoder();
            ++attempts;
        }
        // Drain final overlap-add tail from pvOutAccum_
        if (primed_) {
            const size_t outStart = outputBuf_.size();
            outputBuf_.resize(outStart + (pvFftSize_ - pvHopSynth_) * ch);
            std::memcpy(
                outputBuf_.data() + outStart,
                pvOutAccum_.data(),
                (pvFftSize_ - pvHopSynth_) * ch * sizeof(float));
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
            synthesizeWsola();
            size_t attempts = 0;
            const size_t maxAttempts = targetRemaining / std::max<size_t>(activeHop, 1) + 4;
            const float invCh = 1.0f / static_cast<float>(ch);
            while (primed_ && availableFrames() < targetRemaining && attempts < maxAttempts) {
                const size_t paddingFrames = searchRadius_ + activeWin + activeHop +
                    static_cast<size_t>(std::ceil(static_cast<double>(activeHop) * speed_)) + 1;
                totalInFrames = inputBuf_.size() / ch;
                const size_t tailFrames = std::min(activeWin, totalInFrames);
                const size_t tailStart = totalInFrames - tailFrames;
                const size_t oldSize = inputBuf_.size();
                const size_t oldMono = inputMonoBuf_.size();
                inputBuf_.resize(oldSize + paddingFrames * ch);
                inputMonoBuf_.resize(oldMono + paddingFrames);

                for (size_t frame = 0; frame < paddingFrames; ++frame) {
                    float* destination = inputBuf_.data() + oldSize + frame * ch;
                    if (tailFrames == 0) {
                        std::fill_n(destination, ch, 0.0f);
                        inputMonoBuf_[oldMono + frame] = 0.0f;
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
                    float mono = 0.0f;
                    const float* src = inputBuf_.data() + sourceFrame * ch;
                    for (size_t c = 0; c < ch; ++c) {
                        destination[c] = src[c];
                        mono += src[c];
                    }
                    inputMonoBuf_[oldMono + frame] = mono * invCh;
                }

                const size_t oldOutputSize = outputBuf_.size();
                synthesizeWsola();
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
    inputMonoBuf_.clear();
    inputReadFrame_ = 0;
    analysisCursor_ = 0.0;
    primed_ = false;
    std::fill(overlapTail_.begin(), overlapTail_.end(), 0.0f);
    std::fill(naturalRefMono_.begin(), naturalRefMono_.end(), 0.0f);
    std::fill(pvOutAccum_.begin(), pvOutAccum_.end(), 0.0f);
    std::fill(pvMonoPhasePrev_.begin(), pvMonoPhasePrev_.end(), 0.0f);
    std::fill(pvSynthPhasePrev_.begin(), pvSynthPhasePrev_.end(), 0.0f);
    for (auto& h : pvMagHistory_) {
        std::fill(h.begin(), h.end(), 0.0f);
    }
    pvMagHistWrite_ = 0;
    pvFramesProcessed_ = 0;
    if (usedAdaptiveWindow) {
        setWindowParameters(configuredWindowFrames_);
    }
}

} // namespace audio_dsp
