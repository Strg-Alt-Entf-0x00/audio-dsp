#include <audio_dsp/equalizer.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace audio_dsp {

namespace {

bool parseDoubleFlexible(const std::string& token, double& out) {
    if (token.empty()) return false;
    std::string normalized = token;
    std::replace(normalized.begin(), normalized.end(), ',', '.');
    std::istringstream iss(normalized);
    iss.imbue(std::locale::classic());
    double v = 0.0;
    if (!(iss >> v) || !std::isfinite(v)) return false;
    iss >> std::ws;
    if (!iss.eof()) return false;
    out = v;
    return true;
}

std::string toUpperAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trimAscii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) ++start;
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) --end;
    return std::string(sv.substr(start, end - start));
}

const char* biquadTypeToAutoEqCode(BiquadType t) noexcept {
    switch (t) {
        case BiquadType::LowShelf:  return "LSC";
        case BiquadType::HighShelf: return "HSC";
        case BiquadType::LowPass:   return "LPQ";
        case BiquadType::HighPass:  return "HPQ";
        case BiquadType::Notch:     return "NO";
        case BiquadType::BandPass:  return "BP";
        case BiquadType::Peaking:
        case BiquadType::Bypass:
        default:                    return "PK";
    }
}

} // namespace

Equalizer::Equalizer() {
    for (auto& g : targetGains_) {
        g.store(0.0f, std::memory_order_relaxed);
    }
    limiter_.setSampleRate(44100.0);
    limiter_.setEnabled(true);
    syncFiltersIfDirty();
}

float Equalizer::clampGain(float gainDb) noexcept {
    if (!std::isfinite(gainDb)) {
        return 0.0f;
    }
    return std::clamp(gainDb, kEqMinGainDb, kEqMaxGainDb);
}

void Equalizer::setSampleRate(double sampleRateHz) noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return;
    }
    sampleRateHz_.store(sampleRateHz, std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setEnabled(bool enabled) noexcept {
    uint64_t state = enabledState_.load(std::memory_order_relaxed);
    while (((state & 1u) != 0) != enabled) {
        const uint64_t nextState = ((state & ~uint64_t{1}) + 2u) | (enabled ? 1u : 0u);
        if (enabledState_.compare_exchange_weak(
                state, nextState, std::memory_order_release, std::memory_order_relaxed)) {
            break;
        }
    }
}

void Equalizer::setBandGain(size_t bandIndex, float gainDb) noexcept {
    if (bandIndex >= kEqBandCount) {
        return;
    }
    targetGains_[bandIndex].store(clampGain(gainDb), std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

float Equalizer::bandGain(size_t bandIndex) const noexcept {
    if (bandIndex >= kEqBandCount) {
        return 0.0f;
    }
    return targetGains_[bandIndex].load(std::memory_order_acquire);
}

void Equalizer::setAllGains(const std::array<float, kEqBandCount>& gainsDb) noexcept {
    for (size_t i = 0; i < kEqBandCount; ++i) {
        targetGains_[i].store(clampGain(gainsDb[i]), std::memory_order_release);
    }
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

std::array<float, kEqBandCount> Equalizer::allGains() const noexcept {
    std::array<float, kEqBandCount> out{};
    for (size_t i = 0; i < kEqBandCount; ++i) {
        out[i] = targetGains_[i].load(std::memory_order_acquire);
    }
    return out;
}

void Equalizer::setPreampDb(float preampDb) noexcept {
    preampDb_.store(clampGain(preampDb), std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setOversampling2x(bool enabled) noexcept {
    oversampling2x_.store(enabled, std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setAutoGain(bool enabled) noexcept {
    autoGain_.store(enabled, std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setTruePeakLimiter(bool enabled) noexcept {
    limiter_.setEnabled(enabled);
}

void Equalizer::setParametricProfile(const AutoEqProfile& profile) {
    {
        std::lock_guard<std::mutex> lock(peqMutex_);
        const int nextSlot = writablePeqSlotLocked();
        auto& dst = peqSlots_[static_cast<size_t>(nextSlot)];
        dst.count = std::min(profile.bands.size(), kMaxParametricBands);
        dst.preampDb = std::isfinite(profile.preampDb) ? std::clamp(profile.preampDb, -24.0f, 12.0f) : 0.0f;
        for (size_t i = 0; i < kMaxParametricBands; ++i) {
            if (i < dst.count) {
                dst.bands[i] = profile.bands[i];
            } else {
                dst.bands[i] = ParametricBand{};
            }
        }
        peqName_ = profile.name;
        peqBandCount_.store(dst.count, std::memory_order_release);
        peqEnabled_.store(dst.count > 0, std::memory_order_release);
        activePeqSlot_.store(nextSlot, std::memory_order_release);
    }
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::clearParametricProfile() {
    {
        std::lock_guard<std::mutex> lock(peqMutex_);
        const int nextSlot = writablePeqSlotLocked();
        peqSlots_[static_cast<size_t>(nextSlot)] = PeqSnapshot{};
        peqName_.clear();
        peqBandCount_.store(0, std::memory_order_release);
        peqEnabled_.store(false, std::memory_order_release);
        activePeqSlot_.store(nextSlot, std::memory_order_release);
    }
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setParametricEnabled(bool enabled) noexcept {
    peqEnabled_.store(enabled && peqBandCount_.load(std::memory_order_acquire) > 0, std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

AutoEqProfile Equalizer::parametricProfile() const {
    std::lock_guard<std::mutex> lock(peqMutex_);
    const auto& slot = peqSlots_[static_cast<size_t>(activePeqSlot_.load(std::memory_order_acquire))];
    AutoEqProfile out;
    out.name = peqName_;
    out.preampDb = slot.preampDb;
    out.bands.assign(slot.bands.begin(), slot.bands.begin() + static_cast<ptrdiff_t>(slot.count));
    return out;
}

void Equalizer::resetState() noexcept {
    for (size_t i = 0; i < kEqBandCount; ++i) {
        leftFilters_[i].reset();
        rightFilters_[i].reset();
    }
    for (size_t i = 0; i < kMaxParametricBands; ++i) {
        peqLeftFilters_[i].reset();
        peqRightFilters_[i].reset();
    }
    oversampler_.reset();
    limiter_.reset();
}

int Equalizer::writablePeqSlotLocked() const {
    const int activeSlot = activePeqSlot_.load(std::memory_order_relaxed);
    const int audioSlot = audioReadPeqSlot_.load(std::memory_order_acquire);
    for (int i = 0; i < static_cast<int>(peqSlots_.size()); ++i) {
        if (i != activeSlot && i != audioSlot) {
            return i;
        }
    }
    throw std::logic_error("No writable parametric EQ snapshot slot is available");
}

Equalizer::PeqSnapshot Equalizer::snapshotForAudio() noexcept {
    for (;;) {
        const int slot = activePeqSlot_.load(std::memory_order_acquire);
        audioReadPeqSlot_.store(slot, std::memory_order_release);
        if (slot != activePeqSlot_.load(std::memory_order_acquire)) {
            audioReadPeqSlot_.store(-1, std::memory_order_release);
            continue;
        }
        const PeqSnapshot snapshot = peqSlots_[static_cast<size_t>(slot)];
        audioReadPeqSlot_.store(-1, std::memory_order_release);
        return snapshot;
    }
}

Equalizer::PeqSnapshot Equalizer::snapshotForControl() const {
    std::lock_guard<std::mutex> lock(peqMutex_);
    return peqSlots_[static_cast<size_t>(activePeqSlot_.load(std::memory_order_acquire))];
}

void Equalizer::recomputeAutoGain() noexcept {
    std::lock_guard<std::mutex> controlLock(autoGainMutex_);
    if (!autoGain_.load(std::memory_order_acquire)) {
        autoGainCompDb_.store(0.0f, std::memory_order_release);
        return;
    }

    const double baseSr = sampleRateHz_.load(std::memory_order_acquire);
    const bool use2x = oversampling2x_.load(std::memory_order_acquire) && baseSr < 88200.0;
    const double effSr = use2x ? baseSr * 2.0 : baseSr;

    std::array<BiquadFilter, kEqBandCount> gFilters{};
    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        gFilters[i].configure(kEqBandSpecs[i].filterType, effSr, kEqBandSpecs[i].frequencyHz, kEqBandSpecs[i].q, gain, true);
    }

    const bool peqOn = peqEnabled_.load(std::memory_order_acquire);
    const PeqSnapshot peqSnap = snapshotForControl();
    std::array<BiquadFilter, kMaxParametricBands> pFilters{};
    size_t pCount = peqOn ? peqSnap.count : 0;
    for (size_t i = 0; i < pCount; ++i) {
        const auto& b = peqSnap.bands[i];
        if (b.enabled) {
            pFilters[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, true);
        }
    }

    double maxBoostDb = 0.0;
    const double totalPreamp = static_cast<double>(preampDb_.load(std::memory_order_acquire)) +
                               (peqOn ? static_cast<double>(peqSnap.preampDb) : 0.0);
    const auto responseDbAt = [&](double frequencyHz) {
        double db = totalPreamp;
        for (size_t i = 0; i < kEqBandCount; ++i) {
            db += gFilters[i].magnitudeDbAt(frequencyHz, effSr);
        }
        for (size_t i = 0; i < pCount; ++i) {
            db += pFilters[i].magnitudeDbAt(frequencyHz, effSr);
        }
        return db;
    };

    constexpr size_t kProbeIntervals = 1024;
    constexpr size_t kProbeCount = kProbeIntervals + 1;
    constexpr int kRefinementIterations = 24;
    constexpr double kGoldenRatio = 0.6180339887498948482;
    const double minFreq = 1.0;
    const double maxFreq = effSr * 0.49;
    const double logMinFreq = std::log(minFreq);
    const double logMaxFreq = std::log(maxFreq);
    const double logStep = (logMaxFreq - logMinFreq) / static_cast<double>(kProbeIntervals);
    std::array<double, kProbeCount> responses{};

    for (size_t i = 0; i < kProbeCount; ++i) {
        const double logFrequency = logMinFreq + logStep * static_cast<double>(i);
        responses[i] = responseDbAt(std::exp(logFrequency));
        maxBoostDb = std::max(maxBoostDb, responses[i]);
    }

    for (size_t i = 1; i < kProbeIntervals; ++i) {
        if (responses[i] <= responses[i - 1] || responses[i] < responses[i + 1]) {
            continue;
        }

        double lo = logMinFreq + logStep * static_cast<double>(i - 1);
        double hi = logMinFreq + logStep * static_cast<double>(i + 1);
        double x1 = hi - kGoldenRatio * (hi - lo);
        double x2 = lo + kGoldenRatio * (hi - lo);
        double y1 = responseDbAt(std::exp(x1));
        double y2 = responseDbAt(std::exp(x2));

        for (int iteration = 0; iteration < kRefinementIterations; ++iteration) {
            if (y1 < y2) {
                lo = x1;
                x1 = x2;
                y1 = y2;
                x2 = lo + kGoldenRatio * (hi - lo);
                y2 = responseDbAt(std::exp(x2));
            } else {
                hi = x2;
                x2 = x1;
                y2 = y1;
                x1 = hi - kGoldenRatio * (hi - lo);
                y1 = responseDbAt(std::exp(x1));
            }
        }
        maxBoostDb = std::max({maxBoostDb, y1, y2});
    }

    const float compDb = (maxBoostDb > 0.05) ? static_cast<float>(-maxBoostDb) : 0.0f;
    autoGainCompDb_.store(compDb, std::memory_order_release);
}

void Equalizer::syncFiltersIfDirty() noexcept {
    const uint64_t currentVersion = version_.load(std::memory_order_acquire);
    if (currentVersion == appliedVersion_) {
        return;
    }

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    const bool srChanged = std::abs(sr - appliedSampleRate_) > 0.5;
    const bool want2x = oversampling2x_.load(std::memory_order_acquire) && sr < 88200.0;
    const bool osChanged = (want2x != appliedOversampling_);
    const bool hardReset = srChanged || osChanged || (appliedVersion_ == 0);

    appliedSampleRate_ = sr;
    appliedOversampling_ = want2x;

    const double effSr = want2x ? (sr * 2.0) : sr;
    gainSmoothAlpha_ = 1.0 - std::exp(-1.0 / std::max(1.0, 0.005 * sr));

    if (srChanged) {
        limiter_.setSampleRate(sr);
    }
    if (hardReset) {
        oversampler_.reset();
    }

    const bool peqOn = peqEnabled_.load(std::memory_order_acquire);
    const PeqSnapshot peqSnap = snapshotForAudio();
    const float peqPreamp = peqOn ? peqSnap.preampDb : 0.0f;
    const float autoComp = autoGain_.load(std::memory_order_acquire)
        ? autoGainCompDb_.load(std::memory_order_acquire)
        : 0.0f;
    const double totalPreampDb = static_cast<double>(preampDb_.load(std::memory_order_acquire))
                               + static_cast<double>(peqPreamp)
                               + static_cast<double>(autoComp);
    targetLinearGain_ = std::pow(10.0, std::clamp(totalPreampDb, -600.0, 18.0) / 20.0);
    if (hardReset) {
        smoothedLinearGain_ = targetLinearGain_;
    }

    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        const auto& spec = kEqBandSpecs[i];
        leftFilters_[i].configure(spec.filterType, effSr, spec.frequencyHz, spec.q, gain, hardReset);
        rightFilters_[i].configure(spec.filterType, effSr, spec.frequencyHz, spec.q, gain, hardReset);
        if (hardReset) {
            leftFilters_[i].reset();
            rightFilters_[i].reset();
        }
    }

    appliedPeqEnabled_ = peqOn;
    appliedPeqCount_ = peqOn ? peqSnap.count : 0;
    for (size_t i = 0; i < kMaxParametricBands; ++i) {
        if (peqOn && i < peqSnap.count && peqSnap.bands[i].enabled) {
            const auto& b = peqSnap.bands[i];
            peqLeftFilters_[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, hardReset);
            peqRightFilters_[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, hardReset);
        } else {
            peqLeftFilters_[i].configure(BiquadType::Bypass, effSr, 1000.0, 1.0, 0.0, hardReset);
            peqRightFilters_[i].configure(BiquadType::Bypass, effSr, 1000.0, 1.0, 0.0, hardReset);
        }
        if (hardReset) {
            peqLeftFilters_[i].reset();
            peqRightFilters_[i].reset();
        }
    }

    appliedVersion_ = currentVersion;
}

void Equalizer::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0) {
        return;
    }

    const uint64_t enabledState = enabledState_.load(std::memory_order_acquire);
    const uint64_t enabledGeneration = enabledState >> 1;
    if (enabledGeneration != processedEnabledGeneration_) {
        resetState();
        processedEnabledGeneration_ = enabledGeneration;
    }

    const bool enabled = (enabledState & 1u) != 0;
    if (!enabled) {
        for (size_t i = 0; i < frameCount * 2; ++i) {
            if (!std::isfinite(interleavedSamples[i])) {
                interleavedSamples[i] = 0.0f;
            }
        }
        return;
    }

    syncFiltersIfDirty();

    auto processStereoSample = [&](float& l, float& r) noexcept {
        for (size_t b = 0; b < kEqBandCount; ++b) {
            l = leftFilters_[b].processSample(l);
            r = rightFilters_[b].processSample(r);
        }
        if (appliedPeqEnabled_) {
            for (size_t b = 0; b < appliedPeqCount_; ++b) {
                l = peqLeftFilters_[b].processSample(l);
                r = peqRightFilters_[b].processSample(r);
            }
        }
    };

    if (appliedOversampling_) {
        for (size_t f = 0; f < frameCount; ++f) {
            smoothedLinearGain_ += (targetLinearGain_ - smoothedLinearGain_) * gainSmoothAlpha_;
            const float gain = static_cast<float>(smoothedLinearGain_);

            float inL = interleavedSamples[f * 2] * gain;
            float inR = interleavedSamples[f * 2 + 1] * gain;
            if (!std::isfinite(inL)) inL = 0.0f;
            if (!std::isfinite(inR)) inR = 0.0f;

            float upL0 = 0.0f, upR0 = 0.0f, upL1 = 0.0f, upR1 = 0.0f;
            oversampler_.upsampleFrame(inL, inR, upL0, upR0, upL1, upR1);

            processStereoSample(upL0, upR0);
            processStereoSample(upL1, upR1);

            float outL = 0.0f, outR = 0.0f;
            oversampler_.downsampleFrame(upL0, upR0, upL1, upR1, outL, outR);

            interleavedSamples[f * 2] = outL;
            interleavedSamples[f * 2 + 1] = outR;
        }
    } else {
        for (size_t f = 0; f < frameCount; ++f) {
            smoothedLinearGain_ += (targetLinearGain_ - smoothedLinearGain_) * gainSmoothAlpha_;
            const float gain = static_cast<float>(smoothedLinearGain_);

            float left = interleavedSamples[f * 2] * gain;
            float right = interleavedSamples[f * 2 + 1] * gain;
            if (!std::isfinite(left)) left = 0.0f;
            if (!std::isfinite(right)) right = 0.0f;

            processStereoSample(left, right);

            interleavedSamples[f * 2] = left;
            interleavedSamples[f * 2 + 1] = right;
        }
    }

    limiter_.processInterleavedStereo(interleavedSamples, frameCount);
}

double Equalizer::compositeMagnitudeDbAt(double frequencyHz) const noexcept {
    if (!isEnabled()) {
        return 0.0;
    }
    const double baseSr = sampleRateHz_.load(std::memory_order_acquire);
    const bool use2x = oversampling2x_.load(std::memory_order_acquire) && baseSr < 88200.0;
    const double effSr = use2x ? baseSr * 2.0 : baseSr;

    const bool peqOn = peqEnabled_.load(std::memory_order_acquire);
    const PeqSnapshot peqSnap = snapshotForControl();

    double totalDb = static_cast<double>(preampDb_.load(std::memory_order_acquire));
    if (peqOn) {
        totalDb += static_cast<double>(peqSnap.preampDb);
    }
    if (autoGain_.load(std::memory_order_acquire)) {
        totalDb += static_cast<double>(autoGainCompDb_.load(std::memory_order_acquire));
    }

    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        BiquadFilter temp;
        temp.configure(kEqBandSpecs[i].filterType, effSr, kEqBandSpecs[i].frequencyHz, kEqBandSpecs[i].q, gain, true);
        totalDb += temp.magnitudeDbAt(frequencyHz, effSr);
    }
    if (peqOn) {
        for (size_t i = 0; i < peqSnap.count; ++i) {
            const auto& b = peqSnap.bands[i];
            if (!b.enabled) continue;
            BiquadFilter temp;
            temp.configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, true);
            totalDb += temp.magnitudeDbAt(frequencyHz, effSr);
        }
    }
    return totalDb;
}

const std::vector<EqPreset>& Equalizer::builtInPresets() {
    static const std::vector<EqPreset> kPresets = {
        {"Flat",          { 0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f}, true},
        {"Rock",          { 4.0f,  3.0f,  1.0f, -1.0f, -1.0f,  1.0f,  3.0f,  4.0f,  4.0f,  3.0f}, true},
        {"Pop",           {-1.0f,  2.0f,  4.0f,  4.0f,  2.0f,  0.0f, -1.0f, -1.0f,  1.0f,  2.0f}, true},
        {"Jazz",          { 3.0f,  2.0f,  1.0f,  2.0f, -1.0f, -1.0f,  0.0f,  1.0f,  2.0f,  3.0f}, true},
        {"Classical",     { 0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f, -2.0f, -2.0f, -2.0f, -3.0f}, true},
        {"Electronic",    { 5.0f,  4.0f,  2.0f,  0.0f, -2.0f, -1.0f,  0.0f,  2.0f,  4.0f,  5.0f}, true},
        {"Harman Target", { 4.0f,  3.5f,  1.5f, -0.5f,  0.0f,  0.5f,  1.5f,  2.0f,  1.0f, -1.0f}, true},
        {"Studio Vocal",  {-2.0f, -1.0f,  0.0f,  1.0f,  2.0f,  2.5f,  3.0f,  1.5f,  0.5f, -0.5f}, true},
        {"Warm Analog",   { 2.5f,  2.0f,  1.5f,  1.0f,  0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -2.5f}, true},
        {"Acoustic",      { 2.0f,  1.5f,  0.5f,  0.0f,  1.0f,  1.5f,  2.0f,  2.5f,  2.0f,  1.0f}, true},
    };
    return kPresets;
}

bool Equalizer::findBuiltInPreset(std::string_view name, EqPreset& outPreset) {
    for (const auto& preset : builtInPresets()) {
        if (preset.name == name) {
            outPreset = preset;
            return true;
        }
    }
    return false;
}

bool Equalizer::parseAutoEqText(std::string_view text, std::string_view fallbackName, AutoEqProfile& outProfile) {
    AutoEqProfile parsed;
    parsed.name = trimAscii(fallbackName);
    if (parsed.name.empty()) {
        parsed.name = "AutoEq Profile";
    }

    // Strip UTF-8 BOM if present
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.remove_prefix(3);
    }

    std::istringstream stream{std::string(text)};
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string trimmed = trimAscii(line);
        if (trimmed.empty()) continue;

        // Optional "# Name: ..." comment header
        if (trimmed[0] == '#') {
            std::string body = trimAscii(std::string_view(trimmed).substr(1));
            if (body.rfind("Name:", 0) == 0 || body.rfind("Profile:", 0) == 0) {
                const size_t colon = body.find(':');
                std::string n = trimAscii(std::string_view(body).substr(colon + 1));
                if (!n.empty()) parsed.name = n;
            }
            continue;
        }

        // Tokenize whitespace-separated fields
        std::istringstream lss(trimmed);
        std::vector<std::string> tokens;
        std::string tok;
        while (lss >> tok) {
            tokens.push_back(tok);
        }
        if (tokens.empty()) continue;

        const std::string head = toUpperAscii(tokens[0]);
        if (head == "PREAMP:" && tokens.size() >= 2) {
            double db = 0.0;
            if (parseDoubleFlexible(tokens[1], db)) {
                parsed.preampDb = static_cast<float>(std::clamp(db, -24.0, 12.0));
            }
            continue;
        }

        if (head == "FILTER" && tokens.size() >= 6 && parsed.bands.size() < kMaxParametricBands) {
            // Format: Filter <N>: ON <TYPE> Fc <Hz> Hz [Gain <dB> dB] [Q <val>]
            size_t idx = 1;
            // Skip filter index token ("1:" or "1")
            if (idx < tokens.size() && (std::isdigit(static_cast<unsigned char>(tokens[idx][0])) || tokens[idx].back() == ':')) {
                ++idx;
            }
            if (idx >= tokens.size()) continue;

            const std::string stateTok = toUpperAscii(tokens[idx]);
            bool bandOn = true;
            if (stateTok == "ON") {
                bandOn = true;
                ++idx;
            } else if (stateTok == "OFF") {
                bandOn = false;
                ++idx;
            }
            if (idx >= tokens.size()) continue;

            const std::string typeTok = toUpperAscii(tokens[idx++]);
            ParametricBand band;
            band.enabled = bandOn;
            band.q = 0.7071;

            if (typeTok == "PK" || typeTok == "PEQ") {
                band.type = BiquadType::Peaking;
                band.q = 1.41;
            } else if (typeTok == "LSC" || typeTok == "LS" || typeTok == "LSQ") {
                band.type = BiquadType::LowShelf;
                band.q = 0.7071;
            } else if (typeTok == "HSC" || typeTok == "HS" || typeTok == "HSQ") {
                band.type = BiquadType::HighShelf;
                band.q = 0.7071;
            } else if (typeTok == "LP" || typeTok == "LPQ") {
                band.type = BiquadType::LowPass;
            } else if (typeTok == "HP" || typeTok == "HPQ") {
                band.type = BiquadType::HighPass;
            } else if (typeTok == "NO") {
                band.type = BiquadType::Notch;
                band.q = 4.0;
            } else if (typeTok == "BP") {
                band.type = BiquadType::BandPass;
            } else {
                continue;
            }

            bool hasFreq = false;
            while (idx + 1 < tokens.size()) {
                const std::string key = toUpperAscii(tokens[idx]);
                double val = 0.0;
                if (key == "FC" && parseDoubleFlexible(tokens[idx + 1], val)) {
                    band.frequencyHz = std::clamp(val, 10.0, 22000.0);
                    hasFreq = true;
                    idx += 2;
                } else if (key == "GAIN" && parseDoubleFlexible(tokens[idx + 1], val)) {
                    band.gainDb = std::clamp(val, -24.0, 24.0);
                    idx += 2;
                } else if (key == "Q" && parseDoubleFlexible(tokens[idx + 1], val)) {
                    band.q = std::clamp(val, 0.1, 18.0);
                    idx += 2;
                } else {
                    ++idx;
                }
            }

            if (hasFreq) {
                parsed.bands.push_back(band);
            }
        }
    }

    if (parsed.bands.empty()) {
        return false;
    }
    outProfile = std::move(parsed);
    return true;
}

std::string Equalizer::serializeAutoEqText(const AutoEqProfile& profile) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    if (!profile.name.empty()) {
        oss << "# Name: " << profile.name << "\n";
    }
    oss << "Preamp: " << profile.preampDb << " dB\n";
    for (size_t i = 0; i < profile.bands.size(); ++i) {
        const auto& b = profile.bands[i];
        oss << "Filter " << (i + 1) << ": "
            << (b.enabled ? "ON " : "OFF ")
            << biquadTypeToAutoEqCode(b.type)
            << " Fc " << b.frequencyHz << " Hz"
            << " Gain " << b.gainDb << " dB"
            << " Q " << b.q << "\n";
    }
    return oss.str();
}

} // namespace audio_dsp
