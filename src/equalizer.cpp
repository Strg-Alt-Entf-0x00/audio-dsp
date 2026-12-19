#include <audio_dsp/equalizer.h>
#include <audio_dsp/core.h>
#include <audio_dsp/fft.h>
#include <audio_dsp/stft.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <locale>
#include <numbers>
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
        case BiquadType::AllPass:   return "AP";
        case BiquadType::TiltShelf: return "TILT";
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
    const EqPhaseMode cur = phaseMode_.load(std::memory_order_acquire);
    if (enabled && cur == EqPhaseMode::ZeroLatencyZdf) {
        phaseMode_.store(EqPhaseMode::NaturalPhase2x, std::memory_order_release);
    } else if (!enabled && cur == EqPhaseMode::NaturalPhase2x) {
        phaseMode_.store(EqPhaseMode::ZeroLatencyZdf, std::memory_order_release);
    }
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setPhaseMode(EqPhaseMode mode) noexcept {
    phaseMode_.store(mode, std::memory_order_release);
    oversampling2x_.store(mode == EqPhaseMode::NaturalPhase2x, std::memory_order_release);
    recomputeAutoGain();
    version_.fetch_add(1, std::memory_order_acq_rel);
}

void Equalizer::setChannelRouting(EqChannelRouting routing) noexcept {
    channelRouting_.store(routing, std::memory_order_release);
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
        // Sequential consistency prevents store-load reordering with audioReadPeqSlot_ on ARM64/x86
        activePeqSlot_.store(nextSlot, std::memory_order_seq_cst);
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
        activePeqSlot_.store(nextSlot, std::memory_order_seq_cst);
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
        dynamicStates_[i].detectorFilter.reset();
        dynamicStates_[i].envelope = 0.0;
        dynamicStates_[i].currentDynGainDb = 0.0;
        dynamicStates_[i].updateCounter = 0;
    }
    oversampler_.reset();
    linearPhaseConvolver_.reset();
    limiter_.reset();
}

int Equalizer::writablePeqSlotLocked() const {
    const int activeSlot = activePeqSlot_.load(std::memory_order_seq_cst);
    const int audioSlot = audioReadPeqSlot_.load(std::memory_order_seq_cst);
    for (int i = 0; i < static_cast<int>(peqSlots_.size()); ++i) {
        if (i != activeSlot && i != audioSlot) {
            return i;
        }
    }
    throw std::logic_error("No writable parametric EQ snapshot slot is available");
}

Equalizer::PeqSnapshot Equalizer::snapshotForAudio() noexcept {
    for (;;) {
        const int slot = activePeqSlot_.load(std::memory_order_seq_cst);
        // Dekker-style seq_cst store-then-load guarantees no ARM64/x86 store-load reordering
        audioReadPeqSlot_.store(slot, std::memory_order_seq_cst);
        if (slot != activePeqSlot_.load(std::memory_order_seq_cst)) {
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
    const EqPhaseMode mode = phaseMode_.load(std::memory_order_acquire);
    const bool use2x = (oversampling2x_.load(std::memory_order_acquire) || mode == EqPhaseMode::NaturalPhase2x)
                       && baseSr < 88200.0 && mode != EqPhaseMode::LinearPhaseFir;
    const double effSr = use2x ? baseSr * 2.0 : baseSr;
    const FilterTopology topo = (mode == EqPhaseMode::ZeroLatencyMatched)
        ? FilterTopology::MatchedAnalog : FilterTopology::ZdfSvf;

    std::array<BiquadFilter, kEqBandCount> gFilters{};
    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        gFilters[i].configure(
            kEqBandSpecs[i].filterType, effSr, kEqBandSpecs[i].frequencyHz, kEqBandSpecs[i].q, gain, true, topo);
    }

    const bool peqOn = peqEnabled_.load(std::memory_order_acquire);
    const PeqSnapshot peqSnap = snapshotForControl();
    std::array<BiquadFilter, kMaxParametricBands> pFilters{};
    size_t pCount = peqOn ? peqSnap.count : 0;
    for (size_t i = 0; i < pCount; ++i) {
        const auto& b = peqSnap.bands[i];
        if (b.enabled) {
            pFilters[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, true, topo);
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

void Equalizer::rebuildLinearPhaseIr(
    double sr, const PeqSnapshot& peqSnap, bool peqOn, double totalLinearGain) {
    // Synthesize exact zero-phase (linear-phase) FIR kernel via frequency-sampling + Kaiser window
    constexpr size_t kFftLen = kLinearPhaseFirLength * 2; // 2048-pt FFT -> 1024-tap symmetric FIR
    constexpr size_t kBins = kFftLen / 2 + 1;

    std::array<BiquadFilter, kEqBandCount> gFilters{};
    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        gFilters[i].configure(
            kEqBandSpecs[i].filterType, sr, kEqBandSpecs[i].frequencyHz, kEqBandSpecs[i].q, gain, true,
            FilterTopology::MatchedAnalog);
    }
    std::array<BiquadFilter, kMaxParametricBands> pFilters{};
    const size_t pCount = peqOn ? peqSnap.count : 0;
    for (size_t i = 0; i < pCount; ++i) {
        const auto& b = peqSnap.bands[i];
        if (b.enabled) {
            pFilters[i].configure(b.type, sr, b.frequencyHz, b.q, b.gainDb, true, FilterTopology::MatchedAnalog);
        }
    }

    FftDouble fft(kFftLen);
    FftDouble::Workspace ws;
    ws.prepare(kFftLen);
    std::vector<double> specRe(kBins, 0.0);
    std::vector<double> specIm(kBins, 0.0);
    std::vector<double> irFull(kFftLen, 0.0);

    for (size_t k = 0; k < kBins; ++k) {
        const double freq = (k == 0) ? 1.0
                          : (k == kBins - 1) ? (sr * 0.499)
                          : (sr * static_cast<double>(k) / static_cast<double>(kFftLen));
        double db = 0.0;
        for (size_t i = 0; i < kEqBandCount; ++i) {
            db += gFilters[i].magnitudeDbAt(freq, sr);
        }
        for (size_t i = 0; i < pCount; ++i) {
            db += pFilters[i].magnitudeDbAt(freq, sr);
        }
        // Pure real spectrum => zero-phase impulse response centered at index 0
        specRe[k] = totalLinearGain * math::dbToLinear(db);
        specIm[k] = 0.0;
    }

    fft.inverseReal(specRe.data(), specIm.data(), irFull.data(), ws);

    // Circular shift by kLinearPhaseFirLength/2 and apply Kaiser window (beta = 7.5 => ~75 dB sidelobes)
    constexpr size_t kHalf = kLinearPhaseFirLength / 2;
    std::vector<float> window(kLinearPhaseFirLength);
    generateWindow(WindowType::Kaiser, window.data(), kLinearPhaseFirLength, false, 7.5);

    std::vector<float> fir(kLinearPhaseFirLength, 0.0f);
    for (size_t i = 0; i < kLinearPhaseFirLength; ++i) {
        const size_t srcIdx = (i + kFftLen - kHalf) % kFftLen;
        fir[i] = static_cast<float>(irFull[srcIdx]) * window[i];
    }

    linearPhaseConvolver_.loadImpulseResponse(fir.data(), fir.size(), 2, 256);
}

void Equalizer::syncFiltersIfDirty() noexcept {
    const uint64_t currentVersion = version_.load(std::memory_order_acquire);
    if (currentVersion == appliedVersion_) {
        return;
    }

    const double sr = sampleRateHz_.load(std::memory_order_acquire);
    const bool srChanged = std::abs(sr - appliedSampleRate_) > 0.5;
    const EqPhaseMode mode = phaseMode_.load(std::memory_order_acquire);
    const EqChannelRouting routing = channelRouting_.load(std::memory_order_acquire);
    const bool want2x = (oversampling2x_.load(std::memory_order_acquire) || mode == EqPhaseMode::NaturalPhase2x)
                        && sr < 88200.0 && mode != EqPhaseMode::LinearPhaseFir;
    const bool modeChanged = (mode != appliedPhaseMode_);
    const bool osChanged = (want2x != appliedOversampling_);
    const bool hardReset = srChanged || osChanged || modeChanged || (appliedVersion_ == 0);

    appliedSampleRate_ = sr;
    appliedOversampling_ = want2x;
    appliedPhaseMode_ = mode;
    appliedRouting_ = routing;

    const double effSr = want2x ? (sr * 2.0) : sr;
    const FilterTopology topo = (mode == EqPhaseMode::ZeroLatencyMatched)
        ? FilterTopology::MatchedAnalog : FilterTopology::ZdfSvf;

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

    if (mode == EqPhaseMode::LinearPhaseFir) {
        rebuildLinearPhaseIr(sr, peqSnap, peqOn, targetLinearGain_);
        appliedVersion_ = currentVersion;
        return;
    }

    for (size_t i = 0; i < kEqBandCount; ++i) {
        const double gain = static_cast<double>(targetGains_[i].load(std::memory_order_acquire));
        const auto& spec = kEqBandSpecs[i];
        leftFilters_[i].configure(spec.filterType, effSr, spec.frequencyHz, spec.q, gain, hardReset, topo);
        rightFilters_[i].configure(spec.filterType, effSr, spec.frequencyHz, spec.q, gain, hardReset, topo);
        if (hardReset) {
            leftFilters_[i].reset();
            rightFilters_[i].reset();
        }
    }

    appliedPeqEnabled_ = peqOn;
    appliedPeqCount_ = peqOn ? peqSnap.count : 0;
    hasAnyDynamicBand_ = false;
    for (size_t i = 0; i < kMaxParametricBands; ++i) {
        appliedPeqBands_[i] = (peqOn && i < peqSnap.count) ? peqSnap.bands[i] : ParametricBand{};
        if (peqOn && i < peqSnap.count && peqSnap.bands[i].enabled) {
            const auto& b = peqSnap.bands[i];
            const FilterTopology bandTopo = b.dynamic.enabled ? FilterTopology::ZdfSvf : topo;
            peqLeftFilters_[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, hardReset, bandTopo);
            peqRightFilters_[i].configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, hardReset, bandTopo);
            if (b.dynamic.enabled) {
                hasAnyDynamicBand_ = true;
                auto& ds = dynamicStates_[i];
                ds.detectorFilter.configure(
                    BiquadType::BandPass, effSr, b.frequencyHz, std::max(0.5, b.q), 0.0, true, FilterTopology::ZdfSvf);
                const double atkSec = std::clamp(b.dynamic.attackMs, 0.5, 500.0) * 0.001;
                const double relSec = std::clamp(b.dynamic.releaseMs, 5.0, 2000.0) * 0.001;
                ds.attackCoeff = 1.0 - std::exp(-1.0 / std::max(1.0, effSr * atkSec));
                ds.releaseCoeff = 1.0 - std::exp(-1.0 / std::max(1.0, effSr * relSec));
                if (hardReset) {
                    ds.detectorFilter.reset();
                    ds.envelope = 0.0;
                    ds.currentDynGainDb = 0.0;
                }
            }
        } else {
            peqLeftFilters_[i].configure(BiquadType::Bypass, effSr, 1000.0, 1.0, 0.0, hardReset, topo);
            peqRightFilters_[i].configure(BiquadType::Bypass, effSr, 1000.0, 1.0, 0.0, hardReset, topo);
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

    ScopedNoDenormals noDenormals;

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

    // Linear-Phase FIR mastering EQ path
    if (appliedPhaseMode_ == EqPhaseMode::LinearPhaseFir) {
        if (appliedRouting_ == EqChannelRouting::Stereo) {
            linearPhaseConvolver_.processInterleavedStereo(interleavedSamples, frameCount);
        } else {
            constexpr double kInvSqrt2 = std::numbers::sqrt2 * 0.5;
            for (size_t f = 0; f < frameCount; ++f) {
                float l = std::isfinite(interleavedSamples[f * 2]) ? interleavedSamples[f * 2] : 0.0f;
                float r = std::isfinite(interleavedSamples[f * 2 + 1]) ? interleavedSamples[f * 2 + 1] : 0.0f;
                if (appliedRouting_ == EqChannelRouting::MidOnly) {
                    float m = static_cast<float>((l + r) * kInvSqrt2);
                    const float s = static_cast<float>((l - r) * kInvSqrt2);
                    linearPhaseConvolver_.processChannel(0, &m, 1);
                    interleavedSamples[f * 2] = static_cast<float>((m + s) * kInvSqrt2);
                    interleavedSamples[f * 2 + 1] = static_cast<float>((m - s) * kInvSqrt2);
                } else if (appliedRouting_ == EqChannelRouting::SideOnly) {
                    const float m = static_cast<float>((l + r) * kInvSqrt2);
                    float s = static_cast<float>((l - r) * kInvSqrt2);
                    linearPhaseConvolver_.processChannel(1, &s, 1);
                    interleavedSamples[f * 2] = static_cast<float>((m + s) * kInvSqrt2);
                    interleavedSamples[f * 2 + 1] = static_cast<float>((m - s) * kInvSqrt2);
                } else if (appliedRouting_ == EqChannelRouting::LeftOnly) {
                    linearPhaseConvolver_.processChannel(0, &l, 1);
                    interleavedSamples[f * 2] = l;
                    interleavedSamples[f * 2 + 1] = r;
                } else if (appliedRouting_ == EqChannelRouting::RightOnly) {
                    linearPhaseConvolver_.processChannel(1, &r, 1);
                    interleavedSamples[f * 2] = l;
                    interleavedSamples[f * 2 + 1] = r;
                }
            }
        }
        limiter_.processInterleavedStereo(interleavedSamples, frameCount);
        return;
    }

    const double effSr = appliedOversampling_ ? (appliedSampleRate_ * 2.0) : appliedSampleRate_;
    constexpr double kInvSqrt2 = std::numbers::sqrt2 * 0.5;

    // Full 64-bit internal bus cascade (no float truncation between filter stages!)
    auto processStereoDouble = [&](double& l, double& r) noexcept {
        const EqChannelRouting globalRoute = appliedRouting_;
        if (globalRoute == EqChannelRouting::MidOnly || globalRoute == EqChannelRouting::SideOnly) {
            double mid = (l + r) * kInvSqrt2;
            double side = (l - r) * kInvSqrt2;
            double& target = (globalRoute == EqChannelRouting::MidOnly) ? mid : side;
            auto& bank = (globalRoute == EqChannelRouting::MidOnly) ? leftFilters_ : rightFilters_;
            for (size_t b = 0; b < kEqBandCount; ++b) {
                target = bank[b].processSampleDouble(target);
            }
            if (appliedPeqEnabled_) {
                auto& pBank = (globalRoute == EqChannelRouting::MidOnly) ? peqLeftFilters_ : peqRightFilters_;
                for (size_t b = 0; b < appliedPeqCount_; ++b) {
                    target = pBank[b].processSampleDouble(target);
                }
            }
            l = (mid + side) * kInvSqrt2;
            r = (mid - side) * kInvSqrt2;
            return;
        }

        const bool doL = (globalRoute == EqChannelRouting::Stereo || globalRoute == EqChannelRouting::LeftOnly);
        const bool doR = (globalRoute == EqChannelRouting::Stereo || globalRoute == EqChannelRouting::RightOnly);
        for (size_t b = 0; b < kEqBandCount; ++b) {
            if (doL) l = leftFilters_[b].processSampleDouble(l);
            if (doR) r = rightFilters_[b].processSampleDouble(r);
        }
        if (appliedPeqEnabled_) {
            for (size_t b = 0; b < appliedPeqCount_; ++b) {
                const auto& band = appliedPeqBands_[b];
                if (hasAnyDynamicBand_ && band.enabled && band.dynamic.enabled) {
                    auto& ds = dynamicStates_[b];
                    const double detIn = 0.5 * (l + r);
                    const double detFiltered = std::abs(ds.detectorFilter.processSampleDouble(detIn));
                    const double coeff = (detFiltered > ds.envelope) ? ds.attackCoeff : ds.releaseCoeff;
                    ds.envelope += (detFiltered - ds.envelope) * coeff;
                    if ((++ds.updateCounter & 7u) == 0u) {
                        const double envDb = math::linearToDb(ds.envelope, -120.0);
                        const double overDb = std::max(0.0, envDb - band.dynamic.thresholdDb);
                        const double ratio = std::max(1.0, band.dynamic.ratio);
                        const double reduction = std::min(
                            std::abs(band.dynamic.maxRangeDb),
                            overDb * (1.0 - 1.0 / ratio));
                        const double dynGain = (band.dynamic.maxRangeDb >= 0.0)
                            ? (band.gainDb - reduction)
                            : (band.gainDb + reduction);
                        if (std::abs(dynGain - ds.currentDynGainDb) > 0.02) {
                            ds.currentDynGainDb = dynGain;
                            peqLeftFilters_[b].configure(
                                band.type, effSr, band.frequencyHz, band.q, dynGain, false, FilterTopology::ZdfSvf);
                            peqRightFilters_[b].configure(
                                band.type, effSr, band.frequencyHz, band.q, dynGain, false, FilterTopology::ZdfSvf);
                        }
                    }
                }
                if (band.routing == EqChannelRouting::MidOnly) {
                    double mid = (l + r) * kInvSqrt2;
                    const double side = (l - r) * kInvSqrt2;
                    mid = peqLeftFilters_[b].processSampleDouble(mid);
                    l = (mid + side) * kInvSqrt2;
                    r = (mid - side) * kInvSqrt2;
                } else if (band.routing == EqChannelRouting::SideOnly) {
                    const double mid = (l + r) * kInvSqrt2;
                    double side = (l - r) * kInvSqrt2;
                    side = peqRightFilters_[b].processSampleDouble(side);
                    l = (mid + side) * kInvSqrt2;
                    r = (mid - side) * kInvSqrt2;
                } else {
                    if (doL) l = peqLeftFilters_[b].processSampleDouble(l);
                    if (doR) r = peqRightFilters_[b].processSampleDouble(r);
                }
            }
        }
    };

    if (appliedOversampling_) {
        for (size_t f = 0; f < frameCount; ++f) {
            smoothedLinearGain_ += (targetLinearGain_ - smoothedLinearGain_) * gainSmoothAlpha_;
            const double gain = smoothedLinearGain_;

            double inL = static_cast<double>(interleavedSamples[f * 2]) * gain;
            double inR = static_cast<double>(interleavedSamples[f * 2 + 1]) * gain;
            if (!std::isfinite(inL)) inL = 0.0;
            if (!std::isfinite(inR)) inR = 0.0;

            double upL0 = 0.0, upR0 = 0.0, upL1 = 0.0, upR1 = 0.0;
            oversampler_.upsampleFrameDouble(inL, inR, upL0, upR0, upL1, upR1);

            processStereoDouble(upL0, upR0);
            processStereoDouble(upL1, upR1);

            double outL = 0.0, outR = 0.0;
            oversampler_.downsampleFrameDouble(upL0, upR0, upL1, upR1, outL, outR);

            interleavedSamples[f * 2] = static_cast<float>(outL);
            interleavedSamples[f * 2 + 1] = static_cast<float>(outR);
        }
    } else {
        for (size_t f = 0; f < frameCount; ++f) {
            smoothedLinearGain_ += (targetLinearGain_ - smoothedLinearGain_) * gainSmoothAlpha_;
            const double gain = smoothedLinearGain_;

            double left = static_cast<double>(interleavedSamples[f * 2]) * gain;
            double right = static_cast<double>(interleavedSamples[f * 2 + 1]) * gain;
            if (!std::isfinite(left)) left = 0.0;
            if (!std::isfinite(right)) right = 0.0;

            processStereoDouble(left, right);

            interleavedSamples[f * 2] = static_cast<float>(left);
            interleavedSamples[f * 2 + 1] = static_cast<float>(right);
        }
    }

    limiter_.processInterleavedStereo(interleavedSamples, frameCount);
}

double Equalizer::compositeMagnitudeDbAt(double frequencyHz) const noexcept {
    if (!isEnabled()) {
        return 0.0;
    }
    const double baseSr = sampleRateHz_.load(std::memory_order_acquire);
    const EqPhaseMode mode = phaseMode_.load(std::memory_order_acquire);
    const bool use2x = (oversampling2x_.load(std::memory_order_acquire) || mode == EqPhaseMode::NaturalPhase2x)
                       && baseSr < 88200.0 && mode != EqPhaseMode::LinearPhaseFir;
    const double effSr = use2x ? baseSr * 2.0 : baseSr;
    const FilterTopology topo = (mode == EqPhaseMode::ZeroLatencyMatched || mode == EqPhaseMode::LinearPhaseFir)
        ? FilterTopology::MatchedAnalog : FilterTopology::ZdfSvf;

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
        temp.configure(
            kEqBandSpecs[i].filterType, effSr, kEqBandSpecs[i].frequencyHz, kEqBandSpecs[i].q, gain, true, topo);
        totalDb += temp.magnitudeDbAt(frequencyHz, effSr);
    }
    if (peqOn) {
        for (size_t i = 0; i < peqSnap.count; ++i) {
            const auto& b = peqSnap.bands[i];
            if (!b.enabled) continue;
            BiquadFilter temp;
            temp.configure(b.type, effSr, b.frequencyHz, b.q, b.gainDb, true, topo);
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

        if (trimmed[0] == '#') {
            std::string body = trimAscii(std::string_view(trimmed).substr(1));
            if (body.rfind("Name:", 0) == 0 || body.rfind("Profile:", 0) == 0) {
                const size_t colon = body.find(':');
                std::string n = trimAscii(std::string_view(body).substr(colon + 1));
                if (!n.empty()) parsed.name = n;
            }
            continue;
        }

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
            size_t idx = 1;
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
                band.q = 1.0; // Maps to Butterworth 1/sqrt(2) smoothly
            } else if (typeTok == "HSC" || typeTok == "HS" || typeTok == "HSQ") {
                band.type = BiquadType::HighShelf;
                band.q = 1.0;
            } else if (typeTok == "LP" || typeTok == "LPQ") {
                band.type = BiquadType::LowPass;
            } else if (typeTok == "HP" || typeTok == "HPQ") {
                band.type = BiquadType::HighPass;
            } else if (typeTok == "NO") {
                band.type = BiquadType::Notch;
                band.q = 4.0;
            } else if (typeTok == "BP") {
                band.type = BiquadType::BandPass;
            } else if (typeTok == "AP") {
                band.type = BiquadType::AllPass;
            } else if (typeTok == "TILT") {
                band.type = BiquadType::TiltShelf;
                band.q = 1.0;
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
