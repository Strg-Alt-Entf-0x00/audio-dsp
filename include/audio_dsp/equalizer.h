#pragma once

#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/convolver.h>
#include <audio_dsp/export.h>
#include <audio_dsp/mastering_dsp.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace audio_dsp {

inline constexpr size_t kEqBandCount = 10;
inline constexpr size_t kMaxParametricBands = 16;
inline constexpr float kEqMinGainDb = -12.0f;
inline constexpr float kEqMaxGainDb = 12.0f;

struct EqBandSpec {
    double frequencyHz;
    const char* label;
    BiquadType filterType;
    double q;
};

inline constexpr std::array<EqBandSpec, kEqBandCount> kEqBandSpecs = {{
    {31.0,    "31",  BiquadType::LowShelf,  1.0},
    {62.0,    "62",  BiquadType::Peaking,   1.41},
    {125.0,   "125", BiquadType::Peaking,   1.41},
    {250.0,   "250", BiquadType::Peaking,   1.41},
    {500.0,   "500", BiquadType::Peaking,   1.41},
    {1000.0,  "1k",  BiquadType::Peaking,   1.41},
    {2000.0,  "2k",  BiquadType::Peaking,   1.41},
    {4000.0,  "4k",  BiquadType::Peaking,   1.41},
    {8000.0,  "8k",  BiquadType::Peaking,   1.41},
    {16000.0, "16k", BiquadType::HighShelf, 1.0},
}};

struct EqPreset {
    std::string name;
    std::array<float, kEqBandCount> gainsDb{};
    bool builtIn = false;
};

enum class EqPhaseMode : uint8_t {
    /** 64-bit Cytomic ZDF-SVF (zero latency, click-free modulation). */
    ZeroLatencyZdf = 0,
    /** Matched-analog biquads (zero latency, zero Nyquist cramping at 1x sample rate). */
    ZeroLatencyMatched,
    /** 2x oversampled 64-bit ZDF-SVF (natural analog phase & zero cramping). */
    NaturalPhase2x,
    /** Zero-phase-distortion Linear-Phase FIR EQ synthesized via FFT partitioned convolution. */
    LinearPhaseFir,
};

enum class EqChannelRouting : uint8_t {
    Stereo = 0, // Process L and R identically
    MidOnly,    // Process Mid (L+R)/sqrt(2), leave Side untouched
    SideOnly,   // Process Side (L-R)/sqrt(2), leave Mid untouched
    LeftOnly,   // Process Left only
    RightOnly,  // Process Right only
};

/**
 * Optional per-band Dynamic EQ envelope modulation settings.
 */
struct DynamicBandConfig {
    bool enabled = false;
    double thresholdDb = -18.0;
    double ratio = 2.0;        // > 1.0 compresses when exceeding threshold
    double maxRangeDb = 6.0;   // Maximum dynamic cut/boost excursion in dB
    double attackMs = 10.0;
    double releaseMs = 100.0;
};

/**
 * Free-form parametric EQ band (used for AutoEq headphone calibration profiles,
 * custom mastering curves, and optional per-band Dynamic EQ).
 */
struct ParametricBand {
    bool enabled = false;
    BiquadType type = BiquadType::Peaking;
    double frequencyHz = 1000.0;
    double gainDb = 0.0;
    double q = 1.41;
    EqChannelRouting routing = EqChannelRouting::Stereo;
    DynamicBandConfig dynamic{};
};

struct AutoEqProfile {
    std::string name;
    float preampDb = 0.0f;
    std::vector<ParametricBand> bands;
};

/**
 * Studio Mastering Stereo Equalizer:
 *  - 10-band ISO graphic equalizer + up to 16 Parametric / AutoEq / Dynamic EQ bands
 *  - Full 64-bit IEEE-754 double internal signal bus (zero inter-band float truncation)
 *  - Selectable phase engines: Zero-Latency ZDF-SVF, Zero-Latency Matched-Analog,
 *    Natural-Phase 2x Oversampled, and Linear-Phase FIR (FFT partitioned convolution)
 *  - Stereo & Mid/Side (M/S) routing
 *  - Optional Automatic Headroom Compensation (Auto-Gain)
 *  - Optional 8x Oversampled Lookahead True-Peak Limiter (-0.3 dBTP)
 *  - Strictly seq_cst lock-free snapshot handoff (ARM64 & x86/x64 safe, zero audio-thread allocs)
 */
class AUDIO_DSP_API Equalizer {
public:
    Equalizer();

    void setSampleRate(double sampleRateHz) noexcept;
    [[nodiscard]] double sampleRate() const noexcept { return sampleRateHz_.load(std::memory_order_acquire); }

    void setEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isEnabled() const noexcept {
        return (enabledState_.load(std::memory_order_acquire) & 1u) != 0;
    }

    void setBandGain(size_t bandIndex, float gainDb) noexcept;
    [[nodiscard]] float bandGain(size_t bandIndex) const noexcept;

    void setAllGains(const std::array<float, kEqBandCount>& gainsDb) noexcept;
    [[nodiscard]] std::array<float, kEqBandCount> allGains() const noexcept;

    void setPreampDb(float preampDb) noexcept;
    [[nodiscard]] float preampDb() const noexcept { return preampDb_.load(std::memory_order_acquire); }

    // Mastering DSP toggles & phase/routing modes
    void setOversampling2x(bool enabled) noexcept;
    [[nodiscard]] bool isOversampling2x() const noexcept { return oversampling2x_.load(std::memory_order_acquire); }

    void setPhaseMode(EqPhaseMode mode) noexcept;
    [[nodiscard]] EqPhaseMode phaseMode() const noexcept { return phaseMode_.load(std::memory_order_acquire); }

    void setChannelRouting(EqChannelRouting routing) noexcept;
    [[nodiscard]] EqChannelRouting channelRouting() const noexcept {
        return channelRouting_.load(std::memory_order_acquire);
    }

    /** Returns algorithmic EQ latency in frames (0 for ZDF/Matched, tapRadius for LinearPhaseFir). */
    [[nodiscard]] size_t linearPhaseLatencyFrames() const noexcept {
        return (phaseMode_.load(std::memory_order_acquire) == EqPhaseMode::LinearPhaseFir)
            ? (kLinearPhaseFirLength / 2)
            : 0;
    }

    void setAutoGain(bool enabled) noexcept;
    [[nodiscard]] bool isAutoGain() const noexcept { return autoGain_.load(std::memory_order_acquire); }
    [[nodiscard]] float autoGainCompensationDb() const noexcept { return autoGainCompDb_.load(std::memory_order_acquire); }

    void setTruePeakLimiter(bool enabled) noexcept;
    [[nodiscard]] bool isTruePeakLimiter() const noexcept { return limiter_.isEnabled(); }
    [[nodiscard]] float limiterGainReductionDb() const noexcept { return limiter_.gainReductionDb(); }

    // Parametric / AutoEq / Dynamic profile (up to kMaxParametricBands bands)
    void setParametricProfile(const AutoEqProfile& profile);
    void clearParametricProfile();
    void setParametricEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isParametricEnabled() const noexcept { return peqEnabled_.load(std::memory_order_acquire); }
    [[nodiscard]] AutoEqProfile parametricProfile() const;
    [[nodiscard]] size_t parametricBandCount() const noexcept { return peqBandCount_.load(std::memory_order_acquire); }

    void resetState() noexcept;

    /**
     * Applies full mastering EQ chain in-place to interleaved stereo float PCM.
     * Finite samples pass through bit-exactly when disabled; non-finite samples
     * are replaced with zero.
     */
    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

    /**
     * Computes composite frequency response (in dB) at `frequencyHz`.
     */
    [[nodiscard]] double compositeMagnitudeDbAt(double frequencyHz) const noexcept;

    static float clampGain(float gainDb) noexcept;
    static const std::vector<EqPreset>& builtInPresets();
    static bool findBuiltInPreset(std::string_view name, EqPreset& outPreset);

    static bool parseAutoEqText(std::string_view text, std::string_view fallbackName, AutoEqProfile& outProfile);
    static std::string serializeAutoEqText(const AutoEqProfile& profile);

private:
    static constexpr size_t kLinearPhaseFirLength = 1024; // 512 frames latency (~10.7 ms @ 48 kHz)

    struct PeqSnapshot {
        std::array<ParametricBand, kMaxParametricBands> bands{};
        size_t count = 0;
        float preampDb = 0.0f;
    };

    struct DynamicBandState {
        BiquadFilter detectorFilter{};
        double envelope = 0.0;
        double attackCoeff = 0.01;
        double releaseCoeff = 0.001;
        double currentDynGainDb = 0.0;
        size_t updateCounter = 0;
    };

    void recomputeAutoGain() noexcept;
    void syncFiltersIfDirty() noexcept;
    void rebuildLinearPhaseIr(double sr, const PeqSnapshot& peqSnap, bool peqOn, double totalLinearGain);

    [[nodiscard]] PeqSnapshot snapshotForAudio() noexcept;
    [[nodiscard]] PeqSnapshot snapshotForControl() const;
    [[nodiscard]] int writablePeqSlotLocked() const;

    std::atomic<double> sampleRateHz_{44100.0};
    std::atomic<uint64_t> enabledState_{0};
    std::atomic<float> preampDb_{0.0f};
    std::atomic<bool> oversampling2x_{false};
    std::atomic<EqPhaseMode> phaseMode_{EqPhaseMode::ZeroLatencyZdf};
    std::atomic<EqChannelRouting> channelRouting_{EqChannelRouting::Stereo};
    std::atomic<bool> autoGain_{false};
    std::atomic<float> autoGainCompDb_{0.0f};
    std::array<std::atomic<float>, kEqBandCount> targetGains_{};
    std::atomic<uint64_t> version_{1};

    mutable std::mutex peqMutex_;
    mutable std::mutex autoGainMutex_;
    std::string peqName_;
    std::array<PeqSnapshot, 3> peqSlots_{};
    std::atomic<int> activePeqSlot_{0};
    std::atomic<int> audioReadPeqSlot_{-1};
    std::atomic<bool> peqEnabled_{false};
    std::atomic<size_t> peqBandCount_{0};

    // Audio-thread-only state
    uint64_t appliedVersion_ = 0;
    uint64_t processedEnabledGeneration_ = 0;
    double appliedSampleRate_ = 44100.0;
    bool appliedOversampling_ = false;
    EqPhaseMode appliedPhaseMode_ = EqPhaseMode::ZeroLatencyZdf;
    EqChannelRouting appliedRouting_ = EqChannelRouting::Stereo;
    double targetLinearGain_ = 1.0;
    double smoothedLinearGain_ = 1.0;
    double gainSmoothAlpha_ = 0.01;
    std::array<BiquadFilter, kEqBandCount> leftFilters_{};
    std::array<BiquadFilter, kEqBandCount> rightFilters_{};
    std::array<BiquadFilter, kMaxParametricBands> peqLeftFilters_{};
    std::array<BiquadFilter, kMaxParametricBands> peqRightFilters_{};
    std::array<ParametricBand, kMaxParametricBands> appliedPeqBands_{};
    std::array<DynamicBandState, kMaxParametricBands> dynamicStates_{};
    size_t appliedPeqCount_ = 0;
    bool appliedPeqEnabled_ = false;
    bool hasAnyDynamicBand_ = false;
    EllipticOversampler2x oversampler_{};
    PartitionedConvolver linearPhaseConvolver_{};
    TruePeakLimiter limiter_{};
};

} // namespace audio_dsp
