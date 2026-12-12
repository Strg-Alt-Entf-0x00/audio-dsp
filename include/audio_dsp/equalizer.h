#pragma once

#include <audio_dsp/biquad_filter.h>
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

/**
 * Free-form parametric EQ band (used for AutoEq headphone calibration profiles
 * and custom mastering curves, cascaded cleanly with the 10-band graphic rack).
 */
struct ParametricBand {
    bool enabled = false;
    BiquadType type = BiquadType::Peaking;
    double frequencyHz = 1000.0;
    double gainDb = 0.0;
    double q = 1.41;
};

struct AutoEqProfile {
    std::string name;
    float preampDb = 0.0f;
    std::vector<ParametricBand> bands;
};

/**
 * Real-time-safe Mastering Stereo Equalizer:
 *  - 10-band ISO graphic equalizer + up to 16 Parametric / AutoEq bands
 *  - 64-bit Cytomic Zero-Delay-Feedback State-Variable Filters (click-free modulation)
 *  - Optional elliptic 2x IIR oversampling (extends the usable high-frequency EQ response)
 *  - Optional Automatic Headroom Compensation (Auto-Gain)
 *  - Optional 8x Oversampled Lookahead True-Peak Limiter (-0.3 dBTP)
 *
 * UI threads update atomic targets / double-buffered PEQ profiles without blocking
 * the audio thread; the audio thread never allocates heap memory.
 */
class Equalizer {
public:
    Equalizer();

    void setSampleRate(double sampleRateHz) noexcept;
    [[nodiscard]] double sampleRate() const noexcept { return sampleRateHz_.load(std::memory_order_acquire); }

    /** Filter and limiter state is reset on the next processing call after a state change. */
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

    // Mastering DSP toggles
    void setOversampling2x(bool enabled) noexcept;
    [[nodiscard]] bool isOversampling2x() const noexcept { return oversampling2x_.load(std::memory_order_acquire); }

    void setAutoGain(bool enabled) noexcept;
    [[nodiscard]] bool isAutoGain() const noexcept { return autoGain_.load(std::memory_order_acquire); }
    [[nodiscard]] float autoGainCompensationDb() const noexcept { return autoGainCompDb_.load(std::memory_order_acquire); }

    void setTruePeakLimiter(bool enabled) noexcept;
    [[nodiscard]] bool isTruePeakLimiter() const noexcept { return limiter_.isEnabled(); }
    [[nodiscard]] float limiterGainReductionDb() const noexcept { return limiter_.gainReductionDb(); }

    // Parametric / AutoEq profile (up to kMaxParametricBands bands, cascaded with 10-band graphic EQ)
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
     * Computes composite frequency response (in dB) at `frequencyHz` for UI curve overlay.
     * Reflects Graphic EQ, active AutoEq PEQ bands, Preamp, Auto-Gain, and 2x Oversampling.
     */
    [[nodiscard]] double compositeMagnitudeDbAt(double frequencyHz) const noexcept;

    static float clampGain(float gainDb) noexcept;
    static const std::vector<EqPreset>& builtInPresets();
    static bool findBuiltInPreset(std::string_view name, EqPreset& outPreset);

    /**
     * Clean-room parser for standard AutoEq / Oratory1990 / Equalizer APO `.txt` profiles:
     *   Preamp: -6.2 dB
     *   Filter 1: ON LSC Fc 105 Hz Gain 5.5 dB Q 0.71
     *   Filter 2: ON PK  Fc 210 Hz Gain -2.4 dB Q 1.40
     */
    static bool parseAutoEqText(std::string_view text, std::string_view fallbackName, AutoEqProfile& outProfile);
    static std::string serializeAutoEqText(const AutoEqProfile& profile);

private:
    void recomputeAutoGain() noexcept;
    void syncFiltersIfDirty() noexcept;

    std::atomic<double> sampleRateHz_{44100.0};
    // Low bit stores enabled; upper bits count state transitions atomically.
    std::atomic<uint64_t> enabledState_{0};
    std::atomic<float> preampDb_{0.0f};
    std::atomic<bool> oversampling2x_{false};
    std::atomic<bool> autoGain_{false};
    std::atomic<float> autoGainCompDb_{0.0f};
    std::array<std::atomic<float>, kEqBandCount> targetGains_{};
    std::atomic<uint64_t> version_{1};

    // Three snapshots let the control writer avoid both the published and audio-read slots.
    struct PeqSnapshot {
        std::array<ParametricBand, kMaxParametricBands> bands{};
        size_t count = 0;
        float preampDb = 0.0f;
    };
    [[nodiscard]] PeqSnapshot snapshotForAudio() noexcept;
    [[nodiscard]] PeqSnapshot snapshotForControl() const;
    [[nodiscard]] int writablePeqSlotLocked() const;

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
    double targetLinearGain_ = 1.0;
    double smoothedLinearGain_ = 1.0;
    double gainSmoothAlpha_ = 0.01;
    std::array<BiquadFilter, kEqBandCount> leftFilters_{};
    std::array<BiquadFilter, kEqBandCount> rightFilters_{};
    std::array<BiquadFilter, kMaxParametricBands> peqLeftFilters_{};
    std::array<BiquadFilter, kMaxParametricBands> peqRightFilters_{};
    size_t appliedPeqCount_ = 0;
    bool appliedPeqEnabled_ = false;
    EllipticOversampler2x oversampler_{};
    TruePeakLimiter limiter_{};
};

} // namespace audio_dsp
