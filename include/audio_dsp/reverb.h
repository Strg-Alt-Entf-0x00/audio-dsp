#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/delay_line.h>
#include <audio_dsp/export.h>

#include <array>
#include <cstddef>

namespace audio_dsp {

struct ReverbConfig {
    double sampleRateHz = 48000.0;
    double rt60LowSeconds = 2.0;    ///< Low-frequency decay time (-60 dB) in [0.1, 20.0] s
    double rt60HighSeconds = 1.0;   ///< High-frequency decay time (-60 dB) in [0.05, 20.0] s
    double dampingCrossoverHz = 4000.0; ///< Transition frequency between low/high RT60
    double roomSize = 1.0;          ///< Scales FDN & early reflection delay lengths [0.4, 2.5]
    double preDelayMs = 15.0;       ///< Pre-delay before early/late onset [0.0, 200.0] ms
    double diffusion = 0.7;         ///< Input allpass diffusion density [0.0, 0.9]
    double modulationDepth = 0.35;  ///< Subtle tail modulation depth [0.0, 1.0] (eliminates metallic modes)
    double earlyLevel = 0.4;        ///< Parametric early reflections mix [0.0, 1.0]
    double lateLevel = 0.8;         ///< 16-channel Hadamard FDN late tail mix [0.0, 1.0]
    double wetMix = 0.3;            ///< Overall dry/wet balance [0.0, 1.0]
    double stereoWidth = 1.0;       ///< Output stereo decorrelation width [0.0, 1.0]
};

/**
 * Hard-Real-Time 16-Channel Hadamard Feedback Delay Network (FDN) Algorithmic Reverb
 * with Input Allpass Diffusion, Parametric Early Reflections, and Calibrated Frequency-Dependent RT60.
 *
 * Strictly zero heap allocations during processStereo() after prepare()/configure().
 */
class AUDIO_DSP_API Reverb {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kFdnOrder = 16;

    Reverb() = default;

    bool configure(const ReverbConfig& config);
    void setParams(const ReverbConfig& config) noexcept;
    [[nodiscard]] const ReverbConfig& config() const noexcept { return config_; }
    void reset() noexcept;

    void processStereo(float* left, float* right, size_t frameCount) noexcept;
    void processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept;

private:
    struct AllpassDiffuser {
        AlignedBuffer<double> buf{};
        size_t mask = 0;
        size_t delaySamples = 64;
        size_t writePos = 0;

        bool prepare(size_t maxSamples);
        void reset() noexcept { buf.clear(); writePos = 0; }
        inline double process(double x, double g) noexcept {
            const double delayed = buf[(writePos - delaySamples) & mask];
            const double v = x - g * delayed;
            const double y = delayed + g * v;
            writePos = (writePos + 1) & mask;
            buf[writePos] = (std::abs(v) < 1e-28) ? 0.0 : v;
            return y;
        }
    };

    void updateDecayFilters() noexcept;

    ReverbConfig config_{};
    bool prepared_ = false;

    FractionalDelayLine preDelayL_{};
    FractionalDelayLine preDelayR_{};
    std::array<AllpassDiffuser, 4> diffL_{};
    std::array<AllpassDiffuser, 4> diffR_{};

    // 16-channel Hadamard FDN delay lines + exact per-line RT60 absorption shelves
    std::array<FractionalDelayLine, kFdnOrder> fdnLines_{};
    std::array<double, kFdnOrder> baseDelaySamples_{};
    std::array<double, kFdnOrder> gainDc_{};
    std::array<double, kFdnOrder> gainHf_{};
    std::array<double, kFdnOrder> dampLpState_{};
    double dampAlpha_ = 0.5;
    double lfoPhase_ = 0.0;
    double lfoInc_ = 0.0;

    // Early reflection delay line (8 stereo-panned taps)
    FractionalDelayLine erLineL_{};
    FractionalDelayLine erLineR_{};
};

} // namespace audio_dsp
