#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/delay_line.h>
#include <audio_dsp/export.h>
#include <audio_dsp/spatial_3d.h>

#include <cstddef>
#include <vector>

namespace audio_dsp {

/**
 * Single directional Head-Related Impulse Response (HRIR) entry.
 * External SOFA/AES69 file adapters populate HrtfDataset with measured HRIRs
 * without introducing HDF5/netCDF dependencies into the DSP core.
 */
struct HrtfEntry {
    double azimuthRad = 0.0;    ///< 0 = front, +pi/2 = left, -pi/2 = right
    double elevationRad = 0.0;  ///< 0 = horizon, +pi/2 = up, -pi/2 = down
    std::vector<float> leftHrir;
    std::vector<float> rightHrir;
    double leftDelaySec = 0.0;  ///< Optional pre-extracted left ear onset delay (seconds)
    double rightDelaySec = 0.0; ///< Optional pre-extracted right ear onset delay (seconds)
};

struct AUDIO_DSP_API HrtfDataset {
    double sampleRateHz = 48000.0;
    size_t hrirLength = 128;
    bool hasExplicitDelays = false;
    std::vector<HrtfEntry> entries;

    [[nodiscard]] bool valid() const noexcept;

    /**
     * Generates a clean-room analytical spherical-head + pinna-cue HRTF dataset
     * (Woodworth-Schlosberg ITD + Brown-Duda spherical diffraction ILD + elevation pinna notch)
     * so BinauralRenderer works out of the box with zero external files.
     */
    [[nodiscard]] static HrtfDataset createAnalyticalSphericalHead(
        double sampleRateHz = 48000.0,
        size_t hrirLength = 128,
        double headRadiusM = 0.0875);
};

/**
 * Hard-Real-Time Binaural / HRTF Spatial Renderer (zero heap allocations during process*()).
 *
 * Key properties:
 * - Decouples Interaural Time Delay (ITD) from time-aligned HRIRs before spherical
 *   interpolation, preventing comb-filtering artifacts during movement.
 * - Applies smooth fractional ITD slewing and click-free HRIR crossfading on direction
 *   or head-tracking quaternion updates.
 * - Accepts both measured HRIR datasets (via external SOFA adapters) and the built-in
 *   analytical spherical-head model.
 */
class AUDIO_DSP_API BinauralRenderer {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    BinauralRenderer() = default;

    /** Configures renderer with a custom or analytical HrtfDataset. */
    bool configure(const HrtfDataset& dataset);

    /** Convenience configuration using the built-in analytical spherical-head HRTF model. */
    bool configureDefault(double sampleRateHz = 48000.0, size_t hrirLength = 128);

    void reset() noexcept;

    /** Sets listener-relative source direction directly (radians). */
    void setSourceDirection(double azimuthRad, double elevationRad) noexcept;

    /** Sets world-space source and listener pose (supports external head-tracking quaternions). */
    void setWorldPose(const Vec3& sourcePos, const ListenerState& listener) noexcept;

    /** Renders a mono input stream to binaural stereo (leftOut, rightOut) with zero allocations. */
    void processMonoToStereo(
        const float* monoIn,
        float* leftOut,
        float* rightOut,
        size_t frameCount) noexcept;

    [[nodiscard]] double sampleRate() const noexcept { return sampleRateHz_; }
    [[nodiscard]] size_t hrirLength() const noexcept { return hrirLen_; }
    [[nodiscard]] double currentItdSamples() const noexcept { return targetDelayR_ - targetDelayL_; }

private:
    struct AlignedEntry {
        Vec3 dir{};
        AlignedBuffer<float> leftAligned;
        AlignedBuffer<float> rightAligned;
        double leftDelaySamples = 0.0;
        double rightDelaySamples = 0.0;
    };

    void updateInterpolatedHrir(double azimuthRad, double elevationRad) noexcept;

    double sampleRateHz_ = 48000.0;
    size_t hrirLen_ = 0;
    std::vector<AlignedEntry> entries_;

    // Active & target reversed HRIRs for SIMD dot-product FIR + block crossfade
    AlignedBuffer<float> curIrRevL_{};
    AlignedBuffer<float> curIrRevR_{};
    AlignedBuffer<float> nextIrRevL_{};
    AlignedBuffer<float> nextIrRevR_{};
    bool hasPendingIrCrossfade_ = false;

    // Double-mirrored circular history for 0-latency SIMD direct FIR
    AlignedBuffer<float> firHist_{};
    size_t firWritePos_ = 0;

    // Separate fractional ITD delay lines & smoothers
    FractionalDelayLine itdDelayL_{};
    FractionalDelayLine itdDelayR_{};
    math::ExponentialSmoother delaySmootherL_{};
    math::ExponentialSmoother delaySmootherR_{};
    double targetDelayL_ = 0.0;
    double targetDelayR_ = 0.0;
};

} // namespace audio_dsp
