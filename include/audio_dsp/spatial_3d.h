#pragma once

#include <audio_dsp/core.h>
#include <audio_dsp/crossover.h>
#include <audio_dsp/delay_line.h>
#include <audio_dsp/export.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace audio_dsp {

// ============================================================================
// 1. Spatial 3D Foundations (Strictly Documented Coordinate Convention)
// ============================================================================
// Coordinate Convention (Right-Handed, OpenGL / WebAudio / ITU-aligned):
//   +X : Right
//   +Y : Up
//   -Z : Forward (listener facing direction at identity orientation)
// Units: meters, seconds, radians.
// Spherical Convention (AmbiX / ITU):
//   azimuth   = 0      -> Forward (-Z), +pi/2 -> Left (-X), -pi/2 -> Right (+X), +/-pi -> Back (+Z)
//   elevation = 0      -> Horizon, +pi/2 -> Up (+Y), -pi/2 -> Down (-Y)
// ============================================================================

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    [[nodiscard]] Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    [[nodiscard]] Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    [[nodiscard]] Vec3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] double dot(const Vec3& o) const noexcept { return x * o.x + y * o.y + z * o.z; }
    [[nodiscard]] Vec3 cross(const Vec3& o) const noexcept {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    [[nodiscard]] double lengthSq() const noexcept { return x * x + y * y + z * z; }
    [[nodiscard]] double length() const noexcept { return std::sqrt(lengthSq()); }
    [[nodiscard]] Vec3 normalized() const noexcept {
        const double len = length();
        return (len > 1e-12) ? Vec3{x / len, y / len, z / len} : Vec3{0.0, 0.0, -1.0};
    }
};

struct AUDIO_DSP_API Quat {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    [[nodiscard]] static Quat identity() noexcept { return {1.0, 0.0, 0.0, 0.0}; }
    [[nodiscard]] static Quat fromAxisAngle(const Vec3& axis, double angleRad) noexcept;
    /** Intrinsic Yaw (about +Y, +left), Pitch (about +X, +up), Roll (about -Z, +CW). */
    [[nodiscard]] static Quat fromYawPitchRoll(double yawRad, double pitchRad, double rollRad) noexcept;

    [[nodiscard]] Quat normalized() const noexcept;
    [[nodiscard]] Quat conjugate() const noexcept { return {w, -x, -y, -z}; }
    [[nodiscard]] Quat operator*(const Quat& o) const noexcept;
    [[nodiscard]] Vec3 rotate(const Vec3& v) const noexcept;
};

struct SphericalCoord {
    double azimuthRad = 0.0;    ///< 0 = front (-Z), +pi/2 = left (-X), -pi/2 = right (+X)
    double elevationRad = 0.0;  ///< 0 = horizon, +pi/2 = up (+Y), -pi/2 = down (-Y)
    double distanceM = 1.0;
};

AUDIO_DSP_API SphericalCoord cartesianToSpherical(const Vec3& worldDir) noexcept;
AUDIO_DSP_API Vec3 sphericalToCartesian(double azimuthRad, double elevationRad, double radius = 1.0) noexcept;

struct ListenerState {
    Vec3 position{0.0, 0.0, 0.0};
    Quat orientation = Quat::identity();
    Vec3 velocity{0.0, 0.0, 0.0};
};

enum class DistanceModel : uint8_t {
    None = 0,
    Inverse,
    Linear,
    Exponential
};

struct SourceDirectivity {
    double pattern = 0.0;       ///< 0.0 = omnidirectional, 0.5 = cardioid, 1.0 = figure-8 dipole
    double sharpness = 1.0;     ///< Exponent sharpening the directivity lobe (>= 1.0)
};

struct SpatialSourceState {
    Vec3 position{0.0, 0.0, -1.0};
    Vec3 forward{0.0, 0.0, 1.0}; ///< Direction source faces (used for directivity)
    Vec3 velocity{0.0, 0.0, 0.0};
    DistanceModel distanceModel = DistanceModel::Inverse;
    double refDistanceM = 1.0;
    double maxDistanceM = 100.0;
    double rolloffFactor = 1.0;
    SourceDirectivity directivity{};
    bool enableAirAbsorption = true;
    bool enableDoppler = false;
    double speedOfSoundMps = 343.0;
};

/**
 * Hard-Real-Time 3D Source Propagation Processor (Distance Attenuation, Directivity,
 * Air Absorption HF Roll-off, and smooth Physical Doppler via FractionalDelayLine).
 */
class AUDIO_DSP_API SpatialSourceProcessor {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    SpatialSourceProcessor() = default;

    bool prepare(double sampleRateHz, double maxDopplerDelayMs = 200.0);
    void reset() noexcept;

    /** Computes listener-relative spherical direction, combined gain, and target HF cutoff. */
    [[nodiscard]] SphericalCoord computeRelativeDirection(
        const SpatialSourceState& source,
        const ListenerState& listener) const noexcept;

    [[nodiscard]] double computeAttenuationGain(
        const SpatialSourceState& source,
        const ListenerState& listener) const noexcept;

    /** Processes mono source signal in-place applying distance, directivity, air absorption, and Doppler. */
    void processMono(
        float* samples,
        size_t frameCount,
        const SpatialSourceState& source,
        const ListenerState& listener) noexcept;

private:
    double sampleRateHz_ = 48000.0;
    FractionalDelayLine dopplerDelay_{};
    math::ExponentialSmoother gainSmoother_{};
    math::ExponentialSmoother delaySmoother_{};
    double airLpState_ = 0.0;
};

// ============================================================================
// 2. Higher-Order Ambisonics (FOA & HOA Orders 1..5, ACN, SN3D / N3D)
// ============================================================================

enum class AmbisonicNorm : uint8_t {
    SN3D = 0,  ///< AmbiX standard Schmidt semi-normalized (default)
    N3D        ///< Orthonormal N3D (sqrt(2l+1) * SN3D)
};

/**
 * Real Spherical Harmonics, ACN/SN3D/N3D conversion, Encoding, Exact 3D Sound-Field Rotation
 * (Ivanic-Ruedenberg recursion), and Multi-Channel Loudspeaker Decoding (Orders 1..5).
 */
class AUDIO_DSP_API Ambisonics {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxOrder = 5;
    static constexpr size_t kMaxChannels = (kMaxOrder + 1) * (kMaxOrder + 1); // 36

    [[nodiscard]] static constexpr size_t channelCount(size_t order) noexcept {
        return (order + 1) * (order + 1);
    }

    /** Evaluates all (order+1)^2 real spherical harmonics in ACN order for (azimuth, elevation). */
    static void evaluateBasis(
        size_t order,
        double azimuthRad,
        double elevationRad,
        AmbisonicNorm norm,
        float* outWeights) noexcept;

    /** Converts ACN buffer in-place between SN3D and N3D normalization. */
    static void convertNormalization(
        const PlanarAudioView<float>& buffer,
        size_t order,
        AmbisonicNorm fromNorm,
        AmbisonicNorm toNorm) noexcept;

    /** Encodes a mono source at (azimuth, elevation) and adds it into an ACN planar buffer. */
    static void encodeMonoAdd(
        const float* monoIn,
        const PlanarAudioView<float>& ambiOut,
        size_t order,
        double azimuthRad,
        double elevationRad,
        float gain = 1.0f,
        AmbisonicNorm norm = AmbisonicNorm::SN3D) noexcept;

    /** Computes exact Max-rE weighting factor per Ambisonic degree l in [0..order]. */
    [[nodiscard]] static double maxReWeight(size_t order, size_t degree) noexcept;
};

/**
 * Hard-Real-Time 3D Ambisonic Sound-Field Rotator (Orders 1..5, exact Ivanic-Ruedenberg recursion).
 * Supports listener head-tracking rotation directly in the Ambisonic domain (zero latency!).
 */
class AUDIO_DSP_API AmbisonicRotator {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    AmbisonicRotator() = default;

    bool configure(size_t order, AmbisonicNorm norm = AmbisonicNorm::SN3D);
    /** Sets 3D rotation quaternion in world coordinates (+X Right, +Y Up, -Z Forward). */
    void setRotation(const Quat& rotation) noexcept;
    void setYawPitchRoll(double yawRad, double pitchRad, double rollRad) noexcept;

    /** Rotates ACN Ambisonic planar buffer in-place (zero allocations). */
    void processPlanar(const PlanarAudioView<float>& ambiBuffer) noexcept;

    [[nodiscard]] size_t order() const noexcept { return order_; }

private:
    size_t order_ = 1;
    AmbisonicNorm norm_ = AmbisonicNorm::SN3D;
    // Block-diagonal orthogonal matrices per degree l (size (2l+1)x(2l+1))
    std::array<std::array<double, 121>, Ambisonics::kMaxOrder + 1> matrices_{};
};

// ============================================================================
// 3. Multi-Channel Speaker Layouts, VBAP / DBAP, Ambisonic Decoder, Bass Mgmt & Downmix
// ============================================================================

struct SpeakerPosition {
    double azimuthDeg = 0.0;    ///< +left, -right, 0=front, 180=back
    double elevationDeg = 0.0;  ///< +up, -down, 0=horizon
    double distanceM = 2.0;
    bool isLfe = false;
};

enum class PanningAlgorithm : uint8_t {
    Vbap = 0,  ///< 2D/3D Vector Base Amplitude Panning (constant power, sharp localization)
    Dbap       ///< Distance-Based Amplitude Panning (arbitrary asymmetric layouts)
};

class AUDIO_DSP_API SpeakerLayout {
public:
    static std::vector<SpeakerPosition> standard(ChannelLayout layout);
};

/**
 * Hard-Real-Time Multi-Channel 2D/3D Speaker Panner (VBAP & DBAP) + Ambisonic Decoder.
 */
class AUDIO_DSP_API SpeakerPanner {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;
    static constexpr size_t kMaxSpeakers = 32;

    SpeakerPanner() = default;

    bool configure(ChannelLayout layout, PanningAlgorithm algo = PanningAlgorithm::Vbap);
    bool configureCustom(const std::vector<SpeakerPosition>& speakers, PanningAlgorithm algo = PanningAlgorithm::Vbap);

    /** Sets DBAP distance rolloff in dB per distance doubling (default 6.0 dB) and blur radius. */
    void setDbapParams(double rolloffDb = 6.0, double spatialBlur = 0.1) noexcept;

    [[nodiscard]] size_t speakerCount() const noexcept { return speakers_.size(); }
    [[nodiscard]] bool is3D() const noexcept { return is3D_; }

    /** Computes constant-power speaker gains (length = speakerCount()) for a direction. */
    void computeGains(double azimuthRad, double elevationRad, float* outGains) const noexcept;

    /** Pans mono input and accumulates into multi-channel planar speaker buffer. */
    void panMonoAdd(
        const float* monoIn,
        const PlanarAudioView<float>& speakerOut,
        double azimuthRad,
        double elevationRad,
        float gain = 1.0f) const noexcept;

    /**
     * Decodes an ACN Ambisonic planar buffer into the configured loudspeaker layout
     * using regularized mode-matching (pseudo-inverse) with optional Max-rE weighting.
     */
    bool configureAmbisonicDecoder(
        size_t order,
        AmbisonicNorm norm = AmbisonicNorm::SN3D,
        bool useMaxRe = true);

    void decodeAmbisonics(
        const PlanarAudioView<const float>& ambiIn,
        const PlanarAudioView<float>& speakerOut) const noexcept;

private:
    struct Triplet {
        size_t a = 0, b = 0, c = 0;
        std::array<double, 9> invMat{}; // Inverse of 3x3 column matrix [u_a u_b u_c]
    };

    struct Pair2D {
        size_t a = 0, b = 0;
        double azA = 0.0, azB = 0.0;
        std::array<double, 4> invMat{};
    };

    void buildVbapTopology();

    std::vector<SpeakerPosition> speakers_;
    std::vector<Vec3> speakerDirs_;
    std::vector<size_t> activeIndices_; // Non-LFE speakers
    std::vector<Triplet> triplets_;
    std::vector<Pair2D> pairs_;
    PanningAlgorithm algo_ = PanningAlgorithm::Vbap;
    bool is3D_ = false;
    double dbapRolloffDb_ = 6.0;
    double dbapBlur_ = 0.1;

    // Precomputed Ambisonic decode matrix: [speakerCount x ambiChannels]
    size_t decodeOrder_ = 0;
    size_t decodeAmbiCh_ = 0;
    std::vector<float> decodeMatrix_;
};

/**
 * Hard-Real-Time Surround Bass Management (LR4 LFE crossover) & ITU-R Standard Downmixer.
 */
class AUDIO_DSP_API SurroundTools {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    /** Standard ITU-R BS.775 / BS.2051 downmix (e.g. 7.1.4 -> 7.1 -> 5.1 -> Stereo -> Mono). */
    static bool downmix(
        const PlanarAudioView<const float>& input,
        ChannelLayout inLayout,
        const PlanarAudioView<float>& output,
        ChannelLayout outLayout) noexcept;
};

class AUDIO_DSP_API BassManager {
public:
    static constexpr RealtimeSafety kRealtimeSafety = RealtimeSafety::HardRealtime;

    BassManager() = default;

    bool configure(double sampleRateHz, ChannelLayout layout, double lfeCrossoverHz = 80.0);
    void reset() noexcept;

    /** Routes low-frequency content below crossover from main channels into the LFE channel in-place. */
    void processPlanar(const PlanarAudioView<float>& audio) noexcept;

private:
    double sampleRateHz_ = 48000.0;
    ChannelLayout layout_ = ChannelLayout::Surround51;
    size_t lfeChannel_ = 3;
    std::vector<LinkwitzRileyCrossover> crossovers_;
};

} // namespace audio_dsp
