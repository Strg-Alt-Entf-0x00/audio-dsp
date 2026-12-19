#include <audio_dsp/spatial_3d.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace audio_dsp {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kInvSqrt2 = 0.70710678118654752440;

double factorial(int n) noexcept {
    double r = 1.0;
    for (int i = 2; i <= n; ++i) r *= static_cast<double>(i);
    return r;
}

/** Associated Legendre polynomial P_l^m(x) for m >= 0, WITHOUT Condon-Shortley (-1)^m phase (AmbiX). */
double associatedLegendre(int l, int m, double x) noexcept {
    double pmm = 1.0;
    if (m > 0) {
        const double somx2 = std::sqrt(std::max(0.0, (1.0 - x) * (1.0 + x)));
        double fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            pmm *= fact * somx2;
            fact += 2.0;
        }
    }
    if (l == m) return pmm;
    double pmmp1 = x * (2 * m + 1) * pmm;
    if (l == m + 1) return pmmp1;
    double pll = 0.0;
    for (int ll = m + 2; ll <= l; ++ll) {
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + m - 1) * pmm) / static_cast<double>(ll - m);
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

double sn3dNorm(int l, int absM) noexcept {
    const double delta = (absM == 0) ? 1.0 : 0.0;
    return std::sqrt((2.0 - delta) * factorial(l - absM) / factorial(l + absM));
}

// ============================================================================
// Ivanic-Ruedenberg (1996/1998) exact real spherical harmonic rotation recursion
// Indexed in ACN ordering for each degree l: index = l + m (m in [-l, +l])
// ============================================================================

inline double getR(const std::array<std::array<double, 121>, 6>& R, int l, int m, int n) noexcept {
    const int dim = 2 * l + 1;
    return R[static_cast<size_t>(l)][static_cast<size_t>((m + l) * dim + (n + l))];
}

inline void setR(std::array<std::array<double, 121>, 6>& R, int l, int m, int n, double val) noexcept {
    const int dim = 2 * l + 1;
    R[static_cast<size_t>(l)][static_cast<size_t>((m + l) * dim + (n + l))] = val;
}

double irP(const std::array<std::array<double, 121>, 6>& R, int i, int l, int a, int b) noexcept {
    if (b == l) {
        return getR(R, 1, i, 1) * getR(R, l - 1, a, l - 1) -
               getR(R, 1, i, -1) * getR(R, l - 1, a, -l + 1);
    }
    if (b == -l) {
        return getR(R, 1, i, 1) * getR(R, l - 1, a, -l + 1) +
               getR(R, 1, i, -1) * getR(R, l - 1, a, l - 1);
    }
    return getR(R, 1, i, 0) * getR(R, l - 1, a, b);
}

double irU(const std::array<std::array<double, 121>, 6>& R, int l, int m, int n) noexcept {
    return irP(R, 0, l, m, n);
}

double irV(const std::array<std::array<double, 121>, 6>& R, int l, int m, int n) noexcept {
    if (m == 0) {
        return irP(R, 1, l, 1, n) + irP(R, -1, l, -1, n);
    }
    if (m > 0) {
        const double d = (m == 1) ? 1.0 : 0.0;
        const double p1 = irP(R, 1, l, m - 1, n);
        const double p2 = (m == 1) ? 0.0 : irP(R, -1, l, -m + 1, n);
        return p1 * std::sqrt(1.0 + d) - p2 * (1.0 - d);
    }
    // m < 0
    const double d = (m == -1) ? 1.0 : 0.0;
    const double p1 = (m == -1) ? 0.0 : irP(R, 1, l, m + 1, n);
    const double p2 = irP(R, -1, l, -m - 1, n);
    return p1 * (1.0 - d) + p2 * std::sqrt(1.0 + d);
}

double irW(const std::array<std::array<double, 121>, 6>& R, int l, int m, int n) noexcept {
    if (m > 0) {
        return irP(R, 1, l, m + 1, n) + irP(R, -1, l, -m - 1, n);
    }
    if (m < 0) {
        return irP(R, 1, l, m - 1, n) - irP(R, -1, l, -m + 1, n);
    }
    return 0.0;
}

bool invert3x3(const Vec3& c0, const Vec3& c1, const Vec3& c2, std::array<double, 9>& inv) noexcept {
    const double det = c0.x * (c1.y * c2.z - c2.y * c1.z)
                     - c1.x * (c0.y * c2.z - c2.y * c0.z)
                     + c2.x * (c0.y * c1.z - c1.y * c0.z);
    if (std::abs(det) < 1e-6) return false;
    const double id = 1.0 / det;
    // Row 0
    inv[0] =  (c1.y * c2.z - c2.y * c1.z) * id;
    inv[1] = -(c1.x * c2.z - c2.x * c1.z) * id;
    inv[2] =  (c1.x * c2.y - c2.x * c1.y) * id;
    // Row 1
    inv[3] = -(c0.y * c2.z - c2.y * c0.z) * id;
    inv[4] =  (c0.x * c2.z - c2.x * c0.z) * id;
    inv[5] = -(c0.x * c2.y - c2.x * c0.y) * id;
    // Row 2
    inv[6] =  (c0.y * c1.z - c1.y * c0.z) * id;
    inv[7] = -(c0.x * c1.z - c1.x * c0.z) * id;
    inv[8] =  (c0.x * c1.y - c1.x * c0.y) * id;
    return true;
}

bool solveLinearSystem(std::vector<double>& A, std::vector<double>& B, size_t n, size_t rhsCols) noexcept {
    // Gauss-Jordan elimination with partial pivoting (n <= 36)
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double maxVal = std::abs(A[col * n + col]);
        for (size_t r = col + 1; r < n; ++r) {
            const double v = std::abs(A[r * n + col]);
            if (v > maxVal) {
                maxVal = v;
                pivot = r;
            }
        }
        if (maxVal < 1e-12) return false;
        if (pivot != col) {
            for (size_t c = 0; c < n; ++c) std::swap(A[col * n + c], A[pivot * n + c]);
            for (size_t c = 0; c < rhsCols; ++c) std::swap(B[col * rhsCols + c], B[pivot * rhsCols + c]);
        }
        const double invDiag = 1.0 / A[col * n + col];
        for (size_t c = col; c < n; ++c) A[col * n + c] *= invDiag;
        for (size_t c = 0; c < rhsCols; ++c) B[col * rhsCols + c] *= invDiag;

        for (size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const double factor = A[r * n + col];
            if (std::abs(factor) < 1e-18) continue;
            for (size_t c = col; c < n; ++c) A[r * n + c] -= factor * A[col * n + c];
            for (size_t c = 0; c < rhsCols; ++c) B[r * rhsCols + c] -= factor * B[col * rhsCols + c];
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Quat & Coordinate Conversions
// ============================================================================

Quat Quat::fromAxisAngle(const Vec3& axis, double angleRad) noexcept {
    const Vec3 a = axis.normalized();
    const double half = 0.5 * angleRad;
    const double s = std::sin(half);
    return {std::cos(half), a.x * s, a.y * s, a.z * s};
}

Quat Quat::fromYawPitchRoll(double yawRad, double pitchRad, double rollRad) noexcept {
    // Yaw about +Y (+left), Pitch about +X (+up), Roll about -Z (+CW looking forward)
    const Quat qYaw   = fromAxisAngle({0.0, 1.0, 0.0}, yawRad);
    const Quat qPitch = fromAxisAngle({1.0, 0.0, 0.0}, pitchRad);
    const Quat qRoll  = fromAxisAngle({0.0, 0.0, -1.0}, rollRad);
    return (qYaw * qPitch * qRoll).normalized();
}

Quat Quat::normalized() const noexcept {
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n <= 1e-12 || !std::isfinite(n)) return identity();
    return {w / n, x / n, y / n, z / n};
}

Quat Quat::operator*(const Quat& o) const noexcept {
    return {
        w * o.w - x * o.x - y * o.y - z * o.z,
        w * o.x + x * o.w + y * o.z - z * o.y,
        w * o.y - x * o.z + y * o.w + z * o.x,
        w * o.z + x * o.y - y * o.x + z * o.w
    };
}

Vec3 Quat::rotate(const Vec3& v) const noexcept {
    // v' = q * (0, v) * q^-1
    const Vec3 qv{x, y, z};
    const Vec3 t = qv.cross(v) * 2.0;
    return v + t * w + qv.cross(t);
}

SphericalCoord cartesianToSpherical(const Vec3& worldDir) noexcept {
    SphericalCoord sc{};
    sc.distanceM = worldDir.length();
    if (sc.distanceM <= 1e-12) {
        return sc;
    }
    const double invD = 1.0 / sc.distanceM;
    const double x = worldDir.x * invD;
    const double y = worldDir.y * invD;
    const double z = worldDir.z * invD;
    // AmbiX front = -z, left = -x, up = +y
    sc.elevationRad = std::asin(std::clamp(y, -1.0, 1.0));
    sc.azimuthRad = std::atan2(-x, -z);
    return sc;
}

Vec3 sphericalToCartesian(double azimuthRad, double elevationRad, double radius) noexcept {
    const double cosEl = std::cos(elevationRad);
    const double front = cosEl * std::cos(azimuthRad);
    const double left  = cosEl * std::sin(azimuthRad);
    const double up    = std::sin(elevationRad);
    // World: +X=Right (-left), +Y=Up (+up), -Z=Forward (-front)
    return {-left * radius, up * radius, -front * radius};
}

// ============================================================================
// SpatialSourceProcessor
// ============================================================================

bool SpatialSourceProcessor::prepare(double sampleRateHz, double maxDopplerDelayMs) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    sampleRateHz_ = sampleRateHz;
    const double ms = std::clamp(std::isfinite(maxDopplerDelayMs) ? maxDopplerDelayMs : 200.0, 5.0, 2000.0);
    const size_t maxSamples = static_cast<size_t>(std::ceil(sampleRateHz_ * ms * 0.001)) + 8;
    if (!dopplerDelay_.prepare(maxSamples, DelayInterpolation::Lagrange3)) {
        return false;
    }
    gainSmoother_.configure(sampleRateHz_, 0.010);
    delaySmoother_.configure(sampleRateHz_, 0.015);
    reset();
    return true;
}

void SpatialSourceProcessor::reset() noexcept {
    dopplerDelay_.reset();
    gainSmoother_.reset(1.0);
    delaySmoother_.reset(0.0);
    airLpState_ = 0.0;
}

SphericalCoord SpatialSourceProcessor::computeRelativeDirection(
    const SpatialSourceState& source,
    const ListenerState& listener) const noexcept {
    const Vec3 worldDelta = source.position - listener.position;
    const Vec3 localDelta = listener.orientation.normalized().conjugate().rotate(worldDelta);
    return cartesianToSpherical(localDelta);
}

double SpatialSourceProcessor::computeAttenuationGain(
    const SpatialSourceState& source,
    const ListenerState& listener) const noexcept {
    const Vec3 delta = source.position - listener.position;
    const double dist = delta.length();
    const double refD = std::max(0.01, std::isfinite(source.refDistanceM) ? source.refDistanceM : 1.0);
    const double maxD = std::max(refD + 0.01, std::isfinite(source.maxDistanceM) ? source.maxDistanceM : 100.0);
    const double roll = std::clamp(std::isfinite(source.rolloffFactor) ? source.rolloffFactor : 1.0, 0.0, 10.0);

    double distGain = 1.0;
    const double clampedD = std::clamp(dist, refD, maxD);
    switch (source.distanceModel) {
        case DistanceModel::None:
            distGain = 1.0;
            break;
        case DistanceModel::Inverse:
            distGain = refD / (refD + roll * (clampedD - refD));
            break;
        case DistanceModel::Linear:
            distGain = 1.0 - roll * (clampedD - refD) / std::max(1e-6, maxD - refD);
            break;
        case DistanceModel::Exponential:
            distGain = std::pow(clampedD / refD, -roll);
            break;
    }
    distGain = std::clamp(distGain, 0.0, 2.0);

    // Directivity attenuation based on angle between source forward and vector toward listener
    const double pat = std::clamp(source.directivity.pattern, 0.0, 1.0);
    double dirGain = 1.0;
    if (pat > 1e-6 && dist > 1e-6) {
        const Vec3 toListener = (listener.position - source.position).normalized();
        const Vec3 srcFwd = source.forward.normalized();
        const double cosTheta = std::clamp(srcFwd.dot(toListener), -1.0, 1.0);
        const double sharp = std::clamp(source.directivity.sharpness, 1.0, 8.0);
        const double base = std::abs((1.0 - pat) + pat * cosTheta);
        dirGain = std::pow(std::clamp(base, 0.0, 1.0), sharp);
    }

    return distGain * dirGain;
}

void SpatialSourceProcessor::processMono(
    float* samples,
    size_t frameCount,
    const SpatialSourceState& source,
    const ListenerState& listener) noexcept {
    if (!samples || frameCount == 0) return;
    ScopedNoDenormals noDenormals;

    const double targetGain = computeAttenuationGain(source, listener);
    gainSmoother_.setTarget(targetGain);

    const double dist = (source.position - listener.position).length();
    const double c = std::clamp(source.speedOfSoundMps, 100.0, 1500.0);
    const double targetDelaySamp = source.enableDoppler
        ? std::clamp((dist / c) * sampleRateHz_, 0.0, static_cast<double>(dopplerDelay_.maxDelaySamples()))
        : 0.0;
    delaySmoother_.setTarget(targetDelaySamp);

    // Physical air absorption approximation (~0.02 dB/m HF attenuation modeled via distance-dependent 1-pole LP)
    double airAlpha = 1.0;
    if (source.enableAirAbsorption && dist > 1.0) {
        const double cutoffHz = std::clamp(22000.0 * std::exp(-0.025 * (dist - 1.0)), 800.0, sampleRateHz_ * 0.45);
        airAlpha = 1.0 - std::exp((-kTwoPi * cutoffHz) / sampleRateHz_);
    }

    for (size_t i = 0; i < frameCount; ++i) {
        double x = std::clamp(static_cast<double>(math::sanitizeSample(samples[i])), -1e6, 1e6);
        if (source.enableDoppler && dopplerDelay_.maxDelaySamples() > 0) {
            const double d = delaySmoother_.next();
            x = static_cast<double>(dopplerDelay_.processSample(static_cast<float>(x), d));
        }
        if (source.enableAirAbsorption) {
            airLpState_ += airAlpha * (x - airLpState_);
            x = airLpState_;
        }
        const double g = gainSmoother_.next();
        samples[i] = static_cast<float>(std::clamp(x * g, -1e6, 1e6));
    }
}

// ============================================================================
// Ambisonics (FOA / HOA Orders 1..5, ACN, SN3D / N3D)
// ============================================================================

void Ambisonics::evaluateBasis(
    size_t order,
    double azimuthRad,
    double elevationRad,
    AmbisonicNorm norm,
    float* outWeights) noexcept {
    if (!outWeights) return;
    const size_t N = std::min(order, kMaxOrder);
    const double sinEl = std::clamp(std::sin(elevationRad), -1.0, 1.0);

    for (int l = 0; l <= static_cast<int>(N); ++l) {
        const double n3dFactor = (norm == AmbisonicNorm::N3D)
            ? std::sqrt(static_cast<double>(2 * l + 1))
            : 1.0;
        for (int m = -l; m <= l; ++m) {
            const int absM = std::abs(m);
            const double plm = associatedLegendre(l, absM, sinEl);
            const double normFactor = sn3dNorm(l, absM) * n3dFactor;
            double trig = 1.0;
            if (m > 0) trig = std::cos(static_cast<double>(m) * azimuthRad);
            else if (m < 0) trig = std::sin(static_cast<double>(absM) * azimuthRad);

            const size_t acn = static_cast<size_t>(l * l + l + m);
            outWeights[acn] = static_cast<float>(normFactor * plm * trig);
        }
    }
}

void Ambisonics::convertNormalization(
    const PlanarAudioView<float>& buffer,
    size_t order,
    AmbisonicNorm fromNorm,
    AmbisonicNorm toNorm) noexcept {
    if (!buffer.valid() || fromNorm == toNorm) return;
    const size_t N = std::min(order, kMaxOrder);
    const size_t needed = channelCount(N);
    if (buffer.channelCount < needed) return;

    for (size_t l = 1; l <= N; ++l) {
        const float factor = (toNorm == AmbisonicNorm::N3D)
            ? static_cast<float>(std::sqrt(static_cast<double>(2 * l + 1)))
            : static_cast<float>(1.0 / std::sqrt(static_cast<double>(2 * l + 1)));
        const size_t start = l * l;
        const size_t end = (l + 1) * (l + 1);
        for (size_t ch = start; ch < end; ++ch) {
            float* ptr = buffer.channels[ch];
            if (!ptr) continue;
            for (size_t i = 0; i < buffer.frameCount; ++i) {
                ptr[i] *= factor;
            }
        }
    }
}

void Ambisonics::encodeMonoAdd(
    const float* monoIn,
    const PlanarAudioView<float>& ambiOut,
    size_t order,
    double azimuthRad,
    double elevationRad,
    float gain,
    AmbisonicNorm norm) noexcept {
    if (!monoIn || !ambiOut.valid()) return;
    const size_t N = std::min(order, kMaxOrder);
    const size_t chCount = channelCount(N);
    if (ambiOut.channelCount < chCount) return;

    std::array<float, kMaxChannels> weights{};
    evaluateBasis(N, azimuthRad, elevationRad, norm, weights.data());

    const float g = std::isfinite(gain) ? gain : 0.0f;
    for (size_t ch = 0; ch < chCount; ++ch) {
        float* dst = ambiOut.channels[ch];
        if (!dst) continue;
        const float w = weights[ch] * g;
        for (size_t i = 0; i < ambiOut.frameCount; ++i) {
            dst[i] += monoIn[i] * w;
        }
    }
}

double Ambisonics::maxReWeight(size_t order, size_t degree) noexcept {
    if (order == 0 || degree == 0) return 1.0;
    if (degree > order) return 0.0;
    // Zotter & Frank closed-form approximation (exact to <0.5% for all orders 1..5)
    const double rE = std::cos((137.9 * kDegToRad) / (static_cast<double>(order) + 1.51));
    return associatedLegendre(static_cast<int>(degree), 0, rE);
}

// ============================================================================
// AmbisonicRotator
// ============================================================================

bool AmbisonicRotator::configure(size_t order, AmbisonicNorm norm) {
    if (order == 0 || order > Ambisonics::kMaxOrder) return false;
    order_ = order;
    norm_ = norm;
    setRotation(Quat::identity());
    return true;
}

void AmbisonicRotator::setYawPitchRoll(double yawRad, double pitchRad, double rollRad) noexcept {
    setRotation(Quat::fromYawPitchRoll(yawRad, pitchRad, rollRad));
}

void AmbisonicRotator::setRotation(const Quat& rotation) noexcept {
    const Quat q = rotation.normalized();

    // Degree 0 is scalar invariant [1]
    for (auto& m : matrices_) m.fill(0.0);
    matrices_[0][0] = 1.0;

    // Build 3x3 world rotation matrix for Ambisonic basis vectors:
    // Ambisonic frame: x_a = -z_w (Front), y_a = -x_w (Left), z_a = +y_w (Up).
    // Rotating a sound-field direction d_w -> q * d_w transforms Ambisonic vector (y_a, z_a, x_a).
    const Vec3 basisWorld[3] = {
        {-1.0,  0.0,  0.0}, // m = -1: y_a (Left)
        { 0.0,  1.0,  0.0}, // m =  0: z_a (Up)
        { 0.0,  0.0, -1.0}  // m = +1: x_a (Front)
    };
    auto worldToAmbAcn1 = [](const Vec3& w) -> std::array<double, 3> {
        // ACN order for l=1: [y_a, z_a, x_a] = [-w.x, +w.y, -w.z]
        return {-w.x, w.y, -w.z};
    };

    for (int col = 0; col < 3; ++col) {
        const Vec3 rotated = q.rotate(basisWorld[col]);
        const auto amb = worldToAmbAcn1(rotated);
        for (int row = 0; row < 3; ++row) {
            setR(matrices_, 1, row - 1, col - 1, amb[static_cast<size_t>(row)]);
        }
    }

    // Ivanic-Ruedenberg recursive construction for orders l = 2 .. order_
    // Note: Ivanic-Ruedenberg acts directly on orthonormal N3D AND SN3D within each degree l
    // because N3D/SN3D differ only by the m-independent factor sqrt(2l+1)!
    for (int l = 2; l <= static_cast<int>(order_); ++l) {
        for (int m = -l; m <= l; ++m) {
            for (int n = -l; n <= l; ++n) {
                const double d = (m == 0) ? 1.0 : 0.0;
                const double denom = (std::abs(n) == l)
                    ? static_cast<double>(2 * l * (2 * l - 1))
                    : static_cast<double>((l + n) * (l - n));

                const double u = std::sqrt(static_cast<double>((l + m) * (l - m)) / denom);
                const double v = 0.5 * std::sqrt(
                    (1.0 + d) * static_cast<double>(l + std::abs(m) - 1) *
                    static_cast<double>(l + std::abs(m)) / denom) * (1.0 - 2.0 * d);
                const double w = -0.5 * std::sqrt(
                    static_cast<double>(l - std::abs(m) - 1) *
                    static_cast<double>(l - std::abs(m)) / denom) * (1.0 - d);

                double val = 0.0;
                if (std::abs(u) > 1e-15) val += u * irU(matrices_, l, m, n);
                if (std::abs(v) > 1e-15) val += v * irV(matrices_, l, m, n);
                if (std::abs(w) > 1e-15) val += w * irW(matrices_, l, m, n);
                setR(matrices_, l, m, n, val);
            }
        }
    }
}

void AmbisonicRotator::processPlanar(const PlanarAudioView<float>& ambiBuffer) noexcept {
    if (!ambiBuffer.valid()) return;
    const size_t chNeeded = Ambisonics::channelCount(order_);
    if (ambiBuffer.channelCount < chNeeded) return;
    ScopedNoDenormals noDenormals;

    // Sanitize degree-0 omnidirectional channel
    if (float* ch0 = ambiBuffer.channels[0]) {
        for (size_t f = 0; f < ambiBuffer.frameCount; ++f) {
            const double x = std::clamp(static_cast<double>(math::sanitizeSample(ch0[f])), -1e6, 1e6);
            ch0[f] = static_cast<float>(x);
        }
    }

    std::array<double, 11> inDeg{};
    for (size_t l = 1; l <= order_; ++l) {
        const size_t dim = 2 * l + 1;
        const size_t baseCh = l * l;
        const auto& mat = matrices_[l];

        for (size_t f = 0; f < ambiBuffer.frameCount; ++f) {
            for (size_t c = 0; c < dim; ++c) {
                float* chPtr = ambiBuffer.channels[baseCh + c];
                inDeg[c] = chPtr
                    ? std::clamp(static_cast<double>(math::sanitizeSample(chPtr[f])), -1e6, 1e6)
                    : 0.0;
            }
            for (size_t r = 0; r < dim; ++r) {
                float* chPtr = ambiBuffer.channels[baseCh + r];
                if (!chPtr) continue;
                double sum = 0.0;
                const size_t rowOff = r * dim;
                for (size_t c = 0; c < dim; ++c) {
                    sum += mat[rowOff + c] * inDeg[c];
                }
                chPtr[f] = std::isfinite(sum) ? static_cast<float>(std::clamp(sum, -1e6, 1e6)) : 0.0f;
            }
        }
    }
}

// ============================================================================
// SpeakerLayout & SpeakerPanner (VBAP 2D/3D, DBAP, Ambisonic Decoder)
// ============================================================================

std::vector<SpeakerPosition> SpeakerLayout::standard(ChannelLayout layout) {
    switch (layout) {
        case ChannelLayout::Mono:
            return {{0.0, 0.0, 2.0, false}};
        case ChannelLayout::Stereo:
            return {{30.0, 0.0, 2.0, false}, {-30.0, 0.0, 2.0, false}};
        case ChannelLayout::Quad:
            return {
                { 45.0, 0.0, 2.0, false}, {-45.0, 0.0, 2.0, false},
                {135.0, 0.0, 2.0, false}, {-135.0, 0.0, 2.0, false}
            };
        case ChannelLayout::Surround51:
            return {
                { 30.0, 0.0, 2.0, false}, // L
                {-30.0, 0.0, 2.0, false}, // R
                {  0.0, 0.0, 2.0, false}, // C
                {  0.0, 0.0, 2.0, true},  // LFE
                {110.0, 0.0, 2.0, false}, // Ls
                {-110.0, 0.0, 2.0, false} // Rs
            };
        case ChannelLayout::Surround71:
            return {
                { 30.0, 0.0, 2.0, false},  // L
                {-30.0, 0.0, 2.0, false},  // R
                {  0.0, 0.0, 2.0, false},  // C
                {  0.0, 0.0, 2.0, true},   // LFE
                { 90.0, 0.0, 2.0, false},  // Ls
                {-90.0, 0.0, 2.0, false},  // Rs
                {135.0, 0.0, 2.0, false},  // Lrs
                {-135.0, 0.0, 2.0, false}  // Rrs
            };
        case ChannelLayout::Atmos512:
            return {
                { 30.0,  0.0, 2.0, false}, // L
                {-30.0,  0.0, 2.0, false}, // R
                {  0.0,  0.0, 2.0, false}, // C
                {  0.0,  0.0, 2.0, true},  // LFE
                {110.0,  0.0, 2.0, false}, // Ls
                {-110.0, 0.0, 2.0, false}, // Rs
                { 35.0, 45.0, 2.0, false}, // Ltf
                {-35.0, 45.0, 2.0, false}  // Rtf
            };
        case ChannelLayout::Atmos714:
            return {
                { 30.0,  0.0, 2.0, false}, // L
                {-30.0,  0.0, 2.0, false}, // R
                {  0.0,  0.0, 2.0, false}, // C
                {  0.0,  0.0, 2.0, true},  // LFE
                { 90.0,  0.0, 2.0, false}, // Ls
                {-90.0,  0.0, 2.0, false}, // Rs
                {135.0,  0.0, 2.0, false}, // Lrs
                {-135.0, 0.0, 2.0, false}, // Rrs
                { 35.0, 45.0, 2.0, false}, // Ltf
                {-35.0, 45.0, 2.0, false}, // Rtf
                {135.0, 45.0, 2.0, false}, // Ltr
                {-135.0, 45.0, 2.0, false} // Rtr
            };
        default:
            return {};
    }
}

bool SpeakerPanner::configure(ChannelLayout layout, PanningAlgorithm algo) {
    const auto spk = SpeakerLayout::standard(layout);
    return configureCustom(spk, algo);
}

bool SpeakerPanner::configureCustom(const std::vector<SpeakerPosition>& speakers, PanningAlgorithm algo) {
    if (speakers.empty() || speakers.size() > kMaxSpeakers) return false;
    speakers_ = speakers;
    algo_ = algo;
    speakerDirs_.resize(speakers_.size());
    activeIndices_.clear();
    is3D_ = false;

    for (size_t i = 0; i < speakers_.size(); ++i) {
        speakerDirs_[i] = sphericalToCartesian(
            speakers_[i].azimuthDeg * kDegToRad,
            speakers_[i].elevationDeg * kDegToRad,
            1.0);
        if (!speakers_[i].isLfe) {
            activeIndices_.push_back(i);
            if (std::abs(speakers_[i].elevationDeg) > 5.0) {
                is3D_ = true;
            }
        }
    }
    if (activeIndices_.empty()) return false;

    buildVbapTopology();
    decodeOrder_ = 0;
    decodeAmbiCh_ = 0;
    decodeMatrix_.clear();
    return true;
}

void SpeakerPanner::setDbapParams(double rolloffDb, double spatialBlur) noexcept {
    dbapRolloffDb_ = std::clamp(std::isfinite(rolloffDb) ? rolloffDb : 6.0, 1.0, 24.0);
    dbapBlur_ = std::clamp(std::isfinite(spatialBlur) ? spatialBlur : 0.1, 0.01, 2.0);
}

void SpeakerPanner::buildVbapTopology() {
    pairs_.clear();
    triplets_.clear();

    // Build 2D sorted-azimuth adjacent pairs for all horizontal speakers (and fallback for 3D)
    std::vector<std::pair<double, size_t>> azList;
    for (size_t idx : activeIndices_) {
        if (!is3D_ || std::abs(speakers_[idx].elevationDeg) <= 15.0) {
            double az = speakers_[idx].azimuthDeg * kDegToRad;
            while (az > kPi) az -= kTwoPi;
            while (az <= -kPi) az += kTwoPi;
            azList.emplace_back(az, idx);
        }
    }
    if (azList.size() < 2) {
        azList.clear();
        for (size_t idx : activeIndices_) {
            azList.emplace_back(speakers_[idx].azimuthDeg * kDegToRad, idx);
        }
    }
    std::sort(azList.begin(), azList.end());

    for (size_t k = 0; k < azList.size(); ++k) {
        const auto [azA, iA] = azList[k];
        const auto [azB, iB] = azList[(k + 1) % azList.size()];
        double span = azB - azA;
        if (span < 0.0) span += kTwoPi;
        // Skip degenerate >= 175 deg gaps unless only 2 speakers exist (e.g. Stereo)
        if (azList.size() > 2 && span > 175.0 * kDegToRad) continue;

        const double ax = std::cos(azA), ay = std::sin(azA);
        const double bx = std::cos(azB), by = std::sin(azB);
        const double det = ax * by - bx * ay;
        if (std::abs(det) < 1e-5) continue;

        Pair2D p{};
        p.a = iA;
        p.b = iB;
        p.azA = azA;
        p.azB = azB;
        p.invMat = {by / det, -bx / det, -ay / det, ax / det};
        pairs_.push_back(p);
    }

    // Build 3D convex-hull triplets for 3D layouts (every triplet whose plane separates the origin
    // and keeps all other speakers on the same side is a valid spherical Delaunay facet!)
    if (is3D_ && activeIndices_.size() >= 3) {
        const size_t M = activeIndices_.size();
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = i + 1; j < M; ++j) {
                for (size_t k = j + 1; k < M; ++k) {
                    const size_t ia = activeIndices_[i];
                    const size_t ib = activeIndices_[j];
                    const size_t ic = activeIndices_[k];
                    const Vec3& va = speakerDirs_[ia];
                    const Vec3& vb = speakerDirs_[ib];
                    const Vec3& vc = speakerDirs_[ic];

                    Vec3 n = (vb - va).cross(vc - va);
                    const double nLen = n.length();
                    if (nLen < 1e-5) continue;
                    n = n * (1.0 / nLen);
                    // Orient normal outward (away from origin)
                    if (n.dot(va) < 0.0) n = n * -1.0;

                    // Convex-hull test: no other speaker lies strictly outside this plane
                    const double planeD = n.dot(va);
                    bool isHullFacet = true;
                    for (size_t t = 0; t < M; ++t) {
                        if (t == i || t == j || t == k) continue;
                        if (n.dot(speakerDirs_[activeIndices_[t]]) > planeD + 1e-5) {
                            isHullFacet = false;
                            break;
                        }
                    }
                    if (!isHullFacet) continue;

                    Triplet tri{};
                    tri.a = ia;
                    tri.b = ib;
                    tri.c = ic;
                    if (invert3x3(va, vb, vc, tri.invMat)) {
                        triplets_.push_back(tri);
                    }
                }
            }
        }
    }
}

void SpeakerPanner::computeGains(double azimuthRad, double elevationRad, float* outGains) const noexcept {
    if (!outGains || speakers_.empty()) return;
    std::fill(outGains, outGains + speakers_.size(), 0.0f);

    if (activeIndices_.size() == 1) {
        outGains[activeIndices_[0]] = 1.0f;
        return;
    }

    const Vec3 targetDir = sphericalToCartesian(azimuthRad, elevationRad, 1.0);

    if (algo_ == PanningAlgorithm::Vbap) {
        // 1. Try 3D convex-hull triplets if 3D layout
        if (is3D_ && !triplets_.empty()) {
            double bestMinGain = -1e9;
            size_t bestTri = 0;
            std::array<double, 3> bestG{0.0, 0.0, 0.0};
            bool foundPositive = false;

            for (size_t t = 0; t < triplets_.size(); ++t) {
                const auto& m = triplets_[t].invMat;
                const double g0 = m[0] * targetDir.x + m[1] * targetDir.y + m[2] * targetDir.z;
                const double g1 = m[3] * targetDir.x + m[4] * targetDir.y + m[5] * targetDir.z;
                const double g2 = m[6] * targetDir.x + m[7] * targetDir.y + m[8] * targetDir.z;
                const double minG = std::min({g0, g1, g2});
                if (minG >= -1e-5) {
                    const double c0 = std::max(0.0, g0);
                    const double c1 = std::max(0.0, g1);
                    const double c2 = std::max(0.0, g2);
                    const double norm = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
                    if (norm > 1e-9) {
                        outGains[triplets_[t].a] = static_cast<float>(c0 / norm);
                        outGains[triplets_[t].b] = static_cast<float>(c1 / norm);
                        outGains[triplets_[t].c] = static_cast<float>(c2 / norm);
                        foundPositive = true;
                        break;
                    }
                }
                if (minG > bestMinGain) {
                    bestMinGain = minG;
                    bestTri = t;
                    bestG = {std::max(0.0, g0), std::max(0.0, g1), std::max(0.0, g2)};
                }
            }
            if (foundPositive) return;
            // Fallback for directions outside convex hull (e.g. below horizon when no floor speakers):
            // project onto nearest facet or fall through to 2D/DBAP
            const double norm = std::sqrt(bestG[0] * bestG[0] + bestG[1] * bestG[1] + bestG[2] * bestG[2]);
            if (norm > 1e-6 && bestMinGain > -0.25) {
                outGains[triplets_[bestTri].a] = static_cast<float>(bestG[0] / norm);
                outGains[triplets_[bestTri].b] = static_cast<float>(bestG[1] / norm);
                outGains[triplets_[bestTri].c] = static_cast<float>(bestG[2] / norm);
                return;
            }
        }

        // 2. 2D VBAP pairs
        if (!pairs_.empty()) {
            const double px = std::cos(azimuthRad);
            const double py = std::sin(azimuthRad);
            for (const auto& p : pairs_) {
                const double g0 = p.invMat[0] * px + p.invMat[1] * py;
                const double g1 = p.invMat[2] * px + p.invMat[3] * py;
                if (g0 >= -1e-5 && g1 >= -1e-5) {
                    const double c0 = std::max(0.0, g0);
                    const double c1 = std::max(0.0, g1);
                    const double norm = std::sqrt(c0 * c0 + c1 * c1);
                    if (norm > 1e-9) {
                        outGains[p.a] = static_cast<float>(c0 / norm);
                        outGains[p.b] = static_cast<float>(c1 / norm);
                        return;
                    }
                }
            }
        }
    }

    // DBAP (or fallback when source is outside open speaker arc, e.g. behind Stereo pair)
    // g_i = k / (d_i^a), where a = rolloffDb / (20 * log10(2)) and sum(g_i^2) = 1
    const double aExp = dbapRolloffDb_ / (20.0 * std::log10(2.0));
    const double blurSq = dbapBlur_ * dbapBlur_;
    double invSumSq = 0.0;
    std::array<double, kMaxSpeakers> weights{};

    for (size_t idx : activeIndices_) {
        const Vec3 diff = targetDir - speakerDirs_[idx];
        const double d = std::sqrt(diff.lengthSq() + blurSq);
        const double w = 1.0 / std::pow(d, aExp);
        weights[idx] = w;
        invSumSq += w * w;
    }

    const double k = (invSumSq > 1e-18) ? (1.0 / std::sqrt(invSumSq)) : 0.0;
    for (size_t idx : activeIndices_) {
        outGains[idx] = static_cast<float>(weights[idx] * k);
    }
}

void SpeakerPanner::panMonoAdd(
    const float* monoIn,
    const PlanarAudioView<float>& speakerOut,
    double azimuthRad,
    double elevationRad,
    float gain) const noexcept {
    if (!monoIn || !speakerOut.valid() || speakerOut.channelCount < speakers_.size()) return;

    std::array<float, kMaxSpeakers> gains{};
    computeGains(azimuthRad, elevationRad, gains.data());

    const float masterGain = std::isfinite(gain) ? gain : 0.0f;
    for (size_t s = 0; s < speakers_.size(); ++s) {
        const float g = gains[s] * masterGain;
        if (std::abs(g) < 1e-7f || !speakerOut.channels[s]) continue;
        float* dst = speakerOut.channels[s];
        for (size_t i = 0; i < speakerOut.frameCount; ++i) {
            dst[i] += monoIn[i] * g;
        }
    }
}

bool SpeakerPanner::configureAmbisonicDecoder(size_t order, AmbisonicNorm norm, bool useMaxRe) {
    if (order == 0 || order > Ambisonics::kMaxOrder || activeIndices_.empty()) return false;
    const size_t K = Ambisonics::channelCount(order);
    const size_t M = activeIndices_.size();

    // Build speaker spherical harmonic matrix C (size K x M): column m = Y(speaker_m)
    std::vector<double> C(K * M, 0.0);
    std::array<float, Ambisonics::kMaxChannels> basis{};
    for (size_t m = 0; m < M; ++m) {
        const auto& spk = speakers_[activeIndices_[m]];
        Ambisonics::evaluateBasis(order, spk.azimuthDeg * kDegToRad, spk.elevationDeg * kDegToRad, norm, basis.data());
        for (size_t k = 0; k < K; ++k) {
            C[k * M + m] = static_cast<double>(basis[k]);
        }
    }

    // Tikhonov-regularized pseudo-inverse: D_active = C^T * (C * C^T + lambda * I)^(-1)
    std::vector<double> cct(K * K, 0.0);
    constexpr double kLambda = 1e-3;
    for (size_t r = 0; r < K; ++r) {
        for (size_t c = 0; c < K; ++c) {
            double s = 0.0;
            for (size_t m = 0; m < M; ++m) {
                s += C[r * M + m] * C[c * M + m];
            }
            cct[r * K + c] = s + ((r == c) ? kLambda : 0.0);
        }
    }

    // Solve (C * C^T + lambda * I) * X = C  => X = (C*C^T + lambda*I)^(-1) * C (size K x M)
    // Then D_active = X^T (size M x K)
    std::vector<double> rhs = C;
    if (!solveLinearSystem(cct, rhs, K, M)) {
        return false;
    }

    decodeOrder_ = order;
    decodeAmbiCh_ = K;
    decodeMatrix_.assign(speakers_.size() * K, 0.0f);

    // Apply optional Max-rE per-degree weighting and normalize for unity omnidirectional energy
    std::array<double, Ambisonics::kMaxChannels> degWeights{};
    for (size_t l = 0; l <= order; ++l) {
        const double w = useMaxRe ? Ambisonics::maxReWeight(order, l) : 1.0;
        for (size_t ch = l * l; ch < (l + 1) * (l + 1); ++ch) {
            degWeights[ch] = w;
        }
    }

    for (size_t m = 0; m < M; ++m) {
        const size_t spkIdx = activeIndices_[m];
        for (size_t k = 0; k < K; ++k) {
            decodeMatrix_[spkIdx * K + k] = static_cast<float>(rhs[k * M + m] * degWeights[k]);
        }
    }
    return true;
}

void SpeakerPanner::decodeAmbisonics(
    const PlanarAudioView<const float>& ambiIn,
    const PlanarAudioView<float>& speakerOut) const noexcept {
    if (!ambiIn.valid() || !speakerOut.valid() || decodeAmbiCh_ == 0) return;
    if (ambiIn.channelCount < decodeAmbiCh_ || speakerOut.channelCount < speakers_.size()) return;
    ScopedNoDenormals noDenormals;

    const size_t frames = std::min(ambiIn.frameCount, speakerOut.frameCount);
    const size_t K = decodeAmbiCh_;

    for (size_t s = 0; s < speakers_.size(); ++s) {
        float* dst = speakerOut.channels[s];
        if (!dst) continue;
        std::memset(dst, 0, frames * sizeof(float));
        const float* row = decodeMatrix_.data() + s * K;
        for (size_t k = 0; k < K; ++k) {
            const float coeff = row[k];
            if (std::abs(coeff) < 1e-7f || !ambiIn.channels[k]) continue;
            const float* src = ambiIn.channels[k];
            for (size_t i = 0; i < frames; ++i) {
                const float x = std::clamp(math::sanitizeSample(src[i]), -1e6f, 1e6f);
                dst[i] += x * coeff;
            }
        }
        for (size_t i = 0; i < frames; ++i) {
            dst[i] = std::isfinite(dst[i]) ? std::clamp(dst[i], -1e6f, 1e6f) : 0.0f;
        }
    }
}

// ============================================================================
// SurroundTools::downmix & BassManager
// ============================================================================

bool SurroundTools::downmix(
    const PlanarAudioView<const float>& input,
    ChannelLayout inLayout,
    const PlanarAudioView<float>& output,
    ChannelLayout outLayout) noexcept {
    if (!input.valid() || !output.valid()) return false;
    const size_t inCh = channelCountForLayout(inLayout);
    const size_t outCh = channelCountForLayout(outLayout);
    if (inCh == 0 || outCh == 0 || input.channelCount < inCh || output.channelCount < outCh) {
        return false;
    }

    const size_t frames = std::min(input.frameCount, output.frameCount);
    for (size_t c = 0; c < outCh; ++c) {
        if (output.channels[c]) {
            std::memset(output.channels[c], 0, frames * sizeof(float));
        }
    }

    if (inLayout == outLayout) {
        for (size_t c = 0; c < outCh; ++c) {
            if (input.channels[c] && output.channels[c]) {
                std::memcpy(output.channels[c], input.channels[c], frames * sizeof(float));
            }
        }
        return true;
    }

    // Any layout -> Mono (energy-normalized sum of non-LFE channels)
    if (outLayout == ChannelLayout::Mono) {
        const auto spk = SpeakerLayout::standard(inLayout);
        size_t active = 0;
        for (const auto& s : spk) if (!s.isLfe) ++active;
        const float scale = (active > 0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(active))) : 1.0f;
        float* dst = output.channels[0];
        if (!dst) return false;
        for (size_t c = 0; c < inCh; ++c) {
            if (c < spk.size() && spk[c].isLfe) continue;
            const float* src = input.channels[c];
            if (!src) continue;
            for (size_t i = 0; i < frames; ++i) dst[i] += src[i] * scale;
        }
        return true;
    }

    // Standard ITU-R BS.775 / BS.2051 -> Stereo downmix
    if (outLayout == ChannelLayout::Stereo) {
        float* outL = output.channels[0];
        float* outR = output.channels[1];
        if (!outL || !outR) return false;

        if (inLayout == ChannelLayout::Mono) {
            const float* c = input.channels[0];
            for (size_t i = 0; i < frames; ++i) {
                const float v = c[i] * static_cast<float>(kInvSqrt2);
                outL[i] = v;
                outR[i] = v;
            }
            return true;
        }

        // Standard multi-channel layouts: L=0, R=1, C=2, LFE=3, Ls=4, Rs=5, [Lrs=6, Rrs=7], [Ltf=8, Rtf=9, Ltr=10, Rtr=11]
        constexpr float kC = 0.70710678f;  // -3 dB center
        constexpr float kS = 0.70710678f;  // -3 dB surround
        constexpr float kH = 0.5f;         // -6 dB height

        for (size_t i = 0; i < frames; ++i) {
            float l = input.channels[0] ? input.channels[0][i] : 0.0f;
            float r = input.channels[1] ? input.channels[1][i] : 0.0f;
            if (inLayout == ChannelLayout::Quad) {
                l += (input.channels[2] ? input.channels[2][i] : 0.0f) * kS;
                r += (input.channels[3] ? input.channels[3][i] : 0.0f) * kS;
            } else if (inCh >= 6) {
                const float c = (input.channels[2] ? input.channels[2][i] : 0.0f) * kC;
                l += c + (input.channels[4] ? input.channels[4][i] : 0.0f) * kS;
                r += c + (input.channels[5] ? input.channels[5][i] : 0.0f) * kS;
                if (inLayout == ChannelLayout::Surround71 || inLayout == ChannelLayout::Atmos714) {
                    l += (input.channels[6] ? input.channels[6][i] : 0.0f) * kS;
                    r += (input.channels[7] ? input.channels[7][i] : 0.0f) * kS;
                } else if (inLayout == ChannelLayout::Atmos512) {
                    l += (input.channels[6] ? input.channels[6][i] : 0.0f) * kH;
                    r += (input.channels[7] ? input.channels[7][i] : 0.0f) * kH;
                }
                if (inLayout == ChannelLayout::Atmos714) {
                    l += ((input.channels[8] ? input.channels[8][i] : 0.0f) +
                          (input.channels[10] ? input.channels[10][i] : 0.0f)) * kH;
                    r += ((input.channels[9] ? input.channels[9][i] : 0.0f) +
                          (input.channels[11] ? input.channels[11][i] : 0.0f)) * kH;
                }
            }
            outL[i] = l;
            outR[i] = r;
        }
        return true;
    }

    // 7.1 or 7.1.4 -> 5.1 downmix
    if (outLayout == ChannelLayout::Surround51 &&
        (inLayout == ChannelLayout::Surround71 || inLayout == ChannelLayout::Atmos512 || inLayout == ChannelLayout::Atmos714)) {
        constexpr float kFold = 0.70710678f;
        for (size_t i = 0; i < frames; ++i) {
            output.channels[0][i] = input.channels[0][i];
            output.channels[1][i] = input.channels[1][i];
            output.channels[2][i] = input.channels[2][i];
            output.channels[3][i] = input.channels[3][i];
            float ls = input.channels[4][i];
            float rs = input.channels[5][i];
            if (inLayout == ChannelLayout::Surround71 || inLayout == ChannelLayout::Atmos714) {
                ls += input.channels[6][i] * kFold;
                rs += input.channels[7][i] * kFold;
            }
            if (inLayout == ChannelLayout::Atmos512) {
                output.channels[0][i] += input.channels[6][i] * kFold;
                output.channels[1][i] += input.channels[7][i] * kFold;
            } else if (inLayout == ChannelLayout::Atmos714) {
                output.channels[0][i] += input.channels[8][i] * kFold;
                output.channels[1][i] += input.channels[9][i] * kFold;
                ls += input.channels[10][i] * kFold;
                rs += input.channels[11][i] * kFold;
            }
            output.channels[4][i] = ls;
            output.channels[5][i] = rs;
        }
        return true;
    }

    return false;
}

bool BassManager::configure(double sampleRateHz, ChannelLayout layout, double lfeCrossoverHz) {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) {
        return false;
    }
    const auto spk = SpeakerLayout::standard(layout);
    if (spk.empty()) return false;

    size_t lfe = spk.size();
    for (size_t i = 0; i < spk.size(); ++i) {
        if (spk[i].isLfe) {
            lfe = i;
            break;
        }
    }
    if (lfe >= spk.size()) return false;

    sampleRateHz_ = sampleRateHz;
    layout_ = layout;
    lfeChannel_ = lfe;
    const double fc = std::clamp(std::isfinite(lfeCrossoverHz) ? lfeCrossoverHz : 80.0, 30.0, 250.0);

    crossovers_.resize(spk.size());
    for (auto& xo : crossovers_) {
        xo.configure(LinkwitzRileyOrder::LR4, sampleRateHz_, fc);
    }
    reset();
    return true;
}

void BassManager::reset() noexcept {
    for (auto& xo : crossovers_) xo.reset();
}

void BassManager::processPlanar(const PlanarAudioView<float>& audio) noexcept {
    if (!audio.valid() || crossovers_.empty() || audio.channelCount < crossovers_.size()) return;
    if (lfeChannel_ >= audio.channelCount || !audio.channels[lfeChannel_]) return;
    ScopedNoDenormals noDenormals;

    const size_t chCount = crossovers_.size();
    const double sumScale = 1.0 / std::sqrt(static_cast<double>(std::max<size_t>(1, chCount - 1)));
    float* lfeDst = audio.channels[lfeChannel_];

    for (size_t f = 0; f < audio.frameCount; ++f) {
        double lfeSum = std::clamp(static_cast<double>(math::sanitizeSample(lfeDst[f])), -1e6, 1e6);
        for (size_t ch = 0; ch < chCount; ++ch) {
            if (ch == lfeChannel_ || !audio.channels[ch]) continue;
            const double x = std::clamp(static_cast<double>(math::sanitizeSample(audio.channels[ch][f])), -1e6, 1e6);
            double lo = 0.0, hi = 0.0;
            crossovers_[ch].splitSample(x, lo, hi);
            audio.channels[ch][f] = static_cast<float>(hi);
            lfeSum += lo * sumScale;
        }
        lfeDst[f] = static_cast<float>(std::clamp(lfeSum, -1e6, 1e6));
    }
}

} // namespace audio_dsp
