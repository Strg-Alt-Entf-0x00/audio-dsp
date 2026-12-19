#include <audio_dsp/binaural.h>
#include <audio_dsp/biquad_filter.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>

namespace audio_dsp {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kSpeedOfSound = 343.0;

/**
 * Woodworth & Schlosberg spherical-head acoustic arrival delay relative to head center.
 * `cosTheta` is dot(sourceDir, earOutwardDir) in [-1, +1].
 * Returns non-negative delay in seconds (0 for ipsilateral ear, up to ~0.66 ms for contralateral ear).
 */
double earPropagationDelaySec(double cosTheta, double headRadiusM) noexcept {
    // theta = angle between source direction and ear normal in [0, pi]
    const double theta = std::acos(std::clamp(cosTheta, -1.0, 1.0));
    const double aOverC = headRadiusM / kSpeedOfSound;
    // Reference 0 at theta = 0 (directly facing ear):
    // Illuminated hemisphere [0, pi/2]: path = a * (1 - cos(theta))
    // Shadow hemisphere [pi/2, pi]:     path = a * (1 + (theta - pi/2))
    if (theta <= 0.5 * kPi) {
        return aOverC * (1.0 - std::cos(theta));
    }
    return aOverC * (1.0 + (theta - 0.5 * kPi));
}

size_t estimateOnsetDelaySamples(const std::vector<float>& hrir) noexcept {
    if (hrir.empty()) return 0;
    float maxAbs = 0.0f;
    for (float v : hrir) {
        if (std::isfinite(v)) maxAbs = std::max(maxAbs, std::abs(v));
    }
    if (maxAbs < 1e-9f) return 0;
    const float thresh = maxAbs * 0.15f;
    for (size_t i = 0; i < hrir.size(); ++i) {
        if (std::isfinite(hrir[i]) && std::abs(hrir[i]) >= thresh) {
            return (i > 1) ? (i - 1) : 0;
        }
    }
    return 0;
}

/**
 * Synthesizes one minimum-phase-like time-aligned analytical ear HRIR using:
 * 1) Brown & Duda (1998) spherical-head diffraction 1st-order shelf filter,
 * 2) Elevation-dependent pinna notch (6.5 kHz .. 10.5 kHz) for vertical localization cues,
 * 3) Front-back torso/pinna presence shelf (+1.5 dB front vs -2.5 dB back).
 */
void synthesizeEarHrir(
    double sampleRateHz,
    size_t hrirLen,
    double cosEarAngle,
    double elevationRad,
    double cosFront,
    double headRadiusM,
    std::vector<float>& outIr) {
    outIr.assign(hrirLen, 0.0f);
    if (hrirLen == 0) return;

    // 1. Brown-Duda spherical head shadow filter:
    // alpha(theta) = 1 + alpha_min/2 + (1 - alpha_min/2) * cos(theta), theta in [0, pi]
    // H_head(s) = (alpha * s + w0) / (s + w0), w0 = 2 * c / a (~7840 rad/s)
    const double alphaMin = 0.15; // ~-16.5 dB contralateral HF shadow
    const double alpha = (1.0 + 0.5 * alphaMin) + (1.0 - 0.5 * alphaMin) * std::clamp(cosEarAngle, -1.0, 1.0);
    const double w0 = 2.0 * kSpeedOfSound / std::max(0.05, headRadiusM);
    const double T = 1.0 / sampleRateHz;
    // Bilinear discretization of (alpha*s + w0) / (s + w0)
    const double cBil = 2.0 / T;
    const double b0 = (alpha * cBil + w0) / (cBil + w0);
    const double b1 = (-alpha * cBil + w0) / (cBil + w0);
    const double a1 = (w0 - cBil) / (cBil + w0);

    // 2. Pinna elevation notch (~6.5 kHz at -45 deg up to ~10.5 kHz at +60 deg)
    const double elNorm = std::clamp((elevationRad / (0.5 * kPi) + 1.0) * 0.5, 0.0, 1.0);
    const double notchHz = std::clamp(6200.0 + 4400.0 * elNorm, 2000.0, sampleRateHz * 0.44);
    BiquadFilter pinnaNotch;
    pinnaNotch.configure(BiquadType::Peaking, sampleRateHz, notchHz, 3.0, -5.0, true);

    // 3. Front-back pinna presence cue around 3.5 kHz
    const double fbGainDb = 1.5 * std::clamp(cosFront, -1.0, 1.0) - 0.5;
    BiquadFilter fbShelf;
    fbShelf.configure(BiquadType::HighShelf, sampleRateHz, std::min(3500.0, sampleRateHz * 0.35), 0.7, fbGainDb, true);

    double x1 = 0.0;
    double y1 = 0.0;
    for (size_t i = 0; i < hrirLen; ++i) {
        const double imp = (i == 0) ? 1.0 : 0.0;
        const double headY = b0 * imp + b1 * x1 - a1 * y1;
        x1 = imp;
        y1 = headY;

        double s = pinnaNotch.processSampleDouble(headY);
        s = fbShelf.processSampleDouble(s);
        // Smooth tail taper over final 16 samples so truncation produces zero ringing
        if (hrirLen > 16 && i >= hrirLen - 16) {
            const double t = static_cast<double>(i - (hrirLen - 16)) / 16.0;
            s *= 0.5 * (1.0 + std::cos(kPi * t));
        }
        outIr[i] = static_cast<float>(s);
    }
}

} // namespace

bool HrtfDataset::valid() const noexcept {
    if (!std::isfinite(sampleRateHz) || sampleRateHz < 8000.0 || sampleRateHz > 384000.0) return false;
    if (hrirLength < 16 || hrirLength > 4096 || entries.empty()) return false;
    for (const auto& e : entries) {
        if (e.leftHrir.size() != hrirLength || e.rightHrir.size() != hrirLength) return false;
    }
    return true;
}

HrtfDataset HrtfDataset::createAnalyticalSphericalHead(
    double sampleRateHz,
    size_t hrirLength,
    double headRadiusM) {
    HrtfDataset ds{};
    ds.sampleRateHz = std::clamp(std::isfinite(sampleRateHz) ? sampleRateHz : 48000.0, 8000.0, 384000.0);
    ds.hrirLength = std::clamp<size_t>(hrirLength, 32, 1024);
    ds.hasExplicitDelays = true;
    const double rHead = std::clamp(std::isfinite(headRadiusM) ? headRadiusM : 0.0875, 0.06, 0.12);

    // Left ear points along -X (world left); Right ear points along +X (world right); Front = -Z
    const Vec3 leftEarDir{-1.0, 0.0, 0.0};
    const Vec3 rightEarDir{1.0, 0.0, 0.0};
    const Vec3 frontDir{0.0, 0.0, -1.0};

    auto addPoint = [&](double azDeg, double elDeg) {
        HrtfEntry e{};
        e.azimuthRad = azDeg * kDegToRad;
        e.elevationRad = elDeg * kDegToRad;
        const Vec3 dir = sphericalToCartesian(e.azimuthRad, e.elevationRad, 1.0);
        const double cosL = dir.dot(leftEarDir);
        const double cosR = dir.dot(rightEarDir);
        const double cosF = dir.dot(frontDir);

        e.leftDelaySec = earPropagationDelaySec(cosL, rHead);
        e.rightDelaySec = earPropagationDelaySec(cosR, rHead);
        synthesizeEarHrir(ds.sampleRateHz, ds.hrirLength, cosL, e.elevationRad, cosF, rHead, e.leftHrir);
        synthesizeEarHrir(ds.sampleRateHz, ds.hrirLength, cosR, e.elevationRad, cosF, rHead, e.rightHrir);
        ds.entries.push_back(std::move(e));
    };

    // Dense spherical sampling grid: horizon (15 deg), +/-30 deg (30 deg), +/-60 deg (60 deg), poles
    for (int az = -180; az < 180; az += 15) addPoint(static_cast<double>(az), 0.0);
    for (int az = -180; az < 180; az += 30) {
        addPoint(static_cast<double>(az), 30.0);
        addPoint(static_cast<double>(az), -30.0);
    }
    for (int az = -180; az < 180; az += 60) {
        addPoint(static_cast<double>(az), 60.0);
        addPoint(static_cast<double>(az), -60.0);
    }
    addPoint(0.0, 90.0);
    addPoint(0.0, -90.0);

    return ds;
}

// ============================================================================
// BinauralRenderer
// ============================================================================

bool BinauralRenderer::configure(const HrtfDataset& dataset) {
    if (!dataset.valid()) return false;

    sampleRateHz_ = dataset.sampleRateHz;
    hrirLen_ = dataset.hrirLength;
    entries_.clear();
    entries_.reserve(dataset.entries.size());

    double maxDelaySamp = 32.0;
    for (const auto& src : dataset.entries) {
        AlignedEntry ae{};
        ae.dir = sphericalToCartesian(src.azimuthRad, src.elevationRad, 1.0);
        ae.leftAligned.resize(hrirLen_);
        ae.rightAligned.resize(hrirLen_);

        size_t shiftL = 0;
        size_t shiftR = 0;
        if (dataset.hasExplicitDelays) {
            ae.leftDelaySamples = std::max(0.0, src.leftDelaySec * sampleRateHz_);
            ae.rightDelaySamples = std::max(0.0, src.rightDelaySec * sampleRateHz_);
        } else {
            shiftL = estimateOnsetDelaySamples(src.leftHrir);
            shiftR = estimateOnsetDelaySamples(src.rightHrir);
            ae.leftDelaySamples = static_cast<double>(shiftL);
            ae.rightDelaySamples = static_cast<double>(shiftR);
        }

        maxDelaySamp = std::max({maxDelaySamp, ae.leftDelaySamples + 4.0, ae.rightDelaySamples + 4.0});

        for (size_t i = 0; i < hrirLen_; ++i) {
            const float lVal = (i + shiftL < hrirLen_) ? src.leftHrir[i + shiftL] : 0.0f;
            const float rVal = (i + shiftR < hrirLen_) ? src.rightHrir[i + shiftR] : 0.0f;
            ae.leftAligned[i] = std::isfinite(lVal) ? std::clamp(lVal, -1e3f, 1e3f) : 0.0f;
            ae.rightAligned[i] = std::isfinite(rVal) ? std::clamp(rVal, -1e3f, 1e3f) : 0.0f;
        }
        entries_.push_back(std::move(ae));
    }

    curIrRevL_.resize(hrirLen_);
    curIrRevR_.resize(hrirLen_);
    nextIrRevL_.resize(hrirLen_);
    nextIrRevR_.resize(hrirLen_);
    firHist_.resize(hrirLen_ * 2);

    const size_t maxItd = static_cast<size_t>(std::ceil(maxDelaySamp)) + 16;
    if (!itdDelayL_.prepare(maxItd, DelayInterpolation::Lagrange3) ||
        !itdDelayR_.prepare(maxItd, DelayInterpolation::Lagrange3)) {
        return false;
    }

    delaySmootherL_.configure(sampleRateHz_, 0.008);
    delaySmootherR_.configure(sampleRateHz_, 0.008);

    reset();
    updateInterpolatedHrir(0.0, 0.0);
    std::memcpy(curIrRevL_.data(), nextIrRevL_.data(), hrirLen_ * sizeof(float));
    std::memcpy(curIrRevR_.data(), nextIrRevR_.data(), hrirLen_ * sizeof(float));
    delaySmootherL_.reset(targetDelayL_);
    delaySmootherR_.reset(targetDelayR_);
    hasPendingIrCrossfade_ = false;
    return true;
}

bool BinauralRenderer::configureDefault(double sampleRateHz, size_t hrirLength) {
    return configure(HrtfDataset::createAnalyticalSphericalHead(sampleRateHz, hrirLength));
}

void BinauralRenderer::reset() noexcept {
    firHist_.clear();
    firWritePos_ = 0;
    itdDelayL_.reset();
    itdDelayR_.reset();
    delaySmootherL_.reset(targetDelayL_);
    delaySmootherR_.reset(targetDelayR_);
    hasPendingIrCrossfade_ = false;
}

void BinauralRenderer::updateInterpolatedHrir(double azimuthRad, double elevationRad) noexcept {
    if (entries_.empty() || hrirLen_ == 0) return;
    const Vec3 target = sphericalToCartesian(azimuthRad, elevationRad, 1.0);

    // Find 3 nearest spherical neighbors by angular distance acos(dot)
    constexpr size_t kNeighbors = 3;
    std::array<size_t, kNeighbors> bestIdx{0, 0, 0};
    std::array<double, kNeighbors> bestAngle{1e9, 1e9, 1e9};

    for (size_t i = 0; i < entries_.size(); ++i) {
        const double d = std::clamp(target.dot(entries_[i].dir), -1.0, 1.0);
        const double ang = std::acos(d);
        for (size_t k = 0; k < kNeighbors; ++k) {
            if (ang < bestAngle[k]) {
                for (size_t shift = kNeighbors - 1; shift > k; --shift) {
                    bestAngle[shift] = bestAngle[shift - 1];
                    bestIdx[shift] = bestIdx[shift - 1];
                }
                bestAngle[k] = ang;
                bestIdx[k] = i;
                break;
            }
        }
    }

    const size_t used = std::min(kNeighbors, entries_.size());
    std::array<double, kNeighbors> w{};
    double wSum = 0.0;
    if (bestAngle[0] < 1e-5) {
        w[0] = 1.0;
        wSum = 1.0;
    } else {
        for (size_t k = 0; k < used; ++k) {
            w[k] = 1.0 / std::max(1e-6, bestAngle[k] * bestAngle[k]);
            wSum += w[k];
        }
    }
    for (size_t k = 0; k < used; ++k) w[k] /= std::max(1e-12, wSum);

    // Interpolate time-aligned HRIRs (reversed for contiguous SIMD dot product) & separate ITD delays
    double dL = 0.0;
    double dR = 0.0;
    for (size_t k = 0; k < used; ++k) {
        dL += w[k] * entries_[bestIdx[k]].leftDelaySamples;
        dR += w[k] * entries_[bestIdx[k]].rightDelaySamples;
    }

    for (size_t i = 0; i < hrirLen_; ++i) {
        double l = 0.0;
        double r = 0.0;
        for (size_t k = 0; k < used; ++k) {
            l += w[k] * static_cast<double>(entries_[bestIdx[k]].leftAligned[i]);
            r += w[k] * static_cast<double>(entries_[bestIdx[k]].rightAligned[i]);
        }
        nextIrRevL_[hrirLen_ - 1 - i] = static_cast<float>(l);
        nextIrRevR_[hrirLen_ - 1 - i] = static_cast<float>(r);
    }

    targetDelayL_ = dL;
    targetDelayR_ = dR;
    delaySmootherL_.setTarget(targetDelayL_);
    delaySmootherR_.setTarget(targetDelayR_);
    hasPendingIrCrossfade_ = true;
}

void BinauralRenderer::setSourceDirection(double azimuthRad, double elevationRad) noexcept {
    if (!std::isfinite(azimuthRad) || !std::isfinite(elevationRad)) return;
    updateInterpolatedHrir(azimuthRad, elevationRad);
}

void BinauralRenderer::setWorldPose(const Vec3& sourcePos, const ListenerState& listener) noexcept {
    const Vec3 delta = sourcePos - listener.position;
    const Vec3 local = listener.orientation.normalized().conjugate().rotate(delta);
    const SphericalCoord sc = cartesianToSpherical(local);
    setSourceDirection(sc.azimuthRad, sc.elevationRad);
}

void BinauralRenderer::processMonoToStereo(
    const float* monoIn,
    float* leftOut,
    float* rightOut,
    size_t frameCount) noexcept {
    if (!monoIn || !leftOut || !rightOut || frameCount == 0 || hrirLen_ == 0) return;
    ScopedNoDenormals noDenormals;

    const float* curL = curIrRevL_.data();
    const float* curR = curIrRevR_.data();
    const float* nxtL = nextIrRevL_.data();
    const float* nxtR = nextIrRevR_.data();

    const bool doXfade = hasPendingIrCrossfade_;
    const size_t xfadeFrames = doXfade ? std::min<size_t>(frameCount, 128) : 0;
    const double invXfade = (xfadeFrames > 0) ? (1.0 / static_cast<double>(xfadeFrames)) : 0.0;

    for (size_t i = 0; i < frameCount; ++i) {
        const float x = std::isfinite(monoIn[i]) ? std::clamp(monoIn[i], -1e6f, 1e6f) : 0.0f;

        const size_t w = firWritePos_;
        firHist_[w] = x;
        firHist_[w + hrirLen_] = x;
        const float* histWindow = firHist_.data() + w + 1;
        firWritePos_ = (w + 1 == hrirLen_) ? 0 : (w + 1);

        float lFir = 0.0f;
        float rFir = 0.0f;
        if (doXfade && i < xfadeFrames) {
            const float alpha = static_cast<float>(static_cast<double>(i + 1) * invXfade);
            const float beta = 1.0f - alpha;
            lFir = beta * simd::dotProduct(histWindow, curL, hrirLen_) +
                   alpha * simd::dotProduct(histWindow, nxtL, hrirLen_);
            rFir = beta * simd::dotProduct(histWindow, curR, hrirLen_) +
                   alpha * simd::dotProduct(histWindow, nxtR, hrirLen_);
        } else {
            const float* useL = doXfade ? nxtL : curL;
            const float* useR = doXfade ? nxtR : curR;
            lFir = simd::dotProduct(histWindow, useL, hrirLen_);
            rFir = simd::dotProduct(histWindow, useR, hrirLen_);
        }

        const double dL = delaySmootherL_.next();
        const double dR = delaySmootherR_.next();
        leftOut[i]  = itdDelayL_.processSample(lFir, dL);
        rightOut[i] = itdDelayR_.processSample(rFir, dR);
    }

    if (doXfade) {
        std::memcpy(curIrRevL_.data(), nextIrRevL_.data(), hrirLen_ * sizeof(float));
        std::memcpy(curIrRevR_.data(), nextIrRevR_.data(), hrirLen_ * sizeof(float));
        hasPendingIrCrossfade_ = false;
    }
}

} // namespace audio_dsp
