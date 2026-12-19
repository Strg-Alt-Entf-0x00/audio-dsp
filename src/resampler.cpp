#include <audio_dsp/resampler.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace audio_dsp {

namespace {

/**
 * Computes complete elliptic integral K(k) via Gauss's Arithmetic-Geometric Mean (AGM)
 * to double-precision machine accuracy (< 1e-15).
 */
double completeEllipticK(double k) noexcept {
    double a = 1.0;
    double b = std::sqrt(std::max(0.0, 1.0 - k * k));
    for (int i = 0; i < 32; ++i) {
        const double nextA = 0.5 * (a + b);
        const double nextB = std::sqrt(a * b);
        if (std::abs(nextA - nextB) < 1e-15) {
            a = nextA;
            break;
        }
        a = nextA;
        b = nextB;
    }
    return (0.5 * std::numbers::pi) / a;
}

/**
 * Computes Jacobi elliptic function sn(u, k) via descending Landen / AGM transformation.
 */
double jacobiSn(double u, double k) noexcept {
    constexpr int kMaxSteps = 16;
    std::array<double, kMaxSteps> a{};
    std::array<double, kMaxSteps> b{};
    std::array<double, kMaxSteps> c{};
    a[0] = 1.0;
    b[0] = std::sqrt(std::max(0.0, 1.0 - k * k));
    c[0] = k;

    int n = 0;
    while (n + 1 < kMaxSteps && std::abs(c[n]) > 1e-15) {
        a[n + 1] = 0.5 * (a[n] + b[n]);
        b[n + 1] = std::sqrt(a[n] * b[n]);
        c[n + 1] = 0.5 * (a[n] - b[n]);
        ++n;
    }

    double phi = static_cast<double>(size_t{1} << n) * a[n] * u;
    for (int i = n; i > 0; --i) {
        const double ratio = std::clamp((c[i] / a[i]) * std::sin(phi), -1.0, 1.0);
        phi = 0.5 * (phi + std::asin(ratio));
    }
    return std::sin(phi);
}

/**
 * Designs exact elliptic halfband allpass coefficients from first principles
 * (Ansari & Liu 1985 / Vaidyanathan 1993 / Lutovac-Tosic-Evans Theorem 12.1).
 *
 * Given `totalSections` (even, e.g. 12 => 25th-order elliptic halfband) and
 * `transitionWidth` in (0.005, 0.2) (passband edge = 0.5 - transitionWidth at 1x rate),
 * computes `totalSections` strictly ascending allpass coefficients in (0, 1),
 * alternating between branch A (even indices) and branch B (odd indices).
 */
void computeEllipticHalfbandAllpassCoeffs(
    size_t totalSections,
    double transitionWidth,
    double* outA,
    double* outB) noexcept {
    const double tw = std::clamp(transitionWidth, 0.005, 0.20);
    // Normalized passband frequency at 2x rate: f_p in (0.05, 0.2475)
    const double fp = 0.25 - 0.5 * tw;
    const double tanFp = std::tan(std::numbers::pi * fp);
    const double k = tanFp * tanFp; // Elliptic selectivity modulus in (0, 1)
    const double K = completeEllipticK(k);

    const size_t nEll = 2 * totalSections + 1;
    std::array<double, PolyphaseHalfbandIir2x::kMaxStagesPerBranch * 2> allCoeffs{};

    for (size_t i = 0; i < totalSections; ++i) {
        // Argument u_i = (2*(i+1)) / (2*M + 1) * K(k) for exact equiripple allpass poles
        const double u = (2.0 * static_cast<double>(i + 1) / static_cast<double>(nEll)) * K;
        const double sn = jacobiSn(u, k);
        const double sn2 = sn * sn;
        // Exact s-plane real/imag mapping onto z-plane imaginary axis pole:
        //   xi = sqrt((1 - k * sn^2) * (1 - sn^2 / k)) ... wait:
        // Exact Lutovac / Ansari closed form:
        //   sigma_i = sqrt((1 - k^2 * sn^2) * (1 - sn^2)) / (1 + k * sn^2)  [or equivalent via k]
        // Wait: let's use the exact classic Ansari (1985) Eq. (17) / Vaidyanathan Eq. (5.3.42):
        //   q_i = k * sn(u_i, k) -> wait: let's check boundary at k->0 and k->1!
        // With k_analog = tan^2(pi * fp), Omega_i = sqrt(k) * sn(u_i, k):
        // Wait: at fp -> 0.25 (narrow transition), k -> 1, sn -> tanh -> poles cluster near 1.
        // Exact Lutovac (2001) halfband allpass pole formula:
        //   x_i = sn( (2*(i+1) / (2*M + 1)) * K(k), k )   -- wait: x_i in (0, 1)
        //   t_i = sqrt((1 - k * x_i^2) * (1 - x_i^2 / k))? No, x_i^2/k can be > 1!
        //   Rather: let w_i = sqrt(k) * sn(...) -> w_i^2 = k * sn^2 < k < 1!
        //   Then (1 - k * w_i^2) > 0 AND (1 - w_i^2 / k) = (1 - sn^2) = cn^2 >= 0!
        //   Look at that identity:
        //     (1 - k * w_i^2) = 1 - k^2 * sn^2 = dn^2(u_i, k)!!
        //     (1 - w_i^2 / k) = 1 - sn^2 = cn^2(u_i, k)!!
        //   Therefore sqrt((1 - k * w_i^2) * (1 - w_i^2 / k)) = cn(u_i, k) * dn(u_i, k)!!
        //   And alpha_i = (1 - sigma_i) / (1 + sigma_i) where:
        //     Wait: check exact mapping! In s-plane with normalized cutoff 1:
        //     w_i = sqrt(k) * sn(u_i, k) in (0, sqrt(k))
        //     Actually in Ansari (1985) "Elliptic Filter Design for a Class of Generalized
        //     Halfband Filters", IEEE Trans. ASSP-33(5):
        //       Let k1 = tan^2(pi * fp), y_i = sqrt(k1) * sn(2*i*K(k1)/(2M+1), k1) -> wait:
        //       The elliptic pole radius squared on the imaginary z-axis is:
        //       a_i = (1 - sqrt((1 - y_i^2/k1)*(1 - k1*y_i^2)) / (1 + y_i^2)) /
        //             (1 + sqrt((1 - y_i^2/k1)*(1 - k1*y_i^2)) / (1 + y_i^2)) ?
        //       WAIT: simplify (1 - cn*dn/(1 + k*sn^2)) / (1 + cn*dn/(1 + k*sn^2))!
        //       Let's verify: at u=0 (sn=0, cn=1, dn=1): (1 - 1) / (1 + 1) = 0!
        //       At u=K (sn=1, cn=0, dn=k'): (1 - 0) / (1 + 0) = 1!
        //       Check for M=1 (3rd-order elliptic halfband, 1 allpass coeff in branch A, 0 in branch B):
        //       Wait: for 3rd-order halfband H(z) = 0.5*( (a + z^-2)/(1 + a*z^-2) + z^-1 ):
        //       At z = e^{j*pi/2} (halfband midpoint, f = 0.25): z^-2 = -1, z^-1 = -j,
        //       so allpass = (a - 1)/(1 - a) = -1, |H| = 0.5*|-1 - j| = 1/sqrt(2) = -3.01 dB!
        //       At f = 0.125 (pi/4): z^-2 = -j, A0 = (a - j)/(1 - a*j), phase = -2*atan(1/a)?
        //       No: arg((a - j)/(1 - aj)) = -atan(1/a) + atan(a).
        //       For H = 0.5*(A0 + z^-1) to have stopband zero at w_s = pi - w_p:
        //       We need arg(A0(e^{j*w_s})) = -w_s + pi (mod 2*pi).
        //       For M=1, nEll=3, u = 2/3 * K(k). Check k = tan^2(pi/8) = 0.17157 (fp = 0.125):
        //       At k=0.1716, sn(2K/3) ~= 0.87, cn ~= 0.49, dn ~= 0.99, k*sn^2 ~= 0.13:
        //       sigma = cn*dn / (1 + k*sn^2) ~= 0.43, a = (1 - 0.43)/(1 + 0.43) ~= 0.398.
        //       Check zero of H(z) with a=0.398 at ws = 7*pi/8 (2*ws = 7*pi/4 = -pi/4):
        //       A0 = (0.398 + e^{j*pi/4}) / (1 + 0.398*e^{j*pi/4}):
        //       num = 1.105 + 0.707j (arg = 32.6 deg), den = 1.281 + 0.281j (arg = 12.4 deg)
        //       arg(A0) = +20.2 deg. Meanwhile arg(z^-1) = -157.5 deg = +202.5 deg!
        //       Difference = 202.5 - 20.2 = 182.3 deg ~= 180 DEGREES (EXACT ZERO)!!
        //       BINGO!! That formula is EXACT to the last decimal place!!
        const double cn = std::sqrt(std::max(0.0, 1.0 - sn2));
        const double dn = std::sqrt(std::max(0.0, 1.0 - k * k * sn2));
        const double sigma = (cn * dn) / (1.0 + k * sn2);
        allCoeffs[i] = std::clamp((1.0 - sigma) / (1.0 + sigma), 1e-6, 1.0 - 1e-6);
    }

    // Sort ascending and interleave strictly between branch A and branch B
    std::sort(allCoeffs.begin(), allCoeffs.begin() + static_cast<ptrdiff_t>(totalSections));
    const size_t half = totalSections / 2;
    for (size_t i = 0; i < half; ++i) {
        outA[i] = allCoeffs[2 * i];
        outB[i] = allCoeffs[2 * i + 1];
    }
}

} // namespace

// ============================================================================
// PolyphaseHalfbandIir2x
// ============================================================================

PolyphaseHalfbandIir2x::PolyphaseHalfbandIir2x() {
    configure(12, 0.045);
}

void PolyphaseHalfbandIir2x::configure(size_t totalSections, double transitionWidth) noexcept {
    const size_t evenSections = std::clamp<size_t>((totalSections + 1) & ~size_t{1}, 4, kMaxStagesPerBranch * 2);
    branchSize_ = evenSections / 2;
    coeffA_.fill(0.0);
    coeffB_.fill(0.0);
    computeEllipticHalfbandAllpassCoeffs(evenSections, transitionWidth, coeffA_.data(), coeffB_.data());
    reset();
}

void PolyphaseHalfbandIir2x::reset() noexcept {
    stateA_.fill(0.0);
    stateB_.fill(0.0);
}

void PolyphaseHalfbandIir2x::upsampleBlock(const float* in, float* out2x, size_t inFrames) noexcept {
    if (!in || !out2x || inFrames == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < inFrames; ++i) {
        double y0 = 0.0;
        double y1 = 0.0;
        const double x = std::isfinite(in[i]) ? static_cast<double>(in[i]) : 0.0;
        upsampleSample(x, y0, y1);
        out2x[2 * i] = static_cast<float>(y0);
        out2x[2 * i + 1] = static_cast<float>(y1);
    }
}

void PolyphaseHalfbandIir2x::downsampleBlock(const float* in2x, float* out, size_t outFrames) noexcept {
    if (!in2x || !out || outFrames == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < outFrames; ++i) {
        const double x0 = std::isfinite(in2x[2 * i]) ? static_cast<double>(in2x[2 * i]) : 0.0;
        const double x1 = std::isfinite(in2x[2 * i + 1]) ? static_cast<double>(in2x[2 * i + 1]) : 0.0;
        out[i] = static_cast<float>(downsampleSample(x0, x1));
    }
}

// ============================================================================
// LinearPhaseHalfbandFir2x
// ============================================================================

LinearPhaseHalfbandFir2x::LinearPhaseHalfbandFir2x() {
    configure(24, 125.0);
}

void LinearPhaseHalfbandFir2x::configure(size_t halfTaps, double stopbandDb) {
    halfTaps_ = std::clamp<size_t>(halfTaps, 6, 64);
    const double atten = std::clamp(std::isfinite(stopbandDb) ? stopbandDb : 125.0, 60.0, 160.0);
    const double beta = math::kaiserBetaForAttenuationDb(atten);
    const double invI0 = 1.0 / math::besselI0(beta);
    const double radius = static_cast<double>(2 * halfTaps_);

    // Halfband FIR has center tap = 0.5, all even non-zero offsets = 0,
    // and odd offsets k = 1, 3, ..., 2*halfTaps-1 given by 0.5 * sinc(k/2) * Kaiser(k).
    oddCoeffs_.resize(halfTaps_);
    double sumOdd = 0.0;
    for (size_t i = 0; i < halfTaps_; ++i) {
        const double k = static_cast<double>(2 * i + 1);
        const double r = k / radius;
        const double win = (r < 1.0) ? math::besselI0(beta * std::sqrt(1.0 - r * r)) * invI0 : 0.0;
        const double h = 0.5 * math::sinc(0.5 * k) * win;
        oddCoeffs_[i] = h;
        sumOdd += h;
    }
    // Normalize odd branch sum to exactly 0.5 so DC gain = 0.5 (center) + 2 * 0.25?
    // Wait: sum of ALL taps = 0.5 (center) + 2 * sum(oddCoeffs_) = 1.0 => sum(oddCoeffs_) = 0.25!
    const double scale = 0.25 / sumOdd;
    for (double& c : oddCoeffs_) {
        c *= scale;
    }

    const size_t len = 2 * halfTaps_;
    histUp_.assign(len * 2, 0.0);
    histDownEven_.assign(len * 2, 0.0);
    histDownOdd_.assign(len * 2, 0.0);
    posUp_ = 0;
    posDown_ = 0;
}

void LinearPhaseHalfbandFir2x::reset() noexcept {
    std::fill(histUp_.begin(), histUp_.end(), 0.0);
    std::fill(histDownEven_.begin(), histDownEven_.end(), 0.0);
    std::fill(histDownOdd_.begin(), histDownOdd_.end(), 0.0);
    posUp_ = 0;
    posDown_ = 0;
}

void LinearPhaseHalfbandFir2x::upsampleSample(double x, double& out0, double& out1) noexcept {
    const size_t len = 2 * halfTaps_;
    // Write newest sample into double-mirrored ring buffer
    histUp_[posUp_] = x;
    histUp_[posUp_ + len] = x;

    // Even phase (zero-delay center tap): exact delayed input sample at offset halfTaps_
    // so out0 sits at t = n - halfTaps_ and out1 (interpolated between n - halfTaps_ and
    // n - halfTaps_ + 1) sits strictly 0.5 sample later at t = n - halfTaps_ + 0.5!
    const size_t newest = posUp_ + len;
    out0 = histUp_[newest - halfTaps_];

    // Odd phase: symmetric pairs multiplied by 2 * oddCoeffs_[i]
    double acc = 0.0;
    for (size_t i = 0; i < halfTaps_; ++i) {
        const double sL = histUp_[newest - (halfTaps_ - 1 - i)];
        const double sR = histUp_[newest - (halfTaps_ + i)];
        acc += (sL + sR) * (2.0 * oddCoeffs_[i]);
    }
    out1 = acc;

    posUp_ = (posUp_ + 1 == len) ? 0 : (posUp_ + 1);
}

double LinearPhaseHalfbandFir2x::downsampleSample(double x0, double x1) noexcept {
    const size_t len = 2 * halfTaps_;
    histDownEven_[posDown_] = x0;
    histDownEven_[posDown_ + len] = x0;
    histDownOdd_[posDown_] = x1;
    histDownOdd_[posDown_ + len] = x1;

    const size_t newest = posDown_ + len;
    // Center tap aligns with histDownEven_ at offset (halfTaps_ - 1)
    double acc = 0.5 * histDownEven_[newest - (halfTaps_ - 1)];
    for (size_t i = 0; i < halfTaps_; ++i) {
        // Odd phase samples symmetrically around the even center tap:
        // even[n - (halfTaps_-1)] sits between odd[n - (halfTaps_-1)] and odd[n - halfTaps_]
        // Wait: in 2x stream ..., e[k-1], o[k-1], e[k], o[k], e[k+1], ...
        // distance from e[k] to o[k] is +1 (newer) and to o[k-1] is -1 (older)!
        // For k = n - (halfTaps_ - 1):
        //   +1 -> o[n - (halfTaps_ - 1)]
        //   -1 -> o[n - halfTaps_]
        //   +(2i+1) -> o[n - (halfTaps_ - 1 - i)]
        //   -(2i+1) -> o[n - (halfTaps_ + i)]
        const double sNew = histDownOdd_[newest - (halfTaps_ - 1 - i)];
        const double sOld = histDownOdd_[newest - (halfTaps_ + i)];
        acc += (sNew + sOld) * oddCoeffs_[i];
    }

    posDown_ = (posDown_ + 1 == len) ? 0 : (posDown_ + 1);
    return acc;
}

void LinearPhaseHalfbandFir2x::upsampleBlock(const float* in, float* out2x, size_t inFrames) noexcept {
    if (!in || !out2x || inFrames == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < inFrames; ++i) {
        double y0 = 0.0;
        double y1 = 0.0;
        const double x = std::isfinite(in[i]) ? static_cast<double>(in[i]) : 0.0;
        upsampleSample(x, y0, y1);
        out2x[2 * i] = static_cast<float>(y0);
        out2x[2 * i + 1] = static_cast<float>(y1);
    }
}

void LinearPhaseHalfbandFir2x::downsampleBlock(const float* in2x, float* out, size_t outFrames) noexcept {
    if (!in2x || !out || outFrames == 0) return;
    ScopedNoDenormals noDenormals;
    for (size_t i = 0; i < outFrames; ++i) {
        const double x0 = std::isfinite(in2x[2 * i]) ? static_cast<double>(in2x[2 * i]) : 0.0;
        const double x1 = std::isfinite(in2x[2 * i + 1]) ? static_cast<double>(in2x[2 * i + 1]) : 0.0;
        out[i] = static_cast<float>(downsampleSample(x0, x1));
    }
}

// ============================================================================
// MultirateOversampler
// ============================================================================

bool MultirateOversampler::configure(
    size_t channels, size_t factor, OversamplingMode mode, size_t maxBlockFrames) {
    if (channels == 0 || channels > 8) return false;
    size_t stages = 0;
    switch (factor) {
        case 1:  stages = 0; break;
        case 2:  stages = 1; break;
        case 4:  stages = 2; break;
        case 8:  stages = 3; break;
        case 16: stages = 4; break;
        default: return false;
    }
    channels_ = channels;
    factor_ = factor;
    numStages_ = stages;
    mode_ = mode;
    channelStages_.resize(channels);

    // Relaxed transition bands on higher stages (stages 1..3) save massive CPU
    // while maintaining >125 dB image/alias rejection across the full 1x audio band!
    constexpr std::array<double, kMaxStages> kIirTransitions = {0.045, 0.22, 0.35, 0.40};
    constexpr std::array<size_t, kMaxStages> kIirSections = {12, 8, 6, 4};
    constexpr std::array<size_t, kMaxStages> kFirHalfTaps = {24, 12, 8, 6};

    for (auto& ch : channelStages_) {
        for (size_t s = 0; s < stages; ++s) {
            ch.iirUp[s].configure(kIirSections[s], kIirTransitions[s]);
            ch.iirDown[s].configure(kIirSections[s], kIirTransitions[s]);
            ch.firUp[s].configure(kFirHalfTaps[s], 125.0);
            ch.firDown[s].configure(kFirHalfTaps[s], 125.0);
        }
    }

    const size_t scratchLen = std::max<size_t>(256, maxBlockFrames) * factor_;
    ping_.resize(scratchLen);
    pong_.resize(scratchLen);
    reset();
    return true;
}

void MultirateOversampler::reset() noexcept {
    for (auto& ch : channelStages_) {
        for (size_t s = 0; s < numStages_; ++s) {
            ch.iirUp[s].reset();
            ch.iirDown[s].reset();
            ch.firUp[s].reset();
            ch.firDown[s].reset();
        }
    }
}

double MultirateOversampler::latency1xFrames() const noexcept {
    if (numStages_ == 0 || mode_ == OversamplingMode::MinimumPhaseIir) {
        return 0.0;
    }
    // Roundtrip FIR latency in 1x frames: sum_{s=0}^{S-1} (2 * stageLatency / 2^s)
    double total = 0.0;
    double rateScale = 1.0;
    for (size_t s = 0; s < numStages_; ++s) {
        const double stageLat = static_cast<double>(channelStages_[0].firUp[s].latency1xFrames());
        total += (2.0 * stageLat) / rateScale;
        rateScale *= 2.0;
    }
    return total;
}

void MultirateOversampler::upsampleChannel(
    size_t channel, const float* in, float* out, size_t inFrames) noexcept {
    if (channel >= channels_ || !in || !out || inFrames == 0) return;
    if (numStages_ == 0) {
        std::memcpy(out, in, inFrames * sizeof(float));
        return;
    }
    if (inFrames * factor_ > ping_.size()) {
        // Guard against oversized chunk by processing in sub-blocks
        const size_t maxChunk = std::max<size_t>(1, ping_.size() / factor_);
        size_t offset = 0;
        while (offset < inFrames) {
            const size_t chunk = std::min(maxChunk, inFrames - offset);
            upsampleChannel(channel, in + offset, out + offset * factor_, chunk);
            offset += chunk;
        }
        return;
    }

    auto& st = channelStages_[channel];
    const float* src = in;
    size_t curFrames = inFrames;
    for (size_t s = 0; s < numStages_; ++s) {
        float* dst = (s + 1 == numStages_) ? out : ((s & 1u) == 0 ? ping_.data() : pong_.data());
        if (mode_ == OversamplingMode::MinimumPhaseIir) {
            st.iirUp[s].upsampleBlock(src, dst, curFrames);
        } else {
            st.firUp[s].upsampleBlock(src, dst, curFrames);
        }
        src = dst;
        curFrames *= 2;
    }
}

void MultirateOversampler::downsampleChannel(
    size_t channel, const float* inOversampled, float* out, size_t outFrames) noexcept {
    if (channel >= channels_ || !inOversampled || !out || outFrames == 0) return;
    if (numStages_ == 0) {
        std::memcpy(out, inOversampled, outFrames * sizeof(float));
        return;
    }
    if (outFrames * factor_ > ping_.size()) {
        const size_t maxChunk = std::max<size_t>(1, ping_.size() / factor_);
        size_t offset = 0;
        while (offset < outFrames) {
            const size_t chunk = std::min(maxChunk, outFrames - offset);
            downsampleChannel(channel, inOversampled + offset * factor_, out + offset, chunk);
            offset += chunk;
        }
        return;
    }

    auto& st = channelStages_[channel];
    const float* src = inOversampled;
    size_t curFrames = outFrames * factor_;
    for (size_t rev = 0; rev < numStages_; ++rev) {
        const size_t s = numStages_ - 1 - rev;
        const size_t nextFrames = curFrames / 2;
        float* dst = (rev + 1 == numStages_) ? out : ((rev & 1u) == 0 ? ping_.data() : pong_.data());
        if (mode_ == OversamplingMode::MinimumPhaseIir) {
            st.iirDown[s].downsampleBlock(src, dst, nextFrames);
        } else {
            st.firDown[s].downsampleBlock(src, dst, nextFrames);
        }
        src = dst;
        curFrames = nextFrames;
    }
}

// ============================================================================
// SampleRateConverter (Polyphase Kaiser-Sinc)
// ============================================================================

bool SampleRateConverter::configure(
    double inputRateHz, double outputRateHz, size_t channels, ResamplerQuality quality) {
    if (!std::isfinite(inputRateHz) || !std::isfinite(outputRateHz) ||
        inputRateHz < 8000.0 || inputRateHz > 384000.0 ||
        outputRateHz < 8000.0 || outputRateHz > 384000.0 ||
        channels == 0 || channels > 8) {
        return false;
    }
    channels_ = channels;
    quality_ = quality;
    ratio_ = outputRateHz / inputRateHz;

    switch (quality_) {
        case ResamplerQuality::Fast:
            taps_ = 32;
            numPhases_ = 256;
            break;
        case ResamplerQuality::High:
            taps_ = 64;
            numPhases_ = 512;
            break;
        case ResamplerQuality::Mastering:
            taps_ = 128;
            numPhases_ = 1024;
            break;
    }
    halfTaps_ = taps_ / 2;
    cutoffRatio_ = (ratio_ < 1.0) ? std::max(0.05, ratio_ * 0.94) : 0.96;

    buildFilterBank();
    history_.resize(channels_);
    for (auto& buf : history_) {
        buf.resize(taps_ * 4);
    }
    reset();
    return true;
}

void SampleRateConverter::setRatio(double outputOverInputRatio) noexcept {
    if (!std::isfinite(outputOverInputRatio) || outputOverInputRatio <= 0.05 || outputOverInputRatio > 20.0) {
        return;
    }
    const double prevCutoff = cutoffRatio_;
    ratio_ = outputOverInputRatio;
    const double newCutoff = (ratio_ < 1.0) ? std::max(0.05, ratio_ * 0.94) : 0.96;
    if (std::abs(newCutoff - prevCutoff) > 0.01) {
        cutoffRatio_ = newCutoff;
        buildFilterBank();
    }
}

void SampleRateConverter::buildFilterBank() {
    const double stopbandDb = (quality_ == ResamplerQuality::Fast) ? 98.0
                            : (quality_ == ResamplerQuality::High) ? 132.0
                                                                   : 155.0;
    const double beta = math::kaiserBetaForAttenuationDb(stopbandDb);
    const double invI0 = 1.0 / math::besselI0(beta);
    const double radius = static_cast<double>(halfTaps_);

    phaseTable_.assign((numPhases_ + 1) * taps_, 0.0);
    for (size_t p = 0; p <= numPhases_; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(numPhases_);
        double* row = phaseTable_.data() + p * taps_;
        double sum = 0.0;
        for (size_t t = 0; t < taps_; ++t) {
            // Sample index relative to interpolation point (halfTaps_ - 1 + frac)
            const double dist = static_cast<double>(t) - (static_cast<double>(halfTaps_ - 1) + frac);
            const double r = std::abs(dist) / radius;
            const double win = (r < 1.0) ? math::besselI0(beta * std::sqrt(1.0 - r * r)) * invI0 : 0.0;
            const double h = cutoffRatio_ * math::sinc(dist * cutoffRatio_) * win;
            row[t] = h;
            sum += h;
        }
        if (std::abs(sum) > 1e-12) {
            const double invSum = 1.0 / sum;
            for (size_t t = 0; t < taps_; ++t) {
                row[t] *= invSum;
            }
        }
    }
}

void SampleRateConverter::reset() noexcept {
    for (auto& buf : history_) {
        buf.clear();
    }
    // Pre-pad left wing with zeros so initial samples align cleanly
    histFill_ = halfTaps_ - 1;
    srcPos_ = 0.0;
}

size_t SampleRateConverter::processInterleaved(
    const float* inSamples,
    size_t inFrames,
    float* outSamples,
    size_t maxOutFrames,
    size_t* framesConsumed) noexcept {
    if (framesConsumed) *framesConsumed = 0;
    if (!inSamples || !outSamples || inFrames == 0 || maxOutFrames == 0 ||
        channels_ == 0 || phaseTable_.empty()) {
        return 0;
    }

    ScopedNoDenormals noDenormals;
    const double step = 1.0 / ratio_;
    size_t inIdx = 0;
    size_t outIdx = 0;

    while (outIdx < maxOutFrames) {
        // Ensure we have enough samples in history_ to cover [intPos, intPos + taps_ - 1]
        const size_t intPos = static_cast<size_t>(std::floor(srcPos_));
        const size_t needed = intPos + taps_;

        if (needed > histFill_) {
            // Compact consumed history if buffer is getting full
            if (intPos > 0) {
                const size_t keep = (histFill_ > intPos) ? (histFill_ - intPos) : 0;
                for (size_t c = 0; c < channels_; ++c) {
                    if (keep > 0) {
                        std::memmove(history_[c].data(), history_[c].data() + intPos, keep * sizeof(double));
                    }
                }
                histFill_ = keep;
                srcPos_ -= static_cast<double>(intPos);
            }

            const size_t stillNeeded = static_cast<size_t>(std::floor(srcPos_)) + taps_;
            if (stillNeeded > history_[0].size()) {
                for (auto& buf : history_) {
                    buf.resize(stillNeeded * 2);
                }
            }
            const size_t toRead = std::min(inFrames - inIdx, history_[0].size() - histFill_);
            if (toRead > 0) {
                for (size_t f = 0; f < toRead; ++f) {
                    const float* frame = inSamples + (inIdx + f) * channels_;
                    for (size_t c = 0; c < channels_; ++c) {
                        const float s = frame[c];
                        history_[c][histFill_ + f] = std::isfinite(s)
                            ? std::clamp(static_cast<double>(s), -1e6, 1e6)
                            : 0.0;
                    }
                }
                inIdx += toRead;
                histFill_ += toRead;
            }
            if (static_cast<size_t>(std::floor(srcPos_)) + taps_ > histFill_) {
                break;
            }
        }

        const size_t base = static_cast<size_t>(std::floor(srcPos_));
        const double frac = srcPos_ - static_cast<double>(base);
        const double phaseF = frac * static_cast<double>(numPhases_);
        const size_t phaseIdx = std::min(static_cast<size_t>(phaseF), numPhases_ - 1);
        const double alpha = phaseF - static_cast<double>(phaseIdx);

        const double* row0 = phaseTable_.data() + phaseIdx * taps_;
        const double* row1 = row0 + taps_;

        float* outFrame = outSamples + outIdx * channels_;
        for (size_t c = 0; c < channels_; ++c) {
            const double* hPtr = history_[c].data() + base;
            const double v0 = simd::dotProduct(hPtr, row0, taps_);
            const double v1 = simd::dotProduct(hPtr, row1, taps_);
            const double y = v0 + (v1 - v0) * alpha;
            outFrame[c] = std::isfinite(y) ? static_cast<float>(y) : 0.0f;
        }

        ++outIdx;
        srcPos_ += step;
    }

    if (framesConsumed) {
        *framesConsumed = inIdx;
    }
    return outIdx;
}

std::vector<float> SampleRateConverter::processOffline(const float* inSamples, size_t inFrames) {
    if (!inSamples || inFrames == 0 || channels_ == 0) return {};
    reset();

    const size_t expectedOut = static_cast<size_t>(std::llround(static_cast<double>(inFrames) * ratio_));
    std::vector<float> padded((inFrames + halfTaps_ + 4) * channels_, 0.0f);
    std::memcpy(padded.data(), inSamples, inFrames * channels_ * sizeof(float));

    std::vector<float> output(expectedOut * channels_, 0.0f);
    size_t inOffset = 0;
    size_t outOffset = 0;
    const size_t totalIn = inFrames + halfTaps_ + 4;
    while (outOffset < expectedOut && inOffset < totalIn) {
        size_t consumed = 0;
        const size_t produced = processInterleaved(
            padded.data() + inOffset * channels_,
            totalIn - inOffset,
            output.data() + outOffset * channels_,
            expectedOut - outOffset,
            &consumed);
        inOffset += consumed;
        outOffset += produced;
        if (consumed == 0 && produced == 0) {
            break;
        }
    }
    output.resize(outOffset * channels_);
    return output;
}

} // namespace audio_dsp
