#include "audio_dsp/dither.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "audio_dsp/core.h"

namespace audio_dsp {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

// Outer/middle-ear sensitivity approximation (dB) based on equal-loudness
// contours (peak ear sensitivity ~3.5 kHz, rolling off below 150 Hz and above 13 kHz).
double earSensitivityDb(double freqHz) noexcept {
    const double f = std::max(freqHz, 20.0);
    const double fKhz = f * 0.001;
    // Smooth analytical outer-middle-ear weighting (Terhardt-style formula,
    // public-domain psychoacoustics):
    // W(f) = -3.64 * f_kHz^-0.8 + 6.5 * exp(-0.6 * (f_kHz - 3.3)^2) - 0.001 * f_kHz^4
    const double termLow = -3.64 * std::pow(fKhz, -0.8);
    const double d = fKhz - 3.3;
    const double termPeak = 6.5 * std::exp(-0.6 * d * d);
    const double termHigh = -0.001 * fKhz * fKhz * fKhz * fKhz;
    return termLow + termPeak + termHigh;
}

}  // namespace

WordLengthReducer::WordLengthReducer() {
    configure(WordLengthConfig{});
}

void WordLengthReducer::configure(const WordLengthConfig& config) {
    config_ = config;
    config_.targetBits = std::clamp(config_.targetBits, 8, 24);
    config_.sampleRate = std::clamp(
        std::isfinite(config_.sampleRate) ? config_.sampleRate : 48000.0,
        8000.0, 384000.0);
    config_.numChannels = std::clamp<std::size_t>(config_.numChannels, 1, kMaxChannels);

    // Two's-complement signed integer grid for N bits: [-2^(N-1), 2^(N-1) - 1]
    quantScale_ = std::ldexp(1.0, config_.targetBits - 1);
    invQuantScale_ = 1.0 / quantScale_;
    minCode_ = -quantScale_;
    maxCode_ = quantScale_ - 1.0;

    designShapingFilter();
    reset();
}

void WordLengthReducer::reset() {
    const std::uint64_t baseSeed = (config_.seed != 0ULL) ? config_.seed : 0x51A7E2D9C4B8F103ULL;
    for (std::size_t ch = 0; ch < kMaxChannels; ++ch) {
        auto& st = states_[ch];
        // SplitMix64 decorrelation per channel so stereo dither is uncorrelated.
        std::uint64_t z = baseSeed + (static_cast<std::uint64_t>(ch) + 1ULL) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        st.rngState = (z != 0ULL) ? z : (0x9E3779B97F4A7C15ULL + ch);
        st.prevUniform = 0.0;
        st.errorHistory.fill(0.0);
        // Prime one uniform value for HighPassTpdf so sample 0 is already proper HP-TPDF.
        st.prevUniform = nextUniform(st);
    }
}

void WordLengthReducer::designShapingFilter() {
    coeffs_.fill(0.0);
    order_ = 0;

    switch (config_.shaping) {
        case NoiseShapingMode::None:
            order_ = 0;
            break;

        case NoiseShapingMode::FirstOrder:
            // NTF(z) = 1 - 0.9 * z^-1 (gentle high-pass shaping, max +5.6 dB at Nyquist)
            order_ = 1;
            coeffs_[0] = 0.9;
            break;

        case NoiseShapingMode::FWeighted:
            // 5th-order optimal Wiener-Kolmogorov psychoacoustic shaper
            designPsychoacousticShaper(5, 16.0);
            break;

        case NoiseShapingMode::EWeighted:
            // 9th-order deep psychoacoustic shaper
            designPsychoacousticShaper(9, 24.0);
            break;
    }
}

void WordLengthReducer::designPsychoacousticShaper(int order, double contrastDb) {
    order = std::clamp(order, 1, static_cast<int>(kMaxOrder));
    const double fs = config_.sampleRate;
    const double nyquist = 0.5 * fs;

    // Sample the ear sensitivity power spectrum on a dense frequency grid [0, pi].
    constexpr int kGrid = 512;
    std::array<double, kGrid + 1> weightDb{};
    double maxDb = -1e9;
    for (int i = 0; i <= kGrid; ++i) {
        const double freqHz = (nyquist * static_cast<double>(i)) / static_cast<double>(kGrid);
        const double db = earSensitivityDb(freqHz);
        weightDb[static_cast<std::size_t>(i)] = db;
        if (db > maxDb) {
            maxDb = db;
        }
    }

    // Clamp dynamic range to `contrastDb` so the Levinson-Durbin whitening filter
    // achieves deep attenuation across 1–6 kHz while strictly bounding high-frequency gain.
    const double floorDb = maxDb - contrastDb;
    std::array<double, kGrid + 1> psd{};
    for (int i = 0; i <= kGrid; ++i) {
        const double clampedDb = std::max(weightDb[static_cast<std::size_t>(i)], floorDb);
        psd[static_cast<std::size_t>(i)] = std::pow(10.0, (clampedDb - maxDb) * 0.1);
    }

    // Autocorrelation R[0..order] via trapezoidal cosine integration over [0, pi].
    std::array<double, kMaxOrder + 1> r{};
    for (int lag = 0; lag <= order; ++lag) {
        double sum = 0.5 * (psd[0] + psd[kGrid] * ((lag % 2 == 0) ? 1.0 : -1.0));
        for (int i = 1; i < kGrid; ++i) {
            const double omega = (kPi * static_cast<double>(i)) / static_cast<double>(kGrid);
            sum += psd[static_cast<std::size_t>(i)] * std::cos(omega * static_cast<double>(lag));
        }
        r[static_cast<std::size_t>(lag)] = sum / static_cast<double>(kGrid);
    }

    // Add tiny white-noise regularization to guarantee strict positive definiteness.
    r[0] *= 1.0001;

    // Levinson-Durbin recursion solving Yule-Walker for minimum-phase whitening filter A(z) = 1 + sum a_k z^-k.
    std::array<double, kMaxOrder + 1> a{};
    std::array<double, kMaxOrder + 1> aPrev{};
    a[0] = 1.0;
    double err = r[0];

    for (int m = 1; m <= order; ++m) {
        double acc = r[static_cast<std::size_t>(m)];
        for (int k = 1; k < m; ++k) {
            acc += a[static_cast<std::size_t>(k)] * r[static_cast<std::size_t>(m - k)];
        }
        double refl = (err > 1e-18) ? (-acc / err) : 0.0;
        refl = std::clamp(refl, -0.98, 0.98);

        aPrev = a;
        a[static_cast<std::size_t>(m)] = refl;
        for (int k = 1; k < m; ++k) {
            a[static_cast<std::size_t>(k)] =
                aPrev[static_cast<std::size_t>(k)] + refl * aPrev[static_cast<std::size_t>(m - k)];
        }
        err *= (1.0 - refl * refl);
        if (err <= 1e-18) {
            break;
        }
    }

    // Error-feedback filter H(z) = 1 - A(z) = sum_{k=1..order} (-a_k) z^-k.
    // Then NTF(z) = 1 - H(z) = A(z), whose magnitude squared approximates 1 / W(omega).
    order_ = order;
    for (int k = 1; k <= order; ++k) {
        coeffs_[static_cast<std::size_t>(k - 1)] = -a[static_cast<std::size_t>(k)];
    }
}

double WordLengthReducer::nextUniform(ChannelState& st) noexcept {
    // xorshift64* PRNG -> uniform double in [-0.5, 0.5)
    std::uint64_t x = st.rngState;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    st.rngState = x;
    const std::uint64_t out = x * 0x2545F4914F6CDD1DULL;
    // Top 53 bits to [0, 1)
    const double u01 = static_cast<double>(out >> 11) * (1.0 / 9007199254740992.0);
    return u01 - 0.5;
}

float WordLengthReducer::processSample(std::size_t channel, float input) noexcept {
    const std::size_t ch = (channel < kMaxChannels) ? channel : 0;
    auto& st = states_[ch];

    const double cleanIn = static_cast<double>(math::sanitizeSample(input));
    const double scaled = cleanIn * quantScale_;

    // Error feedback from previous quantization errors (excluding dither in standard
    // Lipshitz-Vanderkooy non-subtractive topology, or total error e = q - (x + fb)).
    double feedback = 0.0;
    for (int k = 0; k < order_; ++k) {
        feedback += coeffs_[static_cast<std::size_t>(k)] * st.errorHistory[static_cast<std::size_t>(k)];
    }

    // Dither signal in LSB units
    double ditherLsb = 0.0;
    switch (config_.dither) {
        case DitherMode::None:
            ditherLsb = 0.0;
            break;
        case DitherMode::Rpdf:
            ditherLsb = nextUniform(st);  // [-0.5, 0.5), width 1 LSB
            break;
        case DitherMode::Tpdf:
            ditherLsb = nextUniform(st) + nextUniform(st);  // [-1, 1), peak-to-peak 2 LSB
            break;
        case DitherMode::HighPassTpdf: {
            const double u = nextUniform(st);
            ditherLsb = u - st.prevUniform;  // HP-TPDF [-1, 1), zero DC
            st.prevUniform = u;
            break;
        }
    }

    // Subtract filtered error (or add -feedback: q = Q(x - sum c_k e[n-k] + d)
    // Wait: let e[n] = q[n] - v[n] where v[n] = x[n] - sum c_k e[n-k].
    // Then q[n] = x[n] + e[n] - sum c_k e[n-k] = x[n] + (1 - H(z)) e[n] = x[n] + NTF(z) e[n]!)
    const double shaped = scaled - feedback;
    const double quantized = std::clamp(std::nearbyint(shaped + ditherLsb), minCode_, maxCode_);

    if (order_ > 0) {
        // Total error before shaping: e[n] = quantized - shaped (includes dither + rounding).
        // Clamping e[n] prevents instability if input heavily clips.
        const double err = std::clamp(quantized - shaped, -4.0, 4.0);
        for (int k = order_ - 1; k > 0; --k) {
            st.errorHistory[static_cast<std::size_t>(k)] =
                st.errorHistory[static_cast<std::size_t>(k - 1)];
        }
        st.errorHistory[0] = err;
    }

    return static_cast<float>(quantized * invQuantScale_);
}

void WordLengthReducer::processPlanar(const float* const* inputs,
                                      float* const* outputs,
                                      std::size_t numChannels,
                                      std::size_t numFrames) noexcept {
    if (!inputs || !outputs || numChannels == 0 || numFrames == 0) {
        return;
    }
    ScopedNoDenormals noDenormals;
    const std::size_t chCount = std::min(numChannels, kMaxChannels);
    for (std::size_t ch = 0; ch < chCount; ++ch) {
        const float* in = inputs[ch];
        float* out = outputs[ch];
        if (!in || !out) {
            continue;
        }
        for (std::size_t i = 0; i < numFrames; ++i) {
            out[i] = processSample(ch, in[i]);
        }
    }
}

void WordLengthReducer::processInterleaved(const float* input,
                                           float* output,
                                           std::size_t numChannels,
                                           std::size_t numFrames) noexcept {
    if (!input || !output || numChannels == 0 || numFrames == 0) {
        return;
    }
    ScopedNoDenormals noDenormals;
    const std::size_t chCount = std::min(numChannels, kMaxChannels);
    for (std::size_t i = 0; i < numFrames; ++i) {
        const std::size_t base = i * numChannels;
        for (std::size_t ch = 0; ch < chCount; ++ch) {
            output[base + ch] = processSample(ch, input[base + ch]);
        }
        for (std::size_t ch = chCount; ch < numChannels; ++ch) {
            output[base + ch] = math::sanitizeSample(input[base + ch]);
        }
    }
}

void WordLengthReducer::processStereoInPlace(float* left,
                                             float* right,
                                             std::size_t numFrames) noexcept {
    if (!left || !right || numFrames == 0) {
        return;
    }
    ScopedNoDenormals noDenormals;
    for (std::size_t i = 0; i < numFrames; ++i) {
        left[i] = processSample(0, left[i]);
        right[i] = processSample(1, right[i]);
    }
}

}  // namespace audio_dsp
