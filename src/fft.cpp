#include <audio_dsp/fft.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace audio_dsp {

namespace {

constexpr bool isValidFftSize(size_t n) noexcept {
    return n >= 32 && n <= 65536 && (n & (n - 1)) == 0;
}

template <typename T>
void buildPlanTables(
    size_t n,
    std::vector<size_t>& bitRev,
    std::vector<T>& twRe,
    std::vector<T>& twIm) {
    bitRev.resize(n);
    size_t bits = 0;
    while ((size_t{1} << bits) < n) {
        ++bits;
    }
    for (size_t i = 0; i < n; ++i) {
        size_t rev = 0;
        size_t x = i;
        for (size_t b = 0; b < bits; ++b) {
            rev = (rev << 1u) | (x & 1u);
            x >>= 1u;
        }
        bitRev[i] = rev;
    }

    // Store W_n^k for k = 0 .. n/2 - 1 computed in 64-bit double for exact phase accuracy.
    const size_t half = n >> 1u;
    twRe.resize(half);
    twIm.resize(half);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(n);
    for (size_t k = 0; k < half; ++k) {
        const double angle = -twoPiOverN * static_cast<double>(k);
        twRe[k] = static_cast<T>(std::cos(angle));
        twIm[k] = static_cast<T>(std::sin(angle));
    }
}

} // namespace

template <typename T>
bool FftEngine<T>::configure(size_t size) {
    if (!isValidFftSize(size)) {
        return false;
    }
    n_ = size;
    half_ = size >> 1u;

    buildPlanTables<T>(n_, bitRevN_, twiddleNRe_, twiddleNIm_);
    buildPlanTables<T>(half_, bitRevHalf_, twiddleHalfRe_, twiddleHalfIm_);

    r2cCos_.resize(half_);
    r2cSin_.resize(half_);
    const double twoPiOverN = 2.0 * std::numbers::pi / static_cast<double>(n_);
    for (size_t k = 0; k < half_; ++k) {
        const double angle = twoPiOverN * static_cast<double>(k);
        r2cCos_[k] = static_cast<T>(std::cos(angle));
        r2cSin_[k] = static_cast<T>(std::sin(angle));
    }
    return true;
}

template <typename T>
void FftEngine<T>::complexTransformImpl(
    size_t n,
    const std::vector<size_t>& bitRev,
    const std::vector<T>& twRe,
    const std::vector<T>& twIm,
    T* AUDIO_DSP_RESTRICT re,
    T* AUDIO_DSP_RESTRICT im,
    bool inverse) const noexcept {
    if (n < 2 || !re || !im) return;

    // Bit-reversal permutation
    for (size_t i = 0; i < n; ++i) {
        const size_t j = bitRev[i];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    const T sign = inverse ? T{-1} : T{1};

    // Stage 1: len = 2 (no multiplications)
    for (size_t i = 0; i < n; i += 2) {
        const T ur = re[i];
        const T ui = im[i];
        const T vr = re[i + 1];
        const T vi = im[i + 1];
        re[i] = ur + vr;
        im[i] = ui + vi;
        re[i + 1] = ur - vr;
        im[i + 1] = ui - vi;
    }

    // Stage 2: len = 4 (twiddles are only 1 and +/-j)
    if (n >= 4) {
        for (size_t i = 0; i < n; i += 4) {
            // j = 0 (W = 1)
            {
                const T ur = re[i];
                const T ui = im[i];
                const T vr = re[i + 2];
                const T vi = im[i + 2];
                re[i] = ur + vr;
                im[i] = ui + vi;
                re[i + 2] = ur - vr;
                im[i + 2] = ui - vi;
            }
            // j = 1 (W = -j for forward, +j for inverse)
            {
                const T ur = re[i + 1];
                const T ui = im[i + 1];
                const T vr = re[i + 3];
                const T vi = im[i + 3];
                // t = v * (-j * sign) = (vi * sign) + j * (-vr * sign)
                const T tr = vi * sign;
                const T ti = -vr * sign;
                re[i + 1] = ur + tr;
                im[i + 1] = ui + ti;
                re[i + 3] = ur - tr;
                im[i + 3] = ui - ti;
            }
        }
    }

    // Remaining stages: len = 8, 16, ..., n using exact precomputed twiddle stride
    for (size_t len = 8; len <= n; len <<= 1u) {
        const size_t half = len >> 1u;
        const size_t twStep = n / len;
        for (size_t i = 0; i < n; i += len) {
            size_t twIdx = 0;
            for (size_t j = 0; j < half; ++j) {
                const T wr = twRe[twIdx];
                const T wi = twIm[twIdx] * sign;
                twIdx += twStep;

                const size_t u = i + j;
                const size_t v = u + half;

                const T vr = re[v];
                const T vi = im[v];
                const T tr = vr * wr - vi * wi;
                const T ti = vr * wi + vi * wr;

                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }

    if (inverse) {
        const T invN = T{1} / static_cast<T>(n);
        for (size_t i = 0; i < n; ++i) {
            re[i] *= invN;
            im[i] *= invN;
        }
    }
}

template <typename T>
void FftEngine<T>::complexTransform(T* re, T* im, bool inverse) const noexcept {
    if (!isConfigured()) return;
    complexTransformImpl(n_, bitRevN_, twiddleNRe_, twiddleNIm_, re, im, inverse);
}

template <typename T>
void FftEngine<T>::forwardReal(
    const T* AUDIO_DSP_RESTRICT timeInput,
    T* AUDIO_DSP_RESTRICT outRe,
    T* AUDIO_DSP_RESTRICT outIm,
    T* AUDIO_DSP_RESTRICT workRe,
    T* AUDIO_DSP_RESTRICT workIm) const noexcept {
    if (!isConfigured() || !timeInput || !outRe || !outIm || !workRe || !workIm) {
        return;
    }

    const size_t m = half_;
    for (size_t i = 0; i < m; ++i) {
        workRe[i] = timeInput[2 * i];
        workIm[i] = timeInput[2 * i + 1];
    }

    complexTransformImpl(m, bitRevHalf_, twiddleHalfRe_, twiddleHalfIm_, workRe, workIm, false);

    // DC (k=0) and Nyquist (k=N/2)
    outRe[0] = workRe[0] + workIm[0];
    outIm[0] = T{0};
    outRe[m] = workRe[0] - workIm[0];
    outIm[m] = T{0};

    // Unpack bins k = 1 .. m - 1
    for (size_t k = 1; k < m; ++k) {
        const size_t mk = m - k;
        const T z1r = workRe[k];
        const T z1i = workIm[k];
        const T z2r = workRe[mk];
        const T z2i = workIm[mk];

        const T er = T{0.5} * (z1r + z2r);
        const T ei = T{0.5} * (z1i - z2i);
        const T or_ = T{0.5} * (z1i + z2i);
        const T oi = T{0.5} * (z2r - z1r);

        // W_N^k = cos - j*sin
        const T c = r2cCos_[k];
        const T s = r2cSin_[k];
        const T wOr = c * or_ + s * oi;
        const T wOi = c * oi - s * or_;

        outRe[k] = er + wOr;
        outIm[k] = ei + wOi;
    }
}

template <typename T>
void FftEngine<T>::inverseReal(
    const T* AUDIO_DSP_RESTRICT inRe,
    const T* AUDIO_DSP_RESTRICT inIm,
    T* AUDIO_DSP_RESTRICT timeOutput,
    T* AUDIO_DSP_RESTRICT workRe,
    T* AUDIO_DSP_RESTRICT workIm) const noexcept {
    if (!isConfigured() || !inRe || !inIm || !timeOutput || !workRe || !workIm) {
        return;
    }

    const size_t m = half_;
    workRe[0] = T{0.5} * (inRe[0] + inRe[m]);
    workIm[0] = T{0.5} * (inRe[0] - inRe[m]);

    for (size_t k = 1; k < m; ++k) {
        const size_t mk = m - k;
        const T x1r = inRe[k];
        const T x1i = inIm[k];
        const T x2r = inRe[mk];
        const T x2i = -inIm[mk]; // conjugate X[M-k]*

        const T er = T{0.5} * (x1r + x2r);
        const T ei = T{0.5} * (x1i + x2i);

        const T dr = T{0.5} * (x1r - x2r);
        const T di = T{0.5} * (x1i - x2i);

        // Multiply diff by W_N^{-k} = cos + j*sin
        const T c = r2cCos_[k];
        const T s = r2cSin_[k];
        const T or_ = c * dr - s * di;
        const T oi = c * di + s * dr;

        // Z[k] = E[k] + j * O[k]
        workRe[k] = er - oi;
        workIm[k] = ei + or_;
    }

    complexTransformImpl(m, bitRevHalf_, twiddleHalfRe_, twiddleHalfIm_, workRe, workIm, true);

    for (size_t i = 0; i < m; ++i) {
        timeOutput[2 * i] = workRe[i];
        timeOutput[2 * i + 1] = workIm[i];
    }
}

template class AUDIO_DSP_API FftEngine<float>;
template class AUDIO_DSP_API FftEngine<double>;

} // namespace audio_dsp
