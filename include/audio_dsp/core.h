#pragma once

#include <audio_dsp/export.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>

#if defined(AUDIO_DSP_ARCH_X86_FAMILY)
    #if defined(__SSE__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
        #include <xmmintrin.h>
        #define AUDIO_DSP_HAS_MXCSR 1
    #endif
#elif defined(AUDIO_DSP_ARCH_ARM64) && defined(_MSC_VER)
    #include <float.h>
#endif

namespace audio_dsp {

/**
 * RAII guard enabling hardware Flush-To-Zero (FTZ) and Denormals-Are-Zero (DAZ)
 * on the current audio thread, restoring exact previous floating-point flags on exit.
 *
 * Prevents 10x-50x x86/x64 CPU stalls caused by subnormal decay in IIR filters.
 */
class ScopedNoDenormals {
public:
    ScopedNoDenormals() noexcept {
#if defined(AUDIO_DSP_HAS_MXCSR)
        savedState_ = _mm_getcsr();
        // Bit 15: FTZ (Flush-To-Zero). Bit 6: DAZ (Denormals-Are-Zero, universal on x64/SSE3+).
    #if defined(AUDIO_DSP_ARCH_X64) || defined(__SSE3__)
        constexpr unsigned int kMask = 0x8040u;
    #else
        constexpr unsigned int kMask = 0x8000u;
    #endif
        _mm_setcsr(savedState_ | kMask);
#elif defined(AUDIO_DSP_ARCH_ARM64)
    #if defined(_MSC_VER)
        unsigned int currentState = 0;
        _controlfp_s(&savedState_, 0, 0);
        _controlfp_s(&currentState, _DN_FLUSH, _MCW_DN);
    #elif defined(__GNUC__) || defined(__clang__)
        uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        savedFpcr_ = fpcr;
        // Bit 24: FZ (Flush-to-zero mode on AArch64)
        fpcr |= (uint64_t{1} << 24);
        asm volatile("msr fpcr, %0" : : "r"(fpcr));
    #endif
#endif
    }

    ~ScopedNoDenormals() noexcept {
#if defined(AUDIO_DSP_HAS_MXCSR)
        _mm_setcsr(savedState_);
#elif defined(AUDIO_DSP_ARCH_ARM64)
    #if defined(_MSC_VER)
        unsigned int unused = 0;
        _controlfp_s(&unused, savedState_, _MCW_DN);
    #elif defined(__GNUC__) || defined(__clang__)
        uint64_t fpcr = savedFpcr_;
        asm volatile("msr fpcr, %0" : : "r"(fpcr));
    #endif
#endif
    }

    ScopedNoDenormals(const ScopedNoDenormals&) = delete;
    ScopedNoDenormals& operator=(const ScopedNoDenormals&) = delete;

private:
#if defined(AUDIO_DSP_HAS_MXCSR) || (defined(AUDIO_DSP_ARCH_ARM64) && defined(_MSC_VER))
    unsigned int savedState_ = 0;
#elif defined(AUDIO_DSP_ARCH_ARM64) && (defined(__GNUC__) || defined(__clang__))
    uint64_t savedFpcr_ = 0;
#endif
};

/**
 * 32-byte (AVX2 / NEON) SIMD-aligned owning buffer with deterministic zero-initialization.
 */
template <typename T, size_t Alignment = AUDIO_DSP_SIMD_ALIGNMENT>
class AlignedBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer requires trivially copyable type");
    static_assert((Alignment & (Alignment - 1)) == 0 && Alignment >= alignof(T), "Invalid alignment");

public:
    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(size_t count) { resize(count); }

    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer& other) {
        if (other.size_ > 0) {
            resize(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        }
    }

    AlignedBuffer& operator=(const AlignedBuffer& other) {
        if (this == &other) return *this;
        if (other.size_ == 0) {
            size_ = 0;
            return *this;
        }
        resize(other.size_);
        std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        return *this;
    }

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this == &other) return *this;
        reset();
        data_ = other.data_;
        size_ = other.size_;
        capacity_ = other.capacity_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
        return *this;
    }

    void reserve(size_t newCapacity) {
        if (newCapacity <= capacity_) return;
        // Pad byte count to alignment multiple for safe SIMD tail loads/stores
        constexpr size_t maxBytes = std::numeric_limits<size_t>::max();
        if (newCapacity > maxBytes / sizeof(T)) {
            throw std::length_error("AlignedBuffer capacity overflows size_t");
        }
        const size_t rawBytes = newCapacity * sizeof(T);
        if (rawBytes > maxBytes - (Alignment - 1)) {
            throw std::length_error("AlignedBuffer capacity overflows size_t");
        }
        const size_t paddedBytes = ((rawBytes + Alignment - 1) / Alignment) * Alignment;
        T* newPtr = static_cast<T*>(::operator new(paddedBytes, std::align_val_t{Alignment}));
        std::memset(newPtr, 0, paddedBytes);
        if (data_ && size_ > 0) {
            std::memcpy(newPtr, data_, size_ * sizeof(T));
        }
        if (data_) {
            ::operator delete(data_, std::align_val_t{Alignment});
        }
        data_ = newPtr;
        capacity_ = paddedBytes / sizeof(T);
    }

    void resize(size_t newSize) {
        if (newSize > capacity_) {
            reserve(newSize);
        }
        if (newSize > size_ && data_) {
            std::memset(data_ + size_, 0, (newSize - size_) * sizeof(T));
        }
        size_ = newSize;
    }

    void clear() noexcept {
        if (data_ && size_ > 0) {
            std::memset(data_, 0, size_ * sizeof(T));
        }
    }

    void reset() noexcept {
        if (data_) {
            ::operator delete(data_, std::align_val_t{Alignment});
            data_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] T& operator[](size_t index) noexcept { return data_[index]; }
    [[nodiscard]] const T& operator[](size_t index) const noexcept { return data_[index]; }

    [[nodiscard]] T* begin() noexcept { return data_; }
    [[nodiscard]] T* end() noexcept { return data_ + size_; }
    [[nodiscard]] const T* begin() const noexcept { return data_; }
    [[nodiscard]] const T* end() const noexcept { return data_ + size_; }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

/**
 * Non-owning zero-copy planar (deinterleaved) multi-channel PCM view.
 */
template <typename T>
struct PlanarAudioView {
    T* const* channels = nullptr;
    size_t channelCount = 0;
    size_t frameCount = 0;

    [[nodiscard]] bool valid() const noexcept {
        return channels != nullptr && channelCount > 0 && frameCount > 0;
    }
    [[nodiscard]] T* channel(size_t ch) const noexcept { return channels[ch]; }
};

/**
 * Non-owning zero-copy interleaved multi-channel PCM view.
 */
template <typename T>
struct InterleavedAudioView {
    T* data = nullptr;
    size_t channelCount = 0;
    size_t frameCount = 0;

    [[nodiscard]] bool valid() const noexcept {
        return data != nullptr && channelCount > 0 && frameCount > 0;
    }
    [[nodiscard]] size_t totalSamples() const noexcept { return channelCount * frameCount; }
};

/**
 * Strictly sequentially-consistent lock-free TripleBuffer for passing control-thread
 * snapshots to a real-time audio thread with zero mutex locks and zero ARM64/x86
 * store-load reordering hazards.
 */
template <typename T>
class TripleBuffer {
public:
    TripleBuffer() = default;
    explicit TripleBuffer(const T& initial) {
        slots_[0] = initial;
        slots_[1] = initial;
        slots_[2] = initial;
    }

    /** Called by single producer (or externally serialized control threads). */
    void publish(const T& value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
        slots_[writeIdx_] = value;
        const uint8_t prev = published_.exchange(
            static_cast<uint8_t>(writeIdx_ | kDirtyBit), std::memory_order_acq_rel);
        writeIdx_ = prev & kIndexMask;
    }

    /** Called by single real-time audio consumer. Never blocks or allocates. */
    const T& consume() noexcept {
        const uint8_t state = published_.load(std::memory_order_acquire);
        if ((state & kDirtyBit) != 0) {
            const uint8_t prev = published_.exchange(readIdx_, std::memory_order_acq_rel);
            readIdx_ = prev & kIndexMask;
        }
        return slots_[readIdx_];
    }

    [[nodiscard]] const T& current() const noexcept { return slots_[readIdx_]; }

private:
    static constexpr uint8_t kIndexMask = 0x03u;
    static constexpr uint8_t kDirtyBit = 0x80u;

    std::array<T, 3> slots_{};
    std::atomic<uint8_t> published_{1};
    uint8_t writeIdx_ = 2;
    uint8_t readIdx_ = 0;
};

/**
 * Precision audio math utilities.
 */
namespace math {

[[nodiscard]] inline double dbToLinear(double db) noexcept {
    if (!std::isfinite(db)) return 0.0;
    return std::pow(10.0, db * 0.05);
}

[[nodiscard]] inline double linearToDb(double linear, double floorDb = -160.0) noexcept {
    if (!std::isfinite(linear) || linear <= 0.0) return floorDb;
    const double db = 20.0 * std::log10(linear);
    return std::max(db, floorDb);
}

[[nodiscard]] inline float sanitizeSample(float v) noexcept {
    if (!std::isfinite(v) || std::abs(v) < 1e-24f) {
        return 0.0f;
    }
    return v;
}

[[nodiscard]] inline double sanitizeSample(double v) noexcept {
    if (!std::isfinite(v) || std::abs(v) < 1e-30) {
        return 0.0;
    }
    return v;
}

[[nodiscard]] inline double sinc(double x) noexcept {
    if (std::abs(x) < 1e-12) {
        return 1.0;
    }
    const double px = std::numbers::pi * x;
    return std::sin(px) / px;
}

/**
 * Modified Bessel function of the first kind, order 0: I0(x).
 * Converges to double-precision machine epsilon (< 1e-15 relative error)
 * for all Kaiser window parameters (0 <= beta <= 30).
 */
[[nodiscard]] inline double besselI0(double x) noexcept {
    const double ax = std::abs(x);
    double sum = 1.0;
    double term = 1.0;
    const double halfX = 0.5 * ax;
    const double halfXSq = halfX * halfX;
    for (int k = 1; k < 64; ++k) {
        const double kd = static_cast<double>(k);
        term *= halfXSq / (kd * kd);
        sum += term;
        if (term < sum * 1e-16) {
            break;
        }
    }
    return sum;
}

/**
 * Computes optimal Kaiser window shape parameter beta for desired stopband attenuation in dB.
 */
[[nodiscard]] inline double kaiserBetaForAttenuationDb(double attenuationDb) noexcept {
    if (attenuationDb > 50.0) {
        return 0.1102 * (attenuationDb - 8.7);
    }
    if (attenuationDb >= 21.0) {
        const double d = attenuationDb - 21.0;
        return 0.5842 * std::pow(d, 0.4) + 0.07886 * d;
    }
    return 0.0;
}

/**
 * Click-free one-pole exponential parameter smoother (64-bit double).
 */
class ExponentialSmoother {
public:
    void configure(double sampleRateHz, double timeConstantSeconds) noexcept {
        if (!std::isfinite(sampleRateHz) || sampleRateHz <= 0.0 ||
            !std::isfinite(timeConstantSeconds) || timeConstantSeconds <= 0.0) {
            alpha_ = 1.0;
            return;
        }
        alpha_ = 1.0 - std::exp(-1.0 / std::max(1.0, sampleRateHz * timeConstantSeconds));
    }

    void reset(double value) noexcept {
        current_ = std::isfinite(value) ? value : 0.0;
        target_ = current_;
    }

    void setTarget(double target) noexcept {
        if (std::isfinite(target)) {
            target_ = target;
        }
    }

    [[nodiscard]] inline double next() noexcept {
        current_ += (target_ - current_) * alpha_;
        if (std::abs(target_ - current_) < 1e-12) {
            current_ = target_;
        }
        return current_;
    }

    [[nodiscard]] double current() const noexcept { return current_; }
    [[nodiscard]] double target() const noexcept { return target_; }
    [[nodiscard]] bool isSmoothing() const noexcept { return current_ != target_; }

private:
    double current_ = 0.0;
    double target_ = 0.0;
    double alpha_ = 1.0;
};

} // namespace math
} // namespace audio_dsp
