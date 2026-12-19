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
 * Real-time execution classification for DSP processors.
 */
enum class RealtimeSafety : uint8_t {
    HardRealtime = 0,       ///< Guaranteed zero heap allocations, zero blocking locks in process*().
    SoftRealtimeStreaming,  ///< Streaming/variable-rate processors with bounded queue growth.
    OfflineOrControl        ///< Configuration, analysis-offline, or preparation-only operations.
};

/**
 * Standard speaker and spatial channel layouts (SMPTE / ITU-R / ACN order).
 */
enum class ChannelLayout : uint8_t {
    Unknown = 0,
    Mono,           ///< 1 ch:  C
    Stereo,         ///< 2 ch:  L, R
    Quad,           ///< 4 ch:  L, R, Ls, Rs
    Surround51,     ///< 6 ch:  L, R, C, LFE, Ls, Rs
    Surround71,     ///< 8 ch:  L, R, C, LFE, Ls, Rs, Lrs, Rrs
    Atmos512,       ///< 8 ch:  L, R, C, LFE, Ls, Rs, Ltf, Rtf
    Atmos714,       ///< 12 ch: L, R, C, LFE, Ls, Rs, Lrs, Rrs, Ltf, Rtf, Ltr, Rtr
    AmbisonicFoa,   ///< 4 ch:  ACN 0..3  (Order 1)
    AmbisonicHoa2,  ///< 9 ch:  ACN 0..8  (Order 2)
    AmbisonicHoa3,  ///< 16 ch: ACN 0..15 (Order 3)
    AmbisonicHoa4,  ///< 25 ch: ACN 0..24 (Order 4)
    AmbisonicHoa5   ///< 36 ch: ACN 0..35 (Order 5)
};

[[nodiscard]] constexpr size_t channelCountForLayout(ChannelLayout layout) noexcept {
    switch (layout) {
        case ChannelLayout::Mono:          return 1;
        case ChannelLayout::Stereo:        return 2;
        case ChannelLayout::Quad:          return 4;
        case ChannelLayout::Surround51:    return 6;
        case ChannelLayout::Surround71:    return 8;
        case ChannelLayout::Atmos512:      return 8;
        case ChannelLayout::Atmos714:      return 12;
        case ChannelLayout::AmbisonicFoa:  return 4;
        case ChannelLayout::AmbisonicHoa2: return 9;
        case ChannelLayout::AmbisonicHoa3: return 16;
        case ChannelLayout::AmbisonicHoa4: return 25;
        case ChannelLayout::AmbisonicHoa5: return 36;
        default:                           return 0;
    }
}

/**
 * Unified processing specification passed during preparation/configuration.
 */
struct ProcessSpec {
    double sampleRateHz = 48000.0;
    size_t maxBlockSize = 512;
    size_t channelCount = 2;
    ChannelLayout layout = ChannelLayout::Stereo;

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(sampleRateHz) && sampleRateHz >= 8000.0 && sampleRateHz <= 384000.0 &&
               maxBlockSize > 0 && channelCount > 0 && channelCount <= 64;
    }
};

/**
 * Owning, 32-byte SIMD-aligned planar multi-channel PCM buffer.
 * Each channel is stored contiguously and aligned to AUDIO_DSP_SIMD_ALIGNMENT bytes,
 * allowing zero-copy PlanarAudioView interop and efficient interleaved conversion
 * (e.g. for external audio-io backends).
 */
template <typename T = float>
class AudioBuffer {
    static_assert(std::is_floating_point_v<T>, "AudioBuffer requires float or double");

public:
    AudioBuffer() noexcept = default;
    AudioBuffer(size_t channels, size_t frames) { resize(channels, frames); }

    void resize(ChannelLayout layout, size_t frames) {
        resize(channelCountForLayout(layout), frames);
    }

    void resize(size_t channels, size_t frames) {
        channelCount_ = channels;
        frameCount_ = frames;
        if (channels == 0 || frames == 0) {
            stride_ = 0;
            storage_.resize(0);
            channelPtrs_.fill(nullptr);
            return;
        }
        constexpr size_t kAlignElems = AUDIO_DSP_SIMD_ALIGNMENT / sizeof(T);
        stride_ = ((frames + kAlignElems - 1) / kAlignElems) * kAlignElems;
        if (channels > kMaxStaticChannels) {
            throw std::length_error("AudioBuffer supports up to 64 channels");
        }
        storage_.resize(channels * stride_);
        for (size_t ch = 0; ch < channels; ++ch) {
            channelPtrs_[ch] = storage_.data() + ch * stride_;
        }
        for (size_t ch = channels; ch < kMaxStaticChannels; ++ch) {
            channelPtrs_[ch] = nullptr;
        }
    }

    void clear() noexcept { storage_.clear(); }

    void clearChannel(size_t ch) noexcept {
        if (ch < channelCount_ && frameCount_ > 0) {
            std::memset(channelPtrs_[ch], 0, frameCount_ * sizeof(T));
        }
    }

    void copyFromInterleaved(const T* interleaved, size_t channels, size_t frames) noexcept {
        if (!interleaved || channels == 0 || frames == 0) return;
        const size_t c = std::min(channels, channelCount_);
        const size_t n = std::min(frames, frameCount_);
        for (size_t i = 0; i < n; ++i) {
            for (size_t ch = 0; ch < c; ++ch) {
                channelPtrs_[ch][i] = interleaved[i * channels + ch];
            }
        }
    }

    void copyToInterleaved(T* interleaved, size_t channels, size_t frames) const noexcept {
        if (!interleaved || channels == 0 || frames == 0) return;
        const size_t c = std::min(channels, channelCount_);
        const size_t n = std::min(frames, frameCount_);
        for (size_t i = 0; i < n; ++i) {
            for (size_t ch = 0; ch < c; ++ch) {
                interleaved[i * channels + ch] = channelPtrs_[ch][i];
            }
            for (size_t ch = c; ch < channels; ++ch) {
                interleaved[i * channels + ch] = T{0};
            }
        }
    }

    void applyGain(T gain) noexcept {
        for (size_t ch = 0; ch < channelCount_; ++ch) {
            T* dst = channelPtrs_[ch];
            for (size_t i = 0; i < frameCount_; ++i) {
                dst[i] *= gain;
            }
        }
    }

    [[nodiscard]] T* channelData(size_t ch) noexcept { return (ch < channelCount_) ? channelPtrs_[ch] : nullptr; }
    [[nodiscard]] const T* channelData(size_t ch) const noexcept { return (ch < channelCount_) ? channelPtrs_[ch] : nullptr; }
    [[nodiscard]] T* const* channels() noexcept { return channelPtrs_.data(); }
    [[nodiscard]] const T* const* channels() const noexcept { return channelPtrs_.data(); }
    [[nodiscard]] size_t channelCount() const noexcept { return channelCount_; }
    [[nodiscard]] size_t frameCount() const noexcept { return frameCount_; }
    [[nodiscard]] bool empty() const noexcept { return channelCount_ == 0 || frameCount_ == 0; }

    [[nodiscard]] PlanarAudioView<T> planarView(size_t numFrames = 0) noexcept {
        const size_t n = (numFrames == 0 || numFrames > frameCount_) ? frameCount_ : numFrames;
        return PlanarAudioView<T>{channelPtrs_.data(), channelCount_, n};
    }

    [[nodiscard]] PlanarAudioView<const T> constPlanarView(size_t numFrames = 0) const noexcept {
        const size_t n = (numFrames == 0 || numFrames > frameCount_) ? frameCount_ : numFrames;
        return PlanarAudioView<const T>{channelPtrs_.data(), channelCount_, n};
    }

private:
    static constexpr size_t kMaxStaticChannels = 64;
    AlignedBuffer<T> storage_{};
    std::array<T*, kMaxStaticChannels> channelPtrs_{};
    size_t channelCount_ = 0;
    size_t frameCount_ = 0;
    size_t stride_ = 0;
};

/**
 * Wait-free Single-Producer Single-Consumer (SPSC) Ring Buffer for real-time audio streams.
 * Strictly zero heap allocations and zero mutexes during push/pop after configure().
 */
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324) // Cache-line padding is intentional for the SPSC indices.
#endif
template <typename T>
class SpscRingBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "SpscRingBuffer requires trivially copyable type");

public:
    SpscRingBuffer() = default;
    explicit SpscRingBuffer(size_t minCapacity) { configure(minCapacity); }

    bool configure(size_t minCapacity) {
        if (minCapacity == 0) return false;
        size_t cap = 2;
        while (cap < minCapacity + 1) {
            if (cap > (std::numeric_limits<size_t>::max() >> 1u)) {
                return false;
            }
            cap <<= 1u;
        }
        buffer_.resize(cap);
        mask_ = cap - 1;
        writePos_.store(0, std::memory_order_relaxed);
        readPos_.store(0, std::memory_order_relaxed);
        return true;
    }

    void reset() noexcept {
        writePos_.store(0, std::memory_order_relaxed);
        readPos_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] size_t capacity() const noexcept { return (mask_ > 0) ? mask_ : 0; }

    [[nodiscard]] size_t availableToRead() const noexcept {
        const size_t w = writePos_.load(std::memory_order_acquire);
        const size_t r = readPos_.load(std::memory_order_relaxed);
        return (w - r) & mask_;
    }

    [[nodiscard]] size_t availableToWrite() const noexcept {
        const size_t w = writePos_.load(std::memory_order_relaxed);
        const size_t r = readPos_.load(std::memory_order_acquire);
        return (r - w - 1) & mask_;
    }

    size_t push(const T* data, size_t count) noexcept {
        if (!data || count == 0 || mask_ == 0) return 0;
        const size_t w = writePos_.load(std::memory_order_relaxed);
        const size_t r = readPos_.load(std::memory_order_acquire);
        const size_t freeSpace = (r - w - 1) & mask_;
        const size_t toWrite = std::min(count, freeSpace);
        if (toWrite == 0) return 0;

        const size_t cap = mask_ + 1;
        const size_t firstPart = std::min(toWrite, cap - w);
        std::memcpy(buffer_.data() + w, data, firstPart * sizeof(T));
        if (toWrite > firstPart) {
            std::memcpy(buffer_.data(), data + firstPart, (toWrite - firstPart) * sizeof(T));
        }
        writePos_.store((w + toWrite) & mask_, std::memory_order_release);
        return toWrite;
    }

    size_t pop(T* out, size_t count) noexcept {
        if (!out || count == 0 || mask_ == 0) return 0;
        const size_t r = readPos_.load(std::memory_order_relaxed);
        const size_t w = writePos_.load(std::memory_order_acquire);
        const size_t avail = (w - r) & mask_;
        const size_t toRead = std::min(count, avail);
        if (toRead == 0) return 0;

        const size_t cap = mask_ + 1;
        const size_t firstPart = std::min(toRead, cap - r);
        std::memcpy(out, buffer_.data() + r, firstPart * sizeof(T));
        if (toRead > firstPart) {
            std::memcpy(out + firstPart, buffer_.data(), (toRead - firstPart) * sizeof(T));
        }
        readPos_.store((r + toRead) & mask_, std::memory_order_release);
        return toRead;
    }

private:
    AlignedBuffer<T> buffer_{};
    size_t mask_ = 0;
    alignas(64) std::atomic<size_t> writePos_{0};
    alignas(64) std::atomic<size_t> readPos_{0};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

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
