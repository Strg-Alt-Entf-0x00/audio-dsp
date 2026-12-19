#pragma once

/**
 * Platform, compiler, export, and alignment macros for audio-dsp.
 */

#if defined(_WIN32) || defined(__CYGWIN__)
    #define AUDIO_DSP_PLATFORM_WINDOWS 1
#elif defined(__APPLE__)
    #define AUDIO_DSP_PLATFORM_MACOS 1
#elif defined(__linux__)
    #define AUDIO_DSP_PLATFORM_LINUX 1
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #define AUDIO_DSP_ARCH_X64 1
    #define AUDIO_DSP_ARCH_X86_FAMILY 1
#elif defined(__i386__) || defined(_M_IX86)
    #define AUDIO_DSP_ARCH_X86 1
    #define AUDIO_DSP_ARCH_X86_FAMILY 1
#elif defined(__aarch64__) || defined(_M_ARM64)
    #define AUDIO_DSP_ARCH_ARM64 1
#endif

#if defined(AUDIO_DSP_SHARED)
    #if defined(AUDIO_DSP_PLATFORM_WINDOWS)
        #if defined(AUDIO_DSP_BUILDING) || defined(AUDIO_DSP_BUILDING_DLL)
            #define AUDIO_DSP_API __declspec(dllexport)
        #else
            #define AUDIO_DSP_API __declspec(dllimport)
        #endif
    #elif defined(__GNUC__) || defined(__clang__)
        #define AUDIO_DSP_API __attribute__((visibility("default")))
    #else
        #define AUDIO_DSP_API
    #endif
#else
    #define AUDIO_DSP_API
#endif

#if defined(_MSC_VER)
    #define AUDIO_DSP_RESTRICT __restrict
    #define AUDIO_DSP_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
    #define AUDIO_DSP_RESTRICT __restrict__
    #define AUDIO_DSP_FORCE_INLINE inline __attribute__((always_inline))
#else
    #define AUDIO_DSP_RESTRICT
    #define AUDIO_DSP_FORCE_INLINE inline
#endif

#define AUDIO_DSP_SIMD_ALIGNMENT 32
