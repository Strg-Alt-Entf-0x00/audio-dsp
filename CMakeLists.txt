cmake_minimum_required(VERSION 3.21)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "In-source builds are not supported. Use a separate build directory.")
endif()

project(audio-dsp
    VERSION 0.2.0
    DESCRIPTION "High-precision cross-platform C++20 audio DSP library with runtime SIMD dispatch"
    LANGUAGES CXX C
)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

option(AUDIO_DSP_BUILD_SHARED "Build audio-dsp as a shared library" OFF)
option(AUDIO_DSP_BUILD_TESTS "Build audio-dsp tests" ${PROJECT_IS_TOP_LEVEL})
option(AUDIO_DSP_BUILD_EXAMPLES "Build audio-dsp examples" ${PROJECT_IS_TOP_LEVEL})
option(AUDIO_DSP_BUILD_BENCHMARKS "Build audio-dsp benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(AUDIO_DSP_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(AUDIO_DSP_ENABLE_THREAD_SANITIZER "Enable ThreadSanitizer" OFF)

if(AUDIO_DSP_ENABLE_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        message(FATAL_ERROR "AUDIO_DSP_ENABLE_SANITIZERS requires GCC or Clang.")
    endif()
    if(AUDIO_DSP_ENABLE_THREAD_SANITIZER)
        message(FATAL_ERROR "Address/UndefinedBehaviorSanitizer and ThreadSanitizer cannot be enabled together.")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

if(AUDIO_DSP_ENABLE_THREAD_SANITIZER)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "AUDIO_DSP_ENABLE_THREAD_SANITIZER requires GCC or Clang.")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

set(AUDIO_DSP_HEADERS
    include/audio_dsp/analysis.h
    include/audio_dsp/audio_dsp.h
    include/audio_dsp/binaural.h
    include/audio_dsp/biquad_filter.h
    include/audio_dsp/c_api.h
    include/audio_dsp/convolver.h
    include/audio_dsp/core.h
    include/audio_dsp/crossover.h
    include/audio_dsp/delay_line.h
    include/audio_dsp/dither.h
    include/audio_dsp/dynamics.h
    include/audio_dsp/equalizer.h
    include/audio_dsp/export.h
    include/audio_dsp/fft.h
    include/audio_dsp/loudness.h
    include/audio_dsp/mastering_dsp.h
    include/audio_dsp/nonlinear.h
    include/audio_dsp/pitch_shifter.h
    include/audio_dsp/resampler.h
    include/audio_dsp/reverb.h
    include/audio_dsp/simd.h
    include/audio_dsp/spatial.h
    include/audio_dsp/spatial_3d.h
    include/audio_dsp/spectrum_analyzer.h
    include/audio_dsp/stft.h
    include/audio_dsp/time_stretcher.h
)

set(AUDIO_DSP_SOURCES
    src/analysis.cpp
    src/binaural.cpp
    src/biquad_filter.cpp
    src/c_api.cpp
    src/convolver.cpp
    src/crossover.cpp
    src/delay_line.cpp
    src/dither.cpp
    src/dynamics.cpp
    src/equalizer.cpp
    src/fft.cpp
    src/loudness.cpp
    src/mastering_dsp.cpp
    src/nonlinear.cpp
    src/pitch_shifter.cpp
    src/resampler.cpp
    src/reverb.cpp
    src/simd.cpp
    src/simd_avx2.cpp
    src/spatial.cpp
    src/spatial_3d.cpp
    src/spectrum_analyzer.cpp
    src/stft.cpp
    src/time_stretcher.cpp
)

if(AUDIO_DSP_BUILD_SHARED)
    add_library(audio-dsp SHARED ${AUDIO_DSP_HEADERS} ${AUDIO_DSP_SOURCES})
    target_compile_definitions(audio-dsp
        PRIVATE AUDIO_DSP_BUILDING
        PUBLIC AUDIO_DSP_SHARED
    )
else()
    add_library(audio-dsp STATIC ${AUDIO_DSP_HEADERS} ${AUDIO_DSP_SOURCES})
endif()
add_library(AudioDSP::audio-dsp ALIAS audio-dsp)

target_compile_features(audio-dsp PUBLIC cxx_std_20)
target_include_directories(audio-dsp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(audio-dsp PUBLIC Threads::Threads)
set_target_properties(audio-dsp PROPERTIES
    EXPORT_NAME audio-dsp
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

if(MSVC)
    target_compile_options(audio-dsp PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    if(AUDIO_DSP_BUILD_SHARED)
        # Exported C++ classes own STL-backed members; suppress MSVC's DLL-interface warning.
        target_compile_options(audio-dsp PUBLIC /wd4251)
    endif()
    # Enable /arch:AVX2 ONLY for the runtime-dispatched AVX2 translation unit on x86/x64 MSVC targets.
    set(_adsp_msvc_arch "${CMAKE_GENERATOR_PLATFORM}")
    if(NOT _adsp_msvc_arch)
        set(_adsp_msvc_arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    string(TOLOWER "${_adsp_msvc_arch}" _adsp_msvc_arch_lower)
    if(_adsp_msvc_arch_lower MATCHES "^(x64|amd64|x86_64|win32|x86|i686|i386)$")
        set_source_files_properties(src/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
else()
    target_compile_options(audio-dsp PRIVATE -Wall -Wextra -Wpedantic -Werror)
    # Note: on GCC/Clang, src/simd_avx2.cpp uses function-level __attribute__((target("avx2,fma")))
    # gated by #if defined(__x86_64__) || defined(__i386__), which works cleanly even for
    # macOS Universal (x86_64;arm64) single-invocation builds without passing -mavx2 to ARM64!
endif()

if(AUDIO_DSP_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(AUDIO_DSP_BUILD_EXAMPLES)
    add_executable(audio-dsp-basic examples/basic_usage.cpp)
    target_link_libraries(audio-dsp-basic PRIVATE AudioDSP::audio-dsp)
    if(MSVC)
        target_compile_options(audio-dsp-basic PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(audio-dsp-basic PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

if(AUDIO_DSP_BUILD_BENCHMARKS)
    add_executable(audio-dsp-benchmarks benchmarks/benchmark_dsp.cpp)
    target_link_libraries(audio-dsp-benchmarks PRIVATE AudioDSP::audio-dsp)
    if(MSVC)
        target_compile_options(audio-dsp-benchmarks PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(audio-dsp-benchmarks PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

install(TARGETS audio-dsp
    EXPORT audio-dsp-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Runtime
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT Development
)
install(FILES LICENSE README.md CHANGELOG.md THIRD_PARTY_NOTICES.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/audio-dsp"
    COMPONENT Documentation
)

install(EXPORT audio-dsp-targets
    FILE audio-dsp-targets.cmake
    NAMESPACE AudioDSP::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/audio-dsp"
    COMPONENT Development
)

configure_package_config_file(
    cmake/audio-dsp-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/audio-dsp-config.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/audio-dsp"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/audio-dsp-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/audio-dsp-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/audio-dsp-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/audio-dsp"
    COMPONENT Development
)

set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
set(CPACK_PACKAGE_VENDOR "Strg-Alt-Entf-0x00")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "${PROJECT_DESCRIPTION}")
set(CPACK_PACKAGE_FILE_NAME "${PROJECT_NAME}-${PROJECT_VERSION}")
set(CPACK_GENERATOR "ZIP")
include(CPack)

message(STATUS "audio-dsp ${PROJECT_VERSION}: shared=${AUDIO_DSP_BUILD_SHARED}, tests=${AUDIO_DSP_BUILD_TESTS}, examples=${AUDIO_DSP_BUILD_EXAMPLES}, benchmarks=${AUDIO_DSP_BUILD_BENCHMARKS}")
