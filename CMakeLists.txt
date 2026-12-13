cmake_minimum_required(VERSION 3.21)

project(audio-dsp
    VERSION 0.1.0
    DESCRIPTION "Portable C++20 real-time audio DSP building blocks"
    LANGUAGES CXX
)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

option(AUDIO_DSP_BUILD_TESTS "Build audio-dsp tests" ${PROJECT_IS_TOP_LEVEL})
option(AUDIO_DSP_BUILD_EXAMPLES "Build audio-dsp examples" ${PROJECT_IS_TOP_LEVEL})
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

add_library(audio-dsp STATIC
    include/audio_dsp/audio_dsp.h
    include/audio_dsp/biquad_filter.h
    include/audio_dsp/equalizer.h
    include/audio_dsp/mastering_dsp.h
    include/audio_dsp/spectrum_analyzer.h
    include/audio_dsp/time_stretcher.h
    src/biquad_filter.cpp
    src/equalizer.cpp
    src/mastering_dsp.cpp
    src/spectrum_analyzer.cpp
    src/time_stretcher.cpp
)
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
)

if(MSVC)
    target_compile_options(audio-dsp PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(audio-dsp PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(AUDIO_DSP_BUILD_TESTS AND BUILD_TESTING)
    add_executable(audio-dsp-tests
        tests/test_audio_dsp.cpp
    )
    target_link_libraries(audio-dsp-tests PRIVATE AudioDSP::audio-dsp)
    target_include_directories(audio-dsp-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    if(MSVC)
        target_compile_options(audio-dsp-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(audio-dsp-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME audio-dsp-tests COMMAND audio-dsp-tests)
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

message(STATUS "audio-dsp ${PROJECT_VERSION}: tests=${AUDIO_DSP_BUILD_TESTS}, examples=${AUDIO_DSP_BUILD_EXAMPLES}")
