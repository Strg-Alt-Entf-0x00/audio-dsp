cmake_minimum_required(VERSION 3.21)
project(audio_dsp_package_consumer LANGUAGES CXX)

enable_testing()
find_package(audio-dsp 0.1 CONFIG REQUIRED)

add_executable(audio-dsp-package-consumer main.cpp)
target_link_libraries(audio-dsp-package-consumer PRIVATE AudioDSP::audio-dsp)
add_test(NAME installed-package-smoke COMMAND audio-dsp-package-consumer)
