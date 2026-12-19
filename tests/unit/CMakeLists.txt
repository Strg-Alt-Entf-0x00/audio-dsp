add_executable(audio-dsp-tests
    test_audio_dsp.cpp
)
target_link_libraries(audio-dsp-tests PRIVATE AudioDSP::audio-dsp)
target_include_directories(audio-dsp-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(audio-dsp-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(audio-dsp-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME audio-dsp-tests COMMAND audio-dsp-tests)
