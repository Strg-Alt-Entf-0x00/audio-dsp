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

add_executable(audio-dsp-elite-tests
    test_elite_dsp.cpp
)
target_link_libraries(audio-dsp-elite-tests PRIVATE AudioDSP::audio-dsp)
target_include_directories(audio-dsp-elite-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(audio-dsp-elite-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(audio-dsp-elite-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME audio-dsp-elite-tests COMMAND audio-dsp-elite-tests)

add_executable(audio-dsp-fuzz-tests
    test_fuzz_edge_cases.cpp
)
target_link_libraries(audio-dsp-fuzz-tests PRIVATE AudioDSP::audio-dsp)
target_include_directories(audio-dsp-fuzz-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(audio-dsp-fuzz-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(audio-dsp-fuzz-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME audio-dsp-fuzz-tests COMMAND audio-dsp-fuzz-tests)

add_executable(audio-dsp-c-api-tests
    test_c_api.c
)
target_link_libraries(audio-dsp-c-api-tests PRIVATE AudioDSP::audio-dsp)
set_target_properties(audio-dsp-c-api-tests PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(audio-dsp-c-api-tests PRIVATE /W4 /WX)
else()
    target_compile_options(audio-dsp-c-api-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME audio-dsp-c-api-tests COMMAND audio-dsp-c-api-tests)

add_executable(audio-dsp-v03-spatial-tests
    test_v03_and_spatial.cpp
)
target_link_libraries(audio-dsp-v03-spatial-tests PRIVATE AudioDSP::audio-dsp)
target_include_directories(audio-dsp-v03-spatial-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(audio-dsp-v03-spatial-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(audio-dsp-v03-spatial-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME audio-dsp-v03-spatial-tests COMMAND audio-dsp-v03-spatial-tests)

if(WIN32 AND AUDIO_DSP_BUILD_SHARED)
    foreach(test_target IN ITEMS
        audio-dsp-tests
        audio-dsp-elite-tests
        audio-dsp-fuzz-tests
        audio-dsp-c-api-tests
        audio-dsp-v03-spatial-tests
    )
        add_custom_command(TARGET ${test_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:audio-dsp>"
                "$<TARGET_FILE_DIR:${test_target}>"
            VERBATIM
        )
    endforeach()
endif()
