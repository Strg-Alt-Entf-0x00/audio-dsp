#include <audio_dsp/audio_dsp.h>

#include <array>
#include <cmath>
#include <numbers>

int main() {
    constexpr double sampleRateHz = 48000.0;
    constexpr double frequencyHz = 1000.0;
    constexpr std::size_t frameCount = 480;

    audio_dsp::BiquadFilter filter;
    filter.configure(audio_dsp::BiquadType::Peaking, sampleRateHz, frequencyHz, 1.41, 3.0);

    std::array<float, frameCount> mono{};
    for (std::size_t frame = 0; frame < frameCount; ++frame) {
        const double phase = 2.0 * std::numbers::pi * frequencyHz *
                             static_cast<double>(frame) / sampleRateHz;
        mono[frame] = filter.processSample(static_cast<float>(0.25 * std::sin(phase)));
    }

    for (const float sample : mono) {
        if (!std::isfinite(sample)) {
            return 1;
        }
    }
    return 0;
}
