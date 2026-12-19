#include <audio_dsp/audio_dsp.h>

#include <cmath>

int main() {
    audio_dsp::Equalizer equalizer;
    equalizer.setSampleRate(48000.0);
    equalizer.setEnabled(false);

    float stereoFrame[] = {0.25f, -0.25f};
    equalizer.processInterleavedStereo(stereoFrame, 1);
    return std::isfinite(stereoFrame[0]) && std::isfinite(stereoFrame[1]) ? 0 : 1;
}
