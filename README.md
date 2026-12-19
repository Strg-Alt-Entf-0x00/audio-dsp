# audio-dsp

[![Version](https://img.shields.io/badge/version-0.1.0-blue)](CMakeLists.txt)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
[![CI](https://github.com/Strg-Alt-Entf-0x00/audio-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/Strg-Alt-Entf-0x00/audio-dsp/actions/workflows/ci.yml)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=c%2B%2B)](CMakeLists.txt)

Portable C++20 audio signal-processing and analysis components for
floating-point PCM data.

## Included modules

- `BiquadFilter`: double-precision topology-preserving state-variable filters,
  parameter smoothing, and analytical magnitude response.
- `Equalizer`: 10-band graphic EQ, up to 16 parametric bands, AutoEq text
  profiles, presets, optional 2x oversampling, gain compensation, and a
  true-peak limiter.
- `TimeStretcher`: streaming WSOLA tempo adjustment for 1–8 channel float PCM.
- `SpectrumAnalyzer`: radix-2 FFT, normalized logarithmic bands, and dominant
  frequency estimation with stereo power averaging that avoids opposite-phase
  cancellation.

The library processes caller-provided PCM data. It does not read or write audio
files, access audio devices, or provide general-purpose sample-rate conversion.
`TimeStretcher::flush()` emits the rounded duration implied by the input blocks
and their effective speeds. Very short residuals under 24 frames use linear
interpolation and therefore do not preserve pitch.

## Requirements

- CMake 3.21+
- A C++20 compiler (MSVC 2022, GCC 11+, or Clang 14+ recommended)
- CMake's `Threads` package

The public library target is `AudioDSP::audio-dsp`. Public headers are under
`<audio_dsp/...>` and the C++ namespace is `audio_dsp`.
No third-party runtime libraries are required.

## Build, test, and run the example

Use the PowerShell build script from the project root. It keeps generated build
files and timestamped logs separate from the source files.

```powershell
.\build.ps1
.\build.ps1 -Configuration Debug
```

The build script checks CMake's cached source and build paths before
configuration. If the project was moved, it removes only the stale generated
build directory so CMake can configure it at the new location.

Tests and examples are enabled by default for a top-level build and disabled
when included as a subdirectory.

GCC and Clang builds can run the sanitizer profiles through the same script:

```powershell
.\build.ps1 -Configuration ASAN -Generator Ninja
```

The concurrency stress tests can separately run under ThreadSanitizer on GCC or
Clang:

```powershell
.\build.ps1 -Configuration TSAN -Generator Ninja
```

The selected generator and a compatible GCC or Clang installation must be
available on `PATH` for these profiles.

## Install and verify the CMake package

Build and test the Release library, install its CMake package locally, and run
an independent consumer smoke test. The script also creates a ZIP package:

```powershell
.\build.ps1 -PackageTest
```

## Basic use

```cpp
#include <audio_dsp/audio_dsp.h>

audio_dsp::BiquadFilter filter;
filter.configure(audio_dsp::BiquadType::Peaking, 48000.0, 1000.0, 1.41, 3.0);
const float output = filter.processSample(input);
```

For stereo EQ, configure the processing sample rate before processing and pass
interleaved float frames:

```cpp
audio_dsp::Equalizer eq;
eq.setSampleRate(48000.0);
eq.setBandGain(5, 3.0f);
eq.setEnabled(true);
eq.processInterleavedStereo(interleavedStereo, frameCount);
```

`Equalizer::processInterleavedStereo` and `BiquadFilter::processSample` do not
allocate. Configure objects and update profiles from a control thread, not from
inside a device callback. `TimeStretcher::pushInterleaved` may grow its internal
buffers and is not a hard-real-time callback API. `SpectrumAnalyzer::computeBands`
allocates its returned vector; call it from a non-real-time analysis thread.
Concurrent `SpectrumAnalyzer::pushInterleaved` and analysis calls are
supported; reset only when the producer is stopped.

The streaming DSP objects are stateful and are designed for one processing
thread per instance. Control-thread methods are documented by their individual
class APIs; do not process the same instance concurrently from multiple audio
threads.

## EQ headroom and true-peak limiting

Equalizer Auto-Gain estimates the maximum combined filter response from 1 Hz
to 0.49 times the effective sample rate using a logarithmic sweep with
local-peak refinement. It includes the manual preamp, graphic EQ, enabled
parametric bands, and profile preamp, and is recalculated when the sample rate
or EQ settings change. This is frequency-response headroom compensation, not
a guarantee that arbitrary full-scale input cannot clip; use the limiter when
peak control is required.

The optional 2x EQ oversampler has a passband through 0.45 times the input
sample rate and a stopband beginning at 0.55 times that rate. Frequencies
between those edges are in the transition band; the oversampler is not a
general-purpose sample-rate converter.

`TruePeakLimiter` uses an 8x, 49-tap windowed-sinc sidechain detector, a linked
stereo gain envelope, and a 60 ms release. Its lookahead adds output latency:
at 48 kHz it is 72 frames (1.5 ms); at low rates it is at least 25 frames so
the interpolation filter can see the signal before the delayed output. The
limiter's interpolated estimate is covered by an independent 16x windowed-sinc
regression test; this is not a standards-certification claim.

## CMake integration

With an installed package:

```cmake
find_package(audio-dsp CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE AudioDSP::audio-dsp)
```

Or build the project as a subdirectory:

```cmake
add_subdirectory(path/to/audio-dsp)
target_link_libraries(your_app PRIVATE AudioDSP::audio-dsp)
```

## License

PolyForm Noncommercial License 1.0.0. Commercial use requires separate
permission from the copyright holder. For commercial licensing inquiries,
contact the project owner through the
[project's GitHub profile](https://github.com/Strg-Alt-Entf-0x00). See
[LICENSE](LICENSE) for the full terms.

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for dependency scope.
