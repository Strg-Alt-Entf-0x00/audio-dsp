# audio-dsp

[![Version](https://img.shields.io/badge/version-0.2.0-blue)](CMakeLists.txt)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
[![CI](https://github.com/Strg-Alt-Entf-0x00/audio-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/Strg-Alt-Entf-0x00/audio-dsp/actions/workflows/ci.yml)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=c%2B%2B)](CMakeLists.txt)

High-precision, cross-platform C++20 audio signal-processing and analysis
library with runtime SIMD dispatch (`Scalar`, `SSE2`, `AVX2+FMA`, `ARM64 NEON`)
and a C11 interface (`<audio_dsp/c_api.h>`).

Targets: **Windows (x86, x64, ARM64)**, **Linux (x64, ARM64)**, and **macOS (x64 + Apple Silicon ARM64 Universal)**.

## Architecture & Scope

`audio-dsp` is strictly a pure mathematical PCM DSP engine. File I/O, codecs,
OS audio drivers, GUIs, and plugin wrappers intentionally stay outside this library.

## Requirements

- CMake 3.21 or newer
- C++20 and C11 compilers (MSVC 2022+, GCC 11+, or Clang 14+ recommended)
- CMake's `Threads` package; no third-party runtime libraries

The project is at version 0.2.0; API and ABI compatibility are not guaranteed
across minor releases.

## Included Modules

- **Core & SIMD (`core.h`, `simd.h`, `export.h`)**:
  - `ScopedNoDenormals` (hardware MXCSR FTZ/DAZ on x86/x64, FPCR FZ on ARM64).
  - 32-byte aligned `AlignedBuffer<T>`, `PlanarAudioView`, `InterleavedAudioView`, lock-free `TripleBuffer<T>`.
  - Runtime CPU feature detection (`cpuid`/`xgetbv` OSXSAVE on x86/x64, NEON on ARM64) dispatching SIMD kernels with forced-level override for parity testing.
- **Spectral Engine (`fft.h`, `stft.h`, `spectrum_analyzer.h`)**:
  - `FftEngine<float>` and `FftEngine<double>` (32–65,536 points, R2C/C2R packing, precomputed exact double twiddles, zero audio-thread allocations).
  - `StftFrameProcessor` with Hann, Sqrt-Hann, Hamming, 4-term Blackman-Harris, Kaiser, and Flat-Top windows plus COLA normalization.
  - `SpectrumAnalyzer` v2: single-FFT stereo Hermitian L+iR packing, configurable FFT size (256–8192), ISO 1/3-octave RTA, log-parabolic peak estimation, and stereo phase correlation.
- **Filter Suite & Crossovers (`biquad_filter.h`, `crossover.h`)**:
  - `BiquadFilter`: double-precision `ZdfSvf` (topology-preserving ZDF SVF) and `MatchedAnalog` (zero-cramping matched analog-prototype biquads with exact boost/cut cancellation), including `AllPass` and `TiltShelf`.
  - `DcBlocker`, `ButterworthFilter` (even orders 2–12), and phase-coherent `LinkwitzRileyCrossover` (`LR2`, `LR4`, `LR8`, `LR12`).
- **Multirate Oversampling & Resampling (`resampler.h`)**:
  - `PolyphaseHalfbandIir2x` (exact Gauss AGM Jacobian elliptic allpass halfband pairs), `LinearPhaseHalfbandFir2x`, and `MultirateOversampler` (1x–16x in minimum-phase IIR or linear-phase FIR modes).
  - `SampleRateConverter`: arbitrary-ratio SIMD polyphase Kaiser-Sinc converter (`Fast`, `High`, `Mastering`).
- **Partitioned Convolution & Mastering EQ (`convolver.h`, `equalizer.h`)**:
  - `PartitionedConvolver`: zero-latency hybrid SIMD direct head FIR + uniform Overlap-Save FFT tail partitions (1–8 channels).
  - `Equalizer` v2: 64-bit internal cascade bus, 10-band graphic + 16 parametric bands, AutoEq profiles, `ZeroLatencyZdf` / `ZeroLatencyMatched` / `NaturalPhase2x` / `LinearPhaseFir` phase modes, Stereo/M/S/L/R routing, per-band Dynamic EQ, Auto-Gain, and integrated True-Peak limiter.
- **Mastering Dynamics, Loudness, Dither & Spatial (`mastering_dsp.h`, `dynamics.h`, `loudness.h`, `dither.h`, `spatial.h`)**:
  - `TruePeakLimiter` v2: O(1) mirrored ring buffer, 8x SIMD Kaiser-Sinc ISP detector, smooth moving-average lookahead attack, dual-stage release, and `Transparent` / `Punchy` / `BroadcastStrict` profiles.
  - `Compressor` (Feed-Forward/Feed-Back, Peak/RMS, soft-knee, sidechain HPF, stereo link, auto-makeup), `NoiseGateExpander` (hysteresis + hold), and 3-band LR4 `MultibandDynamics`.
  - `LoudnessMeter`: ITU-R BS.1770-5 / EBU R128 Momentary, Short-Term, gated Integrated LUFS, Loudness Range (LRA), 4x True-Peak dBTP, and stereo correlation (8–384 kHz).
  - `WordLengthReducer`: 8–24 bit quantization with RPDF, TPDF, and High-Pass TPDF dither plus 1st-order, 5th-order F-Weighted, and 9th-order E-Weighted Levinson-Durbin psychoacoustic noise shaping.
  - `MidSideProcessor`, `BassMonoizer` (LR4), `ConstantPowerPanner`, and `HeadphoneCrossfeed` (Bauer/Linkwitz acoustic ITD + head shadowing).
- **Time-Stretching & Pitch-Shifting (`time_stretcher.h`, `pitch_shifter.h`)**:
  - `TimeStretcher`: SIMD-accelerated WSOLA (`TimeStretchMode::Wsola`) and Studio Polyphonic `TimeStretchMode::PhaseVocoderHpss` (Harmonic-Percussive median separation + Laroche-Dolson identity phase-locking + stereo coherence).
  - `PitchShifter`: ±24 semitone duration-preserving pitch shifting with optional real-cepstrum formant preservation.
- **C11 interface (`c_api.h`)**:
  - Opaque-handle C interface for FFI (`Rust`, `C#`, `Swift`, `Python`, `Go`) and shared library builds (`-DAUDIO_DSP_BUILD_SHARED=ON`).

## Build, Test & Benchmarks

Use `build.ps1` for the canonical build and test workflow. On Linux and macOS,
run it with PowerShell 7 (`pwsh`) and Ninja available:

```powershell
# Windows x64 Release + tests
.\build.ps1

# Linux or macOS Release + tests
pwsh ./build.ps1 -Generator Ninja

# AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)
pwsh ./build.ps1 -Configuration ASAN -Generator Ninja

# ThreadSanitizer (GCC/Clang)
pwsh ./build.ps1 -Configuration TSAN -Generator Ninja
```

Install, package, and verify an independent installed-package consumer:

```powershell
.\build.ps1 -PackageTest
```

The CI workflow additionally builds native Linux ARM64, Win32, Windows ARM64,
and universal macOS targets. Windows ARM64 is cross-compiled; its tests run
only on a compatible ARM64 host.

## CMake Integration

```cmake
find_package(audio-dsp CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE AudioDSP::audio-dsp)
```

## License

PolyForm Noncommercial License 1.0.0. Commercial use requires separate
permission from the copyright holder. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The library has no third-party
runtime dependencies; it uses the platform thread library through CMake's
`Threads` package.
