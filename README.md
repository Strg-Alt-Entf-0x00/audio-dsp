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

- **Core, Multi-Channel Buffers & SIMD (`core.h`, `simd.h`, `delay_line.h`, `export.h`)**:
  - `ScopedNoDenormals` (hardware MXCSR FTZ/DAZ on x86/x64, FPCR FZ on ARM64).
  - 32-byte aligned `AlignedBuffer<T>`, `AudioBuffer<T>` (planar up to 64 channels with `ChannelLayout` metadata: Mono, Stereo, Quad, 5.1, 7.1, 5.1.2, 7.1.4, FOA/HOA 1–5), `PlanarAudioView`, `InterleavedAudioView`, `ProcessSpec`, wait-free `SpscRingBuffer<T>`, and lock-free `TripleBuffer<T>`.
  - `FractionalDelayLine` (Nearest, Linear, Hermite3, Lagrange3, 1st-order Thiran Allpass) and 16-tap stereo `MultitapDelay` with feedback and low-pass damping.
  - Runtime CPU feature detection (`cpuid`/`xgetbv` OSXSAVE on x86/x64, NEON on ARM64) dispatching SIMD kernels (`dotProduct`, `complexMac`, `fftButterflyStage`, `deinterleave`/`interleave`, etc.) with forced-level override for parity testing.
- **Spectral Engine & Scientific Analysis (`fft.h`, `stft.h`, `spectrum_analyzer.h`, `analysis.h`)**:
  - `FftEngine<float>` (runtime-dispatched AVX2+FMA / SSE2 / NEON butterfly stages) and `FftEngine<double>` (32–65,536 points, R2C/C2R packing, precomputed exact double twiddles, zero audio-thread allocations).
  - `StftFrameProcessor` with Hann, Sqrt-Hann, Hamming, 4-term Blackman-Harris, Kaiser, and Flat-Top windows plus COLA normalization.
  - `SpectrumAnalyzer` v2: single-FFT stereo Hermitian L+iR packing, configurable FFT size (256–8192), ISO 1/3-octave RTA, log-parabolic peak estimation, and stereo phase correlation.
  - `LevelMeter` (up to 64 channels Peak/Peak-Hold/RMS/Crest), `HilbertTransform` (8th-order squared Niemitalo polyphase allpass quadrature + envelope + SSB frequency shifter), `SpectralFeatureExtractor` (ZCR, Centroid, Bandwidth, Flatness, Rolloff, Flux, Crest), `DistortionAnalyzer` (THD, THD+N, SINAD, SNR, H2..H10 dBc), and `TransferFunctionAnalyzer` (Welch FRF magnitude/phase + coherence $\gamma^2$).
- **Filter Suite & Crossovers (`biquad_filter.h`, `crossover.h`)**:
  - `BiquadFilter`: double-precision `ZdfSvf` (topology-preserving ZDF SVF) and `MatchedAnalog` (zero-cramping matched analog-prototype biquads with exact boost/cut cancellation), including `AllPass` and `TiltShelf`.
  - `DcBlocker`, `ButterworthFilter` (even orders 2–12), and phase-coherent `LinkwitzRileyCrossover` (`LR2`, `LR4`, `LR8`, `LR12`).
- **Multirate Oversampling & Resampling (`resampler.h`)**:
  - `PolyphaseHalfbandIir2x` (exact Gauss AGM Jacobian elliptic allpass halfband pairs), `LinearPhaseHalfbandFir2x`, and `MultirateOversampler` (1x–16x in minimum-phase IIR or linear-phase FIR modes).
  - `SampleRateConverter`: arbitrary-ratio SIMD polyphase Kaiser-Sinc converter (`Fast`, `High`, `Mastering`).
- **Partitioned Convolution & Mastering EQ (`convolver.h`, `equalizer.h`)**:
  - `PartitionedConvolver`: zero-latency hybrid SIMD direct head FIR + `ConvolutionMode::Uniform` or `ConvolutionMode::NonUniform` (Gardner escalating power-of-two stages up to 8192) Overlap-Save FFT tail partitions (1–8 channels, stereo & planar).
  - `Equalizer` v2: 64-bit internal cascade bus, 10-band graphic + 16 parametric bands, AutoEq profiles, `ZeroLatencyZdf` / `ZeroLatencyMatched` / `NaturalPhase2x` / `LinearPhaseFir` phase modes, Stereo/M/S/L/R routing, per-band Dynamic EQ, Auto-Gain, and integrated True-Peak limiter.
- **Mastering Dynamics, ADAA Saturation, Loudness & Dither (`mastering_dsp.h`, `dynamics.h`, `nonlinear.h`, `loudness.h`, `dither.h`)**:
  - `TruePeakLimiter` v2: O(1) mirrored ring buffer, 8x SIMD Kaiser-Sinc ISP detector, smooth moving-average lookahead attack, dual-stage release, and `Transparent` / `Punchy` / `BroadcastStrict` profiles.
  - `Compressor` (Feed-Forward/Feed-Back, Peak/RMS, soft-knee, sidechain HPF, external sidechain ducking, 0–20 ms lookahead, downward & upward modes, stereo & N-channel planar), `NoiseGateExpander` (hysteresis + hold), `TransientShaper` (dual-envelope zero-latency attack/sustain shaper), and 3-band LR4 `MultibandDynamics`.
  - `Waveshaper`: 6 saturation curves (`HardClip`, `SoftClipCubic`, `Tanh`, `Arctan`, `TubeAsymmetric`, `TapeSaturation`) with exact closed-form 1st/2nd-order Antiderivative Antialiasing (`ADAA1`/`ADAA2`), optional 1x–16x oversampling, and post-saturation DC blocking.
  - `LoudnessMeter`: ITU-R BS.1770-5 / EBU R128 Momentary, Short-Term, gated Integrated LUFS, Loudness Range (LRA), 4x True-Peak dBTP, and stereo correlation (8–384 kHz).
  - `WordLengthReducer`: 8–24 bit quantization with RPDF, TPDF, and High-Pass TPDF dither plus 1st-order, 5th-order F-Weighted, and 9th-order E-Weighted Levinson-Durbin psychoacoustic noise shaping.
- **Spatial Audio, 3D Ambisonics, Binaural HRTF & FDN Reverb (`spatial.h`, `spatial_3d.h`, `binaural.h`, `reverb.h`)**:
  - `MidSideProcessor`, `BassMonoizer` (LR4), `ConstantPowerPanner`, and `HeadphoneCrossfeed` (Bauer/Linkwitz).
  - `SpatialSourceProcessor`: Right-Handed 3D coordinates (`+X` Right, `+Y` Up, `-Z` Forward; AmbiX azimuth 0 = Front, `+pi/2` = Left) with distance attenuation, cardioid/cone directivity, air absorption, and smooth fractional-delay Doppler.
  - `Ambisonics` & `AmbisonicRotator`: FOA & HOA Orders 1–5 (up to 36 channels, ACN, SN3D & N3D, Max-rE) with exact Ivanic-Ruedenberg 3D sound-field rotation.
  - `SpeakerPanner`, `SurroundTools`, `BassManager`: 2D/3D convex-hull VBAP, DBAP, regularized Ambisonic mode-matching decoder (Mono..7.1.4), ITU-R BS.775/BS.2051 downmixing, and LR4 LFE bass management.
  - `BinauralRenderer` & `HrtfDataset`: dependency-free in-memory HRIR dataset (with built-in analytical spherical-head Woodworth-Schlosberg ITD + Brown-Duda ILD + pinna model, plus clean adapter point for external SOFA loaders), ITD-decoupled spherical interpolation, and click-free head-tracking crossfade.
  - `Reverb`: 16-channel orthonormal Hadamard FDN with 4-stage allpass diffusion, 8-tap early reflections, calibrated frequency-dependent RT60 shelf damping, and quadrature LFO tail modulation.
- **Time-Stretching & Pitch-Shifting (`time_stretcher.h`, `pitch_shifter.h`)**:
  - `TimeStretcher`: SIMD-accelerated WSOLA (`TimeStretchMode::Wsola`) and Studio Polyphonic `TimeStretchMode::PhaseVocoderHpss` (Harmonic-Percussive median separation + Laroche-Dolson identity phase-locking + stereo coherence).
  - `PitchShifter`: ±24 semitone duration-preserving pitch shifting with optional real-cepstrum formant preservation.
- **C11 interface (`c_api.h`)**:
  - Opaque-handle C11 ABI covering Biquad, Equalizer, TruePeakLimiter, LoudnessMeter, SampleRateConverter, TimeStretcher, Compressor, TransientShaper, Waveshaper, PartitionedConvolver, PitchShifter, WordLengthReducer, Reverb, BinauralRenderer, LevelMeter, and Ambisonics for cross-compiler shared libraries (`-DAUDIO_DSP_BUILD_SHARED=ON`) and FFI (`Rust`, `C#`, `Swift`, `Python`, `Go`). For C++ shared-library consumers across different compiler/CRT versions, prefer the C11 ABI.

## Real-Time Safety Classification

| Tier | `RealtimeSafety` Enum | Guarantee in `process*()` | Modules |
| :--- | :--- | :--- | :--- |
| **Hard Real-Time** | `HardRealtime` | Zero heap allocations, zero locks, bounded O(N) time after `prepare()`/`configure()` | `BiquadFilter`, `Equalizer`, `TruePeakLimiter`, `Compressor`, `NoiseGateExpander`, `TransientShaper`, `MultibandDynamics`, `Waveshaper`, `PartitionedConvolver`, `FractionalDelayLine`, `MultitapDelay`, `FftEngine`, `LoudnessMeter`, `LevelMeter`, `HilbertTransform`, `SpectralFeatureExtractor`, `TransferFunctionAnalyzer`, `WordLengthReducer`, `MidSideProcessor`, `BassMonoizer`, `SpatialSourceProcessor`, `Ambisonics`, `AmbisonicRotator`, `SpeakerPanner`, `SurroundTools`, `BassManager`, `BinauralRenderer`, `Reverb`, `SpscRingBuffer` |
| **Soft Real-Time Streaming** | `SoftRealtimeStreaming` | Streaming queue/buffer growth possible on rate/speed changes; run on worker/streaming threads | `TimeStretcher`, `PitchShifter`, `SampleRateConverter` |
| **Offline / Control** | `OfflineOrControl` | Setup, coefficient design, IR loading, or batch analysis; never invoke inside an audio callback | `DistortionAnalyzer`, `HrtfDataset::createAnalyticalSphericalHead`, `loadImpulseResponse`, `configure()`/`prepare()` |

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
