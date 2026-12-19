# Changelog

## Unreleased

### Fixed

- Preserve precision in SIMD test references and reject overflowing aligned-buffer sizes.
- Save and restore the prior MSVC ARM64 floating-point denormal mode.
- Export explicit FFT template instantiations correctly in shared MSVC builds.

### Changed

- Keep generated CMake build outputs in the ignored build directory.
- Validate the Windows shared-library build, C API tests, and installed consumer in CI.
- Use the canonical build script in README instructions instead of optional CMake presets.

## 0.2.0

### Added

- **Core & Runtime SIMD (`export.h`, `core.h`, `simd.h`)**: Cross-platform architecture detection (Windows x86/x64/ARM64, Linux x64/ARM64, macOS x64/ARM64), hardware `ScopedNoDenormals` (FTZ/DAZ), aligned buffers, `TripleBuffer<T>`, and runtime-dispatched Scalar / SSE2 / AVX2+FMA / ARM64 NEON kernels.
- **Clean-Room Spectral Engine (`fft.h`, `stft.h`)**: Dual-precision `FftEngine<float>` / `FftEngine<double>` (32–65,536 points, R2C/C2R) and COLA-normalized `StftFrameProcessor` with 6 studio window families.
- **Zero-Cramping Filters & Crossovers (`biquad_filter.h`, `crossover.h`)**: Added `FilterTopology::MatchedAnalog` (exact high-frequency matching without oversampling), `AllPass` & `TiltShelf` modes, `DcBlocker`, `ButterworthFilter` (orders 2–12), and `LinkwitzRileyCrossover` (`LR2`/`LR4`/`LR8`/`LR12`).
- **Multirate Oversampling & Arbitrary SRC (`resampler.h`)**: Exact Gauss-AGM `PolyphaseHalfbandIir2x`, `LinearPhaseHalfbandFir2x`, 1x–16x `MultirateOversampler`, and SIMD polyphase Kaiser-Sinc `SampleRateConverter` (`Fast`/`High`/`Mastering`).
- **Zero-Latency Partitioned Convolution (`convolver.h`)**: Hybrid SIMD direct-head + uniform Overlap-Save FFT tail convolver (1–8 channels).
- **Mastering Dynamics, Loudness, Dither & Spatial (`dynamics.h`, `loudness.h`, `dither.h`, `spatial.h`)**: `Compressor`, `NoiseGateExpander`, 3-band LR4 `MultibandDynamics`, ITU-R BS.1770-5 / EBU R128 `LoudnessMeter`, `WordLengthReducer` (TPDF/HP-TPDF + Levinson-Durbin F/E-weighted noise shaping), `MidSideProcessor`, `BassMonoizer`, `ConstantPowerPanner`, and `HeadphoneCrossfeed`.
- **Studio Time-Stretching & Pitch-Shifting (`time_stretcher.h`, `pitch_shifter.h`)**: Added `TimeStretchMode::PhaseVocoderHpss` (HPSS + Laroche-Dolson identity phase-locking) and `PitchShifter` (±24 semitones with optional cepstral formant preservation).
- **C11 Interface & Cross-Platform Tooling (`c_api.h`, CI)**: Shared-library support, C11 bindings, an extended GitHub Actions matrix (Windows x64/x86/ARM64, Linux GCC/Clang/ASAN/TSAN, macOS Universal), numerical regression tests, deterministic edge-case tests, and throughput benchmarks.

### Changed

- **Equalizer v2**: Upgraded internal signal path to 64-bit double precision, hardened ARM64/x86 lock-free snapshot memory ordering (`seq_cst`), added `LinearPhaseFir` & `ZeroLatencyMatched` modes, M/S/L/R band routing, and per-band Dynamic EQ.
- **TruePeakLimiter v2**: Upgraded to O(1) mirrored ring buffers, SIMD Kaiser-Sinc 8x ISP detection, smooth moving-average lookahead attack, dual-stage program-dependent release, and `Transparent`/`Punchy`/`BroadcastStrict` styles.
- **SpectrumAnalyzer v2**: Upgraded to single-FFT Hermitian stereo packing (2x throughput), configurable FFT size (256–8192), ISO 1/3-octave RTA, and stereo phase correlation.
- **TimeStretcher WSOLA**: Accelerated NCC lag search via runtime-dispatched SIMD kernels while preserving the v0.1.0 API and duration behavior.

## 0.1.0

- Establish the standalone C++20 library and `AudioDSP::audio-dsp` CMake target.
- Provide biquad filtering, equalization/mastering, WSOLA time stretching, and FFT spectrum analysis.
- Add portable unit/concurrency tests, examples, and installable CMake package metadata.
