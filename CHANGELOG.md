# Changelog

## Unreleased

### Added

- **Multi-Channel Core & Delay Primitives (`core.h`, `delay_line.h`)**: Added `RealtimeSafety` tiers, `ChannelLayout` (Mono..7.1.4 & Ambisonics Orders 1–5), `ProcessSpec`, owning 32-byte-aligned planar `AudioBuffer<T>` (up to 64 channels), wait-free cache-line-padded `SpscRingBuffer<T>`, `FractionalDelayLine` (Nearest, Linear, Hermite3, Lagrange3, Thiran1 Allpass), and 16-tap stereo `MultitapDelay`.
- **SIMD-Vectorized FFT & N-Channel Layout Conversion (`simd.h`, `fft.h`)**: Added runtime-dispatched AVX2+FMA / SSE2 / ARM64 NEON / Scalar `fftButterflyStage` kernels powering `FftEngine<float>` and generic N-channel `deinterleave`/`interleave` utilities.
- **Scientific Audio Analysis Suite (`analysis.h`)**: Added multi-channel `LevelMeter` (Peak/PeakHold/RMS/Crest), 8th-order polyphase `HilbertTransform` (analytic signal, envelope, SSB frequency shift), `SpectralFeatureExtractor` (ZCR, Centroid, Bandwidth, Flatness, Rolloff, Flux, Crest), `DistortionAnalyzer` (THD, THD+N, SINAD, SNR, H2..H10 dBc), and Welch `TransferFunctionAnalyzer` (FRF magnitude/phase + coherence).
- **ADAA Antialiased Saturation & Dynamics v2 (`nonlinear.h`, `dynamics.h`)**: Added `Waveshaper` with 6 curves, exact closed-form `ADAA1`/`ADAA2`, 1x–16x oversampling, and DC blocking; upgraded `Compressor` with external sidechain ducking, 0–20 ms lookahead, upward compression, and N-channel planar processing; added zero-latency dual-envelope `TransientShaper`.
- **Non-Uniform Gardner Partitioned Convolution (`convolver.h`)**: Added `ConvolutionMode::NonUniform` escalating power-of-two FFT stages (zero algorithmic latency) and multi-channel `processPlanar()`.
- **3D Spatial Audio, HOA Ambisonics, Binaural HRTF & FDN Reverb (`spatial_3d.h`, `binaural.h`, `reverb.h`)**: Added Right-Handed 3D math (`Vec3`, `Quat`), `SpatialSourceProcessor` (distance, directivity, air absorption, Doppler), `Ambisonics` & `AmbisonicRotator` (Orders 1–5, ACN, SN3D/N3D, Max-rE, exact Ivanic-Ruedenberg rotation), `SpeakerPanner` (2D/3D VBAP, DBAP, Ambisonic mode-matching decoder), `SurroundTools::downmix()`, `BassManager`, `BinauralRenderer` (ITD-decoupled spherical HRIR interpolation + analytical spherical-head HRTF), and 16-channel orthonormal Hadamard FDN `Reverb`.
- **Expanded C11 ABI (`c_api.h`)**: Exposed opaque C11 handles for Compressor, TransientShaper, Waveshaper, PartitionedConvolver, PitchShifter, WordLengthReducer, Reverb, BinauralRenderer, LevelMeter, and Ambisonics.

### Fixed

- Preserve precision in SIMD test references and reject overflowing aligned-buffer sizes.
- Save and restore the prior MSVC ARM64 floating-point denormal mode.
- Export explicit FFT template instantiations correctly in shared MSVC builds.
- Keep intentional SPSC cache-line padding compatible with MSVC `/WX` builds.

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
