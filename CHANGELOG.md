# Changelog

## Unreleased

### Changed

- Organize automated C++ tests under `tests/unit/` and validate the installed
  package with an independent consumer.
- Add cross-platform CI coverage for the canonical build, tests, installation,
  consumer check, and ZIP package.

### Fixed

- WSOLA flush now returns the rounded duration implied by input frames and
  effective speeds, including short clips and blocks whose speed changes
  between pushes.

## 0.1.0

- Establish the standalone C++20 library and `AudioDSP::audio-dsp` CMake target.
- Provide biquad filtering, equalization/mastering, WSOLA time stretching, and
  FFT spectrum analysis.
- Add portable unit/concurrency tests, examples, installable CMake package
  metadata.
- Improve Auto-Gain peak detection and replace the limiter detector with
  oversampled windowed-sinc true-peak estimation.
- Preserve stereo spectrum energy when channels have opposite polarity.
