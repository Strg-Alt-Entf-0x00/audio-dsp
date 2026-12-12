# Changelog

## 0.1.0

- Establish the standalone C++20 library and `AudioDSP::audio-dsp` CMake target.
- Provide biquad filtering, equalization/mastering, WSOLA time stretching, and
  FFT spectrum analysis.
- Add portable unit/concurrency tests, examples, installable CMake package
  metadata, and cross-platform CI configuration.
- Improve Auto-Gain peak detection and replace the limiter detector with
  oversampled windowed-sinc true-peak estimation.
- Preserve stereo spectrum energy when channels have opposite polarity.
