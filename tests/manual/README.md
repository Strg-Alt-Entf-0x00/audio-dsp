# Manual validation

The library has no audio-file or audio-device I/O, so a repository-owned
listening test would need to introduce an unrelated host or device dependency.
The portable unit suite therefore checks deterministic signal behavior,
frequency response, duration, pitch, limiter output, and concurrent analysis.

For a consuming application, additionally audition representative material
through its actual audio path when making subjective quality decisions. Check
tempo changes, stereo image, EQ transitions, and limiter artifacts at the
target sample rates and devices. This is an application-level check, not a
requirement for configuring or building this library.
