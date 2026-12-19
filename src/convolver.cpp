#include <audio_dsp/convolver.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace audio_dsp {

bool PartitionedConvolver::loadImpulseResponse(
    const float* ir, size_t irLength, size_t channels, size_t partitionSize) {
    if (!ir || irLength == 0 || channels == 0 || channels > 8) {
        return false;
    }
    std::vector<std::vector<float>> perCh(channels, std::vector<float>(ir, ir + irLength));
    return loadMultiChannelImpulseResponse(perCh, partitionSize);
}

bool PartitionedConvolver::loadMultiChannelImpulseResponse(
    const std::vector<std::vector<float>>& channelIrs, size_t partitionSize) {
    if (channelIrs.empty() || channelIrs.size() > 8) {
        return false;
    }
    size_t maxLen = 0;
    for (const auto& ir : channelIrs) {
        maxLen = std::max(maxLen, ir.size());
    }
    if (maxLen == 0) {
        return false;
    }

    // Validate power-of-two partition size in [64, 2048]
    if (partitionSize < 64 || partitionSize > 2048 || (partitionSize & (partitionSize - 1)) != 0) {
        partitionSize = 256;
    }

    blockSize_ = partitionSize;
    fftSize_ = partitionSize * 2;
    if (!fft_.configure(fftSize_)) {
        return false;
    }
    numBins_ = fft_.numBins();
    irLength_ = maxLen;
    fftWs_.prepare(fftSize_);
    fftTimeScratch_.resize(fftSize_);
    accumRe_.resize(numBins_);
    accumIm_.resize(numBins_);

    const size_t tailLen = (maxLen > blockSize_) ? (maxLen - blockSize_) : 0;
    numTailPartitions_ = (tailLen + blockSize_ - 1) / blockSize_;

    channelStates_.clear();
    channelStates_.resize(channelIrs.size());

    for (size_t ch = 0; ch < channelIrs.size(); ++ch) {
        const auto& srcIr = channelIrs[ch];
        auto& st = channelStates_[ch];

        st.headIrRev.resize(blockSize_);
        st.headIrRev.clear();
        const size_t headCopy = std::min(blockSize_, srcIr.size());
        for (size_t i = 0; i < headCopy; ++i) {
            const float h = std::isfinite(srcIr[i]) ? std::clamp(srcIr[i], -1e6f, 1e6f) : 0.0f;
            // Reversed order so contiguous history [newest - blockSize_ + 1 .. newest] dots directly
            st.headIrRev[blockSize_ - 1 - i] = h;
        }
        st.headHist.resize(blockSize_ * 2);
        st.headHist.clear();
        st.headWritePos = 0;

        st.irPartRe.resize(numTailPartitions_);
        st.irPartIm.resize(numTailPartitions_);
        st.fdlRe.resize(numTailPartitions_);
        st.fdlIm.resize(numTailPartitions_);

        for (size_t p = 0; p < numTailPartitions_; ++p) {
            st.irPartRe[p].resize(numBins_);
            st.irPartIm[p].resize(numBins_);
            st.fdlRe[p].resize(numBins_);
            st.fdlIm[p].resize(numBins_);

            fftTimeScratch_.clear();
            const size_t irOffset = blockSize_ + p * blockSize_;
            if (irOffset < srcIr.size()) {
                const size_t nCopy = std::min(blockSize_, srcIr.size() - irOffset);
                for (size_t i = 0; i < nCopy; ++i) {
                    const float h = srcIr[irOffset + i];
                    fftTimeScratch_[i] = std::isfinite(h) ? std::clamp(h, -1e6f, 1e6f) : 0.0f;
                }
            }
            fft_.forwardReal(
                fftTimeScratch_.data(),
                st.irPartRe[p].data(),
                st.irPartIm[p].data(),
                fftWs_);
        }

        st.prevInputBlock.resize(blockSize_);
        st.curInputBlock.resize(blockSize_);
        st.tailOutBlock.resize(blockSize_);
        st.blockFill = 0;
        st.fdlHead = 0;
    }

    reset();
    return true;
}

void PartitionedConvolver::reset() noexcept {
    for (auto& st : channelStates_) {
        st.headHist.clear();
        st.headWritePos = 0;
        for (auto& r : st.fdlRe) r.clear();
        for (auto& im : st.fdlIm) im.clear();
        st.fdlHead = 0;
        st.prevInputBlock.clear();
        st.curInputBlock.clear();
        st.tailOutBlock.clear();
        st.blockFill = 0;
    }
}

void PartitionedConvolver::computeTailBlock(ChannelState& st) noexcept {
    if (numTailPartitions_ == 0) {
        st.tailOutBlock.clear();
        return;
    }

    // Overlap-Save input block: [prevInputBlock (B) | curInputBlock (B)]
    // Wait: we want tail output for samples [B .. 2B-1], which convolves with
    // h[B .. 2B-1] * x[0 .. B-1] + h[2B .. 3B-1] * x[-B .. -1] + ...!
    // Look carefully at Overlap-Save indexing!
    // If input FFT frame is [curInputBlock (length B), zeros (length B)] (Overlap-Add)
    // OR Overlap-Save: if X_k is FFT of [x_old (B), x_new (B)], then the SECOND half
    // [B .. 2B-1] of IFFT(X_k * H_p) equals linear convolution of x_new with h_p[0..B-1]
    // PLUS carry-over from x_old!
    // Specifically, for sample m in [0 .. B-1] of the NEXT output block (absolute index n = t0 + B + m):
    //   y_tail[t0 + B + m] = sum_{p=0}^{P-1} sum_{k=0}^{B-1} h_p[k] * x[t0 + B + m - (B + p*B + k)]
    //                      = sum_{p=0}^{P-1} sum_{k=0}^{B-1} h_p[k] * x[t0 - p*B + m - k]
    // Look at the argument x[t0 - p*B + m - k] for m in [0..B-1] and k in [0..B-1]:
    //   m - k ranges from -(B-1) to +(B-1)!
    //   So it needs BOTH block (p+1) [t0 - (p+1)*B .. t0 - p*B - 1] AND block p [t0 - p*B .. t0 - p*B + B - 1]!
    //   In Overlap-Save with block = [prevBlock (t0 - B .. t0 - 1), curBlock (t0 .. t0 + B - 1)]:
    //   The second half [B .. 2B-1] of circular convolution of [prevBlock, curBlock] with [h_0, 0]
    //   at index (B + m) is sum_{k=0}^{B-1} h_0[k] * input[B + m - k]
    //   where input[B + j] = curBlock[j] = x[t0 + j] and input[j] = prevBlock[j] = x[t0 - B + j]!
    //   Therefore input[B + m - k] = x[t0 + m - k] — EXACT MATCH!!
    std::memcpy(fftTimeScratch_.data(), st.prevInputBlock.data(), blockSize_ * sizeof(float));
    std::memcpy(fftTimeScratch_.data() + blockSize_, st.curInputBlock.data(), blockSize_ * sizeof(float));

    // Advance FDL slot and store current block's spectrum
    st.fdlHead = (st.fdlHead == 0) ? (numTailPartitions_ - 1) : (st.fdlHead - 1);
    fft_.forwardReal(
        fftTimeScratch_.data(),
        st.fdlRe[st.fdlHead].data(),
        st.fdlIm[st.fdlHead].data(),
        fftWs_);

    // Accumulate frequency-domain products across all tail partitions using SIMD
    accumRe_.clear();
    accumIm_.clear();
    for (size_t p = 0; p < numTailPartitions_; ++p) {
        const size_t fdlIdx = (st.fdlHead + p) % numTailPartitions_;
        simd::complexMulAccumulate(
            accumRe_.data(), accumIm_.data(),
            st.fdlRe[fdlIdx].data(), st.fdlIm[fdlIdx].data(),
            st.irPartRe[p].data(), st.irPartIm[p].data(),
            numBins_);
    }

    fft_.inverseReal(accumRe_.data(), accumIm_.data(), fftTimeScratch_.data(), fftWs_);

    // Valid linear convolution sits in the second half [blockSize_ .. 2*blockSize_ - 1]
    std::memcpy(st.tailOutBlock.data(), fftTimeScratch_.data() + blockSize_, blockSize_ * sizeof(float));

    // Shift curInputBlock -> prevInputBlock for next partition boundary
    std::memcpy(st.prevInputBlock.data(), st.curInputBlock.data(), blockSize_ * sizeof(float));
}

void PartitionedConvolver::processChannel(size_t channel, float* samples, size_t frameCount) noexcept {
    if (channel >= channelStates_.size() || !samples || frameCount == 0) {
        return;
    }

    ScopedNoDenormals noDenormals;
    auto& st = channelStates_[channel];
    const float* headIrRev = st.headIrRev.data();

    for (size_t i = 0; i < frameCount; ++i) {
        const float x = std::isfinite(samples[i]) ? std::clamp(samples[i], -1e6f, 1e6f) : 0.0f;

        // Write into double-mirrored circular history for contiguous SIMD dot product
        const size_t w = st.headWritePos;
        st.headHist[w] = x;
        st.headHist[w + blockSize_] = x;
        const float* histWindow = st.headHist.data() + w + 1;
        const float headOut = simd::dotProduct(histWindow, headIrRev, blockSize_);
        st.headWritePos = (w + 1 == blockSize_) ? 0 : (w + 1);

        // Add precomputed tail contribution (0 latency!) and accumulate current block
        const float tailOut = (numTailPartitions_ > 0) ? st.tailOutBlock[st.blockFill] : 0.0f;
        const float y = headOut + tailOut;
        samples[i] = std::isfinite(y) ? y : 0.0f;

        if (numTailPartitions_ > 0) {
            st.curInputBlock[st.blockFill] = x;
            ++st.blockFill;
            if (st.blockFill == blockSize_) {
                computeTailBlock(st);
                st.blockFill = 0;
            }
        }
    }
}

void PartitionedConvolver::processInterleavedStereo(float* interleavedSamples, size_t frameCount) noexcept {
    if (!interleavedSamples || frameCount == 0 || channelStates_.size() < 2) {
        return;
    }
    constexpr size_t kChunk = 512;
    alignas(32) float left[kChunk];
    alignas(32) float right[kChunk];
    size_t offset = 0;
    while (offset < frameCount) {
        const size_t n = std::min(kChunk, frameCount - offset);
        float* ptr = interleavedSamples + offset * 2;
        simd::deinterleaveStereo(ptr, left, right, n);
        processChannel(0, left, n);
        processChannel(1, right, n);
        simd::interleaveStereo(left, right, ptr, n);
        offset += n;
    }
}

} // namespace audio_dsp
