#include <audio_dsp/convolver.h>
#include <audio_dsp/simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace audio_dsp {

bool PartitionedConvolver::loadImpulseResponse(
    const float* ir,
    size_t irLength,
    size_t channels,
    size_t partitionSize,
    ConvolutionMode mode) {
    if (!ir || irLength == 0 || channels == 0 || channels > 8) {
        return false;
    }
    std::vector<std::vector<float>> perCh(channels, std::vector<float>(ir, ir + irLength));
    return loadMultiChannelImpulseResponse(perCh, partitionSize, mode);
}

bool PartitionedConvolver::loadMultiChannelImpulseResponse(
    const std::vector<std::vector<float>>& channelIrs,
    size_t partitionSize,
    ConvolutionMode mode) {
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

    if (partitionSize < 64 || partitionSize > 2048 || (partitionSize & (partitionSize - 1)) != 0) {
        partitionSize = 256;
    }

    blockSize_ = partitionSize;
    irLength_ = maxLen;
    mode_ = mode;
    stages_.clear();

    if (maxLen > blockSize_) {
        if (mode == ConvolutionMode::Uniform) {
            StagePlan plan{};
            plan.blockSize = blockSize_;
            plan.fftSize = blockSize_ * 2;
            plan.irOffset = blockSize_;
            const size_t tailLen = maxLen - blockSize_;
            plan.numPartitions = (tailLen + blockSize_ - 1) / blockSize_;
            if (!plan.fft.configure(plan.fftSize)) return false;
            plan.numBins = plan.fft.numBins();
            plan.fftWs.prepare(plan.fftSize);
            plan.fftTimeScratch.resize(plan.fftSize);
            plan.accumRe.resize(plan.numBins);
            plan.accumIm.resize(plan.numBins);
            stages_.push_back(std::move(plan));
        } else {
            // Gardner escalating power-of-two partitioning:
            // Direct head covers [0, B).
            // Stage 0 (M=B) covers [B, 2B), Stage 1 (M=2B) covers [2B, 4B), ...,
            // Final stage (M = min(16*B, 8192)) covers all remaining taps [M, maxLen).
            // Notice every stage starts at irOffset == M, guaranteeing exact 0-sample latency!
            constexpr size_t kMaxStageBlock = 8192;
            size_t curBlock = blockSize_;
            size_t curOffset = blockSize_;

            while (curOffset < maxLen) {
                const size_t nextBlock = curBlock * 2;
                const bool isLastStage = (nextBlock > kMaxStageBlock) ||
                                         (curOffset + curBlock >= maxLen);
                const size_t remaining = maxLen - curOffset;
                const size_t numParts = isLastStage
                    ? ((remaining + curBlock - 1) / curBlock)
                    : 1; // Exactly 1 partition takes [curBlock, 2*curBlock) so next starts at 2*curBlock

                StagePlan plan{};
                plan.blockSize = curBlock;
                plan.fftSize = curBlock * 2;
                plan.irOffset = curOffset;
                plan.numPartitions = numParts;
                if (!plan.fft.configure(plan.fftSize)) return false;
                plan.numBins = plan.fft.numBins();
                plan.fftWs.prepare(plan.fftSize);
                plan.fftTimeScratch.resize(plan.fftSize);
                plan.accumRe.resize(plan.numBins);
                plan.accumIm.resize(plan.numBins);
                stages_.push_back(std::move(plan));

                curOffset += numParts * curBlock;
                if (isLastStage) break;
                curBlock = nextBlock;
            }
        }
    }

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
            st.headIrRev[blockSize_ - 1 - i] = h;
        }
        st.headHist.resize(blockSize_ * 2);
        st.headHist.clear();
        st.headWritePos = 0;

        st.stages.resize(stages_.size());
        for (size_t s = 0; s < stages_.size(); ++s) {
            auto& plan = stages_[s];
            auto& sst = st.stages[s];

            sst.irPartRe.resize(plan.numPartitions);
            sst.irPartIm.resize(plan.numPartitions);
            sst.fdlRe.resize(plan.numPartitions);
            sst.fdlIm.resize(plan.numPartitions);

            for (size_t p = 0; p < plan.numPartitions; ++p) {
                sst.irPartRe[p].resize(plan.numBins);
                sst.irPartIm[p].resize(plan.numBins);
                sst.fdlRe[p].resize(plan.numBins);
                sst.fdlIm[p].resize(plan.numBins);

                plan.fftTimeScratch.clear();
                const size_t tapStart = plan.irOffset + p * plan.blockSize;
                if (tapStart < srcIr.size()) {
                    const size_t nCopy = std::min(plan.blockSize, srcIr.size() - tapStart);
                    for (size_t i = 0; i < nCopy; ++i) {
                        const float h = srcIr[tapStart + i];
                        plan.fftTimeScratch[i] = std::isfinite(h) ? std::clamp(h, -1e6f, 1e6f) : 0.0f;
                    }
                }
                plan.fft.forwardReal(
                    plan.fftTimeScratch.data(),
                    sst.irPartRe[p].data(),
                    sst.irPartIm[p].data(),
                    plan.fftWs);
            }

            sst.prevInputBlock.resize(plan.blockSize);
            sst.curInputBlock.resize(plan.blockSize);
            sst.tailOutBlock.resize(plan.blockSize);
            sst.blockFill = 0;
            sst.fdlHead = 0;
        }
    }

    reset();
    return true;
}

void PartitionedConvolver::reset() noexcept {
    for (auto& st : channelStates_) {
        st.headHist.clear();
        st.headWritePos = 0;
        for (auto& sst : st.stages) {
            for (auto& r : sst.fdlRe) r.clear();
            for (auto& im : sst.fdlIm) im.clear();
            sst.fdlHead = 0;
            sst.prevInputBlock.clear();
            sst.curInputBlock.clear();
            sst.tailOutBlock.clear();
            sst.blockFill = 0;
        }
    }
}

void PartitionedConvolver::computeStageBlock(StagePlan& plan, StageChannelState& sst) noexcept {
    if (plan.numPartitions == 0) {
        sst.tailOutBlock.clear();
        return;
    }

    const size_t M = plan.blockSize;
    std::memcpy(plan.fftTimeScratch.data(), sst.prevInputBlock.data(), M * sizeof(float));
    std::memcpy(plan.fftTimeScratch.data() + M, sst.curInputBlock.data(), M * sizeof(float));

    sst.fdlHead = (sst.fdlHead == 0) ? (plan.numPartitions - 1) : (sst.fdlHead - 1);
    plan.fft.forwardReal(
        plan.fftTimeScratch.data(),
        sst.fdlRe[sst.fdlHead].data(),
        sst.fdlIm[sst.fdlHead].data(),
        plan.fftWs);

    plan.accumRe.clear();
    plan.accumIm.clear();
    for (size_t p = 0; p < plan.numPartitions; ++p) {
        const size_t fdlIdx = (sst.fdlHead + p) % plan.numPartitions;
        simd::complexMulAccumulate(
            plan.accumRe.data(), plan.accumIm.data(),
            sst.fdlRe[fdlIdx].data(), sst.fdlIm[fdlIdx].data(),
            sst.irPartRe[p].data(), sst.irPartIm[p].data(),
            plan.numBins);
    }

    plan.fft.inverseReal(plan.accumRe.data(), plan.accumIm.data(), plan.fftTimeScratch.data(), plan.fftWs);
    std::memcpy(sst.tailOutBlock.data(), plan.fftTimeScratch.data() + M, M * sizeof(float));
    std::memcpy(sst.prevInputBlock.data(), sst.curInputBlock.data(), M * sizeof(float));
}

void PartitionedConvolver::processChannel(size_t channel, float* samples, size_t frameCount) noexcept {
    if (channel >= channelStates_.size() || !samples || frameCount == 0) {
        return;
    }

    ScopedNoDenormals noDenormals;
    auto& st = channelStates_[channel];
    const float* headIrRev = st.headIrRev.data();
    const size_t numStages = stages_.size();

    for (size_t i = 0; i < frameCount; ++i) {
        const float x = std::isfinite(samples[i]) ? std::clamp(samples[i], -1e6f, 1e6f) : 0.0f;

        const size_t w = st.headWritePos;
        st.headHist[w] = x;
        st.headHist[w + blockSize_] = x;
        const float* histWindow = st.headHist.data() + w + 1;
        float y = simd::dotProduct(histWindow, headIrRev, blockSize_);
        st.headWritePos = (w + 1 == blockSize_) ? 0 : (w + 1);

        for (size_t s = 0; s < numStages; ++s) {
            auto& plan = stages_[s];
            auto& sst = st.stages[s];
            y += sst.tailOutBlock[sst.blockFill];
            sst.curInputBlock[sst.blockFill] = x;
            ++sst.blockFill;
            if (sst.blockFill == plan.blockSize) {
                computeStageBlock(plan, sst);
                sst.blockFill = 0;
            }
        }

        samples[i] = std::isfinite(y) ? y : 0.0f;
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

void PartitionedConvolver::processPlanar(const PlanarAudioView<float>& view) noexcept {
    if (!view.valid()) return;
    const size_t chCount = std::min(view.channelCount, channelStates_.size());
    for (size_t ch = 0; ch < chCount; ++ch) {
        if (view.channels[ch]) {
            processChannel(ch, view.channels[ch], view.frameCount);
        }
    }
}

} // namespace audio_dsp
