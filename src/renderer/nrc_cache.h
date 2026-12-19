#pragma once

#include "platform/vk_context.h"
#include <array>
#include <cstdint>
#include <string>

namespace rnl {

struct NrcStats {
    bool enabled = false;
    bool fp8Supported = false;
    uint32_t stepCount = 0;
    uint32_t lastSampleCount = 0;
    float lastRelLoss = 0.0f;
    bool allWeightsFinite = true;
};

// NVIDIA Blackwell VK_NV_cooperative_vector Online Neural Radiance Cache:
// - 32-input bounded positional/surface features -> 64 -> 64 -> 4 (LeakyReLU + L2Relative)
// - FP32 master weights + Adam moments -> TrainingOptimal FP16 -> GPU InferencingOptimal FP16
class NrcCache {
public:
    static constexpr uint32_t kHiddenLayers = 2;
    static constexpr uint32_t kInputs = 32;
    static constexpr uint32_t kHidden = 64;
    static constexpr uint32_t kOutputs = 4;
    static constexpr uint32_t kTransitions = kHiddenLayers + 1;
    static constexpr uint32_t kMaxSamples = 16384;

    bool init(const VkContext& ctx, const std::string& shaderDir, std::string* err = nullptr);
    void shutdown(const VkContext& ctx);

    void resetWeights(const VkContext& ctx, uint32_t seed = 1337u);

    // Resets per-frame sample counter before Tier 3 RT pass emits new samples
    void prepareFrame(VkCommandBuffer cmd);

    // Runs csNrcTrain + csNrcAdam + vkCmdConvertCooperativeVectorMatrixNV (TrainingOptimal -> InferencingOptimal)
    void trainAndSyncInferWeights(const VkContext& ctx, VkCommandBuffer cmd, float learningRate = 0.002f, uint32_t frameSlot = 0u);

    // Reads latest loss/sample telemetry cleanly from host-mapped staging copy when requested
    NrcStats queryStats(const VkContext& ctx);

    bool isSupported() const { return supported_; }
    bool isFp8Supported() const { return fp8Supported_; }
    uint32_t stepCount() const { return stepCount_; }
    VkBuffer inferWeightsBuffer() const { return weightsInferBuf_.buffer; }
    VkBuffer inferWeightsFp8Buffer() const { return weightsInferFp8Buf_.buffer; }
    VkBuffer samplesBuffer() const { return samplesBuf_.buffer; }
    VkBuffer countersBuffer() const { return countersBuf_.buffer; }
    const std::array<uint32_t, kTransitions>& inferWeightOffsets() const { return inferWeightOffsets_; }
    const std::array<uint32_t, kTransitions>& inferBiasOffsets() const { return inferBiasOffsets_; }
    const std::array<uint32_t, kTransitions>& inferFp8WeightOffsets() const { return inferFp8WeightOffsets_; }
    const std::array<uint32_t, kTransitions>& inferFp8BiasOffsets() const { return inferFp8BiasOffsets_; }

private:
    struct LayerSizes {
        uint32_t inputs = 0;
        uint32_t outputs = 0;
        size_t hostWeightBytes = 0;
        size_t trainWeightBytes = 0;
        size_t inferWeightBytes = 0;
        size_t inferFp8WeightBytes = 0;
        size_t biasBytes = 0;
        uint32_t hostWeightOff = 0;
        uint32_t hostBiasOff = 0;
        uint32_t trainWeightOff = 0;
        uint32_t trainBiasOff = 0;
        uint32_t inferWeightOff = 0;
        uint32_t inferBiasOff = 0;
        uint32_t inferFp8WeightOff = 0;
        uint32_t inferFp8BiasOff = 0;
    };

    bool supported_ = false;
    bool fp8Supported_ = false;
    uint32_t stepCount_ = 0;
    size_t trainTotalBytes_ = 0;
    size_t inferTotalBytes_ = 0;
    size_t inferFp8TotalBytes_ = 0;
    uint32_t trainTotalHalfCount_ = 0;

    std::array<LayerSizes, kTransitions> layers_{};
    std::array<uint32_t, kTransitions> trainWeightOffsets_{};
    std::array<uint32_t, kTransitions> trainBiasOffsets_{};
    std::array<uint32_t, kTransitions> inferWeightOffsets_{};
    std::array<uint32_t, kTransitions> inferBiasOffsets_{};
    std::array<uint32_t, kTransitions> inferFp8WeightOffsets_{};
    std::array<uint32_t, kTransitions> inferFp8BiasOffsets_{};

    AllocatedBuffer weightsTrainBuf_;
    AllocatedBuffer gradsTrainBuf_;
    AllocatedBuffer weightsMasterFp32Buf_;
    AllocatedBuffer adamM1Buf_;
    AllocatedBuffer adamM2Buf_;
    AllocatedBuffer weightsInferBuf_;
    AllocatedBuffer weightsInferFp8Buf_;
    AllocatedBuffer samplesBuf_;
    AllocatedBuffer countersBuf_;
    AllocatedBuffer stepStateBuf_;
    AllocatedBuffer statsReadbackBuf_;
    AllocatedBuffer stepReadbackBuf_[2];
    bool slotHasTrained_[2] = {false, false};

    VkDescriptorSetLayout dslTrain_ = VK_NULL_HANDLE;
    VkPipelineLayout plTrain_ = VK_NULL_HANDLE;
    VkPipeline pipeTrain_ = VK_NULL_HANDLE;
    VkDescriptorPool dpTrain_ = VK_NULL_HANDLE;
    VkDescriptorSet dsTrain_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout dslAdam_ = VK_NULL_HANDLE;
    VkPipelineLayout plAdam_ = VK_NULL_HANDLE;
    VkPipeline pipeAdam_ = VK_NULL_HANDLE;
    VkDescriptorSet dsAdam_ = VK_NULL_HANDLE;
};

} // namespace rnl
