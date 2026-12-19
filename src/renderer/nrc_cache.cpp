#include "renderer/nrc_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace rnl {

namespace {

uint16_t float32ToFp16Bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float fp16BitsToFloat32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fBits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            fBits = sign;
        } else {
            float v = std::ldexp(float(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        fBits = sign | 0x7F800000u | (mant << 13);
    } else {
        fBits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fBits, 4);
    return out;
}

std::vector<uint32_t> loadSpvWords(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> w(sz / 4);
    ifs.read(reinterpret_cast<char*>(w.data()), sz);
    return w;
}

size_t alignTo64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

struct NrcTrainPush {
    uint32_t weightOffsets[4];
    uint32_t biasOffsets[4];
    uint32_t maxSamples;
    float learningRate;
    float currentStep;
    uint32_t totalHalfParams;
};

struct NrcCountersCpu {
    uint32_t sampleCount;
    uint32_t lossFixedSum;
    float lossSum;
    uint32_t lossCount;
};

} // namespace

bool NrcCache::init(const VkContext& ctx, const std::string& shaderDir, std::string* err) {
    constexpr VkShaderStageFlags kReqStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    if (!ctx.caps.hasCoopVec || !ctx.caps.hasCoopVecTraining ||
        (ctx.caps.coopVecProps.cooperativeVectorSupportedStages & kReqStages) != kReqStages) {
        supported_ = false;
        return true; // Non-fatal if device lacks CoopVec
    }

    auto fail = [&](const char* msg) {
        if (err && msg) *err = msg;
        shutdown(ctx);
        return false;
    };

    auto pfnConvert = vkConvertCooperativeVectorMatrixNV
        ? vkConvertCooperativeVectorMatrixNV
        : reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(vkGetDeviceProcAddr(ctx.device, "vkConvertCooperativeVectorMatrixNV"));
    if (!pfnConvert) {
        supported_ = false;
        return true;
    }

    // Query hardware byte sizes for Host RowMajor -> TrainingOptimal -> InferencingOptimal (FP16 & optional FP8 E4M3)
    size_t hostOff = 0, trainOff = 0, inferOff = 0, inferFp8Off = 0;
    bool fp8Ok = ctx.caps.hasCoopVecFp8;
    for (uint32_t l = 0; l < kTransitions; ++l) {
        LayerSizes& ls = layers_[l];
        ls.inputs = (l == 0) ? kInputs : kHidden;
        ls.outputs = (l == kTransitions - 1) ? kOutputs : kHidden;
        ls.hostWeightBytes = size_t(ls.inputs) * ls.outputs * sizeof(uint16_t);
        ls.biasBytes = size_t(ls.outputs) * sizeof(uint16_t);

        auto queryMatrixSz = [&](VkCooperativeVectorMatrixLayoutNV dstLayout, VkComponentTypeKHR dstComp) -> size_t {
            size_t sz = 0;
            VkConvertCooperativeVectorMatrixInfoNV ci{VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            ci.srcSize = ls.hostWeightBytes;
            ci.srcData.hostAddress = nullptr;
            ci.pDstSize = &sz;
            ci.dstData.hostAddress = nullptr;
            ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.dstComponentType = dstComp;
            ci.numRows = ls.outputs;
            ci.numColumns = ls.inputs;
            ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
            ci.srcStride = ls.inputs * sizeof(uint16_t);
            ci.dstLayout = dstLayout;
            ci.dstStride = 0;
            if (pfnConvert(ctx.device, &ci) != VK_SUCCESS || sz == 0) return 0;
            return sz;
        };

        ls.trainWeightBytes = queryMatrixSz(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT16_KHR);
        ls.inferWeightBytes = queryMatrixSz(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT16_KHR);
        if (ls.trainWeightBytes == 0 || ls.inferWeightBytes == 0) {
            if (err) *err = "vkConvertCooperativeVectorMatrixNV size query failed";
            return false;
        }
        if (fp8Ok) {
            ls.inferFp8WeightBytes = queryMatrixSz(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT_E4M3_NV);
            if (ls.inferFp8WeightBytes == 0) {
                fp8Ok = false;
            }
        }

        hostOff = alignTo64(hostOff);
        ls.hostWeightOff = uint32_t(hostOff);
        hostOff += ls.hostWeightBytes;
        hostOff = alignTo64(hostOff);
        ls.hostBiasOff = uint32_t(hostOff);
        hostOff += ls.biasBytes;

        trainOff = alignTo64(trainOff);
        ls.trainWeightOff = uint32_t(trainOff);
        trainOff += ls.trainWeightBytes;
        trainOff = alignTo64(trainOff);
        ls.trainBiasOff = uint32_t(trainOff);
        trainOff += ls.biasBytes;

        inferOff = alignTo64(inferOff);
        ls.inferWeightOff = uint32_t(inferOff);
        inferOff += ls.inferWeightBytes;
        inferOff = alignTo64(inferOff);
        ls.inferBiasOff = uint32_t(inferOff);
        inferOff += ls.biasBytes;

        if (fp8Ok) {
            inferFp8Off = alignTo64(inferFp8Off);
            ls.inferFp8WeightOff = uint32_t(inferFp8Off);
            inferFp8Off += ls.inferFp8WeightBytes;
            inferFp8Off = alignTo64(inferFp8Off);
            ls.inferFp8BiasOff = uint32_t(inferFp8Off);
            inferFp8Off += ls.biasBytes;
            inferFp8WeightOffsets_[l] = ls.inferFp8WeightOff;
            inferFp8BiasOffsets_[l] = ls.inferFp8BiasOff;
        }

        trainWeightOffsets_[l] = ls.trainWeightOff;
        trainBiasOffsets_[l] = ls.trainBiasOff;
        inferWeightOffsets_[l] = ls.inferWeightOff;
        inferBiasOffsets_[l] = ls.inferBiasOff;
    }

    fp8Supported_ = fp8Ok;
    trainTotalBytes_ = alignTo64(trainOff);
    inferTotalBytes_ = alignTo64(inferOff);
    inferFp8TotalBytes_ = fp8Supported_ ? alignTo64(inferFp8Off) : 0;
    trainTotalHalfCount_ = uint32_t(trainTotalBytes_ / sizeof(uint16_t));

    // VUID-vkCmdConvertCooperativeVectorMatrixNV-pInfo-10084/10085 require 64-byte device address alignment
    VkBufferUsageFlags rwFlags = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    weightsTrainBuf_ = ctx.createBuffer(trainTotalBytes_, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64u);
    gradsTrainBuf_ = ctx.createBuffer(trainTotalBytes_, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64u);
    weightsInferBuf_ = ctx.createBuffer(inferTotalBytes_, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64u);
    if (fp8Supported_) {
        weightsInferFp8Buf_ = ctx.createBuffer(inferFp8TotalBytes_, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, false, 64u);
    }

    VkDeviceSize fp32Bytes = VkDeviceSize(trainTotalHalfCount_) * sizeof(float);
    weightsMasterFp32Buf_ = ctx.createBuffer(fp32Bytes, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    adamM1Buf_ = ctx.createBuffer(fp32Bytes, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    adamM2Buf_ = ctx.createBuffer(fp32Bytes, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    samplesBuf_ = ctx.createBuffer(VkDeviceSize(kMaxSamples) * 96u, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    countersBuf_ = ctx.createBuffer(sizeof(NrcCountersCpu), rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    stepStateBuf_ = ctx.createBuffer(16u, rwFlags, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    statsReadbackBuf_ = ctx.createBuffer(
        sizeof(NrcCountersCpu) + 16u,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);
    for (int i = 0; i < 2; ++i) {
        stepReadbackBuf_[i] = ctx.createBuffer(
            16u,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);
        if (stepReadbackBuf_[i].allocInfo.pMappedData) {
            std::memset(stepReadbackBuf_[i].allocInfo.pMappedData, 0, 16u);
        }
    }
    if (!weightsTrainBuf_.buffer || !gradsTrainBuf_.buffer || !weightsInferBuf_.buffer ||
        !weightsMasterFp32Buf_.buffer || !adamM1Buf_.buffer || !adamM2Buf_.buffer ||
        !samplesBuf_.buffer || !countersBuf_.buffer || !stepStateBuf_.buffer || !statsReadbackBuf_.buffer) {
        return fail("NrcCache buffer allocation failed");
    }

    resetWeights(ctx, 1337u);

    // Build Train Descriptor & Pipeline
    {
        VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = 5; dci.pBindings = b;
        if (vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dslTrain_) != VK_SUCCESS) return fail("NrcCache train DSL failed");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NrcTrainPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dslTrain_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &plTrain_) != VK_SUCCESS) return fail("NrcCache train PL failed");

        auto spv = loadSpvWords(shaderDir + "/nrc_train.spv");
        if (spv.empty()) return fail("Missing nrc_train.spv");
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(ctx.device, &smci, nullptr, &sm) != VK_SUCCESS) return fail("nrc_train shader module failed");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "csNrcTrain", nullptr};
        cpci.layout = plTrain_;
        VkResult vr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeTrain_);
        vkDestroyShaderModule(ctx.device, sm, nullptr);
        if (vr != VK_SUCCESS) return fail("vkCreateComputePipelines(nrc_train) failed");
    }

    // Build Adam Descriptor & Pipeline
    {
        VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = 7; dci.pBindings = b;
        if (vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &dslAdam_) != VK_SUCCESS) return fail("NrcCache adam DSL failed");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NrcTrainPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dslAdam_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &plAdam_) != VK_SUCCESS) return fail("NrcCache adam PL failed");

        auto spv = loadSpvWords(shaderDir + "/nrc_adam.spv");
        if (spv.empty()) return fail("Missing nrc_adam.spv");
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(ctx.device, &smci, nullptr, &sm) != VK_SUCCESS) return fail("nrc_adam shader module failed");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "csNrcAdam", nullptr};
        cpci.layout = plAdam_;
        VkResult vr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeAdam_);
        vkDestroyShaderModule(ctx.device, sm, nullptr);
        if (vr != VK_SUCCESS) return fail("vkCreateComputePipelines(nrc_adam) failed");
    }

    // Allocate & write Descriptor Sets
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4; dpci.poolSizeCount = 1; dpci.pPoolSizes = &psz;
    if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dpTrain_) != VK_SUCCESS) return fail("NrcCache descriptor pool failed");

    VkDescriptorSetLayout layouts[2] = {dslTrain_, dslAdam_};
    VkDescriptorSet sets[2]{};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpTrain_; dsai.descriptorSetCount = 2; dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(ctx.device, &dsai, sets) != VK_SUCCESS) return fail("NrcCache descriptor sets failed");
    dsTrain_ = sets[0];
    dsAdam_ = sets[1];

    VkDescriptorBufferInfo bTr[5] = {
        {weightsTrainBuf_.buffer, 0, VK_WHOLE_SIZE},
        {gradsTrainBuf_.buffer, 0, VK_WHOLE_SIZE},
        {samplesBuf_.buffer, 0, VK_WHOLE_SIZE},
        {countersBuf_.buffer, 0, VK_WHOLE_SIZE},
        {stepStateBuf_.buffer, 0, VK_WHOLE_SIZE},
    };
    VkDescriptorBufferInfo bAd[7] = {
        {weightsTrainBuf_.buffer, 0, VK_WHOLE_SIZE},
        {gradsTrainBuf_.buffer, 0, VK_WHOLE_SIZE},
        {weightsMasterFp32Buf_.buffer, 0, VK_WHOLE_SIZE},
        {adamM1Buf_.buffer, 0, VK_WHOLE_SIZE},
        {adamM2Buf_.buffer, 0, VK_WHOLE_SIZE},
        {countersBuf_.buffer, 0, VK_WHOLE_SIZE},
        {stepStateBuf_.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[12]{};
    for (int i = 0; i < 5; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsTrain_, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bTr[i], nullptr};
    }
    for (int i = 0; i < 7; ++i) {
        writes[5 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsAdam_, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bAd[i], nullptr};
    }
    vkUpdateDescriptorSets(ctx.device, 12, writes, 0, nullptr);

    supported_ = true;
    return true;
}

void NrcCache::resetWeights(const VkContext& ctx, uint32_t seed) {
    if (ctx.device) vkDeviceWaitIdle(ctx.device);
    stepCount_ = 0;
    slotHasTrained_[0] = false;
    slotHasTrained_[1] = false;
    auto pfnConvert = vkConvertCooperativeVectorMatrixNV
        ? vkConvertCooperativeVectorMatrixNV
        : reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(vkGetDeviceProcAddr(ctx.device, "vkConvertCooperativeVectorMatrixNV"));
    if (!pfnConvert) return;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> trainCpu(trainTotalBytes_, 0);
    std::vector<uint8_t> inferCpu(inferTotalBytes_, 0);
    std::vector<uint8_t> inferFp8Cpu(fp8Supported_ ? inferFp8TotalBytes_ : 0, 0);

    for (uint32_t l = 0; l < kTransitions; ++l) {
        const auto& ls = layers_[l];
        std::vector<uint16_t> w16(size_t(ls.inputs) * ls.outputs, 0);
        float k = std::sqrt(6.0f / float(ls.inputs + ls.outputs)) * 0.5f;
        for (size_t i = 0; i < w16.size(); ++i) w16[i] = float32ToFp16Bits(dist(rng) * k);

        std::vector<uint16_t> b16(ls.outputs, 0);
        float bk = (l == kTransitions - 1) ? 0.05f : 0.0f;
        for (size_t i = 0; i < b16.size(); ++i) b16[i] = float32ToFp16Bits(bk);

        auto convertToCpu = [&](VkCooperativeVectorMatrixLayoutNV dstLayout, VkComponentTypeKHR dstComp, void* dstPtr, size_t dstSz) {
            size_t sz = dstSz;
            VkConvertCooperativeVectorMatrixInfoNV ci{VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            ci.srcSize = ls.hostWeightBytes;
            ci.srcData.hostAddress = w16.data();
            ci.pDstSize = &sz;
            ci.dstData.hostAddress = dstPtr;
            ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.dstComponentType = dstComp;
            ci.numRows = ls.outputs;
            ci.numColumns = ls.inputs;
            ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
            ci.srcStride = ls.inputs * sizeof(uint16_t);
            ci.dstLayout = dstLayout;
            ci.dstStride = 0;
            pfnConvert(ctx.device, &ci);
        };
        convertToCpu(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT16_KHR, trainCpu.data() + ls.trainWeightOff, ls.trainWeightBytes);
        convertToCpu(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT16_KHR, inferCpu.data() + ls.inferWeightOff, ls.inferWeightBytes);

        std::memcpy(trainCpu.data() + ls.trainBiasOff, b16.data(), ls.biasBytes);
        std::memcpy(inferCpu.data() + ls.inferBiasOff, b16.data(), ls.biasBytes);
        if (fp8Supported_) {
            convertToCpu(VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV, VK_COMPONENT_TYPE_FLOAT_E4M3_NV, inferFp8Cpu.data() + ls.inferFp8WeightOff, ls.inferFp8WeightBytes);
            std::memcpy(inferFp8Cpu.data() + ls.inferFp8BiasOff, b16.data(), ls.biasBytes);
        }
    }

    // Initialize FP32 master weights directly from initial TrainingOptimal FP16 weights
    std::vector<float> masterFp32(trainTotalHalfCount_, 0.0f);
    for (uint32_t i = 0; i < trainTotalHalfCount_; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, trainCpu.data() + size_t(i) * 2u, 2u);
        masterFp32[i] = fp16BitsToFloat32(h);
    }

    ctx.uploadBufferData(weightsTrainBuf_, trainCpu.data(), trainCpu.size());
    ctx.uploadBufferData(weightsMasterFp32Buf_, masterFp32.data(), masterFp32.size() * sizeof(float));
    ctx.uploadBufferData(weightsInferBuf_, inferCpu.data(), inferCpu.size());
    if (fp8Supported_) {
        ctx.uploadBufferData(weightsInferFp8Buf_, inferFp8Cpu.data(), inferFp8Cpu.size());
    }
    for (int i = 0; i < 2; ++i) {
        if (stepReadbackBuf_[i].allocInfo.pMappedData) {
            std::memset(stepReadbackBuf_[i].allocInfo.pMappedData, 0, 16u);
        }
    }
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, gradsTrainBuf_.buffer, 0, trainTotalBytes_, 0);
        vkCmdFillBuffer(cmd, adamM1Buf_.buffer, 0, VkDeviceSize(trainTotalHalfCount_) * sizeof(float), 0);
        vkCmdFillBuffer(cmd, adamM2Buf_.buffer, 0, VkDeviceSize(trainTotalHalfCount_) * sizeof(float), 0);
        vkCmdFillBuffer(cmd, countersBuf_.buffer, 0, sizeof(NrcCountersCpu), 0);
        vkCmdFillBuffer(cmd, stepStateBuf_.buffer, 0, 16u, 0);
    });
}

void NrcCache::prepareFrame(VkCommandBuffer cmd) {
    if (!supported_) return;
    vkCmdFillBuffer(cmd, countersBuf_.buffer, 0, sizeof(NrcCountersCpu), 0);
    vkCmdFillBuffer(cmd, gradsTrainBuf_.buffer, 0, trainTotalBytes_, 0);
    VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    bar.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    bar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void NrcCache::trainAndSyncInferWeights(const VkContext& ctx, VkCommandBuffer cmd, float learningRate, uint32_t frameSlot) {
    if (!supported_) return;
    const uint32_t slot = frameSlot & 1u;
    if (slotHasTrained_[slot] && stepReadbackBuf_[slot].allocInfo.pMappedData) {
        vmaInvalidateAllocation(ctx.allocator, stepReadbackBuf_[slot].allocation, 0, 16u);
        uint32_t completedStep = *static_cast<const uint32_t*>(stepReadbackBuf_[slot].allocInfo.pMappedData);
        if (completedStep > stepCount_) stepCount_ = completedStep;
    }

    auto barrierCompute = [&](VkPipelineStageFlags2 sStg, VkAccessFlags2 sAcc, VkPipelineStageFlags2 dStg, VkAccessFlags2 dAcc) {
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = sStg; bar.srcAccessMask = sAcc;
        bar.dstStageMask = dStg; bar.dstAccessMask = dAcc;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);
    };

    NrcTrainPush push{};
    for (uint32_t l = 0; l < kTransitions; ++l) {
        push.weightOffsets[l] = trainWeightOffsets_[l];
        push.biasOffsets[l] = trainBiasOffsets_[l];
    }
    push.maxSamples = kMaxSamples;
    push.learningRate = learningRate;
    push.currentStep = float(stepCount_ + 1u);
    push.totalHalfParams = trainTotalHalfCount_;

    // 1. Forward + Backward autodiff accumulation into TrainingOptimal grads
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrain_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plTrain_, 0, 1, &dsTrain_, 0, nullptr);
    vkCmdPushConstants(cmd, plTrain_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (kMaxSamples + 63u) / 64u, 1u, 1u);

    barrierCompute(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);

    if (stepReadbackBuf_[slot].buffer) {
        VkBufferCopy stCpy{0, 0, 16u};
        vkCmdCopyBuffer(cmd, stepStateBuf_.buffer, stepReadbackBuf_[slot].buffer, 1, &stCpy);
        slotHasTrained_[slot] = true;
    }

    // 2. FP32 master weight Adam update + write back to TrainingOptimal FP16
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeAdam_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plAdam_, 0, 1, &dsAdam_, 0, nullptr);
    vkCmdPushConstants(cmd, plAdam_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (trainTotalHalfCount_ + 63u) / 64u, 1u, 1u);

    barrierCompute(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

    // 3. Hardware GPU weight layout conversion TrainingOptimal -> InferencingOptimal (+ copy biases)
    auto pfnCmdConvert = vkCmdConvertCooperativeVectorMatrixNV
        ? vkCmdConvertCooperativeVectorMatrixNV
        : reinterpret_cast<PFN_vkCmdConvertCooperativeVectorMatrixNV>(vkGetDeviceProcAddr(ctx.device, "vkCmdConvertCooperativeVectorMatrixNV"));
    if (pfnCmdConvert) {
        std::array<size_t, kTransitions> dstSizes{};
        std::array<VkConvertCooperativeVectorMatrixInfoNV, kTransitions> convs{};
        for (uint32_t l = 0; l < kTransitions; ++l) {
            const auto& ls = layers_[l];
            dstSizes[l] = ls.inferWeightBytes;
            auto& ci = convs[l];
            ci = {VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            ci.srcSize = ls.trainWeightBytes;
            ci.srcData.deviceAddress = weightsTrainBuf_.deviceAddress + ls.trainWeightOff;
            ci.pDstSize = &dstSizes[l];
            ci.dstData.deviceAddress = weightsInferBuf_.deviceAddress + ls.inferWeightOff;
            ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.numRows = ls.outputs;
            ci.numColumns = ls.inputs;
            ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV;
            ci.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
        }
        pfnCmdConvert(cmd, kTransitions, convs.data());

        // Copy updated biases directly from TrainingOptimal -> InferencingOptimal
        std::array<VkBufferCopy, kTransitions> biasCopies{};
        for (uint32_t l = 0; l < kTransitions; ++l) {
            biasCopies[l] = {layers_[l].trainBiasOff, layers_[l].inferBiasOff, layers_[l].biasBytes};
        }
        vkCmdCopyBuffer(cmd, weightsTrainBuf_.buffer, weightsInferBuf_.buffer, kTransitions, biasCopies.data());

        if (fp8Supported_) {
            std::array<size_t, kTransitions> dstFp8Sizes{};
            std::array<VkConvertCooperativeVectorMatrixInfoNV, kTransitions> fp8Convs{};
            std::array<VkBufferCopy, kTransitions> fp8BiasCopies{};
            for (uint32_t l = 0; l < kTransitions; ++l) {
                const auto& ls = layers_[l];
                dstFp8Sizes[l] = ls.inferFp8WeightBytes;
                auto& ci = fp8Convs[l];
                ci = {VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
                ci.srcSize = ls.trainWeightBytes;
                ci.srcData.deviceAddress = weightsTrainBuf_.deviceAddress + ls.trainWeightOff;
                ci.pDstSize = &dstFp8Sizes[l];
                ci.dstData.deviceAddress = weightsInferFp8Buf_.deviceAddress + ls.inferFp8WeightOff;
                ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
                ci.dstComponentType = VK_COMPONENT_TYPE_FLOAT_E4M3_NV;
                ci.numRows = ls.outputs;
                ci.numColumns = ls.inputs;
                ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV;
                ci.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
                fp8BiasCopies[l] = {ls.trainBiasOff, ls.inferFp8BiasOff, ls.biasBytes};
            }
            pfnCmdConvert(cmd, kTransitions, fp8Convs.data());
            vkCmdCopyBuffer(cmd, weightsTrainBuf_.buffer, weightsInferFp8Buf_.buffer, kTransitions, fp8BiasCopies.data());
        }
    }

    barrierCompute(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
}

NrcStats NrcCache::queryStats(const VkContext& ctx) {
    NrcStats st{};
    st.enabled = supported_;
    st.fp8Supported = fp8Supported_;
    st.stepCount = stepCount_;
    if (!supported_ || !statsReadbackBuf_.allocInfo.pMappedData) return st;

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        bar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferCopy cpy{0, 0, sizeof(NrcCountersCpu)};
        vkCmdCopyBuffer(cmd, countersBuf_.buffer, statsReadbackBuf_.buffer, 1, &cpy);
        VkBufferCopy stCpy{0, sizeof(NrcCountersCpu), 16u};
        vkCmdCopyBuffer(cmd, stepStateBuf_.buffer, statsReadbackBuf_.buffer, 1, &stCpy);
    });
    vmaInvalidateAllocation(ctx.allocator, statsReadbackBuf_.allocation, 0, sizeof(NrcCountersCpu) + 16u);
    const auto* c = static_cast<const NrcCountersCpu*>(statsReadbackBuf_.allocInfo.pMappedData);
    const auto* stepPtr = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(statsReadbackBuf_.allocInfo.pMappedData) + sizeof(NrcCountersCpu));
    stepCount_ = stepPtr[0];
    st.stepCount = stepCount_;
    st.lastSampleCount = std::min(c->sampleCount, kMaxSamples);
    if (c->lossCount > 0) {
        st.lastRelLoss = float(c->lossFixedSum) / (1000.0f * float(c->lossCount));
    }

    // Check FP32 master weights on demand for NaN/Inf drift verification
    AllocatedBuffer wRb = ctx.createBuffer(
        VkDeviceSize(trainTotalHalfCount_) * sizeof(float),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, true);
    if (wRb.buffer && wRb.allocInfo.pMappedData) {
        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &bar;
            vkCmdPipelineBarrier2(cmd, &dep);

            VkBufferCopy cpy{0, 0, VkDeviceSize(trainTotalHalfCount_) * sizeof(float)};
            vkCmdCopyBuffer(cmd, weightsMasterFp32Buf_.buffer, wRb.buffer, 1, &cpy);
        });
        vmaInvalidateAllocation(ctx.allocator, wRb.allocation, 0, VkDeviceSize(trainTotalHalfCount_) * sizeof(float));
        const float* fp = static_cast<const float*>(wRb.allocInfo.pMappedData);
        st.allWeightsFinite = true;
        for (uint32_t i = 0; i < trainTotalHalfCount_; ++i) {
            if (!std::isfinite(fp[i])) {
                st.allWeightsFinite = false;
                break;
            }
        }
    } else {
        st.allWeightsFinite = false;
    }
    ctx.destroyBuffer(wRb);
    return st;
}

void NrcCache::shutdown(const VkContext& ctx) {
    if (ctx.device) {
        if (pipeTrain_) vkDestroyPipeline(ctx.device, pipeTrain_, nullptr);
        if (plTrain_) vkDestroyPipelineLayout(ctx.device, plTrain_, nullptr);
        if (dslTrain_) vkDestroyDescriptorSetLayout(ctx.device, dslTrain_, nullptr);
        if (pipeAdam_) vkDestroyPipeline(ctx.device, pipeAdam_, nullptr);
        if (plAdam_) vkDestroyPipelineLayout(ctx.device, plAdam_, nullptr);
        if (dslAdam_) vkDestroyDescriptorSetLayout(ctx.device, dslAdam_, nullptr);
        if (dpTrain_) vkDestroyDescriptorPool(ctx.device, dpTrain_, nullptr);
    }

    ctx.destroyBuffer(stepReadbackBuf_[0]);
    ctx.destroyBuffer(stepReadbackBuf_[1]);
    ctx.destroyBuffer(statsReadbackBuf_);
    ctx.destroyBuffer(stepStateBuf_);
    ctx.destroyBuffer(countersBuf_);
    ctx.destroyBuffer(samplesBuf_);
    ctx.destroyBuffer(weightsInferFp8Buf_);
    ctx.destroyBuffer(weightsInferBuf_);
    ctx.destroyBuffer(adamM2Buf_);
    ctx.destroyBuffer(adamM1Buf_);
    ctx.destroyBuffer(weightsMasterFp32Buf_);
    ctx.destroyBuffer(gradsTrainBuf_);
    ctx.destroyBuffer(weightsTrainBuf_);
    *this = {};
}

} // namespace rnl
