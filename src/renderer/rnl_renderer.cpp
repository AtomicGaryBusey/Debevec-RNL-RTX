#include "renderer/rnl_renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace rnl {

namespace {

float haltonSeq(uint32_t idx, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    while (idx > 0u) {
        f /= float(base);
        r += f * float(idx % base);
        idx /= base;
    }
    return r;
}

uint32_t alignUp(uint32_t val, uint32_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

std::vector<uint32_t> loadSpvFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> words(sz / 4);
    ifs.read(reinterpret_cast<char*>(words.data()), sz);
    return words;
}

void cmdFullBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void cmdComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void cmdUploadUbo(VkCommandBuffer cmd, VkBuffer buf, const void* data, VkDeviceSize size) {
    vkCmdUpdateBuffer(cmd, buf, 0, size, data);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

RnlView adjustViewAspectForTarget(const RnlView& vw, uint32_t targetW, uint32_t targetH, bool isShowcase) {
    if (!isShowcase || targetW == 0 || targetH == 0) return vw;
    RnlView out = vw;
    double vLen = std::sqrt(vw.vvec[0] * vw.vvec[0] + vw.vvec[1] * vw.vvec[1] + vw.vvec[2] * vw.vvec[2]);
    double hLen = std::sqrt(vw.hvec[0] * vw.hvec[0] + vw.hvec[1] * vw.hvec[1] + vw.hvec[2] * vw.hvec[2]);
    if (vLen > 1e-8 && hLen > 1e-8) {
        double targetAspect = double(targetW) / double(targetH);
        double desiredHLen = vLen * targetAspect;
        double s = desiredHLen / hLen;
        out.hvec[0] *= s;
        out.hvec[1] *= s;
        out.hvec[2] *= s;
        out.hoff = 0.0;
        out.voff = 0.0;
    }
    return out;
}

} // namespace

bool RnlRenderer::init(
    const VkContext& ctx,
    const RnlScene&,
    const RnlGpuAssets& assets,
    const RnlAccelerationStructures& accel,
    const std::string& shaderDir,
    uint32_t initialWidth,
    uint32_t initialHeight,
    std::string* err)
{
    cachedCtx_ = &ctx;
    cachedAssets_ = &assets;
    cachedAccel_ = &accel;
    dlss_.init(ctx);

    VkPhysicalDeviceProperties pdp{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &pdp);
    timestampPeriodNs_ = pdp.limits.timestampPeriod;
    if (timestampPeriodNs_ > 0.0f) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 4;
        if (vkCreateQueryPool(ctx.device, &qpci, nullptr, &queryPool_) == VK_SUCCESS) {
            queryPoolValid_ = true;
        }
    }

    paramsBuf_ = ctx.createBuffer(
        sizeof(GpuFrameParams),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    if (!spectralLut_.upload(ctx, shaderDir + "/../spectral_lut_64.bin", err)) return false;
    if (!nrc_.init(ctx, shaderDir, err)) return false;

    constexpr uint32_t kCausticMapSize = 512u;
    causticAtomicBuf_ = ctx.createBuffer(
        VkDeviceSize(kCausticMapSize) * kCausticMapSize * 3u * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    imgCausticMap_ = ctx.createImage(
        kCausticMapSize, kCausticMapSize, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, causticAtomicBuf_.buffer, 0, VkDeviceSize(kCausticMapSize) * kCausticMapSize * 3u * sizeof(uint32_t), 0);
        VkContext::cmdTransitionGeneral(cmd, imgCausticMap_.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });

    if (!createPipelines(ctx, shaderDir, err)) return false;

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 16},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 192},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 48},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 192},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 96;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descPool_) != VK_SUCCESS) {
        if (err) *err = "vkCreateDescriptorPool failed";
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &rtDsl_;
    vkAllocateDescriptorSets(ctx.device, &dsai, &rtSet_);

    VkDescriptorSetLayout shwLayouts[2] = {shwDsl_, shwDsl_};
    VkDescriptorSetAllocateInfo sdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sdsai.descriptorPool = descPool_;
    sdsai.descriptorSetCount = 2;
    sdsai.pSetLayouts = shwLayouts;
    vkAllocateDescriptorSets(ctx.device, &sdsai, shwSets_);

    VkDescriptorSetAllocateInfo cdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    cdsai.descriptorPool = descPool_; cdsai.descriptorSetCount = 1; cdsai.pSetLayouts = &causticRtDsl_;
    vkAllocateDescriptorSets(ctx.device, &cdsai, &causticRtSet_);

    cdsai.pSetLayouts = &causticResolveDsl_;
    vkAllocateDescriptorSets(ctx.device, &cdsai, &causticResolveSet_);

    VkDescriptorSetLayout t3Layouts[2] = {tier3Dsl_, tier3Dsl_};
    VkDescriptorSetAllocateInfo t3dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    t3dsai.descriptorPool = descPool_; t3dsai.descriptorSetCount = 2; t3dsai.pSetLayouts = t3Layouts;
    vkAllocateDescriptorSets(ctx.device, &t3dsai, tier3Sets_);

    postSets_.resize(16);
    std::vector<VkDescriptorSetLayout> postLayouts(16, postDsl_);
    VkDescriptorSetAllocateInfo pdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    pdsai.descriptorPool = descPool_;
    pdsai.descriptorSetCount = 16;
    pdsai.pSetLayouts = postLayouts.data();
    vkAllocateDescriptorSets(ctx.device, &pdsai, postSets_.data());

    if (!resizeTargets(ctx, initialWidth, initialHeight)) {
        if (err) *err = "resizeTargets failed";
        return false;
    }
    updateRtDescriptors(ctx, assets, accel);
    updateTier3Descriptors(ctx, assets, accel);
    updatePostDescriptors(ctx);
    return true;
}

void RnlRenderer::shutdown(const VkContext& ctx) {
    if (ctx.device) vkDeviceWaitIdle(ctx.device);
    dlss_.shutdown();
    nrc_.shutdown(ctx);
    spectralLut_.destroy(ctx);

    destroyShowcaseTargets(ctx);
    ctx.destroyImage(imgCausticMap_);
    ctx.destroyBuffer(causticAtomicBuf_);
    ctx.destroyBuffer(causticSbtBuf_);
    ctx.destroyBuffer(tier3SbtBuf_);

    ctx.destroyImage(imgAccum_);
    ctx.destroyImage(imgLinearHdr_);
    ctx.destroyImage(imgFinal_);
    ctx.destroyImage(imgFullTmp_);
    ctx.destroyImage(imgFullPing_);
    ctx.destroyImage(imgHalfA_);
    ctx.destroyImage(imgHalfB_);
    ctx.destroyImage(imgQuarterA_);
    ctx.destroyImage(imgQuarterB_);
    ctx.destroyImage(imgQuarterAcc_);
    ctx.destroyImage(imgQuarterAcc2_);

    ctx.destroyBuffer(paramsBuf_);
    ctx.destroyBuffer(sbtBuf_);
    ctx.destroyBuffer(shwSbtBuf_);

    if (queryPool_) { vkDestroyQueryPool(ctx.device, queryPool_, nullptr); queryPool_ = VK_NULL_HANDLE; }
    queryPoolValid_ = false;

    if (tier3Pipe_) { vkDestroyPipeline(ctx.device, tier3Pipe_, nullptr); tier3Pipe_ = VK_NULL_HANDLE; }
    if (tier3PipeLayout_) { vkDestroyPipelineLayout(ctx.device, tier3PipeLayout_, nullptr); tier3PipeLayout_ = VK_NULL_HANDLE; }
    if (tier3Dsl_) { vkDestroyDescriptorSetLayout(ctx.device, tier3Dsl_, nullptr); tier3Dsl_ = VK_NULL_HANDLE; }

    if (causticResolvePipe_) { vkDestroyPipeline(ctx.device, causticResolvePipe_, nullptr); causticResolvePipe_ = VK_NULL_HANDLE; }
    if (causticResolvePipeLayout_) { vkDestroyPipelineLayout(ctx.device, causticResolvePipeLayout_, nullptr); causticResolvePipeLayout_ = VK_NULL_HANDLE; }
    if (causticResolveDsl_) { vkDestroyDescriptorSetLayout(ctx.device, causticResolveDsl_, nullptr); causticResolveDsl_ = VK_NULL_HANDLE; }

    if (causticRtPipe_) { vkDestroyPipeline(ctx.device, causticRtPipe_, nullptr); causticRtPipe_ = VK_NULL_HANDLE; }
    if (causticRtPipeLayout_) { vkDestroyPipelineLayout(ctx.device, causticRtPipeLayout_, nullptr); causticRtPipeLayout_ = VK_NULL_HANDLE; }
    if (causticRtDsl_) { vkDestroyDescriptorSetLayout(ctx.device, causticRtDsl_, nullptr); causticRtDsl_ = VK_NULL_HANDLE; }

    if (postPipeline_) { vkDestroyPipeline(ctx.device, postPipeline_, nullptr); postPipeline_ = VK_NULL_HANDLE; }
    if (postPipeLayout_) { vkDestroyPipelineLayout(ctx.device, postPipeLayout_, nullptr); postPipeLayout_ = VK_NULL_HANDLE; }
    if (postDsl_) { vkDestroyDescriptorSetLayout(ctx.device, postDsl_, nullptr); postDsl_ = VK_NULL_HANDLE; }

    if (shwPipeline_) { vkDestroyPipeline(ctx.device, shwPipeline_, nullptr); shwPipeline_ = VK_NULL_HANDLE; }
    if (shwPipeLayout_) { vkDestroyPipelineLayout(ctx.device, shwPipeLayout_, nullptr); shwPipeLayout_ = VK_NULL_HANDLE; }
    if (shwDsl_) { vkDestroyDescriptorSetLayout(ctx.device, shwDsl_, nullptr); shwDsl_ = VK_NULL_HANDLE; }

    if (rtPipeline_) { vkDestroyPipeline(ctx.device, rtPipeline_, nullptr); rtPipeline_ = VK_NULL_HANDLE; }
    if (rtPipeLayout_) { vkDestroyPipelineLayout(ctx.device, rtPipeLayout_, nullptr); rtPipeLayout_ = VK_NULL_HANDLE; }
    if (rtDsl_) { vkDestroyDescriptorSetLayout(ctx.device, rtDsl_, nullptr); rtDsl_ = VK_NULL_HANDLE; }

    if (descPool_) { vkDestroyDescriptorPool(ctx.device, descPool_, nullptr); descPool_ = VK_NULL_HANDLE; }
    postSets_.clear();
}

bool RnlRenderer::createPipelines(const VkContext& ctx, const std::string& shaderDir, std::string* err) {
    VkDescriptorSetLayoutBinding rtBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {11, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {12, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo rtDslCi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    rtDslCi.bindingCount = static_cast<uint32_t>(std::size(rtBindings));
    rtDslCi.pBindings = rtBindings;
    vkCreateDescriptorSetLayout(ctx.device, &rtDslCi, nullptr, &rtDsl_);

    VkPipelineLayoutCreateInfo rtPlCi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    rtPlCi.setLayoutCount = 1;
    rtPlCi.pSetLayouts = &rtDsl_;
    vkCreatePipelineLayout(ctx.device, &rtPlCi, nullptr, &rtPipeLayout_);

    auto rtWords = loadSpvFile(shaderDir + "/rnl_tier1_ref.spv");
    if (rtWords.empty()) {
        if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/rnl_tier1_ref.spv";
        return false;
    }
    VkShaderModuleCreateInfo rtSmCi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    rtSmCi.codeSize = rtWords.size() * sizeof(uint32_t);
    rtSmCi.pCode = rtWords.data();
    VkShaderModule rtSm = VK_NULL_HANDLE;
    vkCreateShaderModule(ctx.device, &rtSmCi, nullptr, &rtSm);

    VkPipelineShaderStageCreateInfo stages[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rtSm, "rgTier1Ref", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, rtSm, "missDummy", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rtSm, "chDummy", nullptr},
    };
    VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
    };

    VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    flags2.flags = VK_PIPELINE_CREATE_2_RAY_TRACING_ALLOW_SPHERES_AND_LINEAR_SWEPT_SPHERES_BIT_NV;
    VkRayTracingPipelineCreateInfoKHR rtPci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &flags2};
    rtPci.stageCount = 3;
    rtPci.pStages = stages;
    rtPci.groupCount = 3;
    rtPci.pGroups = groups;
    rtPci.maxPipelineRayRecursionDepth = 2;
    rtPci.layout = rtPipeLayout_;

    if (vkCreateRayTracingPipelinesKHR(ctx.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rtPci, nullptr, &rtPipeline_) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx.device, rtSm, nullptr);
        if (err) *err = "vkCreateRayTracingPipelinesKHR failed";
        return false;
    }
    vkDestroyShaderModule(ctx.device, rtSm, nullptr);

    uint32_t handleSize = ctx.caps.rtProps.shaderGroupHandleSize;
    uint32_t baseAlign = ctx.caps.rtProps.shaderGroupBaseAlignment;
    uint32_t handleStride = alignUp(handleSize, ctx.caps.rtProps.shaderGroupHandleAlignment);
    uint32_t groupStrideAligned = alignUp(handleStride, baseAlign);

    std::vector<uint8_t> handles(3u * handleSize);
    vkGetRayTracingShaderGroupHandlesKHR(ctx.device, rtPipeline_, 0, 3, handles.size(), handles.data());

    sbtBuf_ = ctx.createBuffer(
        3u * groupStrideAligned,
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        false,
        baseAlign);
    uint8_t* sbtDst = static_cast<uint8_t*>(sbtBuf_.allocInfo.pMappedData);
    std::memset(sbtDst, 0, 3u * groupStrideAligned);
    for (uint32_t i = 0; i < 3; ++i) {
        std::memcpy(sbtDst + i * groupStrideAligned, handles.data() + i * handleSize, handleSize);
    }

    sbtRaygen_ = {sbtBuf_.deviceAddress + 0u * groupStrideAligned, handleStride, handleStride};
    sbtMiss_ = {sbtBuf_.deviceAddress + 1u * groupStrideAligned, handleStride, handleStride};
    sbtHit_ = {sbtBuf_.deviceAddress + 2u * groupStrideAligned, handleStride, handleStride};

    // Tier 2 Showcase Ray Tracing Pipeline + SBT (25 bindings)
    VkDescriptorSetLayoutBinding shwBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {11, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {12, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        {24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo shwDslCi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    shwDslCi.bindingCount = static_cast<uint32_t>(std::size(shwBindings));
    shwDslCi.pBindings = shwBindings;
    vkCreateDescriptorSetLayout(ctx.device, &shwDslCi, nullptr, &shwDsl_);

    VkPipelineLayoutCreateInfo shwPlCi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    shwPlCi.setLayoutCount = 1;
    shwPlCi.pSetLayouts = &shwDsl_;
    vkCreatePipelineLayout(ctx.device, &shwPlCi, nullptr, &shwPipeLayout_);

    auto shwWords = loadSpvFile(shaderDir + "/rnl_tier2_showcase.spv");
    if (shwWords.empty()) {
        if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/rnl_tier2_showcase.spv";
        return false;
    }
    VkShaderModuleCreateInfo shwSmCi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shwSmCi.codeSize = shwWords.size() * sizeof(uint32_t);
    shwSmCi.pCode = shwWords.data();
    VkShaderModule shwSm = VK_NULL_HANDLE;
    vkCreateShaderModule(ctx.device, &shwSmCi, nullptr, &shwSm);

    VkPipelineShaderStageCreateInfo shwStages[3] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, shwSm, "rgTier2Showcase", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, shwSm, "missDummy", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, shwSm, "chDummy", nullptr},
    };
    VkRayTracingPipelineCreateInfoKHR shwPci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &flags2};
    shwPci.stageCount = 3;
    shwPci.pStages = shwStages;
    shwPci.groupCount = 3;
    shwPci.pGroups = groups;
    shwPci.maxPipelineRayRecursionDepth = 2;
    shwPci.layout = shwPipeLayout_;

    if (vkCreateRayTracingPipelinesKHR(ctx.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &shwPci, nullptr, &shwPipeline_) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx.device, shwSm, nullptr);
        if (err) *err = "vkCreateRayTracingPipelinesKHR (Showcase) failed";
        return false;
    }
    vkDestroyShaderModule(ctx.device, shwSm, nullptr);

    std::vector<uint8_t> shwHandles(3u * handleSize);
    vkGetRayTracingShaderGroupHandlesKHR(ctx.device, shwPipeline_, 0, 3, shwHandles.size(), shwHandles.data());
    shwSbtBuf_ = ctx.createBuffer(
        3u * groupStrideAligned,
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        false,
        baseAlign);
    uint8_t* shwDst = static_cast<uint8_t*>(shwSbtBuf_.allocInfo.pMappedData);
    std::memset(shwDst, 0, 3u * groupStrideAligned);
    for (uint32_t i = 0; i < 3; ++i) {
        std::memcpy(shwDst + i * groupStrideAligned, shwHandles.data() + i * handleSize, handleSize);
    }
    shwSbtRaygen_ = {shwSbtBuf_.deviceAddress + 0u * groupStrideAligned, handleStride, handleStride};
    shwSbtMiss_ = {shwSbtBuf_.deviceAddress + 1u * groupStrideAligned, handleStride, handleStride};
    shwSbtHit_ = {shwSbtBuf_.deviceAddress + 2u * groupStrideAligned, handleStride, handleStride};

    VkDescriptorSetLayoutBinding postBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo postDslCi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    postDslCi.bindingCount = static_cast<uint32_t>(std::size(postBindings));
    postDslCi.pBindings = postBindings;
    vkCreateDescriptorSetLayout(ctx.device, &postDslCi, nullptr, &postDsl_);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo postPlCi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    postPlCi.setLayoutCount = 1;
    postPlCi.pSetLayouts = &postDsl_;
    postPlCi.pushConstantRangeCount = 1;
    postPlCi.pPushConstantRanges = &pcr;
    vkCreatePipelineLayout(ctx.device, &postPlCi, nullptr, &postPipeLayout_);

    auto postWords = loadSpvFile(shaderDir + "/pflare_ref.spv");
    if (postWords.empty()) {
        if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/pflare_ref.spv";
        return false;
    }
    VkShaderModuleCreateInfo postSmCi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    postSmCi.codeSize = postWords.size() * sizeof(uint32_t);
    postSmCi.pCode = postWords.data();
    VkShaderModule postSm = VK_NULL_HANDLE;
    vkCreateShaderModule(ctx.device, &postSmCi, nullptr, &postSm);

    VkComputePipelineCreateInfo cpCi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpCi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, postSm, "csPost", nullptr};
    cpCi.layout = postPipeLayout_;
    if (vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpCi, nullptr, &postPipeline_) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx.device, postSm, nullptr);
        if (err) *err = "vkCreateComputePipelines failed for pflare";
        return false;
    }
    vkDestroyShaderModule(ctx.device, postSm, nullptr);

    // Phase 5: Spectral Caustics Photon Tracer RT Pipeline (15 bindings)
    VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasPipeFeat{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV};
    clasPipeFeat.allowClusterAccelerationStructure = VK_TRUE;
    VkPipelineCreateFlags2CreateInfo t3Flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    t3Flags2.pNext = ctx.caps.hasClas ? &clasPipeFeat : nullptr;
    t3Flags2.flags = VK_PIPELINE_CREATE_2_RAY_TRACING_ALLOW_SPHERES_AND_LINEAR_SWEPT_SPHERES_BIT_NV;

    {
        VkShaderStageFlags hitRg = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        VkDescriptorSetLayoutBinding cBindings[] = {
            {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {9, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = static_cast<uint32_t>(std::size(cBindings));
        dci.pBindings = cBindings;
        vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &causticRtDsl_);

        VkPushConstantRange cpcr{VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, 24};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &causticRtDsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &cpcr;
        vkCreatePipelineLayout(ctx.device, &plci, nullptr, &causticRtPipeLayout_);

        auto cWords = loadSpvFile(shaderDir + "/rnl_caustics.spv");
        if (cWords.empty()) {
            if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/rnl_caustics.spv";
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = cWords.size() * 4; smci.pCode = cWords.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(ctx.device, &smci, nullptr, &sm);
        VkPipelineShaderStageCreateInfo stg[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, sm, "rgCaustics", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, sm, "msCaustic", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, sm, "chCausticMain", nullptr},
        };
        VkRayTracingPipelineCreateInfoKHR pci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &t3Flags2};
        pci.stageCount = 3; pci.pStages = stg; pci.groupCount = 3; pci.pGroups = groups;
        pci.maxPipelineRayRecursionDepth = 2; pci.layout = causticRtPipeLayout_;
        if (vkCreateRayTracingPipelinesKHR(ctx.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pci, nullptr, &causticRtPipe_) != VK_SUCCESS) {
            vkDestroyShaderModule(ctx.device, sm, nullptr);
            if (err) *err = "vkCreateRayTracingPipelinesKHR (Caustics) failed";
            return false;
        }
        vkDestroyShaderModule(ctx.device, sm, nullptr);

        std::vector<uint8_t> ch(3u * handleSize);
        vkGetRayTracingShaderGroupHandlesKHR(ctx.device, causticRtPipe_, 0, 3, ch.size(), ch.data());
        causticSbtBuf_ = ctx.createBuffer(
            3u * groupStrideAligned,
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, false, baseAlign);
        uint8_t* dst = static_cast<uint8_t*>(causticSbtBuf_.allocInfo.pMappedData);
        std::memset(dst, 0, 3u * groupStrideAligned);
        for (uint32_t i = 0; i < 3; ++i) std::memcpy(dst + i * groupStrideAligned, ch.data() + i * handleSize, handleSize);
        causticSbtRaygen_ = {causticSbtBuf_.deviceAddress + 0u * groupStrideAligned, handleStride, handleStride};
        causticSbtMiss_ = {causticSbtBuf_.deviceAddress + 1u * groupStrideAligned, handleStride, handleStride};
        causticSbtHit_ = {causticSbtBuf_.deviceAddress + 2u * groupStrideAligned, handleStride, handleStride};
    }

    // Caustics Temporal Resolve Compute Pipeline
    {
        VkDescriptorSetLayoutBinding crb[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = 2; dci.pBindings = crb;
        vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &causticResolveDsl_);

        VkPushConstantRange pcrCr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &causticResolveDsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcrCr;
        vkCreatePipelineLayout(ctx.device, &plci, nullptr, &causticResolvePipeLayout_);

        auto crWords = loadSpvFile(shaderDir + "/rnl_caustics_resolve.spv");
        if (crWords.empty()) {
            if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/rnl_caustics_resolve.spv";
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = crWords.size() * 4; smci.pCode = crWords.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(ctx.device, &smci, nullptr, &sm);
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "csCausticResolve", nullptr};
        cp.layout = causticResolvePipeLayout_;
        VkResult vr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cp, nullptr, &causticResolvePipe_);
        vkDestroyShaderModule(ctx.device, sm, nullptr);
        if (vr != VK_SUCCESS) {
            if (err) *err = "vkCreateComputePipelines (CausticResolve) failed";
            return false;
        }
    }

    // Tier 3 Neural + Spectral + CLAS RT Pipeline (33 bindings)
    {
        VkShaderStageFlags hitRg = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        VkDescriptorSetLayoutBinding t3b[] = {
            {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {11, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {12, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {25, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {26, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {27, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {28, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {29, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, hitRg, nullptr},
            {30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {31, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {32, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = static_cast<uint32_t>(std::size(t3b));
        dci.pBindings = t3b;
        vkCreateDescriptorSetLayout(ctx.device, &dci, nullptr, &tier3Dsl_);

        VkPushConstantRange t3pcr{VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, 48};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &tier3Dsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &t3pcr;
        vkCreatePipelineLayout(ctx.device, &plci, nullptr, &tier3PipeLayout_);

        auto t3Words = loadSpvFile(shaderDir + "/rnl_tier3_neural.spv");
        if (t3Words.empty()) {
            if (err) *err = "Missing compiled SPIR-V: " + shaderDir + "/rnl_tier3_neural.spv";
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = t3Words.size() * 4; smci.pCode = t3Words.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(ctx.device, &smci, nullptr, &sm);
        VkPipelineShaderStageCreateInfo stg[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_RAYGEN_BIT_KHR, sm, "rgTier3Neural", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MISS_BIT_KHR, sm, "msTier3Main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, sm, "chTier3Main", nullptr},
        };
        VkRayTracingPipelineCreateInfoKHR pci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &t3Flags2};
        pci.stageCount = 3; pci.pStages = stg; pci.groupCount = 3; pci.pGroups = groups;
        pci.maxPipelineRayRecursionDepth = 2; pci.layout = tier3PipeLayout_;
        if (vkCreateRayTracingPipelinesKHR(ctx.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pci, nullptr, &tier3Pipe_) != VK_SUCCESS) {
            vkDestroyShaderModule(ctx.device, sm, nullptr);
            if (err) *err = "vkCreateRayTracingPipelinesKHR (Tier3) failed";
            return false;
        }
        vkDestroyShaderModule(ctx.device, sm, nullptr);

        std::vector<uint8_t> t3h(3u * handleSize);
        vkGetRayTracingShaderGroupHandlesKHR(ctx.device, tier3Pipe_, 0, 3, t3h.size(), t3h.data());
        tier3SbtBuf_ = ctx.createBuffer(
            3u * groupStrideAligned,
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, false, baseAlign);
        uint8_t* dst = static_cast<uint8_t*>(tier3SbtBuf_.allocInfo.pMappedData);
        std::memset(dst, 0, 3u * groupStrideAligned);
        for (uint32_t i = 0; i < 3; ++i) std::memcpy(dst + i * groupStrideAligned, t3h.data() + i * handleSize, handleSize);
        tier3SbtRaygen_ = {tier3SbtBuf_.deviceAddress + 0u * groupStrideAligned, handleStride, handleStride};
        tier3SbtMiss_ = {tier3SbtBuf_.deviceAddress + 1u * groupStrideAligned, handleStride, handleStride};
        tier3SbtHit_ = {tier3SbtBuf_.deviceAddress + 2u * groupStrideAligned, handleStride, handleStride};
    }
    return true;
}

bool RnlRenderer::resizeTargets(const VkContext& ctx, uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return false;
    vkDeviceWaitIdle(ctx.device);

    ctx.destroyImage(imgAccum_);
    ctx.destroyImage(imgLinearHdr_);
    ctx.destroyImage(imgFinal_);
    ctx.destroyImage(imgFullTmp_);
    ctx.destroyImage(imgFullPing_);
    ctx.destroyImage(imgHalfA_);
    ctx.destroyImage(imgHalfB_);
    ctx.destroyImage(imgQuarterA_);
    ctx.destroyImage(imgQuarterB_);
    ctx.destroyImage(imgQuarterAcc_);
    ctx.destroyImage(imgQuarterAcc2_);

    targetW_ = width;
    targetH_ = height;
    accumCount_ = 0;

    VkImageUsageFlags rwUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    imgAccum_ = ctx.createImage(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, rwUsage);
    imgLinearHdr_ = ctx.createImage(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, rwUsage);
    imgFinal_ = ctx.createImage(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, rwUsage);
    imgFullTmp_ = ctx.createImage(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, rwUsage);
    imgFullPing_ = ctx.createImage(width, height, VK_FORMAT_R32G32B32A32_SFLOAT, rwUsage);

    uint32_t hw = std::max(1u, width / 2u), hh = std::max(1u, height / 2u);
    imgHalfA_ = ctx.createImage(hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgHalfB_ = ctx.createImage(hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);

    uint32_t qw = std::max(1u, hw / 2u), qh = std::max(1u, hh / 2u);
    imgQuarterA_ = ctx.createImage(qw, qh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgQuarterB_ = ctx.createImage(qw, qh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgQuarterAcc_ = ctx.createImage(qw, qh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgQuarterAcc2_ = ctx.createImage(qw, qh, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        AllocatedImage* imgs[] = {
            &imgAccum_, &imgLinearHdr_, &imgFinal_, &imgFullTmp_, &imgFullPing_,
            &imgHalfA_, &imgHalfB_, &imgQuarterA_, &imgQuarterB_, &imgQuarterAcc_, &imgQuarterAcc2_
        };
        for (auto* im : imgs) {
            VkContext::cmdTransitionGeneral(cmd, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
    });

    if (!postSets_.empty()) updatePostDescriptors(ctx);
    return imgFinal_.image != VK_NULL_HANDLE;
}

bool RnlRenderer::prepareShowcase(const VkContext& ctx, const RenderSettings& settings) {
    if (settings.tier == RenderTier::ReferenceParity) return true;
    bool wantRr = settings.enableDlssRr && dlss_.hasDlssRr();
    bool wantSr = !wantRr && settings.dlssMode != 0u && dlss_.hasDlss();
    uint32_t effMode = dlss_.resolveSupportedMode(targetW_, targetH_, settings.dlssMode, wantRr);
    DlssOptimalRes opt{targetW_, targetH_, 0.0f};
    if ((wantRr || wantSr) && effMode != 0u) {
        opt = dlss_.queryOptimalSettings(targetW_, targetH_, effMode, wantRr);
    }
    return resizeShowcaseRenderTargets(ctx, opt.renderWidth, opt.renderHeight, targetW_, targetH_);
}

void RnlRenderer::destroyShowcaseTargets(const VkContext& ctx) {
    ctx.destroyImage(imgShwColorNoisy_);
    ctx.destroyImage(imgShwAlbedo_);
    ctx.destroyImage(imgShwSpecAlbedo_);
    ctx.destroyImage(imgShwNormRough_);
    ctx.destroyImage(imgShwLinDepth_);
    ctx.destroyImage(imgShwMotionVec_);
    ctx.destroyImage(imgShwSpecHitDist_);
    ctx.destroyImage(imgShwReactive_);
    ctx.destroyImage(imgShwNormDepth_[0]);
    ctx.destroyImage(imgShwNormDepth_[1]);
    ctx.destroyImage(imgShwDlssOut_);
    ctx.destroyBuffer(shwReservoirs_[0]);
    ctx.destroyBuffer(shwReservoirs_[1]);
    shwRenderW_ = 0;
    shwRenderH_ = 0;
}

bool RnlRenderer::resizeShowcaseRenderTargets(const VkContext& ctx, uint32_t renderW, uint32_t renderH, uint32_t outW, uint32_t outH) {
    if (renderW == 0 || renderH == 0 || outW == 0 || outH == 0) return false;
    if (shwRenderW_ == renderW && shwRenderH_ == renderH &&
        imgShwDlssOut_.width == outW && imgShwDlssOut_.height == outH) {
        return true;
    }
    vkDeviceWaitIdle(ctx.device);
    destroyShowcaseTargets(ctx);

    shwRenderW_ = renderW;
    shwRenderH_ = renderH;
    showcaseTemporalId_ = 0;

    VkImageUsageFlags rwUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    imgShwColorNoisy_ = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwAlbedo_     = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwSpecAlbedo_ = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwNormRough_  = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwLinDepth_   = ctx.createImage(renderW, renderH, VK_FORMAT_R32_SFLOAT, rwUsage);
    imgShwMotionVec_  = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16_SFLOAT, rwUsage);
    imgShwSpecHitDist_= ctx.createImage(renderW, renderH, VK_FORMAT_R16_SFLOAT, rwUsage);
    imgShwReactive_   = ctx.createImage(renderW, renderH, VK_FORMAT_R16_SFLOAT, rwUsage);
    imgShwNormDepth_[0] = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwNormDepth_[1] = ctx.createImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);
    imgShwDlssOut_    = ctx.createImage(outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwUsage);

    VkDeviceSize resBytes = VkDeviceSize(renderW) * VkDeviceSize(renderH) * 32u;
    for (int i = 0; i < 2; ++i) {
        shwReservoirs_[i] = ctx.createBuffer(
            resBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        AllocatedImage* imgs[] = {
            &imgShwColorNoisy_, &imgShwAlbedo_, &imgShwSpecAlbedo_, &imgShwNormRough_,
            &imgShwLinDepth_, &imgShwMotionVec_, &imgShwSpecHitDist_, &imgShwReactive_,
            &imgShwNormDepth_[0], &imgShwNormDepth_[1], &imgShwDlssOut_
        };
        for (auto* im : imgs) {
            VkContext::cmdTransitionGeneral(cmd, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
        vkCmdFillBuffer(cmd, shwReservoirs_[0].buffer, 0, resBytes, 0);
        vkCmdFillBuffer(cmd, shwReservoirs_[1].buffer, 0, resBytes, 0);
    });

    if (cachedAssets_ && cachedAccel_) {
        updateShowcaseDescriptors(ctx, *cachedAssets_, *cachedAccel_);
        updateTier3Descriptors(ctx, *cachedAssets_, *cachedAccel_);
    }
    return imgShwDlssOut_.image != VK_NULL_HANDLE;
}

void RnlRenderer::updateShowcaseDescriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel) {
    for (int pp = 0; pp < 2; ++pp) {
        VkDescriptorSet ds = shwSets_[pp];
        int prevPp = 1 - pp;

        VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &accel.tlas.handle;

        VkDescriptorBufferInfo uboInfo{paramsBuf_.buffer, 0, sizeof(GpuFrameParams)};
        VkDescriptorBufferInfo matInfo{accel.materialBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo tvInfo{accel.triVertexBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo tiInfo{accel.triIndexBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo spInfo{accel.sphereMetaBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo lsInfo{accel.lssSegMetaBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo alInfo{assets.probeAliasBuffer.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo curResInfo{shwReservoirs_[pp].buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo prevResInfo{shwReservoirs_[prevPp].buffer, 0, VK_WHOLE_SIZE};

        VkDescriptorImageInfo probeRawInfo{VK_NULL_HANDLE, assets.probeRaw.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo probeShwInfo{VK_NULL_HANDLE, assets.probeShowcase.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo marbleInfo{VK_NULL_HANDLE, assets.marbleTex.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo linSampInfo{assets.linearClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo mipSampInfo{assets.linearMipClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};

        VkDescriptorImageInfo colNoisyInfo{VK_NULL_HANDLE, imgShwColorNoisy_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo albInfo{VK_NULL_HANDLE, imgShwAlbedo_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo spAlbInfo{VK_NULL_HANDLE, imgShwSpecAlbedo_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo nrInfo{VK_NULL_HANDLE, imgShwNormRough_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo ldInfo{VK_NULL_HANDLE, imgShwLinDepth_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo mvInfo{VK_NULL_HANDLE, imgShwMotionVec_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo shInfo{VK_NULL_HANDLE, imgShwSpecHitDist_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo rmInfo{VK_NULL_HANDLE, imgShwReactive_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo curNdInfo{VK_NULL_HANDLE, imgShwNormDepth_[pp].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo prevNdInfo{VK_NULL_HANDLE, imgShwNormDepth_[prevPp].view, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet w[25]{};
        auto setBuf = [&](uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* bi) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, t, nullptr, bi, nullptr};
        };
        auto setImg = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, t, ii, nullptr, nullptr};
        };

        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
        setBuf(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &uboInfo);
        setBuf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &matInfo);
        setBuf(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tvInfo);
        setBuf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tiInfo);
        setBuf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &spInfo);
        setBuf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lsInfo);
        setBuf(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &alInfo);
        setImg(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeRawInfo);
        setImg(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeShwInfo);
        setImg(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &marbleInfo);
        setImg(11, VK_DESCRIPTOR_TYPE_SAMPLER, &linSampInfo);
        setImg(12, VK_DESCRIPTOR_TYPE_SAMPLER, &mipSampInfo);
        setImg(13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &colNoisyInfo);
        setImg(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &albInfo);
        setImg(15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &spAlbInfo);
        setImg(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &nrInfo);
        setImg(17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldInfo);
        setImg(18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mvInfo);
        setImg(19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &shInfo);
        setImg(20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rmInfo);
        setBuf(21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &curResInfo);
        setBuf(22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &prevResInfo);
        setImg(23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &curNdInfo);
        setImg(24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &prevNdInfo);

        vkUpdateDescriptorSets(ctx.device, 25, w, 0, nullptr);
    }
}

void RnlRenderer::updateTier3Descriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel) {
    VkAccelerationStructureKHR t3As = (accel.hasClas && accel.tier3Tlas.handle) ? accel.tier3Tlas.handle : accel.tlas.handle;
    VkBuffer clasVerts = (accel.hasClas && accel.clasVertexBuf.buffer) ? accel.clasVertexBuf.buffer : accel.triVertexBuf.buffer;
    VkBuffer clasTriBase = (accel.hasClas && accel.clasClusterTriBaseBuf.buffer) ? accel.clasClusterTriBaseBuf.buffer : accel.triIndexBuf.buffer;
    VkBuffer clasTriVerts = (accel.hasClas && accel.clasTriVertIndicesBuf.buffer) ? accel.clasTriVertIndicesBuf.buffer : accel.triIndexBuf.buffer;
    VkBuffer nrcInfer = nrc_.isSupported() ? nrc_.inferWeightsBuffer() : paramsBuf_.buffer;
    VkBuffer nrcSamples = nrc_.isSupported() ? nrc_.samplesBuffer() : paramsBuf_.buffer;
    VkBuffer nrcCounters = nrc_.isSupported() ? nrc_.countersBuffer() : paramsBuf_.buffer;

    // 1. Caustics RT descriptor set
    if (causticRtSet_) {
        VkWriteDescriptorSetAccelerationStructureKHR asW{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asW.accelerationStructureCount = 1; asW.pAccelerationStructures = &t3As;
        VkDescriptorBufferInfo bufs[10] = {
            {paramsBuf_.buffer, 0, sizeof(GpuFrameParams)},
            {accel.materialBuf.buffer, 0, VK_WHOLE_SIZE},
            {accel.triVertexBuf.buffer, 0, VK_WHOLE_SIZE},
            {accel.triIndexBuf.buffer, 0, VK_WHOLE_SIZE},
            {accel.sphereMetaBuf.buffer, 0, VK_WHOLE_SIZE},
            {accel.lssSegMetaBuf.buffer, 0, VK_WHOLE_SIZE},
            {assets.probeAliasBuffer.buffer, 0, VK_WHOLE_SIZE},
            {clasVerts, 0, VK_WHOLE_SIZE},
            {clasTriBase, 0, VK_WHOLE_SIZE},
            {clasTriVerts, 0, VK_WHOLE_SIZE},
        };
        VkDescriptorBufferInfo atomicBi{causticAtomicBuf_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo probeRawInfo{VK_NULL_HANDLE, assets.probeRaw.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo linSampInfo{assets.linearClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo specLutInfo{VK_NULL_HANDLE, spectralLut_.view, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet cw[15]{};
        cw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asW, causticRtSet_, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
        cw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufs[0], nullptr};
        for (uint32_t b = 2; b <= 7; ++b)
            cw[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, b, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs[b - 1], nullptr};
        cw[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 8, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeRawInfo, nullptr, nullptr};
        cw[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 9, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &linSampInfo, nullptr, nullptr};
        cw[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 10, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &specLutInfo, nullptr, nullptr};
        cw[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs[7], nullptr};
        cw[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs[8], nullptr};
        cw[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs[9], nullptr};
        cw[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticRtSet_, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicBi, nullptr};
        vkUpdateDescriptorSets(ctx.device, 15, cw, 0, nullptr);
    }

    // 2. Caustic Resolve descriptor set
    if (causticResolveSet_) {
        VkDescriptorBufferInfo atomicBi{causticAtomicBuf_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo cMap{VK_NULL_HANDLE, imgCausticMap_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet rw[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveSet_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicBi, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveSet_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &cMap, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(ctx.device, 2, rw, 0, nullptr);
    }

    // 3. Tier 3 RT descriptor sets (need G-buffers allocated from prepareShowcase)
    if (imgShwColorNoisy_.view == VK_NULL_HANDLE) return;
    for (int pp = 0; pp < 2; ++pp) {
        VkDescriptorSet ds = tier3Sets_[pp];
        int prevPp = 1 - pp;
        VkWriteDescriptorSetAccelerationStructureKHR asW{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asW.accelerationStructureCount = 1; asW.pAccelerationStructures = &t3As;

        VkDescriptorBufferInfo uboInfo{paramsBuf_.buffer, 0, sizeof(GpuFrameParams)};
        VkDescriptorBufferInfo matInfo{accel.materialBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo tvInfo{accel.triVertexBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo tiInfo{accel.triIndexBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo spInfo{accel.sphereMetaBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo lsInfo{accel.lssSegMetaBuf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo alInfo{assets.probeAliasBuffer.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo curResInfo{shwReservoirs_[pp].buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo prevResInfo{shwReservoirs_[prevPp].buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo cvBi{clasVerts, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ctbBi{clasTriBase, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ctviBi{clasTriVerts, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo nrcInfBi{nrcInfer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo nrcSmpBi{nrcSamples, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo nrcCntBi{nrcCounters, 0, VK_WHOLE_SIZE};

        VkDescriptorImageInfo probeRawInfo{VK_NULL_HANDLE, assets.probeRaw.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo probeShwInfo{VK_NULL_HANDLE, assets.probeShowcase.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo marbleInfo{VK_NULL_HANDLE, assets.marbleTex.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo linSampInfo{assets.linearClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo mipSampInfo{assets.linearMipClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo colNoisyInfo{VK_NULL_HANDLE, imgShwColorNoisy_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo albInfo{VK_NULL_HANDLE, imgShwAlbedo_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo spAlbInfo{VK_NULL_HANDLE, imgShwSpecAlbedo_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo nrInfo{VK_NULL_HANDLE, imgShwNormRough_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo ldInfo{VK_NULL_HANDLE, imgShwLinDepth_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo mvInfo{VK_NULL_HANDLE, imgShwMotionVec_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo shInfo{VK_NULL_HANDLE, imgShwSpecHitDist_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo rmInfo{VK_NULL_HANDLE, imgShwReactive_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo curNdInfo{VK_NULL_HANDLE, imgShwNormDepth_[pp].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo prevNdInfo{VK_NULL_HANDLE, imgShwNormDepth_[prevPp].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo specLutInfo{VK_NULL_HANDLE, spectralLut_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo causMapInfo{VK_NULL_HANDLE, imgCausticMap_.view, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet w[33]{};
        auto setBuf = [&](uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* bi) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, t, nullptr, bi, nullptr};
        };
        auto setImg = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0, 1, t, ii, nullptr, nullptr};
        };
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asW, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
        setBuf(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &uboInfo);
        setBuf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &matInfo);
        setBuf(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tvInfo);
        setBuf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tiInfo);
        setBuf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &spInfo);
        setBuf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lsInfo);
        setBuf(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &alInfo);
        setImg(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeRawInfo);
        setImg(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeShwInfo);
        setImg(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &marbleInfo);
        setImg(11, VK_DESCRIPTOR_TYPE_SAMPLER, &linSampInfo);
        setImg(12, VK_DESCRIPTOR_TYPE_SAMPLER, &mipSampInfo);
        setImg(13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &colNoisyInfo);
        setImg(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &albInfo);
        setImg(15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &spAlbInfo);
        setImg(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &nrInfo);
        setImg(17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldInfo);
        setImg(18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mvInfo);
        setImg(19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &shInfo);
        setImg(20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rmInfo);
        setBuf(21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &curResInfo);
        setBuf(22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &prevResInfo);
        setImg(23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &curNdInfo);
        setImg(24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &prevNdInfo);
        setImg(25, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &specLutInfo);
        setImg(26, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &causMapInfo);
        setBuf(27, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &cvBi);
        setBuf(28, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ctbBi);
        setBuf(29, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ctviBi);
        setBuf(30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &nrcInfBi);
        setBuf(31, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &nrcSmpBi);
        setBuf(32, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &nrcCntBi);
        vkUpdateDescriptorSets(ctx.device, 33, w, 0, nullptr);
    }
}

void RnlRenderer::updateRtDescriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel) {
    VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asWrite.accelerationStructureCount = 1;
    asWrite.pAccelerationStructures = &accel.tlas.handle;

    VkDescriptorBufferInfo uboInfo{paramsBuf_.buffer, 0, sizeof(GpuFrameParams)};
    VkDescriptorBufferInfo matInfo{accel.materialBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo tvInfo{accel.triVertexBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo tiInfo{accel.triIndexBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo spInfo{accel.sphereMetaBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo lsInfo{accel.lssSegMetaBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo alInfo{assets.probeAliasBuffer.buffer, 0, VK_WHOLE_SIZE};

    VkDescriptorImageInfo probeRawInfo{VK_NULL_HANDLE, assets.probeRaw.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo probeShwInfo{VK_NULL_HANDLE, assets.probeShowcase.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo marbleInfo{VK_NULL_HANDLE, assets.marbleTex.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo linSampInfo{assets.linearClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo mipSampInfo{assets.linearMipClampSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo accumInfo{VK_NULL_HANDLE, imgAccum_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo linHdrInfo{VK_NULL_HANDLE, imgLinearHdr_.view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet w[15]{};
    auto setBuf = [&](uint32_t b, VkDescriptorType t, const VkDescriptorBufferInfo* bi) {
        w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtSet_, b, 0, 1, t, nullptr, bi, nullptr};
    };
    auto setImg = [&](uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
        w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtSet_, b, 0, 1, t, ii, nullptr, nullptr};
    };

    w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, rtSet_, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
    setBuf(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &uboInfo);
    setBuf(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &matInfo);
    setBuf(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tvInfo);
    setBuf(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &tiInfo);
    setBuf(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &spInfo);
    setBuf(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lsInfo);
    setBuf(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &alInfo);
    setImg(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeRawInfo);
    setImg(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &probeShwInfo);
    setImg(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &marbleInfo);
    setImg(11, VK_DESCRIPTOR_TYPE_SAMPLER, &linSampInfo);
    setImg(12, VK_DESCRIPTOR_TYPE_SAMPLER, &mipSampInfo);
    setImg(13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &accumInfo);
    setImg(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &linHdrInfo);

    vkUpdateDescriptorSets(ctx.device, 15, w, 0, nullptr);
}

void RnlRenderer::updatePostDescriptors(const VkContext& ctx) {
    auto bindSet = [&](uint32_t idx, const AllocatedImage& src, const AllocatedImage& dst, const AllocatedImage& aux) {
        VkDescriptorBufferInfo ubo{paramsBuf_.buffer, 0, sizeof(GpuFrameParams)};
        VkDescriptorImageInfo iSrc{VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iDst{VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iAux{VK_NULL_HANDLE, aux.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[4]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSets_[idx], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSets_[idx], 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iSrc, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSets_[idx], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &iDst, nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSets_[idx], 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iAux, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx.device, 4, w, 0, nullptr);
    };

    bindSet(0, imgLinearHdr_, imgHalfA_, imgLinearHdr_);
    bindSet(1, imgHalfA_, imgQuarterA_, imgHalfA_);
    bindSet(2, imgQuarterA_, imgQuarterB_, imgQuarterA_);
    bindSet(3, imgQuarterB_, imgQuarterA_, imgQuarterB_);
    bindSet(4, imgQuarterA_, imgQuarterAcc_, imgQuarterA_);    // pass 1 (param1=0 -> 0.10*src)
    bindSet(5, imgQuarterA_, imgQuarterAcc2_, imgQuarterAcc_); // pass 2 (param1=1 -> acc + 0.10*src)
    bindSet(6, imgQuarterA_, imgQuarterAcc_, imgQuarterAcc2_); // pass 3 (param1=1 -> acc2 + 0.05*src)
    bindSet(7, imgQuarterAcc_, imgHalfA_, imgQuarterAcc_);     // upsample quarter -> half
    bindSet(8, imgHalfA_, imgHalfB_, imgHalfA_);               // blur1x half
    bindSet(9, imgHalfB_, imgHalfA_, imgHalfB_);               // blur1y half
    bindSet(10, imgHalfA_, imgFullTmp_, imgHalfA_);            // upsample half -> full
    bindSet(11, imgFullTmp_, imgFullPing_, imgFullTmp_);       // blur1x full
    bindSet(12, imgFullPing_, imgFullTmp_, imgFullPing_);      // blur1y full
    bindSet(13, imgFullTmp_, imgFinal_, imgLinearHdr_);        // finish pass
}

void RnlRenderer::dispatchPostOp(
    VkCommandBuffer cmd,
    uint32_t setIndex,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t dstW,
    uint32_t dstH,
    uint32_t op,
    float p0,
    float p1)
{
    struct Push {
        uint32_t srcW, srcH, dstW, dstH, op;
        float param0, param1;
        uint32_t pad;
    } pc{srcW, srcH, dstW, dstH, op, p0, p1, 0};

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout_, 0, 1, &postSets_[setIndex], 0, nullptr);
    vkCmdPushConstants(cmd, postPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (dstW + 15u) / 16u, (dstH + 15u) / 16u, 1u);
    cmdComputeBarrier(cmd);
}

void RnlRenderer::renderToImages(
    VkCommandBuffer cmd,
    const RnlScene& scene,
    const RnlView& view,
    const RnlView& prevView,
    const RnlOptrad& optrad,
    const RenderSettings& settings)
{
    if (queryPoolValid_ && hasTimedFrame_ && cachedCtx_) {
        uint64_t ts[4]{};
        if (vkGetQueryPoolResults(cachedCtx_->device, queryPool_, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double nsToMs = double(timestampPeriodNs_) * 1e-6;
            if (ts[1] >= ts[0]) lastStats_.rtPassMs = float(double(ts[1] - ts[0]) * nsToMs);
            if (ts[2] >= ts[1]) lastStats_.dlssPassMs = float(double(ts[2] - ts[1]) * nsToMs);
            if (ts[3] >= ts[2]) lastStats_.postPassMs = float(double(ts[3] - ts[2]) * nsToMs);
            if (ts[3] >= ts[0]) lastStats_.totalGpuMs = float(double(ts[3] - ts[0]) * nsToMs);
        }
        lastStats_.reflex = dlss_.queryReflexTelemetry();
    }
    if (queryPoolValid_) {
        vkCmdResetQueryPool(cmd, queryPool_, 0, 4);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 0);
    }

    auto packCam = [&](const RnlView& vw, float vp[4], float vd[4], float hv[4], float vv[4]) {
        vp[0] = static_cast<float>(vw.vp[0]); vp[1] = static_cast<float>(vw.vp[1]); vp[2] = static_cast<float>(vw.vp[2]);
        vp[3] = static_cast<float>(vw.vfore);
        vd[0] = static_cast<float>(vw.vdir[0]); vd[1] = static_cast<float>(vw.vdir[1]); vd[2] = static_cast<float>(vw.vdir[2]);
        vd[3] = static_cast<float>(vw.hoff);
        hv[0] = static_cast<float>(vw.hvec[0]); hv[1] = static_cast<float>(vw.hvec[1]); hv[2] = static_cast<float>(vw.hvec[2]);
        hv[3] = static_cast<float>(vw.voff);
        vv[0] = static_cast<float>(vw.vvec[0]); vv[1] = static_cast<float>(vw.vvec[1]); vv[2] = static_cast<float>(vw.vvec[2]);
        vv[3] = static_cast<float>(optrad.pixelJitter);
    };

    bool isShowcase = (settings.tier != RenderTier::ReferenceParity);
    RnlView effView = adjustViewAspectForTarget(view, targetW_, targetH_, isShowcase);
    RnlView effPrevView = adjustViewAspectForTarget(prevView, targetW_, targetH_, isShowcase);

    GpuFrameParams fp{};
    fp.width = targetW_;
    fp.height = targetH_;
    fp.frameIndex = static_cast<uint32_t>(settings.frameIndex);
    fp.accumCount = accumCount_;
    fp.sampleBatch = settings.sampleBatch;
    fp.mode = static_cast<uint32_t>(settings.tier);
    fp.maxBounces = settings.maxBounces;
    fp.genwormLssCount = static_cast<uint32_t>(scene.lssSegments.size() - 12); // coltop=12 at tail
    packCam(effView, fp.camVp, fp.camVdir, fp.camHvec, fp.camVvec);
    packCam(effPrevView, fp.prevCamVp, fp.prevCamVdir, fp.prevCamHvec, fp.prevCamVvec);

    fp.boxEnvMin[0] = scene.boxEnvMin[0]; fp.boxEnvMin[1] = scene.boxEnvMin[1]; fp.boxEnvMin[2] = scene.boxEnvMin[2];
    fp.boxEnvMin[3] = 0.0f;
    fp.boxEnvMax[0] = scene.boxEnvMax[0]; fp.boxEnvMax[1] = scene.boxEnvMax[1]; fp.boxEnvMax[2] = scene.boxEnvMax[2];
    fp.boxEnvMax[3] = (settings.tier == RenderTier::ReferenceParity) ? 1.0f : settings.splitWipeX;

    fp.pflareHaFrac = settings.pflareHaFrac;
    fp.pflareShoulder = settings.pflareShoulder;
    fp.pflareVigR0 = settings.pflareVigR0;
    fp.pflareVigR1 = settings.pflareVigR1;
    fp.pflareGamma = settings.pflareGamma;
    fp.exposureScale = settings.exposureScale;
    fp.useShowcaseMips = (settings.tier != RenderTier::ReferenceParity) ? 1u : 0u;
    fp.enableDampedMv = settings.enableVirtualMv ? 1u : 0u;
    if (!isShowcase && settings.preserveHdrExtended) {
        fp.showcaseFlags |= 8u;
    }

    lastStats_.dlssRrUsed = false;
    lastStats_.dlssSrUsed = false;
    lastStats_.renderWidth = targetW_;
    lastStats_.renderHeight = targetH_;

    if (!isShowcase) {
        cmdUploadUbo(cmd, paramsBuf_.buffer, &fp, sizeof(fp));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeLayout_, 0, 1, &rtSet_, 0, nullptr);
        vkCmdTraceRaysKHR(cmd, &sbtRaygen_, &sbtMiss_, &sbtHit_, &sbtCallable_, targetW_, targetH_, 1);
        cmdFullBarrier(cmd);
        accumCount_ += settings.sampleBatch;

        if (queryPoolValid_) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 1);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 2);
        }
    } else {
        // Tier 2 Blackwell Showcase (prepareShowcase must have been called before command buffer recording)
        bool wantRr = settings.enableDlssRr && dlss_.hasDlssRr();
        bool wantSr = !wantRr && settings.dlssMode != 0u && dlss_.hasDlss();
        uint32_t renderW = (shwRenderW_ > 0) ? shwRenderW_ : targetW_;
        uint32_t renderH = (shwRenderH_ > 0) ? shwRenderH_ : targetH_;
        lastStats_.renderWidth = renderW;
        lastStats_.renderHeight = renderH;

        float jx = 0.0f, jy = 0.0f;
        if (wantRr || wantSr || accumCount_ > 0u) {
            uint32_t hi = (showcaseTemporalId_ % 16u) + 1u;
            jx = haltonSeq(hi, 2u) - 0.5f;
            jy = haltonSeq(hi, 3u) - 0.5f;
        }
        bool doReset = settings.temporalReset || (showcaseTemporalId_ == 0u);
        uint32_t shwFlags = 0u;
        if (settings.enableSer) shwFlags |= 1u;
        if (settings.enableRestirDi) shwFlags |= 2u;
        if (settings.enableVirtualMv) shwFlags |= 4u;
        if (settings.pflareGamma <= 1.01f || settings.preserveHdrExtended) shwFlags |= 8u; // Linear HDR scRGB output
        if (doReset) shwFlags |= 16u;
        if (!wantRr && !wantSr) shwFlags |= 32u; // Static progressive accum if DLSS off
        if (!wantRr && wantSr) shwFlags |= 64u;  // Output inverted-Z NDC depth for sl.dlss SR

        fp.width = renderW;
        fp.height = renderH;
        fp.jitterNearFar[0] = jx;
        fp.jitterNearFar[1] = jy;
        fp.jitterNearFar[2] = 0.05f;
        fp.jitterNearFar[3] = 1000.0f;
        fp.showcaseFlags = shwFlags;
        fp.showcaseTemporalId = showcaseTemporalId_;
        fp.invRenderSize[0] = 1.0f / float(renderW);
        fp.invRenderSize[1] = 1.0f / float(renderH);

        cmdUploadUbo(cmd, paramsBuf_.buffer, &fp, sizeof(fp));

        bool isTier3 = (settings.tier == RenderTier::Tier3Neural);
        if (isTier3 && shwRenderW_ > 0) {
            bool clasReady = settings.enableClas && cachedAccel_ && cachedAccel_->hasClas;
            bool nrcReady = settings.enableNrc && nrc_.isSupported();
            lastStats_.tier3ClasActive = clasReady;
            lastStats_.clasClusterCount = clasReady ? cachedAccel_->clasClusterCount : 0u;

            if (nrcReady) nrc_.prepareFrame(cmd);

            if (settings.enableCaustics) {
                vkCmdFillBuffer(cmd, causticAtomicBuf_.buffer, 0, 512u * 512u * 3u * sizeof(uint32_t), 0);
                VkMemoryBarrier2 tBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                tBar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                tBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                tBar.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
                tBar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &tBar;
                vkCmdPipelineBarrier2(cmd, &dep);

                struct CausticPush { uint32_t pw, ph, ms, fc; float ds, cb; } cp{
                    512u, 512u, 512u, causticStep_, settings.dispersionStrength, settings.causticIntensity};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, causticRtPipe_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, causticRtPipeLayout_, 0, 1, &causticRtSet_, 0, nullptr);
                vkCmdPushConstants(cmd, causticRtPipeLayout_, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(cp), &cp);
                vkCmdTraceRaysKHR(cmd, &causticSbtRaygen_, &causticSbtMiss_, &causticSbtHit_, &causticSbtCallable_, 512u, 512u, 1u);
                cmdFullBarrier(cmd);

                struct CausticResolvePush { uint32_t ms, rst; float alpha, cmax; } rp{
                    512u, (doReset || causticStep_ == 0u) ? 1u : 0u, 0.20f, 32.0f};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticResolvePipe_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticResolvePipeLayout_, 0, 1, &causticResolveSet_, 0, nullptr);
                vkCmdPushConstants(cmd, causticResolvePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
                vkCmdDispatch(cmd, 32u, 32u, 1u);
                cmdFullBarrier(cmd);
                causticStep_++;
            }

            uint32_t t3Flags = 0u;
            if (clasReady) t3Flags |= 1u;
            if (settings.enableCaustics) t3Flags |= 2u;
            if (nrcReady) t3Flags |= 4u;
            if (settings.enableSpectral) t3Flags |= 8u;

            struct Tier3Push {
                uint32_t wOff[4];
                uint32_t bOff[4];
                uint32_t flags;
                uint32_t nrcSteps;
                float dispStrength;
                float causticInt;
            } t3p{};
            if (nrcReady) {
                const auto& wo = nrc_.inferWeightOffsets();
                const auto& bo = nrc_.inferBiasOffsets();
                for (uint32_t l = 0; l < 3; ++l) { t3p.wOff[l] = wo[l]; t3p.bOff[l] = bo[l]; }
            }
            t3p.flags = t3Flags;
            t3p.nrcSteps = nrcReady ? nrc_.stepCount() : 0u;
            t3p.dispStrength = settings.dispersionStrength;
            t3p.causticInt = settings.causticIntensity;

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, tier3Pipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, tier3PipeLayout_, 0, 1, &tier3Sets_[showcasePingPong_], 0, nullptr);
            vkCmdPushConstants(cmd, tier3PipeLayout_, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(t3p), &t3p);
            vkCmdTraceRaysKHR(cmd, &tier3SbtRaygen_, &tier3SbtMiss_, &tier3SbtHit_, &tier3SbtCallable_, renderW, renderH, 1u);
            cmdFullBarrier(cmd);

            if (nrcReady && cachedCtx_) {
                nrc_.trainAndSyncInferWeights(*cachedCtx_, cmd, settings.nrcLearningRate);
            }
        } else if (shwRenderW_ > 0) {
            lastStats_.tier3ClasActive = false;
            lastStats_.clasClusterCount = 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, shwPipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, shwPipeLayout_, 0, 1, &shwSets_[showcasePingPong_], 0, nullptr);
            vkCmdTraceRaysKHR(cmd, &shwSbtRaygen_, &shwSbtMiss_, &shwSbtHit_, &shwSbtCallable_, renderW, renderH, 1);
            cmdFullBarrier(cmd);
        }

        if (queryPoolValid_) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 1);
        }

        bool dlssRan = false;
        if ((wantRr || wantSr) && shwRenderW_ > 0) {
            uint32_t effMode = dlss_.resolveSupportedMode(targetW_, targetH_, settings.dlssMode, wantRr);
            dlss_.setConstants(effView, effPrevView, jx, jy, 0.05f, 1000.0f, doReset);
            if (wantRr) {
                DlssRrInputs rrIn{};
                rrIn.colorIn = &imgShwColorNoisy_;
                rrIn.colorOut = &imgShwDlssOut_;
                rrIn.linearDepth = &imgShwLinDepth_;
                rrIn.motionVectors = &imgShwMotionVec_;
                rrIn.albedo = &imgShwAlbedo_;
                rrIn.specularAlbedo = &imgShwSpecAlbedo_;
                rrIn.normalRoughness = &imgShwNormRough_;
                rrIn.specHitDistance = &imgShwSpecHitDist_;
                rrIn.reactiveMask = &imgShwReactive_;
                dlssRan = dlss_.evaluateDlssRr(cmd, renderW, renderH, targetW_, targetH_, effMode, effView, rrIn);
                lastStats_.dlssRrUsed = dlssRan;
            } else if (wantSr) {
                dlssRan = dlss_.evaluateDlssSr(cmd, renderW, renderH, targetW_, targetH_, effMode,
                    imgShwColorNoisy_, imgShwDlssOut_, imgShwLinDepth_, imgShwMotionVec_);
                lastStats_.dlssSrUsed = dlssRan;
            }
            cmdFullBarrier(cmd);
        }

        if (queryPoolValid_) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 2);
        }

        const AllocatedImage& srcHdr = dlssRan ? imgShwDlssOut_ : imgShwColorNoisy_;
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(srcHdr.width), int32_t(srcHdr.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {int32_t(targetW_), int32_t(targetH_), 1};
        vkCmdBlitImage(cmd, srcHdr.image, VK_IMAGE_LAYOUT_GENERAL, imgLinearHdr_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
        cmdFullBarrier(cmd);

        showcasePingPong_ = 1u - showcasePingPong_;
        showcaseTemporalId_++;
        accumCount_++;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeline_);
    if (settings.enablePflare && (!isShowcase || settings.pflareHaFrac > 0.001f)) {
        const uint32_t hw = imgHalfA_.width, hh = imgHalfA_.height;
        const uint32_t qw = imgQuarterA_.width, qh = imgQuarterA_.height;

        // 2x downsample (W -> W/2 -> W/4)
        dispatchPostOp(cmd, 0, targetW_, targetH_, hw, hh, 0);
        dispatchPostOp(cmd, 1, hw, hh, qw, qh, 0);

        const float f = settings.pflareHaFrac;
        const float w1 = 0.4f * f;
        const float w2 = 0.4f * f;
        const float w3 = 0.2f * f;

        // Tier 1 keeps exact 1998 pflare cascade (8 / 30 / 70); Tier 2 Showcase uses 10-pass half-res bloom
        const int p1 = isShowcase ? 2 : 8;
        const int p2 = isShowcase ? 4 : 22;
        const int p3 = isShowcase ? 4 : 40;
        int totalBlurIdx = 0;

        for (int p = 0; p < p1; ++p, ++totalBlurIdx) {
            dispatchPostOp(cmd, (totalBlurIdx % 2 == 0) ? 2u : 3u, qw, qh, qw, qh, 1);
        }
        dispatchPostOp(cmd, 4, qw, qh, qw, qh, 5, w1, 0.0f);

        for (int p = 0; p < p2; ++p, ++totalBlurIdx) {
            dispatchPostOp(cmd, (totalBlurIdx % 2 == 0) ? 2u : 3u, qw, qh, qw, qh, 1);
        }
        dispatchPostOp(cmd, 5, qw, qh, qw, qh, 5, w2, 1.0f);

        for (int p = 0; p < p3; ++p, ++totalBlurIdx) {
            dispatchPostOp(cmd, (totalBlurIdx % 2 == 0) ? 2u : 3u, qw, qh, qw, qh, 1);
        }
        dispatchPostOp(cmd, 6, qw, qh, qw, qh, 5, w3, 1.0f);

        // 2x upsample + smoothing
        dispatchPostOp(cmd, 7, qw, qh, hw, hh, 4);
        dispatchPostOp(cmd, 8, hw, hh, hw, hh, 2);
        dispatchPostOp(cmd, 9, hw, hh, hw, hh, 3);

        dispatchPostOp(cmd, 10, hw, hh, targetW_, targetH_, 4);
        if (!isShowcase) {
            dispatchPostOp(cmd, 11, targetW_, targetH_, targetW_, targetH_, 2);
            dispatchPostOp(cmd, 12, targetW_, targetH_, targetW_, targetH_, 3);
        }

        dispatchPostOp(cmd, 13, targetW_, targetH_, targetW_, targetH_, 6, 1.0f, 0.0f);
    } else {
        dispatchPostOp(cmd, 13, targetW_, targetH_, targetW_, targetH_, 6, 0.0f, 0.0f);
    }

    if (queryPoolValid_) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, 3);
        hasTimedFrame_ = true;
    }
}

bool RnlRenderer::renderFrameAndReadback(
    const VkContext& ctx,
    const RnlScene& scene,
    const RnlView& view,
    const RnlView& prevView,
    const RnlOptrad& optrad,
    const RenderSettings& settings,
    uint32_t totalSpp,
    std::vector<float>* outRawHdrRgba,
    std::vector<float>* outFinalRgba)
{
    resetAccumulation();
    prepareShowcase(ctx, settings);
    RenderSettings s = settings;
    uint32_t remaining = std::max(1u, totalSpp);
    uint32_t iter = 0;
    while (remaining > 0) {
        uint32_t batch = (settings.tier == RenderTier::ReferenceParity) ? std::min(remaining, std::max(1u, settings.sampleBatch)) : 1u;
        s.sampleBatch = batch;
        s.temporalReset = (iter == 0);
        if (settings.tier != RenderTier::ReferenceParity) {
            dlss_.beginFrame(iter, false, false);
        }
        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            renderToImages(cmd, scene, view, prevView, optrad, s);
        });
        remaining -= batch;
        ++iter;
    }

    // Readback GPU query stats cleanly after final immediateSubmit completes
    if (queryPoolValid_ && hasTimedFrame_) {
        uint64_t ts[4]{};
        if (vkGetQueryPoolResults(ctx.device, queryPool_, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double nsToMs = double(timestampPeriodNs_) * 1e-6;
            if (ts[1] >= ts[0]) lastStats_.rtPassMs = float(double(ts[1] - ts[0]) * nsToMs);
            if (ts[2] >= ts[1]) lastStats_.dlssPassMs = float(double(ts[2] - ts[1]) * nsToMs);
            if (ts[3] >= ts[2]) lastStats_.postPassMs = float(double(ts[3] - ts[2]) * nsToMs);
            if (ts[3] >= ts[0]) lastStats_.totalGpuMs = float(double(ts[3] - ts[0]) * nsToMs);
        }
    }

    size_t floats = size_t(targetW_) * size_t(targetH_) * 4;
    if (outRawHdrRgba) {
        outRawHdrRgba->resize(floats);
        ctx.readbackImageData(imgLinearHdr_, outRawHdrRgba->data(), floats * sizeof(float));
    }
    if (outFinalRgba) {
        outFinalRgba->resize(floats);
        ctx.readbackImageData(imgFinal_, outFinalRgba->data(), floats * sizeof(float));
    }
    return ctx.validationErrorCount == 0;
}

void cmdComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void cmdUploadUbo(VkCommandBuffer cmd, VkBuffer buf, const void* data, VkDeviceSize size) {
    vkCmdUpdateBuffer(cmd, buf, 0, size, data);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

RnlView adjustViewAspectForTarget(const RnlView& vw, uint32_t targetW, uint32_t targetH, bool isShowcase) {
    if (!isShowcase || targetW == 0 || targetH == 0) return vw;
    RnlView out = vw;
    double vLen = std::sqrt(vw.vvec[0] * vw.vvec[0] + vw.vvec[1] * vw.vvec[1] + vw.vvec[2] * vw.vvec[2]);
    double hLen = std::sqrt(vw.hvec[0] * vw.hvec[0] + vw.hvec[1] * vw.hvec[1] + vw.hvec[2] * vw.hvec[2]);
    if (vLen > 1e-8 && hLen > 1e-8) {
        double targetAspect = double(targetW) / double(targetH);
        double desiredHLen = vLen * targetAspect;
        double s = desiredHLen / hLen;
        out.hvec[0] *= s;
        out.hvec[1] *= s;
        out.hvec[2] *= s;
        out.hoff = 0.0;
        out.voff = 0.0;
    }
    return out;
}

} // namespace rnl
