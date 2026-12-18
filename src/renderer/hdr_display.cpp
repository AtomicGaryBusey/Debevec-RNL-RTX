#include "renderer/hdr_display.h"

#include <algorithm>
#include <cstdio>
#include <fstream>

namespace rnl {

namespace {

bool loadSpvWords(const std::string& path, std::vector<uint32_t>& outWords) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    outWords.resize(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0);
    return ifs.read(reinterpret_cast<char*>(outWords.data()), sz).good();
}

VkShaderModule createShaderModuleFromFile(VkDevice dev, const std::string& path) {
    std::vector<uint32_t> words;
    if (!loadSpvWords(path, words)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = words.size() * sizeof(uint32_t);
    smci.pCode = words.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

struct alignas(16) HdrDisplayPushGpu {
    float dstRect[4];
    uint32_t outMode;
    float paperWhiteNits;
    float maxNits;
    float contrast;
    float hdrSparkle;
    float hdrVibrance;
    float hdrShoulder;
    float sdrHighlightRoll;
};

} // namespace

bool HdrDisplayPass::init(const VkContext& ctx, const std::string& shaderDir, std::string* err) {
    vertMod_ = createShaderModuleFromFile(ctx.device, shaderDir + "/hdr_display_vert.spv");
    fragMod_ = createShaderModuleFromFile(ctx.device, shaderDir + "/hdr_display_frag.spv");
    compFragMod_ = createShaderModuleFromFile(ctx.device, shaderDir + "/hdr_display_composite_frag.spv");
    if (!vertMod_ || !fragMod_ || !compFragMod_) {
        if (err) *err = "Failed to load hdr_display SPIR-V shaders from " + shaderDir;
        return false;
    }

    if (loadSpvWords(shaderDir + "/imgui_scrgb_frag.spv", imguiScRgbSpv_)) {
        imguiScRgbCi_ = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        imguiScRgbCi_.codeSize = imguiScRgbSpv_.size() * sizeof(uint32_t);
        imguiScRgbCi_.pCode = imguiScRgbSpv_.data();
    }
    if (loadSpvWords(shaderDir + "/imgui_hdr10_frag.spv", imguiHdr10Spv_)) {
        imguiHdr10Ci_ = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        imguiHdr10Ci_.codeSize = imguiHdr10Spv_.size() * sizeof(uint32_t);
        imguiHdr10Ci_.pCode = imguiHdr10Spv_.data();
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(ctx.device, &sci, nullptr, &sampler_) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding bindings[4]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    for (uint32_t b = 1; b < 4; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 4;
    dlci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx.device, &dlci, nullptr, &dsl_) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(HdrDisplayPushGpu);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &pipeLayout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize poolSizes[2] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 2},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descPool_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl_;
    if (vkAllocateDescriptorSets(ctx.device, &dsai, &descSet_) != VK_SUCCESS) return false;

    VkDescriptorImageInfo sampInfo{};
    sampInfo.sampler = sampler_;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = descSet_;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w.pImageInfo = &sampInfo;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);

    return ensurePipeline(ctx, ctx.swapchainFormat);
}

void HdrDisplayPass::shutdown(const VkContext& ctx) {
    if (!ctx.device) return;
    if (compPipe_) { vkDestroyPipeline(ctx.device, compPipe_, nullptr); compPipe_ = VK_NULL_HANDLE; }
    if (pipe_) { vkDestroyPipeline(ctx.device, pipe_, nullptr); pipe_ = VK_NULL_HANDLE; }
    if (descPool_) { vkDestroyDescriptorPool(ctx.device, descPool_, nullptr); descPool_ = VK_NULL_HANDLE; }
    if (pipeLayout_) { vkDestroyPipelineLayout(ctx.device, pipeLayout_, nullptr); pipeLayout_ = VK_NULL_HANDLE; }
    if (dsl_) { vkDestroyDescriptorSetLayout(ctx.device, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
    if (sampler_) { vkDestroySampler(ctx.device, sampler_, nullptr); sampler_ = VK_NULL_HANDLE; }
    if (compFragMod_) { vkDestroyShaderModule(ctx.device, compFragMod_, nullptr); compFragMod_ = VK_NULL_HANDLE; }
    if (fragMod_) { vkDestroyShaderModule(ctx.device, fragMod_, nullptr); fragMod_ = VK_NULL_HANDLE; }
    if (vertMod_) { vkDestroyShaderModule(ctx.device, vertMod_, nullptr); vertMod_ = VK_NULL_HANDLE; }
    pipeFormat_ = VK_FORMAT_UNDEFINED;
    boundSrcView_ = VK_NULL_HANDLE;
    boundHudlessView_ = VK_NULL_HANDLE;
    boundUiView_ = VK_NULL_HANDLE;
}

bool HdrDisplayPass::ensurePipeline(const VkContext& ctx, VkFormat fmt) {
    if (fmt == VK_FORMAT_UNDEFINED) return false;
    if (pipe_ && compPipe_ && pipeFormat_ == fmt) return true;
    if (pipe_ || compPipe_) {
        vkDeviceWaitIdle(ctx.device);
        if (compPipe_) { vkDestroyPipeline(ctx.device, compPipe_, nullptr); compPipe_ = VK_NULL_HANDLE; }
        if (pipe_) { vkDestroyPipeline(ctx.device, pipe_, nullptr); pipe_ = VK_NULL_HANDLE; }
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod_;
    stages[0].pName = "vsMain";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod_;
    stages[1].pName = "fsMain";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cbAtt;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dynStates;

    VkPipelineRenderingCreateInfoKHR rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &fmt;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dy;
    gpci.layout = pipeLayout_;

    if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe_) != VK_SUCCESS) {
        return false;
    }
    stages[1].module = compFragMod_;
    stages[1].pName = "fsCompositeUi";
    if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &compPipe_) != VK_SUCCESS) {
        vkDestroyPipeline(ctx.device, pipe_, nullptr);
        pipe_ = VK_NULL_HANDLE;
        return false;
    }
    pipeFormat_ = fmt;
    return true;
}

void HdrDisplayPass::draw(
    const VkContext& ctx,
    VkCommandBuffer cmd,
    const AllocatedImage& srcHdr,
    VkImageView dstView,
    VkFormat dstFormat,
    VkExtent2D dstExtent,
    const HdrDisplaySettings& cfg)
{
    if (!ensurePipeline(ctx, dstFormat) || srcHdr.view == VK_NULL_HANDLE || dstExtent.width == 0 || dstExtent.height == 0) {
        return;
    }

    if (boundSrcView_ != srcHdr.view) {
        VkDescriptorImageInfo imgInfo{VK_NULL_HANDLE, srcHdr.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[3]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet_, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imgInfo, nullptr, nullptr};
        uint32_t wCnt = 1;
        if (boundHudlessView_ == VK_NULL_HANDLE) {
            writes[wCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet_, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imgInfo, nullptr, nullptr};
        }
        if (boundUiView_ == VK_NULL_HANDLE) {
            writes[wCnt++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet_, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imgInfo, nullptr, nullptr};
        }
        vkUpdateDescriptorSets(ctx.device, wCnt, writes, 0, nullptr);
        boundSrcView_ = srcHdr.view;
    }

    float scale = std::min(float(dstExtent.width) / float(srcHdr.width), float(dstExtent.height) / float(srcHdr.height));
    float fracW = (float(srcHdr.width) * scale) / float(dstExtent.width);
    float fracH = (float(srcHdr.height) * scale) / float(dstExtent.height);
    float offX = 0.5f * (1.0f - fracW);
    float offY = 0.5f * (1.0f - fracH);

    uint32_t outMode = 0u;
    if (cfg.hdrEnabled && dstFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32) outMode = 2u;
    else if (cfg.hdrEnabled && dstFormat == VK_FORMAT_R16G16B16A16_SFLOAT) outMode = 1u;

    HdrDisplayPushGpu push{};
    push.dstRect[0] = offX;
    push.dstRect[1] = offY;
    push.dstRect[2] = (fracW > 1e-5f) ? (1.0f / fracW) : 1.0f;
    push.dstRect[3] = (fracH > 1e-5f) ? (1.0f / fracH) : 1.0f;
    push.outMode = outMode;
    push.paperWhiteNits = std::clamp(cfg.paperWhiteNits, 80.0f, 600.0f);
    push.maxNits = std::max(push.paperWhiteNits + 20.0f, std::clamp(cfg.maxNits, 200.0f, 4000.0f));
    push.contrast = std::clamp(cfg.contrast, 1.0f, 1.6f);
    push.hdrSparkle = std::clamp(cfg.sparkleBoost, 1.0f, 3.0f);
    push.hdrVibrance = std::clamp(cfg.vibrance, 0.8f, 1.8f);
    push.hdrShoulder = cfg.sdrShoulder;
    push.sdrHighlightRoll = 0.0f;

    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = dstView;
    att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, dstExtent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;

    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout_, 0, 1, &descSet_, 0, nullptr);

    VkViewport vp{0.0f, 0.0f, float(dstExtent.width), float(dstExtent.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, dstExtent};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
}

void HdrDisplayPass::compositeUi(
    const VkContext& ctx,
    VkCommandBuffer cmd,
    const AllocatedImage& hudlessImg,
    const AllocatedImage& uiImg,
    VkImageView dstView,
    VkFormat dstFormat,
    VkExtent2D dstExtent,
    const HdrDisplaySettings& cfg)
{
    if (!ensurePipeline(ctx, dstFormat) || hudlessImg.view == VK_NULL_HANDLE || uiImg.view == VK_NULL_HANDLE ||
        dstExtent.width == 0 || dstExtent.height == 0) {
        return;
    }
    if (boundHudlessView_ != hudlessImg.view || boundUiView_ != uiImg.view) {
        VkDescriptorImageInfo iHud{VK_NULL_HANDLE, hudlessImg.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo iUi{VK_NULL_HANDLE, uiImg.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet_, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iHud, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet_, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &iUi, nullptr, nullptr},
        };
        vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
        boundHudlessView_ = hudlessImg.view;
        boundUiView_ = uiImg.view;
    }

    uint32_t outMode = 0u;
    if (cfg.hdrEnabled && dstFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32) outMode = 2u;
    else if (cfg.hdrEnabled && dstFormat == VK_FORMAT_R16G16B16A16_SFLOAT) outMode = 1u;

    HdrDisplayPushGpu push{};
    push.outMode = outMode;
    push.paperWhiteNits = std::clamp(cfg.paperWhiteNits, 80.0f, 600.0f);
    push.maxNits = std::max(push.paperWhiteNits + 20.0f, std::clamp(cfg.maxNits, 200.0f, 4000.0f));

    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = dstView;
    att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, dstExtent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;

    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, compPipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout_, 0, 1, &descSet_, 0, nullptr);

    VkViewport vp{0.0f, 0.0f, float(dstExtent.width), float(dstExtent.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, dstExtent};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
}

const VkShaderModuleCreateInfo& HdrDisplayPass::imguiFragCreateInfo(VkFormat swapFmt) const {
    if (swapFmt == VK_FORMAT_R16G16B16A16_SFLOAT && imguiScRgbCi_.sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
        return imguiScRgbCi_;
    }
    if (swapFmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && imguiHdr10Ci_.sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
        return imguiHdr10Ci_;
    }
    return imguiEmptyCi_;
}

} // namespace rnl
