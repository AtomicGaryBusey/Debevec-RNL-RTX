#pragma once

#include "platform/vk_context.h"

#include <string>

namespace rnl {

struct HdrDisplaySettings {
    bool hdrEnabled = false;
    bool useHdr10Pq = false; // false = scRGB-16F (preferred), true = HDR10 ST.2084 10-bit
    float paperWhiteNits = 220.0f;
    float maxNits = 1000.0f;
    float contrast = 1.08f;
    float sparkleBoost = 1.35f;
    float vibrance = 1.15f;
    float sdrShoulder = 0.75f;
};

class HdrDisplayPass {
public:
    bool init(const VkContext& ctx, const std::string& shaderDir, std::string* err = nullptr);
    void shutdown(const VkContext& ctx);

    void draw(
        const VkContext& ctx,
        VkCommandBuffer cmd,
        const AllocatedImage& srcHdr,
        VkImageView dstView,
        VkFormat dstFormat,
        VkExtent2D dstExtent,
        const HdrDisplaySettings& cfg);

    void compositeUi(
        const VkContext& ctx,
        VkCommandBuffer cmd,
        const AllocatedImage& hudlessImg,
        const AllocatedImage& uiImg,
        VkImageView dstView,
        VkFormat dstFormat,
        VkExtent2D dstExtent,
        const HdrDisplaySettings& cfg);

    const VkShaderModuleCreateInfo& imguiFragCreateInfo(VkFormat swapFmt) const;

private:
    struct FormatPipelines {
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkPipeline compPipe = VK_NULL_HANDLE;
    };

    const FormatPipelines* ensurePipeline(const VkContext& ctx, VkFormat fmt);

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkShaderModule vertMod_ = VK_NULL_HANDLE;
    VkShaderModule fragMod_ = VK_NULL_HANDLE;
    VkShaderModule compFragMod_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;
    std::vector<FormatPipelines> pipelines_;

    std::vector<uint32_t> imguiScRgbSpv_;
    std::vector<uint32_t> imguiHdr10Spv_;
    VkShaderModuleCreateInfo imguiScRgbCi_{};
    VkShaderModuleCreateInfo imguiHdr10Ci_{};
    VkShaderModuleCreateInfo imguiEmptyCi_{};
};

} // namespace rnl
