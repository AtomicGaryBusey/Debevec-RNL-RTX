#pragma once

#include "platform/vk_context.h"
#include "renderer/probe_preprocessor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rnl {

struct Av1ExportConfig {
    std::string outputPath;
    uint32_t width = 1920;
    uint32_t height = 1080;
    uint32_t fps = 60;
    uint32_t gopLength = 60;
    uint32_t constantQIndex = 24;
    float paperWhiteNits = 203.0f;
    float maxNits = 1000.0f;
    float exposureScale = 1.0f;
    bool enableQuantizationMap = true;
};

class Av1Exporter {
public:
    bool open(
        const VkContext& ctx,
        const RnlGpuAssets& assets,
        const std::string& shaderDir,
        const Av1ExportConfig& cfg,
        std::string* err = nullptr);

    /// Converts `hdrLinearImg` (RGBA32F/16F in GENERAL layout) to P010 on graphics/compute queue,
    /// encodes 10-bit AV1 on Queue 4 (VK_QUEUE_VIDEO_ENCODE_BIT_KHR), reads OBU from memTypeHostCached
    /// bitstream buffer, and muxes into HDR10 MP4/MKV via libavformat.
    bool submitFrame(
        const VkContext& ctx,
        const AllocatedImage& hdrLinearImg,
        float creditsAlpha,
        std::string* err = nullptr);

    bool close(const VkContext& ctx, std::string* err = nullptr);

    uint32_t encodedFrameCount() const { return frameIndex_; }
    uint64_t totalBitstreamBytes() const { return totalBytes_; }
    bool quantizationMapActive() const { return useQMap_; }

private:
    bool createP010Pipeline(const VkContext& ctx, const std::string& shaderDir, uint32_t creditsW, uint32_t creditsH, std::string* err);
    bool initVulkanVideoSession(const VkContext& ctx, std::string* err);
    bool openMuxer(const std::vector<uint8_t>& seqHdrObu, std::string* err);

    Av1ExportConfig cfg_{};
    bool isOpen_ = false;
    uint32_t frameIndex_ = 0;
    uint64_t totalBytes_ = 0;
    uint32_t dpbSlotPing_ = 0;
    uint32_t codedW_ = 0;
    uint32_t codedH_ = 0;
    uint32_t creditsW_ = 0;
    uint32_t creditsH_ = 0;

    // P010 pack compute pass (Graphics/Compute queue -> Copy into VIDEO_ENCODE_SRC P010)
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout p010Dsl_ = VK_NULL_HANDLE;
    VkDescriptorSet p010Set_ = VK_NULL_HANDLE;
    VkPipelineLayout p010PipeLayout_ = VK_NULL_HANDLE;
    VkPipeline p010Pipeline_ = VK_NULL_HANDLE;
    VkImageView boundHdrView_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout qMapDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet qMapSet_ = VK_NULL_HANDLE;
    VkPipelineLayout qMapPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline qMapPipeline_ = VK_NULL_HANDLE;
    bool useQMap_ = false;
    uint32_t qMapW_ = 0;
    uint32_t qMapH_ = 0;
    uint32_t qMapRowStride_ = 0;
    uint32_t qMapTexelW_ = 0;
    uint32_t qMapTexelH_ = 0;
    int32_t qMapMinDelta_ = 0;
    int32_t qMapMaxDelta_ = 0;
    AllocatedBuffer qMapPackedBuf_;
    VkImage qMapImage_ = VK_NULL_HANDLE;
    VkImageView qMapView_ = VK_NULL_HANDLE;
    VmaAllocation qMapAlloc_ = VK_NULL_HANDLE;

    AllocatedImage imgY_;
    AllocatedImage imgUV_;
    VkImage videoSrcImage_ = VK_NULL_HANDLE;
    VkImageView videoSrcView_ = VK_NULL_HANDLE;
    VmaAllocation videoSrcAlloc_ = VK_NULL_HANDLE;

    static constexpr uint32_t kDpbCount = 2;
    bool separateDpbImages_ = true;
    VkImage dpbImages_[kDpbCount]{};
    VkImageView dpbViews_[kDpbCount]{};
    VmaAllocation dpbAllocs_[kDpbCount]{};
    bool dpbInitialized_ = false;

    // Queue 4 hardware AV1 video session
    VkVideoSessionKHR videoSession_ = VK_NULL_HANDLE;
    VkVideoSessionParametersKHR videoParams_ = VK_NULL_HANDLE;
    std::vector<VkDeviceMemory> sessionMem_;
    VkQueryPool encodeFeedbackPool_ = VK_NULL_HANDLE;
    AllocatedBuffer bitstreamBuf_;
    VkDeviceSize minBitstreamOffsetAlign_ = 256;
    VkDeviceSize minBitstreamSizeAlign_ = 256;
    uint32_t qIndexIntra_ = 24;
    uint32_t qIndexInter_ = 28;
    uint8_t av1LevelIdx_ = 13; // Level 5.1 default
    std::vector<uint8_t> seqHdrObu_;

    // Queue 0 -> Queue 4 sync
    VkCommandPool gfxPool_ = VK_NULL_HANDLE;
    VkCommandBuffer gfxCmd_ = VK_NULL_HANDLE;
    VkCommandPool encPool_ = VK_NULL_HANDLE;
    VkCommandBuffer encCmd_ = VK_NULL_HANDLE;
    VkSemaphore p010ReadySem_ = VK_NULL_HANDLE;
    VkFence encDoneFence_ = VK_NULL_HANDLE;

    // libavformat HDR10 muxer state (opaque pointer avoids leaking FFmpeg headers)
    void* muxerState_ = nullptr;
};

} // namespace rnl
