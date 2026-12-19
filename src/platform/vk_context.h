#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct GLFWwindow;

namespace rnl {

struct AllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocInfo{};
    VkDeviceAddress deviceAddress = 0;
    VkDeviceSize size = 0;
};

struct AllocatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocInfo{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
};

struct DisplayHdrInfo {
    bool osHdrSupported = false;
    bool osHdrEnabled = false;
    bool osWcgEnabled = false;
    float sdrWhiteNits = 203.0f;
    float minLuminance = 0.05f;
    float maxLuminance = 1000.0f;
    float maxFullFrameLuminance = 600.0f;
};

struct VkCapabilitiesSummary {
    std::string gpuName;
    uint32_t apiVersion = 0;
    bool hasLss = false;
    bool hasSpheres = false;
    bool hasClas = false;
    bool hasPtlas = false;
    bool hasCoopVec = false;
    bool hasCoopVecTraining = false;
    bool hasCoopVecFp8 = false;
    bool hasMotionBlur = false;
    bool hasRtMaint1 = false;
    bool hasTraceRaysIndirect2 = false;
    bool hasShaderAtomicFloat = false;
    bool hasPresentWait2 = false;
    bool hasPresentMetering = false;
    bool hasAv1QuantMap = false;
    bool hasSerNv = false;
    bool hasUnifiedImageLayouts = false;
    bool hasAv1Encode = false;
    bool hasOpticalFlow = false;
    bool hasLowLatency2 = false;
    bool hasHdrMetadata = false;
    bool streamlineLoaded = false;
    bool dlssLoaded = false;
    bool dlssRrLoaded = false;
    bool dlssGSupported = false;
    bool dlssGLoaded = false;
    bool reflexLoaded = false;
    bool deepDvcLoaded = false;
    uint32_t dlssGMaxFramesToGen = 3;
    int32_t av1QuantMapMinDelta = 0;
    int32_t av1QuantMapMaxDelta = 0;
    uint32_t av1QuantMapTexelW = 0;
    uint32_t av1QuantMapTexelH = 0;
    uint32_t memTypeDeviceLocal = UINT32_MAX;
    uint32_t memTypeHostUpload = UINT32_MAX;
    uint32_t memTypeHostCached = UINT32_MAX;
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceCooperativeVectorPropertiesNV coopVecProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV};
    VkPhysicalDeviceClusterAccelerationStructurePropertiesNV clasProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
    VkPhysicalDevicePartitionedAccelerationStructurePropertiesNV ptlasProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_PROPERTIES_NV};
};

struct VkContextInitDesc {
    bool headless = false;
    bool enableValidation = true;
    bool enableStreamline = true;
    bool fullscreen = false;
    bool preferHdr = false;
    bool preferHdr10Pq = false;
    bool startWithDlssG = false;
    uint32_t windowWidth = 1280;
    uint32_t windowHeight = 820;
    const char* windowTitle = "Rendering with Natural Light (RNL) - RTX (Blackwell ARM64)";
};

class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    bool init(const VkContextInitDesc& desc, std::string* err = nullptr);
    void shutdown();

    bool createOrRecreateSwapchain(uint32_t width, uint32_t height, bool preferHdr = true, bool preferHdr10Pq = false);
    void destroySwapchain();
    bool setDlssGFeatureLoaded(bool enable);
    void waitForPresent2(uint64_t presentId, uint64_t timeoutNs = 1000000000ULL) const;
    bool setFullscreen(bool enable);
    bool isFullscreen() const { return fullscreen_; }

    bool hdrSwapchainActive() const {
        return swapchainFormat == VK_FORMAT_R16G16B16A16_SFLOAT ||
               swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    }
    static DisplayHdrInfo querySystemDisplayHdrInfo(void* hwndOpt = nullptr);
    DisplayHdrInfo queryDisplayHdrInfo() const;
    const DisplayHdrInfo& displayHdr() const { return displayHdr_; }
    bool setWindowsHdrEnabled(bool enable);
    bool restoreInitialWindowsHdr();
    void applyHdrMetadata(float maxNits, float paperWhiteNits);

    AllocatedBuffer createBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VmaMemoryUsage memUsage,
        VmaAllocationCreateFlags flags = 0,
        bool hostCached = false,
        VkDeviceSize minAlignment = 0) const;
    void destroyBuffer(AllocatedBuffer& buf) const;

    AllocatedImage createImage(
        uint32_t width,
        uint32_t height,
        VkFormat format,
        VkImageUsageFlags usage,
        uint32_t mipLevels = 1,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) const;
    void destroyImage(AllocatedImage& img) const;

    void immediateSubmit(const std::function<void(VkCommandBuffer cmd)>& fn) const;
    void uploadBufferData(AllocatedBuffer& dst, const void* data, VkDeviceSize size) const;
    void uploadImageData(
        AllocatedImage& dst,
        const void* pixels,
        VkDeviceSize byteSize,
        bool generateMips = false) const;
    void readbackImageData(
        const AllocatedImage& src,
        void* outPixels,
        VkDeviceSize byteSize) const;

    static void cmdTransitionGeneral(
        VkCommandBuffer cmd,
        VkImage image,
        VkImageLayout oldLayout,
        VkPipelineStageFlags2 srcStage,
        VkAccessFlags2 srcAccess,
        VkPipelineStageFlags2 dstStage,
        VkAccessFlags2 dstAccess,
        uint32_t baseMip = 0,
        uint32_t levelCount = VK_REMAINING_MIP_LEVELS);

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;

    uint32_t graphicsFamily = 0;
    uint32_t transferFamily = UINT32_MAX;
    uint32_t computeFamily = UINT32_MAX;
    uint32_t videoEncodeFamily = UINT32_MAX;
    uint32_t opticalFlowFamily = UINT32_MAX;

    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VkQueue transferQueue = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    VkQueue videoEncodeQueue = VK_NULL_HANDLE;

    GLFWwindow* window = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchainFormat = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR swapchainColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkExtent2D swapchainExtent{};
    std::vector<VkImage> swapchainImages;
    std::vector<VkImageView> swapchainViews;

    VkCommandPool immediatePool = VK_NULL_HANDLE;
    VkCommandBuffer immediateCmd = VK_NULL_HANDLE;
    VkFence immediateFence = VK_NULL_HANDLE;

    VkCapabilitiesSummary caps{};
    bool swapchainPresentWait2Active = false;
    bool validationActive = false;
    uint32_t validationErrorCount = 0;

private:
    bool initialized_ = false;
    bool streamlineActive_ = false;
    bool glfwInitialized_ = false;
    bool hasGetSurfaceCaps2_ = false;
    void* slInterposerModOwned_ = nullptr;
    bool fullscreen_ = false;
    bool initialOsHdrEnabled_ = false;
    bool osHdrModified_ = false;
    uint32_t modifiedHdrAdapterLow_ = 0;
    int32_t modifiedHdrAdapterHigh_ = 0;
    uint32_t modifiedHdrTargetId_ = 0;
    DisplayHdrInfo displayHdr_{};
    int windowedX_ = 100;
    int windowedY_ = 100;
    int windowedW_ = 1280;
    int windowedH_ = 820;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
};

} // namespace rnl
