#pragma once

#include "platform/vk_context.h"
#include "scene/math_types.h"

#include <cstdint>
#include <string>

namespace sl {
struct FrameToken;
}

namespace rnl {

struct DlssOptimalRes {
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    float sharpness = 0.0f;
};

struct DlssRrInputs {
    const AllocatedImage* colorIn = nullptr;
    const AllocatedImage* colorOut = nullptr;
    const AllocatedImage* linearDepth = nullptr;
    const AllocatedImage* motionVectors = nullptr;
    const AllocatedImage* albedo = nullptr;
    const AllocatedImage* specularAlbedo = nullptr;
    const AllocatedImage* normalRoughness = nullptr;
    const AllocatedImage* specHitDistance = nullptr;
    const AllocatedImage* reactiveMask = nullptr;
};

struct DlssGConfig {
    bool enable = false;
    uint32_t numFramesToGen = 1;
    uint32_t swapW = 0;
    uint32_t swapH = 0;
    uint32_t renderW = 0;
    uint32_t renderH = 0;
    uint32_t backBufferCount = 3;
    uint32_t swapFmt = 0;
    uint32_t mvecFmt = 0;
    uint32_t depthFmt = 0;
    uint32_t hudLessFmt = 0;
    uint32_t uiFmt = 0;
    bool enableUiRecomp = true;
    bool operator==(const DlssGConfig&) const = default;
};

struct ReflexTelemetry {
    bool available = false;
    uint32_t gpuActiveRenderUs = 0;
    uint32_t gpuFrameUs = 0;
    float totalPcLatencyMs = 0.0f;
};

class DlssWrapper {
public:
    bool init(const VkContext& ctx);
    void shutdown();

    bool isStreamlineActive() const { return streamlineActive_; }
    bool hasDlssRr() const { return dlssRrAvailable_; }
    bool hasDlss() const { return dlssAvailable_; }
    bool hasDlssG() const { return dlssGAvailable_; }
    bool hasReflex() const { return reflexAvailable_; }
    bool hasDeepDvc() const { return deepDvcAvailable_; }
    uint32_t dlssGMaxFramesToGen() const { return dlssGMaxFramesToGen_; }
    uint32_t dlssGMinWidthOrHeight() const { return dlssGMinDim_; }
    uint32_t dlssGStatus() const { return dlssGLastStatus_; }
    void resetReflexCache() { lastReflexMode_ = 0xFFFFFFFFu; }

    uint32_t resolveSupportedMode(
        uint32_t outputWidth,
        uint32_t outputHeight,
        uint32_t modeInt,
        bool useRayReconstruction) const;

    DlssOptimalRes queryOptimalSettings(
        uint32_t outputWidth,
        uint32_t outputHeight,
        uint32_t modeInt,
        bool useRayReconstruction) const;

    sl::FrameToken* beginFrame(uint32_t frameId, bool enableReflex, bool boost);
    void markSimulationEnd();
    void markRenderSubmitStart();
    void markRenderSubmitEnd();
    void markPresentStart();
    void markPresentEnd();

    bool setConstants(
        const RnlView& curView,
        const RnlView& prevView,
        float jitterPxX,
        float jitterPxY,
        float nearPlane,
        float farPlane,
        bool resetHistory);

    bool evaluateDlssRr(
        VkCommandBuffer cmd,
        uint32_t renderW,
        uint32_t renderH,
        uint32_t outputW,
        uint32_t outputH,
        uint32_t modeInt,
        const RnlView& curView,
        const DlssRrInputs& inputs);

    bool evaluateDlssSr(
        VkCommandBuffer cmd,
        uint32_t renderW,
        uint32_t renderH,
        uint32_t outputW,
        uint32_t outputH,
        uint32_t modeInt,
        const AllocatedImage& colorIn,
        const AllocatedImage& colorOut,
        const AllocatedImage& linearDepth,
        const AllocatedImage& motionVectors);

    bool updateDlssG(const DlssGConfig& cfg);

    bool tagDlssGBuffers(
        VkCommandBuffer cmd,
        uint32_t renderW,
        uint32_t renderH,
        uint32_t swapW,
        uint32_t swapH,
        const AllocatedImage& mvec,
        const AllocatedImage& ndcDepth,
        const AllocatedImage& hudLessColor,
        const AllocatedImage* uiColorAlpha);

    void freeDlssGResources();

    bool evaluateDeepDVC(
        VkCommandBuffer cmd,
        uint32_t width,
        uint32_t height,
        const AllocatedImage& sdrColorInOut,
        float intensity,
        float saturationBoost);

    void freeDeepDVCResources();

    ReflexTelemetry queryReflexTelemetry() const;

private:
    bool streamlineActive_ = false;
    bool dlssAvailable_ = false;
    bool dlssRrAvailable_ = false;
    bool dlssGAvailable_ = false;
    bool reflexAvailable_ = false;
    bool deepDvcAvailable_ = false;
    uint32_t dlssGMaxFramesToGen_ = 3;
    uint32_t dlssGMinDim_ = 300;
    uint32_t dlssGLastStatus_ = 0;

    sl::FrameToken* currentToken_ = nullptr;
    uint32_t lastReflexMode_ = 0xFFFFFFFFu;
    uint32_t viewportId_ = 0;

    bool hasCachedDlssGCfg_ = false;
    DlssGConfig cachedDlssGCfg_{};
    bool cachedDlssGResult_ = false;

    mutable uint32_t cachedOutW_ = 0;
    mutable uint32_t cachedOutH_ = 0;
    mutable uint32_t cachedInMode_ = 0xFFFFFFFFu;
    mutable bool cachedUseRr_ = false;
    mutable uint32_t cachedResolvedMode_ = 0u;
    mutable DlssOptimalRes cachedOptimal_{};
};

} // namespace rnl
