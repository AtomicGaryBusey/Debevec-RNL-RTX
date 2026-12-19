#pragma once

#include "platform/vk_context.h"
#include "renderer/as_builder.h"
#include "renderer/dlss_wrapper.h"
#include "renderer/nrc_cache.h"
#include "renderer/probe_preprocessor.h"
#include "renderer/spectral_lut.h"
#include "scene/math_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rnl {

enum class RenderTier : uint32_t {
    ReferenceParity = 0, // Tier 1: Exact 1998 Radiance math + exact pflare
    Showcase = 1,        // Tier 2: Blackwell SER + DLSS-RR + scRGB/HDR10
    Tier3Neural = 2,     // Tier 3: Spectral/Caustics + CLAS + CoopVec NRC
    Tier4Ultra = 3,      // Tier 4: Motion Blur + Dynamic CLAS/PTLAS + FP8 NRC + Volumetrics + Adaptive Indirect + DLSS-G + DeepDVC
};

struct RenderSettings {
    RenderTier tier = RenderTier::ReferenceParity;
    int frameIndex = 2621;
    uint32_t sampleBatch = 4;
    uint32_t maxBounces = 12;
    bool enablePflare = true;
    bool honorFrame0Aspect = true;
    float pflareHaFrac = 0.25f;
    float pflareShoulder = 0.75f;
    float pflareVigR0 = 150.0f;
    float pflareVigR1 = 400.0f;
    float pflareGamma = 2.2f;
    float exposureScale = 1.0f;
    float splitWipeX = 1.0f;
    bool preserveHdrExtended = false;

    // Tier 2 Blackwell Showcase options
    bool enableSer = true;
    bool enableRestirDi = true;
    bool enableVirtualMv = true;
    bool enableDlssRr = true;
    bool enableReflex = true;
    bool enableDlssG = false;
    bool temporalReset = false;
    uint32_t dlssMode = 3; // 0=Off, 1=Perf, 2=Balanced, 3=Quality, 4=UltraPerf, 6=DLAA
    uint32_t showcaseWidth = 1920;
    uint32_t showcaseHeight = 1080;

    // Tier 3 Blackwell Neural & Spectral options
    bool enableClas = true;
    bool enableCaustics = true;
    bool enableNrc = true;
    bool enableSpectral = true;
    float dispersionStrength = 0.015f;
    float causticIntensity = 1.0f;
    float nrcLearningRate = 0.002f;

    // Tier 4 Blackwell Ultra options
    bool enableMotionBlur = true;
    float shutterSpeed = 0.65f;
    float fogDensity = 0.045f;
    float fogAnisotropy = 0.68f;
    float probeYawDeg = 0.0f;
    float sunBoost = 1.65f;
    float pedestalDisp = 0.55f;
    bool enableAdaptiveRt = true;
    float adaptiveThreshold = 0.35f;
    bool enableFp8Nrc = true;
    bool enablePhysicsOrbit = true;
    bool showClasClusters = false;
    uint32_t dlssGFrames = 2; // 1 = 2x, 2 = 3x, 3 = 4x (clamped to numFramesToGenerateMax)
    bool enableDeepDvc = false;
    float deepDvcIntensity = 0.55f;
    float deepDvcSaturation = 0.35f;
    float animTimeSec = 0.0f;
    float animDtSec = 1.0f / 60.0f;
};

struct alignas(16) GpuFrameParams {
    uint32_t width;
    uint32_t height;
    uint32_t frameIndex;
    uint32_t accumCount;

    uint32_t sampleBatch;
    uint32_t mode;
    uint32_t maxBounces;
    uint32_t genwormLssCount;

    float camVp[4];    // xyz + vfore
    float camVdir[4];  // xyz + hoff
    float camHvec[4];  // xyz + voff
    float camVvec[4];  // xyz + pixelJitter

    float boxEnvMin[4];
    float boxEnvMax[4];

    float pflareHaFrac;
    float pflareShoulder;
    float pflareVigR0;
    float pflareVigR1;

    float pflareGamma;
    float exposureScale;
    uint32_t useShowcaseMips;
    uint32_t enableDampedMv;

    float prevCamVp[4];
    float prevCamVdir[4];
    float prevCamHvec[4];
    float prevCamVvec[4];

    float jitterNearFar[4];
    uint32_t showcaseFlags;
    uint32_t showcaseTemporalId;
    float invRenderSize[2];
};

struct GpuTimingStats {
    float rtPassMs = 0.0f;
    float dlssPassMs = 0.0f;
    float postPassMs = 0.0f;
    float totalGpuMs = 0.0f;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    bool dlssRrUsed = false;
    bool dlssSrUsed = false;
    bool tier3ClasActive = false;
    uint32_t clasClusterCount = 0;
    bool tier4MotionActive = false;
    bool tier4Fp8NrcActive = false;
    bool tier4AdaptiveActive = false;
    bool tier4CausticsFloatActive = false;
    uint32_t adaptiveRayCount = 0;
    ReflexTelemetry reflex{};
    NrcStats nrc{};
};

class RnlRenderer {
public:
    bool init(
        const VkContext& ctx,
        const RnlScene& scene,
        const RnlGpuAssets& assets,
        const RnlAccelerationStructures& accel,
        const std::string& shaderDir,
        uint32_t initialWidth,
        uint32_t initialHeight,
        std::string* err = nullptr);

    void shutdown(const VkContext& ctx);

    bool resizeTargets(const VkContext& ctx, uint32_t width, uint32_t height);
    bool prepareShowcase(const VkContext& ctx, const RenderSettings& settings);
    void resetAccumulation() { accumCount_ = 0; showcaseTemporalId_ = 0; causticStep_ = 0; }

    DlssWrapper& dlss() { return dlss_; }
    const DlssWrapper& dlss() const { return dlss_; }
    NrcCache& nrc() { return nrc_; }
    const NrcCache& nrc() const { return nrc_; }
    GpuTimingStats lastTimingStats() const { return lastStats_; }

    /// Records path tracing, optional DLSS-RR, and pflare post-processing into `cmd` cleanly using GENERAL unified layouts.
    void renderToImages(
        VkCommandBuffer cmd,
        const RnlScene& scene,
        const RnlView& view,
        const RnlView& prevView,
        const RnlOptrad& optrad,
        const RenderSettings& settings,
        uint32_t frameSlot = 0u);

    /// Synchronous helper for headless frame generation or readback verification.
    bool renderFrameAndReadback(
        const VkContext& ctx,
        const RnlScene& scene,
        const RnlView& view,
        const RnlView& prevView,
        const RnlOptrad& optrad,
        const RenderSettings& settings,
        uint32_t totalSpp,
        std::vector<float>* outRawHdrRgba,
        std::vector<float>* outFinalRgba);

    uint32_t targetWidth() const { return targetW_; }
    uint32_t targetHeight() const { return targetH_; }
    uint32_t renderWidth() const { return shwRenderW_ > 0 ? shwRenderW_ : targetW_; }
    uint32_t renderHeight() const { return shwRenderH_ > 0 ? shwRenderH_ : targetH_; }
    uint32_t accumCount() const { return accumCount_; }
    const AllocatedImage& finalImage() const { return imgFinal_; }
    const AllocatedImage& linearHdrImage() const { return imgLinearHdr_; }
    const AllocatedImage& motionVectorImage() const { return imgShwMotionVec_; }
    const AllocatedImage& ndcDepthImage() const { return imgShwNdcDepth_; }
    const AllocatedImage& linearDepthImage() const { return imgShwLinDepth_; }
    const AllocatedImage& reactiveMaskImage() const { return imgShwReactive_; }
    const AllocatedImage& adaptiveMetricImage() const { return imgShwAdaptMetric_; }

private:
    bool createPipelines(const VkContext& ctx, const std::string& shaderDir, std::string* err);
    bool resizeShowcaseRenderTargets(const VkContext& ctx, uint32_t renderW, uint32_t renderH, uint32_t outW, uint32_t outH);
    void destroyShowcaseTargets(const VkContext& ctx);
    void updateRtDescriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel);
    void updateShowcaseDescriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel);
    void updateTier3Descriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel, bool useClas = true);
    void updateTier4Descriptors(const VkContext& ctx, const RnlGpuAssets& assets, const RnlAccelerationStructures& accel, bool useMotionTlas = true, bool useClas = true);
    void updatePostDescriptors(const VkContext& ctx);
    void dispatchPostOp(VkCommandBuffer cmd, uint32_t setIndex, uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, uint32_t op, float p0 = 0.0f, float p1 = 0.0f);

    uint32_t targetW_ = 640;
    uint32_t targetH_ = 480;
    uint32_t shwRenderW_ = 0;
    uint32_t shwRenderH_ = 0;
    uint32_t accumCount_ = 0;
    uint32_t showcaseTemporalId_ = 0;
    uint32_t showcasePingPong_ = 0;
    uint32_t causticStep_ = 0;
    float timestampPeriodNs_ = 1.0f;
    bool queryPoolValid_ = false;
    bool slotHasTimedFrame_[2] = {false, false};
    bool slotRanAdaptive_[2] = {false, false};
    GpuTimingStats lastStats_{};
    const VkContext* cachedCtx_ = nullptr;
    const RnlGpuAssets* cachedAssets_ = nullptr;
    const RnlAccelerationStructures* cachedAccel_ = nullptr;

    DlssWrapper dlss_{};
    RnlSpectralLut spectralLut_{};
    NrcCache nrc_{};
    VkQueryPool queryPool_ = VK_NULL_HANDLE;

    AllocatedBuffer paramsBuf_;
    AllocatedBuffer dummySsbo_;
    AllocatedBuffer sbtBuf_;
    AllocatedBuffer shwSbtBuf_;
    AllocatedBuffer shwReservoirs_[2];
    AllocatedBuffer causticAtomicBuf_;
    AllocatedBuffer causticSbtBuf_;
    AllocatedBuffer tier3SbtBuf_;
    AllocatedBuffer tier4ExtraBuf_;
    AllocatedBuffer tier4CausticSbtBuf_;
    AllocatedBuffer tier4SbtBuf_;
    AllocatedBuffer tier4AdaptiveSbtBuf_;
    AllocatedBuffer tier4ActivePixelsBuf_;
    AllocatedBuffer tier4ActiveCounterBuf_;
    AllocatedBuffer tier4IndirectCmdBuf_;
    AllocatedBuffer tier4CounterReadbackBuf_[2];
    float prevHeroTimeSec_ = 0.0f;
    float prevProbeYawRad_ = 0.0f;
    bool prevOrbit_ = false;
    bool hasPrevHeroPose_ = false;
    bool tier3BoundClas_ = false;
    bool tier4BoundClas_ = false;
    bool tier4BoundMotionTlas_ = false;
    VkStridedDeviceAddressRegionKHR sbtRaygen_{};
    VkStridedDeviceAddressRegionKHR sbtMiss_{};
    VkStridedDeviceAddressRegionKHR sbtHit_{};
    VkStridedDeviceAddressRegionKHR sbtCallable_{};
    VkStridedDeviceAddressRegionKHR shwSbtRaygen_{};
    VkStridedDeviceAddressRegionKHR shwSbtMiss_{};
    VkStridedDeviceAddressRegionKHR shwSbtHit_{};
    VkStridedDeviceAddressRegionKHR shwSbtCallable_{};
    VkStridedDeviceAddressRegionKHR causticSbtRaygen_{};
    VkStridedDeviceAddressRegionKHR causticSbtMiss_{};
    VkStridedDeviceAddressRegionKHR causticSbtHit_{};
    VkStridedDeviceAddressRegionKHR causticSbtCallable_{};
    VkStridedDeviceAddressRegionKHR tier3SbtRaygen_{};
    VkStridedDeviceAddressRegionKHR tier3SbtMiss_{};
    VkStridedDeviceAddressRegionKHR tier3SbtHit_{};
    VkStridedDeviceAddressRegionKHR tier3SbtCallable_{};
    VkStridedDeviceAddressRegionKHR tier4CausticSbtRaygen_{};
    VkStridedDeviceAddressRegionKHR tier4CausticSbtMiss_{};
    VkStridedDeviceAddressRegionKHR tier4CausticSbtHit_{};
    VkStridedDeviceAddressRegionKHR tier4CausticSbtCallable_{};
    VkStridedDeviceAddressRegionKHR tier4SbtRaygen_{};
    VkStridedDeviceAddressRegionKHR tier4SbtMiss_{};
    VkStridedDeviceAddressRegionKHR tier4SbtHit_{};
    VkStridedDeviceAddressRegionKHR tier4SbtCallable_{};
    VkStridedDeviceAddressRegionKHR tier4AdaptiveSbtRaygen_{};
    VkStridedDeviceAddressRegionKHR tier4AdaptiveSbtMiss_{};
    VkStridedDeviceAddressRegionKHR tier4AdaptiveSbtHit_{};
    VkStridedDeviceAddressRegionKHR tier4AdaptiveSbtCallable_{};

    AllocatedImage imgAccum_;
    AllocatedImage imgLinearHdr_;
    AllocatedImage imgFinal_;
    AllocatedImage imgFullTmp_;
    AllocatedImage imgFullPing_;
    AllocatedImage imgHalfA_;
    AllocatedImage imgHalfB_;
    AllocatedImage imgQuarterA_;
    AllocatedImage imgQuarterB_;
    AllocatedImage imgQuarterAcc_;
    AllocatedImage imgQuarterAcc2_;

    // Tier 2 Showcase G-Buffer + ReSTIR history + DLSS-RR output
    AllocatedImage imgShwColorNoisy_;
    AllocatedImage imgShwAlbedo_;
    AllocatedImage imgShwSpecAlbedo_;
    AllocatedImage imgShwNormRough_;
    AllocatedImage imgShwLinDepth_;
    AllocatedImage imgShwMotionVec_;
    AllocatedImage imgShwSpecHitDist_;
    AllocatedImage imgShwReactive_;
    AllocatedImage imgShwNormDepth_[2];
    AllocatedImage imgShwDlssOut_;
    AllocatedImage imgCausticMap_;
    AllocatedImage imgShwNdcDepth_;
    AllocatedImage imgShwAdaptMetric_;

    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout rtDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet rtSet_ = VK_NULL_HANDLE;
    VkPipelineLayout rtPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline rtPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout shwDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet shwSets_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineLayout shwPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline shwPipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout causticRtDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet causticRtSet_ = VK_NULL_HANDLE;
    VkPipelineLayout causticRtPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline causticRtPipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout causticResolveDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet causticResolveSet_ = VK_NULL_HANDLE;
    VkPipelineLayout causticResolvePipeLayout_ = VK_NULL_HANDLE;
    VkPipeline causticResolvePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier3Dsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier3Sets_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineLayout tier3PipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier3Pipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier4CausticRtDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier4CausticRtSet_ = VK_NULL_HANDLE;
    VkPipelineLayout tier4CausticRtPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier4CausticRtPipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier4CausticResolveDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier4CausticResolveSet_ = VK_NULL_HANDLE;
    VkPipelineLayout tier4CausticResolvePipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier4CausticResolvePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier4Dsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier4Sets_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineLayout tier4PipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier4Pipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier4AdaptPrepDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier4AdaptPrepSet_ = VK_NULL_HANDLE;
    VkPipelineLayout tier4AdaptPrepPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier4AdaptPrepPipe_ = VK_NULL_HANDLE;
    VkPipeline tier4AdaptFinalizePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tier4AdaptiveDsl_ = VK_NULL_HANDLE;
    VkDescriptorSet tier4AdaptiveSet_ = VK_NULL_HANDLE;
    VkPipelineLayout tier4AdaptivePipeLayout_ = VK_NULL_HANDLE;
    VkPipeline tier4AdaptivePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout postDsl_ = VK_NULL_HANDLE;
    VkPipelineLayout postPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline postPipeline_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> postSets_;
};

} // namespace rnl
