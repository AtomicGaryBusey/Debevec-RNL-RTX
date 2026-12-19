#include "renderer/dlss_wrapper.h"

#include <sl.h>
#include <sl_consts.h>
#include <sl_core_api.h>
#include <sl_dlss.h>
#include <sl_dlss_d.h>
#include <sl_dlss_g.h>
#include <sl_deepdvc.h>
#include <sl_matrix_helpers.h>
#include <sl_pcl.h>
#include <sl_reflex.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace rnl {

namespace {

sl::DLSSMode toSlDlssMode(uint32_t m) {
    switch (m) {
    case 0: return sl::DLSSMode::eOff;
    case 1: return sl::DLSSMode::eMaxPerformance;
    case 2: return sl::DLSSMode::eBalanced;
    case 3: return sl::DLSSMode::eMaxQuality;
    case 4: return sl::DLSSMode::eUltraPerformance;
    case 5: return sl::DLSSMode::eUltraQuality;
    case 6: return sl::DLSSMode::eDLAA;
    default: return sl::DLSSMode::eMaxQuality;
    }
}

sl::Resource makeSlTextureResource(const AllocatedImage& img) {
    sl::Resource r(
        sl::ResourceType::eTex2d,
        img.image,
        img.allocInfo.deviceMemory,
        img.view,
        static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL));
    r.width = img.width;
    r.height = img.height;
    r.nativeFormat = static_cast<uint32_t>(img.format);
    r.mipLevels = img.mipLevels;
    r.arrayLayers = 1;
    r.usage = img.usage;
    r.flags = 0;
    return r;
}

Vec3 toVec3(const double a[3]) {
    return Vec3{a[0], a[1], a[2]};
}

void buildRadianceCameraMatrices(
    const RnlView& vw,
    float nearPlane,
    float farPlane,
    sl::float4x4& outViewToWorld,
    sl::float4x4& outWorldToView,
    sl::float4x4& outViewToClip,
    float& outFovV,
    float& outAspect)
{
    Vec3 fwd = normalize(toVec3(vw.vdir));
    Vec3 hv = toVec3(vw.hvec);
    Vec3 vv = toVec3(vw.vvec);
    Vec3 vp = toVec3(vw.vp);
    double hLen = length(hv);
    double vLen = length(vv);
    Vec3 right = (hLen > 1e-8) ? normalize(hv) : Vec3{1.0, 0.0, 0.0};
    Vec3 up = (vLen > 1e-8) ? normalize(vv) : Vec3{0.0, 1.0, 0.0};

    // Row-major vector-left convention (matching sl_matrix_helpers.h):
    // row0 = Right, row1 = Up, row2 = Forward, row3 = Pos
    outViewToWorld[0] = sl::float4(float(right.x), float(right.y), float(right.z), 0.0f);
    outViewToWorld[1] = sl::float4(float(up.x),    float(up.y),    float(up.z),    0.0f);
    outViewToWorld[2] = sl::float4(float(fwd.x),   float(fwd.y),   float(fwd.z),   0.0f);
    outViewToWorld[3] = sl::float4(float(vp.x),    float(vp.y),    float(vp.z),    1.0f);

    sl::matrixOrthoNormalInvert(outWorldToView, outViewToWorld);

    float tanHalfH = std::max(1e-5f, float(0.5 * hLen));
    float tanHalfV = std::max(1e-5f, float(0.5 * vLen));
    outFovV = 2.0f * std::atan(tanHalfV);
    outAspect = tanHalfH / tanHalfV;

    float sx = 1.0f / tanHalfH;
    float sy = 1.0f / tanHalfV;
    float dx = -2.0f * float(vw.hoff);
    float dy = -2.0f * float(vw.voff);

    // Inverted Z: near -> 1.0, far -> 0.0
    float a = -nearPlane / (farPlane - nearPlane);
    float b = (farPlane * nearPlane) / (farPlane - nearPlane);

    outViewToClip[0] = sl::float4(sx,   0.0f, 0.0f, 0.0f);
    outViewToClip[1] = sl::float4(0.0f, sy,   0.0f, 0.0f);
    outViewToClip[2] = sl::float4(dx,   dy,   a,    1.0f);
    outViewToClip[3] = sl::float4(0.0f, 0.0f, b,    0.0f);
}

} // namespace

bool DlssWrapper::init(const VkContext& ctx) {
    streamlineActive_ = ctx.caps.streamlineLoaded;
    dlssAvailable_ = ctx.caps.dlssLoaded;
    dlssRrAvailable_ = ctx.caps.dlssRrLoaded;
    dlssGAvailable_ = ctx.caps.dlssGSupported;
    reflexAvailable_ = ctx.caps.reflexLoaded;
    deepDvcAvailable_ = ctx.caps.deepDvcLoaded;
    dlssGMaxFramesToGen_ = std::max(1u, ctx.caps.dlssGMaxFramesToGen);
    dlssGMinDim_ = 300;
    dlssGLastStatus_ = 0;
    currentToken_ = nullptr;
    lastReflexMode_ = 0xFFFFFFFFu;
    hasCachedDlssGCfg_ = false;
    cachedDlssGCfg_ = {};
    cachedDlssGResult_ = false;
    cachedOutW_ = 0;
    cachedOutH_ = 0;
    cachedInMode_ = 0xFFFFFFFFu;
    cachedUseRr_ = false;
    cachedResolvedMode_ = 0u;
    cachedOptimal_ = {};
    return streamlineActive_;
}

void DlssWrapper::shutdown() {
    if (streamlineActive_) {
        sl::ViewportHandle vp(viewportId_);
        if (deepDvcAvailable_) slFreeResources(sl::kFeatureDeepDVC, vp);
        if (dlssRrAvailable_) slFreeResources(sl::kFeatureDLSS_RR, vp);
        if (dlssAvailable_) slFreeResources(sl::kFeatureDLSS, vp);
        if (dlssGAvailable_) slFreeResources(sl::kFeatureDLSS_G, vp);
    }
    currentToken_ = nullptr;
    hasCachedDlssGCfg_ = false;
    streamlineActive_ = false;
}

uint32_t DlssWrapper::resolveSupportedMode(
    uint32_t outputWidth,
    uint32_t outputHeight,
    uint32_t modeInt,
    bool useRayReconstruction) const
{
    queryOptimalSettings(outputWidth, outputHeight, modeInt, useRayReconstruction);
    return cachedResolvedMode_;
}

DlssOptimalRes DlssWrapper::queryOptimalSettings(
    uint32_t outputWidth,
    uint32_t outputHeight,
    uint32_t modeInt,
    bool useRayReconstruction) const
{
    if (outputWidth == cachedOutW_ &&
        outputHeight == cachedOutH_ &&
        modeInt == cachedInMode_ &&
        useRayReconstruction == cachedUseRr_) {
        return cachedOptimal_;
    }

    DlssOptimalRes out{outputWidth, outputHeight, 0.0f};
    uint32_t resolved = modeInt;

    if (!streamlineActive_ || modeInt == 0u || modeInt == 6u) {
        cachedOutW_ = outputWidth;
        cachedOutH_ = outputHeight;
        cachedInMode_ = modeInt;
        cachedUseRr_ = useRayReconstruction;
        cachedResolvedMode_ = resolved;
        cachedOptimal_ = out;
        return out;
    }

    auto tryQuery = [&](uint32_t m, DlssOptimalRes& resOut) -> bool {
        sl::DLSSMode mode = toSlDlssMode(m);
        if (useRayReconstruction && dlssRrAvailable_) {
            sl::DLSSDOptions opts{};
            opts.mode = mode;
            opts.outputWidth = outputWidth;
            opts.outputHeight = outputHeight;
            sl::DLSSDOptimalSettings opt{};
            if (slDLSSDGetOptimalSettings(opts, opt) == sl::Result::eOk &&
                opt.optimalRenderWidth > 0 && opt.optimalRenderHeight > 0) {
                resOut.renderWidth = opt.optimalRenderWidth;
                resOut.renderHeight = opt.optimalRenderHeight;
                resOut.sharpness = opt.optimalSharpness;
                return true;
            }
            return false;
        }
        if (dlssAvailable_) {
            sl::DLSSOptions opts{};
            opts.mode = mode;
            opts.outputWidth = outputWidth;
            opts.outputHeight = outputHeight;
            sl::DLSSOptimalSettings opt{};
            if (slDLSSGetOptimalSettings(opts, opt) == sl::Result::eOk &&
                opt.optimalRenderWidth > 0 && opt.optimalRenderHeight > 0) {
                resOut.renderWidth = opt.optimalRenderWidth;
                resOut.renderHeight = opt.optimalRenderHeight;
                resOut.sharpness = opt.optimalSharpness;
                return true;
            }
        }
        return false;
    };

    // NGX Ray Reconstruction does not support eUltraQuality (5); avoid passing it so sl.dlss_d
    // does not log Width=0 / 0xbad00010 errors. Fall back cleanly to DLAA (6u) or Quality (3u).
    if (modeInt == 5u && useRayReconstruction && dlssRrAvailable_) {
        resolved = 6u;
        out = DlssOptimalRes{outputWidth, outputHeight, 0.0f};
    } else if (!tryQuery(modeInt, out)) {
        if (modeInt == 5u) {
            resolved = 6u;
            out = DlssOptimalRes{outputWidth, outputHeight, 0.0f};
        } else if (tryQuery(3u, out)) {
            resolved = 3u;
        } else {
            resolved = 6u;
            out = DlssOptimalRes{outputWidth, outputHeight, 0.0f};
        }
    }

    cachedOutW_ = outputWidth;
    cachedOutH_ = outputHeight;
    cachedInMode_ = modeInt;
    cachedUseRr_ = useRayReconstruction;
    cachedResolvedMode_ = resolved;
    cachedOptimal_ = out;
    return out;
}

sl::FrameToken* DlssWrapper::beginFrame(uint32_t frameId, bool enableReflex, bool boost) {
    if (!streamlineActive_) return nullptr;
    sl::FrameToken* tok = nullptr;
    if (slGetNewFrameToken(tok, &frameId) != sl::Result::eOk || !tok) {
        return nullptr;
    }
    currentToken_ = tok;

    if (reflexAvailable_) {
        uint32_t desired = !enableReflex ? 0u : (boost ? 2u : 1u);
        if (desired != lastReflexMode_) {
            sl::ReflexOptions ro{};
            ro.mode = (desired == 0u) ? sl::ReflexMode::eOff
                    : ((desired == 2u) ? sl::ReflexMode::eLowLatencyWithBoost : sl::ReflexMode::eLowLatency);
            ro.frameLimitUs = 0;
            ro.useMarkersToOptimize = false;
            if (slReflexSetOptions(ro) == sl::Result::eOk) {
                lastReflexMode_ = desired;
            }
        }
        if (enableReflex) {
            slReflexSleep(*currentToken_);
        }
        slPCLSetMarker(sl::PCLMarker::eSimulationStart, *currentToken_);
    }
    return currentToken_;
}

void DlssWrapper::markSimulationEnd() {
    if (streamlineActive_ && reflexAvailable_ && currentToken_) {
        slPCLSetMarker(sl::PCLMarker::eSimulationEnd, *currentToken_);
    }
}

void DlssWrapper::markRenderSubmitStart() {
    if (streamlineActive_ && reflexAvailable_ && currentToken_) {
        slPCLSetMarker(sl::PCLMarker::eRenderSubmitStart, *currentToken_);
    }
}

void DlssWrapper::markRenderSubmitEnd() {
    if (streamlineActive_ && reflexAvailable_ && currentToken_) {
        slPCLSetMarker(sl::PCLMarker::eRenderSubmitEnd, *currentToken_);
    }
}

void DlssWrapper::markPresentStart() {
    if (streamlineActive_ && reflexAvailable_ && currentToken_) {
        slPCLSetMarker(sl::PCLMarker::ePresentStart, *currentToken_);
    }
}

void DlssWrapper::markPresentEnd() {
    if (streamlineActive_ && reflexAvailable_ && currentToken_) {
        slPCLSetMarker(sl::PCLMarker::ePresentEnd, *currentToken_);
    }
}

bool DlssWrapper::setConstants(
    const RnlView& curView,
    const RnlView& prevView,
    float jitterPxX,
    float jitterPxY,
    float nearPlane,
    float farPlane,
    bool resetHistory)
{
    if (!streamlineActive_) return false;
    if (!currentToken_) {
        uint32_t dummyId = 0;
        if (slGetNewFrameToken(currentToken_, &dummyId) != sl::Result::eOk || !currentToken_) {
            return false;
        }
    }

    sl::float4x4 v2wCur{}, w2vCur{}, v2cCur{};
    float fovV = 0.78f, aspect = 1.777f;
    buildRadianceCameraMatrices(curView, nearPlane, farPlane, v2wCur, w2vCur, v2cCur, fovV, aspect);

    sl::float4x4 v2wPrev{}, w2vPrev{}, v2cPrev{};
    float fovPrev = 0.78f, aspectPrev = 1.777f;
    buildRadianceCameraMatrices(prevView, nearPlane, farPlane, v2wPrev, w2vPrev, v2cPrev, fovPrev, aspectPrev);

    sl::Constants c{};
    c.cameraViewToClip = v2cCur;
    sl::matrixFullInvert(c.clipToCameraView, v2cCur);

    sl::float4x4 camToPrevCam{};
    sl::calcCameraToPrevCamera(camToPrevCam, v2wCur, v2wPrev);
    sl::float4x4 clipToPrevView{};
    sl::matrixMul(clipToPrevView, c.clipToCameraView, camToPrevCam);
    sl::matrixMul(c.clipToPrevClip, clipToPrevView, v2cPrev);
    sl::matrixFullInvert(c.prevClipToClip, c.clipToPrevClip);

    // Subpixel jitter applied in raygen at (px + 0.5 + jitter.x, py + 0.5 + jitter.y)
    c.jitterOffset = sl::float2(-jitterPxX, -jitterPxY);
    c.mvecScale = sl::float2(1.0f, 1.0f);
    c.cameraPinholeOffset = sl::float2(float(curView.hoff), float(curView.voff));

    Vec3 fwd = normalize(toVec3(curView.vdir));
    Vec3 right = normalize(toVec3(curView.hvec));
    Vec3 up = normalize(toVec3(curView.vvec));
    Vec3 vpPos = toVec3(curView.vp);
    c.cameraPos = sl::float3(float(vpPos.x), float(vpPos.y), float(vpPos.z));
    c.cameraRight = sl::float3(float(right.x), float(right.y), float(right.z));
    c.cameraUp = sl::float3(float(up.x), float(up.y), float(up.z));
    c.cameraFwd = sl::float3(float(fwd.x), float(fwd.y), float(fwd.z));

    c.cameraNear = nearPlane;
    c.cameraFar = farPlane;
    c.cameraFOV = fovV;
    c.cameraAspectRatio = aspect;
    c.motionVectorsInvalidValue = sl::INVALID_FLOAT;

    c.depthInverted = sl::Boolean::eTrue;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.reset = resetHistory ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;

    sl::ViewportHandle vp(viewportId_);
    return slSetConstants(c, *currentToken_, vp) == sl::Result::eOk;
}

bool DlssWrapper::evaluateDlssRr(
    VkCommandBuffer cmd,
    uint32_t renderW,
    uint32_t renderH,
    uint32_t outputW,
    uint32_t outputH,
    uint32_t modeInt,
    const RnlView& curView,
    const DlssRrInputs& in)
{
    if (!streamlineActive_ || !dlssRrAvailable_ || !currentToken_) return false;
    if (!in.colorIn || !in.colorOut || !in.linearDepth || !in.motionVectors ||
        !in.albedo || !in.specularAlbedo || !in.normalRoughness) {
        return false;
    }

    sl::ViewportHandle vp(viewportId_);
    sl::Extent renderExt{0, 0, renderW, renderH};
    sl::Extent outExt{0, 0, outputW, outputH};

    sl::Resource rColIn = makeSlTextureResource(*in.colorIn);
    sl::Resource rColOut = makeSlTextureResource(*in.colorOut);
    sl::Resource rDepth = makeSlTextureResource(*in.linearDepth);
    sl::Resource rMvec = makeSlTextureResource(*in.motionVectors);
    sl::Resource rAlbedo = makeSlTextureResource(*in.albedo);
    sl::Resource rSpecAlb = makeSlTextureResource(*in.specularAlbedo);
    sl::Resource rNormRough = makeSlTextureResource(*in.normalRoughness);

    std::vector<sl::ResourceTag> tags = {
        {&rColIn,     sl::kBufferTypeScalingInputColor,   sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rColOut,    sl::kBufferTypeScalingOutputColor,  sl::ResourceLifecycle::eValidUntilEvaluate, &outExt},
        {&rDepth,     sl::kBufferTypeLinearDepth,         sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rMvec,      sl::kBufferTypeMotionVectors,       sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rAlbedo,    sl::kBufferTypeAlbedo,              sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rSpecAlb,   sl::kBufferTypeSpecularAlbedo,      sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rNormRough, sl::kBufferTypeNormalRoughness,     sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
    };

    sl::Resource rHitDist{}, rReactive{};
    if (in.specHitDistance) {
        rHitDist = makeSlTextureResource(*in.specHitDistance);
        tags.emplace_back(&rHitDist, sl::kBufferTypeSpecularHitDistance, sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt);
    }
    if (in.reactiveMask) {
        rReactive = makeSlTextureResource(*in.reactiveMask);
        // Streamline's Vulkan sl.dlss_d binds kBufferTypeBiasCurrentColorHint (ignores kBufferTypeReactiveMaskHint)
        tags.emplace_back(&rReactive, sl::kBufferTypeBiasCurrentColorHint, sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt);
    }

    if (slSetTagForFrame(*currentToken_, vp, tags.data(), static_cast<uint32_t>(tags.size()), cmd) != sl::Result::eOk) {
        return false;
    }

    sl::float4x4 v2w{}, w2v{}, v2c{};
    float fovV = 0.78f, aspect = 1.777f;
    buildRadianceCameraMatrices(curView, 0.05f, 1000.0f, v2w, w2v, v2c, fovV, aspect);

    uint32_t safeMode = resolveSupportedMode(outputW, outputH, modeInt, true);

    sl::DLSSDOptions opts{};
    opts.mode = (safeMode == 0u) ? sl::DLSSMode::eDLAA : toSlDlssMode(safeMode);
    opts.outputWidth = outputW;
    opts.outputHeight = outputH;
    opts.colorBuffersHDR = sl::Boolean::eTrue;
    opts.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
    opts.worldToCameraView = w2v;
    opts.cameraViewToWorld = v2w;
    opts.alphaUpscalingEnabled = sl::Boolean::eFalse;
    opts.qualityPreset = sl::DLSSDPreset::ePresetF;
    opts.balancedPreset = sl::DLSSDPreset::ePresetF;
    opts.performancePreset = sl::DLSSDPreset::ePresetF;
    opts.ultraPerformancePreset = sl::DLSSDPreset::ePresetF;
    opts.ultraQualityPreset = sl::DLSSDPreset::ePresetF;
    opts.dlaaPreset = sl::DLSSDPreset::ePresetF;

    if (slDLSSDSetOptions(vp, opts) != sl::Result::eOk) {
        return false;
    }

    const sl::BaseStructure* inputs[] = {&vp};
    return slEvaluateFeature(sl::kFeatureDLSS_RR, *currentToken_, inputs, 1, cmd) == sl::Result::eOk;
}

bool DlssWrapper::evaluateDlssSr(
    VkCommandBuffer cmd,
    uint32_t renderW,
    uint32_t renderH,
    uint32_t outputW,
    uint32_t outputH,
    uint32_t modeInt,
    const AllocatedImage& colorIn,
    const AllocatedImage& colorOut,
    const AllocatedImage& linearDepth,
    const AllocatedImage& motionVectors)
{
    if (!streamlineActive_ || !dlssAvailable_ || !currentToken_) return false;
    sl::ViewportHandle vp(viewportId_);
    sl::Extent renderExt{0, 0, renderW, renderH};
    sl::Extent outExt{0, 0, outputW, outputH};

    sl::Resource rColIn = makeSlTextureResource(colorIn);
    sl::Resource rColOut = makeSlTextureResource(colorOut);
    sl::Resource rDepth = makeSlTextureResource(linearDepth);
    sl::Resource rMvec = makeSlTextureResource(motionVectors);

    sl::ResourceTag tags[] = {
        {&rColIn,  sl::kBufferTypeScalingInputColor,  sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rColOut, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eValidUntilEvaluate, &outExt},
        {&rDepth,  sl::kBufferTypeDepth,              sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
        {&rMvec,   sl::kBufferTypeMotionVectors,      sl::ResourceLifecycle::eValidUntilEvaluate, &renderExt},
    };
    if (slSetTagForFrame(*currentToken_, vp, tags, 4, cmd) != sl::Result::eOk) {
        return false;
    }

    uint32_t safeMode = resolveSupportedMode(outputW, outputH, modeInt, false);

    sl::DLSSOptions opts{};
    opts.mode = (safeMode == 0u) ? sl::DLSSMode::eDLAA : toSlDlssMode(safeMode);
    opts.outputWidth = outputW;
    opts.outputHeight = outputH;
    opts.colorBuffersHDR = sl::Boolean::eTrue;
    opts.dlaaPreset = sl::DLSSPreset::ePresetK;
    opts.qualityPreset = sl::DLSSPreset::ePresetK;
    opts.balancedPreset = sl::DLSSPreset::ePresetK;
    opts.performancePreset = sl::DLSSPreset::ePresetM;
    opts.ultraPerformancePreset = sl::DLSSPreset::ePresetL;

    if (slDLSSSetOptions(vp, opts) != sl::Result::eOk) {
        return false;
    }

    const sl::BaseStructure* inputs[] = {&vp};
    return slEvaluateFeature(sl::kFeatureDLSS, *currentToken_, inputs, 1, cmd) == sl::Result::eOk;
}

bool DlssWrapper::updateDlssG(const DlssGConfig& cfg) {
    if (!streamlineActive_ || !dlssGAvailable_) return false;
    bool loaded = false;
    if (slIsFeatureLoaded(sl::kFeatureDLSS_G, loaded) != sl::Result::eOk || !loaded) {
        hasCachedDlssGCfg_ = false;
        return false;
    }
    if (hasCachedDlssGCfg_ && cfg == cachedDlssGCfg_) {
        return cachedDlssGResult_;
    }

    sl::ViewportHandle vp(viewportId_);
    sl::DLSSGState state{};
    if (slDLSSGGetState(vp, state, nullptr) == sl::Result::eOk) {
        if (state.numFramesToGenerateMax > 0) {
            dlssGMaxFramesToGen_ = state.numFramesToGenerateMax;
        }
        if (state.minWidthOrHeight > 0) {
            dlssGMinDim_ = state.minWidthOrHeight;
        }
        dlssGLastStatus_ = static_cast<uint32_t>(state.status);
    }

    const bool resOk = (cfg.swapW >= dlssGMinDim_ && cfg.swapH >= dlssGMinDim_);
    sl::DLSSGOptions opts{};
    opts.mode = (cfg.enable && resOk) ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
    opts.numFramesToGenerate = std::clamp(cfg.numFramesToGen, 1u, std::max(1u, dlssGMaxFramesToGen_));
    opts.numBackBuffers = cfg.backBufferCount;
    opts.colorWidth = cfg.swapW;
    opts.colorHeight = cfg.swapH;
    opts.mvecDepthWidth = (cfg.renderW > 0) ? cfg.renderW : cfg.swapW;
    opts.mvecDepthHeight = (cfg.renderH > 0) ? cfg.renderH : cfg.swapH;
    opts.colorBufferFormat = cfg.swapFmt;
    opts.mvecBufferFormat = cfg.mvecFmt;
    opts.depthBufferFormat = cfg.depthFmt;
    opts.hudLessBufferFormat = cfg.hudLessFmt;
    opts.uiBufferFormat = cfg.uiFmt;
    opts.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
    opts.enableUserInterfaceRecomposition = (cfg.enableUiRecomp && cfg.uiFmt != 0) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    if (slDLSSGSetOptions(vp, opts) != sl::Result::eOk) {
        hasCachedDlssGCfg_ = false;
        return false;
    }
    bool ok = resOk && cfg.enable;
    if (slDLSSGGetState(vp, state, &opts) == sl::Result::eOk) {
        dlssGLastStatus_ = static_cast<uint32_t>(state.status);
        ok = (state.status == sl::DLSSGStatus::eOk) && resOk && cfg.enable;
    }
    cachedDlssGCfg_ = cfg;
    cachedDlssGResult_ = ok;
    hasCachedDlssGCfg_ = true;
    return ok;
}

bool DlssWrapper::tagDlssGBuffers(
    VkCommandBuffer cmd,
    uint32_t renderW,
    uint32_t renderH,
    uint32_t swapW,
    uint32_t swapH,
    const AllocatedImage& mvec,
    const AllocatedImage& ndcDepth,
    const AllocatedImage& hudLessColor,
    const AllocatedImage* uiColorAlpha)
{
    if (!streamlineActive_ || !dlssGAvailable_ || !currentToken_) return false;
    sl::ViewportHandle vp(viewportId_);
    sl::Extent renderExt{0, 0, renderW, renderH};
    sl::Extent swapExt{0, 0, swapW, swapH};

    sl::Resource rMvec = makeSlTextureResource(mvec);
    sl::Resource rDepth = makeSlTextureResource(ndcDepth);
    sl::Resource rHudless = makeSlTextureResource(hudLessColor);
    sl::Resource rUi{};

    std::vector<sl::ResourceTag> tags = {
        {&rMvec,    sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, &renderExt},
        {&rDepth,   sl::kBufferTypeDepth,         sl::ResourceLifecycle::eValidUntilPresent, &renderExt},
        {&rHudless, sl::kBufferTypeHUDLessColor,  sl::ResourceLifecycle::eValidUntilPresent, &swapExt},
    };
    if (uiColorAlpha && uiColorAlpha->image != VK_NULL_HANDLE) {
        rUi = makeSlTextureResource(*uiColorAlpha);
        tags.emplace_back(&rUi, sl::kBufferTypeUIColorAndAlpha, sl::ResourceLifecycle::eValidUntilPresent, &swapExt);
    }
    return slSetTagForFrame(*currentToken_, vp, tags.data(), static_cast<uint32_t>(tags.size()), cmd) == sl::Result::eOk;
}

void DlssWrapper::freeDlssGResources() {
    hasCachedDlssGCfg_ = false;
    if (streamlineActive_ && dlssGAvailable_) {
        sl::ViewportHandle vp(viewportId_);
        slFreeResources(sl::kFeatureDLSS_G, vp);
    }
}

bool DlssWrapper::evaluateDeepDVC(
    VkCommandBuffer cmd,
    uint32_t width,
    uint32_t height,
    const AllocatedImage& sdrColorInOut,
    float intensity,
    float saturationBoost)
{
    if (!streamlineActive_ || !deepDvcAvailable_ || !currentToken_) return false;
    if (!sdrColorInOut.image) return false;

    sl::ViewportHandle vp(viewportId_);
    sl::Extent ext{0, 0, width, height};
    sl::Resource rOut = makeSlTextureResource(sdrColorInOut);
    sl::ResourceTag tag{&rOut, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eOnlyValidNow, &ext};
    if (slSetTagForFrame(*currentToken_, vp, &tag, 1, cmd) != sl::Result::eOk) {
        return false;
    }

    sl::DeepDVCOptions opts{};
    opts.mode = sl::DeepDVCMode::eOn;
    opts.intensity = std::clamp(intensity, 0.0f, 1.0f);
    opts.saturationBoost = std::clamp(saturationBoost, 0.0f, 1.0f);
    if (slDeepDVCSetOptions(vp, opts) != sl::Result::eOk) {
        return false;
    }

    const sl::BaseStructure* inputs[] = {&vp};
    return slEvaluateFeature(sl::kFeatureDeepDVC, *currentToken_, inputs, 1, cmd) == sl::Result::eOk;
}

void DlssWrapper::freeDeepDVCResources() {
    if (streamlineActive_ && deepDvcAvailable_) {
        sl::ViewportHandle vp(viewportId_);
        slFreeResources(sl::kFeatureDeepDVC, vp);
    }
}

ReflexTelemetry DlssWrapper::queryReflexTelemetry() const {
    ReflexTelemetry t{};
    if (!streamlineActive_ || !reflexAvailable_) return t;
    sl::ReflexState state{};
    if (slReflexGetState(state) == sl::Result::eOk) {
        t.available = state.lowLatencyAvailable;
        if (state.latencyReportAvailable) {
            // Find newest non-zero report entry
            for (int i = sl::kReflexFrameReportCount - 1; i >= 0; --i) {
                const auto& r = state.frameReport[i];
                if (r.frameID > 0 && r.presentEndTime > r.simStartTime) {
                    t.gpuActiveRenderUs = r.gpuActiveRenderTimeUs;
                    t.gpuFrameUs = r.gpuFrameTimeUs;
                    t.totalPcLatencyMs = float(r.presentEndTime - r.simStartTime) / 1000.0f;
                    break;
                }
            }
        }
    }
    return t;
}

} // namespace rnl
