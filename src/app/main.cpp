#include "platform/vk_context.h"
#include "renderer/as_builder.h"
#include "renderer/hdr_display.h"
#include "renderer/probe_preprocessor.h"
#include "renderer/rnl_renderer.h"
#include "scene/rnl_anim_vf.h"
#include "scene/rnl_rad_parser.h"
#include "scene/rnl_rgbe_tiff.h"
#include "video/av1_exporter.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

void RnlImGui_Vulkan_RecreateMainPipelineWithFragShader(
    const ImGui_ImplVulkan_PipelineInfo* pipeline_info_in,
    const VkShaderModuleCreateInfo* custom_frag_info);

namespace {

std::string executableDir(const char* argv0) {
    std::error_code ec;
    auto p = std::filesystem::weakly_canonical(argv0 ? argv0 : ".", ec);
    if (p.has_parent_path()) return p.parent_path().string();
    return ".";
}

bool endsWithIgnoreCase(const std::string& s, const char* suffix) {
    size_t sl = s.size(), sf = std::strlen(suffix);
    if (sl < sf) return false;
    for (size_t i = 0; i < sf; ++i) {
        char a = static_cast<char>(std::tolower(static_cast<unsigned char>(s[sl - sf + i])));
        char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[i])));
        if (a != b) return false;
    }
    return true;
}

template <typename Fn>
struct ScopeGuard {
    Fn fn;
    bool active = true;
    explicit ScopeGuard(Fn&& f) : fn(std::move(f)) {}
    ~ScopeGuard() { if (active) fn(); }
    void dismiss() { active = false; }
};
template <typename Fn>
ScopeGuard<Fn> makeScopeGuard(Fn&& fn) { return ScopeGuard<Fn>(std::move(fn)); }

float parseFiniteFloat(const char* s, float fallback, float lo, float hi) {
    if (!s || !*s) return fallback;
    char* end = nullptr;
    float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) return fallback;
    return std::clamp(v, lo, hi);
}

bool saveImageRgbaFloat(const std::string& path, int w, int h, const std::vector<float>& rgba, bool applyGammaIfRaw) {
    if (endsWithIgnoreCase(path, ".hdr")) {
        std::string err;
        return rnl::saveRadianceHdr(path, w, h, rgba.data(), 4, &err);
    }
    std::vector<uint8_t> u8(size_t(w) * size_t(h) * 4);
    const float invG = 1.0f / 2.2f;
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = std::clamp(rgba[i * 4 + c], 0.0f, 1.0f);
            if (applyGammaIfRaw) v = std::pow(v, invG);
            u8[i * 4 + c] = static_cast<uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
        }
        u8[i * 4 + 3] = 255;
    }
    return stbi_write_png(path.c_str(), w, h, 4, u8.data(), w * 4) != 0;
}

} // namespace

int main(int argc, char** argv) {
    bool headless = false;
    rnl::RenderSettings settings{};
    settings.tier = rnl::RenderTier::ReferenceParity; // Default: Tier 1 Reference Parity
    settings.frameIndex = 2621;
    uint32_t headlessSpp = 64;
    std::string dumpRawPath;
    std::string dumpFinalPath;
    std::string exportAv1Path;
    int exportStart = 2500;
    int exportCount = 60;
    int smokeFrames = 0;
    bool startFullscreen = false;
    bool explicitTier = false;
    int cliHdrPref = -1; // -1 = follow Win11 OS HDR, 0 = force SDR, 1 = force HDR
    bool cliHdr10 = false;
    bool cliSyncOsHdr = false;
    bool testHdrToggle = false;
    float exportMaxNits = 1000.0f;
    std::string sourceDir = RNL_SOURCE_DIR;
    std::string shaderDir = executableDir(argv[0]) + "/shaders";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--headless") headless = true;
        else if (a == "--tier" && i + 1 < argc) {
            int t = std::atoi(argv[++i]);
            explicitTier = true;
            if (t == 1) settings.tier = rnl::RenderTier::ReferenceParity;
            else if (t == 2) settings.tier = rnl::RenderTier::Showcase;
            else if (t == 3) settings.tier = rnl::RenderTier::Tier3Neural;
            else if (t == 4) settings.tier = rnl::RenderTier::Tier4Ultra;
            if (t >= 2 && t <= 4) {
                settings.pflareHaFrac = 0.08f;
                settings.pflareShoulder = 0.88f;
                settings.splitWipeX = 0.0f;
            }
        }
        else if (a == "--hdr-nits" && i + 1 < argc) {
            exportMaxNits = parseFiniteFloat(argv[++i], exportMaxNits, 100.0f, 4000.0f);
        }
        else if (a == "--frame" && i + 1 < argc) settings.frameIndex = std::atoi(argv[++i]);
        else if (a == "--spp" && i + 1 < argc) headlessSpp = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--exposure" && i + 1 < argc) settings.exposureScale = parseFiniteFloat(argv[++i], settings.exposureScale, 0.01f, 32.0f);
        else if (a == "--no-pflare") settings.enablePflare = false;
        else if (a == "--no-dlss-rr") settings.enableDlssRr = false;
        else if (a == "--no-ser") settings.enableSer = false;
        else if (a == "--no-restir") settings.enableRestirDi = false;
        else if (a == "--no-virtual-mv") settings.enableVirtualMv = false;
        else if (a == "--no-clas") settings.enableClas = false;
        else if (a == "--no-caustics") settings.enableCaustics = false;
        else if (a == "--no-nrc") settings.enableNrc = false;
        else if (a == "--no-spectral") settings.enableSpectral = false;
        else if (a == "--dlss-g") settings.enableDlssG = true;
        else if (a == "--no-dlss-g") settings.enableDlssG = false;
        else if (a == "--dlss-g-frames" && i + 1 < argc) settings.dlssGFrames = static_cast<uint32_t>(std::clamp(std::atoi(argv[++i]), 1, 5));
        else if (a == "--deepdvc") settings.enableDeepDvc = true;
        else if (a == "--motion-blur") settings.enableMotionBlur = true;
        else if (a == "--no-motion-blur") settings.enableMotionBlur = false;
        else if (a == "--no-orbit") settings.enablePhysicsOrbit = false;
        else if (a == "--no-fp8") settings.enableFp8Nrc = false;
        else if (a == "--no-adaptive") settings.enableAdaptiveRt = false;
        else if (a == "--fog" && i + 1 < argc) settings.fogDensity = parseFiniteFloat(argv[++i], settings.fogDensity, 0.0f, 0.25f);
        else if (a == "--probe-yaw" && i + 1 < argc) settings.probeYawDeg = parseFiniteFloat(argv[++i], settings.probeYawDeg, -3600.0f, 3600.0f);
        else if (a == "--sun-boost" && i + 1 < argc) settings.sunBoost = parseFiniteFloat(argv[++i], settings.sunBoost, 0.2f, 6.0f);
        else if (a == "--disp" && i + 1 < argc) settings.pedestalDisp = parseFiniteFloat(argv[++i], settings.pedestalDisp, 0.0f, 2.0f);
        else if (a == "--dispersion" && i + 1 < argc) settings.dispersionStrength = parseFiniteFloat(argv[++i], settings.dispersionStrength, 0.0f, 0.06f);
        else if (a == "--caustic" && i + 1 < argc) settings.causticIntensity = parseFiniteFloat(argv[++i], settings.causticIntensity, 0.0f, 5.0f);
        else if (a == "--res" && i + 1 < argc) {
            std::string r = argv[++i];
            auto xPos = r.find('x');
            if (xPos != std::string::npos) {
                settings.showcaseWidth = static_cast<uint32_t>(std::clamp(std::atoi(r.substr(0, xPos).c_str()), 320, 7680));
                settings.showcaseHeight = static_cast<uint32_t>(std::clamp(std::atoi(r.substr(xPos + 1).c_str()), 240, 4320));
            }
        }
        else if (a == "--dlss" && i + 1 < argc) {
            std::string dm = argv[++i];
            if (dm == "off") settings.dlssMode = 0u;
            else if (dm == "perf") settings.dlssMode = 1u;
            else if (dm == "balanced") settings.dlssMode = 2u;
            else if (dm == "quality") settings.dlssMode = 3u;
            else if (dm == "ultra") settings.dlssMode = 4u;
            else if (dm == "ultraq") settings.dlssMode = 5u;
            else if (dm == "dlaa") settings.dlssMode = 6u;
        }
        else if (a == "--dump-raw" && i + 1 < argc) dumpRawPath = argv[++i];
        else if (a == "--dump-final" && i + 1 < argc) dumpFinalPath = argv[++i];
        else if (a == "--export-av1" && i + 1 < argc) { exportAv1Path = argv[++i]; headless = true; }
        else if (a == "--export-range" && i + 1 < argc) {
            std::string rg = argv[++i];
            auto colon = rg.find(':');
            if (colon != std::string::npos) {
                exportStart = std::atoi(rg.substr(0, colon).c_str());
                exportCount = std::atoi(rg.substr(colon + 1).c_str());
            }
        }
        else if (a == "--shaders" && i + 1 < argc) shaderDir = argv[++i];
        else if (a == "--fullscreen") startFullscreen = true;
        else if (a == "--hdr") cliHdrPref = 1;
        else if (a == "--no-hdr" || a == "--sdr") cliHdrPref = 0;
        else if (a == "--hdr10") { cliHdr10 = true; if (cliHdrPref < 0) cliHdrPref = 1; }
        else if (a == "--sync-os-hdr") cliSyncOsHdr = true;
        else if (a == "--test-hdr-toggle") testHdrToggle = true;
        else if (a == "--smoke-frames" && i + 1 < argc) smokeFrames = std::max(1, std::atoi(argv[++i]));
    }

    if (!std::filesystem::exists(shaderDir + "/rnl_tier1_ref.spv")) {
        if (std::filesystem::exists(RNL_DEFAULT_SHADER_DIR "/rnl_tier1_ref.spv")) {
            shaderDir = RNL_DEFAULT_SHADER_DIR;
        }
    }

    std::string err;
    rnl::RnlOptrad optrad{};
    if (!rnl::loadOptrad(sourceDir + "/optrad", optrad, &err)) {
        std::fprintf(stderr, "loadOptrad failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<rnl::RnlView> views;
    if (!rnl::loadAnimVf(sourceDir + "/anim.vf", optrad, views, &err)) {
        std::fprintf(stderr, "loadAnimVf failed: %s\n", err.c_str());
        return 1;
    }
    const int maxViewIdx = static_cast<int>(views.size()) - 1;
    settings.frameIndex = std::clamp(settings.frameIndex, 0, maxViewIdx);
    exportStart = std::clamp(exportStart, 0, maxViewIdx);
    exportCount = std::clamp(exportCount, 1, static_cast<int>(views.size()) - exportStart);

    rnl::RnlScene scene;
    if (!rnl::loadRnlScene(sourceDir, scene, &err)) {
        std::fprintf(stderr, "loadRnlScene failed: %s\n", err.c_str());
        return 1;
    }

    rnl::HdrImage probeImg, marbleImg;
    rnl::LdrImage creditsImg;
    if (!rnl::loadRadianceHdr(sourceDir + "/rnl_probe.hdr", probeImg, &err) ||
        !rnl::loadRadianceHdr(sourceDir + "/marble.hdr", marbleImg, &err) ||
        !rnl::loadTiffRgba8(sourceDir + "/credits.tif", creditsImg, &err)) {
        std::fprintf(stderr, "Asset load failed: %s\n", err.c_str());
        return 1;
    }

    const rnl::DisplayHdrInfo initialDispHdr = (!headless) ? rnl::VkContext::querySystemDisplayHdrInfo(nullptr) : rnl::DisplayHdrInfo{};
    const bool startHdr = (!headless) && (cliHdrPref == 1 || (cliHdrPref == -1 && initialDispHdr.osHdrEnabled));
    const bool startDlssG = (!headless) && (settings.tier != rnl::RenderTier::ReferenceParity) && settings.enableDlssG;
    if (startDlssG && startHdr) cliHdr10 = true;

    rnl::VkContext vk;
    rnl::VkContextInitDesc initDesc{};
    initDesc.headless = headless;
    initDesc.enableValidation = true;
    initDesc.enableStreamline = true;
    initDesc.fullscreen = startFullscreen;
    initDesc.preferHdr = startHdr;
    initDesc.preferHdr10Pq = cliHdr10;
    initDesc.startWithDlssG = startDlssG;
    initDesc.windowWidth = 1280;
    initDesc.windowHeight = 820;
    if (!vk.init(initDesc, &err)) {
        std::fprintf(stderr, "VkContext init failed: %s\n", err.c_str());
        vk.shutdown();
        return 1;
    }
    auto vkGuard = makeScopeGuard([&]() { vk.shutdown(); });

    if (!headless && cliSyncOsHdr && cliHdrPref >= 0 && vk.displayHdr().osHdrSupported) {
        if (vk.setWindowsHdrEnabled(cliHdrPref == 1)) {
            vk.createOrRecreateSwapchain(vk.swapchainExtent.width, vk.swapchainExtent.height, cliHdrPref == 1, cliHdr10);
        }
    }

    rnl::RnlGpuAssets gpuAssets;
    auto assetsGuard = makeScopeGuard([&]() { gpuAssets.destroy(vk); });
    if (!gpuAssets.upload(vk, probeImg, marbleImg, creditsImg)) {
        std::fprintf(stderr, "RnlGpuAssets upload failed\n");
        return 1;
    }

    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeScopeGuard([&]() { accel.destroy(vk); });
    if (!accel.buildFromScene(vk, scene, &err, shaderDir)) {
        std::fprintf(stderr, "Acceleration structure build failed: %s\n", err.c_str());
        return 1;
    }

    const rnl::RnlView& startView = views[static_cast<size_t>(settings.frameIndex)];
    uint32_t initW = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(startView.refWidth) : settings.showcaseWidth;
    uint32_t initH = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(startView.refHeight) : settings.showcaseHeight;

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeScopeGuard([&]() { renderer.shutdown(vk); });
    if (!renderer.init(vk, scene, gpuAssets, accel, shaderDir, initW, initH, &err)) {
        std::fprintf(stderr, "Renderer init failed: %s\n", err.c_str());
        return 1;
    }

    if (!exportAv1Path.empty()) {
        if (!explicitTier && settings.tier == rnl::RenderTier::ReferenceParity) {
            settings.tier = rnl::RenderTier::Showcase;
            if (renderer.targetWidth() != settings.showcaseWidth || renderer.targetHeight() != settings.showcaseHeight) {
                renderer.resizeTargets(vk, settings.showcaseWidth, settings.showcaseHeight);
            }
        }
        renderer.prepareShowcase(vk, settings);
        rnl::Av1ExportConfig ecfg{};
        ecfg.outputPath = exportAv1Path;
        ecfg.width = renderer.targetWidth();
        ecfg.height = renderer.targetHeight();
        ecfg.fps = 60;
        ecfg.gopLength = 60;
        ecfg.constantQIndex = 24;
        ecfg.paperWhiteNits = 203.0f;
        ecfg.maxNits = exportMaxNits;
        // renderer.finalImage() already applies settings.exposureScale (and optional pflare glare/vignette) in extended linear HDR
        ecfg.exposureScale = 1.0f;

        rnl::Av1Exporter exporter;
        auto exporterGuard = makeScopeGuard([&]() { exporter.close(vk); });
        if (!exporter.open(vk, gpuAssets, shaderDir, ecfg, &err)) {
            std::fprintf(stderr, "Av1Exporter::open failed: %s\n", err.c_str());
            return 1;
        }

        rnl::RenderSettings es = settings;
        es.sampleBatch = (es.tier == rnl::RenderTier::ReferenceParity) ? std::max(1u, headlessSpp) : 1u;
        es.preserveHdrExtended = true;
        es.pflareGamma = 1.0f; // Keep linear HDR extended range for BT.2020 PQ pack
        es.animDtSec = 1.0f / float(ecfg.fps);
        if (es.tier != rnl::RenderTier::ReferenceParity && es.pflareHaFrac == 0.25f) {
            es.pflareHaFrac = 0.08f;
            es.pflareShoulder = 0.88f;
        }
        for (int k = 0; k < exportCount; ++k) {
            int fi = std::clamp(exportStart + k, 0, static_cast<int>(views.size()) - 1);
            int pfi = (k == 0) ? fi : std::clamp(exportStart + k - 1, 0, static_cast<int>(views.size()) - 1);
            es.frameIndex = fi;
            es.temporalReset = (k == 0);
            es.animTimeSec = float(k) / float(ecfg.fps);
            if (es.tier != rnl::RenderTier::ReferenceParity) {
                renderer.dlss().beginFrame(static_cast<uint32_t>(k), false, false);
            } else {
                renderer.resetAccumulation();
            }
            vk.immediateSubmit([&](VkCommandBuffer cmd) {
                renderer.renderToImages(cmd, scene, views[fi], views[pfi], optrad, es);
            });
            // Smooth fade-in/out credits overlay at tail frames of export if >= 30 frames
            float credAlpha = 0.0f;
            if (exportCount >= 30 && k >= exportCount - 15) {
                credAlpha = std::min(1.0f, float(k - (exportCount - 15)) / 10.0f);
            }
            if (!exporter.submitFrame(vk, renderer.finalImage(), credAlpha, &err)) {
                std::fprintf(stderr, "Av1Exporter::submitFrame(%d) failed: %s\n", k, err.c_str());
                return 1;
            }
        }
        exporterGuard.dismiss();
        if (!exporter.close(vk, &err)) {
            std::fprintf(stderr, "Av1Exporter::close failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("AV1 HDR10 Export OK: %s (%ux%u, frames=%u, bytes=%llu, valErrors=%u)\n",
            exportAv1Path.c_str(), ecfg.width, ecfg.height,
            exporter.encodedFrameCount(), static_cast<unsigned long long>(exporter.totalBitstreamBytes()),
            vk.validationErrorCount);
        return (vk.validationErrorCount == 0) ? 0 : 2;
    }

    if (headless) {
        std::vector<float> rawHdr, finalImg;
        settings.sampleBatch = (settings.tier == rnl::RenderTier::ReferenceParity) ? std::min(16u, headlessSpp) : 1u;
        settings.pflareGamma = 2.2f;
        if (settings.tier != rnl::RenderTier::ReferenceParity && settings.pflareHaFrac == 0.25f) {
            settings.pflareHaFrac = 0.08f; // crisp Showcase subtle bloom unless overridden
            settings.pflareShoulder = 0.88f;
        }
        const rnl::RnlView& vw = views[static_cast<size_t>(settings.frameIndex)];
        const rnl::RnlView& prevVw = views[static_cast<size_t>(std::max(0, settings.frameIndex - 1))];
        if (!renderer.renderFrameAndReadback(vk, scene, vw, prevVw, optrad, settings, headlessSpp,
                dumpRawPath.empty() ? nullptr : &rawHdr,
                dumpFinalPath.empty() ? nullptr : &finalImg)) {
            std::fprintf(stderr, "Headless render failed (valErrors=%u)\n", vk.validationErrorCount);
            return 1;
        }
        auto st = renderer.lastTimingStats();
        if (!dumpRawPath.empty() && !saveImageRgbaFloat(dumpRawPath, int(renderer.targetWidth()), int(renderer.targetHeight()), rawHdr, true)) {
            std::fprintf(stderr, "Failed to write --dump-raw output: %s\n", dumpRawPath.c_str());
            return 1;
        }
        if (!dumpFinalPath.empty() && !saveImageRgbaFloat(dumpFinalPath, int(renderer.targetWidth()), int(renderer.targetHeight()), finalImg, false)) {
            std::fprintf(stderr, "Failed to write --dump-final output: %s\n", dumpFinalPath.c_str());
            return 1;
        }
        std::printf("Headless OK (%ux%u, render=%ux%u, dlssRR=%d, ser=%d, restir=%d, rtMs=%.2f, dlssMs=%.2f, postMs=%.2f, totalMs=%.2f, valErrors=%u)\n",
            renderer.targetWidth(), renderer.targetHeight(), st.renderWidth, st.renderHeight,
            st.dlssRrUsed ? 1 : 0, settings.enableSer ? 1 : 0, settings.enableRestirDi ? 1 : 0,
            st.rtPassMs, st.dlssPassMs, st.postPassMs, st.totalGpuMs, vk.validationErrorCount);
        return (vk.validationErrorCount == 0) ? 0 : 2;
    }

    // Interactive Window + ImGui Loop
    rnl::HdrDisplayPass hdrDisplay;
    auto hdrDisplayGuard = makeScopeGuard([&]() { hdrDisplay.shutdown(vk); });
    if (!hdrDisplay.init(vk, shaderDir, &err)) {
        std::fprintf(stderr, "HdrDisplayPass init failed: %s\n", err.c_str());
        return 1;
    }
    rnl::HdrDisplaySettings hdrCfg{};
    hdrCfg.hdrEnabled = startHdr && vk.hdrSwapchainActive();
    hdrCfg.useHdr10Pq = (vk.swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    hdrCfg.paperWhiteNits = std::clamp(vk.displayHdr().sdrWhiteNits, 180.0f, 320.0f);
    hdrCfg.maxNits = std::clamp(vk.displayHdr().maxLuminance, 400.0f, 2000.0f);
    if (vk.hdrSwapchainActive()) {
        vk.applyHdrMetadata(hdrCfg.maxNits, hdrCfg.paperWhiteNits);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForVulkan(vk.window, true);
    ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_4, [](const char* fn, void* ud) {
        return vkGetInstanceProcAddr(static_cast<VkInstance>(ud), fn);
    }, vk.instance);

    auto makeImGuiInitInfo = [&](VkPipelineRenderingCreateInfoKHR& dynInfo, VkFormat& colorFmt) {
        VkFormat baseFmt = (vk.swapchainFormat != VK_FORMAT_UNDEFINED) ? vk.swapchainFormat : VK_FORMAT_B8G8R8A8_UNORM;
        bool initOffscreenUi = (startDlssG && vk.caps.dlssGLoaded) || hdrCfg.hdrEnabled;
        colorFmt = initOffscreenUi ? VK_FORMAT_R8G8B8A8_UNORM : baseFmt;
        dynInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
        dynInfo.colorAttachmentCount = 1;
        dynInfo.pColorAttachmentFormats = &colorFmt;

        ImGui_ImplVulkan_InitInfo igInfo{};
        igInfo.ApiVersion = VK_API_VERSION_1_4;
        igInfo.Instance = vk.instance;
        igInfo.PhysicalDevice = vk.physicalDevice;
        igInfo.Device = vk.device;
        igInfo.QueueFamily = vk.graphicsFamily;
        igInfo.Queue = vk.graphicsQueue;
        igInfo.DescriptorPoolSize = 32;
        igInfo.MinImageCount = static_cast<uint32_t>(std::max<size_t>(2, vk.swapchainImages.size()));
        igInfo.ImageCount = static_cast<uint32_t>(std::max<size_t>(2, vk.swapchainImages.size()));
        igInfo.UseDynamicRendering = true;
        igInfo.PipelineInfoMain.PipelineRenderingCreateInfo = dynInfo;
        igInfo.CustomShaderFragCreateInfo = hdrDisplay.imguiFragCreateInfo(colorFmt);
        return igInfo;
    };
    VkFormat activeImGuiFmt = VK_FORMAT_UNDEFINED;
    {
        VkPipelineRenderingCreateInfoKHR dynInfo{};
        ImGui_ImplVulkan_InitInfo igInfo = makeImGuiInitInfo(dynInfo, activeImGuiFmt);
        ImGui_ImplVulkan_Init(&igInfo);
    }

    struct PostUiTargets {
        rnl::AllocatedImage imgSdrPost;
        rnl::AllocatedImage imgHudless;
        rnl::AllocatedImage imgUiOverlay;
        VkFormat hudlessFmt = VK_FORMAT_UNDEFINED;

        void destroy(const rnl::VkContext& ctx) {
            ctx.destroyImage(imgSdrPost);
            ctx.destroyImage(imgHudless);
            ctx.destroyImage(imgUiOverlay);
            hudlessFmt = VK_FORMAT_UNDEFINED;
        }
        void ensure(const rnl::VkContext& ctx, uint32_t w, uint32_t h, VkFormat swapFmt, bool needSdrPost, bool needDlssG) {
            if (w == 0 || h == 0) return;
            bool needRecreate = false;
            if (needSdrPost && (imgSdrPost.width != w || imgSdrPost.height != h)) needRecreate = true;
            if (needDlssG && (imgHudless.width != w || imgHudless.height != h || hudlessFmt != swapFmt ||
                              imgUiOverlay.width != w || imgUiOverlay.height != h)) {
                needRecreate = true;
            }
            if (!needRecreate) return;
            vkDeviceWaitIdle(ctx.device);
            destroy(ctx);
            if (needSdrPost) {
                imgSdrPost = ctx.createImage(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            }
            if (needDlssG) {
                hudlessFmt = swapFmt;
                imgHudless = ctx.createImage(w, h, swapFmt,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
                imgUiOverlay = ctx.createImage(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            }
            ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                rnl::AllocatedImage* imgs[] = {&imgSdrPost, &imgHudless, &imgUiOverlay};
                for (auto* im : imgs) {
                    if (im->image) {
                        rnl::VkContext::cmdTransitionGeneral(cmd, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                    }
                }
            });
        }
    } postUi;

    constexpr uint32_t kFramesInFlight = 2;
    VkCommandPool framePools[kFramesInFlight]{};
    VkCommandBuffer frameCmds[kFramesInFlight]{};
    VkSemaphore imgAvailSems[kFramesInFlight]{};
    VkFence inFlightFences[kFramesInFlight]{};
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = vk.graphicsFamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(vk.device, &cpci, nullptr, &framePools[i]);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = framePools[i];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(vk.device, &cbai, &frameCmds[i]);

        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(vk.device, &sci, nullptr, &imgAvailSems[i]);

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(vk.device, &fci, nullptr, &inFlightFences[i]);
    }

    std::vector<VkSemaphore> renderDoneSems;
    auto rebuildRenderDoneSems = [&]() {
        for (auto s : renderDoneSems) vkDestroySemaphore(vk.device, s, nullptr);
        renderDoneSems.assign(vk.swapchainImages.size(), VK_NULL_HANDLE);
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (auto& s : renderDoneSems) vkCreateSemaphore(vk.device, &sci, nullptr, &s);
    };
    rebuildRenderDoneSems();

    uint32_t hdrToggles = 0;
    uint64_t nextPresentId = 1;
    uint64_t lastSubmittedPresentId = 0;
    bool wantHdr = hdrCfg.hdrEnabled;
    bool wantHdr10Pq = hdrCfg.useHdr10Pq;

    auto updateImGuiPipelineFormat = [&](VkFormat targetFmt) {
        if (targetFmt == activeImGuiFmt || targetFmt == VK_FORMAT_UNDEFINED) return;
        VkPipelineRenderingCreateInfoKHR newDyn{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
        newDyn.colorAttachmentCount = 1;
        newDyn.pColorAttachmentFormats = &targetFmt;
        ImGui_ImplVulkan_PipelineInfo pi{};
        pi.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        pi.PipelineRenderingCreateInfo = newDyn;
        const VkShaderModuleCreateInfo& fragCi = hdrDisplay.imguiFragCreateInfo(targetFmt);
        RnlImGui_Vulkan_RecreateMainPipelineWithFragShader(&pi, &fragCi);
        activeImGuiFmt = targetFmt;
    };

    auto recreateInteractiveSwapchain = [&](uint32_t w, uint32_t h, bool useOffscreenUi) -> bool {
        if (w == 0 || h == 0) return false;
        VkFormat prevFmt = vk.swapchainFormat;
        if (!vk.createOrRecreateSwapchain(w, h, hdrCfg.hdrEnabled, hdrCfg.useHdr10Pq)) {
            return false;
        }
        lastSubmittedPresentId = 0;
        hdrCfg.hdrEnabled = hdrCfg.hdrEnabled && vk.hdrSwapchainActive();
        hdrCfg.useHdr10Pq = (vk.swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        wantHdr = hdrCfg.hdrEnabled;
        if (!vk.caps.dlssGLoaded) {
            wantHdr10Pq = hdrCfg.useHdr10Pq;
        }
        if (vk.hdrSwapchainActive()) {
            vk.applyHdrMetadata(hdrCfg.maxNits, hdrCfg.paperWhiteNits);
        }
        rebuildRenderDoneSems();
        ImGui_ImplVulkan_SetMinImageCount(static_cast<uint32_t>(std::max<size_t>(2, vk.swapchainImages.size())));
        if (vk.swapchainFormat != prevFmt) {
            ++hdrToggles;
        }
        VkFormat wantGuiFmt = useOffscreenUi ? VK_FORMAT_R8G8B8A8_UNORM : vk.swapchainFormat;
        updateImGuiPipelineFormat(wantGuiFmt);
        return true;
    };

    struct FreeCamState {
        bool active = false;
        rnl::Vec3 pos{0.0, 0.0, 0.0};
        float yaw = 0.0f;
        float pitch = 0.0f;
        double hLen = 1.0;
        double vLen = 1.0;
        int refW = 1280;
        int refH = 820;
        float speed = 3.2f;
        double lastMouseX = 0.0;
        double lastMouseY = 0.0;
        bool dragging = false;

        void syncFromView(const rnl::RnlView& vw) {
            pos = rnl::Vec3{vw.vp[0], vw.vp[1], vw.vp[2]};
            rnl::Vec3 d = rnl::normalize(rnl::Vec3{vw.vdir[0], vw.vdir[1], vw.vdir[2]});
            yaw = std::atan2(static_cast<float>(d.x), static_cast<float>(d.z));
            pitch = std::asin(std::clamp(static_cast<float>(d.y), -0.99f, 0.99f));
            hLen = rnl::length(rnl::Vec3{vw.hvec[0], vw.hvec[1], vw.hvec[2]});
            vLen = rnl::length(rnl::Vec3{vw.vvec[0], vw.vvec[1], vw.vvec[2]});
            refW = vw.refWidth;
            refH = vw.refHeight;
            active = true;
        }
        rnl::RnlView toView() const {
            float cp = std::cos(pitch);
            rnl::Vec3 fwd = rnl::normalize(rnl::Vec3{std::sin(yaw) * cp, std::sin(pitch), std::cos(yaw) * cp});
            rnl::Vec3 worldUp{0.0, 1.0, 0.0};
            if (std::abs(fwd.y) > 0.98) worldUp = rnl::Vec3{0.0, 0.0, 1.0};
            rnl::Vec3 right = rnl::normalize(rnl::cross(fwd, worldUp));
            rnl::Vec3 up = rnl::normalize(rnl::cross(right, fwd));
            rnl::RnlView v{};
            v.vp[0] = pos.x; v.vp[1] = pos.y; v.vp[2] = pos.z;
            v.vdir[0] = fwd.x; v.vdir[1] = fwd.y; v.vdir[2] = fwd.z;
            v.hvec[0] = right.x * hLen; v.hvec[1] = right.y * hLen; v.hvec[2] = right.z * hLen;
            v.vvec[0] = up.x * vLen;    v.vvec[1] = up.y * vLen;    v.vvec[2] = up.z * vLen;
            v.refWidth = refW;
            v.refHeight = refH;
            return v;
        }
    } freeCam;

    bool playingAnim = false;
    bool hideUi = false;
    bool pendingFullscreen = vk.isFullscreen();
    bool prevFsKeyDown = false;
    bool prevHideUiKeyDown = false;
    bool prevHdrKeyDown = false;
    bool syncOsHdr = cliSyncOsHdr;
    bool hdrMetadataDirty = false;
    bool needSwapchainRecreate = (vk.swapchain == VK_NULL_HANDLE);
    bool enablePresentPacing = vk.caps.hasPresentWait2;
    bool enablePresentMetering = vk.caps.hasPresentMetering;
    bool prevDeepDvcWanted = false;
    bool lastDlssGActive = false;
    bool lastDeepDvcActive = false;
    uint32_t frameCounter = 0;
    uint32_t slFrameId = 0;
    double lastWallTimeSec = glfwGetTime();
    int prevFrameIndex = settings.frameIndex;
    bool prevFreeCamActive = false;
    bool cameraResetRequested = false;
    rnl::RenderTier prevTier = settings.tier;
    rnl::RnlView prevLiveView = views[static_cast<size_t>(settings.frameIndex)];

    while (!glfwWindowShouldClose(vk.window) && (smokeFrames == 0 || frameCounter < static_cast<uint32_t>(smokeFrames))) {
        double nowTime = glfwGetTime();
        float frameDt = static_cast<float>(std::clamp(nowTime - lastWallTimeSec, 1.0 / 240.0, 0.1));
        lastWallTimeSec = nowTime;
        settings.animDtSec = frameDt;

        glfwPollEvents();
        if (glfwGetKey(vk.window, GLFW_KEY_ESCAPE) == GLFW_PRESS) break;

        const bool kbdCaptured = !hideUi && ImGui::GetIO().WantCaptureKeyboard;

        bool altDown = (glfwGetKey(vk.window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                       (glfwGetKey(vk.window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
        bool fsKeyDown = (glfwGetKey(vk.window, GLFW_KEY_F11) == GLFW_PRESS) ||
                         (altDown && glfwGetKey(vk.window, GLFW_KEY_ENTER) == GLFW_PRESS);
        if (fsKeyDown && !prevFsKeyDown) {
            pendingFullscreen = !vk.isFullscreen();
        }
        prevFsKeyDown = fsKeyDown;

        if (pendingFullscreen != vk.isFullscreen()) {
            if (vk.setFullscreen(pendingFullscreen)) {
                needSwapchainRecreate = true;
            } else {
                pendingFullscreen = vk.isFullscreen();
            }
        }

        bool hideUiKeyDown = !kbdCaptured && (glfwGetKey(vk.window, GLFW_KEY_H) == GLFW_PRESS);
        if (hideUiKeyDown && !prevHideUiKeyDown) {
            hideUi = !hideUi;
        }
        prevHideUiKeyDown = hideUiKeyDown;

        bool hdrKeyDown = (glfwGetKey(vk.window, GLFW_KEY_F10) == GLFW_PRESS);
        if (hdrKeyDown && !prevHdrKeyDown) {
            wantHdr = !hdrCfg.hdrEnabled;
        }
        prevHdrKeyDown = hdrKeyDown;

        if (!kbdCaptured) {
            if (glfwGetKey(vk.window, GLFW_KEY_1) == GLFW_PRESS) {
                settings.tier = rnl::RenderTier::ReferenceParity;
                settings.pflareHaFrac = 0.25f;
                settings.pflareShoulder = 0.75f;
            }
            if (glfwGetKey(vk.window, GLFW_KEY_2) == GLFW_PRESS) {
                settings.tier = rnl::RenderTier::Showcase;
                settings.pflareHaFrac = 0.08f;
                settings.pflareShoulder = 0.88f;
                settings.splitWipeX = 0.0f;
            }
            if (glfwGetKey(vk.window, GLFW_KEY_3) == GLFW_PRESS) {
                settings.tier = rnl::RenderTier::Tier3Neural;
                settings.pflareHaFrac = 0.08f;
                settings.pflareShoulder = 0.88f;
                settings.splitWipeX = 0.0f;
            }
            if (glfwGetKey(vk.window, GLFW_KEY_4) == GLFW_PRESS) {
                settings.tier = rnl::RenderTier::Tier4Ultra;
                settings.pflareHaFrac = 0.08f;
                settings.pflareShoulder = 0.88f;
                settings.splitWipeX = 0.0f;
            }
        }

        if (testHdrToggle) {
            if (frameCounter == 3) {
                wantHdr = true;
                wantHdr10Pq = false;
            } else if (frameCounter == 6) {
                wantHdr = true;
                wantHdr10Pq = true;
            } else if (frameCounter == 9) {
                wantHdr = false;
            } else if (frameCounter == 12) {
                wantHdr = true;
                wantHdr10Pq = false;
            }
        }

        const bool tierSupportsDlssG = (settings.tier != rnl::RenderTier::ReferenceParity) && renderer.dlss().hasDlssG();
        const bool wantDlssG = tierSupportsDlssG && settings.enableDlssG;
        const bool effHdr10Pq = wantDlssG ? true : wantHdr10Pq;

        if (wantDlssG != vk.caps.dlssGLoaded) {
            vkDeviceWaitIdle(vk.device);
            postUi.destroy(vk);
            renderer.dlss().freeDlssGResources();
            if (!wantDlssG) renderer.dlss().freeDeepDVCResources();
            if (!vk.setDlssGFeatureLoaded(wantDlssG) || vk.caps.dlssGLoaded != wantDlssG) {
                settings.enableDlssG = vk.caps.dlssGLoaded;
            }
            renderer.dlss().resetReflexCache();
            hdrCfg.hdrEnabled = wantHdr;
            hdrCfg.useHdr10Pq = vk.caps.dlssGLoaded ? true : wantHdr10Pq;
            needSwapchainRecreate = true;
        }

        if ((wantHdr != hdrCfg.hdrEnabled) || (wantHdr && (effHdr10Pq != hdrCfg.useHdr10Pq))) {
            if (syncOsHdr && vk.displayHdr().osHdrSupported) {
                vk.setWindowsHdrEnabled(wantHdr);
                if (wantHdr) {
                    hdrCfg.paperWhiteNits = std::clamp(vk.displayHdr().sdrWhiteNits, 180.0f, 320.0f);
                    hdrCfg.maxNits = std::clamp(vk.displayHdr().maxLuminance, 400.0f, 2000.0f);
                }
            }
            hdrCfg.hdrEnabled = wantHdr;
            hdrCfg.useHdr10Pq = effHdr10Pq;
            needSwapchainRecreate = true;
        }
        if (hdrMetadataDirty) {
            if (vk.hdrSwapchainActive()) {
                vk.applyHdrMetadata(hdrCfg.maxNits, hdrCfg.paperWhiteNits);
            }
            hdrMetadataDirty = false;
        }

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(vk.window, &fbW, &fbH);
        if (fbW == 0 || fbH == 0) {
            glfwWaitEvents();
            continue;
        }
        // Route BOTH DLSS-G and HDR (scRGB/HDR10 PQ) through offscreen R8G8B8A8 UI + linear-nits composite
        // to avoid non-linear PQ blending halos (H10) and honor live paperWhiteNits slider (M1).
        const bool wantOffscreenUi = (wantDlssG && vk.caps.dlssGLoaded) || hdrCfg.hdrEnabled;
        if (needSwapchainRecreate || vk.swapchain == VK_NULL_HANDLE ||
            static_cast<uint32_t>(fbW) != vk.swapchainExtent.width ||
            static_cast<uint32_t>(fbH) != vk.swapchainExtent.height) {
            if (!recreateInteractiveSwapchain(static_cast<uint32_t>(fbW), static_cast<uint32_t>(fbH), wantOffscreenUi)) {
                needSwapchainRecreate = true;
                continue;
            }
            needSwapchainRecreate = false;
        }
        if (vk.swapchain == VK_NULL_HANDLE) {
            needSwapchainRecreate = true;
            continue;
        }

        const bool wantDeepDvc = !hdrCfg.hdrEnabled &&
            (settings.tier != rnl::RenderTier::ReferenceParity) &&
            settings.enableDeepDvc &&
            renderer.dlss().hasDeepDvc();
        if (prevDeepDvcWanted && !wantDeepDvc) {
            vkDeviceWaitIdle(vk.device);
            renderer.dlss().freeDeepDVCResources();
        }
        prevDeepDvcWanted = wantDeepDvc;

        const bool effOffscreenUi = (wantDlssG && vk.caps.dlssGLoaded) || hdrCfg.hdrEnabled;
        postUi.ensure(vk, vk.swapchainExtent.width, vk.swapchainExtent.height, vk.swapchainFormat,
            wantDeepDvc, effOffscreenUi);
        const bool useOffscreenUiPath = effOffscreenUi && postUi.imgHudless.image && postUi.imgUiOverlay.image;
        const bool useDlssGPath = wantDlssG && vk.caps.dlssGLoaded && useOffscreenUiPath;
        updateImGuiPipelineFormat(useOffscreenUiPath ? VK_FORMAT_R8G8B8A8_UNORM : vk.swapchainFormat);

        // Acquire swapchain image BEFORE advancing simulation / calling Streamline beginFrame (H12)
        uint32_t fi = frameCounter % kFramesInFlight;
        if (!vk.caps.dlssGLoaded && enablePresentPacing && vk.swapchainPresentWait2Active && lastSubmittedPresentId > 0) {
            vk.waitForPresent2(lastSubmittedPresentId, 50000000ULL);
        }
        vkWaitForFences(vk.device, 1, &inFlightFences[fi], VK_TRUE, UINT64_MAX);

        uint32_t imgIdx = 0;
        VkResult acq = vkAcquireNextImageKHR(vk.device, vk.swapchain, UINT64_MAX, imgAvailSems[fi], VK_NULL_HANDLE, &imgIdx);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            needSwapchainRecreate = true;
            continue;
        } else if (acq == VK_SUBOPTIMAL_KHR) {
            needSwapchainRecreate = true;
        } else if (acq != VK_SUCCESS) {
            std::fprintf(stderr, "vkAcquireNextImageKHR failed (VkResult=%d)\n", int(acq));
            break;
        }

        if (settings.tier == rnl::RenderTier::Tier4Ultra && (settings.enablePhysicsOrbit || settings.pedestalDisp > 1e-4f || settings.fogDensity > 1e-4f)) {
            settings.animTimeSec += frameDt;
        }

        const bool wantReflex = (settings.enableReflex || useDlssGPath) && (settings.tier != rnl::RenderTier::ReferenceParity || useDlssGPath);
        renderer.dlss().beginFrame(slFrameId++, wantReflex, true);
        if (glfwGetKey(vk.window, GLFW_KEY_R) == GLFW_PRESS && !kbdCaptured) {
            if (freeCam.active) cameraResetRequested = true;
            freeCam.active = false;
            renderer.resetAccumulation();
        }

        // Interactive Free-Cam: Right-Click Drag look + WASD/QE movement (never blocked when hideUi is true)
        bool freeCamMoved = false;
        {
            const ImGuiIO& igIo = ImGui::GetIO();
            const bool mouseCaptured = !hideUi && igIo.WantCaptureMouse;
            double mx = 0.0, my = 0.0;
            glfwGetCursorPos(vk.window, &mx, &my);
            bool rmbDown = glfwGetMouseButton(vk.window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
            bool moveKeys = !kbdCaptured && (
                glfwGetKey(vk.window, GLFW_KEY_W) == GLFW_PRESS ||
                glfwGetKey(vk.window, GLFW_KEY_S) == GLFW_PRESS ||
                glfwGetKey(vk.window, GLFW_KEY_A) == GLFW_PRESS ||
                glfwGetKey(vk.window, GLFW_KEY_D) == GLFW_PRESS ||
                glfwGetKey(vk.window, GLFW_KEY_Q) == GLFW_PRESS ||
                glfwGetKey(vk.window, GLFW_KEY_E) == GLFW_PRESS);
            if ((rmbDown && !mouseCaptured) || moveKeys) {
                if (!freeCam.active) {
                    freeCam.syncFromView(views[static_cast<size_t>(settings.frameIndex)]);
                    freeCam.lastMouseX = mx;
                    freeCam.lastMouseY = my;
                }
            }
            if (rmbDown && !mouseCaptured) {
                if (freeCam.dragging) {
                    double dx = mx - freeCam.lastMouseX;
                    double dy = my - freeCam.lastMouseY;
                    if (std::abs(dx) > 1e-6 || std::abs(dy) > 1e-6) {
                        freeCam.yaw -= static_cast<float>(dx) * 0.0035f;
                        freeCam.pitch = std::clamp(freeCam.pitch - static_cast<float>(dy) * 0.0035f, -1.45f, 1.45f);
                        freeCamMoved = true;
                    }
                }
                freeCam.dragging = true;
            } else {
                freeCam.dragging = false;
            }
            freeCam.lastMouseX = mx;
            freeCam.lastMouseY = my;

            if (freeCam.active && moveKeys) {
                float cp = std::cos(freeCam.pitch);
                rnl::Vec3 fwd = rnl::normalize(rnl::Vec3{std::sin(freeCam.yaw) * cp, std::sin(freeCam.pitch), std::cos(freeCam.yaw) * cp});
                rnl::Vec3 worldUp{0.0, 1.0, 0.0};
                if (std::abs(fwd.y) > 0.98) worldUp = rnl::Vec3{0.0, 0.0, 1.0};
                rnl::Vec3 right = rnl::normalize(rnl::cross(fwd, worldUp));
                double step = double(freeCam.speed * frameDt);
                if (glfwGetKey(vk.window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) step *= 2.5;
                if (glfwGetKey(vk.window, GLFW_KEY_W) == GLFW_PRESS) { freeCam.pos = freeCam.pos + fwd * step; freeCamMoved = true; }
                if (glfwGetKey(vk.window, GLFW_KEY_S) == GLFW_PRESS) { freeCam.pos = freeCam.pos - fwd * step; freeCamMoved = true; }
                if (glfwGetKey(vk.window, GLFW_KEY_D) == GLFW_PRESS) { freeCam.pos = freeCam.pos + right * step; freeCamMoved = true; }
                if (glfwGetKey(vk.window, GLFW_KEY_A) == GLFW_PRESS) { freeCam.pos = freeCam.pos - right * step; freeCamMoved = true; }
                if (glfwGetKey(vk.window, GLFW_KEY_E) == GLFW_PRESS) { freeCam.pos.y += step; freeCamMoved = true; }
                if (glfwGetKey(vk.window, GLFW_KEY_Q) == GLFW_PRESS) { freeCam.pos.y -= step; freeCamMoved = true; }
            }
        }
        if (freeCamMoved && settings.tier == rnl::RenderTier::ReferenceParity) {
            renderer.resetAccumulation();
        }

        if (playingAnim && !freeCam.active) {
            settings.frameIndex = (settings.frameIndex + 1) % static_cast<int>(views.size());
        }

        const rnl::RnlView curVw = freeCam.active ? freeCam.toView() : views[static_cast<size_t>(settings.frameIndex)];
        // Always derive prevVw from the actual previously rendered frame so stationary cameras yield zero MVs
        const rnl::RnlView prevVw = (frameCounter == 0u) ? curVw : prevLiveView;
        prevLiveView = curVw;

        uint32_t desiredW = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(curVw.refWidth) : settings.showcaseWidth;
        uint32_t desiredH = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(curVw.refHeight) : settings.showcaseHeight;
        if (desiredW != renderer.targetWidth() || desiredH != renderer.targetHeight()) {
            renderer.resizeTargets(vk, desiredW, desiredH);
        }
        renderer.prepareShowcase(vk, settings);

        const bool tierChanged = (settings.tier != prevTier);
        const bool camModeChanged = (freeCam.active != prevFreeCamActive) || cameraResetRequested;
        const int frameDelta = settings.frameIndex - prevFrameIndex;
        const bool frameDiscontinuous = (!freeCam.active && std::abs(frameDelta) > 1);
        cameraResetRequested = false;

        if (tierChanged || camModeChanged || frameDiscontinuous || frameCounter == 0u) {
            renderer.resetAccumulation();
            settings.temporalReset = true;
        } else if (settings.frameIndex != prevFrameIndex) {
            if (settings.tier == rnl::RenderTier::ReferenceParity) {
                renderer.resetAccumulation();
            }
            settings.temporalReset = false;
        } else {
            settings.temporalReset = false;
        }
        prevFrameIndex = settings.frameIndex;
        prevFreeCamActive = freeCam.active;
        prevTier = settings.tier;
        renderer.dlss().markSimulationEnd();

        // Interactive pipeline always produces linear extended HDR; HdrDisplayPass applies SDR/scRGB/HDR10 display mapping
        settings.preserveHdrExtended = true;
        settings.pflareGamma = 1.0f;
        hdrCfg.sdrShoulder = settings.enablePflare ? settings.pflareShoulder : 0.0f;

        vkResetFences(vk.device, 1, &inFlightFences[fi]);
        VkCommandBuffer cmd = frameCmds[fi];
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &cbbi);

        renderer.renderToImages(cmd, scene, curVw, prevVw, optrad, settings, fi);

        // Render aspect-fitted display pass (SDR / DeepDVC / scRGB-16F / HDR10 PQ) + optional HUDless/UI separation for DLSS-G
        VkImage swpImg = vk.swapchainImages[imgIdx];
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        {
            VkImageMemoryBarrier2 bars[2]{};
            bars[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bars[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bars[0].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            bars[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bars[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[0].image = renderer.finalImage().image;
            bars[0].subresourceRange = rng;

            bars[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[1].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bars[1].srcAccessMask = 0;
            bars[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bars[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bars[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[1].image = swpImg;
            bars[1].subresourceRange = rng;

            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 2;
            di.pImageMemoryBarriers = bars;
            vkCmdPipelineBarrier2(cmd, &di);
        }

        bool deepDvcEvaluated = false;

        if (wantDeepDvc && postUi.imgSdrPost.image) {
            hdrDisplay.draw(vk, cmd, renderer.finalImage(), postUi.imgSdrPost.view, VK_FORMAT_R8G8B8A8_UNORM, vk.swapchainExtent, hdrCfg);
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgSdrPost.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            deepDvcEvaluated = renderer.dlss().evaluateDeepDVC(
                cmd, vk.swapchainExtent.width, vk.swapchainExtent.height,
                postUi.imgSdrPost, settings.deepDvcIntensity, settings.deepDvcSaturation);
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgSdrPost.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

            VkImage dstCopyImg = useOffscreenUiPath ? postUi.imgHudless.image : swpImg;
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[1] = {int32_t(vk.swapchainExtent.width), int32_t(vk.swapchainExtent.height), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[1] = {int32_t(vk.swapchainExtent.width), int32_t(vk.swapchainExtent.height), 1};
            vkCmdBlitImage(cmd, postUi.imgSdrPost.image, VK_IMAGE_LAYOUT_GENERAL, dstCopyImg, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_NEAREST);
            rnl::VkContext::cmdTransitionGeneral(cmd, dstCopyImg, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        } else if (useOffscreenUiPath) {
            hdrDisplay.draw(vk, cmd, renderer.finalImage(), postUi.imgHudless.view, vk.swapchainFormat, vk.swapchainExtent, hdrCfg);
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgHudless.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
        } else {
            hdrDisplay.draw(vk, cmd, renderer.finalImage(), vk.swapchainViews[imgIdx], vk.swapchainFormat, vk.swapchainExtent, hdrCfg);
        }

        if (!hideUi) {
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            ImGui::Begin("RNL-RTX Controls");
            ImGui::Text("GPU: %s", vk.caps.gpuName.c_str());
            ImGui::Text("HW: LSS=%d Sph=%d CLAS=%d PTLAS=%d MB=%d Ind2=%d FP8=%d AtF=%d",
                vk.caps.hasLss, vk.caps.hasSpheres, vk.caps.hasClas, vk.caps.hasPtlas,
                vk.caps.hasMotionBlur, vk.caps.hasTraceRaysIndirect2, vk.caps.hasCoopVecFp8, vk.caps.hasShaderAtomicFloat);
            ImGui::Text("SL: DLSS=%d RR=%d FG=%d DeepDVC=%d Reflex=%d | QMap=%d",
                vk.caps.dlssLoaded, vk.caps.dlssRrLoaded, vk.caps.dlssGLoaded, vk.caps.deepDvcLoaded,
                vk.caps.reflexLoaded, vk.caps.hasAv1QuantMap);
            bool wantFullscreen = pendingFullscreen;
            if (ImGui::Checkbox("Fullscreen (F11 / Alt+Enter)", &wantFullscreen)) {
                pendingFullscreen = wantFullscreen;
            }
            ImGui::SameLine();
            ImGui::Checkbox("Hide UI (H)", &hideUi);
            if (freeCam.active) {
                ImGui::SameLine();
                if (ImGui::Button("Reset Camera (R)")) {
                    freeCam.active = false;
                    cameraResetRequested = true;
                    renderer.resetAccumulation();
                }
            }
            ImGui::TextDisabled("Camera: %s (RMB Drag + WASD/QE)", freeCam.active ? "Free-Cam Active" : "anim.vf Path");

            ImGui::Separator();
            bool uiWantHdr = wantHdr;
            if (ImGui::Checkbox("HDR Output (F10)", &uiWantHdr)) {
                wantHdr = uiWantHdr;
            }
            const auto& dHdr = vk.displayHdr();
            if (dHdr.osHdrSupported) {
                ImGui::SameLine();
                bool uiSyncOs = syncOsHdr;
                if (ImGui::Checkbox("Sync Win11 OS HDR", &uiSyncOs)) {
                    syncOsHdr = uiSyncOs;
                    if (syncOsHdr) {
                        vk.setWindowsHdrEnabled(wantHdr);
                        if (wantHdr) {
                            hdrCfg.paperWhiteNits = std::clamp(vk.displayHdr().sdrWhiteNits, 180.0f, 320.0f);
                            hdrCfg.maxNits = std::clamp(vk.displayHdr().maxLuminance, 400.0f, 2000.0f);
                            hdrMetadataDirty = true;
                        }
                        needSwapchainRecreate = true;
                    } else {
                        vk.restoreInitialWindowsHdr();
                        needSwapchainRecreate = true;
                    }
                }
            }
            ImGui::Text("Display: HDR=%s | OS HDR=%s | Peak %.0f nits | SDR White %.0f nits",
                dHdr.osHdrSupported ? "Supported" : "SDR-Only",
                dHdr.osHdrEnabled ? "ON" : "OFF",
                dHdr.maxLuminance,
                dHdr.sdrWhiteNits);
            if (wantHdr && dHdr.osHdrSupported && !dHdr.osHdrEnabled) {
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.25f, 1.0f),
                    "Tip: Enable 'Sync Win11 OS HDR' (auto-restored on exit) or Win+Alt+B for 1000-nit backlight!");
            }
            if (wantHdr) {
                bool uiPq = wantHdr10Pq;
                if (wantDlssG) {
                    ImGui::BeginDisabled();
                    bool forcedPq = true;
                    ImGui::Checkbox("HDR10 PQ 10-bit (forced for DLSS-G)", &forcedPq);
                    ImGui::EndDisabled();
                } else if (ImGui::Checkbox("HDR10 PQ 10-bit (else scRGB-16F)", &uiPq)) {
                    wantHdr10Pq = uiPq;
                }
                if (ImGui::SliderFloat("HDR Paper White (nits)", &hdrCfg.paperWhiteNits, 80.0f, 450.0f)) hdrMetadataDirty = true;
                if (ImGui::SliderFloat("HDR Peak Luminance (nits)", &hdrCfg.maxNits, 400.0f, 2000.0f)) hdrMetadataDirty = true;
                ImGui::SliderFloat("HDR Contrast", &hdrCfg.contrast, 1.0f, 1.4f);
                ImGui::SliderFloat("HDR Sparkle Pop", &hdrCfg.sparkleBoost, 1.0f, 2.5f);
                ImGui::SliderFloat("Wide-Gamut Vibrance", &hdrCfg.vibrance, 0.8f, 1.6f);
            }
            ImGui::Separator();

        int modeInt = static_cast<int>(settings.tier);
        if (ImGui::RadioButton("Tier 1: 1998 Reference Parity (640x480)", &modeInt, 0)) {
            settings.tier = rnl::RenderTier::ReferenceParity;
            settings.pflareHaFrac = 0.25f;
            settings.pflareShoulder = 0.75f;
        }
        if (ImGui::RadioButton("Tier 2: Blackwell Showcase (SER + ReSTIR + DLSS-RR)", &modeInt, 1)) {
            settings.tier = rnl::RenderTier::Showcase;
            settings.pflareHaFrac = 0.08f;
            settings.pflareShoulder = 0.88f;
            settings.splitWipeX = 0.0f;
        }
        if (ImGui::RadioButton("Tier 3: Spectral/Caustics + CLAS + CoopVec NRC", &modeInt, 2)) {
            settings.tier = rnl::RenderTier::Tier3Neural;
            settings.pflareHaFrac = 0.08f;
            settings.pflareShoulder = 0.88f;
            settings.splitWipeX = 0.0f;
        }
        if (ImGui::RadioButton("Tier 4: Blackwell Ultra (MB + DynCLAS + FP8 + Fog + MFG)", &modeInt, 3)) {
            settings.tier = rnl::RenderTier::Tier4Ultra;
            settings.pflareHaFrac = 0.08f;
            settings.pflareShoulder = 0.88f;
            settings.splitWipeX = 0.0f;
        }

        if (settings.tier != rnl::RenderTier::ReferenceParity) {
            if (ImGui::Button("1080p")) { settings.showcaseWidth = 1920; settings.showcaseHeight = 1080; }
            ImGui::SameLine();
            if (ImGui::Button("1440p")) { settings.showcaseWidth = 2560; settings.showcaseHeight = 1440; }
            ImGui::SameLine();
            if (ImGui::Button("4K")) { settings.showcaseWidth = 3840; settings.showcaseHeight = 2160; }
            ImGui::SameLine();
            if (ImGui::Button("Fill")) {
                settings.showcaseWidth = std::max(320u, vk.swapchainExtent.width);
                settings.showcaseHeight = std::max(240u, vk.swapchainExtent.height);
            }

            const char* dlssLabels[] = {"Off", "Perf", "Balanced", "Quality", "UltraPerf", "DLAA"};
            const uint32_t dlssVals[] = {0u, 1u, 2u, 3u, 4u, 6u};
            int dmIdx = 3;
            for (int k = 0; k < 6; ++k) {
                if (dlssVals[k] == settings.dlssMode) { dmIdx = k; break; }
            }
            if (ImGui::Combo("DLSS Mode", &dmIdx, dlssLabels, 6)) {
                settings.dlssMode = dlssVals[dmIdx];
            }
            ImGui::Checkbox("SER (Invocation Reorder)", &settings.enableSer);
            ImGui::Checkbox("ReSTIR Env-DI", &settings.enableRestirDi);
            ImGui::Checkbox("Guarded Virtual MVs", &settings.enableVirtualMv);
            ImGui::Checkbox("DLSS Ray Reconstruction", &settings.enableDlssRr);
            if (useDlssGPath) {
                ImGui::BeginDisabled();
                bool forcedReflex = true;
                ImGui::Checkbox("NVIDIA Reflex Low Latency (required for DLSS-G)", &forcedReflex);
                ImGui::EndDisabled();
            } else {
                ImGui::Checkbox("NVIDIA Reflex Low Latency", &settings.enableReflex);
            }
            if (renderer.dlss().hasDlssG()) {
                ImGui::Checkbox("DLSS 4 Multi-Frame Gen (MFG)", &settings.enableDlssG);
                if (settings.enableDlssG) {
                    int fgN = static_cast<int>(settings.dlssGFrames);
                    int maxFg = static_cast<int>(std::max(1u, renderer.dlss().dlssGMaxFramesToGen()));
                    if (ImGui::SliderInt("Generated Frames (2x..Nx)", &fgN, 1, maxFg)) {
                        settings.dlssGFrames = static_cast<uint32_t>(fgN);
                    }
                }
            }
            if (renderer.dlss().hasDeepDvc() && !wantHdr) {
                ImGui::Checkbox("NVIDIA DeepDVC (SDR Post AI)", &settings.enableDeepDvc);
                if (settings.enableDeepDvc) {
                    ImGui::SliderFloat("DeepDVC Intensity", &settings.deepDvcIntensity, 0.0f, 1.0f);
                    ImGui::SliderFloat("DeepDVC Saturation", &settings.deepDvcSaturation, 0.0f, 1.0f);
                }
            }
            if (vk.caps.hasPresentWait2 && !wantDlssG) {
                ImGui::Checkbox("PresentWait2 Frame Pacing", &enablePresentPacing);
            }
            if (vk.caps.hasPresentMetering && !wantDlssG) {
                ImGui::SameLine();
                ImGui::Checkbox("Present Metering", &enablePresentMetering);
            }
            ImGui::SliderFloat("Split Wipe", &settings.splitWipeX, 0.0f, 1.0f);
            if (settings.tier == rnl::RenderTier::Tier3Neural || settings.tier == rnl::RenderTier::Tier4Ultra) {
                ImGui::Separator();
                ImGui::Checkbox("Hero Spectral Dispersion (64^3 LUT)", &settings.enableSpectral);
                ImGui::Checkbox("Dispersive Crystal Caustics", &settings.enableCaustics);
                ImGui::Checkbox("CLAS Clusterized Pedestal (16x)", &settings.enableClas);
                ImGui::Checkbox("CoopVec Online NRC (RTXNS)", &settings.enableNrc);
                ImGui::SliderFloat("Dispersion B", &settings.dispersionStrength, 0.0f, 0.04f);
                ImGui::SliderFloat("Caustic Boost", &settings.causticIntensity, 0.0f, 3.0f);
            }
            if (settings.tier == rnl::RenderTier::Tier4Ultra) {
                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.35f, 0.90f, 1.0f, 1.0f), "Tier 4 Blackwell Ultra");
                ImGui::Checkbox("Orbiting Spheres Physics", &settings.enablePhysicsOrbit);
                ImGui::Checkbox("HW Motion Blur (NV_motion_blur)", &settings.enableMotionBlur);
                if (settings.enableMotionBlur) {
                    ImGui::SliderFloat("Shutter Speed", &settings.shutterSpeed, 0.0f, 1.0f);
                }
                ImGui::Checkbox("FP8 E4M3 CoopVec NRC", &settings.enableFp8Nrc);
                ImGui::Checkbox("GPU Adaptive Indirect2KHR", &settings.enableAdaptiveRt);
                if (settings.enableAdaptiveRt) {
                    ImGui::SliderFloat("Adaptive Threshold", &settings.adaptiveThreshold, 0.05f, 1.0f);
                }
                ImGui::SliderFloat("Eucalyptus Volumetric Mist", &settings.fogDensity, 0.0f, 0.16f);
                ImGui::SliderFloat("Mist Forward Anisotropy (HG)", &settings.fogAnisotropy, 0.0f, 0.90f);
                ImGui::SliderFloat("Light Probe Rotation (deg)", &settings.probeYawDeg, -180.0f, 180.0f);
                ImGui::SliderFloat("Sun Peak Boost", &settings.sunBoost, 0.5f, 4.0f);
                ImGui::SliderFloat("Dynamic CLAS Relief Disp", &settings.pedestalDisp, 0.0f, 1.5f);
                ImGui::Checkbox("CLAS Cluster Heatmap", &settings.showClasClusters);
            }
        }

        if (ImGui::SliderInt("anim.vf Frame", &settings.frameIndex, 0, static_cast<int>(views.size()) - 1)) {
            freeCam.active = false;
            renderer.resetAccumulation();
        }
        ImGui::Checkbox("Play anim.vf", &playingAnim);
        ImGui::Checkbox("Enable pflare (-ha + vignette + shoulder)", &settings.enablePflare);
        ImGui::SliderFloat("Exposure", &settings.exposureScale, 0.1f, 3.0f);
        ImGui::SliderFloat("pflare Shoulder", &settings.pflareShoulder, 0.25f, 0.99f);
        auto st = renderer.lastTimingStats();
        const char* swapLabel = "SDR-8U";
        if (vk.swapchainFormat == VK_FORMAT_R16G16B16A16_SFLOAT) swapLabel = "scRGB-16F";
        else if (vk.swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32) swapLabel = "HDR10-PQ";
        ImGui::Text("Out: %ux%u (In: %ux%u) | DLSS-RR=%d MFG=%dx DVC=%d | Swap=%s",
            renderer.targetWidth(), renderer.targetHeight(), st.renderWidth, st.renderHeight,
            st.dlssRrUsed ? 1 : 0, useDlssGPath ? int(settings.dlssGFrames + 1u) : 1,
            deepDvcEvaluated ? 1 : 0, swapLabel);
        ImGui::Text("GPU: Total=%.2f ms (RT=%.2f, DLSS=%.2f, Post=%.2f) | PC Lat=%.2f ms",
            st.totalGpuMs, st.rtPassMs, st.dlssPassMs, st.postPassMs, st.reflex.totalPcLatencyMs);
        if (settings.tier == rnl::RenderTier::Tier3Neural || settings.tier == rnl::RenderTier::Tier4Ultra) {
            ImGui::Text("CLAS=%d (%u) | NRC step=%u FP8=%d | MB=%d Ind2Rays=%u AtF=%d",
                st.tier3ClasActive ? 1 : 0, st.clasClusterCount, renderer.nrc().stepCount(),
                st.tier4Fp8NrcActive ? 1 : 0, st.tier4MotionActive ? 1 : 0,
                st.adaptiveRayCount, st.tier4CausticsFloatActive ? 1 : 0);
        }
        ImGui::End();

        ImGui::Render();
        if (useOffscreenUiPath) {
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgUiOverlay.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

            VkRenderingAttachmentInfo uiAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            uiAtt.imageView = postUi.imgUiOverlay.view;
            uiAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            uiAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            uiAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            uiAtt.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};

            VkRenderingInfo uiRi{VK_STRUCTURE_TYPE_RENDERING_INFO};
            uiRi.renderArea = {{0, 0}, vk.swapchainExtent};
            uiRi.layerCount = 1;
            uiRi.colorAttachmentCount = 1;
            uiRi.pColorAttachments = &uiAtt;
            vkCmdBeginRendering(cmd, &uiRi);
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            vkCmdEndRendering(cmd);

            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgUiOverlay.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

            hdrDisplay.compositeUi(vk, cmd, postUi.imgHudless, postUi.imgUiOverlay,
                vk.swapchainViews[imgIdx], vk.swapchainFormat, vk.swapchainExtent, hdrCfg);
        } else {
            rnl::VkContext::cmdTransitionGeneral(cmd, swpImg, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

            VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            colorAtt.imageView = vk.swapchainViews[imgIdx];
            colorAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, vk.swapchainExtent};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &colorAtt;
            vkCmdBeginRendering(cmd, &ri);
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            vkCmdEndRendering(cmd);
        }
        } else if (useOffscreenUiPath) {
            // Clear UI overlay cleanly to {0,0,0,0} when UI hidden and composite HUD-less -> swapchain
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgUiOverlay.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkClearColorValue zeroCol{{0.0f, 0.0f, 0.0f, 0.0f}};
            vkCmdClearColorImage(cmd, postUi.imgUiOverlay.image, VK_IMAGE_LAYOUT_GENERAL, &zeroCol, 1, &rng);
            rnl::VkContext::cmdTransitionGeneral(cmd, postUi.imgUiOverlay.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
            hdrDisplay.compositeUi(vk, cmd, postUi.imgHudless, postUi.imgUiOverlay,
                vk.swapchainViews[imgIdx], vk.swapchainFormat, vk.swapchainExtent, hdrCfg);
        }

        if (useDlssGPath) {
            lastDlssGActive = true;
            // All Showcase Tiers (2, 3, 4) now write inverted-Z NDC depth into ndcDepthImage() (H7)
            const rnl::AllocatedImage& gDepthImg = renderer.ndcDepthImage().image
                ? renderer.ndcDepthImage()
                : renderer.linearDepthImage();
            // Avoid DLSS-G blending 8-bit sRGB UI over 10-bit PQ BT.2020 HUDless on generated frames (H10)
            const bool uiRecompMatch = !hdrCfg.useHdr10Pq;
            rnl::DlssGConfig dg{};
            dg.enable = true;
            dg.numFramesToGen = settings.dlssGFrames;
            dg.swapW = vk.swapchainExtent.width;
            dg.swapH = vk.swapchainExtent.height;
            dg.renderW = renderer.renderWidth();
            dg.renderH = renderer.renderHeight();
            dg.backBufferCount = static_cast<uint32_t>(vk.swapchainImages.size());
            dg.swapFmt = static_cast<uint32_t>(vk.swapchainFormat);
            dg.mvecFmt = static_cast<uint32_t>(renderer.motionVectorImage().format);
            dg.depthFmt = static_cast<uint32_t>(gDepthImg.format);
            dg.hudLessFmt = static_cast<uint32_t>(postUi.imgHudless.format);
            dg.uiFmt = uiRecompMatch ? static_cast<uint32_t>(postUi.imgUiOverlay.format) : 0u;
            dg.enableUiRecomp = uiRecompMatch;
            renderer.dlss().updateDlssG(dg);
            renderer.dlss().tagDlssGBuffers(
                cmd, renderer.renderWidth(), renderer.renderHeight(),
                vk.swapchainExtent.width, vk.swapchainExtent.height,
                renderer.motionVectorImage(), gDepthImg, postUi.imgHudless,
                uiRecompMatch ? &postUi.imgUiOverlay : nullptr);
        } else if (vk.caps.dlssGLoaded) {
            lastDlssGActive = false;
            rnl::DlssGConfig dg{};
            dg.enable = false;
            renderer.dlss().updateDlssG(dg);
        } else {
            lastDlssGActive = false;
        }
        lastDeepDvcActive = deepDvcEvaluated;

        VkImageMemoryBarrier2 presentBar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        presentBar.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        presentBar.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        presentBar.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        presentBar.dstAccessMask = 0;
        presentBar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        presentBar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        presentBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        presentBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        presentBar.image = swpImg;
        presentBar.subresourceRange = rng;
        VkDependencyInfo pdi{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pdi.imageMemoryBarrierCount = 1;
        pdi.pImageMemoryBarriers = &presentBar;
        vkCmdPipelineBarrier2(cmd, &pdi);

        vkEndCommandBuffer(cmd);

        VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waitInfo.semaphore = imgAvailSems[fi];
        waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        VkSemaphoreSubmitInfo sigInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sigInfo.semaphore = renderDoneSems[imgIdx];
        sigInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cbsi.commandBuffer = cmd;

        renderer.dlss().markRenderSubmitStart();
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.waitSemaphoreInfoCount = 1; si.pWaitSemaphoreInfos = &waitInfo;
        si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = 1; si.pSignalSemaphoreInfos = &sigInfo;
        vkQueueSubmit2(vk.graphicsQueue, 1, &si, inFlightFences[fi]);
        renderer.dlss().markRenderSubmitEnd();

        renderer.dlss().markPresentStart();
        uint64_t thisPresentId = nextPresentId++;
        VkPresentId2KHR presentId2{VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};
        presentId2.swapchainCount = 1;
        presentId2.pPresentIds = &thisPresentId;
        VkSetPresentConfigNV presentMeter{VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV};
        presentMeter.numFramesPerBatch = 1;
        presentMeter.presentConfigFeedback = 0;

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        if (!vk.caps.dlssGLoaded && vk.swapchainPresentWait2Active) {
            presentId2.pNext = const_cast<void*>(pi.pNext);
            pi.pNext = &presentId2;
        }
        if (!vk.caps.dlssGLoaded && vk.caps.hasPresentMetering && enablePresentMetering) {
            presentMeter.pNext = pi.pNext;
            pi.pNext = &presentMeter;
        }
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renderDoneSems[imgIdx];
        pi.swapchainCount = 1; pi.pSwapchains = &vk.swapchain;
        pi.pImageIndices = &imgIdx;
        VkResult pres = vkQueuePresentKHR(vk.graphicsQueue, &pi);
        renderer.dlss().markPresentEnd();
        if (pres == VK_SUCCESS || pres == VK_SUBOPTIMAL_KHR) {
            lastSubmittedPresentId = thisPresentId;
        }
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            needSwapchainRecreate = true;
        }
        ++frameCounter;
    }

    vkDeviceWaitIdle(vk.device);
    postUi.destroy(vk);
    for (auto s : renderDoneSems) vkDestroySemaphore(vk.device, s, nullptr);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        vkDestroyFence(vk.device, inFlightFences[i], nullptr);
        vkDestroySemaphore(vk.device, imgAvailSems[i], nullptr);
        vkDestroyCommandPool(vk.device, framePools[i], nullptr);
    }
    if (smokeFrames > 0) {
        auto tst = renderer.lastTimingStats();
        std::printf("Interactive Smoke OK (%u frames, tier=%u, hdr=%d, toggles=%u, osHdrSup=%d, osHdr=%d, peak=%.0f, swapFmt=%d, %ux%u, dlssG=%d, deepDvc=%d, mot=%d, fp8=%d, adp=%d, rays=%u, valErrors=%u)\n",
            frameCounter, static_cast<uint32_t>(settings.tier), hdrCfg.hdrEnabled ? 1 : 0, hdrToggles,
            vk.displayHdr().osHdrSupported ? 1 : 0,
            vk.displayHdr().osHdrEnabled ? 1 : 0, vk.displayHdr().maxLuminance,
            int(vk.swapchainFormat), vk.swapchainExtent.width, vk.swapchainExtent.height,
            lastDlssGActive ? 1 : 0, lastDeepDvcActive ? 1 : 0,
            tst.tier4MotionActive ? 1 : 0, tst.tier4Fp8NrcActive ? 1 : 0,
            tst.tier4AdaptiveActive ? 1 : 0, tst.adaptiveRayCount, vk.validationErrorCount);
    }
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    const uint32_t finalValErrors = vk.validationErrorCount;
    hdrDisplayGuard.dismiss();
    rendererGuard.dismiss();
    accelGuard.dismiss();
    assetsGuard.dismiss();
    vkGuard.dismiss();

    hdrDisplay.shutdown(vk);
    renderer.shutdown(vk);
    accel.destroy(vk);
    gpuAssets.destroy(vk);
    vk.shutdown();
    return (finalValErrors == 0) ? 0 : 2;
}
