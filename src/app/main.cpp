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
        }
        else if (a == "--hdr-nits" && i + 1 < argc) {
            exportMaxNits = std::clamp(std::strtof(argv[++i], nullptr), 100.0f, 4000.0f);
        }
        else if (a == "--frame" && i + 1 < argc) settings.frameIndex = std::clamp(std::atoi(argv[++i]), 0, 2621);
        else if (a == "--spp" && i + 1 < argc) headlessSpp = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--exposure" && i + 1 < argc) settings.exposureScale = std::strtof(argv[++i], nullptr);
        else if (a == "--no-pflare") settings.enablePflare = false;
        else if (a == "--no-dlss-rr") settings.enableDlssRr = false;
        else if (a == "--no-ser") settings.enableSer = false;
        else if (a == "--no-restir") settings.enableRestirDi = false;
        else if (a == "--no-virtual-mv") settings.enableVirtualMv = false;
        else if (a == "--no-clas") settings.enableClas = false;
        else if (a == "--no-caustics") settings.enableCaustics = false;
        else if (a == "--no-nrc") settings.enableNrc = false;
        else if (a == "--no-spectral") settings.enableSpectral = false;
        else if (a == "--dispersion" && i + 1 < argc) settings.dispersionStrength = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 0.06f);
        else if (a == "--caustic" && i + 1 < argc) settings.causticIntensity = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 5.0f);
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
                exportStart = std::clamp(std::atoi(rg.substr(0, colon).c_str()), 0, 2621);
                exportCount = std::clamp(std::atoi(rg.substr(colon + 1).c_str()), 1, 2622 - exportStart);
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

    rnl::VkContext vk;
    rnl::VkContextInitDesc initDesc{};
    initDesc.headless = headless;
    initDesc.enableValidation = true;
    initDesc.enableStreamline = true;
    initDesc.fullscreen = startFullscreen;
    initDesc.preferHdr = startHdr;
    initDesc.preferHdr10Pq = cliHdr10;
    initDesc.windowWidth = 1280;
    initDesc.windowHeight = 820;
    if (!vk.init(initDesc, &err)) {
        std::fprintf(stderr, "VkContext init failed: %s\n", err.c_str());
        return 1;
    }
    if (!headless && cliSyncOsHdr && cliHdrPref >= 0 && vk.displayHdr().osHdrSupported) {
        if (vk.setWindowsHdrEnabled(cliHdrPref == 1)) {
            vk.createOrRecreateSwapchain(vk.swapchainExtent.width, vk.swapchainExtent.height, cliHdrPref == 1, cliHdr10);
        }
    }

    rnl::RnlGpuAssets gpuAssets;
    if (!gpuAssets.upload(vk, probeImg, marbleImg, creditsImg)) {
        std::fprintf(stderr, "RnlGpuAssets upload failed\n");
        return 1;
    }

    rnl::RnlAccelerationStructures accel;
    if (!accel.buildFromScene(vk, scene, &err)) {
        std::fprintf(stderr, "Acceleration structure build failed: %s\n", err.c_str());
        return 1;
    }

    const rnl::RnlView& startView = views[static_cast<size_t>(settings.frameIndex)];
    uint32_t initW = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(startView.refWidth) : settings.showcaseWidth;
    uint32_t initH = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(startView.refHeight) : settings.showcaseHeight;

    rnl::RnlRenderer renderer;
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
        ecfg.exposureScale = settings.exposureScale;

        rnl::Av1Exporter exporter;
        if (!exporter.open(vk, gpuAssets, shaderDir, ecfg, &err)) {
            std::fprintf(stderr, "Av1Exporter::open failed: %s\n", err.c_str());
            renderer.shutdown(vk);
            accel.destroy(vk);
            gpuAssets.destroy(vk);
            vk.shutdown();
            return 1;
        }

        rnl::RenderSettings es = settings;
        es.sampleBatch = (es.tier == rnl::RenderTier::ReferenceParity) ? std::max(1u, headlessSpp) : 1u;
        es.pflareGamma = 1.0f; // Keep linear HDR extended range for BT.2020 PQ pack
        if (es.tier != rnl::RenderTier::ReferenceParity && es.pflareHaFrac == 0.25f) {
            es.pflareHaFrac = 0.08f;
            es.pflareShoulder = 0.88f;
        }
        for (int k = 0; k < exportCount; ++k) {
            int fi = std::clamp(exportStart + k, 0, static_cast<int>(views.size()) - 1);
            int pfi = std::max(0, fi - 1);
            es.frameIndex = fi;
            es.temporalReset = (k == 0);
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
            if (!exporter.submitFrame(vk, renderer.linearHdrImage(), credAlpha, &err)) {
                std::fprintf(stderr, "Av1Exporter::submitFrame(%d) failed: %s\n", k, err.c_str());
                exporter.close(vk);
                renderer.shutdown(vk);
                accel.destroy(vk);
                gpuAssets.destroy(vk);
                vk.shutdown();
                return 1;
            }
        }
        if (!exporter.close(vk, &err)) {
            std::fprintf(stderr, "Av1Exporter::close failed: %s\n", err.c_str());
        }
        std::printf("AV1 HDR10 Export OK: %s (%ux%u, frames=%u, bytes=%llu, valErrors=%u)\n",
            exportAv1Path.c_str(), ecfg.width, ecfg.height,
            exporter.encodedFrameCount(), static_cast<unsigned long long>(exporter.totalBitstreamBytes()),
            vk.validationErrorCount);
        renderer.shutdown(vk);
        accel.destroy(vk);
        gpuAssets.destroy(vk);
        vk.shutdown();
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
            renderer.shutdown(vk);
            accel.destroy(vk);
            gpuAssets.destroy(vk);
            vk.shutdown();
            return 1;
        }
        auto st = renderer.lastTimingStats();
        if (!dumpRawPath.empty()) saveImageRgbaFloat(dumpRawPath, int(renderer.targetWidth()), int(renderer.targetHeight()), rawHdr, true);
        if (!dumpFinalPath.empty()) saveImageRgbaFloat(dumpFinalPath, int(renderer.targetWidth()), int(renderer.targetHeight()), finalImg, false);
        std::printf("Headless OK (%ux%u, render=%ux%u, dlssRR=%d, ser=%d, restir=%d, rtMs=%.2f, dlssMs=%.2f, postMs=%.2f, totalMs=%.2f, valErrors=%u)\n",
            renderer.targetWidth(), renderer.targetHeight(), st.renderWidth, st.renderHeight,
            st.dlssRrUsed ? 1 : 0, settings.enableSer ? 1 : 0, settings.enableRestirDi ? 1 : 0,
            st.rtPassMs, st.dlssPassMs, st.postPassMs, st.totalGpuMs, vk.validationErrorCount);
        renderer.shutdown(vk);
        accel.destroy(vk);
        gpuAssets.destroy(vk);
        vk.shutdown();
        return (vk.validationErrorCount == 0) ? 0 : 2;
    }

    // Interactive Window + ImGui Loop
    rnl::HdrDisplayPass hdrDisplay;
    if (!hdrDisplay.init(vk, shaderDir, &err)) {
        std::fprintf(stderr, "HdrDisplayPass init failed: %s\n", err.c_str());
        renderer.shutdown(vk);
        accel.destroy(vk);
        gpuAssets.destroy(vk);
        vk.shutdown();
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
        colorFmt = vk.swapchainFormat;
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
    {
        VkFormat colorFmt = VK_FORMAT_UNDEFINED;
        VkPipelineRenderingCreateInfoKHR dynInfo{};
        ImGui_ImplVulkan_InitInfo igInfo = makeImGuiInitInfo(dynInfo, colorFmt);
        ImGui_ImplVulkan_Init(&igInfo);
    }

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
    auto recreateInteractiveSwapchain = [&](uint32_t w, uint32_t h) {
        if (w == 0 || h == 0) return;
        VkFormat prevFmt = vk.swapchainFormat;
        if (vk.createOrRecreateSwapchain(w, h, hdrCfg.hdrEnabled, hdrCfg.useHdr10Pq)) {
            hdrCfg.hdrEnabled = hdrCfg.hdrEnabled && vk.hdrSwapchainActive();
            hdrCfg.useHdr10Pq = (vk.swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            if (vk.hdrSwapchainActive()) {
                vk.applyHdrMetadata(hdrCfg.maxNits, hdrCfg.paperWhiteNits);
            }
            rebuildRenderDoneSems();
            ImGui_ImplVulkan_SetMinImageCount(static_cast<uint32_t>(std::max<size_t>(2, vk.swapchainImages.size())));
            if (vk.swapchainFormat != prevFmt) {
                ++hdrToggles;
                VkFormat newFmt = vk.swapchainFormat;
                VkPipelineRenderingCreateInfoKHR newDyn{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
                newDyn.colorAttachmentCount = 1;
                newDyn.pColorAttachmentFormats = &newFmt;
                ImGui_ImplVulkan_PipelineInfo pi{};
                pi.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                pi.PipelineRenderingCreateInfo = newDyn;
                const VkShaderModuleCreateInfo& fragCi = hdrDisplay.imguiFragCreateInfo(newFmt);
                RnlImGui_Vulkan_RecreateMainPipelineWithFragShader(&pi, &fragCi);
            }
        }
    };

    bool playingAnim = false;
    bool hideUi = false;
    bool pendingFullscreen = vk.isFullscreen();
    bool prevFsKeyDown = false;
    bool prevHideUiKeyDown = false;
    bool prevHdrKeyDown = false;
    bool wantHdr = hdrCfg.hdrEnabled;
    bool wantHdr10Pq = hdrCfg.useHdr10Pq;
    bool syncOsHdr = cliSyncOsHdr;
    bool hdrMetadataDirty = false;
    bool needSwapchainRecreate = false;
    uint32_t frameCounter = 0;
    int prevFrameIndex = settings.frameIndex;
    rnl::RenderTier prevTier = settings.tier;

    while (!glfwWindowShouldClose(vk.window) && (smokeFrames == 0 || frameCounter < static_cast<uint32_t>(smokeFrames))) {
        glfwPollEvents();
        if (glfwGetKey(vk.window, GLFW_KEY_ESCAPE) == GLFW_PRESS) break;

        bool altDown = (glfwGetKey(vk.window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                       (glfwGetKey(vk.window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
        bool fsKeyDown = (glfwGetKey(vk.window, GLFW_KEY_F11) == GLFW_PRESS) ||
                         (altDown && glfwGetKey(vk.window, GLFW_KEY_ENTER) == GLFW_PRESS);
        if (fsKeyDown && !prevFsKeyDown) {
            pendingFullscreen = !vk.isFullscreen();
        }
        prevFsKeyDown = fsKeyDown;

        if (pendingFullscreen != vk.isFullscreen()) {
            vk.setFullscreen(pendingFullscreen);
            needSwapchainRecreate = true;
        }

        bool hideUiKeyDown = (glfwGetKey(vk.window, GLFW_KEY_H) == GLFW_PRESS);
        if (hideUiKeyDown && !prevHideUiKeyDown) {
            hideUi = !hideUi;
        }
        prevHideUiKeyDown = hideUiKeyDown;

        bool hdrKeyDown = (glfwGetKey(vk.window, GLFW_KEY_F10) == GLFW_PRESS);
        if (hdrKeyDown && !prevHdrKeyDown) {
            wantHdr = !hdrCfg.hdrEnabled;
        }
        prevHdrKeyDown = hdrKeyDown;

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

        if ((wantHdr != hdrCfg.hdrEnabled) || (wantHdr && (wantHdr10Pq != hdrCfg.useHdr10Pq))) {
            if (syncOsHdr && vk.displayHdr().osHdrSupported) {
                vk.setWindowsHdrEnabled(wantHdr);
                if (wantHdr) {
                    hdrCfg.paperWhiteNits = std::clamp(vk.displayHdr().sdrWhiteNits, 180.0f, 320.0f);
                    hdrCfg.maxNits = std::clamp(vk.displayHdr().maxLuminance, 400.0f, 2000.0f);
                }
            }
            hdrCfg.hdrEnabled = wantHdr;
            hdrCfg.useHdr10Pq = wantHdr10Pq;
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
        if (needSwapchainRecreate ||
            static_cast<uint32_t>(fbW) != vk.swapchainExtent.width ||
            static_cast<uint32_t>(fbH) != vk.swapchainExtent.height) {
            recreateInteractiveSwapchain(static_cast<uint32_t>(fbW), static_cast<uint32_t>(fbH));
            needSwapchainRecreate = false;
        }

        renderer.dlss().beginFrame(frameCounter, settings.enableReflex && settings.tier != rnl::RenderTier::ReferenceParity, true);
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

        if (playingAnim) {
            settings.frameIndex = (settings.frameIndex + 1) % static_cast<int>(views.size());
        }

        const rnl::RnlView& curVw = views[static_cast<size_t>(settings.frameIndex)];
        const rnl::RnlView& prevVw = views[static_cast<size_t>(std::max(0, settings.frameIndex - 1))];

        uint32_t desiredW = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(curVw.refWidth) : settings.showcaseWidth;
        uint32_t desiredH = (settings.tier == rnl::RenderTier::ReferenceParity) ? static_cast<uint32_t>(curVw.refHeight) : settings.showcaseHeight;
        if (desiredW != renderer.targetWidth() || desiredH != renderer.targetHeight()) {
            renderer.resizeTargets(vk, desiredW, desiredH);
        }
        renderer.prepareShowcase(vk, settings);
        if (settings.frameIndex != prevFrameIndex || settings.tier != prevTier) {
            if (settings.tier == rnl::RenderTier::ReferenceParity || settings.tier != prevTier) {
                renderer.resetAccumulation();
                settings.temporalReset = (settings.tier != prevTier);
            } else {
                settings.temporalReset = false;
            }
            prevFrameIndex = settings.frameIndex;
            prevTier = settings.tier;
        } else {
            settings.temporalReset = false;
        }
        renderer.dlss().markSimulationEnd();

        // Interactive pipeline always produces linear extended HDR; HdrDisplayPass applies SDR/scRGB/HDR10 display mapping
        settings.preserveHdrExtended = true;
        settings.pflareGamma = 1.0f;
        hdrCfg.sdrShoulder = settings.enablePflare ? settings.pflareShoulder : 0.0f;

        uint32_t fi = frameCounter % kFramesInFlight;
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

        vkResetFences(vk.device, 1, &inFlightFences[fi]);
        VkCommandBuffer cmd = frameCmds[fi];
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &cbbi);

        renderer.renderToImages(cmd, scene, curVw, prevVw, optrad, settings);

        // Render aspect-fitted display pass (SDR / scRGB-16F / HDR10 PQ) into swapchain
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
            bars[1].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            bars[1].srcAccessMask = 0;
            bars[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            bars[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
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

        hdrDisplay.draw(vk, cmd, renderer.finalImage(), vk.swapchainViews[imgIdx], vk.swapchainFormat, vk.swapchainExtent, hdrCfg);

        // ImGui pass
        if (!hideUi) {
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            ImGui::Begin("RNL-RTX Controls");
            ImGui::Text("GPU: %s", vk.caps.gpuName.c_str());
            ImGui::Text("LSS=%d Spheres=%d CLAS=%d PTLAS=%d CoopVec=%d SER=%d",
                vk.caps.hasLss, vk.caps.hasSpheres, vk.caps.hasClas, vk.caps.hasPtlas, vk.caps.hasCoopVec, vk.caps.hasSerNv);
            ImGui::Text("Streamline ARM64: DLSS=%d RR=%d FG=%d Reflex=%d",
                vk.caps.dlssLoaded, vk.caps.dlssRrLoaded, vk.caps.dlssGLoaded, vk.caps.reflexLoaded);
            bool wantFullscreen = pendingFullscreen;
            if (ImGui::Checkbox("Fullscreen (F11 / Alt+Enter)", &wantFullscreen)) {
                pendingFullscreen = wantFullscreen;
            }
            ImGui::SameLine();
            ImGui::Checkbox("Hide UI (H)", &hideUi);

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
                    } else if (!syncOsHdr && !wantHdr) {
                        vk.setWindowsHdrEnabled(false);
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
                if (ImGui::Checkbox("HDR10 PQ 10-bit (else scRGB-16F)", &uiPq)) {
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
            ImGui::Checkbox("NVIDIA Reflex Low Latency", &settings.enableReflex);
            ImGui::SliderFloat("Split Wipe", &settings.splitWipeX, 0.0f, 1.0f);
            if (settings.tier == rnl::RenderTier::Tier3Neural) {
                ImGui::Separator();
                ImGui::Checkbox("Hero Spectral Dispersion (64^3 LUT)", &settings.enableSpectral);
                ImGui::Checkbox("Dispersive Crystal Caustics", &settings.enableCaustics);
                ImGui::Checkbox("CLAS Clusterized Pedestal (16x)", &settings.enableClas);
                ImGui::Checkbox("CoopVec Online NRC (RTXNS)", &settings.enableNrc);
                ImGui::SliderFloat("Dispersion B", &settings.dispersionStrength, 0.0f, 0.04f);
                ImGui::SliderFloat("Caustic Boost", &settings.causticIntensity, 0.0f, 3.0f);
            }
        }

        if (ImGui::SliderInt("anim.vf Frame", &settings.frameIndex, 0, static_cast<int>(views.size()) - 1)) renderer.resetAccumulation();
        ImGui::Checkbox("Play anim.vf", &playingAnim);
        ImGui::Checkbox("Enable pflare (-ha + vignette + shoulder)", &settings.enablePflare);
        ImGui::SliderFloat("Exposure", &settings.exposureScale, 0.1f, 3.0f);
        ImGui::SliderFloat("pflare Shoulder", &settings.pflareShoulder, 0.25f, 0.99f);
        auto st = renderer.lastTimingStats();
        const char* swapLabel = "SDR-8U";
        if (vk.swapchainFormat == VK_FORMAT_R16G16B16A16_SFLOAT) swapLabel = "scRGB-16F";
        else if (vk.swapchainFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32) swapLabel = "HDR10-PQ";
        ImGui::Text("Out: %ux%u (In: %ux%u) | DLSS-RR=%d | Swap=%s",
            renderer.targetWidth(), renderer.targetHeight(), st.renderWidth, st.renderHeight,
            st.dlssRrUsed ? 1 : 0, swapLabel);
        ImGui::Text("GPU: Total=%.2f ms (RT=%.2f, DLSS=%.2f, Post=%.2f) | PC Lat=%.2f ms",
            st.totalGpuMs, st.rtPassMs, st.dlssPassMs, st.postPassMs, st.reflex.totalPcLatencyMs);
        if (settings.tier == rnl::RenderTier::Tier3Neural) {
            ImGui::Text("Tier3: CLAS=%d (%u clusters) | NRC step=%u",
                st.tier3ClasActive ? 1 : 0, st.clasClusterCount, renderer.nrc().stepCount());
        }
        ImGui::End();

        ImGui::Render();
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

        VkImageMemoryBarrier2 presentBar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        presentBar.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        presentBar.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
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
        waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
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
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renderDoneSems[imgIdx];
        pi.swapchainCount = 1; pi.pSwapchains = &vk.swapchain;
        pi.pImageIndices = &imgIdx;
        VkResult pres = vkQueuePresentKHR(vk.graphicsQueue, &pi);
        renderer.dlss().markPresentEnd();
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            needSwapchainRecreate = true;
        }
        ++frameCounter;
    }

    vkDeviceWaitIdle(vk.device);
    for (auto s : renderDoneSems) vkDestroySemaphore(vk.device, s, nullptr);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        vkDestroyFence(vk.device, inFlightFences[i], nullptr);
        vkDestroySemaphore(vk.device, imgAvailSems[i], nullptr);
        vkDestroyCommandPool(vk.device, framePools[i], nullptr);
    }
    if (smokeFrames > 0) {
        std::printf("Interactive Smoke OK (%u frames, hdr=%d, toggles=%u, osHdrSup=%d, osHdr=%d, peak=%.0f, swapFmt=%d, %ux%u, valErrors=%u)\n",
            frameCounter, hdrCfg.hdrEnabled ? 1 : 0, hdrToggles, vk.displayHdr().osHdrSupported ? 1 : 0,
            vk.displayHdr().osHdrEnabled ? 1 : 0, vk.displayHdr().maxLuminance,
            int(vk.swapchainFormat), vk.swapchainExtent.width, vk.swapchainExtent.height, vk.validationErrorCount);
    }
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    hdrDisplay.shutdown(vk);
    renderer.shutdown(vk);
    accel.destroy(vk);
    gpuAssets.destroy(vk);
    vk.shutdown();
    return 0;
}
