#include <gtest/gtest.h>

#include "platform/vk_context.h"
#include "renderer/as_builder.h"
#include "renderer/probe_preprocessor.h"
#include "renderer/rnl_renderer.h"
#include "scene/rnl_anim_vf.h"
#include "scene/rnl_rad_parser.h"
#include "scene/rnl_rgbe_tiff.h"
#include "video/av1_exporter.h"

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

TEST(RnlGpuTest, BlackwellContextAsBuildAndHeadlessTier1Render) {
    std::string err;
    rnl::RnlOptrad optrad{};
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    std::vector<rnl::RnlView> views;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    rnl::RnlScene scene;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;
    rnl::HdrImage probe, marble;
    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;

    rnl::VkContext vk;
    rnl::VkContextInitDesc desc{};
    desc.headless = true;
    desc.enableValidation = true;
    desc.enableStreamline = true;
    ASSERT_TRUE(vk.init(desc, &err)) << err;
    EXPECT_TRUE(vk.caps.hasLss);
    EXPECT_TRUE(vk.caps.hasSpheres);
    EXPECT_TRUE(vk.caps.hasClas);
    EXPECT_TRUE(vk.caps.hasPtlas);
    EXPECT_TRUE(vk.caps.hasCoopVec);
    EXPECT_TRUE(vk.caps.hasCoopVecTraining);
    EXPECT_TRUE(vk.caps.hasSerNv);
    EXPECT_TRUE(vk.caps.dlssLoaded);
    EXPECT_TRUE(vk.caps.dlssRrLoaded);
    EXPECT_TRUE(vk.caps.dlssGSupported);

    rnl::RnlGpuAssets assets;
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    EXPECT_NEAR(assets.aliasIntegralCheck, 1.0, 1e-4);

    rnl::RnlAccelerationStructures accel;
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 640, 480, &err)) << err;

    rnl::RenderSettings settings{};
    settings.tier = rnl::RenderTier::ReferenceParity;
    settings.frameIndex = 2621;
    settings.sampleBatch = 8;
    settings.enablePflare = true;

    std::vector<float> rawHdr, finalRgb;
    EXPECT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2620], optrad, settings, 8, &rawHdr, &finalRgb));
    EXPECT_EQ(vk.validationErrorCount, 0u);

    // Check finite non-zero center & edge pixels
    double sumLum = 0.0;
    for (size_t i = 0; i < rawHdr.size() / 4; ++i) {
        EXPECT_TRUE(std::isfinite(rawHdr[i * 4 + 0]) && std::isfinite(finalRgb[i * 4 + 0]));
        sumLum += finalRgb[i * 4 + 1];
    }
    double meanG = sumLum / (640.0 * 480.0);
    EXPECT_GT(meanG, 0.05);
    EXPECT_LT(meanG, 0.99);

    renderer.shutdown(vk);
    accel.destroy(vk);
    assets.destroy(vk);
    vk.shutdown();
}

TEST(RnlGpuTest, ShowcaseSerRestirVirtualMvAndDlssRr1080p) {
    std::string err;
    rnl::RnlOptrad optrad{};
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    std::vector<rnl::RnlView> views;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    rnl::RnlScene scene;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;
    rnl::HdrImage probe, marble;
    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;

    rnl::VkContext vk;
    rnl::VkContextInitDesc desc{};
    desc.headless = true;
    desc.enableValidation = true;
    desc.enableStreamline = true;
    ASSERT_TRUE(vk.init(desc, &err)) << err;

    rnl::RnlGpuAssets assets;
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    rnl::RnlAccelerationStructures accel;
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1920, 1080, &err)) << err;

    rnl::RenderSettings s{};
    s.tier = rnl::RenderTier::Showcase;
    s.sampleBatch = 1;
    s.enablePflare = true;
    s.pflareHaFrac = 0.08f;
    s.pflareShoulder = 0.88f;
    s.enableSer = true;
    s.enableRestirDi = true;
    s.enableVirtualMv = true;
    s.enableDlssRr = true;
    s.dlssMode = 3; // Quality (1280x720 -> 1920x1080)

    ASSERT_TRUE(renderer.prepareShowcase(vk, s));

    for (int f = 0; f < 6; ++f) {
        int fi = 2600 + f;
        s.frameIndex = fi;
        s.temporalReset = (f == 0);
        renderer.dlss().beginFrame(static_cast<uint32_t>(f), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[fi], views[std::max(0, fi - 1)], optrad, s);
        });
    }

    auto st = renderer.lastTimingStats();
    EXPECT_EQ(vk.validationErrorCount, 0u);
    EXPECT_TRUE(st.dlssRrUsed);
    EXPECT_GT(st.renderWidth, 640u);
    EXPECT_LT(st.renderWidth, 1920u);

    std::vector<float> finalRgb(1920u * 1080u * 4u);
    vk.readbackImageData(renderer.finalImage(), finalRgb.data(), finalRgb.size() * sizeof(float));
    double meanG = 0.0;
    for (size_t i = 0; i < 1920u * 1080u; ++i) {
        ASSERT_TRUE(std::isfinite(finalRgb[i * 4 + 1]));
        meanG += finalRgb[i * 4 + 1];
    }
    meanG /= double(1920u * 1080u);
    EXPECT_GT(meanG, 0.05);
    EXPECT_LT(meanG, 0.99);

    renderer.shutdown(vk);
    accel.destroy(vk);
    assets.destroy(vk);
    vk.shutdown();
}

TEST(RnlGpuTest, Av1Queue4Hdr10EncodeAndMux) {
    std::string err;
    rnl::RnlOptrad optrad{};
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    std::vector<rnl::RnlView> views;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    rnl::RnlScene scene;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;
    rnl::HdrImage probe, marble;
    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;

    rnl::VkContext vk;
    rnl::VkContextInitDesc desc{};
    desc.headless = true;
    desc.enableValidation = true;
    desc.enableStreamline = true;
    ASSERT_TRUE(vk.init(desc, &err)) << err;
    ASSERT_TRUE(vk.caps.hasAv1Encode);

    rnl::RnlGpuAssets assets;
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    rnl::RnlAccelerationStructures accel;
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1280, 720, &err)) << err;

    rnl::RenderSettings s{};
    s.tier = rnl::RenderTier::Showcase;
    s.sampleBatch = 1;
    s.dlssMode = 3;
    s.enableDlssRr = true;
    s.pflareHaFrac = 0.08f;
    s.pflareGamma = 1.0f;
    ASSERT_TRUE(renderer.prepareShowcase(vk, s));

    std::string outPath = (std::filesystem::temp_directory_path() / "debevec_test_hdr10_av1.mkv").string();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);

    rnl::Av1ExportConfig cfg{};
    cfg.outputPath = outPath;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.fps = 60;
    cfg.gopLength = 10;
    cfg.constantQIndex = 24;

    rnl::Av1Exporter exporter;
    ASSERT_TRUE(exporter.open(vk, assets, RNL_DEFAULT_SHADER_DIR, cfg, &err)) << err;

    for (int f = 0; f < 10; ++f) {
        int fi = 2600 + f;
        s.frameIndex = fi;
        s.temporalReset = (f == 0);
        renderer.dlss().beginFrame(static_cast<uint32_t>(f), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[fi], views[std::max(0, fi - 1)], optrad, s);
        });
        ASSERT_TRUE(exporter.submitFrame(vk, renderer.linearHdrImage(), (f >= 7) ? 0.8f : 0.0f, &err)) << err;
    }
    ASSERT_TRUE(exporter.close(vk, &err)) << err;
    EXPECT_EQ(exporter.encodedFrameCount(), 10u);
    EXPECT_GT(exporter.totalBitstreamBytes(), 4096u);
    EXPECT_TRUE(std::filesystem::exists(outPath));
    EXPECT_EQ(vk.validationErrorCount, 0u);
    std::filesystem::remove(outPath, ec);

    renderer.shutdown(vk);
    accel.destroy(vk);
    assets.destroy(vk);
    vk.shutdown();
}

TEST(RnlGpuTest, Tier3SpectralCausticsClasPtlasAndCoopVecNrc) {
    // 1. Validate Jakob-Hanika 64^3 Spectral LUT Rec.709 -> Spectrum -> Rec.709 round-trip error
    auto lut = rnl::RnlSpectralLut::buildCpuTable();
    const float testSamples[][3] = {
        {0.50f, 0.50f, 0.50f},
        {0.82f, 0.65f, 0.42f},
        {0.85f, 0.12f, 0.15f}, // crystal tints
        {0.55f, 0.18f, 0.72f},
        {0.80f, 0.78f, 0.16f},
        {0.18f, 0.58f, 0.52f},
    };
    double sqErr = 0.0;
    for (const auto& c : testSamples) {
        auto rt = rnl::RnlSpectralLut::testRoundTripRec709(lut, c);
        for (int k = 0; k < 3; ++k) {
            double d = double(rt[k]) - double(c[k]);
            sqErr += d * d;
        }
    }
    double rmsErr = std::sqrt(sqErr / double(std::size(testSamples) * 3));
    EXPECT_LT(rmsErr, 0.015) << "Jakob-Hanika 64^3 spectral round-trip RMS=" << rmsErr;

    std::string err;
    rnl::RnlOptrad optrad{};
    std::vector<rnl::RnlView> views;
    rnl::RnlScene scene;
    rnl::HdrImage probe, marble;
    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;

    rnl::VkContext vk;
    rnl::VkContextInitDesc id{};
    id.headless = true;
    id.enableValidation = true;
    id.enableStreamline = true;
    ASSERT_TRUE(vk.init(id, &err)) << err;
    ASSERT_TRUE(vk.caps.hasClas);
    ASSERT_TRUE(vk.caps.hasPtlas);
    ASSERT_TRUE(vk.caps.hasCoopVec);
    ASSERT_TRUE(vk.caps.hasCoopVecTraining);

    rnl::RnlGpuAssets assets;
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));

    rnl::RnlAccelerationStructures accel;
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;
    EXPECT_TRUE(accel.hasClas);
    EXPECT_TRUE(accel.hasPtlas);
    EXPECT_GE(accel.clasClusterCount, 64u);
    EXPECT_NE(accel.clasPedestalBlasAddr, 0ull);
    EXPECT_NE(accel.tier3Tlas.handle, VK_NULL_HANDLE);

    rnl::RnlRenderer renderer;
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1920, 1080, &err)) << err;
    ASSERT_TRUE(renderer.nrc().isSupported());

    rnl::RenderSettings s{};
    s.tier = rnl::RenderTier::Tier3Neural;
    s.frameIndex = 2621;
    s.sampleBatch = 1;
    s.dlssMode = 3; // Quality
    s.enableSer = true;
    s.enableRestirDi = true;
    s.enableVirtualMv = true;
    s.enableDlssRr = true;
    s.enableClas = true;
    s.enableCaustics = true;
    s.enableNrc = true;
    s.enableSpectral = true;
    s.pflareHaFrac = 0.08f;
    s.pflareShoulder = 0.88f;
    s.pflareGamma = 2.2f;
    ASSERT_TRUE(renderer.prepareShowcase(vk, s));

    // Render 20 frames first (converges caustics + initial NRC training + DLSS-RR)
    std::vector<float> outImg;
    ASSERT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2620], optrad, s, 20, nullptr, &outImg));
    EXPECT_EQ(outImg.size(), 1920u * 1080u * 4u);

    auto stats = renderer.lastTimingStats();
    EXPECT_TRUE(stats.tier3ClasActive);
    EXPECT_TRUE(stats.dlssRrUsed);
    EXPECT_GT(stats.clasClusterCount, 64u);

    // Run 1,000-step CoopVec NRC continuous online training stability check (zero NaN/Inf weight drift)
    for (int step = 0; step < 980; ++step) {
        s.temporalReset = false;
        renderer.dlss().beginFrame(static_cast<uint32_t>(20 + step), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[2621], views[2620], optrad, s);
        });
    }
    auto nrcStats = renderer.nrc().queryStats(vk);
    EXPECT_GE(nrcStats.stepCount, 1000u);
    EXPECT_TRUE(nrcStats.allWeightsFinite) << "NRC weights drifted to NaN/Inf over 1,000 frames!";
    EXPECT_GT(nrcStats.lastSampleCount, 0u);
    EXPECT_LT(nrcStats.lastRelLoss, 2.0f);

    // Verify finite output pixels on final image
    double sumLuma = 0.0;
    for (size_t i = 0; i < outImg.size(); i += 4) {
        ASSERT_TRUE(std::isfinite(outImg[i]) && std::isfinite(outImg[i + 1]) && std::isfinite(outImg[i + 2]));
        sumLuma += outImg[i] + outImg[i + 1] + outImg[i + 2];
    }
    EXPECT_GT(sumLuma / double(1920u * 1080u), 0.1);
    EXPECT_EQ(vk.validationErrorCount, 0u);

    renderer.shutdown(vk);
    accel.destroy(vk);
    assets.destroy(vk);
    vk.shutdown();
}

TEST(RnlGpuTest, Tier4UltraMotionBlurAdaptiveFp8VolumetricAndAv1QMap) {
    std::string err;
    rnl::RnlOptrad optrad{};
    std::vector<rnl::RnlView> views;
    rnl::RnlScene scene;
    rnl::HdrImage probe, marble;
    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;

    rnl::VkContext vk;
    rnl::VkContextInitDesc id{};
    id.headless = true;
    id.enableValidation = true;
    id.enableStreamline = true;
    ASSERT_TRUE(vk.init(id, &err)) << err;
    EXPECT_TRUE(vk.caps.hasMotionBlur);
    EXPECT_TRUE(vk.caps.hasRtMaint1);
    EXPECT_TRUE(vk.caps.hasTraceRaysIndirect2);
    EXPECT_TRUE(vk.caps.hasShaderAtomicFloat);
    EXPECT_TRUE(vk.caps.hasCoopVecFp8);

    rnl::RnlGpuAssets assets;
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));

    rnl::RnlAccelerationStructures accel;
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1280, 720, &err)) << err;

    rnl::RenderSettings s{};
    s.tier = rnl::RenderTier::Tier4Ultra;
    s.frameIndex = 2621;
    s.sampleBatch = 1;
    s.dlssMode = 3;
    s.enableSer = true;
    s.enableRestirDi = true;
    s.enableVirtualMv = true;
    s.enableDlssRr = true;
    s.enableClas = true;
    s.enableCaustics = true;
    s.enableNrc = true;
    s.enableSpectral = true;
    s.enableMotionBlur = true;
    s.shutterSpeed = 0.65f;
    s.fogDensity = 0.05f;
    s.fogAnisotropy = 0.68f;
    s.probeYawDeg = 25.0f;
    s.sunBoost = 1.65f;
    s.pedestalDisp = 0.6f;
    s.enableAdaptiveRt = true;
    s.adaptiveThreshold = 0.35f;
    s.enableFp8Nrc = true;
    s.enablePhysicsOrbit = true;
    s.pflareHaFrac = 0.08f;
    s.pflareShoulder = 0.88f;
    s.pflareGamma = 2.2f;
    s.showcaseWidth = 1280;
    s.showcaseHeight = 720;
    ASSERT_TRUE(renderer.prepareShowcase(vk, s));

    for (int f = 0; f < 6; ++f) {
        s.temporalReset = (f == 0);
        s.animTimeSec = static_cast<float>(f) * 0.03f;
        s.animDtSec = 0.03f;
        renderer.dlss().beginFrame(static_cast<uint32_t>(f), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[2621], views[2620], optrad, s);
        });
    }

    s.temporalReset = false;
    s.animTimeSec = 6.0f * 0.03f;
    s.animDtSec = 0.03f;
    std::vector<float> outImg;
    ASSERT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2620], optrad, s, 2, nullptr, &outImg));
    EXPECT_EQ(outImg.size(), 1280u * 720u * 4u);

    auto stats = renderer.lastTimingStats();
    EXPECT_TRUE(stats.tier4MotionActive);
    EXPECT_TRUE(stats.tier4Fp8NrcActive);
    EXPECT_TRUE(stats.tier4AdaptiveActive);
    EXPECT_TRUE(stats.tier4CausticsFloatActive);
    EXPECT_GT(stats.adaptiveRayCount, 0u);
    EXPECT_TRUE(stats.dlssRrUsed);
    EXPECT_TRUE(stats.nrc.allWeightsFinite);

    double sumLuma = 0.0;
    for (size_t i = 0; i < outImg.size(); i += 4) {
        ASSERT_TRUE(std::isfinite(outImg[i]) && std::isfinite(outImg[i + 1]) && std::isfinite(outImg[i + 2]));
        sumLuma += outImg[i] + outImg[i + 1] + outImg[i + 2];
    }
    EXPECT_GT(sumLuma / double(1280u * 720u), 0.1);

    if (vk.caps.hasAv1Encode) {
        std::string outPath = (std::filesystem::temp_directory_path() / "debevec_test_tier4_qmap_av1.mp4").string();
        std::error_code ec;
        std::filesystem::remove(outPath, ec);

        rnl::Av1ExportConfig cfg{};
        cfg.outputPath = outPath;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.fps = 60;
        cfg.gopLength = 6;
        cfg.constantQIndex = 24;
        cfg.enableQuantizationMap = true;

        rnl::Av1Exporter exporter;
        ASSERT_TRUE(exporter.open(vk, assets, RNL_DEFAULT_SHADER_DIR, cfg, &err)) << err;
        EXPECT_EQ(exporter.quantizationMapActive(), vk.caps.hasAv1QuantMap);

        for (int f = 0; f < 6; ++f) {
            int fi = 2600 + f;
            s.frameIndex = fi;
            s.temporalReset = (f == 0);
            s.animTimeSec = static_cast<float>(f) * (1.0f / 60.0f);
            s.animDtSec = 1.0f / 60.0f;
            renderer.dlss().beginFrame(static_cast<uint32_t>(10 + f), false, false);
            vk.immediateSubmit([&](VkCommandBuffer cmd) {
                renderer.renderToImages(cmd, scene, views[fi], views[std::max(0, fi - 1)], optrad, s);
            });
            ASSERT_TRUE(exporter.submitFrame(vk, renderer.linearHdrImage(), (f >= 4) ? 0.8f : 0.0f, &err)) << err;
        }
        ASSERT_TRUE(exporter.close(vk, &err)) << err;
        EXPECT_EQ(exporter.encodedFrameCount(), 6u);
        EXPECT_GT(exporter.totalBitstreamBytes(), 2048u);
        EXPECT_TRUE(std::filesystem::exists(outPath));
        std::filesystem::remove(outPath, ec);
    }

    EXPECT_EQ(vk.validationErrorCount, 0u);

    renderer.shutdown(vk);
    accel.destroy(vk);
    assets.destroy(vk);
    vk.shutdown();
}
