#include <gtest/gtest.h>

#include "platform/vk_context.h"
#include "renderer/as_builder.h"
#include "renderer/probe_preprocessor.h"
#include "renderer/rnl_renderer.h"
#include "scene/rnl_anim_vf.h"
#include "scene/rnl_rad_parser.h"
#include "scene/rnl_rgbe_tiff.h"
#include "video/av1_exporter.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

template <typename Fn>
struct TestScopeGuard {
    Fn fn;
    bool active = true;
    explicit TestScopeGuard(Fn&& f) : fn(std::move(f)) {}
    ~TestScopeGuard() { if (active) fn(); }
    void dismiss() { active = false; }
};
template <typename Fn>
TestScopeGuard<Fn> makeGuard(Fn&& f) { return TestScopeGuard<Fn>(std::move(f)); }

bool projectWorldToPixel(
    const rnl::RnlView& vw,
    uint32_t w,
    uint32_t h,
    rnl::Vec3 worldPos,
    int& outX,
    int& outY,
    float& outViewZ)
{
    rnl::Vec3 vp{vw.vp[0], vw.vp[1], vw.vp[2]};
    rnl::Vec3 vd{vw.vdir[0], vw.vdir[1], vw.vdir[2]};
    rnl::Vec3 hv{vw.hvec[0], vw.hvec[1], vw.hvec[2]};
    rnl::Vec3 vv{vw.vvec[0], vw.vvec[1], vw.vvec[2]};
    rnl::Vec3 rel = worldPos - vp;
    double z = rnl::dot(rel, vd);
    outViewZ = static_cast<float>(z);
    if (z <= 1e-4) return false;
    double hSq = std::max(1e-9, rnl::dot(hv, hv));
    double vSq = std::max(1e-9, rnl::dot(vv, vv));
    double x = rnl::dot(rel, hv) / (z * hSq);
    double y = rnl::dot(rel, vv) / (z * vSq);
    double u = x + 0.5 - vw.hoff;
    double v = 1.0 - (y + 0.5 - vw.voff);
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) return false;
    outX = std::clamp(static_cast<int>(u * w), 0, int(w) - 1);
    outY = std::clamp(static_cast<int>(v * h), 0, int(h) - 1);
    return true;
}

rnl::Vec3 transformHeroSphereCenter(rnl::Vec3 base, float animTimeSec, bool orbiting) {
    float angle = 0.0f, lift = 0.0f;
    rnl::RnlAccelerationStructures::evalHeroSphereXform(animTimeSec, orbiting, angle, lift);
    double c = std::cos(double(angle));
    double s = std::sin(double(angle));
    return rnl::Vec3{c * base.x + s * base.z, base.y + double(lift), -s * base.x + c * base.z};
}

rnl::RnlView adjustViewAspect16x9(const rnl::RnlView& vw, uint32_t w, uint32_t h) {
    rnl::RnlView out = vw;
    double vLen = std::sqrt(vw.vvec[0]*vw.vvec[0] + vw.vvec[1]*vw.vvec[1] + vw.vvec[2]*vw.vvec[2]);
    double hLen = std::sqrt(vw.hvec[0]*vw.hvec[0] + vw.hvec[1]*vw.hvec[1] + vw.hvec[2]*vw.hvec[2]);
    if (vLen > 1e-8 && hLen > 1e-8 && w > 0 && h > 0) {
        double scale = (vLen * (double(w) / double(h))) / hLen;
        for (int c = 0; c < 3; ++c) out.hvec[c] *= scale;
    }
    return out;
}

// Verifies the central crystal sphere, outer hero spheres, and LSS stands actually hit primary rays
// in the linear depth buffer (prevents regressions where scene geometry silently disappears).
void assertGeometryVisibleInLinearDepth(
    const rnl::VkContext& vk,
    const rnl::AllocatedImage& linDepthImg,
    const rnl::RnlView& rawVw,
    const rnl::RnlScene& scene,
    float animTimeSec,
    bool orbiting,
    const char* label)
{
    ASSERT_NE(linDepthImg.image, VK_NULL_HANDLE) << label;
    const uint32_t w = linDepthImg.width;
    const uint32_t h = linDepthImg.height;
    const rnl::RnlView vw = adjustViewAspect16x9(rawVw, w, h);
    std::vector<float> depth(size_t(w) * size_t(h), 0.0f);
    vk.readbackImageData(linDepthImg, depth.data(), depth.size() * sizeof(float));

    auto minDepthPatch = [&](int cx, int cy, int rad) -> float {
        float best = 1e9f;
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                int x = std::clamp(cx + dx, 0, int(w) - 1);
                int y = std::clamp(cy + dy, 0, int(h) - 1);
                float d = depth[size_t(y) * w + size_t(x)];
                if (std::isfinite(d)) best = std::min(best, d);
            }
        }
        return best;
    };

    // 1. Central crystal sphere (scene.spheres[0])
    ASSERT_FALSE(scene.spheres.empty()) << label;
    {
        const auto& cSph = scene.spheres[0];
        rnl::Vec3 ctr{cSph.center[0], cSph.center[1], cSph.center[2]};
        if (orbiting) ctr = transformHeroSphereCenter(ctr, animTimeSec, true);
        int px = 0, py = 0;
        float viewZ = 0.0f;
        ASSERT_TRUE(projectWorldToPixel(vw, w, h, ctr, px, py, viewZ)) << label << " center sphere offscreen";
        float dPatch = minDepthPatch(px, py, 2);
        EXPECT_GT(dPatch, 0.5f) << label << " center sphere depth invalid";
        EXPECT_LT(dPatch, viewZ) << label << " center sphere missing (hit behind center / sky!)";
        EXPECT_NEAR(dPatch, viewZ - cSph.radius, 0.75f) << label << " center sphere depth mismatch";
    }

    // 2. Outer hero spheres (at least 3 visible on screen with matching depth)
    int visibleOuterCount = 0;
    for (size_t i = 1; i < scene.spheres.size(); ++i) {
        const auto& sp = scene.spheres[i];
        if (sp.name.find("corner") != std::string::npos) continue;
        rnl::Vec3 ctr{sp.center[0], sp.center[1], sp.center[2]};
        if (orbiting) ctr = transformHeroSphereCenter(ctr, animTimeSec, true);
        int px = 0, py = 0;
        float viewZ = 0.0f;
        if (!projectWorldToPixel(vw, w, h, ctr, px, py, viewZ)) continue;
        float dPatch = minDepthPatch(px, py, 2);
        if (dPatch > 0.5f && dPatch < viewZ + 0.25f && std::abs(dPatch - (viewZ - sp.radius)) < 1.25f) {
            ++visibleOuterCount;
        }
    }
    EXPECT_GE(visibleOuterCount, 5) << label << " outer spheres missing from depth buffer";

    // 3. LSS stands (segments above pedestal top y in [0.3, 1.4])
    int visibleStandCount = 0;
    for (const auto& seg : scene.lssSegments) {
        rnl::Vec3 mid{
            0.5 * (seg.p0[0] + seg.p1[0]),
            0.5 * (seg.p0[1] + seg.p1[1]),
            0.5 * (seg.p0[2] + seg.p1[2])};
        if (mid.y < 0.35 || mid.y > 1.35) continue;
        int px = 0, py = 0;
        float viewZ = 0.0f;
        if (!projectWorldToPixel(vw, w, h, mid, px, py, viewZ)) continue;
        float dPatch = minDepthPatch(px, py, 3);
        if (dPatch > 0.5f && dPatch < viewZ + 0.5f && dPatch < 50.0f) {
            ++visibleStandCount;
            if (visibleStandCount >= 4) break;
        }
    }
    EXPECT_GE(visibleStandCount, 2) << label << " LSS stands missing from depth buffer";
}

} // namespace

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
    auto vkGuard = makeGuard([&]() { vk.shutdown(); });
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
    auto assetsGuard = makeGuard([&]() { assets.destroy(vk); });
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    EXPECT_NEAR(assets.aliasIntegralCheck, 1.0, 1e-4);

    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeGuard([&]() { accel.destroy(vk); });
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeGuard([&]() { renderer.shutdown(vk); });
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 640, 480, &err)) << err;

    rnl::RenderSettings settings{};
    settings.tier = rnl::RenderTier::ReferenceParity;
    settings.frameIndex = 2621;
    settings.sampleBatch = 8;
    settings.enablePflare = true;

    std::vector<float> rawHdr, finalRgb;
    ASSERT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2620], optrad, settings, 8, &rawHdr, &finalRgb));
    EXPECT_EQ(vk.validationErrorCount, 0u);

    double sumLum = 0.0;
    for (size_t i = 0; i < rawHdr.size() / 4; ++i) {
        for (int c = 0; c < 3; ++c) {
            ASSERT_TRUE(std::isfinite(rawHdr[i * 4 + c]) && std::isfinite(finalRgb[i * 4 + c]));
        }
        sumLum += finalRgb[i * 4 + 1];
    }
    double meanG = sumLum / (640.0 * 480.0);
    EXPECT_GT(meanG, 0.05);
    EXPECT_LT(meanG, 0.99);

    // Confirm central crystal sphere region is non-trivial & distinct from corner sky
    int cx = 0, cy = 0;
    float cz = 0.0f;
    rnl::Vec3 cSph{scene.spheres[0].center[0], scene.spheres[0].center[1], scene.spheres[0].center[2]};
    ASSERT_TRUE(projectWorldToPixel(views[2621], 640, 480, cSph, cx, cy, cz));
    double sphSum = 0.0;
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -3; dx <= 3; ++dx) {
            size_t idx = (size_t(cy + dy) * 640u + size_t(cx + dx)) * 4u;
            sphSum += finalRgb[idx] + finalRgb[idx + 1] + finalRgb[idx + 2];
        }
    }
    EXPECT_GT(sphSum / 49.0, 0.05);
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
    auto vkGuard = makeGuard([&]() { vk.shutdown(); });
    rnl::VkContextInitDesc desc{};
    desc.headless = true;
    desc.enableValidation = true;
    desc.enableStreamline = true;
    ASSERT_TRUE(vk.init(desc, &err)) << err;

    rnl::RnlGpuAssets assets;
    auto assetsGuard = makeGuard([&]() { assets.destroy(vk); });
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeGuard([&]() { accel.destroy(vk); });
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeGuard([&]() { renderer.shutdown(vk); });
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

    assertGeometryVisibleInLinearDepth(vk, renderer.linearDepthImage(), views[2605], scene, 0.0f, false, "Tier2");

    std::vector<float> finalRgb(1920u * 1080u * 4u);
    vk.readbackImageData(renderer.finalImage(), finalRgb.data(), finalRgb.size() * sizeof(float));
    double meanG = 0.0;
    for (size_t i = 0; i < 1920u * 1080u; ++i) {
        ASSERT_TRUE(std::isfinite(finalRgb[i * 4 + 0]) &&
                    std::isfinite(finalRgb[i * 4 + 1]) &&
                    std::isfinite(finalRgb[i * 4 + 2]));
        meanG += finalRgb[i * 4 + 1];
    }
    meanG /= double(1920u * 1080u);
    EXPECT_GT(meanG, 0.05);
    EXPECT_LT(meanG, 0.99);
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
    auto vkGuard = makeGuard([&]() { vk.shutdown(); });
    rnl::VkContextInitDesc desc{};
    desc.headless = true;
    desc.enableValidation = true;
    desc.enableStreamline = true;
    ASSERT_TRUE(vk.init(desc, &err)) << err;
    ASSERT_TRUE(vk.caps.hasAv1Encode);

    rnl::RnlGpuAssets assets;
    auto assetsGuard = makeGuard([&]() { assets.destroy(vk); });
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));
    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeGuard([&]() { accel.destroy(vk); });
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeGuard([&]() { renderer.shutdown(vk); });
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1280, 720, &err)) << err;

    rnl::RenderSettings s{};
    s.tier = rnl::RenderTier::Showcase;
    s.sampleBatch = 1;
    s.dlssMode = 3;
    s.enableDlssRr = true;
    s.pflareHaFrac = 0.08f;
    s.preserveHdrExtended = true;
    s.pflareGamma = 1.0f;
    ASSERT_TRUE(renderer.prepareShowcase(vk, s));

    std::string outPath = (std::filesystem::temp_directory_path() / "debevec_test_hdr10_av1.mkv").string();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);
    auto fileGuard = makeGuard([&]() { std::filesystem::remove(outPath, ec); });

    rnl::Av1ExportConfig cfg{};
    cfg.outputPath = outPath;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.fps = 60;
    cfg.gopLength = 10;
    cfg.constantQIndex = 24;
    cfg.exposureScale = 1.0f;

    rnl::Av1Exporter exporter;
    auto expGuard = makeGuard([&]() { exporter.close(vk); });
    ASSERT_TRUE(exporter.open(vk, assets, RNL_DEFAULT_SHADER_DIR, cfg, &err)) << err;

    for (int f = 0; f < 10; ++f) {
        int fi = 2600 + f;
        s.frameIndex = fi;
        s.temporalReset = (f == 0);
        renderer.dlss().beginFrame(static_cast<uint32_t>(f), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[fi], views[std::max(0, fi - 1)], optrad, s);
        });
        ASSERT_TRUE(exporter.submitFrame(vk, renderer.finalImage(), (f >= 7) ? 0.8f : 0.0f, &err)) << err;
    }
    expGuard.dismiss();
    ASSERT_TRUE(exporter.close(vk, &err)) << err;
    EXPECT_EQ(exporter.encodedFrameCount(), 10u);
    EXPECT_GT(exporter.totalBitstreamBytes(), 4096u);
    EXPECT_TRUE(std::filesystem::exists(outPath));
    EXPECT_EQ(vk.validationErrorCount, 0u);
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
    auto vkGuard = makeGuard([&]() { vk.shutdown(); });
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
    auto assetsGuard = makeGuard([&]() { assets.destroy(vk); });
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));

    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeGuard([&]() { accel.destroy(vk); });
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;
    EXPECT_TRUE(accel.hasClas);
    EXPECT_TRUE(accel.hasPtlas);
    EXPECT_GE(accel.clasClusterCount, 64u);
    EXPECT_NE(accel.clasPedestalBlasAddr, 0ull);
    EXPECT_NE(accel.tier3Tlas.handle, VK_NULL_HANDLE);

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeGuard([&]() { renderer.shutdown(vk); });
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
            renderer.renderToImages(cmd, scene, views[2621], views[2621], optrad, s);
        });
    }
    auto nrcStats = renderer.nrc().queryStats(vk);
    EXPECT_GE(nrcStats.stepCount, 1000u);
    EXPECT_TRUE(nrcStats.allWeightsFinite) << "NRC weights drifted to NaN/Inf over 1,000 frames!";
    EXPECT_GT(nrcStats.lastSampleCount, 0u);
    EXPECT_LT(nrcStats.lastRelLoss, 2.0f);

    assertGeometryVisibleInLinearDepth(vk, renderer.linearDepthImage(), views[2621], scene, 0.0f, false, "Tier3");

    // Read back and verify POST-1000-step output pixels (not stale frame-20 buffer)
    std::vector<float> postTrainImg(1920u * 1080u * 4u);
    vk.readbackImageData(renderer.finalImage(), postTrainImg.data(), postTrainImg.size() * sizeof(float));
    double sumLuma = 0.0;
    for (size_t i = 0; i < postTrainImg.size(); i += 4) {
        ASSERT_TRUE(std::isfinite(postTrainImg[i]) && std::isfinite(postTrainImg[i + 1]) && std::isfinite(postTrainImg[i + 2]));
        sumLuma += postTrainImg[i] + postTrainImg[i + 1] + postTrainImg[i + 2];
    }
    EXPECT_GT(sumLuma / double(1920u * 1080u), 0.1);
    EXPECT_EQ(vk.validationErrorCount, 0u);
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
    auto vkGuard = makeGuard([&]() { vk.shutdown(); });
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
    auto assetsGuard = makeGuard([&]() { assets.destroy(vk); });
    ASSERT_TRUE(assets.upload(vk, probe, marble, credits));

    rnl::RnlAccelerationStructures accel;
    auto accelGuard = makeGuard([&]() { accel.destroy(vk); });
    ASSERT_TRUE(accel.buildFromScene(vk, scene, &err)) << err;

    rnl::RnlRenderer renderer;
    auto rendererGuard = makeGuard([&]() { renderer.shutdown(vk); });
    ASSERT_TRUE(renderer.init(vk, scene, assets, accel, RNL_DEFAULT_SHADER_DIR, 1280, 720, &err)) << err;

    // 1. Static-pose optical & geometric parity check: Tier 4 Ultra vs Tier 3 Neural
    {
        rnl::RenderSettings baseS{};
        baseS.frameIndex = 2621;
        baseS.sampleBatch = 1;
        baseS.dlssMode = 3;
        baseS.enableSer = true;
        baseS.enableRestirDi = true;
        baseS.enableVirtualMv = true;
        baseS.enableDlssRr = true;
        baseS.enableClas = true;
        baseS.enableCaustics = true;
        baseS.enableNrc = true;
        baseS.enableSpectral = true;
        baseS.pflareHaFrac = 0.08f;
        baseS.pflareShoulder = 0.88f;
        baseS.pflareGamma = 2.2f;
        baseS.showcaseWidth = 1280;
        baseS.showcaseHeight = 720;

        baseS.tier = rnl::RenderTier::Tier3Neural;
        std::vector<float> imgT3;
        ASSERT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2621], optrad, baseS, 8, nullptr, &imgT3));

        baseS.tier = rnl::RenderTier::Tier4Ultra;
        baseS.enableMotionBlur = false;
        baseS.enablePhysicsOrbit = false;
        baseS.fogDensity = 0.0f;
        baseS.probeYawDeg = 0.0f;
        baseS.sunBoost = 1.0f;
        baseS.pedestalDisp = 0.0f;
        baseS.enableAdaptiveRt = true;
        baseS.enableFp8Nrc = true;
        std::vector<float> imgT4;
        ASSERT_TRUE(renderer.renderFrameAndReadback(vk, scene, views[2621], views[2621], optrad, baseS, 8, nullptr, &imgT4));

        assertGeometryVisibleInLinearDepth(vk, renderer.linearDepthImage(), views[2621], scene, 0.0f, false, "Tier4Static");

        double mse = 0.0;
        for (size_t i = 0; i < imgT3.size(); i += 4) {
            for (int c = 0; c < 3; ++c) {
                double d = double(std::clamp(imgT3[i + c], 0.0f, 1.0f)) - double(std::clamp(imgT4[i + c], 0.0f, 1.0f));
                mse += d * d;
            }
        }
        mse /= double((imgT3.size() / 4) * 3);
        double psnr = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 100.0;
        EXPECT_GT(psnr, 24.0) << "Tier 4 static pose diverged from Tier 3! PSNR=" << psnr << " dB";
    }

    // 2. Full Tier 4 Ultra dynamic motion-blur + orbiting spheres + FP8 NRC + adaptive RT + mist check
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

    // Render 8 continuous frames (do not wipe warmup history via renderFrameAndReadback)
    for (int f = 0; f < 8; ++f) {
        s.temporalReset = (f == 0);
        s.animTimeSec = static_cast<float>(f) * 0.03f;
        s.animDtSec = 0.03f;
        renderer.dlss().beginFrame(static_cast<uint32_t>(20 + f), false, false);
        vk.immediateSubmit([&](VkCommandBuffer cmd) {
            renderer.renderToImages(cmd, scene, views[2621], views[2621], optrad, s, 0u);
        });
    }

    // Verify all orbs & LSS stands remain visible in Tier 4 motion-TLAS mode!
    assertGeometryVisibleInLinearDepth(vk, renderer.linearDepthImage(), views[2621], scene, s.animTimeSec, true, "Tier4Motion");

    auto stats = renderer.lastTimingStats();
    EXPECT_TRUE(stats.tier4MotionActive);
    EXPECT_TRUE(stats.tier4Fp8NrcActive);
    EXPECT_TRUE(stats.tier4AdaptiveActive);
    EXPECT_TRUE(stats.tier4CausticsFloatActive);
    EXPECT_GT(stats.adaptiveRayCount, 0u);
    EXPECT_TRUE(stats.dlssRrUsed);

    // Explicitly query GPU NRC weights (previously false-passed on unpopulated stats.nrc)
    auto nrcStats = renderer.nrc().queryStats(vk);
    EXPECT_GE(nrcStats.stepCount, 4u);
    EXPECT_TRUE(nrcStats.allWeightsFinite);

    std::vector<float> outImg(1280u * 720u * 4u);
    vk.readbackImageData(renderer.finalImage(), outImg.data(), outImg.size() * sizeof(float));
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
        auto fileGuard = makeGuard([&]() { std::filesystem::remove(outPath, ec); });

        rnl::Av1ExportConfig cfg{};
        cfg.outputPath = outPath;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.fps = 60;
        cfg.gopLength = 6;
        cfg.constantQIndex = 24;
        cfg.exposureScale = 1.0f;
        cfg.enableQuantizationMap = true;

        rnl::Av1Exporter exporter;
        auto expGuard = makeGuard([&]() { exporter.close(vk); });
        ASSERT_TRUE(exporter.open(vk, assets, RNL_DEFAULT_SHADER_DIR, cfg, &err)) << err;
        EXPECT_EQ(exporter.quantizationMapActive(), vk.caps.hasAv1QuantMap);

        s.preserveHdrExtended = true;
        s.pflareGamma = 1.0f;
        for (int f = 0; f < 6; ++f) {
            int fi = 2600 + f;
            s.frameIndex = fi;
            s.temporalReset = (f == 0);
            s.animTimeSec = static_cast<float>(f) * (1.0f / 60.0f);
            s.animDtSec = 1.0f / 60.0f;
            renderer.dlss().beginFrame(static_cast<uint32_t>(40 + f), false, false);
            vk.immediateSubmit([&](VkCommandBuffer cmd) {
                renderer.renderToImages(cmd, scene, views[fi], views[std::max(0, fi - 1)], optrad, s);
            });
            ASSERT_TRUE(exporter.submitFrame(vk, renderer.finalImage(), (f >= 4) ? 0.8f : 0.0f, &err)) << err;
        }
        expGuard.dismiss();
        ASSERT_TRUE(exporter.close(vk, &err)) << err;
        EXPECT_EQ(exporter.encodedFrameCount(), 6u);
        EXPECT_GT(exporter.totalBitstreamBytes(), 2048u);
        EXPECT_TRUE(std::filesystem::exists(outPath));
    }

    EXPECT_EQ(vk.validationErrorCount, 0u);
}
