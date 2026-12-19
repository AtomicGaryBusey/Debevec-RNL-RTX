#include <gtest/gtest.h>

#include "scene/rnl_anim_vf.h"
#include "scene/rnl_rad_parser.h"
#include "scene/rnl_rgbe_tiff.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

TEST(RnlSceneTest, AnimVfAndOptradParity) {
    std::string err;
    rnl::RnlOptrad optrad{};
    ASSERT_TRUE(rnl::loadOptrad(std::string(RNL_SOURCE_DIR) + "/optrad", optrad, &err)) << err;
    EXPECT_EQ(optrad.xRes, 640);
    EXPECT_EQ(optrad.yRes, 480);
    EXPECT_NEAR(optrad.pixelAspect, 1.0, 1e-6);
    EXPECT_EQ(optrad.ambientBounces, 1);
    EXPECT_EQ(optrad.maxReflections, 12);
    EXPECT_NEAR(optrad.minWeight, 0.0005, 1e-7);

    std::vector<rnl::RnlView> views;
    ASSERT_TRUE(rnl::loadAnimVf(std::string(RNL_SOURCE_DIR) + "/anim.vf", optrad, views, &err)) << err;
    ASSERT_EQ(views.size(), 2622u);

    // Frame 0: -vh 58.377258 -vv 44.958869 -vs 0.006173 -> 640x474 normaspect!
    EXPECT_EQ(views[0].refWidth, 640);
    EXPECT_EQ(views[0].refHeight, 474);
    EXPECT_NEAR(views[0].hoff, 0.006173, 1e-7);

    // Frames 1..2621: 640x480
    for (size_t i = 1; i < views.size(); ++i) {
        EXPECT_EQ(views[i].refWidth, 640) << "frame " << i;
        EXPECT_EQ(views[i].refHeight, 480) << "frame " << i;
    }

    // Check viewray unit directions & orthogonality on sample frames
    for (size_t f : {size_t(0), size_t(100), size_t(1310), size_t(2621)}) {
        rnl::Vec3 o, d;
        rnl::computePixelRay(views[f], views[f].refWidth, views[f].refHeight, 320.5, 240.5, o, d);
        EXPECT_NEAR(rnl::length(d), 1.0, 1e-6);
        EXPECT_TRUE(std::isfinite(d.x) && std::isfinite(d.y) && std::isfinite(d.z));
    }
}

TEST(RnlSceneTest, RadParserGenWormGenBoxSeparation) {
    std::string err;
    rnl::RnlScene scene;
    ASSERT_TRUE(rnl::loadRnlScene(RNL_SOURCE_DIR, scene, &err)) << err;

    // Materials: crystal, pedestal_material, gold, bronze, boxenv glow
    int crystalId = scene.findMaterial("crystal");
    int pedId = scene.findMaterial("pedestal_material");
    int goldId = scene.findMaterial("gold");
    int envId = scene.findMaterial("env_glow");
    ASSERT_GE(crystalId, 0);
    ASSERT_GE(pedId, 0);
    ASSERT_GE(goldId, 0);
    ASSERT_GE(envId, 0);

    EXPECT_EQ(scene.materials[crystalId].type, rnl::MaterialType::Dielectric);
    EXPECT_NEAR(scene.materials[crystalId].specularity, 1.5f, 1e-5f);
    EXPECT_EQ(scene.materials[pedId].texture, rnl::TextureKind::MarbleTex);
    EXPECT_NEAR(scene.materials[pedId].specularity, 0.04f, 1e-5f);
    EXPECT_EQ(scene.materials[envId].texture, rnl::TextureKind::EnvProbe);

    // Geometry counts:
    // LSS chains: 3*12 + 36 (central ring) + 9*3*15 (outer stands) = 477 segments in 31 chains,
    // plus 12 coltop edge cylinders = 43 chains, 489 LSS segments total.
    EXPECT_EQ(scene.lssChains.size(), 43u);
    EXPECT_EQ(scene.lssSegments.size(), 489u);

    // Spheres: 10 main spheres + 8 coltop corner spheres = 18
    EXPECT_EQ(scene.spheres.size(), 18u);

    // First sphere is central crystal at (0, 2.64, 0), R = 1.3
    EXPECT_EQ(scene.spheres[0].name, "0ball");
    EXPECT_NEAR(scene.spheres[0].center[0], 0.0f, 1e-4f);
    EXPECT_NEAR(scene.spheres[0].center[1], 2.64f, 1e-4f);
    EXPECT_NEAR(scene.spheres[0].center[2], 0.0f, 1e-4f);
    EXPECT_NEAR(scene.spheres[0].radius, 1.3f, 1e-5f);

    // Red crystal is at 40 deg around Y from (3, 1.383, 0) -> (3 cos 40, 1.383, -3 sin 40)
    int redMatId = scene.findMaterial("red_crystal");
    ASSERT_GE(redMatId, 0);
    auto itRed = std::find_if(scene.spheres.begin(), scene.spheres.end(),
        [redMatId](const rnl::RnlSphere& s) { return s.materialId == static_cast<uint32_t>(redMatId); });
    ASSERT_NE(itRed, scene.spheres.end());
    EXPECT_NEAR(itRed->center[0], 3.0f * std::cos(40.0f * 3.14159265f / 180.0f), 1e-4f);
    EXPECT_NEAR(itRed->center[2], -3.0f * std::sin(40.0f * 3.14159265f / 180.0f), 1e-4f);

    // Finite boxenv bounds [-250,250] x [-18,482] x [-250,250]
    EXPECT_NEAR(scene.boxEnvMin[0], -250.0f, 1e-3f);
    EXPECT_NEAR(scene.boxEnvMax[0], 250.0f, 1e-3f);
    EXPECT_NEAR(scene.boxEnvMin[1], -18.0f, 1e-3f);
    EXPECT_NEAR(scene.boxEnvMax[1], 482.0f, 1e-3f);
    EXPECT_NEAR(scene.boxEnvMin[2], -250.0f, 1e-3f);
    EXPECT_NEAR(scene.boxEnvMax[2], 250.0f, 1e-3f);

    // Triangles: 4 boxes (boxenv, coltop, colmid, colbot) * 6 quads * 2 triangles * 3 indices = 144 indices
    EXPECT_EQ(scene.triIndices.size(), 144u);

    // Verify no NaNs or zero-radius LSS segments or degenerate triangle normals
    for (const auto& s : scene.lssSegments) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_TRUE(std::isfinite(s.p0[c]) && std::isfinite(s.p1[c]));
        }
        EXPECT_GT(s.r0, 0.0f);
        EXPECT_GT(s.r1, 0.0f);
    }
    for (const auto& sp : scene.spheres) {
        for (int c = 0; c < 3; ++c) EXPECT_TRUE(std::isfinite(sp.center[c]));
        EXPECT_GT(sp.radius, 0.0f);
    }
    for (const auto& v : scene.triVertices) {
        for (int c = 0; c < 3; ++c) EXPECT_TRUE(std::isfinite(v.pos[c]) && std::isfinite(v.normal[c]));
        float nlen = std::sqrt(v.normal[0]*v.normal[0] + v.normal[1]*v.normal[1] + v.normal[2]*v.normal[2]);
        EXPECT_NEAR(nlen, 1.0f, 1e-4f);
    }
}

TEST(RnlSceneTest, AssetsHdrProbeMarbleAndCreditsTiff) {
    std::string err;
    rnl::HdrImage probe, marble;
    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/rnl_probe.hdr", probe, &err)) << err;
    EXPECT_EQ(probe.width, 900);
    EXPECT_EQ(probe.height, 900);

    double minPos = 1e9, maxVal = 0.0;
    size_t zeroCorners = 0;
    for (int y = 0; y < probe.height; ++y) {
        for (int x = 0; x < probe.width; ++x) {
            size_t idx = (size_t(y) * 900 + size_t(x)) * 4;
            float lum = 0.2651f * probe.rgba[idx] + 0.6701f * probe.rgba[idx + 1] + 0.0648f * probe.rgba[idx + 2];
            double dx = (x + 0.5) / 900.0 - 0.5;
            double dy = (y + 0.5) / 900.0 - 0.5;
            if (dx * dx + dy * dy > 0.25) {
                if (lum == 0.0f) ++zeroCorners;
            } else if (lum > 0.0f) {
                minPos = std::min(minPos, static_cast<double>(lum));
            }
            maxVal = std::max(maxVal, static_cast<double>(lum));
        }
    }
    EXPECT_GT(maxVal, 100.0);
    EXPECT_LT(minPos, 0.05);
    EXPECT_GT(zeroCorners, 170000u);

    // Verify top (+Y sky) vs bottom (-Y ground) orientation of rnl_probe.hdr!
    // In angmap.cal: +Y -> sb_v > 0.5 (top half = row ~ 100), -Y -> sb_v < 0.5 (bottom half = row ~ 800)
    auto avgLumBox = [&](int y0, int y1) {
        double sum = 0.0;
        int cnt = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = 350; x < 550; ++x) {
                size_t idx = (size_t(y) * 900 + size_t(x)) * 4;
                sum += probe.rgba[idx] + probe.rgba[idx + 1] + probe.rgba[idx + 2];
                ++cnt;
            }
        }
        return sum / cnt;
    };
    EXPECT_GT(avgLumBox(80, 220), avgLumBox(680, 820) * 3.0);

    ASSERT_TRUE(rnl::loadRadianceHdr(std::string(RNL_SOURCE_DIR) + "/marble.hdr", marble, &err)) << err;
    EXPECT_EQ(marble.width, 640);
    EXPECT_EQ(marble.height, 480);

    rnl::LdrImage credits;
    ASSERT_TRUE(rnl::loadTiffRgba8(std::string(RNL_SOURCE_DIR) + "/credits.tif", credits, &err)) << err;
    EXPECT_EQ(credits.width, 640);
    EXPECT_EQ(credits.height, 480);
}

TEST(RnlSceneTest, NegativeMalformedRgbeRadAndOptradSafety) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path tmpDir = fs::temp_directory_path() / "debevec_rnl_parser_tests";
    fs::create_directories(tmpDir, ec);

    // 1. Crafted old-RLE .hdr triggering signed rshift overflow / heap underflow (C15)
    {
        fs::path badHdr = tmpDir / "bad_rle_rshift.hdr";
        std::ofstream ofs(badHdr, std::ios::binary);
        const char* hdr = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 16\n";
        ofs.write(hdr, std::strlen(hdr));
        // Seed one valid pixel, then 5 consecutive old-RLE (1, 1, 1, 0x80) run packets
        const uint8_t payload[] = {
            128, 128, 128, 128,
            1, 1, 1, 0x80,
            1, 1, 1, 0x80,
            1, 1, 1, 0x80,
            1, 1, 1, 0x80,
            1, 1, 1, 0x80,
        };
        ofs.write(reinterpret_cast<const char*>(payload), sizeof(payload));
        ofs.close();

        rnl::HdrImage img;
        std::string err;
        EXPECT_FALSE(rnl::loadRadianceHdr(badHdr.string(), img, &err));
        fs::remove(badHdr, ec);
    }

    // 2. saveRadianceHdr / loadRadianceHdr with NaN/Inf sanitization + EXPOSURE= scaling (H25)
    {
        fs::path expHdr = tmpDir / "exposure_nan.hdr";
        const float px[8] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -5.0f, 1.0f,
            2.0f, 4.0f, 8.0f, 1.0f
        };
        std::string err;
        ASSERT_TRUE(rnl::saveRadianceHdr(expHdr.string(), 2, 1, px, 4, &err)) << err;
        rnl::HdrImage loaded;
        ASSERT_TRUE(rnl::loadRadianceHdr(expHdr.string(), loaded, &err)) << err;
        ASSERT_EQ(loaded.rgba.size(), 8u);
        for (float v : loaded.rgba) EXPECT_TRUE(std::isfinite(v));
        EXPECT_NEAR(loaded.rgba[0], 0.0f, 1e-4f);
        EXPECT_NEAR(loaded.rgba[1], 0.0f, 1e-4f);
        EXPECT_NEAR(loaded.rgba[2], 0.0f, 1e-4f);
        EXPECT_NEAR(loaded.rgba[4], 2.0f, 0.05f);
        EXPECT_NEAR(loaded.rgba[5], 4.0f, 0.1f);
        EXPECT_NEAR(loaded.rgba[6], 8.0f, 0.2f);
        fs::remove(expHdr, ec);
    }

    // 3. Truncated / negative-count .rad file must return false cleanly without throwing or OOB (C15)
    {
        fs::path badDir = tmpDir / "bad_rad_scene";
        fs::create_directories(badDir, ec);
        std::ofstream ofs(badDir / "rnl_scene.rad");
        ofs << "void plastic foo\n-3\n0\nnot_a_number\n";
        ofs.close();

        rnl::RnlScene badScene;
        std::string err;
        EXPECT_FALSE(rnl::loadRnlScene(badDir.string(), badScene, &err));
        fs::remove_all(badDir, ec);
    }

    // 4. finalizeRadianceView with pixelAspect = 0.0 must not divide by zero (M14)
    {
        rnl::RnlOptrad opt{};
        opt.xRes = 640;
        opt.yRes = 480;
        opt.pixelAspect = 0.0;
        rnl::RnlView v{};
        v.vd[2] = -1.0;
        v.vu[1] = 1.0;
        v.vh = 60.0;
        v.vv = 45.0;
        std::string err;
        ASSERT_TRUE(rnl::finalizeRadianceView(v, opt, &err)) << err;
        EXPECT_GT(v.refWidth, 0);
        EXPECT_GT(v.refHeight, 0);
    }

    fs::remove_all(tmpDir, ec);
}
