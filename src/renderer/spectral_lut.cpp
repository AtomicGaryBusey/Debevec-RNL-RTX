#include "renderer/spectral_lut.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

namespace rnl {

namespace {

// CIE 1931 2-degree standard observer CMFs (380..780 nm, 5 nm steps, 81 bins)
constexpr float kCieX[81] = {
    0.0014f, 0.0022f, 0.0042f, 0.0076f, 0.0143f, 0.0232f, 0.0435f, 0.0776f, 0.1344f, 0.2148f,
    0.2839f, 0.3285f, 0.3483f, 0.3481f, 0.3362f, 0.3187f, 0.2908f, 0.2511f, 0.1954f, 0.1421f,
    0.0956f, 0.0580f, 0.0320f, 0.0147f, 0.0049f, 0.0024f, 0.0093f, 0.0291f, 0.0633f, 0.1096f,
    0.1655f, 0.2257f, 0.2904f, 0.3597f, 0.4334f, 0.5121f, 0.5945f, 0.6784f, 0.7621f, 0.8425f,
    0.9163f, 0.9786f, 1.0263f, 1.0567f, 1.0622f, 1.0456f, 1.0026f, 0.9384f, 0.8544f, 0.7514f,
    0.6424f, 0.5419f, 0.4479f, 0.3608f, 0.2835f, 0.2187f, 0.1649f, 0.1212f, 0.0874f, 0.0636f,
    0.0468f, 0.0329f, 0.0227f, 0.0158f, 0.0114f, 0.0081f, 0.0058f, 0.0041f, 0.0029f, 0.0020f,
    0.0014f, 0.0010f, 0.0007f, 0.0005f, 0.0003f, 0.0002f, 0.0002f, 0.0001f, 0.0001f, 0.0001f,
    0.0000f
};
constexpr float kCieY[81] = {
    0.0000f, 0.0001f, 0.0001f, 0.0002f, 0.0004f, 0.0006f, 0.0012f, 0.0022f, 0.0040f, 0.0073f,
    0.0116f, 0.0168f, 0.0230f, 0.0298f, 0.0380f, 0.0480f, 0.0600f, 0.0739f, 0.0910f, 0.1126f,
    0.1390f, 0.1693f, 0.2080f, 0.2586f, 0.3230f, 0.4073f, 0.5030f, 0.6082f, 0.7100f, 0.7932f,
    0.8620f, 0.9149f, 0.9540f, 0.9803f, 0.9950f, 1.0000f, 0.9950f, 0.9786f, 0.9520f, 0.9154f,
    0.8700f, 0.8163f, 0.7570f, 0.6949f, 0.6310f, 0.5668f, 0.5030f, 0.4412f, 0.3810f, 0.3210f,
    0.2650f, 0.2170f, 0.1750f, 0.1382f, 0.1070f, 0.0816f, 0.0610f, 0.0446f, 0.0320f, 0.0232f,
    0.0170f, 0.0119f, 0.0082f, 0.0057f, 0.0041f, 0.0029f, 0.0021f, 0.0015f, 0.0010f, 0.0007f,
    0.0005f, 0.0004f, 0.0002f, 0.0002f, 0.0001f, 0.0001f, 0.0001f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f
};
constexpr float kCieZ[81] = {
    0.0065f, 0.0105f, 0.0201f, 0.0362f, 0.0679f, 0.1102f, 0.2074f, 0.3713f, 0.6456f, 1.0391f,
    1.3856f, 1.6230f, 1.7471f, 1.7826f, 1.7721f, 1.7441f, 1.6692f, 1.5281f, 1.2876f, 1.0419f,
    0.8130f, 0.6162f, 0.4652f, 0.3533f, 0.2720f, 0.2123f, 0.1582f, 0.1117f, 0.0782f, 0.0573f,
    0.0422f, 0.0298f, 0.0203f, 0.0134f, 0.0087f, 0.0057f, 0.0039f, 0.0027f, 0.0021f, 0.0018f,
    0.0017f, 0.0014f, 0.0011f, 0.0010f, 0.0008f, 0.0006f, 0.0003f, 0.0002f, 0.0002f, 0.0002f,
    0.0002f, 0.0001f, 0.0001f, 0.0001f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f
};
// CIE D65 standard illuminant relative SPD (380..780 nm, 5 nm)
constexpr float kD65[81] = {
     49.98f,  52.31f,  54.65f,  68.70f,  82.75f,  87.12f,  91.49f,  92.46f,  93.43f,  90.06f,
     86.68f,  95.77f, 104.86f, 110.94f, 117.01f, 117.41f, 117.81f, 116.34f, 114.86f, 115.39f,
    115.92f, 112.37f, 108.81f, 109.08f, 109.35f, 108.58f, 107.80f, 106.30f, 104.79f, 106.24f,
    107.69f, 106.05f, 104.41f, 104.23f, 104.05f, 102.02f, 100.00f,  98.17f,  96.33f,  96.06f,
     95.79f,  92.24f,  88.69f,  89.35f,  90.01f,  89.80f,  89.60f,  88.65f,  87.70f,  85.49f,
     83.29f,  83.50f,  83.70f,  81.86f,  80.03f,  80.12f,  80.21f,  81.25f,  82.28f,  80.28f,
     78.28f,  74.00f,  69.72f,  70.67f,  71.61f,  72.98f,  74.35f,  67.98f,  61.60f,  65.74f,
     69.89f,  72.49f,  75.09f,  69.34f,  63.59f,  55.01f,  46.42f,  56.61f,  66.81f,  65.10f,
     63.38f
};

struct SpectralWeights {
    double r[81];
    double g[81];
    double b[81];
};

const SpectralWeights& getRec709Weights() {
    static SpectralWeights w = []() {
        SpectralWeights sw{};
        double sumY = 0.0;
        for (int i = 0; i < 81; ++i) sumY += double(kD65[i]) * double(kCieY[i]);
        double norm = 1.0 / sumY;

        double totR = 0.0, totG = 0.0, totB = 0.0;
        for (int i = 0; i < 81; ++i) {
            double X = double(kD65[i]) * double(kCieX[i]) * norm;
            double Y = double(kD65[i]) * double(kCieY[i]) * norm;
            double Z = double(kD65[i]) * double(kCieZ[i]) * norm;
            sw.r[i] =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
            sw.g[i] = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
            sw.b[i] =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
            totR += sw.r[i];
            totG += sw.g[i];
            totB += sw.b[i];
        }
        // Calibrate slight discretized integral discrepancy so flat f(lam)=1 maps strictly to (1,1,1)
        for (int i = 0; i < 81; ++i) {
            sw.r[i] /= totR;
            sw.g[i] /= totG;
            sw.b[i] /= totB;
        }
        return sw;
    }();
    return w;
}

inline void solveRgbCoeffs(double targetR, double targetG, double targetB, float cOut[3]) {
    const auto& w = getRec709Weights();
    // Clamp ultra-narrow extreme edges cleanly into representable smooth reflectance envelope
    double tR = std::clamp(targetR, 1e-4, 0.992);
    double tG = std::clamp(targetG, 1e-4, 0.992);
    double tB = std::clamp(targetB, 1e-4, 0.992);

    auto evalErr = [&](const double c[3], double res[3], double J[3][3], bool needJ) -> double {
        res[0] = -tR; res[1] = -tG; res[2] = -tB;
        if (needJ) std::memset(J, 0, sizeof(double) * 9);
        for (int i = 0; i < 81; ++i) {
            double t = double(i) / 80.0;
            double x = c[0] * t * t + c[1] * t + c[2];
            double invS = 1.0 / std::sqrt(1.0 + x * x);
            double S = 0.5 + 0.5 * x * invS;
            res[0] += w.r[i] * S;
            res[1] += w.g[i] * S;
            res[2] += w.b[i] * S;
            if (needJ) {
                double dSdx = 0.5 * invS * invS * invS;
                double b0 = dSdx * t * t;
                double b1 = dSdx * t;
                double b2 = dSdx;
                J[0][0] += w.r[i] * b0; J[0][1] += w.r[i] * b1; J[0][2] += w.r[i] * b2;
                J[1][0] += w.g[i] * b0; J[1][1] += w.g[i] * b1; J[1][2] += w.g[i] * b2;
                J[2][0] += w.b[i] * b0; J[2][1] += w.b[i] * b1; J[2][2] += w.b[i] * b2;
            }
        }
        return res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
    };

    double c[3] = {0.0, 0.0, 0.0};
    double lambda = 1e-4;
    for (int iter = 0; iter < 28; ++iter) {
        double res[3]{}, J[3][3]{};
        double err2 = evalErr(c, res, J, true);
        if (err2 < 1e-11) break;

        double A[3][4]{};
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += J[k][r] * J[k][col];
                A[r][col] = s + (r == col ? lambda : 0.0);
            }
            double rhs = 0.0;
            for (int k = 0; k < 3; ++k) rhs -= J[k][r] * res[k];
            A[r][3] = rhs;
        }
        for (int p = 0; p < 3; ++p) {
            int piv = p;
            for (int r = p + 1; r < 3; ++r) if (std::abs(A[r][p]) > std::abs(A[piv][p])) piv = r;
            if (piv != p) for (int col = p; col < 4; ++col) std::swap(A[p][col], A[piv][col]);
            double diag = A[p][p];
            if (std::abs(diag) < 1e-14) continue;
            for (int r = p + 1; r < 3; ++r) {
                double f = A[r][p] / diag;
                for (int col = p; col < 4; ++col) A[r][col] -= f * A[p][col];
            }
        }
        double dc[3]{};
        for (int r = 2; r >= 0; --r) {
            double s = A[r][3];
            for (int col = r + 1; col < 3; ++col) s -= A[r][col] * dc[col];
            dc[r] = (std::abs(A[r][r]) > 1e-14) ? (s / A[r][r]) : 0.0;
        }
        double cNew[3] = {
            std::clamp(c[0] + dc[0], -120.0, 120.0),
            std::clamp(c[1] + dc[1], -120.0, 120.0),
            std::clamp(c[2] + dc[2], -60.0, 60.0),
        };
        double dummyJ[3][3];
        double errNew = evalErr(cNew, res, dummyJ, false);
        if (errNew < err2) {
            c[0] = cNew[0]; c[1] = cNew[1]; c[2] = cNew[2];
            lambda = std::max(1e-7, lambda * 0.5);
        } else {
            lambda = std::min(1e2, lambda * 4.0);
        }
    }
    cOut[0] = float(c[0]);
    cOut[1] = float(c[1]);
    cOut[2] = float(c[2]);
}

} // namespace

float RnlSpectralLut::evalSigmoidSpectrum(float c0, float c1, float c2, float lambdaNm) {
    float t = std::clamp((lambdaNm - 380.0f) / 400.0f, 0.0f, 1.0f);
    float x = c0 * t * t + c1 * t + c2;
    return 0.5f + 0.5f * x / std::sqrt(1.0f + x * x);
}

SpectralLutData RnlSpectralLut::buildCpuTable() {
    SpectralLutData out;
    const uint32_t D = SpectralLutData::kDim;
    out.coeffsRgba.resize(size_t(D) * D * D * 4u, 0.0f);

    unsigned numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    for (unsigned tid = 0; tid < numThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (uint32_t iz = tid; iz < D; iz += numThreads) {
                double bz = std::pow(double(iz) / double(D - 1u), 2.2);
                for (uint32_t iy = 0; iy < D; ++iy) {
                    double gy = std::pow(double(iy) / double(D - 1u), 2.2);
                    for (uint32_t ix = 0; ix < D; ++ix) {
                        double rx = std::pow(double(ix) / double(D - 1u), 2.2);
                        float cOut[3]{};
                        solveRgbCoeffs(rx, gy, bz, cOut);
                        size_t idx = ((size_t(iz) * D + iy) * D + ix) * 4u;
                        out.coeffsRgba[idx + 0] = cOut[0];
                        out.coeffsRgba[idx + 1] = cOut[1];
                        out.coeffsRgba[idx + 2] = cOut[2];
                        out.coeffsRgba[idx + 3] = 0.0f;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    return out;
}

std::array<float, 3> RnlSpectralLut::testRoundTripRec709(const SpectralLutData& lut, const float rgb[3]) {
    float maxC = std::max({rgb[0], rgb[1], rgb[2], 0.0f});
    float scale = (maxC > 0.85f) ? (maxC / 0.85f) : 1.0f;
    float ur = std::pow(std::clamp(rgb[0] / scale, 0.0f, 1.0f), 1.0f / 2.2f);
    float ug = std::pow(std::clamp(rgb[1] / scale, 0.0f, 1.0f), 1.0f / 2.2f);
    float ub = std::pow(std::clamp(rgb[2] / scale, 0.0f, 1.0f), 1.0f / 2.2f);

    auto samp = [&](float x, float y, float z, int ch) {
        const float M = float(SpectralLutData::kDim - 1u);
        float fx = std::clamp(x * M, 0.0f, M);
        float fy = std::clamp(y * M, 0.0f, M);
        float fz = std::clamp(z * M, 0.0f, M);
        uint32_t x0 = uint32_t(fx), x1 = std::min(SpectralLutData::kDim - 1u, x0 + 1u);
        uint32_t y0 = uint32_t(fy), y1 = std::min(SpectralLutData::kDim - 1u, y0 + 1u);
        uint32_t z0 = uint32_t(fz), z1 = std::min(SpectralLutData::kDim - 1u, z0 + 1u);
        float tx = fx - float(x0), ty = fy - float(y0), tz = fz - float(z0);
        auto get = [&](uint32_t xi, uint32_t yi, uint32_t zi) {
            return lut.coeffsRgba[((size_t(zi) * SpectralLutData::kDim + yi) * SpectralLutData::kDim + xi) * 4u + ch];
        };
        float c00 = get(x0, y0, z0) * (1 - tx) + get(x1, y0, z0) * tx;
        float c10 = get(x0, y1, z0) * (1 - tx) + get(x1, y1, z0) * tx;
        float c01 = get(x0, y0, z1) * (1 - tx) + get(x1, y0, z1) * tx;
        float c11 = get(x0, y1, z1) * (1 - tx) + get(x1, y1, z1) * tx;
        float c0 = c00 * (1 - ty) + c10 * ty;
        float c1 = c01 * (1 - ty) + c11 * ty;
        return c0 * (1 - tz) + c1 * tz;
    };

    float c0 = samp(ur, ug, ub, 0);
    float c1 = samp(ur, ug, ub, 1);
    float c2 = samp(ur, ug, ub, 2);

    const auto& w = getRec709Weights();
    double r = 0.0, g = 0.0, b = 0.0;
    for (int i = 0; i < 81; ++i) {
        double f = evalSigmoidSpectrum(c0, c1, c2, 380.0f + 5.0f * float(i)) * double(scale);
        r += w.r[i] * f;
        g += w.g[i] * f;
        b += w.b[i] * f;
    }
    return {float(r), float(g), float(b)};
}

bool RnlSpectralLut::upload(const VkContext& ctx, const std::string& cachePath, std::string* err) {
    destroy(ctx);
    SpectralLutData lut;
    constexpr uint32_t kCacheMagic = 0x4A483033u; // bumped after CIE 1931 445/455 nm fix
    const size_t expectedFloats = size_t(SpectralLutData::kDim) * SpectralLutData::kDim * SpectralLutData::kDim * 4u;
    const size_t expectedBytes = expectedFloats * sizeof(float);
    bool loaded = false;
    if (!cachePath.empty()) {
        std::ifstream ifs(cachePath, std::ios::binary | std::ios::ate);
        if (ifs && size_t(ifs.tellg()) == sizeof(uint32_t) + expectedBytes) {
            ifs.seekg(0);
            uint32_t magic = 0;
            ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
            if (ifs && magic == kCacheMagic) {
                lut.coeffsRgba.resize(expectedFloats);
                ifs.read(reinterpret_cast<char*>(lut.coeffsRgba.data()), expectedBytes);
                loaded = static_cast<bool>(ifs);
            }
        }
    }
    if (!loaded) {
        lut = buildCpuTable();
        if (!cachePath.empty()) {
            std::ofstream ofs(cachePath, std::ios::binary);
            if (ofs) {
                ofs.write(reinterpret_cast<const char*>(&kCacheMagic), sizeof(kCacheMagic));
                ofs.write(reinterpret_cast<const char*>(lut.coeffsRgba.data()), expectedBytes);
            }
        }
    }

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    ici.extent = {SpectralLutData::kDim, SpectralLutData::kDim, SpectralLutData::kDim};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(ctx.allocator, &ici, &aci, &image, &allocation, nullptr) != VK_SUCCESS) {
        if (err) *err = "vmaCreateImage(SpectralLut 3D) failed";
        return false;
    }

    AllocatedBuffer staging = ctx.createBuffer(
        expectedBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (!staging.buffer || !staging.allocInfo.pMappedData) {
        ctx.destroyBuffer(staging);
        destroy(ctx);
        if (err) *err = "createBuffer(SpectralLut staging) failed";
        return false;
    }
    std::memcpy(staging.allocInfo.pMappedData, lut.coeffsRgba.data(), expectedBytes);
    vmaFlushAllocation(ctx.allocator, staging.allocation, 0, expectedBytes);

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkContext::cmdTransitionGeneral(cmd, image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {SpectralLutData::kDim, SpectralLutData::kDim, SpectralLutData::kDim};
        vkCmdCopyBufferToImage(cmd, staging.buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &reg);

        VkContext::cmdTransitionGeneral(cmd, image, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    ctx.destroyBuffer(staging);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &ivci, nullptr, &view) != VK_SUCCESS) {
        destroy(ctx);
        if (err) *err = "vkCreateImageView(SpectralLut 3D) failed";
        return false;
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(ctx.device, &sci, nullptr, &sampler) != VK_SUCCESS) {
        destroy(ctx);
        if (err) *err = "vkCreateSampler(SpectralLut 3D) failed";
        return false;
    }
    return true;
}

void RnlSpectralLut::destroy(const VkContext& ctx) {
    if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    if (view) vkDestroyImageView(ctx.device, view, nullptr);
    if (image) vmaDestroyImage(ctx.allocator, image, allocation);
    *this = {};
}

} // namespace rnl
