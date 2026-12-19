#include "renderer/probe_preprocessor.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rnl {

double angmapJacobian(double theta) {
    // dOmega / (du dv) = 4 * pi^2 * sin(theta) / theta = 4 * pi^2 * sinc(theta)
    if (theta < 1e-6) {
        return 4.0 * kPi * kPi * (1.0 - theta * theta / 6.0);
    }
    return 4.0 * kPi * kPi * (std::sin(theta) / theta);
}

bool probeUvToDir(double uNorm, double vTopDown, Vec3& outDir, double& outTheta) {
    // In angmap.cal: sb_u = 0.5 + DDx*r, sb_v = 0.5 + DDy*r (where +Y is top -> top row has v_bot = 1 - vTopDown > 0.5).
    const double dx = uNorm - 0.5;
    const double dy = (1.0 - vTopDown) - 0.5;
    const double r = std::hypot(dx, dy);
    if (r > 0.5) {
        outTheta = kPi;
        outDir = {0.0, 0.0, -1.0};
        return false;
    }
    outTheta = 2.0 * kPi * r;
    const double dz = std::cos(outTheta);
    if (r < 1e-8) {
        outDir = {0.0, 0.0, 1.0};
        return true;
    }
    const double s = std::sin(outTheta) / r;
    outDir = normalize({dx * s, dy * s, dz});
    return true;
}

void dirToProbeUvTopDown(const Vec3& dir, double& outU, double& outVTopDown) {
    Vec3 d = normalize(dir);
    double s = std::hypot(d.x, d.y);
    if (s <= 1e-7) {
        outU = (d.z >= 0.0) ? 0.5 : 1.0;
        outVTopDown = 0.5;
        return;
    }
    double theta = std::atan2(s, std::clamp(d.z, -1.0, 1.0));
    double r = 0.15915494309189533577 * theta / s;
    double sb_u = 0.5 + d.x * r;
    double sb_v = 0.5 + d.y * r;
    outU = sb_u;
    outVTopDown = 1.0 - sb_v;
}

ProbeCpuAnalysis analyzeAndPreprocessProbe(const HdrImage& rawProbe) {
    ProbeCpuAnalysis res;
    res.width = rawProbe.width;
    res.height = rawProbe.height;
    const int w = rawProbe.width;
    const int h = rawProbe.height;
    const size_t N = size_t(w) * size_t(h);

    res.aliasTable.resize(N);
    res.showcaseInpaintedRgba = rawProbe.rgba;

    std::vector<double> weights(N, 0.0);
    std::vector<double> dOmegas(N, 0.0);
    double totalWeight = 0.0;

    for (int y = 0; y < h; ++y) {
        double vTop = (y + 0.5) / h;
        for (int x = 0; x < w; ++x) {
            double u = (x + 0.5) / w;
            size_t idx = size_t(y) * size_t(w) + size_t(x);
            const float* px = &rawProbe.rgba[idx * 4];
            float lum = 0.2651f * px[0] + 0.6701f * px[1] + 0.0648f * px[2];
            res.aliasTable[idx].luminance = lum;

            Vec3 dir;
            double theta = 0.0;
            if (probeUvToDir(u, vTop, dir, theta)) {
                double jac = angmapJacobian(theta);
                double dOmega = jac / static_cast<double>(N);
                // Maintain tiny floor inside valid disk so MIS PDF is everywhere strictly > 0
                double effLum = std::max(static_cast<double>(lum), 1e-4);
                double wt = effLum * dOmega;
                weights[idx] = wt;
                dOmegas[idx] = dOmega;
                totalWeight += wt;
            } else {
                // Outside unit circle (corner black zeros): zero probability
                weights[idx] = 0.0;
                dOmegas[idx] = 0.0;

                // Showcase Mode: radially project onto rim r = 0.495 to avoid black corner bleed
                double dx = u - 0.5;
                double dy = (1.0 - vTop) - 0.5;
                double r = std::hypot(dx, dy);
                double scale = 0.495 / std::max(r, 1e-6);
                double rimU = 0.5 + dx * scale;
                double rimVTop = 1.0 - (0.5 + dy * scale);
                double sx = std::clamp(rimU * w - 0.5, 0.0, double(w - 1));
                double sy = std::clamp(rimVTop * h - 0.5, 0.0, double(h - 1));
                int ix0 = static_cast<int>(sx), iy0 = static_cast<int>(sy);
                int ix1 = std::min(ix0 + 1, w - 1), iy1 = std::min(iy0 + 1, h - 1);
                float fx = static_cast<float>(sx - ix0), fy = static_cast<float>(sy - iy0);
                for (int c = 0; c < 3; ++c) {
                    float c00 = rawProbe.rgba[(size_t(iy0) * w + ix0) * 4 + c];
                    float c10 = rawProbe.rgba[(size_t(iy0) * w + ix1) * 4 + c];
                    float c01 = rawProbe.rgba[(size_t(iy1) * w + ix0) * 4 + c];
                    float c11 = rawProbe.rgba[(size_t(iy1) * w + ix1) * 4 + c];
                    float top = c00 * (1.0f - fx) + c10 * fx;
                    float bot = c01 * (1.0f - fx) + c11 * fx;
                    res.showcaseInpaintedRgba[idx * 4 + c] = top * (1.0f - fy) + bot * fy;
                }
                res.showcaseInpaintedRgba[idx * 4 + 3] = 1.0f;
            }
        }
    }

    res.totalWeight = totalWeight;

    // Walker-Vose Alias Method (O(N))
    std::vector<double> scaled(N, 0.0);
    std::vector<uint32_t> smallList;
    std::vector<uint32_t> largeList;
    smallList.reserve(N);
    largeList.reserve(N);

    double invTotal = (totalWeight > 0.0) ? (static_cast<double>(N) / totalWeight) : 0.0;
    double integralSum = 0.0;

    for (size_t i = 0; i < N; ++i) {
        double p = weights[i] * invTotal; // avg = 1.0
        scaled[i] = p;
        if (dOmegas[i] > 0.0 && totalWeight > 0.0) {
            double probTexel = weights[i] / totalWeight;
            double pdfSolid = probTexel / dOmegas[i];
            res.aliasTable[i].pdf = static_cast<float>(pdfSolid);
            integralSum += pdfSolid * dOmegas[i];
        } else {
            res.aliasTable[i].pdf = 0.0f;
        }
        if (p < 1.0) smallList.push_back(static_cast<uint32_t>(i));
        else largeList.push_back(static_cast<uint32_t>(i));
    }
    res.integralCheck = integralSum;

    while (!smallList.empty() && !largeList.empty()) {
        uint32_t s = smallList.back(); smallList.pop_back();
        uint32_t l = largeList.back(); largeList.pop_back();
        res.aliasTable[s].prob = static_cast<float>(scaled[s]);
        res.aliasTable[s].alias = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if (scaled[l] < 1.0) smallList.push_back(l);
        else largeList.push_back(l);
    }
    while (!largeList.empty()) {
        uint32_t l = largeList.back(); largeList.pop_back();
        res.aliasTable[l].prob = 1.0f;
        res.aliasTable[l].alias = l;
    }
    while (!smallList.empty()) {
        uint32_t s = smallList.back(); smallList.pop_back();
        res.aliasTable[s].prob = 1.0f;
        res.aliasTable[s].alias = s;
    }

    return res;
}

bool RnlGpuAssets::upload(
    const VkContext& ctx,
    const HdrImage& probe,
    const HdrImage& marble,
    const LdrImage& credits)
{
    destroy(ctx);
    if (probe.width <= 0 || probe.height <= 0 || marble.width <= 0 || marble.height <= 0 ||
        credits.width <= 0 || credits.height <= 0) {
        return false;
    }

    ProbeCpuAnalysis analysis = analyzeAndPreprocessProbe(probe);
    aliasIntegralCheck = analysis.integralCheck;

    probeRaw = ctx.createImage(
        static_cast<uint32_t>(probe.width),
        static_cast<uint32_t>(probe.height),
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        1);
    if (!probeRaw.image || !probeRaw.view) { destroy(ctx); return false; }
    ctx.uploadImageData(probeRaw, probe.rgba.data(), probe.rgba.size() * sizeof(float), false);

    uint32_t mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(probe.width, probe.height)))) + 1;
    probeShowcase = ctx.createImage(
        static_cast<uint32_t>(probe.width),
        static_cast<uint32_t>(probe.height),
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        mipLevels);
    if (!probeShowcase.image || !probeShowcase.view) { destroy(ctx); return false; }
    ctx.uploadImageData(probeShowcase, analysis.showcaseInpaintedRgba.data(),
        analysis.showcaseInpaintedRgba.size() * sizeof(float), true);

    uint32_t marbleMips = static_cast<uint32_t>(std::floor(std::log2(std::max(marble.width, marble.height)))) + 1;
    marbleTex = ctx.createImage(
        static_cast<uint32_t>(marble.width),
        static_cast<uint32_t>(marble.height),
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        marbleMips);
    if (!marbleTex.image || !marbleTex.view) { destroy(ctx); return false; }
    ctx.uploadImageData(marbleTex, marble.rgba.data(), marble.rgba.size() * sizeof(float), true);

    creditsTex = ctx.createImage(
        static_cast<uint32_t>(credits.width),
        static_cast<uint32_t>(credits.height),
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        1);
    if (!creditsTex.image || !creditsTex.view) { destroy(ctx); return false; }
    ctx.uploadImageData(creditsTex, credits.rgba8.data(), credits.rgba8.size(), false);

    VkDeviceSize aliasBytes = analysis.aliasTable.size() * sizeof(GpuAliasEntry);
    probeAliasBuffer = ctx.createBuffer(
        aliasBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    if (!probeAliasBuffer.buffer) { destroy(ctx); return false; }
    ctx.uploadBufferData(probeAliasBuffer, analysis.aliasTable.data(), aliasBytes);

    auto makeSampler = [&](VkFilter filter, VkSamplerMipmapMode mipMode, float maxLod) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = filter;
        sci.minFilter = filter;
        sci.mipmapMode = mipMode;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = maxLod;
        sci.maxAnisotropy = (maxLod > 0.0f) ? 8.0f : 1.0f;
        sci.anisotropyEnable = (maxLod > 0.0f) ? VK_TRUE : VK_FALSE;
        VkSampler s = VK_NULL_HANDLE;
        if (vkCreateSampler(ctx.device, &sci, nullptr, &s) != VK_SUCCESS) return VkSampler(VK_NULL_HANDLE);
        return s;
    };

    linearClampSampler = makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f);
    linearMipClampSampler = makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, 16.0f);
    nearestClampSampler = makeSampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f);

    if (!linearClampSampler || !linearMipClampSampler || !nearestClampSampler) {
        destroy(ctx);
        return false;
    }
    return true;
}

void RnlGpuAssets::destroy(const VkContext& ctx) {
    if (linearClampSampler) { vkDestroySampler(ctx.device, linearClampSampler, nullptr); linearClampSampler = VK_NULL_HANDLE; }
    if (linearMipClampSampler) { vkDestroySampler(ctx.device, linearMipClampSampler, nullptr); linearMipClampSampler = VK_NULL_HANDLE; }
    if (nearestClampSampler) { vkDestroySampler(ctx.device, nearestClampSampler, nullptr); nearestClampSampler = VK_NULL_HANDLE; }
    ctx.destroyImage(probeRaw);
    ctx.destroyImage(probeShowcase);
    ctx.destroyImage(marbleTex);
    ctx.destroyImage(creditsTex);
    ctx.destroyBuffer(probeAliasBuffer);
}

} // namespace rnl
