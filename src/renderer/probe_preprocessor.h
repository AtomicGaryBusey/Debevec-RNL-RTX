#pragma once

#include "platform/vk_context.h"
#include "scene/math_types.h"
#include "scene/rnl_rgbe_tiff.h"
#include <cstdint>
#include <vector>

namespace rnl {

struct alignas(16) GpuAliasEntry {
    float prob;       // Split probability threshold in [0, 1]
    uint32_t alias;   // Fallback column index
    float pdf;        // Exact solid-angle PDF p(w) for choosing this texel
    float luminance;  // Raw Radiance luminance (0.2651R + 0.6701G + 0.0648B)
};

struct ProbeCpuAnalysis {
    int width = 0;
    int height = 0;
    double totalWeight = 0.0;
    double integralCheck = 0.0; // Should be 1.000000 (+/- 1e-6)
    std::vector<GpuAliasEntry> aliasTable;
    std::vector<float> showcaseInpaintedRgba;
};

/// Computes exact Jacobian J(theta) = 4*pi^2 * sinc(theta) for angmap.cal.
double angmapJacobian(double theta);

/// Inverse of angmap.cal: maps normalized probe UV (u, v) in [0,1]^2 (top-down row 0=top -> Wait: uses rad v_bot where +y is up!)
/// Input `uNorm` in [0,1] left->right, `vTopDown` in [0,1] top->bottom (`v_bot = 1 - vTopDown`).
bool probeUvToDir(double uNorm, double vTopDown, Vec3& outDir, double& outTheta);

/// Forward angmap.cal mapping unit direction -> top-down (u, v) in [0,1]^2.
void dirToProbeUvTopDown(const Vec3& dir, double& outU, double& outVTopDown);

/// Builds the 2D Walker-Vose Alias Table and radially inpainted Showcase copy on CPU.
ProbeCpuAnalysis analyzeAndPreprocessProbe(const HdrImage& rawProbe);

/// Holds GPU textures (Raw Reference probe, Showcase Inpainted+Mipmapped probe, Reference/Showcase marble, Credits, and Alias Buffer).
struct RnlGpuAssets {
    AllocatedImage probeRaw;         // 900x900 RGBA32F, 1 mip (Reference Mode exact)
    AllocatedImage probeShowcase;    // 900x900 RGBA32F, mipmapped, corner-dilated (Showcase Mode)
    AllocatedImage marbleTex;        // 640x480 RGBA32F, 1 mip (and Showcase mipmapped)
    AllocatedImage creditsTex;       // 640x480 R8G8B8A8_UNORM
    AllocatedBuffer probeAliasBuffer; // 900*900 GpuAliasEntry

    VkSampler linearClampSampler = VK_NULL_HANDLE;
    VkSampler linearMipClampSampler = VK_NULL_HANDLE;
    VkSampler nearestClampSampler = VK_NULL_HANDLE;

    double aliasIntegralCheck = 0.0;

    bool upload(
        const VkContext& ctx,
        const HdrImage& probe,
        const HdrImage& marble,
        const LdrImage& credits);
    void destroy(const VkContext& ctx);
};

} // namespace rnl
