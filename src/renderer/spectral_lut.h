#pragma once

#include "platform/vk_context.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rnl {

// Jakob & Hanika (2019) "A Low-Dimensional Function for Spectral Uplifting"
// 64^3 sigmoid-polynomial coefficient LUT (c0, c1, c2) mapped over sRGB-warped
// [0, 1]^3 coordinates, paired with calibrated CIE 1931 2-degree CMFs + D65.
struct SpectralLutData {
    static constexpr uint32_t kDim = 64;
    static constexpr uint32_t kBins = 81; // 380..780 nm at 5 nm step
    std::vector<float> coeffsRgba;        // 64 * 64 * 64 * 4 floats (c0, c1, c2, 0)
};

class RnlSpectralLut {
public:
    // Builds CPU 64^3 table (warped by u = linear^(1/2.2)) and optionally verifies
    // Rec.709 -> spectrum -> Rec.709 round-trip error.
    static SpectralLutData buildCpuTable();

    // Evaluates sigmoid-polynomial reflectance f(lambdaNm; c0, c1, c2) in (0, 1).
    static float evalSigmoidSpectrum(float c0, float c1, float c2, float lambdaNm);

    // Samples CPU LUT for any non-negative linear Rec.709 triple and returns integrated Rec.709.
    static std::array<float, 3> testRoundTripRec709(const SpectralLutData& lut, const float rgb[3]);

    bool upload(const VkContext& ctx, const std::string& cachePath, std::string* err = nullptr);
    void destroy(const VkContext& ctx);

    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

} // namespace rnl
