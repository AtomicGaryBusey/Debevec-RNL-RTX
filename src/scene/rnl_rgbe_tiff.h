#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rnl {

/// Decoded RGBA32F image stored top-down (row 0 = top scanline in file).
struct HdrImage {
    int width = 0;
    int height = 0;
    std::vector<float> rgba; // 4 floats per pixel (R, G, B, 1.0)
    std::vector<uint8_t> rawRgbe; // Optional raw 4-byte RGBE pixels (top-down)

    bool valid() const { return width > 0 && height > 0 && rgba.size() == size_t(width) * size_t(height) * 4; }
};

/// Decoded 8-bit or 16-bit RGBA image stored top-down.
struct LdrImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba8; // 4 bytes per pixel
    bool valid() const { return width > 0 && height > 0 && rgba8.size() == size_t(width) * size_t(height) * 4; }
};

/// Loads a Radiance RGBE `.hdr`/`.pic` file (`FORMAT=32-bit_rle_rgbe` or `32-bit_rle_xyze`),
/// decoding scanlines top-down (`-Y H +X W`) with exact Radiance exponent `(v + 0.5) * ldexp(1, e - 136)`.
bool loadRadianceHdr(const std::string& path, HdrImage& out, std::string* err = nullptr);

/// Saves an RGBE `.hdr` image in standard `-Y H +X W` Radiance RLE format.
bool saveRadianceHdr(const std::string& path, int width, int height, const float* rgbaOrRgb, int strideFloats, std::string* err = nullptr);

/// Loads `credits.tif` or any RGBA/RGB TIFF via libtiff (`TIFFReadRGBAImageOriented`).
bool loadTiffRgba8(const std::string& path, LdrImage& out, std::string* err = nullptr);

} // namespace rnl
