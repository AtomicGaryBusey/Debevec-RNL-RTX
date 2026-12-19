#include "scene/rnl_rgbe_tiff.h"

#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rnl {

namespace {

inline void rgbeToRgb(const uint8_t rgbe[4], float outRgb[3]) {
    if (rgbe[3] == 0) {
        outRgb[0] = outRgb[1] = outRgb[2] = 0.0f;
        return;
    }
    const float f = std::ldexp(1.0f, static_cast<int>(rgbe[3]) - (128 + 8));
    outRgb[0] = (static_cast<float>(rgbe[0]) + 0.5f) * f;
    outRgb[1] = (static_cast<float>(rgbe[1]) + 0.5f) * f;
    outRgb[2] = (static_cast<float>(rgbe[2]) + 0.5f) * f;
}

inline void rgbToRgbe(const float rgb[3], uint8_t outRgbe[4]) {
    auto sanitize = [](float x) -> float {
        if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
        return std::min(x, 1e30f);
    };
    float r = sanitize(rgb[0]);
    float g = sanitize(rgb[1]);
    float b = sanitize(rgb[2]);
    float v = std::max({r, g, b});
    if (v < 1e-32f) {
        outRgbe[0] = outRgbe[1] = outRgbe[2] = outRgbe[3] = 0;
        return;
    }
    int e = 0;
    float m = std::frexp(v, &e) * 256.0f / v;
    outRgbe[0] = static_cast<uint8_t>(std::clamp(r * m, 0.0f, 255.0f));
    outRgbe[1] = static_cast<uint8_t>(std::clamp(g * m, 0.0f, 255.0f));
    outRgbe[2] = static_cast<uint8_t>(std::clamp(b * m, 0.0f, 255.0f));
    outRgbe[3] = static_cast<uint8_t>(std::clamp(e + 128, 0, 255));
}

bool readHeaderLine(FILE* fp, std::string& outLine) {
    outLine.clear();
    int ch = EOF;
    while ((ch = std::fgetc(fp)) != EOF) {
        if (ch == '\n') return true;
        if (ch != '\r') outLine.push_back(static_cast<char>(ch));
        if (outLine.size() > 65536u) return false;
    }
    return !outLine.empty();
}

bool readScanlineRle(FILE* fp, int width, uint8_t* scanline) {
    if (width <= 0) return false;
    if (width < 8 || width > 0x7fff) {
        return std::fread(scanline, 4, static_cast<size_t>(width), fp) == static_cast<size_t>(width);
    }
    uint8_t hdr[4];
    if (std::fread(hdr, 1, 4, fp) != 4) return false;
    if (hdr[0] != 2 || hdr[1] != 2 || (hdr[2] & 0x80) != 0) {
        // Uncompressed / old RLE fallback: first pixel already in hdr
        std::memcpy(scanline, hdr, 4);
        int x = 1;
        uint32_t rshift = 0;
        while (x < width) {
            uint8_t px[4];
            if (std::fread(px, 1, 4, fp) != 4) return false;
            if (px[0] == 1 && px[1] == 1 && px[2] == 1) {
                if (rshift >= 24u || x <= 0) return false;
                uint64_t run = static_cast<uint64_t>(px[3]) << rshift;
                if (run == 0 || run > static_cast<uint64_t>(width - x)) return false;
                for (uint64_t i = 0; i < run; ++i) {
                    std::memcpy(&scanline[(size_t(x) + i) * 4], &scanline[(size_t(x) - 1u) * 4], 4);
                }
                x += static_cast<int>(run);
                rshift += 8u;
            } else {
                std::memcpy(&scanline[size_t(x) * 4], px, 4);
                x++;
                rshift = 0;
            }
        }
        return true;
    }

    int lineLen = (static_cast<int>(hdr[2]) << 8) | static_cast<int>(hdr[3]);
    if (lineLen != width) return false;

    for (int ch = 0; ch < 4; ++ch) {
        int x = 0;
        while (x < width) {
            int code = std::fgetc(fp);
            if (code == EOF) return false;
            if (code > 128) {
                int count = code - 128;
                if (x + count > width) return false;
                int val = std::fgetc(fp);
                if (val == EOF) return false;
                for (int i = 0; i < count; ++i) {
                    scanline[(x + i) * 4 + ch] = static_cast<uint8_t>(val);
                }
                x += count;
            } else {
                int count = code;
                if (count == 0 || x + count > width) return false;
                for (int i = 0; i < count; ++i) {
                    int val = std::fgetc(fp);
                    if (val == EOF) return false;
                    scanline[(x + i) * 4 + ch] = static_cast<uint8_t>(val);
                }
                x += count;
            }
        }
    }
    return true;
}

} // namespace

bool loadRadianceHdr(const std::string& path, HdrImage& out, std::string* err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "Cannot open HDR file: " + path;
        return false;
    }

    std::string line;
    if (!readHeaderLine(fp, line) || line.size() < 2 || line.compare(0, 2, "#?") != 0) {
        std::fclose(fp);
        if (err) *err = "Missing Radiance #? magic header: " + path;
        return false;
    }

    bool isXyze = false;
    double exposure = 1.0;
    // Parse header until blank line
    while (readHeaderLine(fp, line)) {
        if (line.empty()) break;
        if (line.compare(0, 7, "FORMAT=") == 0) {
            std::string fmt = line.substr(7);
            if (fmt == "32-bit_rle_xyze") {
                isXyze = true;
            } else if (fmt != "32-bit_rle_rgbe") {
                std::fclose(fp);
                if (err) *err = "Unsupported Radiance HDR FORMAT=" + fmt + " in " + path;
                return false;
            }
        } else if (line.compare(0, 9, "EXPOSURE=") == 0) {
            char* endp = nullptr;
            double ex = std::strtod(line.c_str() + 9, &endp);
            if (endp != line.c_str() + 9 && std::isfinite(ex) && ex > 1e-12) {
                exposure *= ex;
            }
        }
    }

    if (!readHeaderLine(fp, line)) {
        std::fclose(fp);
        if (err) *err = "Missing resolution line in HDR: " + path;
        return false;
    }

    char yAxis = '-', xAxis = '+';
    int w = 0, h = 0;
    if (std::sscanf(line.c_str(), "%cY %d %cX %d", &yAxis, &h, &xAxis, &w) != 4 ||
        (yAxis != '-' && yAxis != '+') || (xAxis != '-' && xAxis != '+') ||
        w <= 0 || h <= 0 || w > 32768 || h > 32768) {
        std::fclose(fp);
        if (err) *err = std::string("Unsupported HDR orientation string: ") + line;
        return false;
    }

    out.width = w;
    out.height = h;
    out.rgba.resize(size_t(w) * size_t(h) * 4);
    out.rawRgbe.resize(size_t(w) * size_t(h) * 4);
    const float invExp = static_cast<float>(1.0 / exposure);

    std::vector<uint8_t> scanline(size_t(w) * 4);
    for (int row = 0; row < h; ++row) {
        if (!readScanlineRle(fp, w, scanline.data())) {
            std::fclose(fp);
            if (err) *err = "Failed decoding HDR scanline " + std::to_string(row) + " in " + path;
            return false;
        }
        int dstY = (yAxis == '-') ? row : (h - 1 - row);
        for (int col = 0; col < w; ++col) {
            int dstX = (xAxis == '+') ? col : (w - 1 - col);
            size_t dstIdx = (size_t(dstY) * size_t(w) + size_t(dstX)) * 4;
            const uint8_t* src = &scanline[size_t(col) * 4];
            std::memcpy(&out.rawRgbe[dstIdx], src, 4);
            float c[3];
            rgbeToRgb(src, c);
            c[0] *= invExp;
            c[1] *= invExp;
            c[2] *= invExp;
            if (isXyze) {
                // CIE XYZ -> linear Rec.709 RGB
                float r =  3.2404542f * c[0] - 1.5371385f * c[1] - 0.4985314f * c[2];
                float g = -0.9692660f * c[0] + 1.8760108f * c[1] + 0.0415560f * c[2];
                float b =  0.0556434f * c[0] - 0.2040259f * c[1] + 1.0572252f * c[2];
                c[0] = std::max(0.0f, r);
                c[1] = std::max(0.0f, g);
                c[2] = std::max(0.0f, b);
            }
            out.rgba[dstIdx + 0] = c[0];
            out.rgba[dstIdx + 1] = c[1];
            out.rgba[dstIdx + 2] = c[2];
            out.rgba[dstIdx + 3] = 1.0f;
        }
    }

    std::fclose(fp);
    return true;
}

bool saveRadianceHdr(const std::string& path, int width, int height, const float* rgbaOrRgb, int strideFloats, std::string* err) {
    if (width <= 0 || height <= 0 || !rgbaOrRgb || strideFloats < 3) {
        if (err) *err = "Invalid arguments to saveRadianceHdr";
        return false;
    }
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        if (err) *err = "Cannot create HDR file: " + path;
        return false;
    }
    std::fprintf(fp, "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n", height, width);

    std::vector<uint8_t> scanline(size_t(width) * 4);
    std::vector<uint8_t> chBuf(static_cast<size_t>(width));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float* px = rgbaOrRgb + (size_t(y) * size_t(width) + size_t(x)) * size_t(strideFloats);
            rgbToRgbe(px, &scanline[size_t(x) * 4]);
        }
        if (width < 8 || width > 0x7fff) {
            std::fwrite(scanline.data(), 4, static_cast<size_t>(width), fp);
            continue;
        }
        uint8_t hdr[4] = {2, 2, static_cast<uint8_t>((width >> 8) & 0xff), static_cast<uint8_t>(width & 0xff)};
        std::fwrite(hdr, 1, 4, fp);
        for (int ch = 0; ch < 4; ++ch) {
            for (int x = 0; x < width; ++x) chBuf[x] = scanline[size_t(x) * 4 + ch];
            int cur = 0;
            while (cur < width) {
                int begRun = cur;
                int runLen = 1;
                while (begRun + runLen < width && runLen < 127 && chBuf[begRun] == chBuf[begRun + runLen]) {
                    ++runLen;
                }
                if (runLen >= 4) {
                    std::fputc(128 + runLen, fp);
                    std::fputc(chBuf[begRun], fp);
                    cur += runLen;
                } else {
                    int litEnd = begRun + 1;
                    while (litEnd < width && (litEnd - begRun) < 128) {
                        int same = 1;
                        while (litEnd + same < width && same < 4 && chBuf[litEnd] == chBuf[litEnd + same]) {
                            ++same;
                        }
                        if (same >= 4) break;
                        ++litEnd;
                    }
                    int litCount = litEnd - begRun;
                    std::fputc(litCount, fp);
                    std::fwrite(&chBuf[begRun], 1, static_cast<size_t>(litCount), fp);
                    cur = litEnd;
                }
            }
        }
    }
    bool writeErr = (std::ferror(fp) != 0);
    if (std::fclose(fp) != 0 || writeErr) {
        if (err) *err = "I/O error writing HDR file: " + path;
        return false;
    }
    return true;
}

bool loadTiffRgba8(const std::string& path, LdrImage& out, std::string* err) {
    TIFFSetWarningHandler(nullptr);
    TIFFSetErrorHandler(nullptr);
    TIFF* tif = TIFFOpen(path.c_str(), "rb");
    if (!tif) {
        if (err) *err = "Cannot open TIFF file: " + path;
        return false;
    }
    uint32_t w = 0, h = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    if (w == 0 || h == 0) {
        TIFFClose(tif);
        if (err) *err = "Invalid TIFF dimensions in " + path;
        return false;
    }

    std::vector<uint32_t> raster(size_t(w) * size_t(h));
    if (!TIFFReadRGBAImageOriented(tif, w, h, raster.data(), ORIENTATION_TOPLEFT, 0)) {
        TIFFClose(tif);
        if (err) *err = "TIFFReadRGBAImageOriented failed for " + path;
        return false;
    }
    TIFFClose(tif);

    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.rgba8.resize(size_t(w) * size_t(h) * 4);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        uint32_t px = raster[i];
        out.rgba8[i * 4 + 0] = static_cast<uint8_t>(TIFFGetR(px));
        out.rgba8[i * 4 + 1] = static_cast<uint8_t>(TIFFGetG(px));
        out.rgba8[i * 4 + 2] = static_cast<uint8_t>(TIFFGetB(px));
        out.rgba8[i * 4 + 3] = static_cast<uint8_t>(TIFFGetA(px));
    }
    return true;
}

} // namespace rnl
