#include "../common/rad_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<RnlFrameParams> gParams;
[[vk::binding(1, 0)]] Texture2D<float4> gSrcImg;
[[vk::binding(2, 0)]] RWTexture2D<float4> gDstImg;
[[vk::binding(3, 0)]] Texture2D<float4> gAuxImg; // Optional secondary image (orig HDR for accumulate/finish)

struct PostPush
{
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
    uint op;     // 0=downsample 2x2, 1=blur1xy 5-tap, 2=blur1x, 3=blur1y, 4=upsample 2x2, 5=accum(w*src + aux), 6=finish(vignette+shoulder+gamma/scRGB)
    float param0;
    float param1;
    uint pad;
};
[[vk::push_constant]] ConstantBuffer<PostPush> pc;

float3 sanitizeColor(float3 c)
{
    return select(isfinite(c), max(c, float3(0.0f, 0.0f, 0.0f)), float3(0.0f, 0.0f, 0.0f));
}

float3 loadClamped(Texture2D<float4> tex, int x, int y, int w, int h)
{
    return sanitizeColor(tex.Load(int3(clamp(x, 0, w - 1), clamp(y, 0, h - 1), 0)).rgb);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csPost(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.dstW || y >= pc.dstH) return;

    int sw = int(pc.srcW);
    int sh = int(pc.srcH);
    int ix = int(x);
    int iy = int(y);

    if (pc.op == 0u)
    {
        // pflare downsample(): 2x2 box average
        float3 c = 0.25f * (
            loadClamped(gSrcImg, ix * 2, iy * 2, sw, sh) +
            loadClamped(gSrcImg, ix * 2 + 1, iy * 2, sw, sh) +
            loadClamped(gSrcImg, ix * 2, iy * 2 + 1, sw, sh) +
            loadClamped(gSrcImg, ix * 2 + 1, iy * 2 + 1, sw, sh));
        gDstImg[uint2(x, y)] = float4(c, 1.0f);
    }
    else if (pc.op == 1u)
    {
        // pflare ELF blur1xy: 0.2 * (c + l + r + u + d)
        float3 c = 0.2f * (
            loadClamped(gSrcImg, ix, iy, sw, sh) +
            loadClamped(gSrcImg, ix - 1, iy, sw, sh) +
            loadClamped(gSrcImg, ix + 1, iy, sw, sh) +
            loadClamped(gSrcImg, ix, iy - 1, sw, sh) +
            loadClamped(gSrcImg, ix, iy + 1, sw, sh));
        gDstImg[uint2(x, y)] = float4(c, 1.0f);
    }
    else if (pc.op == 2u)
    {
        // pflare blur1x: [1, 2, 1] / 4
        float3 c = 0.25f * (
            loadClamped(gSrcImg, ix - 1, iy, sw, sh) +
            2.0f * loadClamped(gSrcImg, ix, iy, sw, sh) +
            loadClamped(gSrcImg, ix + 1, iy, sw, sh));
        gDstImg[uint2(x, y)] = float4(c, 1.0f);
    }
    else if (pc.op == 3u)
    {
        // pflare blur1y: [1, 2, 1] / 4
        float3 c = 0.25f * (
            loadClamped(gSrcImg, ix, iy - 1, sw, sh) +
            2.0f * loadClamped(gSrcImg, ix, iy, sw, sh) +
            loadClamped(gSrcImg, ix, iy + 1, sw, sh));
        gDstImg[uint2(x, y)] = float4(c, 1.0f);
    }
    else if (pc.op == 4u)
    {
        if (gParams.mode != 0u)
        {
            // Fast Showcase bilinear upsample using exact src/dst ratio to prevent non-mod-4 drift
            float2 scale = float2(float(sw) / float(max(1u, pc.dstW)), float(sh) / float(max(1u, pc.dstH)));
            float2 fSrc = (float2(x, y) + 0.5f) * scale - 0.5f;
            int x0 = int(floor(fSrc.x));
            int y0 = int(floor(fSrc.y));
            float tx = fSrc.x - float(x0);
            float ty = fSrc.y - float(y0);
            float3 c00 = loadClamped(gSrcImg, x0, y0, sw, sh);
            float3 c10 = loadClamped(gSrcImg, x0 + 1, y0, sw, sh);
            float3 c01 = loadClamped(gSrcImg, x0, y0 + 1, sw, sh);
            float3 c11 = loadClamped(gSrcImg, x0 + 1, y0 + 1, sw, sh);
            gDstImg[uint2(x, y)] = float4(lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty), 1.0f);
        }
        else
        {
            // pflare upsample(): pixel repeat -> followed by blur1x + blur1y
            float3 c = loadClamped(gSrcImg, ix / 2, iy / 2, sw, sh);
            gDstImg[uint2(x, y)] = float4(c, 1.0f);
        }
    }
    else if (pc.op == 5u)
    {
        // Accumulate: dst = param1 * aux + param0 * src
        float3 auxVal = (pc.param1 != 0.0f) ? sanitizeColor(gAuxImg.Load(int3(ix, iy, 0)).rgb) : float3(0, 0, 0);
        float3 c = pc.param1 * auxVal + pc.param0 * sanitizeColor(gSrcImg.Load(int3(ix, iy, 0)).rgb);
        gDstImg[uint2(x, y)] = float4(c, 1.0f);
    }
    else if (pc.op == 6u)
    {
        // Final tone + vignette + shoulder(0.75) + exposure + optional gamma 2.2 encoding
        float3 orig = sanitizeColor(gAuxImg.Load(int3(ix, iy, 0)).rgb);
        bool useFlare = (pc.param0 > 0.5f);
        float wipe = gParams.boxEnvMax.w;
        float pxFrac = (float(x) + 0.5f) / float(max(1u, pc.dstW));
        bool splitActive = (gParams.mode != 0u && wipe > 0.002f && wipe < 0.998f);
        bool applyFlareHere = useFlare && (!splitActive || pxFrac >= wipe);

        float3 c = orig * gParams.exposureScale;

        if (applyFlareHere)
        {
            float3 blurred = sanitizeColor(gSrcImg.Load(int3(ix, iy, 0)).rgb);
            c = (blurred + (1.0f - gParams.pflareHaFrac) * orig) * gParams.exposureScale;

            // Normalized vignette scaling by half-diagonal R_diag (matching R_diag=400 at 640x480 -> r0=0.375*R_diag, r1=1.0*R_diag)
            float cx = float(pc.dstW) * 0.5f;
            float cy = float(pc.dstH) * 0.5f;
            float rDiag = sqrt(cx * cx + cy * cy);
            float r0 = (gParams.pflareVigR0 / 400.0f) * rDiag;
            float r1 = (gParams.pflareVigR1 / 400.0f) * rDiag;
            if (r1 > r0 + 1e-4f)
            {
                float dx = (float(x) + 0.5f) - cx;
                float dy = (float(y) + 0.5f) - cy;
                float radius = sqrt(dx * dx + dy * dy);
                if (radius > r0)
                {
                    if (radius < r1)
                    {
                        float t = 1.0f - (radius - r0) / (r1 - r0);
                        float a = clamp(t * 2.0f - 1.0f, -1.0f, 1.0f);
                        float reduce = (0.25f * kPi + 0.5f * asin(a) + 0.5f * a * sqrt(max(0.0f, 1.0f - a * a))) / (0.5f * kPi);
                        c *= reduce;
                    }
                    else
                    {
                        c = float3(0, 0, 0);
                    }
                }
            }
        }

        // Exact Radiance pflare shoulder(s = 0.75) for SDR Reference Parity; preserved extended HDR range when preserveHdrExtended/scRGB active (showcaseFlags bit 3)
        bool hdrExtended = ((gParams.showcaseFlags & 8u) != 0u);
        if (useFlare && !hdrExtended && gParams.pflareShoulder > 0.0f && gParams.pflareShoulder < 1.0f)
        {
            float s = gParams.pflareShoulder;
            float k = 2.0f * (1.0f - s) / kPi;
            float invK = kPi / (2.0f * (1.0f - s));
            c = select(c > s, s + k * atan(invK * (c - s)), c);
        }

        // Apply optional display gamma (2.2 in Reference sRGB PNG dump / SDR swapchain, 1.0 for linear scRGB)
        if (gParams.pflareGamma > 1.01f)
        {
            float invG = 1.0f / gParams.pflareGamma;
            c = pow(clamp(c, float3(0, 0, 0), float3(1, 1, 1)), float3(invG, invG, invG));
        }

        // Optional live split-wipe divider (left = raw un-flared, right = flared + vignetted)
        if (splitActive && abs(pxFrac - wipe) < (1.5f / float(max(1u, pc.dstW))))
        {
            c = float3(0.15f, 0.95f, 1.0f);
        }

        gDstImg[uint2(x, y)] = float4(sanitizeColor(c), 1.0f);
    }
}
