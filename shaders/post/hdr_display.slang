#include "../common/rad_common.slang"

[[vk::binding(0, 0)]] SamplerState gLinearSamp;
[[vk::binding(1, 0)]] Texture2D<float4> gSrcHdr;
[[vk::binding(2, 0)]] Texture2D<float4> gHudless;
[[vk::binding(3, 0)]] Texture2D<float4> gUiOverlay;

struct HdrDisplayPush
{
    float4 dstRect;     // x0, y0, invW, invH in normalized swapchain UV [0, 1]
    uint outMode;       // 0 = SDR sRGB, 1 = HDR scRGB-16F, 2 = HDR10 PQ Rec.2020
    float paperWhiteNits;
    float maxNits;
    float contrast;
    float hdrSparkle;
    float hdrVibrance;
    float hdrShoulder;
    float sdrHighlightRoll;
};
[[vk::push_constant]] ConstantBuffer<HdrDisplayPush> pc;

struct VsOut
{
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vsMain(uint vid : SV_VertexID)
{
    float2 pos = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.uv = pos;
    o.pos = float4(pos * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

float3 bt709ToBt2020(float3 c)
{
    return float3(
        0.6274039f * c.r + 0.3292830f * c.g + 0.0433131f * c.b,
        0.0690973f * c.r + 0.9195404f * c.g + 0.0113623f * c.b,
        0.0163914f * c.r + 0.0880133f * c.g + 0.8955953f * c.b);
}

float3 linearNitsToPq(float3 nits)
{
    float3 L = clamp(nits / 10000.0f, float3(0.0f, 0.0f, 0.0f), float3(1.0f, 1.0f, 1.0f));
    const float m1 = 0.1593017578125f;
    const float m2 = 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 Lm1 = pow(L, float3(m1, m1, m1));
    return pow((c1 + c2 * Lm1) / (1.0f + c3 * Lm1), float3(m2, m2, m2));
}

float3 applyHdrPop(float3 c)
{
    // 1. Filmic shadow toe / midtone contrast anchor
    float luma = max(1e-6f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
    if (pc.contrast > 1.001f)
    {
        float toePower = (pc.contrast - 1.0f) * 0.55f;
        float shadowFactor = pow(min(luma / 0.25f, 1.0f), toePower);
        float toeBlend = smoothstep(0.01f, 0.30f, luma);
        c *= lerp(shadowFactor, 1.0f, toeBlend);
    }

    // 2. Wide-gamut luma-preserving vibrance expansion (extends into P3 / Rec.2020 in scRGB/HDR10)
    float lumaV = max(1e-6f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
    if (abs(pc.hdrVibrance - 1.0f) > 0.001f)
    {
        float mx = max(c.r, max(c.g, c.b));
        float mn = min(c.r, min(c.g, c.b));
        float sat = (mx - mn) / max(mx, 1e-5f);
        float vibScale = 1.0f + (pc.hdrVibrance - 1.0f) * (1.0f - 0.35f * sat);
        c = lerp(float3(lumaV, lumaV, lumaV), c, vibScale);
        if (pc.outMode == 2u)
        {
            // Keep Rec.2020 channels non-negative after BT.709->BT.2020 conversion
            c = max(c, float3(-0.15f, -0.15f, -0.15f));
        }
        else
        {
            c = max(c, float3(-0.25f, -0.25f, -0.25f));
        }
    }

    // 3. HDR specular sparkle expansion above diffuse paper-white (sun glints, caustics, mirror highlights)
    float lumaH = max(1e-6f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
    if (pc.hdrSparkle > 1.001f)
    {
        float hlT = smoothstep(0.60f, 3.0f, lumaH);
        float hlGain = lerp(1.0f, pow(max(lumaH, 1.0f), (pc.hdrSparkle - 1.0f) * 0.45f), hlT);
        c *= hlGain;
    }

    // 4. Physical nits mapping + hue-preserving peak shoulder knee from 0.65*maxNits -> maxNits
    float3 nits = c * pc.paperWhiteNits;
    float peak = max(nits.r, max(nits.g, nits.b));
    float knee = pc.maxNits * 0.65f;
    if (peak > knee && pc.maxNits > knee + 1.0f)
    {
        float excess = peak - knee;
        float span = pc.maxNits - knee;
        float mappedPeak = knee + span * (excess / (excess + span));
        nits *= (mappedPeak / peak);
    }
    nits = min(nits, float3(pc.maxNits, pc.maxNits, pc.maxNits));
    return nits;
}

[shader("fragment")]
float4 fsMain(VsOut input) : SV_Target0
{
    float2 srcUv = (input.uv - pc.dstRect.xy) * pc.dstRect.zw;
    if (srcUv.x < 0.0f || srcUv.x > 1.0f || srcUv.y < 0.0f || srcUv.y > 1.0f)
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float3 c = max(float3(0.0f, 0.0f, 0.0f), gSrcHdr.SampleLevel(gLinearSamp, srcUv, 0).rgb);

    if (pc.outMode == 0u)
    {
        // SDR Output: Radiance pflare shoulder rolloff + sRGB 2.2 gamma
        if (pc.hdrShoulder > 0.0f && pc.hdrShoulder < 1.0f)
        {
            float s = pc.hdrShoulder;
            float k = 2.0f * (1.0f - s) / kPi;
            float invK = kPi / (2.0f * (1.0f - s));
            c = select(c > s, s + k * atan(invK * (c - s)), c);
        }
        float invG = 1.0f / 2.2f;
        float3 srgb = pow(clamp(c, float3(0.0f, 0.0f, 0.0f), float3(1.0f, 1.0f, 1.0f)), float3(invG, invG, invG));
        return float4(srgb, 1.0f);
    }

    float3 nits = applyHdrPop(c);
    if (pc.outMode == 2u)
    {
        float3 bt2020 = max(float3(0.0f, 0.0f, 0.0f), bt709ToBt2020(nits));
        return float4(linearNitsToPq(bt2020), 1.0f);
    }

    // scRGB FP16: 1.0 = 80 nits (allows wide-gamut negative primaries while non-negative luminance)
    return float4(nits / 80.0f, 1.0f);
}

float3 srgbToLinearDisp(float3 c)
{
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, float3(0.0f, 0.0f, 0.0f)), float3(2.4f, 2.4f, 2.4f));
    return select(c <= 0.04045f, lo, hi);
}

float3 pqToLinearNits(float3 pq)
{
    const float m1Inv = 1.0f / 0.1593017578125f;
    const float m2Inv = 1.0f / 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 p = pow(clamp(pq, float3(0.0f, 0.0f, 0.0f), float3(1.0f, 1.0f, 1.0f)), float3(m2Inv, m2Inv, m2Inv));
    float3 num = max(p - c1, float3(0.0f, 0.0f, 0.0f));
    float3 den = max(c2 - c3 * p, float3(1e-6f, 1e-6f, 1e-6f));
    return pow(num / den, float3(m1Inv, m1Inv, m1Inv)) * 10000.0f;
}

[shader("fragment")]
float4 fsCompositeUi(VsOut input) : SV_Target0
{
    int3 ip = int3(int2(input.pos.xy), 0);
    float4 hud = gHudless.Load(ip);
    float4 ui = gUiOverlay.Load(ip);
    float a = saturate(ui.a);
    if (a <= 1e-4f) return hud;

    if (pc.outMode == 0u)
    {
        // ui.rgb is already premultiplied sRGB over clear {0,0,0,0}
        return float4(hud.rgb * (1.0f - a) + ui.rgb, 1.0f);
    }

    float3 uiStraightSrgb = clamp(ui.rgb / max(a, 1e-4f), float3(0.0f, 0.0f, 0.0f), float3(1.0f, 1.0f, 1.0f));
    float maxNits = max(80.0f, pc.maxNits);
    float uiWhite = clamp(pc.paperWhiteNits, 80.0f, maxNits);
    float3 uiLin709 = srgbToLinearDisp(uiStraightSrgb) * uiWhite;
    if (pc.outMode == 2u)
    {
        float3 hudNits2020 = pqToLinearNits(hud.rgb);
        float3 uiNits2020 = max(float3(0.0f, 0.0f, 0.0f), bt709ToBt2020(uiLin709));
        float3 compNits = min(hudNits2020 * (1.0f - a) + uiNits2020 * a, float3(maxNits, maxNits, maxNits));
        return float4(linearNitsToPq(compNits), 1.0f);
    }

    float3 uiScRgb = (uiLin709 / 80.0f) * a;
    float maxScRgb = maxNits / 80.0f;
    return float4(min(hud.rgb * (1.0f - a) + uiScRgb, float3(maxScRgb, maxScRgb, maxScRgb)), 1.0f);
}
