#include "../common/rad_common.slang"

[[vk::binding(0, 0)]] Texture2D<float4> gSrcHdr;
[[vk::binding(1, 0)]] Texture2D<float4> gCreditsTex;
[[vk::image_format("r16")]] [[vk::binding(2, 0)]] RWTexture2D<unorm float> gDstY;
[[vk::image_format("rg16")]] [[vk::binding(3, 0)]] RWTexture2D<unorm float2> gDstUV;

struct P010Push
{
    uint width;
    uint height;
    float paperWhiteNits;
    float maxNits;
    float exposureScale;
    float creditsAlpha;
    uint creditsW;
    uint creditsH;
};
[[vk::push_constant]] ConstantBuffer<P010Push> pc;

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

float pack10MsbToUnorm16(uint val10)
{
    uint v = clamp(val10, 0u, 1023u) << 6;
    return float(v) / 65535.0f;
}

float3 sampleLinearBt2020Pixel(uint2 px)
{
    int2 c = int2(min(px, uint2(pc.width - 1u, pc.height - 1u)));
    float3 hdr = max(float3(0.0f, 0.0f, 0.0f), gSrcHdr.Load(int3(c, 0)).rgb * pc.exposureScale);

    if (pc.creditsAlpha > 0.001f && pc.creditsW > 0u && pc.creditsH > 0u)
    {
        float u = (float(c.x) + 0.5f) / float(pc.width);
        float v = (float(c.y) + 0.5f) / float(pc.height);
        int2 crCoord = int2(clamp(int(u * float(pc.creditsW)), 0, int(pc.creditsW) - 1),
                            clamp(int(v * float(pc.creditsH)), 0, int(pc.creditsH) - 1));
        float3 crSrgb = gCreditsTex.Load(int3(crCoord, 0)).rgb;
        float3 crLin = pow(max(float3(0, 0, 0), crSrgb), float3(2.2f, 2.2f, 2.2f));
        // credits.tif is dark background with white lettering; screen/blend cleanly
        float lumCr = max(crLin.r, max(crLin.g, crLin.b));
        float w = clamp(lumCr * pc.creditsAlpha, 0.0f, 1.0f);
        hdr = lerp(hdr, crLin, w);
    }

    // Smooth hue-preserving HDR10 highlight rolloff above 0.7 * maxNits -> maxNits
    // Keeps exact linearity in [0, 0.7 * maxNits] while preventing per-channel yellow/cyan clipping.
    float3 nits709 = max(float3(0.0f, 0.0f, 0.0f), hdr * pc.paperWhiteNits);
    float peak = max(nits709.r, max(nits709.g, nits709.b));
    float knee = pc.maxNits * 0.70f;
    if (peak > knee && pc.maxNits > knee + 1.0f)
    {
        float excess = peak - knee;
        float span = pc.maxNits - knee;
        float mappedPeak = knee + span * (excess / (excess + span));
        nits709 *= (mappedPeak / peak);
    }
    nits709 = min(nits709, float3(pc.maxNits, pc.maxNits, pc.maxNits));
    return max(float3(0.0f, 0.0f, 0.0f), bt709ToBt2020(nits709));
}

float lumaBt2020Ncl(float3 pq)
{
    return 0.2627f * pq.r + 0.6780f * pq.g + 0.0593f * pq.b;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csPackP010(uint3 tid : SV_DispatchThreadID)
{
    uint qx = tid.x;
    uint qy = tid.y;
    uint qw = (pc.width + 1u) / 2u;
    uint qh = (pc.height + 1u) / 2u;
    if (qx >= qw || qy >= qh) return;

    uint2 p00 = uint2(qx * 2u, qy * 2u);
    uint2 p10 = uint2(min(p00.x + 1u, pc.width - 1u), p00.y);
    uint2 p01 = uint2(p00.x, min(p00.y + 1u, pc.height - 1u));
    uint2 p11 = uint2(p10.x, p01.y);

    float3 n00 = sampleLinearBt2020Pixel(p00);
    float3 n10 = sampleLinearBt2020Pixel(p10);
    float3 n01 = sampleLinearBt2020Pixel(p01);
    float3 n11 = sampleLinearBt2020Pixel(p11);

    float3 pq00 = linearNitsToPq(n00);
    float3 pq10 = linearNitsToPq(n10);
    float3 pq01 = linearNitsToPq(n01);
    float3 pq11 = linearNitsToPq(n11);

    gDstY[p00] = pack10MsbToUnorm16(uint(round(64.0f + 876.0f * clamp(lumaBt2020Ncl(pq00), 0.0f, 1.0f))));
    if (p00.x + 1u < pc.width)
        gDstY[p10] = pack10MsbToUnorm16(uint(round(64.0f + 876.0f * clamp(lumaBt2020Ncl(pq10), 0.0f, 1.0f))));
    if (p00.y + 1u < pc.height)
        gDstY[p01] = pack10MsbToUnorm16(uint(round(64.0f + 876.0f * clamp(lumaBt2020Ncl(pq01), 0.0f, 1.0f))));
    if (p00.x + 1u < pc.width && p00.y + 1u < pc.height)
        gDstY[p11] = pack10MsbToUnorm16(uint(round(64.0f + 876.0f * clamp(lumaBt2020Ncl(pq11), 0.0f, 1.0f))));

    // Cosited-left (AVCHROMA_LOC_LEFT / AV1 CSP_VERTICAL): [1,2,1]/4 horizontal centered on p00.x, [1,1]/2 vertical
    uint2 pm0 = uint2((p00.x > 0u) ? (p00.x - 1u) : 0u, p00.y);
    uint2 pm1 = uint2(pm0.x, p01.y);
    float3 nm0 = sampleLinearBt2020Pixel(pm0);
    float3 nm1 = sampleLinearBt2020Pixel(pm1);
    float3 avgNits = 0.125f * (nm0 + nm1) + 0.25f * (n00 + n01) + 0.125f * (n10 + n11);
    float3 pqAvg = linearNitsToPq(avgNits);
    float yAvg = lumaBt2020Ncl(pqAvg);
    float cb = clamp((pqAvg.b - yAvg) / 1.8814f, -0.5f, 0.5f);
    float cr = clamp((pqAvg.r - yAvg) / 1.4746f, -0.5f, 0.5f);

    uint cb10 = uint(round(512.0f + 896.0f * cb));
    uint cr10 = uint(round(512.0f + 896.0f * cr));
    gDstUV[uint2(qx, qy)] = float2(pack10MsbToUnorm16(cb10), pack10MsbToUnorm16(cr10));
}
