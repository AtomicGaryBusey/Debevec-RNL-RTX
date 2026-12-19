struct Av1QMapPush
{
    uint width;
    uint height;
    uint qMapW;
    uint qMapH;
    uint qMapRowStride;
    uint texelW;
    uint texelH;
    int minDelta;
    int maxDelta;
    float creditsAlpha;
    uint creditsW;
    uint creditsH;
    float exposureScale;
};
[[vk::push_constant]] ConstantBuffer<Av1QMapPush> pc;

[[vk::binding(0, 0)]] Texture2D<float4> gHdrLinear;
[[vk::binding(1, 0)]] Texture2D<float4> gCredits;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gPackedDeltas;

int computeTexelDelta(uint qx, uint qy)
{
    if (qx >= pc.qMapW || qy >= pc.qMapH) return 0;

    float minLum = 1e6f;
    float maxLum = 0.0f;
    float peakSpark = 0.0f;
    float crMask = 0.0f;

    [ForceUnroll]
    for (uint sy = 0u; sy < 3u; ++sy)
    {
        [ForceUnroll]
        for (uint sx = 0u; sx < 3u; ++sx)
        {
            uint px = min(pc.width - 1u, qx * pc.texelW + (sx * pc.texelW + pc.texelW / 2u) / 3u);
            uint py = min(pc.height - 1u, qy * pc.texelH + (sy * pc.texelH + pc.texelH / 2u) / 3u);
            float3 c = max(float3(0, 0, 0), gHdrLinear.Load(int3(px, py, 0)).rgb * pc.exposureScale);
            float lum = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
            minLum = min(minLum, lum);
            maxLum = max(maxLum, lum);
            peakSpark = max(peakSpark, lum);

            if (pc.creditsAlpha > 1e-3f && pc.creditsW > 0u && pc.creditsH > 0u)
            {
                uint cpx = min(pc.creditsW - 1u, uint(((float(px) + 0.5f) / float(max(1u, pc.width))) * float(pc.creditsW)));
                uint cpy = min(pc.creditsH - 1u, uint(((float(py) + 0.5f) / float(max(1u, pc.height))) * float(pc.creditsH)));
                float4 cr = gCredits.Load(int3(cpx, cpy, 0));
                crMask = max(crMask, max(cr.r, max(cr.g, cr.b)) * pc.creditsAlpha);
            }
        }
    }

    float edge = (maxLum - minLum) / (0.15f + maxLum);
    float saliency = saturate(edge * 0.9f + smoothstep(1.2f, 6.0f, peakSpark) * 0.75f + crMask);
    // High saliency (glass edges, dispersive caustics, crisp text) -> negative Q-delta (finer QP)
    // Smooth low-variance wall regions -> zero / mild positive Q-delta
    int idealDelta = int(round(lerp(2.0f, -18.0f, saliency)));
    return clamp(idealDelta, pc.minDelta, pc.maxDelta);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csAv1QMap(uint3 tid : SV_DispatchThreadID)
{
    uint qxBase = tid.x * 4u;
    uint qy = tid.y;
    if (qxBase >= pc.qMapRowStride || qy >= pc.qMapH) return;

    uint packed = 0u;
    [ForceUnroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        int d = computeTexelDelta(qxBase + k, qy);
        packed |= (uint(d) & 0xFFu) << (k * 8u);
    }
    uint outIdx = qy * (pc.qMapRowStride / 4u) + tid.x;
    gPackedDeltas[outIdx] = packed;
}
