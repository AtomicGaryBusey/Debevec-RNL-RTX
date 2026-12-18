struct CausticResolvePush
{
    uint mapSize;
    uint resetHistory;
    float emaAlpha;
    float clampMax;
};
[[vk::push_constant]] ConstantBuffer<CausticResolvePush> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gCausticAtomic;
[[vk::binding(1, 0)]] RWTexture2D<float4> gCausticMap;

float3 loadAtomicRgb(int2 px)
{
    int2 c = clamp(px, int2(0, 0), int2(int(pc.mapSize) - 1, int(pc.mapSize) - 1));
    uint baseIdx = (uint(c.y) * pc.mapSize + uint(c.x)) * 3u;
    const float invFixed = 1.0f / 2048.0f;
    return float3(
        float(gCausticAtomic[baseIdx + 0u]) * invFixed,
        float(gCausticAtomic[baseIdx + 1u]) * invFixed,
        float(gCausticAtomic[baseIdx + 2u]) * invFixed);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csCausticResolve(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x, y = tid.y;
    if (x >= pc.mapSize || y >= pc.mapSize) return;

    // 3x3 tent filter to smooth stochastic spectral photon noise cleanly
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float wSum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            float w = (dx == 0 && dy == 0) ? 4.0f : ((dx == 0 || dy == 0) ? 2.0f : 1.0f);
            sum += loadAtomicRgb(int2(int(x) + dx, int(y) + dy)) * w;
            wSum += w;
        }
    }
    float3 cur = min(sum / wSum, float3(pc.clampMax, pc.clampMax, pc.clampMax));

    // Zero atomic texel buffer after read (wait: neighbor reads only load, so clear cleanly on second pass or barrier-free?
    // Wait: other workgroups might read our texel simultaneously! Clearing via vkCmdFillBuffer in host command buffer right BEFORE next rgCaustics eliminates any RAW race cleanly!)
    float3 prev = (pc.resetHistory != 0u) ? cur : gCausticMap[uint2(x, y)].rgb;
    float3 res = lerp(prev, cur, (pc.resetHistory != 0u) ? 1.0f : pc.emaAlpha);
    gCausticMap[uint2(x, y)] = float4(max(res, float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
