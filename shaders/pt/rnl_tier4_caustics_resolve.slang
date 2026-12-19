#include "../common/spectral_common.slang"

struct CausticResolvePush4
{
    uint mapSize;
    uint resetHistory;
    float emaAlpha;
    float clampMax;
};
[[vk::push_constant]] ConstantBuffer<CausticResolvePush4> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gCausticAtomicF32;
[[vk::binding(1, 0)]] RWTexture2D<float4> gCausticMap;

float3 loadAtomicFloatXyz(int2 px)
{
    int2 c = clamp(px, int2(0, 0), int2(int(pc.mapSize) - 1, int(pc.mapSize) - 1));
    uint baseIdx = (uint(c.y) * pc.mapSize + uint(c.x)) * 3u;
    return float3(
        max(0.0f, gCausticAtomicF32[baseIdx + 0u]),
        max(0.0f, gCausticAtomicF32[baseIdx + 1u]),
        max(0.0f, gCausticAtomicF32[baseIdx + 2u]));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csTier4CausticResolve(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x, y = tid.y;
    if (x >= pc.mapSize || y >= pc.mapSize) return;

    float3 sumXyz = float3(0.0f, 0.0f, 0.0f);
    float wSum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            float w = (dx == 0 && dy == 0) ? 4.0f : ((dx == 0 || dy == 0) ? 2.0f : 1.0f);
            sumXyz += loadAtomicFloatXyz(int2(int(x) + dx, int(y) + dy)) * w;
            wSum += w;
        }
    }
    float3 curRgb = max(float3(0.0f, 0.0f, 0.0f), cieXyzToLinearRec709(sumXyz / wSum));
    float3 cur = min(curRgb, float3(pc.clampMax, pc.clampMax, pc.clampMax));
    float3 prev = (pc.resetHistory != 0u) ? cur : gCausticMap[uint2(x, y)].rgb;
    float3 res = lerp(prev, cur, (pc.resetHistory != 0u) ? 1.0f : pc.emaAlpha);
    gCausticMap[uint2(x, y)] = float4(max(res, float3(0.0f, 0.0f, 0.0f)), 1.0f);
}
