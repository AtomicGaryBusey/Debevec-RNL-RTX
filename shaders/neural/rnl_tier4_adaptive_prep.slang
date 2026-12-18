struct AdaptivePrepPush
{
    uint width;
    uint height;
    uint maxBudget;
    float threshold;
};
[[vk::push_constant]] ConstantBuffer<AdaptivePrepPush> pc;

// Exact VkTraceRaysIndirectCommand2KHR binary layout (104 bytes -> padded as uints)
struct IndirectCmd2
{
    uint64_t raygenAddr;
    uint64_t raygenSize;
    uint64_t missAddr;
    uint64_t missSize;
    uint64_t missStride;
    uint64_t hitAddr;
    uint64_t hitSize;
    uint64_t hitStride;
    uint64_t callAddr;
    uint64_t callSize;
    uint64_t callStride;
    uint width;
    uint height;
    uint depth;
};

[[vk::binding(0, 0)]] Texture2D<float4> gNoisyColor;
[[vk::binding(1, 0)]] Texture2D<float> gReactiveMask;
[[vk::binding(2, 0)]] Texture2D<float> gAdaptMetric;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gActivePixels;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gActiveCounter;
[[vk::binding(5, 0)]] RWStructuredBuffer<IndirectCmd2> gIndirectCmd;

float luma709(float3 c)
{
    return max(0.0f, 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csAdaptivePrep(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x, y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    float centerLum = luma709(gNoisyColor.Load(int3(x, y, 0)).rgb);
    float maxL = centerLum;
    float minL = centerLum;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            int nx = clamp(int(x) + dx, 0, int(pc.width) - 1);
            int ny = clamp(int(y) + dy, 0, int(pc.height) - 1);
            float nl = luma709(gNoisyColor.Load(int3(nx, ny, 0)).rgb);
            maxL = max(maxL, nl);
            minL = min(minL, nl);
        }
    }

    float relContrast = (maxL - minL) / (0.12f + centerLum);
    float react = gReactiveMask.Load(int3(x, y, 0));
    float metric = gAdaptMetric.Load(int3(x, y, 0));
    float score = relContrast * 0.55f + react * 0.45f + metric * 0.50f;

    if (score >= pc.threshold)
    {
        uint slot = 0u;
        InterlockedAdd(gActiveCounter[0], 1u, slot);
        if (slot < pc.maxBudget)
        {
            gActivePixels[slot] = (x & 0xFFFFu) | ((y & 0xFFFFu) << 16);
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csAdaptiveFinalize(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x != 0u) return;
    uint activeCount = min(gActiveCounter[0], pc.maxBudget);
    gActiveCounter[1] = activeCount;
    gIndirectCmd[0].width = activeCount;
    gIndirectCmd[0].height = 1u;
    gIndirectCmd[0].depth = 1u;
}
