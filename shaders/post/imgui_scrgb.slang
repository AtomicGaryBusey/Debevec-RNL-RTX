[[vk::binding(0, 0)]] Texture2D<float4> gTexture;
[[vk::binding(0, 1)]] SamplerState gSampler;

struct FsIn
{
    [[vk::location(0)]] float4 Color : COLOR0;
    [[vk::location(1)]] float2 UV    : TEXCOORD0;
};

float3 srgbToLinear(float3 c)
{
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, float3(0.0f, 0.0f, 0.0f)), float3(2.4f, 2.4f, 2.4f));
    return select(c <= 0.04045f, lo, hi);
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

[shader("fragment")]
float4 fsMainScRgb(FsIn input) : SV_Target0
{
    float4 srgb = input.Color * gTexture.Sample(gSampler, input.UV);
    // Crisp 220-nit UI brightness in Windows scRGB (80 nits = 1.0)
    return float4(srgbToLinear(srgb.rgb) * (220.0f / 80.0f), srgb.a);
}

[shader("fragment")]
float4 fsMainHdr10(FsIn input) : SV_Target0
{
    float4 srgb = input.Color * gTexture.Sample(gSampler, input.UV);
    float3 nits2020 = max(float3(0.0f, 0.0f, 0.0f), bt709ToBt2020(srgbToLinear(srgb.rgb) * 220.0f));
    return float4(linearNitsToPq(nits2020), srgb.a);
}
