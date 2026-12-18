#include "common/rad_common.slang"

struct DisplacePush
{
    uint vertexCount;
    float dispAmp;
    float timeSec;
    float pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuVertex> gBaseVerts;
[[vk::binding(1, 0)]] RWStructuredBuffer<GpuVertex> gDynVerts;
[[vk::push_constant]] DisplacePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csTier4DisplacePedestal(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx >= pc.vertexCount) return;

    GpuVertex v = gBaseVerts[idx];
    if (pc.dispAmp > 1e-5f && v.normal.y > 0.72f)
    {
        float radial = length(v.pos.xz);
        float maxEdge = max(abs(v.pos.x), abs(v.pos.z));
        // Smooth radial wave & carved sculptural ring confined strictly to pedestal top
        // so coltop bronze edges (>3.25) and sphere contact points stay watertight.
        float outerMask = smoothstep(3.15f, 2.35f, maxEdge);
        float innerMask = smoothstep(0.15f, 0.75f, radial);
        float mask = outerMask * innerMask * saturate((v.normal.y - 0.72f) * 3.57f);
        if (mask > 1e-4f)
        {
            float kFreq = 4.2f;
            float phase = radial * kFreq - pc.timeSec * 1.9f;
            float crossWave = cos(v.pos.x * 2.1f + v.pos.z * 2.1f + pc.timeSec * 0.7f);
            float amp = pc.dispAmp * 0.028f * mask;
            float h = amp * (sin(phase) * (0.7f + 0.3f * crossWave));

            float rSafe = max(radial, 1e-4f);
            float dhdr = amp * kFreq * cos(phase) * (0.7f + 0.3f * crossWave);
            float2 grad = (v.pos.xz / rSafe) * dhdr
                + amp * sin(phase) * 0.3f * (-2.1f * sin(v.pos.x * 2.1f + v.pos.z * 2.1f + pc.timeSec * 0.7f)) * float2(1.0f, 1.0f);

            v.pos.y += h;
            v.normal = normalize(float3(v.normal.x - grad.x, v.normal.y, v.normal.z - grad.y));
        }
    }
    gDynVerts[idx] = v;
}
