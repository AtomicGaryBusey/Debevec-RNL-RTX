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
    if (pc.dispAmp > 1e-5f && v.normal.y > 0.72f && v.pos.y > -0.1f)
    {
        float radial = length(v.pos.xz);
        float maxEdge = max(abs(v.pos.x), abs(v.pos.z));
        // Smooth radial wave & carved sculptural ring confined strictly to pedestal top
        // so coltop bronze edges (>3.25), colmid/colbot, and sphere contact points stay watertight.
        float outerMask = smoothstep(3.15f, 2.35f, maxEdge);
        float innerMask = smoothstep(0.15f, 0.75f, radial);
        float normMask = saturate((v.normal.y - 0.72f) * 3.57f);
        float mask = outerMask * innerMask * normMask;
        if (mask > 1e-4f)
        {
            float kFreq = 4.2f;
            float phase = radial * kFreq - pc.timeSec * 1.9f;
            float crossArg = v.pos.x * 2.1f + v.pos.z * 2.1f + pc.timeSec * 0.7f;
            float crossWave = cos(crossArg);
            float fVal = sin(phase) * (0.7f + 0.3f * crossWave);
            float baseAmp = pc.dispAmp * 0.028f;
            float amp = baseAmp * mask;
            float h = amp * fVal;

            float rSafe = max(radial, 1e-4f);
            float2 rDir = v.pos.xz / rSafe;
            float2 gradF = rDir * (kFreq * cos(phase) * (0.7f + 0.3f * crossWave))
                + (sin(phase) * 0.3f * (-2.1f * sin(crossArg))) * float2(1.0f, 1.0f);

            // Include product-rule A * f * grad(mask) term so transition ring normals stay exact.
            float tOut = saturate((maxEdge - 3.15f) / (2.35f - 3.15f));
            float dOut = (6.0f * tOut * (1.0f - tOut)) / (2.35f - 3.15f);
            float2 gradEdge = (abs(v.pos.x) >= abs(v.pos.z))
                ? float2((v.pos.x >= 0.0f) ? 1.0f : -1.0f, 0.0f)
                : float2(0.0f, (v.pos.z >= 0.0f) ? 1.0f : -1.0f);
            float tIn = saturate((radial - 0.15f) / (0.75f - 0.15f));
            float dIn = (6.0f * tIn * (1.0f - tIn)) / (0.75f - 0.15f);
            float2 gradMask = normMask * (innerMask * (dOut * gradEdge) + outerMask * (dIn * rDir));
            float2 grad = amp * gradF + (baseAmp * fVal) * gradMask;

            v.pos.y += h;
            v.normal = normalize(float3(v.normal.x - grad.x, v.normal.y, v.normal.z - grad.y));
        }
    }
    gDynVerts[idx] = v;
}
