#include "../common/rad_common.slang"

[[vk::binding(0, 0)]] RaytracingAccelerationStructure gScene;
[[vk::binding(1, 0)]] ConstantBuffer<RnlFrameParams> gParams;
[[vk::binding(2, 0)]] StructuredBuffer<GpuMaterial> gMaterials;
[[vk::binding(3, 0)]] StructuredBuffer<GpuVertex> gTriVertices;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gTriIndices;
[[vk::binding(5, 0)]] StructuredBuffer<GpuSphereMeta> gSpheres;
[[vk::binding(6, 0)]] StructuredBuffer<GpuLssSegment> gLssSegments;
[[vk::binding(7, 0)]] StructuredBuffer<GpuAliasEntry> gProbeAlias;
[[vk::binding(8, 0)]] Texture2D<float4> gProbeRaw;
[[vk::binding(9, 0)]] Texture2D<float4> gProbeShowcase;
[[vk::binding(10, 0)]] Texture2D<float4> gMarbleTex;
[[vk::binding(11, 0)]] SamplerState gLinearSamp;
[[vk::binding(12, 0)]] SamplerState gMipSamp;
[[vk::binding(13, 0)]] RWTexture2D<float4> gAccumHdr;
[[vk::binding(14, 0)]] RWTexture2D<float4> gLinearHdr;

struct PathPayload
{
    uint dummy;
};

struct HitInfo
{
    bool hit;
    float t;
    float3 worldPos;
    float3 geomNormal;
    uint materialId;
    int sphereIdx;
    bool isBoxEnv;
};

float3 lssNormal(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    float3 c = lerp(p0, p1, u);
    return normalize(p - c);
}

HitInfo traceSceneHit(float3 origin, float3 dir, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    PathPayload pl;
    pl.dummy = 0;

    HitObject ho = HitObject::TraceRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, pl);
    HitInfo info;
    info.hit = ho.IsHit();
    info.t = tMax;
    info.worldPos = origin;
    info.geomNormal = float3(0, 1, 0);
    info.materialId = 0;
    info.sphereIdx = -1;
    info.isBoxEnv = false;

    if (!info.hit) return info;

    info.t = ho.GetRayDesc().TMax;
    info.worldPos = origin + dir * info.t;

    if (ho.IsLssHit())
    {
        uint geomIdx = ho.GetGeometryIndex();
        uint primIdx = ho.GetPrimitiveIndex();
        uint segIdx = (geomIdx == 0u) ? primIdx : (gParams.genwormLssCount + primIdx);
        GpuLssSegment seg = gLssSegments[segIdx];
        float2x4 ends = ho.GetLssPositionsAndRadii();
        info.geomNormal = lssNormal(info.worldPos, ends[0].xyz, ends[0].w, ends[1].xyz, ends[1].w);
        info.materialId = seg.materialId;
    }
    else if (ho.IsSphereHit())
    {
        uint primIdx = ho.GetPrimitiveIndex();
        GpuSphereMeta sph = gSpheres[primIdx];
        float4 sp = ho.GetSpherePositionAndRadius();
        info.geomNormal = normalize(info.worldPos - sp.xyz);
        info.materialId = sph.materialId;
        info.sphereIdx = int(primIdx);
    }
    else
    {
        uint primIdx = ho.GetPrimitiveIndex();
        GpuVertex v0 = gTriVertices[gTriIndices[primIdx * 3u + 0u]];
        info.geomNormal = normalize(v0.normal);
        info.materialId = v0.materialId;
        info.isBoxEnv = ((v0.objectFlags & 1u) != 0u);
    }
    return info;
}

float raySphereExitT(float3 ro, float3 rd, float3 center, float radius)
{
    // Exact quadratic for ray starting on or inside sphere: t^2 + 2*(oc.rd)*t + (oc.oc - R^2) = 0
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = max(0.0f, b * b - c);
    return max(1e-5f, -b + sqrt(disc));
}

bool isOccludedBeforeBoxEnv(float3 origin, float3 dir, float tMin)
{
    HitInfo h = traceSceneHit(origin, dir, tMin, 2000.0f);
    return h.hit && !h.isBoxEnv;
}

float3 sampleProbeTier(bool useRawRef, float3 coordOrDir)
{
    if (useRawRef)
    {
        uint pw, ph;
        gProbeRaw.GetDimensions(pw, ph);
        float2 uv = angmapUvTopDown(coordOrDir);
        return dataInterp2D(gProbeRaw, pw, ph, uv.x, 1.0f - uv.y);
    }
    return gProbeShowcase.SampleLevel(gMipSamp, angmapUvTopDown(coordOrDir), 0.0f).rgb;
}

float envPdfSolidAngle(float3 dir)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    float2 uv = angmapUvTopDown(dir);
    int px = clamp(int(uv.x * float(pw)), 0, int(pw) - 1);
    int py = clamp(int(uv.y * float(ph)), 0, int(ph) - 1);
    return gProbeAlias[uint(py) * pw + uint(px)].pdf;
}

float3 sampleEnvImportanceDir(inout uint seed, out float pdf)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    uint N = pw * ph;
    float uPick = rand01(seed);
    uint col = min(uint(uPick * float(N)), N - 1u);
    float uCoin = rand01(seed);
    GpuAliasEntry e = gProbeAlias[col];
    uint chosen = (uCoin < e.prob) ? col : e.aliasIdx;

    uint py = chosen / pw;
    uint px = chosen - py * pw;
    float2 jit = rand02(seed);
    float2 uv = float2((float(px) + jit.x) / float(pw), (float(py) + jit.y) / float(ph));

    bool ok;
    float3 d = probeUvTopDownToDir(uv, ok);
    if (!ok)
    {
        float2 centerUv = float2((float(px) + 0.5f) / float(pw), (float(py) + 0.5f) / float(ph));
        d = probeUvTopDownToDir(centerUv, ok);
    }
    pdf = max(1e-7f, gProbeAlias[chosen].pdf);
    return d;
}

[shader("raygeneration")]
void rgTier1Ref()
{
    uint2 pix = DispatchRaysIndex().xy;
    if (pix.x >= gParams.width || pix.y >= gParams.height) return;

    float3 sumRadiance = float3(0, 0, 0);
    bool useRawRef = (gParams.mode == 0u);
    uint spp = max(1u, gParams.sampleBatch);

    for (uint s = 0u; s < spp; ++s)
    {
        uint sampleIdx = gParams.accumCount + s;
        uint seed = pcgHash(pix.x * 1973u ^ pix.y * 9277u ^ sampleIdx * 26699u ^ gParams.frameIndex * 104729u);

        float2 jitter = rand02(seed);
        float px = float(pix.x) + lerp(0.5f, jitter.x, gParams.camVvec.w);
        float py = float(pix.y) + lerp(0.5f, jitter.y, gParams.camVvec.w);

        float3 ro, rd;
        computeRadianceRay(gParams, px, py, ro, rd);

        float3 throughput = float3(1.0f, 1.0f, 1.0f);
        float3 L = float3(0.0f, 0.0f, 0.0f);

        int insideDielectricMat = -1;
        int insideSphereIdx = -1;
        uint diffuseBounces = 0u;
        float prevBsdfPdf = 0.0f;
        bool prevWasSpecularOrPrimary = true;

        for (uint bounce = 0u; bounce <= gParams.maxBounces; ++bounce)
        {
            HitInfo hit;
            if (insideSphereIdx >= 0)
            {
                // VK_GEOMETRY_TYPE_SPHERES_NV is front-face / outside-entry; compute exact analytic exit on active dielectric sphere
                // while still testing internal geometry (such as support_mat stand tips) up to tExit.
                GpuSphereMeta inSph = gSpheres[uint(insideSphereIdx)];
                float tExit = raySphereExitT(ro, rd, inSph.center, inSph.radius);
                HitInfo inner = traceSceneHit(ro, rd, 2e-4f, max(3e-4f, tExit - 1e-4f));
                if (inner.hit && inner.sphereIdx != insideSphereIdx)
                {
                    hit = inner;
                }
                else
                {
                    hit.hit = true;
                    hit.t = tExit;
                    hit.worldPos = ro + rd * tExit;
                    hit.geomNormal = normalize(hit.worldPos - inSph.center);
                    hit.materialId = inSph.materialId;
                    hit.sphereIdx = insideSphereIdx;
                    hit.isBoxEnv = false;
                }
            }
            else
            {
                hit = traceSceneHit(ro, rd, 1e-4f, 2000.0f);
            }

            if (!hit.hit)
            {
                float3 envPt = intersectBoxEnvPoint(ro, rd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                float3 envRad = sampleProbeTier(useRawRef, useRawRef ? envPt : rd);
                if (prevWasSpecularOrPrimary)
                {
                    L += throughput * envRad;
                }
                else
                {
                    float pdfLight = envPdfSolidAngle(rd);
                    float wBsdf = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                    L += throughput * envRad * wBsdf;
                }
                break;
            }

            if (insideDielectricMat >= 0)
            {
                float3 sigma = radianceExtinction(gMaterials[uint(insideDielectricMat)].color);
                throughput *= exp(-sigma * hit.t);
            }

            if (hit.isBoxEnv)
            {
                float3 envSampleCoord = hit.worldPos;
                float3 envRad = sampleProbeTier(useRawRef, envSampleCoord);
                if (prevWasSpecularOrPrimary)
                {
                    L += throughput * envRad;
                }
                else
                {
                    float pdfLight = envPdfSolidAngle(rd);
                    float wBsdf = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                    L += throughput * envRad * wBsdf;
                }
                break;
            }

            GpuMaterial mat = gMaterials[hit.materialId];
            if (mat.type == MAT_GLOW)
            {
                L += throughput * mat.color;
                break;
            }

            if (mat.type == MAT_DIELECTRIC)
            {
                bool entering = (hit.sphereIdx >= 0) ? (insideSphereIdx != hit.sphereIdx) : (dot(rd, hit.geomNormal) < 0.0f);
                float3 n = entering ? hit.geomNormal : -hit.geomNormal;
                float cos1 = clamp(abs(dot(rd, n)), 0.0f, 1.0f);
                float ior = mat.specularity;
                float nratio = entering ? (1.0f / ior) : ior;

                float refl, cos2;
                bool tir;
                evalDielectricFresnel(cos1, nratio, refl, cos2, tir);

                float xi = rand01(seed);
                if (tir || xi < refl)
                {
                    ro = hit.worldPos + n * 2e-4f;
                    rd = normalize(reflect(rd, n));
                    // Staying on same side of interface (entering -> remains outside; exiting -> remains inside)
                }
                else
                {
                    throughput *= (nratio * nratio);
                    ro = hit.worldPos - n * 2e-4f;
                    rd = normalize(nratio * rd + (nratio * cos1 - cos2) * n);
                    if (entering)
                    {
                        insideDielectricMat = int(hit.materialId);
                        insideSphereIdx = hit.sphereIdx;
                    }
                    else
                    {
                        insideDielectricMat = -1;
                        insideSphereIdx = -1;
                    }
                }
                prevWasSpecularOrPrimary = true;
                continue;
            }

            // Plastic / Metal (SP_PURE in RNL)
            float3 baseColor = mat.color;
            if (mat.texture == TEX_MARBLE)
            {
                float3 texCol = sampleMarbleRef(gMarbleTex, hit.worldPos);
                baseColor *= texCol;
            }

            float3 n = (dot(rd, hit.geomNormal) < 0.0f) ? hit.geomNormal : -hit.geomNormal;
            float pdot = max(0.0f, dot(-rd, n));

            float3 diffWeight, specWeight;
            float specProb;
            evalNormalBrdf(mat, baseColor, pdot, false, diffWeight, specWeight, specProb);

            if ((!useRawRef || diffuseBounces == 0u) && insideDielectricMat < 0 && any(diffWeight > 1e-6f))
            {
                float pdfLight;
                float3 lightDir = sampleEnvImportanceDir(seed, pdfLight);
                float cosNL = dot(n, lightDir);
                if (cosNL > 0.0f)
                {
                    if (!isOccludedBeforeBoxEnv(hit.worldPos + n * 2e-4f, lightDir, 1e-4f))
                    {
                        float3 envHit = intersectBoxEnvPoint(hit.worldPos, lightDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envRad = sampleProbeTier(useRawRef, envHit);
                        float pdfBsdf = cosNL * kInvPi * (1.0f - specProb);
                        float wLight = (pdfLight * pdfLight) / max(1e-12f, pdfLight * pdfLight + pdfBsdf * pdfBsdf);
                        L += throughput * diffWeight * (cosNL * kInvPi) * envRad * (wLight / max(1e-7f, pdfLight));
                    }
                }
            }

            // In Radiance -ab 1: if diffuse has already bounced once, only follow pure specular reflections!
            float xi = rand01(seed);
            if (xi < specProb && specProb > 1e-6f)
            {
                throughput *= (specWeight / specProb);
                ro = hit.worldPos + n * 2e-4f;
                rd = normalize(reflect(rd, n));
                prevWasSpecularOrPrimary = true;
            }
            else if ((1.0f - specProb) > 1e-6f)
            {
                if (useRawRef && diffuseBounces >= 1u) break;
                float pdfDiff;
                float3 newDir = sampleCosineHemisphere(rand02(seed), n, pdfDiff);
                throughput *= (diffWeight / (1.0f - specProb));
                ro = hit.worldPos + n * 2e-4f;
                rd = newDir;
                diffuseBounces++;
                prevBsdfPdf = pdfDiff * (1.0f - specProb);
                prevWasSpecularOrPrimary = (insideDielectricMat >= 0);
            }
            else
            {
                break;
            }

            float maxT = max(throughput.r, max(throughput.g, throughput.b));
            if (bounce >= 2u && maxT < 0.0005f) break;
        }

        sumRadiance += max(float3(0, 0, 0), L);
    }

    float3 prevSum = (gParams.accumCount > 0u) ? gAccumHdr[pix].rgb : float3(0, 0, 0);
    float3 newSum = prevSum + sumRadiance;
    float totalSpp = float(gParams.accumCount + spp);
    gAccumHdr[pix] = float4(newSum, totalSpp);
    gLinearHdr[pix] = float4(newSum / totalSpp, 1.0f);
}

[shader("closesthit")]
void chDummy(inout PathPayload pl, in BuiltInTriangleIntersectionAttributes attr)
{
}

[shader("miss")]
void missDummy(inout PathPayload pl)
{
}
