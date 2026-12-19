#include "../common/rad_common.slang"
#include "../common/spectral_common.slang"
#include "../common/tier4_params.slang"

[[vk::binding(0, 0)]] RaytracingAccelerationStructure gScene;
[[vk::binding(1, 0)]] ConstantBuffer<RnlFrameParams> gParams;
[[vk::binding(2, 0)]] StructuredBuffer<GpuMaterial> gMaterials;
[[vk::binding(3, 0)]] StructuredBuffer<GpuVertex> gTriVertices;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gTriIndices;
[[vk::binding(5, 0)]] StructuredBuffer<GpuSphereMeta> gSpheres;
[[vk::binding(6, 0)]] StructuredBuffer<GpuLssSegment> gLssSegments;
[[vk::binding(7, 0)]] StructuredBuffer<GpuAliasEntry> gProbeAlias;
[[vk::binding(8, 0)]] Texture2D<float4> gProbeRaw;
[[vk::binding(9, 0)]] SamplerState gLinearSamp;
[[vk::binding(10, 0)]] Texture3D<float4> gSpectralLut;
[[vk::binding(11, 0)]] StructuredBuffer<GpuVertex> gClasVertices;
[[vk::binding(12, 0)]] StructuredBuffer<uint> gClasClusterTriBase;
[[vk::binding(13, 0)]] StructuredBuffer<uint> gClasTriVertIndices;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> gCausticAtomicF32;
[[vk::binding(15, 0)]] StructuredBuffer<uint> gStaticSphereMap;
[[vk::binding(16, 0)]] StructuredBuffer<uint> gHeroSphereMap;
[[vk::binding(17, 0)]] ConstantBuffer<Tier4ExtraParams> gTier4;

struct CausticPayload
{
    float3 geomNormal;
    uint materialId;
    uint isBoxEnv;
};

struct CausticHit
{
    bool hit;
    float t;
    float3 worldPos;
    float3 geomNormal;
    uint materialId;
    int sphereIdx;
    bool isBoxEnv;
};

float3 lssNormalC4(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    return normalize(p - lerp(p0, p1, u));
}

float raySphereExitTC4(float3 ro, float3 rd, float3 center, float radius)
{
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = max(0.0f, b * b - c);
    return max(1e-5f, -b + sqrt(disc));
}

bool isCornerNameSphere(uint sphereIdx)
{
    uint stCnt, stStr;
    gStaticSphereMap.GetDimensions(stCnt, stStr);
    for (uint i = 0u; i < stCnt; ++i)
    {
        if (gStaticSphereMap[i] == sphereIdx) return true;
    }
    return false;
}

float3 getTier4SphereWorldCenter(uint sphereIdx)
{
    GpuSphereMeta sp = gSpheres[sphereIdx];
    if (isCornerNameSphere(sphereIdx)) return sp.center;
    return xformHeroPos4(sp.center, gTier4.heroT.z, gTier4.heroT.w);
}

CausticHit traceCausticHit4(float3 origin, float3 dir, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    CausticPayload pl;
    pl.geomNormal = float3(0, 1, 0);
    pl.materialId = 0;
    pl.isBoxEnv = 0;

    HitObject ho = HitObject::TraceRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, pl);
    CausticHit info;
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
        float2x4 ends = ho.GetLssPositionsAndRadii();
        info.geomNormal = lssNormalC4(info.worldPos, ends[0].xyz, ends[0].w, ends[1].xyz, ends[1].w);
        info.materialId = gLssSegments[segIdx].materialId;
    }
    else if (ho.IsSphereHit())
    {
        uint primIdx = ho.GetPrimitiveIndex();
        uint instId = ho.GetInstanceID();
        uint realIdx = primIdx;
        if (instId == 1u) realIdx = gStaticSphereMap[primIdx];
        else if (instId == 4u) realIdx = gHeroSphereMap[primIdx];
        float3 ctr = (instId == 4u)
            ? xformHeroPos4(gSpheres[realIdx].center, gTier4.heroT.z, gTier4.heroT.w)
            : gSpheres[realIdx].center;
        info.geomNormal = normalize(info.worldPos - ctr);
        info.materialId = gSpheres[realIdx].materialId;
        info.sphereIdx = int(realIdx);
    }
    else if (ho.GetInstanceID() == 3u)
    {
        HitObject::Invoke(gScene, ho, pl);
        info.geomNormal = normalize(pl.geomNormal);
        info.materialId = pl.materialId;
        info.isBoxEnv = (pl.isBoxEnv != 0u);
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

float3 sampleProbeDirection4(inout uint seed, out float pdf)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    uint N = pw * ph;
    uint col = min(uint(rand01(seed) * float(N)), N - 1u);
    GpuAliasEntry e = gProbeAlias[col];
    uint chosen = (rand01(seed) < e.prob) ? col : e.aliasIdx;

    uint py = chosen / pw;
    uint px = chosen - py * pw;
    float2 jit = rand02(seed);
    float2 uv = float2((float(px) + jit.x) / float(pw), (float(py) + jit.y) / float(ph));
    bool ok;
    float3 dLocal = probeUvTopDownToDir(uv, ok);
    if (!ok)
    {
        float2 centerUv = float2((float(px) + 0.5f) / float(pw), (float(py) + 0.5f) / float(ph));
        dLocal = probeUvTopDownToDir(centerUv, ok);
    }
    pdf = max(1e-7f, gProbeAlias[chosen].pdf);
    return rotY4(dLocal, gTier4.optics.w);
}

void splatCausticAtomicFloat(float3 worldPos, float3 xyzEnergy, uint mapSize)
{
    float2 uv = (worldPos.xz + 4.0f) / 8.0f;
    if (uv.x <= 0.002f || uv.x >= 0.998f || uv.y <= 0.002f || uv.y >= 0.998f) return;

    float2 fPx = uv * float(mapSize) - 0.5f;
    int2 basePx = int2(floor(fPx));
    float2 frac = fPx - float2(basePx);

    float w[4] = {
        (1.0f - frac.x) * (1.0f - frac.y),
        frac.x * (1.0f - frac.y),
        (1.0f - frac.x) * frac.y,
        frac.x * frac.y
    };
    int2 offs[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };

    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 px = basePx + offs[i];
        if (px.x < 0 || px.y < 0 || px.x >= int(mapSize) || px.y >= int(mapSize)) continue;
        float3 contrib = clamp(xyzEnergy * w[i], float3(0.0f, 0.0f, 0.0f), float3(128.0f, 128.0f, 128.0f));
        uint baseIdx = (uint(px.y) * mapSize + uint(px.x)) * 3u;
        float prevDummy = 0.0f;
        if (contrib.r > 1e-6f) InterlockedAdd(gCausticAtomicF32[baseIdx + 0u], contrib.r, prevDummy);
        if (contrib.g > 1e-6f) InterlockedAdd(gCausticAtomicF32[baseIdx + 1u], contrib.g, prevDummy);
        if (contrib.b > 1e-6f) InterlockedAdd(gCausticAtomicF32[baseIdx + 2u], contrib.b, prevDummy);
    }
}

[shader("raygeneration")]
void rgTier4Caustics()
{
    uint photonW = uint(gTier4.prevHero.z);
    uint photonH = uint(gTier4.prevHero.w);
    uint mapSize = uint(gTier4.caustExtra.x);
    uint frameCounter = uint(gTier4.caustExtra.y);
    float causticBoost = gTier4.caustExtra.z;
    float dispersionStrength = gTier4.optics.x;
    float probeYawRad = gTier4.optics.w;
    float sunBoost = gTier4.volEnv.x;
    float fogDensity = gTier4.volEnv.y;

    uint2 tid = DispatchRaysIndex().xy;
    if (tid.x >= photonW || tid.y >= photonH) return;

    uint pid = tid.y * photonW + tid.x;
    uint seed = pcgHash(pid ^ (frameCounter * 747796405u + 2891336453u));

    uint dielecIdx[8];
    uint dielecCount = 0u;
    uint bufCount, bufStride;
    gSpheres.GetDimensions(bufCount, bufStride);
    uint sCount = min(bufCount, 64u);
    for (uint i = 0u; i < sCount; ++i)
    {
        if (gMaterials[gSpheres[i].materialId].type == MAT_DIELECTRIC && dielecCount < 8u)
        {
            dielecIdx[dielecCount++] = i;
        }
    }
    if (dielecCount == 0u) return;

    uint chosenDielec = dielecIdx[pid % dielecCount];
    GpuSphereMeta targetSph = gSpheres[chosenDielec];
    float3 targetCenter = getTier4SphereWorldCenter(chosenDielec);

    float pdfL;
    float3 L = sampleProbeDirection4(seed, pdfL);
    if (L.y <= 0.02f) return;

    float2 uDisk = rand02(seed);
    float rDisk = targetSph.radius * 1.03f * sqrt(uDisk.x);
    float phiDisk = 2.0f * kPi * uDisk.y;
    float3 tAxis, bAxis;
    buildOrthonormalBasis(-L, tAxis, bAxis);
    float3 pDisk = targetCenter + rDisk * (cos(phiDisk) * tAxis + sin(phiDisk) * bAxis);

    float3 curRo = pDisk + L * 12.0f;
    float3 curRd = -L;

    float lambdaNm = kSpecLambdaMin + kSpecSpan * rand01(seed);
    float3 dProbe = rotY4(L, -probeYawRad);
    float3 probeRgb = gProbeRaw.SampleLevel(gLinearSamp, angmapUvTopDown(dProbe), 0.0f).rgb;
    float lum = max(0.0f, 0.2651f * probeRgb.r + 0.6701f * probeRgb.g + 0.0648f * probeRgb.b);
    probeRgb *= lerp(1.0f, sunBoost, smoothstep(4.0f, 16.0f, lum));
    float envMono = evalSpectralMono(gSpectralLut, gLinearSamp, probeRgb, lambdaNm);
    if (envMono <= 1e-6f) return;

    float diskArea = kPi * (targetSph.radius * 1.03f) * (targetSph.radius * 1.03f);
    float photonsPerCrystal = float(photonW * photonH) / float(dielecCount);
    float texelArea = (8.0f / float(mapSize)) * (8.0f / float(mapSize));
    // Apply causticIntensity strictly at shading read time so intensity is linear (never squared).
    float photonFlux = envMono * (diskArea / (max(1e-7f, pdfL) * photonsPerCrystal * texelArea));
    photonFlux *= exp(-fogDensity * 2.5f);

    int insideMat = -1;
    int insideSph = -1;
    bool didRefract = false;

    for (uint bounce = 0u; bounce < 5u; ++bounce)
    {
        CausticHit hit;
        if (insideSph >= 0)
        {
            GpuSphereMeta inS = gSpheres[uint(insideSph)];
            float3 inCenter = getTier4SphereWorldCenter(uint(insideSph));
            float tExit = raySphereExitTC4(curRo, curRd, inCenter, inS.radius);
            CausticHit inner = traceCausticHit4(curRo, curRd, 2e-4f, max(3e-4f, tExit - 1e-4f));
            if (inner.hit && inner.sphereIdx != insideSph)
            {
                hit = inner;
            }
            else
            {
                hit.hit = true;
                hit.t = tExit;
                hit.worldPos = curRo + curRd * tExit;
                hit.geomNormal = normalize(hit.worldPos - inCenter);
                hit.materialId = inS.materialId;
                hit.sphereIdx = insideSph;
                hit.isBoxEnv = false;
            }
        }
        else
        {
            hit = traceCausticHit4(curRo, curRd, 2e-4f, 100.0f);
        }

        if (insideMat >= 0)
        {
            float3 col = clamp(gMaterials[uint(insideMat)].color, 1e-4f, 1.0f);
            float transMono = evalSpectralMono(gSpectralLut, gLinearSamp, col, lambdaNm);
            photonFlux *= pow(clamp(transMono, 1e-4f, 1.0f), hit.t);
        }

        if (!hit.hit || hit.isBoxEnv) break;
        if (bounce == 0u && hit.sphereIdx != int(chosenDielec)) break;

        GpuMaterial mat = gMaterials[hit.materialId];
        if (mat.type == MAT_DIELECTRIC)
        {
            bool entering = (hit.sphereIdx >= 0) ? (insideSph != hit.sphereIdx) : (dot(curRd, hit.geomNormal) < 0.0f);
            float3 n = entering ? hit.geomNormal : -hit.geomNormal;
            float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);
            float dispIor = dispersionIor(mat.specularity, lambdaNm, dispersionStrength);
            float nratio = entering ? (1.0f / dispIor) : dispIor;

            float refl, cos2;
            bool tir;
            evalDielectricFresnel(cos1, nratio, refl, cos2, tir);

            if (tir || rand01(seed) < refl)
            {
                curRo = hit.worldPos + n * 2e-4f;
                curRd = normalize(reflect(curRd, n));
            }
            else
            {
                curRd = normalize(nratio * curRd + (nratio * cos1 - cos2) * n);
                curRo = hit.worldPos - n * 2e-4f;
                didRefract = true;
                if (entering)
                {
                    insideMat = int(hit.materialId);
                    insideSph = hit.sphereIdx;
                }
                else
                {
                    insideMat = -1;
                    insideSph = -1;
                }
            }
            continue;
        }

        if (didRefract && mat.texture == TEX_MARBLE && hit.geomNormal.y > 0.7f &&
            hit.worldPos.y > -0.10f && hit.worldPos.y < 0.15f &&
            abs(hit.worldPos.x) < 4.0f && abs(hit.worldPos.z) < 4.0f)
        {
            float3 xyz = wavelengthToCieXyzWeight(lambdaNm) * photonFlux;
            splatCausticAtomicFloat(hit.worldPos, xyz, mapSize);
        }
        break;
    }
}

[shader("closesthit")]
void chTier4CausticMain(inout CausticPayload pl, BuiltInTriangleIntersectionAttributes attr)
{
    if (InstanceID() == 3u)
    {
        uint cid = GetClusterID();
        uint triIdx = gClasClusterTriBase[cid] + PrimitiveIndex();
        GpuVertex v0 = gClasVertices[gClasTriVertIndices[triIdx * 3u + 0u]];
        GpuVertex v1 = gClasVertices[gClasTriVertIndices[triIdx * 3u + 1u]];
        GpuVertex v2 = gClasVertices[gClasTriVertIndices[triIdx * 3u + 2u]];
        float b0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
        pl.geomNormal = normalize(v0.normal * b0 + v1.normal * attr.barycentrics.x + v2.normal * attr.barycentrics.y);
        pl.materialId = v0.materialId;
        pl.isBoxEnv = (v0.objectFlags & 1u);
    }
    else
    {
        GpuVertex v0 = gTriVertices[gTriIndices[PrimitiveIndex() * 3u + 0u]];
        pl.geomNormal = normalize(v0.normal);
        pl.materialId = v0.materialId;
        pl.isBoxEnv = (v0.objectFlags & 1u);
    }
}

[shader("miss")]
void msTier4Caustic(inout CausticPayload pl) {}
