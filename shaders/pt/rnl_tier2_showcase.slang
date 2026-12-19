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

[[vk::binding(13, 0)]] RWTexture2D<float4> gOutColorNoisy;
[[vk::binding(14, 0)]] RWTexture2D<float4> gOutAlbedo;
[[vk::binding(15, 0)]] RWTexture2D<float4> gOutSpecAlbedo;
[[vk::binding(16, 0)]] RWTexture2D<float4> gOutNormalRoughness;
[[vk::binding(17, 0)]] RWTexture2D<float> gOutLinearDepth;
[[vk::binding(18, 0)]] RWTexture2D<float2> gOutMotionVectors;
[[vk::binding(19, 0)]] RWTexture2D<float> gOutSpecHitDist;
[[vk::binding(20, 0)]] RWTexture2D<float> gOutReactiveMask;
[[vk::binding(21, 0)]] RWStructuredBuffer<EnvReservoir> gCurReservoirs;
[[vk::binding(22, 0)]] StructuredBuffer<EnvReservoir> gPrevReservoirs;
[[vk::binding(23, 0)]] RWTexture2D<float4> gCurNormalDepth;
[[vk::binding(24, 0)]] Texture2D<float4> gPrevNormalDepth;
[[vk::binding(25, 0)]] RWTexture2D<float> gOutNdcDepth;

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
    bool isLss;
    bool isBoxEnv;
};

float luminanceRad(float3 c)
{
    return max(0.0f, 0.2651f * c.r + 0.6701f * c.g + 0.0648f * c.b);
}

float3 lssNormal(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    float3 c = lerp(p0, p1, u);
    return normalize(p - c);
}

HitInfo hitObjectToInfo(HitObject ho, float3 origin, float3 dir, float tMax)
{
    HitInfo info;
    info.hit = ho.IsHit();
    info.t = tMax;
    info.worldPos = origin;
    info.geomNormal = float3(0, 1, 0);
    info.materialId = 0;
    info.sphereIdx = -1;
    info.isLss = false;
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
        info.isLss = true;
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

HitObject traceRayHitObj(float3 origin, float3 dir, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    PathPayload pl;
    pl.dummy = 0;
    return HitObject::TraceRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, pl);
}

HitInfo traceSceneHit(float3 origin, float3 dir, float tMin, float tMax)
{
    HitObject ho = traceRayHitObj(origin, dir, tMin, tMax);
    return hitObjectToInfo(ho, origin, dir, tMax);
}

float raySphereExitT(float3 ro, float3 rd, float3 center, float radius)
{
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

float3 sampleProbeShowcase(float3 coordOrDir)
{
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

float3 sampleWardGlossyDir(float3 rd, float3 n, float roughness, inout uint seed, out float weight)
{
    if (roughness <= 1e-4f)
    {
        weight = 1.0f;
        return normalize(reflect(rd, n));
    }
    float alpha = roughness;
    float alpha2 = alpha * alpha;
    float2 u = rand02(seed);
    float phi = 2.0f * kPi * u.x;
    float tan2 = -alpha2 * log(max(1e-6f, 1.0f - u.y));
    float d = sqrt(max(0.0f, tan2));
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    float3 h = normalize(n + d * (cos(phi) * t + sin(phi) * b));
    float3 v = -rd;
    float vh = dot(v, h);
    float vn = max(1e-4f, dot(v, n));
    float3 refl = normalize(reflect(rd, h));
    float ln = dot(refl, n);
    if (vh <= 1e-5f || ln <= 1e-4f)
    {
        weight = 0.0f;
        return refl;
    }
    float hn = max(0.0f, dot(h, n));
    weight = clamp((vh * hn * hn * hn) / vn, 0.0f, 1.0f);
    return refl;
}

uint computeSerKey(HitObject ho, HitInfo hit)
{
    if (!hit.hit || hit.isBoxEnv) return 0u;
    GpuMaterial mat = gMaterials[hit.materialId];
    uint cls = (mat.type == MAT_DIELECTRIC) ? 3u : ((mat.type == MAT_METAL) ? 2u : 1u);
    uint primKind = ho.IsSphereHit() ? 3u : (ho.IsLssHit() ? 2u : 1u);
    return (cls << 8) | ((hit.materialId & 0x3Fu) << 2) | primKind;
}

[shader("raygeneration")]
void rgTier2Showcase()
{
    uint2 pix = DispatchRaysIndex().xy;
    if (pix.x >= gParams.width || pix.y >= gParams.height) return;

    bool enableSer = (gParams.showcaseFlags & 1u) != 0u;
    bool enableRestir = (gParams.showcaseFlags & 2u) != 0u;
    bool enableVirtualMv = (gParams.showcaseFlags & 4u) != 0u;
    bool temporalReset = (gParams.showcaseFlags & 16u) != 0u;
    bool accumStatic = (gParams.showcaseFlags & 32u) != 0u;

    uint pixIdx = pix.y * gParams.width + pix.x;
    uint seed = pcgHash(pix.x * 1973u ^ pix.y * 9277u ^ gParams.showcaseTemporalId * 26699u ^ gParams.frameIndex * 104729u);

    float3 ro, rd;
    float2 jitter = gParams.jitterNearFar.xy;
    computeRadianceRayOffset(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, jitter, ro, rd);

    float3 roUnjit, rdUnjit;
    computeRadianceRay(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, roUnjit, rdUnjit);

    // Primary Ray Trace + Blackwell SER Thread Reordering
    HitObject primaryHo = traceRayHitObj(ro, rd, 1e-4f, 2000.0f);
    HitInfo hit = hitObjectToInfo(primaryHo, ro, rd, 2000.0f);
    if (enableSer)
    {
        uint serKey = computeSerKey(primaryHo, hit);
        ReorderThread(primaryHo, serKey, 10u);
    }

    float2 curUv = (float2(pix) + 0.5f) * gParams.invRenderSize;

    // Sky / Miss / BoxEnv Primary Pixel
    if (!hit.hit || hit.isBoxEnv)
    {
        float3 envPt = hit.hit ? hit.worldPos : intersectBoxEnvPoint(ro, rd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
        float3 envRad = sampleProbeShowcase(envPt);

        float3 skyFarWorld = roUnjit + rdUnjit * 500.0f;
        float2 prevUv;
        float prevZ;
        bool okPrev = projectWorldToUv(skyFarWorld, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, prevUv, prevZ);
        float2 mv = okPrev ? (prevUv - curUv) : float2(0.0f, 0.0f);

        gOutAlbedo[pix] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        gOutSpecAlbedo[pix] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        gOutNormalRoughness[pix] = float4(0.0f, 0.0f, 1.0f, 1.0f);
        gOutLinearDepth[pix] = encodeDlssDepth(gParams.jitterNearFar.w, gParams.jitterNearFar, gParams.showcaseFlags);
        gOutNdcDepth[pix] = encodeDlssDepth(gParams.jitterNearFar.w, gParams.jitterNearFar, gParams.showcaseFlags | 64u);
        gOutMotionVectors[pix] = mv;
        gOutSpecHitDist[pix] = gParams.jitterNearFar.w;
        gOutReactiveMask[pix] = 0.0f;

        EnvReservoir emptyRes;
        emptyRes.sampleDir = float3(0, 1, 0);
        emptyRes.wSum = 0.0f;
        emptyRes.targetPdf = 0.0f;
        emptyRes.M = 0u;
        emptyRes.hitDist = 0.0f;
        emptyRes.pad = 0u;
        gCurReservoirs[pixIdx] = emptyRes;
        gCurNormalDepth[pix] = float4(0.0f, 0.0f, 1.0f, gParams.jitterNearFar.w);

        float3 outL = envRad;
        if (accumStatic && !temporalReset && gParams.accumCount > 0u)
        {
            float3 prev = gOutColorNoisy[pix].rgb;
            outL = lerp(prev, envRad, 1.0f / float(gParams.accumCount + 1u));
        }
        gOutColorNoisy[pix] = float4(outL, 1.0f);
        return;
    }

    // Primary surface G-Buffer extraction + analytic ray-cone footprint for marble SampleGrad
    GpuMaterial pMat = gMaterials[hit.materialId];
    float3 pNorm = (dot(rd, hit.geomNormal) < 0.0f) ? hit.geomNormal : -hit.geomNormal;
    float pDot = max(0.0f, dot(-rd, pNorm));
    float pViewZ = max(1e-3f, dot(hit.worldPos - gParams.camVp.xyz, gParams.camVdir.xyz));

    float3 primaryBaseCol = pMat.color;
    if (pMat.texture == TEX_MARBLE)
    {
        float3 dPdx = (hit.t / max(0.08f, pDot)) * (gParams.camHvec.xyz * gParams.invRenderSize.x);
        float3 dPdy = (hit.t / max(0.08f, pDot)) * (gParams.camVvec.xyz * gParams.invRenderSize.y);
        primaryBaseCol *= sampleMarbleShowcase(gMarbleTex, gMipSamp, hit.worldPos, dPdx, dPdy);
    }

    float3 gDiffAlbedo = float3(0.0f, 0.0f, 0.0f);
    float3 gSpecAlbedo = float3(0.0f, 0.0f, 0.0f);
    float gRough = clamp(pMat.roughness, 0.02f, 1.0f);
    float reactiveMask = 0.0f;

    if (pMat.type == MAT_DIELECTRIC)
    {
        float refl, cos2;
        bool tir;
        evalDielectricFresnel(pDot, 1.0f / pMat.specularity, refl, cos2, tir);
        gSpecAlbedo = float3(refl, refl, refl);
        gRough = 0.02f;
        reactiveMask = 0.90f;
    }
    else
    {
        float3 dw, sw;
        float sp;
        evalNormalBrdf(pMat, primaryBaseCol, pDot, true, dw, sw, sp);
        gDiffAlbedo = dw;
        gSpecAlbedo = sw;
        gRough = (pMat.roughness > 0.0f) ? clamp(pMat.roughness, 0.04f, 0.95f) : ((pMat.specularity > 0.02f) ? 0.04f : 0.92f);
    }

    // Specular probe / motion vector setup (subtract jittered current UV matching jittered hit.worldPos)
    float2 curJitUv = (float2(pix) + 0.5f + jitter) * gParams.invRenderSize;
    float2 surfPrevUv;
    float surfPrevZ;
    bool okSurfPrev = projectWorldToUv(hit.worldPos, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, surfPrevUv, surfPrevZ);
    float2 surfMv = okSurfPrev ? (surfPrevUv - curJitUv) : float2(0.0f, 0.0f);
    float2 finalMv = surfMv;
    float firstSpecHitDist = hit.t;

    // Alhambra Guarded Virtual Specular Motion Vectors on mirror / metal / glossy pedestal
    if (enableVirtualMv && (pMat.type == MAT_METAL || pMat.specularity >= 0.03f))
    {
        float3 specDir = normalize(reflect(rdUnjit, pNorm));
        HitInfo sh = traceSceneHit(hit.worldPos + pNorm * 2e-4f, specDir, 2e-4f, 2000.0f);
        float tSpec = (sh.hit && !sh.isBoxEnv) ? sh.t : min(180.0f, hit.t * 4.0f + 40.0f);
        firstSpecHitDist = hit.t + tSpec;

        if (pMat.type != MAT_DIELECTRIC)
        {
            float virtWeight = 1.0f;
            if (hit.sphereIdx >= 0)
            {
                float bOverR = sqrt(max(0.0f, 1.0f - pDot * pDot));
                float foldGuard = smoothstep(0.04f, 0.16f, abs(bOverR - 0.76376f));
                virtWeight = 0.35f * foldGuard;
                reactiveMask = max(reactiveMask, 0.35f * (1.0f - foldGuard));
            }
            else if (hit.isLss)
            {
                virtWeight = 0.0f;
            }

            float3 virtWorld = roUnjit + rdUnjit * (hit.t + min(tSpec, 150.0f));
            float2 virtPrevUv;
            float virtPrevZ;
            if (projectWorldToUv(virtWorld, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, virtPrevUv, virtPrevZ))
            {
                float2 mvVirt = virtPrevUv - curUv;
                finalMv = lerp(surfMv, mvVirt, virtWeight);
            }
        }
    }

    // Write G-Buffer outputs for DLSS-RR
    gOutAlbedo[pix] = float4(gDiffAlbedo, 1.0f);
    gOutSpecAlbedo[pix] = float4(gSpecAlbedo, 1.0f);
    gOutNormalRoughness[pix] = float4(pNorm, gRough);
    gOutLinearDepth[pix] = encodeDlssDepth(pViewZ, gParams.jitterNearFar, gParams.showcaseFlags);
    gOutNdcDepth[pix] = encodeDlssDepth(pViewZ, gParams.jitterNearFar, gParams.showcaseFlags | 64u);
    gOutMotionVectors[pix] = finalMv;
    gOutSpecHitDist[pix] = firstSpecHitDist;
    gOutReactiveMask[pix] = reactiveMask;
    gCurNormalDepth[pix] = float4(pNorm, pViewZ);

    // Path tracing accumulation
    float3 L = float3(0.0f, 0.0f, 0.0f);
    float3 throughput = float3(1.0f, 1.0f, 1.0f);
    int insideDielectricMat = -1;
    int insideSphereIdx = -1;

    float3 curRo = ro;
    float3 curRd = rd;
    HitInfo curHit = hit;
    bool prevWasSpecularOrPrimary = true;
    bool skipBoxEnvDirect = false;
    float prevBsdfPdf = 0.0f;

    for (uint bounce = 0u; bounce <= gParams.maxBounces; ++bounce)
    {
        if (bounce > 0u)
        {
            if (insideSphereIdx >= 0)
            {
                GpuSphereMeta inSph = gSpheres[uint(insideSphereIdx)];
                float tExit = raySphereExitT(curRo, curRd, inSph.center, inSph.radius);
                HitInfo inner = traceSceneHit(curRo, curRd, 2e-4f, max(3e-4f, tExit - 1e-4f));
                if (inner.hit && inner.sphereIdx != insideSphereIdx)
                {
                    curHit = inner;
                }
                else
                {
                    curHit.hit = true;
                    curHit.t = tExit;
                    curHit.worldPos = curRo + curRd * tExit;
                    curHit.geomNormal = normalize(curHit.worldPos - inSph.center);
                    curHit.materialId = inSph.materialId;
                    curHit.sphereIdx = insideSphereIdx;
                    curHit.isLss = false;
                    curHit.isBoxEnv = false;
                }
            }
            else
            {
                HitObject hoBounce = traceRayHitObj(curRo, curRd, 2e-4f, 2000.0f);
                curHit = hitObjectToInfo(hoBounce, curRo, curRd, 2000.0f);
                if (enableSer && bounce == 1u)
                {
                    ReorderThread(hoBounce, computeSerKey(hoBounce, curHit), 10u);
                }
            }

            if (!curHit.hit)
            {
                if (!skipBoxEnvDirect)
                {
                    float3 envPt = intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase(envPt);
                    if (prevWasSpecularOrPrimary)
                    {
                        L += throughput * envRad;
                    }
                    else
                    {
                        float pdfLight = envPdfSolidAngle(curRd);
                        float wBsdf = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                        L += throughput * envRad * wBsdf;
                    }
                }
                break;
            }

            if (insideDielectricMat >= 0)
            {
                float3 sigma = radianceExtinction(gMaterials[uint(insideDielectricMat)].color);
                throughput *= exp(-sigma * curHit.t);
            }

            if (curHit.isBoxEnv)
            {
                if (!skipBoxEnvDirect)
                {
                    float3 envRad = sampleProbeShowcase(curHit.worldPos);
                    if (prevWasSpecularOrPrimary)
                    {
                        L += throughput * envRad;
                    }
                    else
                    {
                        float pdfLight = envPdfSolidAngle(curRd);
                        float wBsdf = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                        L += throughput * envRad * wBsdf;
                    }
                }
                break;
            }
            skipBoxEnvDirect = false;
        }

        GpuMaterial mat = gMaterials[curHit.materialId];
        if (mat.type == MAT_GLOW)
        {
            L += throughput * mat.color;
            break;
        }

        if (mat.type == MAT_DIELECTRIC)
        {
            bool entering = (curHit.sphereIdx >= 0) ? (insideSphereIdx != curHit.sphereIdx) : (dot(curRd, curHit.geomNormal) < 0.0f);
            float3 n = entering ? curHit.geomNormal : -curHit.geomNormal;
            float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);
            float ior = mat.specularity;
            float nratio = entering ? (1.0f / ior) : ior;

            float refl, cos2;
            bool tir;
            evalDielectricFresnel(cos1, nratio, refl, cos2, tir);

            if (tir || rand01(seed) < refl)
            {
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = normalize(reflect(curRd, n));
            }
            else
            {
                float3 refrDir = nratio * curRd + (nratio * cos1 - cos2) * n;
                curRd = normalize(refrDir);
                curRo = curHit.worldPos - n * 2e-4f;
                if (entering)
                {
                    insideDielectricMat = int(curHit.materialId);
                    insideSphereIdx = curHit.sphereIdx;
                }
                else
                {
                    insideDielectricMat = -1;
                    insideSphereIdx = -1;
                }
            }
            prevWasSpecularOrPrimary = true;
            skipBoxEnvDirect = false;
            continue;
        }

        float3 baseColor = (bounce == 0u) ? primaryBaseCol : mat.color;
        if (bounce > 0u && mat.texture == TEX_MARBLE)
        {
            baseColor *= sampleMarbleRef(gMarbleTex, curHit.worldPos);
        }

        float3 n = (dot(curRd, curHit.geomNormal) < 0.0f) ? curHit.geomNormal : -curHit.geomNormal;
        float pdot = max(0.0f, dot(-curRd, n));

        float3 diffWeight, specWeight;
        float specProb;
        evalNormalBrdf(mat, baseColor, pdot, true, diffWeight, specWeight, specProb);

        // Primary bounce: Spatiotemporal ReSTIR Env-DI
        if (bounce == 0u && any(diffWeight > 1e-6f))
        {
            EnvReservoir res;
            res.sampleDir = float3(0, 1, 0);
            res.wSum = 0.0f;
            res.targetPdf = 0.0f;
            res.M = 0u;
            res.hitDist = 0.0f;
            res.pad = 0u;

            float wRawSum = 0.0f;
            float3 bestDir = float3(0, 1, 0);
            float bestTargetPdf = 0.0f;
            uint M_cand = 4u;

            for (uint c = 0u; c < M_cand; ++c)
            {
                float pdfL;
                float3 candDir = sampleEnvImportanceDir(seed, pdfL);
                float cosNL = max(0.0f, dot(n, candDir));
                float pHat = 0.0f;
                if (cosNL > 0.0f)
                {
                    float3 envHit = intersectBoxEnvPoint(curHit.worldPos, candDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase(envHit);
                    pHat = luminanceRad(diffWeight * (cosNL * kInvPi) * envRad);
                }
                float wCand = pHat / max(1e-7f, pdfL);
                wRawSum += wCand;
                if (wRawSum > 0.0f && rand01(seed) * wRawSum <= wCand)
                {
                    bestDir = candDir;
                    bestTargetPdf = pHat;
                }
            }

            if (bestTargetPdf > 0.0f && isOccludedBeforeBoxEnv(curHit.worldPos + n * 2e-4f, bestDir, 2e-4f))
            {
                wRawSum = 0.0f;
                bestTargetPdf = 0.0f;
            }

            float W_comb = (bestTargetPdf > 1e-7f) ? (wRawSum / (float(M_cand) * bestTargetPdf)) : 0.0f;
            uint totalM = M_cand;

            // Merge temporal & 2 jittered spatial-temporal neighbors from previous frame reservoirs
            if (enableRestir && !temporalReset)
            {
                float wStream = bestTargetPdf * W_comb * float(M_cand);

                int2 prevBasePx = int2(floor(surfPrevUv * float2(gParams.width, gParams.height)));
                for (int nbi = 0; nbi < 3; ++nbi)
                {
                    int2 off = int2(0, 0);
                    if (nbi > 0)
                    {
                        float2 rOff = (rand02(seed) * 2.0f - 1.0f) * 6.0f;
                        off = int2(int(round(rOff.x)), int(round(rOff.y)));
                    }
                    int2 nbPx = prevBasePx + off;
                    if (nbPx.x < 0 || nbPx.y < 0 || nbPx.x >= int(gParams.width) || nbPx.y >= int(gParams.height)) continue;

                    float4 prevND = gPrevNormalDepth.Load(int3(nbPx, 0));
                    if (dot(n, prevND.xyz) < 0.85f) continue;
                    if (abs(pViewZ - prevND.w) / max(0.1f, pViewZ) > 0.15f) continue;

                    uint nbIdx = uint(nbPx.y) * gParams.width + uint(nbPx.x);
                    EnvReservoir nb = gPrevReservoirs[nbIdx];
                    if (nb.M == 0u) continue;

                    uint nbM = min(nb.M, (nbi == 0) ? 20u : 8u);
                    // Always include neighbor's M even if its reservoir was occluded (prevents survivorship bias)
                    totalM += nbM;
                    if (nb.wSum <= 0.0f) continue;

                    float nbCos = max(0.0f, dot(n, nb.sampleDir));
                    float nbPHat = 0.0f;
                    // Test target visibility before merging so occluded neighbors never steal probability mass
                    if (nbCos > 0.0f && !isOccludedBeforeBoxEnv(curHit.worldPos + n * 2e-4f, nb.sampleDir, 2e-4f))
                    {
                        float3 envHit = intersectBoxEnvPoint(curHit.worldPos, nb.sampleDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        nbPHat = luminanceRad(diffWeight * (nbCos * kInvPi) * sampleProbeShowcase(envHit));
                    }
                    float nbWeight = nbPHat * nb.wSum * float(nbM);
                    wStream += nbWeight;
                    if (wStream > 0.0f && rand01(seed) * wStream <= nbWeight)
                    {
                        bestDir = nb.sampleDir;
                        bestTargetPdf = nbPHat;
                    }
                }

                W_comb = (bestTargetPdf > 1e-7f && totalM > 0u) ? (wStream / (float(totalM) * bestTargetPdf)) : 0.0f;
            }

            // Generous safety cap preserves median ~68.6 sr dark-sky weights while guarding degenerate PDFs
            W_comb = min(W_comb, 500.0f);
            res.sampleDir = bestDir;
            res.wSum = W_comb;
            res.targetPdf = bestTargetPdf;
            res.M = min(totalM, 24u);
            gCurReservoirs[pixIdx] = res;

            if (W_comb > 0.0f)
            {
                float cosNL = max(0.0f, dot(n, bestDir));
                float3 envHit = intersectBoxEnvPoint(curHit.worldPos, bestDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                L += throughput * diffWeight * (cosNL * kInvPi) * sampleProbeShowcase(envHit) * W_comb;
            }
        }
        else
        {
            if (bounce == 0u)
            {
                EnvReservoir emptyR;
                emptyR.sampleDir = float3(0, 1, 0);
                emptyR.wSum = 0.0f;
                emptyR.targetPdf = 0.0f;
                emptyR.M = 0u;
                emptyR.hitDist = 0.0f;
                emptyR.pad = 0u;
                gCurReservoirs[pixIdx] = emptyR;
            }

            // Standard NEE + MIS on secondary diffuse bounces
            if (insideDielectricMat < 0 && any(diffWeight > 1e-6f))
            {
                float pdfLight;
                float3 lightDir = sampleEnvImportanceDir(seed, pdfLight);
                float cosNL = dot(n, lightDir);
                if (cosNL > 0.0f && !isOccludedBeforeBoxEnv(curHit.worldPos + n * 2e-4f, lightDir, 2e-4f))
                {
                    float3 envHit = intersectBoxEnvPoint(curHit.worldPos, lightDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase(envHit);
                    float pdfBsdf = cosNL * kInvPi * (1.0f - specProb);
                    float wLight = (pdfLight * pdfLight) / max(1e-12f, pdfLight * pdfLight + pdfBsdf * pdfBsdf);
                    L += throughput * diffWeight * (cosNL * kInvPi) * envRad * (wLight / max(1e-7f, pdfLight));
                }
            }
        }

        // Next path vertex selection (roughness-aware glossy or cosine diffuse)
        float xi = rand01(seed);
        if (xi < specProb && specProb > 1e-6f)
        {
            float wardW;
            float3 specDir = sampleWardGlossyDir(curRd, n, mat.roughness, seed, wardW);
            if (wardW <= 1e-6f) break;
            throughput *= (specWeight / specProb) * wardW;
            curRo = curHit.worldPos + n * 2e-4f;
            curRd = specDir;
            prevWasSpecularOrPrimary = true;
            skipBoxEnvDirect = false;
        }
        else if ((1.0f - specProb) > 1e-6f)
        {
            float pdfDiff;
            float3 newDir = sampleCosineHemisphere(rand02(seed), n, pdfDiff);
            throughput *= (diffWeight / (1.0f - specProb));
            curRo = curHit.worldPos + n * 2e-4f;
            curRd = newDir;
            prevBsdfPdf = pdfDiff * (1.0f - specProb);
            // At bounce == 0, ReSTIR Env-DI already evaluates 100% of direct probe contribution on diffuse lobes.
            skipBoxEnvDirect = (bounce == 0u);
            prevWasSpecularOrPrimary = (insideDielectricMat >= 0);
        }
        else
        {
            break;
        }

        float maxT = max(throughput.r, max(throughput.g, throughput.b));
        if (bounce >= 2u)
        {
            float pSurv = clamp(maxT, 0.05f, 0.95f);
            if (rand01(seed) > pSurv) break;
            throughput /= pSurv;
        }
    }

    // Clamp extreme caustics/fireflies softly in Showcase single-frame mode only
    float peakL = max(L.r, max(L.g, L.b));
    if (peakL > 64.0f) L *= (64.0f / peakL);

    float3 outL = L;
    if (accumStatic && !temporalReset && gParams.accumCount > 0u)
    {
        float3 prev = gOutColorNoisy[pix].rgb;
        outL = lerp(prev, L, 1.0f / float(gParams.accumCount + 1u));
    }
    gOutColorNoisy[pix] = float4(outL, 1.0f);
}

[shader("miss")]
void missDummy(inout PathPayload) {}

[shader("closesthit")]
void chDummy(inout PathPayload, in BuiltInTriangleIntersectionAttributes) {}
