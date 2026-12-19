#include "../common/rad_common.slang"
#include "../common/spectral_common.slang"
#include "../common/nrc_common.slang"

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

// Phase 5 Tier 3 bindings (Spectral LUT + Caustics + CLAS + CoopVec NRC)
[[vk::binding(25, 0)]] Texture3D<float4> gSpectralLut;
[[vk::binding(26, 0)]] Texture2D<float4> gCausticMap;
[[vk::binding(27, 0)]] StructuredBuffer<GpuVertex> gClasVertices;
[[vk::binding(28, 0)]] StructuredBuffer<uint> gClasClusterTriBase;
[[vk::binding(29, 0)]] StructuredBuffer<uint> gClasTriVertIndices;
[[vk::binding(30, 0)]] ByteAddressBuffer gNrcInferWeights;
[[vk::binding(31, 0)]] RWStructuredBuffer<NrcTrainSample> gNrcSamples;
[[vk::binding(32, 0)]] RWStructuredBuffer<NrcCounters> gNrcCounters;
[[vk::binding(33, 0)]] RWTexture2D<float> gOutNdcDepth;

struct Tier3Push
{
    uint4 nrcWeightOffsets;
    uint4 nrcBiasOffsets;
    uint tier3Flags; // bit0=CLAS, bit1=Caustics, bit2=NRC, bit3=Spectral, bit4=ShowClusterDebug
    uint nrcReadySteps;
    float dispersionStrength;
    float causticIntensity;
};
[[vk::push_constant]] ConstantBuffer<Tier3Push> pc;

struct PathPayload
{
    float3 geomNormal;
    uint materialId;
    uint isBoxEnv;
    uint clusterId;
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
    uint clusterId;
};

float luminanceRad3(float3 c)
{
    return max(0.0f, 0.2651f * c.r + 0.6701f * c.g + 0.0648f * c.b);
}

float3 lssNormal3(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    return normalize(p - lerp(p0, p1, u));
}

HitObject traceRayHitObj3(float3 origin, float3 dir, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    PathPayload pl;
    pl.geomNormal = float3(0, 1, 0);
    pl.materialId = 0;
    pl.isBoxEnv = 0;
    pl.clusterId = 0xFFFFFFFFu;
    return HitObject::TraceRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, pl);
}

HitInfo hitObjectToInfo3(HitObject ho, float3 origin, float3 dir, float tMax, bool resolveClas)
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
    info.clusterId = 0xFFFFFFFFu;

    if (!info.hit) return info;

    info.t = ho.GetRayDesc().TMax;
    info.worldPos = origin + dir * info.t;

    if (ho.IsLssHit())
    {
        uint geomIdx = ho.GetGeometryIndex();
        uint primIdx = ho.GetPrimitiveIndex();
        uint segIdx = (geomIdx == 0u) ? primIdx : (gParams.genwormLssCount + primIdx);
        float2x4 ends = ho.GetLssPositionsAndRadii();
        info.geomNormal = lssNormal3(info.worldPos, ends[0].xyz, ends[0].w, ends[1].xyz, ends[1].w);
        info.materialId = gLssSegments[segIdx].materialId;
        info.isLss = true;
    }
    else if (ho.IsSphereHit())
    {
        uint primIdx = ho.GetPrimitiveIndex();
        float4 sp = ho.GetSpherePositionAndRadius();
        info.geomNormal = normalize(info.worldPos - sp.xyz);
        info.materialId = gSpheres[primIdx].materialId;
        info.sphereIdx = int(primIdx);
    }
    else if (ho.GetInstanceID() == 3u)
    {
        PathPayload pl;
        pl.geomNormal = float3(0, 1, 0);
        pl.materialId = 0;
        pl.isBoxEnv = 0;
        pl.clusterId = 0;
        HitObject::Invoke(gScene, ho, pl);
        info.geomNormal = normalize(pl.geomNormal);
        info.materialId = pl.materialId;
        info.isBoxEnv = (pl.isBoxEnv != 0u);
        info.clusterId = pl.clusterId;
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

HitInfo traceSceneHit3(float3 origin, float3 dir, float tMin, float tMax, bool resolveClas)
{
    HitObject ho = traceRayHitObj3(origin, dir, tMin, tMax);
    return hitObjectToInfo3(ho, origin, dir, tMax, resolveClas);
}

float raySphereExitT3(float3 ro, float3 rd, float3 center, float radius)
{
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = max(0.0f, b * b - c);
    return max(1e-5f, -b + sqrt(disc));
}

bool isOccludedBeforeBoxEnv3(float3 origin, float3 dir, float tMin, bool resolveClas)
{
    HitInfo h = traceSceneHit3(origin, dir, tMin, 2000.0f, resolveClas);
    return h.hit && !h.isBoxEnv;
}

float3 sampleProbeShowcase3(float3 coordOrDir)
{
    return gProbeShowcase.SampleLevel(gMipSamp, angmapUvTopDown(coordOrDir), 0.0f).rgb;
}

float envPdfSolidAngle3(float3 dir)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    float2 uv = angmapUvTopDown(dir);
    int px = clamp(int(uv.x * float(pw)), 0, int(pw) - 1);
    int py = clamp(int(uv.y * float(ph)), 0, int(ph) - 1);
    return gProbeAlias[uint(py) * pw + uint(px)].pdf;
}

float3 sampleEnvImportanceDir3(inout uint seed, out float pdf)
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
    float3 d = probeUvTopDownToDir(uv, ok);
    if (!ok)
    {
        float2 centerUv = float2((float(px) + 0.5f) / float(pw), (float(py) + 0.5f) / float(ph));
        d = probeUvTopDownToDir(centerUv, ok);
    }
    pdf = max(1e-7f, gProbeAlias[chosen].pdf);
    return d;
}

float3 sampleWardGlossyDir3(float3 rd, float3 n, float roughness, inout uint seed, out float weight)
{
    if (roughness <= 1e-4f)
    {
        weight = 1.0f;
        return normalize(reflect(rd, n));
    }
    float alpha2 = roughness * roughness;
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

uint computeSerKey3(HitObject ho, HitInfo hit)
{
    if (!hit.hit || hit.isBoxEnv) return 0u;
    GpuMaterial mat = gMaterials[hit.materialId];
    uint cls = (mat.type == MAT_DIELECTRIC) ? 3u : ((mat.type == MAT_METAL) ? 2u : 1u);
    uint primKind = ho.IsSphereHit() ? 3u : (ho.IsLssHit() ? 2u : 1u);
    return (cls << 8) | ((hit.materialId & 0x3Fu) << 2) | primKind;
}

bool isPedestalTopSurface3(GpuMaterial mat, HitInfo h)
{
    return (mat.texture == TEX_MARBLE) && (h.geomNormal.y > 0.7f) &&
           (h.worldPos.y > -0.10f) && (h.worldPos.y < 0.15f) &&
           (abs(h.worldPos.x) < 3.98f) && (abs(h.worldPos.z) < 3.98f);
}

float3 samplePedestalCaustic(float3 worldPos)
{
    if (abs(worldPos.x) >= 3.98f || abs(worldPos.z) >= 3.98f || worldPos.y <= -0.10f || worldPos.y >= 0.15f)
        return float3(0.0f, 0.0f, 0.0f);
    float2 uv = (worldPos.xz + 4.0f) / 8.0f;
    return gCausticMap.SampleLevel(gLinearSamp, uv, 0.0f).rgb * pc.causticIntensity;
}

float3 convertSpectral(float4 specVal, float4 lambdas, bool enableSpectral)
{
    if (!enableSpectral) return float3(specVal.x, specVal.y, specVal.z);
    return heroToLinearRec709(specVal, lambdas);
}

float4 mulSpectralRgb(float4 curSpec, float3 linRgb, float4 lambdas, bool enableSpectral)
{
    if (!enableSpectral) return float4(curSpec.xyz * linRgb, 0.0f);
    float4 sp = evalSpectralHero(gSpectralLut, gLinearSamp, linRgb, lambdas);
    return curSpec * sp;
}

// Lift diffuse albedo and env radiance separately so NEE matches BSDF spectral transport
float4 evalSpectralNee3(float4 curSpec, float3 diffWeight, float3 envRad, float scalarFactor, float4 lambdas, bool enableSpectral)
{
    if (!enableSpectral) return float4(curSpec.xyz * diffWeight * envRad * scalarFactor, 0.0f);
    float4 sDiff = evalSpectralHero(gSpectralLut, gLinearSamp, diffWeight, lambdas);
    float4 sEnv  = evalSpectralHero(gSpectralLut, gLinearSamp, envRad, lambdas);
    return curSpec * sDiff * sEnv * scalarFactor;
}

[shader("raygeneration")]
void rgTier3Neural()
{
    uint2 pix = DispatchRaysIndex().xy;
    if (pix.x >= gParams.width || pix.y >= gParams.height) return;

    bool enableSer = (gParams.showcaseFlags & 1u) != 0u;
    bool enableRestir = (gParams.showcaseFlags & 2u) != 0u;
    bool enableVirtualMv = (gParams.showcaseFlags & 4u) != 0u;
    bool temporalReset = (gParams.showcaseFlags & 16u) != 0u;
    bool accumStatic = (gParams.showcaseFlags & 32u) != 0u;

    bool enableClas = (pc.tier3Flags & 1u) != 0u;
    bool enableCaustics = (pc.tier3Flags & 2u) != 0u;
    bool enableNrc = (pc.tier3Flags & 4u) != 0u;
    bool enableSpectral = (pc.tier3Flags & 8u) != 0u;

    uint pixIdx = pix.y * gParams.width + pix.x;
    uint seed = pcgHash(pix.x * 1973u ^ pix.y * 9277u ^ gParams.showcaseTemporalId * 26699u ^ gParams.frameIndex * 104729u);

    float3 ro, rd;
    float2 jitter = gParams.jitterNearFar.xy;
    computeRadianceRayOffset(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, jitter, ro, rd);

    float3 roUnjit, rdUnjit;
    computeRadianceRay(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, roUnjit, rdUnjit);

    // Primary Ray Trace + Blackwell SER Thread Reordering (including CLAS Invoke)
    HitObject primaryHo = traceRayHitObj3(ro, rd, 1e-4f, 2000.0f);
    HitInfo hit = hitObjectToInfo3(primaryHo, ro, rd, 2000.0f, enableClas);
    if (enableSer)
    {
        uint serKey = computeSerKey3(primaryHo, hit);
        ReorderThread(primaryHo, serKey, 10u);
    }

    float2 curUv = (float2(pix) + 0.5f) * gParams.invRenderSize;

    // Sky / Miss / BoxEnv Primary Pixel
    if (!hit.hit || hit.isBoxEnv)
    {
        float3 envPt = hit.hit ? hit.worldPos : intersectBoxEnvPoint(ro, rd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
        float3 envRad = sampleProbeShowcase3(envPt);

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
            outL = lerp(gOutColorNoisy[pix].rgb, envRad, 1.0f / float(gParams.accumCount + 1u));
        }
        gOutColorNoisy[pix] = float4(outL, 1.0f);
        return;
    }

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

    float2 curJitUv = (float2(pix) + 0.5f + jitter) * gParams.invRenderSize;
    float2 surfPrevUv;
    float surfPrevZ;
    bool okSurfPrev = projectWorldToUv(hit.worldPos, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, surfPrevUv, surfPrevZ);
    float2 surfMv = okSurfPrev ? (surfPrevUv - curJitUv) : float2(0.0f, 0.0f);
    float2 finalMv = surfMv;
    float firstSpecHitDist = hit.t;

    if (enableVirtualMv && (pMat.type == MAT_METAL || pMat.specularity >= 0.03f))
    {
        float3 specDir = normalize(reflect(rdUnjit, pNorm));
        HitInfo sh = traceSceneHit3(hit.worldPos + pNorm * 2e-4f, specDir, 2e-4f, 2000.0f, enableClas);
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
                finalMv = lerp(surfMv, virtPrevUv - curUv, virtWeight);
            }
        }
    }

    gOutAlbedo[pix] = float4(gDiffAlbedo, 1.0f);
    gOutSpecAlbedo[pix] = float4(gSpecAlbedo, 1.0f);
    gOutNormalRoughness[pix] = float4(pNorm, gRough);
    gOutLinearDepth[pix] = encodeDlssDepth(pViewZ, gParams.jitterNearFar, gParams.showcaseFlags);
    gOutNdcDepth[pix] = encodeDlssDepth(pViewZ, gParams.jitterNearFar, gParams.showcaseFlags | 64u);
    gOutMotionVectors[pix] = finalMv;
    gOutSpecHitDist[pix] = firstSpecHitDist;
    gOutReactiveMask[pix] = reactiveMask;
    gCurNormalDepth[pix] = float4(pNorm, pViewZ);

    // Hero Wavelength Sampling initialization (Wilkie et al. 2014):
    // lambdas.x is uniform on [380, 780] nm; companions shifted stratified by 100 nm.
    float uHero = rand01(seed);
    float l0 = kSpecLambdaMin + kSpecSpan * uHero;
    float4 lambdas = float4(
        l0,
        kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 100.0f, kSpecSpan),
        kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 200.0f, kSpecSpan),
        kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 300.0f, kSpecSpan));
    float4 specThroughput = float4(1.0f, 1.0f, 1.0f, 1.0f);
    bool heroDispersed = false;

    float3 L = float3(0.0f, 0.0f, 0.0f);
    int insideDielectricMat = -1;
    int insideSphereIdx = -1;
    float3 curRo = ro;
    float3 curRd = rd;
    HitInfo curHit = hit;
    bool prevWasSpecularOrPrimary = true;
    bool skipBoxEnvDirect = false;
    bool prevFromPedestalDiffuse = false;
    bool pathIsPedestalCaustic = false;
    float prevBsdfPdf = 0.0f;

    // Self-supervised CoopVec NRC training trace selection scaled dynamically across full viewport
    uint totalPx = max(1u, gParams.width * gParams.height);
    uint trainStride = max(64u, (totalPx + kNrcMaxSamples - 1u) / kNrcMaxSamples);
    uint trainTile = pixIdx / trainStride;
    uint tilePick = pcgHash(trainTile ^ (gParams.showcaseTemporalId * 2654435761u)) % trainStride;
    bool isTrainingPixel = enableNrc && ((pixIdx - trainTile * trainStride) == tilePick);
    bool trainRecorded = false;
    bool trainSuffixActive = false;
    NrcTrainSample trainSample;
    trainSample.valid = 0u;
    float4 trainSuffixTp = float4(1.0f, 1.0f, 1.0f, 1.0f);
    float3 trainSuffixL = float3(0.0f, 0.0f, 0.0f);

    uint nrcWOff[3] = { pc.nrcWeightOffsets.x, pc.nrcWeightOffsets.y, pc.nrcWeightOffsets.z };
    uint nrcBOff[3] = { pc.nrcBiasOffsets.x, pc.nrcBiasOffsets.y, pc.nrcBiasOffsets.z };

    for (uint bounce = 0u; bounce <= gParams.maxBounces + 1u; ++bounce)
    {
        if (bounce > 0u)
        {
            if (insideSphereIdx >= 0)
            {
                GpuSphereMeta inSph = gSpheres[uint(insideSphereIdx)];
                float tExit = raySphereExitT3(curRo, curRd, inSph.center, inSph.radius);
                HitInfo inner = traceSceneHit3(curRo, curRd, 2e-4f, max(3e-4f, tExit - 1e-4f), enableClas);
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
                    curHit.clusterId = 0xFFFFFFFFu;
                }
            }
            else
            {
                HitObject secHo = traceRayHitObj3(curRo, curRd, 2e-4f, 2000.0f);
                curHit = hitObjectToInfo3(secHo, curRo, curRd, 2000.0f, enableClas);
                if (enableSer && bounce == 1u)
                {
                    ReorderThread(secHo, computeSerKey3(secHo, curHit), 10u);
                }
            }

            if (insideDielectricMat >= 0)
            {
                float3 trans = clamp(gMaterials[uint(insideDielectricMat)].color, 1e-4f, 1.0f);
                if (enableSpectral)
                {
                    float4 transSpec = evalSpectralHero(gSpectralLut, gLinearSamp, trans, lambdas);
                    float4 atten = pow(clamp(transSpec, 1e-4f, 1.0f), curHit.t);
                    specThroughput *= atten;
                    if (trainSuffixActive) trainSuffixTp *= atten;
                }
                else
                {
                    float3 atten = pow(trans, curHit.t);
                    specThroughput.xyz *= atten;
                    if (trainSuffixActive) trainSuffixTp.xyz *= atten;
                }
            }

            if (!curHit.hit || curHit.isBoxEnv)
            {
                // Suppress D(pedestal)->S_refract->env when photon caustic map is active to avoid double-counting
                if (!skipBoxEnvDirect && !(enableCaustics && pathIsPedestalCaustic))
                {
                    float3 envPos = curHit.hit ? curHit.worldPos : intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase3(envPos);
                    float misW = 1.0f;
                    if (!prevWasSpecularOrPrimary)
                    {
                        float pdfLight = envPdfSolidAngle3(curRd);
                        misW = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                    }
                    L += convertSpectral(mulSpectralRgb(specThroughput, envRad, lambdas, enableSpectral), lambdas, enableSpectral) * misW;
                    if (trainSuffixActive)
                    {
                        trainSuffixL += convertSpectral(mulSpectralRgb(trainSuffixTp, envRad, lambdas, enableSpectral), lambdas, enableSpectral) * misW;
                    }
                }
                break;
            }
            skipBoxEnvDirect = false;
        }

        GpuMaterial mat = gMaterials[curHit.materialId];
        if (mat.type == MAT_GLOW)
        {
            L += convertSpectral(mulSpectralRgb(specThroughput, mat.color, lambdas, enableSpectral), lambdas, enableSpectral);
            if (trainSuffixActive)
            {
                trainSuffixL += convertSpectral(mulSpectralRgb(trainSuffixTp, mat.color, lambdas, enableSpectral), lambdas, enableSpectral);
            }
            break;
        }

        if (mat.type == MAT_DIELECTRIC)
        {
            bool entering = (curHit.sphereIdx >= 0) ? (insideSphereIdx != curHit.sphereIdx) : (dot(curRd, curHit.geomNormal) < 0.0f);
            float3 n = entering ? curHit.geomNormal : -curHit.geomNormal;
            float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);

            // Hero wavelength Cauchy dispersion on glass refraction
            float dispIor = enableSpectral
                ? dispersionIor(mat.specularity, lambdas.x, pc.dispersionStrength)
                : mat.specularity;
            float nratio = entering ? (1.0f / dispIor) : dispIor;

            float refl, cos2;
            bool tir;
            evalDielectricFresnel(cos1, nratio, refl, cos2, tir);

            if (tir || rand01(seed) < refl)
            {
                if (enableSpectral && !heroDispersed)
                {
                    float pRefl0 = tir ? 1.0f : max(1e-4f, refl);
                    float4 fresScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                    [ForceUnroll]
                    for (int k = 1; k < 4; ++k)
                    {
                        float iorK = dispersionIor(mat.specularity, lambdas[k], pc.dispersionStrength);
                        float nrK = entering ? (1.0f / iorK) : iorK;
                        float rK, c2K;
                        bool tirK;
                        evalDielectricFresnel(cos1, nrK, rK, c2K, tirK);
                        float fK = tirK ? 1.0f : rK;
                        fresScale[k] = min(fK / pRefl0, 4.0f);
                    }
                    specThroughput *= fresScale;
                    if (trainSuffixActive) trainSuffixTp *= fresScale;
                }
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = normalize(reflect(curRd, n));
            }
            else
            {
                if (enableSpectral && !heroDispersed)
                {
                    // Chromatic wavelength divergence: collapse hero bundle to unbiased single hero lambda0
                    heroDispersed = true;
                    specThroughput = float4(specThroughput.x * 4.0f, 0.0f, 0.0f, 0.0f);
                    if (trainSuffixActive) trainSuffixTp = float4(trainSuffixTp.x * 4.0f, 0.0f, 0.0f, 0.0f);
                }
                if (prevFromPedestalDiffuse) pathIsPedestalCaustic = true;
                curRd = normalize(nratio * curRd + (nratio * cos1 - cos2) * n);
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

        float3 throughputRgb = convertSpectral(specThroughput, lambdas, enableSpectral);
        float roughVal = (mat.roughness > 0.0f) ? clamp(mat.roughness, 0.04f, 0.95f) : ((mat.specularity > 0.02f) ? 0.04f : 0.92f);
        float specFlag = (mat.type == MAT_METAL) ? 1.0f : 0.0f;

        // CoopVec Online NRC termination at diffuse indirect bounce >= 2 (non-training rays)
        if (enableNrc && bounce >= 2u && roughVal >= 0.20f && pc.nrcReadySteps >= 4u && !isTrainingPixel && !heroDispersed)
        {
            float3 nrcRad = evalNrcRadiance(
                gNrcInferWeights, nrcWOff, nrcBOff,
                curHit.worldPos, n, -curRd, diffWeight, specWeight, roughVal, specFlag);
            L += throughputRgb * nrcRad;
            break;
        }

        // Record self-supervised NRC training vertex at bounce >= 1 with independent suffix accumulator
        if (isTrainingPixel && !trainRecorded && bounce >= 1u && roughVal >= 0.20f && !heroDispersed)
        {
            trainRecorded = true;
            trainSuffixActive = true;
            trainSuffixTp = float4(1.0f, 1.0f, 1.0f, 1.0f);
            trainSuffixL = float3(0.0f, 0.0f, 0.0f);
            trainSample.worldPos = curHit.worldPos;
            trainSample.roughness = roughVal;
            trainSample.normal = n;
            trainSample.specFlag = specFlag;
            trainSample.viewDir = -curRd;
            trainSample.pad0 = 0.0f;
            trainSample.diffAlbedo = diffWeight;
            trainSample.pad1 = 0.0f;
            trainSample.specAlbedo = specWeight;
            trainSample.pad2 = 0.0f;
            trainSample.targetRad = float3(0, 0, 0);
            trainSample.valid = 1u;
        }

        // Dispersive Caustic Irradiance contribution strictly on marble pedestal top face
        bool onPedestalTop = isPedestalTopSurface3(mat, curHit);
        if (enableCaustics && onPedestalTop && any(diffWeight > 1e-5f))
        {
            float3 causticIrr = samplePedestalCaustic(curHit.worldPos);
            L += convertSpectral(evalSpectralNee3(specThroughput, diffWeight, causticIrr, kInvPi, lambdas, enableSpectral), lambdas, enableSpectral);
            if (trainSuffixActive)
            {
                trainSuffixL += convertSpectral(evalSpectralNee3(trainSuffixTp, diffWeight, causticIrr, kInvPi, lambdas, enableSpectral), lambdas, enableSpectral);
            }
        }

        // Direct Lighting: Spatiotemporal ReSTIR Env-DI on bounce == 0, MIS NEE on bounce > 0
        if (bounce == 0u && any(diffWeight > 1e-6f))
        {
            EnvReservoir res;
            res.sampleDir = float3(0, 1, 0);
            res.wSum = 0.0f; res.targetPdf = 0.0f; res.M = 0u; res.hitDist = 0.0f; res.pad = 0u;

            float wRawSum = 0.0f;
            float3 bestDir = float3(0, 1, 0);
            float bestTargetPdf = 0.0f;
            const uint M_cand = 4u;

            for (uint c = 0u; c < M_cand; ++c)
            {
                float pdfL;
                float3 candDir = sampleEnvImportanceDir3(seed, pdfL);
                float cosNL = max(0.0f, dot(n, candDir));
                float pHat = 0.0f;
                if (cosNL > 0.0f)
                {
                    float3 envHit = intersectBoxEnvPoint(curHit.worldPos, candDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    pHat = luminanceRad3(diffWeight * (cosNL * kInvPi) * sampleProbeShowcase3(envHit));
                }
                float wCand = pHat / max(1e-7f, pdfL);
                wRawSum += wCand;
                if (wRawSum > 0.0f && rand01(seed) * wRawSum <= wCand)
                {
                    bestDir = candDir;
                    bestTargetPdf = pHat;
                }
            }

            if (bestTargetPdf > 0.0f && isOccludedBeforeBoxEnv3(curHit.worldPos + n * 2e-4f, bestDir, 2e-4f, enableClas))
            {
                wRawSum = 0.0f;
                bestTargetPdf = 0.0f;
            }

            float W_comb = (bestTargetPdf > 1e-7f) ? (wRawSum / (float(M_cand) * bestTargetPdf)) : 0.0f;
            uint totalM = M_cand;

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
                    totalM += nbM;
                    if (nb.wSum <= 0.0f) continue;

                    float nbCos = max(0.0f, dot(n, nb.sampleDir));
                    float nbPHat = 0.0f;
                    if (nbCos > 0.0f && !isOccludedBeforeBoxEnv3(curHit.worldPos + n * 2e-4f, nb.sampleDir, 2e-4f, enableClas))
                    {
                        float3 envHit = intersectBoxEnvPoint(curHit.worldPos, nb.sampleDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        nbPHat = luminanceRad3(diffWeight * (nbCos * kInvPi) * sampleProbeShowcase3(envHit));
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

            W_comb = min(W_comb, 500.0f);
            res.sampleDir = bestDir; res.wSum = W_comb; res.targetPdf = bestTargetPdf; res.M = min(totalM, 24u);
            gCurReservoirs[pixIdx] = res;

            if (W_comb > 0.0f)
            {
                float cosNL = max(0.0f, dot(n, bestDir));
                float3 envHit = intersectBoxEnvPoint(curHit.worldPos, bestDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                float3 envRad = sampleProbeShowcase3(envHit);
                L += convertSpectral(evalSpectralNee3(specThroughput, diffWeight, envRad, (cosNL * kInvPi) * W_comb, lambdas, enableSpectral), lambdas, enableSpectral);
            }
        }
        else
        {
            if (bounce == 0u)
            {
                EnvReservoir emptyR;
                emptyR.sampleDir = float3(0, 1, 0); emptyR.wSum = 0.0f; emptyR.targetPdf = 0.0f; emptyR.M = 0u; emptyR.hitDist = 0.0f; emptyR.pad = 0u;
                gCurReservoirs[pixIdx] = emptyR;
            }

            if (insideDielectricMat < 0 && any(diffWeight > 1e-6f))
            {
                float pdfLight;
                float3 lightDir = sampleEnvImportanceDir3(seed, pdfLight);
                float cosNL = dot(n, lightDir);
                if (cosNL > 0.0f && !isOccludedBeforeBoxEnv3(curHit.worldPos + n * 2e-4f, lightDir, 2e-4f, enableClas))
                {
                    float3 envHit = intersectBoxEnvPoint(curHit.worldPos, lightDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase3(envHit);
                    float pdfBsdf = cosNL * kInvPi * (1.0f - specProb);
                    float wLight = (pdfLight * pdfLight) / max(1e-12f, pdfLight * pdfLight + pdfBsdf * pdfBsdf);
                    float factor = (cosNL * kInvPi) * (wLight / max(1e-7f, pdfLight));
                    L += convertSpectral(evalSpectralNee3(specThroughput, diffWeight, envRad, factor, lambdas, enableSpectral), lambdas, enableSpectral);
                    if (trainSuffixActive)
                    {
                        trainSuffixL += convertSpectral(evalSpectralNee3(trainSuffixTp, diffWeight, envRad, factor, lambdas, enableSpectral), lambdas, enableSpectral);
                    }
                }
            }
        }

        float xi = rand01(seed);
        if (xi < specProb && specProb > 1e-6f)
        {
            float wardW;
            float3 specDir = sampleWardGlossyDir3(curRd, n, mat.roughness, seed, wardW);
            if (wardW <= 1e-6f) break;
            float3 sMul = (specWeight / specProb) * wardW;
            specThroughput = mulSpectralRgb(specThroughput, sMul, lambdas, enableSpectral);
            if (trainSuffixActive) trainSuffixTp = mulSpectralRgb(trainSuffixTp, sMul, lambdas, enableSpectral);
            curRo = curHit.worldPos + n * 2e-4f;
            curRd = specDir;
            prevWasSpecularOrPrimary = true;
            skipBoxEnvDirect = false;
            prevFromPedestalDiffuse = false;
            pathIsPedestalCaustic = false;
        }
        else if ((1.0f - specProb) > 1e-6f)
        {
            float pdfDiff;
            float3 newDir = sampleCosineHemisphere(rand02(seed), n, pdfDiff);
            float3 dMul = diffWeight / (1.0f - specProb);
            specThroughput = mulSpectralRgb(specThroughput, dMul, lambdas, enableSpectral);
            if (trainSuffixActive) trainSuffixTp = mulSpectralRgb(trainSuffixTp, dMul, lambdas, enableSpectral);
            curRo = curHit.worldPos + n * 2e-4f;
            curRd = newDir;
            prevBsdfPdf = pdfDiff * (1.0f - specProb);
            skipBoxEnvDirect = (bounce == 0u);
            prevWasSpecularOrPrimary = (insideDielectricMat >= 0);
            prevFromPedestalDiffuse = onPedestalTop;
            pathIsPedestalCaustic = false;
        }
        else
        {
            break;
        }

        float maxT = max(max(specThroughput.x, specThroughput.y), max(specThroughput.z, specThroughput.w));
        if (bounce >= 2u)
        {
            float pSurv = clamp(maxT, 0.05f, 0.95f);
            if (rand01(seed) > pSurv) break;
            specThroughput /= pSurv;
            if (trainSuffixActive) trainSuffixTp /= pSurv;
        }
    }

    if (trainRecorded)
    {
        float3 suffixL = max(float3(0.0f, 0.0f, 0.0f), trainSuffixL);
        if (all(isfinite(suffixL)))
        {
            trainSample.targetRad = min(suffixL, float3(32.0f, 32.0f, 32.0f));
            uint slot;
            InterlockedAdd(gNrcCounters[0].sampleCount, 1u, slot);
            if (slot < kNrcMaxSamples)
            {
                gNrcSamples[slot] = trainSample;
            }
        }
    }

    float peakL = max(L.r, max(L.g, L.b));
    if (peakL > 64.0f) L *= (64.0f / peakL);

    float3 outL = L;
    if (accumStatic)
    {
        if (!temporalReset && gParams.accumCount > 0u)
        {
            outL = lerp(gOutColorNoisy[pix].rgb, L, 1.0f / float(gParams.accumCount + 1u));
        }
    }
    else
    {
        // Keep single-frame DLSS-RR inputs non-negative to avoid internal log/Reinhard instability
        outL = max(L, float3(0.0f, 0.0f, 0.0f));
    }
    gOutColorNoisy[pix] = float4(outL, 1.0f);
}

[shader("closesthit")]
void chTier3Main(inout PathPayload pl, BuiltInTriangleIntersectionAttributes attr)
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
        pl.clusterId = cid;
    }
    else
    {
        GpuVertex v0 = gTriVertices[gTriIndices[PrimitiveIndex() * 3u + 0u]];
        pl.geomNormal = normalize(v0.normal);
        pl.materialId = v0.materialId;
        pl.isBoxEnv = (v0.objectFlags & 1u);
        pl.clusterId = 0xFFFFFFFFu;
    }
}

[shader("miss")]
void msTier3Main(inout PathPayload pl) {}
