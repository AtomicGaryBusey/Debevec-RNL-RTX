#include "../common/rad_common.slang"
#include "../common/spectral_common.slang"
#include "../common/nrc_common.slang"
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

[[vk::binding(25, 0)]] Texture3D<float4> gSpectralLut;
[[vk::binding(26, 0)]] Texture2D<float4> gCausticMap;
[[vk::binding(27, 0)]] StructuredBuffer<GpuVertex> gClasDynVertices;
[[vk::binding(28, 0)]] StructuredBuffer<uint> gClasClusterTriBase;
[[vk::binding(29, 0)]] StructuredBuffer<uint> gClasTriVertIndices;
[[vk::binding(30, 0)]] ByteAddressBuffer gNrcInferWeightsFp16;
[[vk::binding(31, 0)]] RWStructuredBuffer<NrcTrainSample> gNrcSamples;
[[vk::binding(32, 0)]] RWStructuredBuffer<NrcCounters> gNrcCounters;

// Tier 4 bindings
[[vk::binding(33, 0)]] ByteAddressBuffer gNrcInferWeightsFp8;
[[vk::binding(34, 0)]] StructuredBuffer<uint> gStaticSphereMap;
[[vk::binding(35, 0)]] StructuredBuffer<uint> gHeroSphereMap;
[[vk::binding(36, 0)]] RWTexture2D<float> gOutNdcDepth;
[[vk::binding(37, 0)]] RWTexture2D<float> gOutAdaptMetric;
[[vk::binding(38, 0)]] ConstantBuffer<Tier4ExtraParams> gTier4;

struct PathPayload4
{
    float3 geomNormal;
    uint materialId;
    uint isBoxEnv;
    uint clusterId;
};

struct HitInfo4
{
    bool hit;
    float t;
    float3 worldPos;
    float3 geomNormal;
    uint materialId;
    int sphereIdx;
    bool isHeroSphere;
    bool isLss;
    bool isBoxEnv;
    uint clusterId;
};

float luminanceRad4(float3 c)
{
    return max(0.0f, 0.2651f * c.r + 0.6701f * c.g + 0.0648f * c.b);
}

float3 lssNormal4(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    return normalize(p - lerp(p0, p1, u));
}

float3 xformHeroAtTime(float3 p, float tRay)
{
    // Match VK_ACCELERATION_STRUCTURE_MOTION_INSTANCE_TYPE_MATRIX_MOTION_NV linear matrix interpolation
    float3 p0 = xformHeroPos4(p, gTier4.heroT.x, gTier4.heroT.y);
    float3 p1 = xformHeroPos4(p, gTier4.heroT.z, gTier4.heroT.w);
    return lerp(p0, p1, saturate(tRay));
}

bool isStaticCornerSphere(uint sphereIdx)
{
    uint cnt, str;
    gStaticSphereMap.GetDimensions(cnt, str);
    for (uint i = 0u; i < cnt; ++i)
    {
        if (gStaticSphereMap[i] == sphereIdx) return true;
    }
    return false;
}

float3 getSphereCenterAtTime(uint sphereIdx, float tRay)
{
    GpuSphereMeta sp = gSpheres[sphereIdx];
    if (isStaticCornerSphere(sphereIdx)) return sp.center;
    return xformHeroAtTime(sp.center, tRay);
}

HitObject traceRayHitObj4(float3 origin, float3 dir, float tMin, float tMax, float tRay)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    PathPayload4 pl;
    pl.geomNormal = float3(0, 1, 0);
    pl.materialId = 0;
    pl.isBoxEnv = 0;
    pl.clusterId = 0xFFFFFFFFu;
    if ((gTier4.nrcBiasOffsets.w & 128u) != 0u)
    {
        return HitObject::TraceMotionRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, tRay, pl);
    }
    return HitObject::TraceRay(gScene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, pl);
}

HitInfo4 hitObjectToInfo4(HitObject ho, float3 origin, float3 dir, float tMax, float tRay)
{
    HitInfo4 info;
    info.hit = ho.IsHit();
    info.t = tMax;
    info.worldPos = origin;
    info.geomNormal = float3(0, 1, 0);
    info.materialId = 0;
    info.sphereIdx = -1;
    info.isHeroSphere = false;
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
        info.geomNormal = lssNormal4(info.worldPos, ends[0].xyz, ends[0].w, ends[1].xyz, ends[1].w);
        info.materialId = gLssSegments[segIdx].materialId;
        info.isLss = true;
    }
    else if (ho.IsSphereHit())
    {
        uint primIdx = ho.GetPrimitiveIndex();
        uint instId = ho.GetInstanceID();
        uint realIdx = primIdx;
        if (instId == 1u) realIdx = gStaticSphereMap[primIdx];
        else if (instId == 4u)
        {
            realIdx = gHeroSphereMap[primIdx];
            info.isHeroSphere = true;
        }
        float3 wCenter = info.isHeroSphere
            ? xformHeroAtTime(gSpheres[realIdx].center, tRay)
            : gSpheres[realIdx].center;
        info.geomNormal = normalize(info.worldPos - wCenter);
        info.materialId = gSpheres[realIdx].materialId;
        info.sphereIdx = int(realIdx);
    }
    else if (ho.GetInstanceID() == 3u)
    {
        PathPayload4 pl;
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

HitInfo4 traceSceneHit4(float3 origin, float3 dir, float tMin, float tMax, float tRay)
{
    HitObject ho = traceRayHitObj4(origin, dir, tMin, tMax, tRay);
    return hitObjectToInfo4(ho, origin, dir, tMax, tRay);
}

float raySphereExitT4(float3 ro, float3 rd, float3 center, float radius)
{
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = max(0.0f, b * b - c);
    return max(1e-5f, -b + sqrt(disc));
}

bool isOccludedBeforeBoxEnv4(float3 origin, float3 dir, float tMin, float tRay)
{
    HitInfo4 h = traceSceneHit4(origin, dir, tMin, 2000.0f, tRay);
    return h.hit && !h.isBoxEnv;
}

float3 sampleProbeShowcase4(float3 coordOrDir)
{
    float3 dRot = rotY4(normalize(coordOrDir), -gTier4.optics.w);
    float3 rad = gProbeShowcase.SampleLevel(gMipSamp, angmapUvTopDown(dRot), 0.0f).rgb;
    float lum = luminanceRad4(rad);
    return rad * lerp(1.0f, gTier4.volEnv.x, smoothstep(4.0f, 16.0f, lum));
}

float envPdfSolidAngle4(float3 worldDir)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    float2 uv = angmapUvTopDown(rotY4(normalize(worldDir), -gTier4.optics.w));
    int px = clamp(int(uv.x * float(pw)), 0, int(pw) - 1);
    int py = clamp(int(uv.y * float(ph)), 0, int(ph) - 1);
    return gProbeAlias[uint(py) * pw + uint(px)].pdf;
}

float3 sampleEnvImportanceDir4(inout uint seed, out float pdf)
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

float3 sampleWardGlossyDir4(float3 rd, float3 n, float roughness, inout uint seed, out float weight)
{
    if (roughness <= 1e-4f)
    {
        weight = 1.0f;
        return normalize(reflect(rd, n));
    }
    float alpha2 = roughness * roughness;
    float2 u = rand02(seed);
    float phi = 2.0f * kPi * u.x;
    float d = sqrt(max(0.0f, -alpha2 * log(max(1e-6f, 1.0f - u.y))));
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

uint computeSerKey4(HitObject ho, HitInfo4 hit)
{
    if (!hit.hit || hit.isBoxEnv) return 0u;
    GpuMaterial mat = gMaterials[hit.materialId];
    uint cls = (mat.type == MAT_DIELECTRIC) ? 3u : ((mat.type == MAT_METAL) ? 2u : 1u);
    uint primKind = ho.IsSphereHit() ? (hit.isHeroSphere ? 4u : 3u) : (ho.IsLssHit() ? 2u : 1u);
    return (cls << 8) | ((hit.materialId & 0x3Fu) << 2) | primKind;
}

bool isPedestalTopSurface4(GpuMaterial mat, HitInfo4 h)
{
    return (mat.texture == TEX_MARBLE) && (h.geomNormal.y > 0.7f) &&
           (h.worldPos.y > -0.10f) && (h.worldPos.y < 0.15f) &&
           (abs(h.worldPos.x) < 3.98f) && (abs(h.worldPos.z) < 3.98f);
}

float3 samplePedestalCaustic4(float3 worldPos)
{
    if (abs(worldPos.x) >= 3.98f || abs(worldPos.z) >= 3.98f || worldPos.y <= -0.10f || worldPos.y >= 0.15f)
        return float3(0.0f, 0.0f, 0.0f);
    float2 uv = (worldPos.xz + 4.0f) / 8.0f;
    return gCausticMap.SampleLevel(gLinearSamp, uv, 0.0f).rgb * gTier4.optics.y;
}

float3 convertSpectral4(float4 specVal, float4 lambdas, bool enSpec)
{
    return enSpec ? heroToLinearRec709(specVal, lambdas) : float3(specVal.x, specVal.y, specVal.z);
}

float4 mulSpectralRgb4(float4 curSpec, float3 linRgb, float4 lambdas, bool enSpec)
{
    return enSpec ? (curSpec * evalSpectralHero(gSpectralLut, gLinearSamp, linRgb, lambdas))
                  : float4(curSpec.xyz * linRgb, 0.0f);
}

float4 evalSpectralNee4(float4 curSpec, float3 diffWeight, float3 envRad, float scalarFactor, float4 lambdas, bool enSpec)
{
    if (!enSpec) return float4(curSpec.xyz * diffWeight * envRad * scalarFactor, 0.0f);
    float4 sDiff = evalSpectralHero(gSpectralLut, gLinearSamp, diffWeight, lambdas);
    float4 sEnv  = evalSpectralHero(gSpectralLut, gLinearSamp, envRad, lambdas);
    return curSpec * sDiff * sEnv * scalarFactor;
}

float encodeNdcInvZ(float viewZ, float4 jitterNearFar)
{
    float nearP = max(1e-4f, jitterNearFar.z);
    float farP = max(nearP + 1.0f, jitterNearFar.w);
    float z = max(nearP, viewZ);
    return clamp((-nearP + (farP * nearP) / z) / (farP - nearP), 0.0f, 1.0f);
}

float henyeyGreenstein(float cosTheta, float g)
{
    float gc = clamp(g, -0.92f, 0.92f);
    float denom = max(1e-4f, 1.0f + gc * gc - 2.0f * gc * cosTheta);
    float ph = (1.0f - gc * gc) / (4.0f * kPi * denom * sqrt(denom));
    return min(ph, 6.0f);
}

void integrateEucalyptusMist(
    float3 ro,
    float3 rd,
    float maxDist,
    float fogDensity,
    float fogAnisotropy,
    float timeSec,
    float tRay,
    inout uint seed,
    out float3 outInScatter,
    out float outTransmittance)
{
    outInScatter = float3(0, 0, 0);
    outTransmittance = 1.0f;
    if (fogDensity <= 1e-4f) return;

    // Analytically intersect the fog cylinder (x^2 + z^2 <= 5.4^2, y in [-2.5, 6.0])
    // so distant camera frames (r up to 19.4) still march cleanly through the eucalyptus mist.
    float tMinCyl = 0.0f;
    float tMaxCyl = maxDist;
    const float kCylR = 5.4f;
    float aXZ = dot(rd.xz, rd.xz);
    if (aXZ > 1e-8f)
    {
        float bXZ = dot(ro.xz, rd.xz);
        float cXZ = dot(ro.xz, ro.xz) - kCylR * kCylR;
        float disc = bXZ * bXZ - aXZ * cXZ;
        if (disc <= 0.0f) return;
        float sq = sqrt(disc);
        tMinCyl = max(tMinCyl, (-bXZ - sq) / aXZ);
        tMaxCyl = min(tMaxCyl, (-bXZ + sq) / aXZ);
    }
    else if (dot(ro.xz, ro.xz) >= kCylR * kCylR)
    {
        return;
    }
    if (abs(rd.y) > 1e-6f)
    {
        float ty0 = (-2.5f - ro.y) / rd.y;
        float ty1 = (6.0f - ro.y) / rd.y;
        tMinCyl = max(tMinCyl, min(ty0, ty1));
        tMaxCyl = min(tMaxCyl, max(ty0, ty1));
    }
    else if (ro.y < -2.5f || ro.y > 6.0f)
    {
        return;
    }
    float traceDist = tMaxCyl - tMinCyl;
    if (traceDist <= 0.05f) return;

    const uint kSteps = 6u;
    float ds = traceDist / float(kSteps);
    float od = 0.0f;
    float jitterOff = rand01(seed);

    for (uint i = 0u; i < kSteps; ++i)
    {
        float tMid = tMinCyl + (float(i) + jitterOff) * ds;
        float3 p = ro + rd * tMid;

        float yFalloff = exp(-max(0.0f, p.y + 0.35f) * 0.62f);
        float radialMask = smoothstep(5.4f, 1.8f, length(p.xz));
        float wisp = 0.62f + 0.38f * sin(p.x * 1.35f + timeSec * 0.38f) * cos(p.z * 1.25f - timeSec * 0.32f) * sin(p.y * 1.9f + 0.4f);
        float sigma = fogDensity * yFalloff * radialMask * max(0.15f, wisp);

        od += sigma * ds;
        float stepTr = exp(-od);
        outTransmittance = stepTr;

        if (sigma > 1e-5f)
        {
            float pdfL;
            float3 lDir = sampleEnvImportanceDir4(seed, pdfL);
            if (!isOccludedBeforeBoxEnv4(p, lDir, 1e-3f, tRay))
            {
                float3 envRad = sampleProbeShowcase4(lDir);
                float phase = henyeyGreenstein(dot(rd, lDir), fogAnisotropy);
                // Warm-green eucalyptus scattering tint + forward shaft energy
                float3 scatterTint = float3(0.86f, 0.94f, 0.90f);
                outInScatter += scatterTint * envRad * (stepTr * sigma * phase * ds / max(1e-6f, pdfL));
            }
        }
    }
    float peakV = max(outInScatter.r, max(outInScatter.g, outInScatter.b));
    if (peakV > 24.0f) outInScatter *= (24.0f / peakV);
}

void computeCameraRayAtShutter(float2 pxPos, float2 jitter, float tShutter, out float3 ro, out float3 rd)
{
    float alpha = saturate(tShutter);
    RnlFrameParams interpP = gParams;
    interpP.camVp   = lerp(gParams.prevCamVp,   gParams.camVp,   alpha);
    interpP.camVdir = lerp(gParams.prevCamVdir, gParams.camVdir, alpha);
    interpP.camHvec = lerp(gParams.prevCamHvec, gParams.camHvec, alpha);
    interpP.camVvec = lerp(gParams.prevCamVvec, gParams.camVvec, alpha);
    float lvd = max(1e-6f, length(interpP.camVdir.xyz));
    interpP.camVdir.xyz /= lvd;
    computeRadianceRayOffset(interpP, pxPos.x, pxPos.y, jitter, ro, rd);
}

[shader("raygeneration")]
void rgTier4Ultra()
{
    uint2 pix = DispatchRaysIndex().xy;
    if (pix.x >= gParams.width || pix.y >= gParams.height) return;

    bool enableSer = (gParams.showcaseFlags & 1u) != 0u;
    bool enableRestir = (gParams.showcaseFlags & 2u) != 0u;
    bool enableVirtualMv = (gParams.showcaseFlags & 4u) != 0u;
    bool temporalReset = (gParams.showcaseFlags & 16u) != 0u;
    bool accumStatic = (gParams.showcaseFlags & 32u) != 0u;

    uint tier4Flags = gTier4.nrcBiasOffsets.w;
    uint nrcReadySteps = gTier4.nrcWeightOffsets.w;
    bool enMotion = (tier4Flags & 1u) != 0u;
    bool enCaustics = (tier4Flags & 2u) != 0u;
    bool enNrc = (tier4Flags & 4u) != 0u;
    bool enSpectral = (tier4Flags & 8u) != 0u;
    bool enFp8 = (tier4Flags & 16u) != 0u;
    bool enVol = (tier4Flags & 32u) != 0u;

    float dispersionStrength = gTier4.optics.x;
    float shutterSpeed = gTier4.optics.z;
    float fogDensity = enVol ? gTier4.volEnv.y : 0.0f;
    float fogAnisotropy = gTier4.volEnv.z;
    float timeSec = gTier4.volEnv.w;

    uint pixIdx = pix.y * gParams.width + pix.x;
    uint seed = pcgHash(pix.x * 1973u ^ pix.y * 9277u ^ gParams.showcaseTemporalId * 26699u ^ gParams.frameIndex * 104729u);

    float2 jitter = gParams.jitterNearFar.xy;
    float3 ro, rd, roUnjit, rdUnjit;
    computeRadianceRayOffset(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, jitter, ro, rd);
    computeRadianceRay(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, roUnjit, rdUnjit);

    // 1. Primary G-Buffer Ray at shutter close (tRay = 1.0) so DLSS-RR/DLSS-G inputs stay razor-locked
    HitObject gbHo = traceRayHitObj4(ro, rd, 1e-4f, 2000.0f, 1.0f);
    HitInfo4 gbHit = hitObjectToInfo4(gbHo, ro, rd, 2000.0f, 1.0f);
    if (enableSer && !enMotion)
    {
        ReorderThread(gbHo, computeSerKey4(gbHo, gbHit), 10u);
    }

    float2 curUv = (float2(pix) + 0.5f) * gParams.invRenderSize;

    // Emit crisp G-Buffers from t=1.0 hit
    float gViewZ = gParams.jitterNearFar.w;
    float3 gDiffAlbedo = float3(0, 0, 0);
    float3 gSpecAlbedo = float3(0, 0, 0);
    float3 gNorm = float3(0, 0, 1);
    float gRough = 1.0f;
    float2 finalMv = float2(0, 0);
    float firstSpecHitDist = gParams.jitterNearFar.w;
    float reactiveMask = 0.0f;
    float adaptScore = 0.0f;
    float3 gbPrevWorldPos = float3(0, 0, 0);

    if (!gbHit.hit || gbHit.isBoxEnv)
    {
        float3 skyFar = roUnjit + rdUnjit * 500.0f;
        float2 prevUv;
        float prevZ;
        if (projectWorldToUv(skyFar, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, prevUv, prevZ))
        {
            finalMv = prevUv - curUv;
        }
        gCurNormalDepth[pix] = float4(0, 0, 1, gViewZ);
        EnvReservoir er;
        er.sampleDir = float3(0, 1, 0); er.wSum = 0.0f; er.targetPdf = 0.0f; er.M = 0u; er.hitDist = 0.0f; er.pad = 0u;
        gCurReservoirs[pixIdx] = er;
    }
    else
    {
        GpuMaterial pMat = gMaterials[gbHit.materialId];
        gNorm = (dot(rd, gbHit.geomNormal) < 0.0f) ? gbHit.geomNormal : -gbHit.geomNormal;
        float pDot = max(0.0f, dot(-rd, gNorm));
        gViewZ = max(1e-3f, dot(gbHit.worldPos - gParams.camVp.xyz, gParams.camVdir.xyz));

        float3 pCol = pMat.color;
        if (pMat.texture == TEX_MARBLE)
        {
            float3 dPdx = (gbHit.t / max(0.08f, pDot)) * (gParams.camHvec.xyz * gParams.invRenderSize.x);
            float3 dPdy = (gbHit.t / max(0.08f, pDot)) * (gParams.camVvec.xyz * gParams.invRenderSize.y);
            pCol *= sampleMarbleShowcase(gMarbleTex, gMipSamp, gbHit.worldPos, dPdx, dPdy);
        }

        if (pMat.type == MAT_DIELECTRIC)
        {
            float refl, cos2;
            bool tir;
            evalDielectricFresnel(pDot, 1.0f / pMat.specularity, refl, cos2, tir);
            gSpecAlbedo = float3(refl, refl, refl);
            gRough = 0.02f;
            reactiveMask = 0.90f;
            adaptScore = 0.95f;
        }
        else
        {
            float sp;
            evalNormalBrdf(pMat, pCol, pDot, true, gDiffAlbedo, gSpecAlbedo, sp);
            gRough = (pMat.roughness > 0.0f) ? clamp(pMat.roughness, 0.04f, 0.95f) : ((pMat.specularity > 0.02f) ? 0.04f : 0.92f);
            if (enCaustics && isPedestalTopSurface4(pMat, gbHit) && length(samplePedestalCaustic4(gbHit.worldPos)) > 0.15f)
            {
                adaptScore = max(adaptScore, 0.65f);
                reactiveMask = max(reactiveMask, 0.25f);
            }
        }

        // Exact world point at previous frame for moving Hero Spheres (InstanceID == 4u)
        float3 prevWorldPos = gbHit.worldPos;
        if (gbHit.isHeroSphere)
        {
            float3 locPt = invXformHeroPos4(gbHit.worldPos, gTier4.heroT.z, gTier4.heroT.w);
            prevWorldPos = xformHeroPos4(locPt, gTier4.prevHero.x, gTier4.prevHero.y);
            reactiveMask = max(reactiveMask, 0.45f);
            adaptScore = max(adaptScore, 0.70f);
        }
        gbPrevWorldPos = prevWorldPos;

        float2 curJitUv = (float2(pix) + 0.5f + jitter) * gParams.invRenderSize;
        float2 surfPrevUv;
        float surfPrevZ;
        bool okPrev = projectWorldToUv(prevWorldPos, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, surfPrevUv, surfPrevZ);
        float2 surfMv = okPrev ? (surfPrevUv - curJitUv) : float2(0, 0);
        finalMv = surfMv;
        firstSpecHitDist = gbHit.t;

        if (enableVirtualMv && !gbHit.isHeroSphere && (pMat.type == MAT_METAL || pMat.specularity >= 0.03f))
        {
            float3 specDir = normalize(reflect(rdUnjit, gNorm));
            HitInfo4 sh = traceSceneHit4(gbHit.worldPos + gNorm * 2e-4f, specDir, 2e-4f, 2000.0f, 1.0f);
            float tSpec = (sh.hit && !sh.isBoxEnv) ? sh.t : min(180.0f, gbHit.t * 4.0f + 40.0f);
            firstSpecHitDist = gbHit.t + tSpec;
            if (pMat.type != MAT_DIELECTRIC)
            {
                float virtW = 1.0f;
                if (gbHit.sphereIdx >= 0)
                {
                    float bOverR = sqrt(max(0.0f, 1.0f - pDot * pDot));
                    float fg = smoothstep(0.04f, 0.16f, abs(bOverR - 0.76376f));
                    virtW = 0.35f * fg;
                    reactiveMask = max(reactiveMask, 0.35f * (1.0f - fg));
                }
                else if (gbHit.isLss)
                {
                    virtW = 0.0f;
                }
                float3 virtWorld = roUnjit + rdUnjit * (gbHit.t + min(tSpec, 150.0f));
                float2 vPrevUv;
                float vPrevZ;
                if (projectWorldToUv(virtWorld, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, vPrevUv, vPrevZ))
                {
                    finalMv = lerp(surfMv, vPrevUv - curUv, virtW);
                }
            }
        }
        gCurNormalDepth[pix] = float4(gNorm, gViewZ);
    }

    gOutAlbedo[pix] = float4(gDiffAlbedo, 1.0f);
    gOutSpecAlbedo[pix] = float4(gSpecAlbedo, 1.0f);
    gOutNormalRoughness[pix] = float4(gNorm, gRough);
    gOutLinearDepth[pix] = encodeDlssDepth(gViewZ, gParams.jitterNearFar, gParams.showcaseFlags);
    gOutNdcDepth[pix] = encodeNdcInvZ(gViewZ, gParams.jitterNearFar);
    gOutMotionVectors[pix] = finalMv;
    gOutSpecHitDist[pix] = firstSpecHitDist;

    // 2. Stochastic Hardware Motion Blur Beauty Ray (when Motion Blur enabled)
    float tRay = 1.0f;
    float3 bRo = ro;
    float3 bRd = rd;
    HitInfo4 hit = gbHit;

    if (enMotion && shutterSpeed > 0.01f)
    {
        // motionTlas already spans [T - dt*shutterSpeed, T] over tRay in [0, 1]
        float uShutter = rand01(seed);
        tRay = uShutter;
        float camShutterAlpha = lerp(saturate(1.0f - shutterSpeed), 1.0f, uShutter);
        computeCameraRayAtShutter(float2(pix) + 0.5f, jitter, camShutterAlpha, bRo, bRd);
        HitObject primaryHo = traceRayHitObj4(bRo, bRd, 1e-4f, 2000.0f, tRay);
        hit = hitObjectToInfo4(primaryHo, bRo, bRd, 2000.0f, tRay);
        if (enableSer)
        {
            ReorderThread(primaryHo, computeSerKey4(primaryHo, hit), 10u);
        }
        if (hit.isHeroSphere || (hit.hit != gbHit.hit) || distance(hit.worldPos, gbHit.worldPos) > 0.015f)
        {
            reactiveMask = max(reactiveMask, 0.85f);
            adaptScore = max(adaptScore, 0.85f);
        }
    }

    if (fogDensity > 1e-4f)
    {
        reactiveMask = max(reactiveMask, saturate(fogDensity * 1.4f));
    }
    gOutReactiveMask[pix] = reactiveMask;
    gOutAdaptMetric[pix] = adaptScore;

    // 3. Path Tracing with Hero Spectral Dispersion + Dynamic Caustics + FP8 CoopVec NRC
    float3 L = float3(0.0f, 0.0f, 0.0f);
    if (!hit.hit || hit.isBoxEnv)
    {
        EnvReservoir erMiss;
        erMiss.sampleDir = float3(0, 1, 0); erMiss.wSum = 0.0f; erMiss.targetPdf = 0.0f; erMiss.M = 0u; erMiss.hitDist = 0.0f; erMiss.pad = 0u;
        gCurReservoirs[pixIdx] = erMiss;
        float3 envPt = hit.hit ? hit.worldPos : intersectBoxEnvPoint(bRo, bRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
        L = sampleProbeShowcase4(envPt);
    }
    else
    {
        float uHero = rand01(seed);
        float l0 = kSpecLambdaMin + kSpecSpan * uHero;
        float4 lambdas = float4(
            l0,
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 100.0f, kSpecSpan),
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 200.0f, kSpecSpan),
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 300.0f, kSpecSpan));
        float4 specThroughput = float4(1.0f, 1.0f, 1.0f, 1.0f);
        bool heroDispersed = false;

        int insideDielectricMat = -1;
        int insideSphereIdx = -1;
        float3 curRo = bRo;
        float3 curRd = bRd;
        HitInfo4 curHit = hit;
        bool prevWasSpecularOrPrimary = true;
        bool skipBoxEnvDirect = false;
        bool prevFromPedestalDiffuse = false;
        bool pathIsPedestalCaustic = false;
        float prevBsdfPdf = 0.0f;

        uint totalPx = max(1u, gParams.width * gParams.height);
        uint trainStride = max(64u, (totalPx + kNrcMaxSamples - 1u) / kNrcMaxSamples);
        uint trainTile = pixIdx / trainStride;
        uint tilePick = pcgHash(trainTile ^ (gParams.showcaseTemporalId * 2654435761u)) % trainStride;
        bool isTrainingPixel = enNrc && ((pixIdx - trainTile * trainStride) == tilePick);
        bool trainRecorded = false;
        bool trainSuffixActive = false;
        NrcTrainSample trainSample;
        trainSample.valid = 0u;
        float4 trainSuffixTp = float4(1.0f, 1.0f, 1.0f, 1.0f);
        float3 trainSuffixL = float3(0.0f, 0.0f, 0.0f);

        uint fp16WOff[3] = { gTier4.nrcWeightOffsets.x, gTier4.nrcWeightOffsets.y, gTier4.nrcWeightOffsets.z };
        uint fp16BOff[3] = { gTier4.nrcBiasOffsets.x, gTier4.nrcBiasOffsets.y, gTier4.nrcBiasOffsets.z };
        uint fp8WOff[3]  = { gTier4.nrcFp8WeightOffsets.x, gTier4.nrcFp8WeightOffsets.y, gTier4.nrcFp8WeightOffsets.z };
        uint fp8BOff[3]  = { gTier4.nrcFp8BiasOffsets.x, gTier4.nrcFp8BiasOffsets.y, gTier4.nrcFp8BiasOffsets.z };

        for (uint bounce = 0u; bounce <= gParams.maxBounces + 1u; ++bounce)
        {
            if (bounce > 0u)
            {
                if (insideSphereIdx >= 0)
                {
                    GpuSphereMeta inSph = gSpheres[uint(insideSphereIdx)];
                    float3 inCtr = getSphereCenterAtTime(uint(insideSphereIdx), tRay);
                    float tExit = raySphereExitT4(curRo, curRd, inCtr, inSph.radius);
                    HitInfo4 inner = traceSceneHit4(curRo, curRd, 2e-4f, max(3e-4f, tExit - 1e-4f), tRay);
                    if (inner.hit && inner.sphereIdx != insideSphereIdx)
                    {
                        curHit = inner;
                    }
                    else
                    {
                        curHit.hit = true;
                        curHit.t = tExit;
                        curHit.worldPos = curRo + curRd * tExit;
                        curHit.geomNormal = normalize(curHit.worldPos - inCtr);
                        curHit.materialId = inSph.materialId;
                        curHit.sphereIdx = insideSphereIdx;
                        curHit.isHeroSphere = !isStaticCornerSphere(uint(insideSphereIdx));
                        curHit.isLss = false;
                        curHit.isBoxEnv = false;
                        curHit.clusterId = 0xFFFFFFFFu;
                    }
                }
                else
                {
                    HitObject secHo = traceRayHitObj4(curRo, curRd, 2e-4f, 2000.0f, tRay);
                    curHit = hitObjectToInfo4(secHo, curRo, curRd, 2000.0f, tRay);
                    if (enableSer && bounce == 1u)
                    {
                        ReorderThread(secHo, computeSerKey4(secHo, curHit), 10u);
                    }
                }

                if (insideDielectricMat >= 0)
                {
                    float3 trans = clamp(gMaterials[uint(insideDielectricMat)].color, 1e-4f, 1.0f);
                    if (enSpectral)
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
                    if (!skipBoxEnvDirect && !(enCaustics && pathIsPedestalCaustic))
                    {
                        float3 envPos = curHit.hit ? curHit.worldPos : intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envRad = sampleProbeShowcase4(envPos);
                        float misW = 1.0f;
                        if (!prevWasSpecularOrPrimary)
                        {
                            float pdfLight = envPdfSolidAngle4(curRd);
                            misW = (prevBsdfPdf * prevBsdfPdf) / max(1e-12f, prevBsdfPdf * prevBsdfPdf + pdfLight * pdfLight);
                        }
                        L += convertSpectral4(mulSpectralRgb4(specThroughput, envRad, lambdas, enSpectral), lambdas, enSpectral) * misW;
                        if (trainSuffixActive)
                        {
                            trainSuffixL += convertSpectral4(mulSpectralRgb4(trainSuffixTp, envRad, lambdas, enSpectral), lambdas, enSpectral) * misW;
                        }
                    }
                    break;
                }
                skipBoxEnvDirect = false;
            }

            GpuMaterial mat = gMaterials[curHit.materialId];
            if (mat.type == MAT_GLOW)
            {
                L += convertSpectral4(mulSpectralRgb4(specThroughput, mat.color, lambdas, enSpectral), lambdas, enSpectral);
                if (trainSuffixActive)
                {
                    trainSuffixL += convertSpectral4(mulSpectralRgb4(trainSuffixTp, mat.color, lambdas, enSpectral), lambdas, enSpectral);
                }
                break;
            }

            if (mat.type == MAT_DIELECTRIC)
            {
                bool entering = (curHit.sphereIdx >= 0) ? (insideSphereIdx != curHit.sphereIdx) : (dot(curRd, curHit.geomNormal) < 0.0f);
                float3 n = entering ? curHit.geomNormal : -curHit.geomNormal;
                float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);
                float dispIor = enSpectral ? dispersionIor(mat.specularity, lambdas.x, dispersionStrength) : mat.specularity;
                float nratio = entering ? (1.0f / dispIor) : dispIor;

                float refl, cos2;
                bool tir;
                evalDielectricFresnel(cos1, nratio, refl, cos2, tir);

                if (tir || rand01(seed) < refl)
                {
                    if (enSpectral && !heroDispersed)
                    {
                        float pRefl0 = tir ? 1.0f : max(1e-4f, refl);
                        float4 fresScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                        [ForceUnroll]
                        for (int k = 1; k < 4; ++k)
                        {
                            float iorK = dispersionIor(mat.specularity, lambdas[k], dispersionStrength);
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
                    if (enSpectral && !heroDispersed)
                    {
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

            float3 baseColor = mat.color;
            if (mat.texture == TEX_MARBLE)
            {
                if (bounce == 0u)
                {
                    float pd = max(0.08f, abs(dot(-curRd, curHit.geomNormal)));
                    float3 dPdx = (curHit.t / pd) * (gParams.camHvec.xyz * gParams.invRenderSize.x);
                    float3 dPdy = (curHit.t / pd) * (gParams.camVvec.xyz * gParams.invRenderSize.y);
                    baseColor *= sampleMarbleShowcase(gMarbleTex, gMipSamp, curHit.worldPos, dPdx, dPdy);
                }
                else
                {
                    baseColor *= sampleMarbleRef(gMarbleTex, curHit.worldPos);
                }
            }

            float3 n = (dot(curRd, curHit.geomNormal) < 0.0f) ? curHit.geomNormal : -curHit.geomNormal;
            float pdot = max(0.0f, dot(-curRd, n));
            float3 diffWeight, specWeight;
            float specProb;
            evalNormalBrdf(mat, baseColor, pdot, true, diffWeight, specWeight, specProb);

            float3 throughputRgb = convertSpectral4(specThroughput, lambdas, enSpectral);
            float roughVal = (mat.roughness > 0.0f) ? clamp(mat.roughness, 0.04f, 0.95f) : ((mat.specularity > 0.02f) ? 0.04f : 0.92f);
            float specFlag = (mat.type == MAT_METAL) ? 1.0f : 0.0f;

            if (enNrc && bounce >= 2u && roughVal >= 0.20f && nrcReadySteps >= 4u && !isTrainingPixel && !heroDispersed)
            {
                float3 nrcRad = enFp8
                    ? evalNrcRadianceFp8(gNrcInferWeightsFp8, fp8WOff, fp8BOff, curHit.worldPos, n, -curRd, diffWeight, specWeight, roughVal, specFlag)
                    : evalNrcRadiance(gNrcInferWeightsFp16, fp16WOff, fp16BOff, curHit.worldPos, n, -curRd, diffWeight, specWeight, roughVal, specFlag);
                L += throughputRgb * nrcRad;
                break;
            }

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

            bool onPedestalTop = isPedestalTopSurface4(mat, curHit);
            if (enCaustics && onPedestalTop && any(diffWeight > 1e-5f))
            {
                float3 causticIrr = samplePedestalCaustic4(curHit.worldPos);
                L += convertSpectral4(evalSpectralNee4(specThroughput, diffWeight, causticIrr, kInvPi, lambdas, enSpectral), lambdas, enSpectral);
                if (trainSuffixActive)
                {
                    trainSuffixL += convertSpectral4(evalSpectralNee4(trainSuffixTp, diffWeight, causticIrr, kInvPi, lambdas, enSpectral), lambdas, enSpectral);
                }
            }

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
                    float3 candDir = sampleEnvImportanceDir4(seed, pdfL);
                    float cosNL = max(0.0f, dot(n, candDir));
                    float pHat = 0.0f;
                    if (cosNL > 0.0f)
                    {
                        float3 envHit = intersectBoxEnvPoint(curHit.worldPos, candDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        pHat = luminanceRad4(diffWeight * (cosNL * kInvPi) * sampleProbeShowcase4(envHit));
                    }
                    float wCand = pHat / max(1e-7f, pdfL);
                    wRawSum += wCand;
                    if (wRawSum > 0.0f && rand01(seed) * wRawSum <= wCand)
                    {
                        bestDir = candDir;
                        bestTargetPdf = pHat;
                    }
                }

                if (bestTargetPdf > 0.0f && isOccludedBeforeBoxEnv4(curHit.worldPos + n * 2e-4f, bestDir, 2e-4f, tRay))
                {
                    wRawSum = 0.0f;
                    bestTargetPdf = 0.0f;
                }

                float W_comb = (bestTargetPdf > 1e-7f) ? (wRawSum / (float(M_cand) * bestTargetPdf)) : 0.0f;
                uint totalM = M_cand;

                if (enableRestir && !temporalReset && !enMotion)
                {
                    float2 prevUv;
                    float prevZ;
                    // Reproject gbPrevWorldPos (accounts for orbiting hero spheres) and floor() pixel coords
                    if (projectWorldToUv(gbPrevWorldPos, gParams.prevCamVp, gParams.prevCamVdir, gParams.prevCamHvec, gParams.prevCamVvec, prevUv, prevZ))
                    {
                        int2 prevPix = int2(floor(prevUv * float2(gParams.width, gParams.height)));
                        if (prevPix.x >= 0 && prevPix.y >= 0 && prevPix.x < int(gParams.width) && prevPix.y < int(gParams.height))
                        {
                            float4 pnd = gPrevNormalDepth.Load(int3(prevPix, 0));
                            float depthRel = abs(pnd.w - gViewZ) / max(0.25f, gViewZ);
                            if (dot(pnd.xyz, n) > 0.90f && depthRel < 0.08f)
                            {
                                EnvReservoir prevR = gPrevReservoirs[uint(prevPix.y) * gParams.width + uint(prevPix.x)];
                                if (prevR.M > 0u)
                                {
                                    uint clampedM = min(prevR.M, 20u);
                                    float wNew = bestTargetPdf * W_comb * float(M_cand);
                                    float wPrev = 0.0f;
                                    // Rotate previous sky sample direction by delta probe yaw so temporal reuse tracks sky rotation
                                    float3 prevDir = rotY4(prevR.sampleDir, gTier4.optics.w - gTier4.caustExtra.w);
                                    float prevHat = 0.0f;
                                    if (prevR.wSum > 0.0f)
                                    {
                                        float cosPrev = max(0.0f, dot(n, prevDir));
                                        if (cosPrev > 0.0f && !isOccludedBeforeBoxEnv4(curHit.worldPos + n * 2e-4f, prevDir, 2e-4f, tRay))
                                        {
                                            float3 envHitP = intersectBoxEnvPoint(curHit.worldPos, prevDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                                            prevHat = luminanceRad4(diffWeight * (cosPrev * kInvPi) * sampleProbeShowcase4(envHitP));
                                        }
                                        wPrev = prevHat * prevR.wSum * float(clampedM);
                                    }
                                    float wTotal = wNew + wPrev;
                                    // Always count clampedM even if prevR.wSum == 0 to avoid survivorship bias
                                    totalM = M_cand + clampedM;
                                    if (wTotal > 0.0f && rand01(seed) * wTotal <= wPrev)
                                    {
                                        bestDir = prevDir;
                                        bestTargetPdf = prevHat;
                                    }
                                    W_comb = (bestTargetPdf > 1e-7f) ? (wTotal / (float(totalM) * bestTargetPdf)) : 0.0f;
                                }
                            }
                        }
                    }
                }

                W_comb = min(W_comb, 500.0f);
                res.sampleDir = bestDir;
                res.wSum = W_comb;
                res.targetPdf = bestTargetPdf;
                res.M = min(totalM, 24u);
                gCurReservoirs[pixIdx] = res;

                if (bestTargetPdf > 0.0f && W_comb > 0.0f)
                {
                    float cosNL = max(0.0f, dot(n, bestDir));
                    float3 envHit = intersectBoxEnvPoint(curHit.worldPos, bestDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                    float3 envRad = sampleProbeShowcase4(envHit);
                    L += convertSpectral4(evalSpectralNee4(specThroughput, diffWeight, envRad, (cosNL * kInvPi) * W_comb, lambdas, enSpectral), lambdas, enSpectral);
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
                    float3 lightDir = sampleEnvImportanceDir4(seed, pdfLight);
                    float cosNL = dot(n, lightDir);
                    if (cosNL > 0.0f && !isOccludedBeforeBoxEnv4(curHit.worldPos + n * 2e-4f, lightDir, 2e-4f, tRay))
                    {
                        float3 envHit = intersectBoxEnvPoint(curHit.worldPos, lightDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envRad = sampleProbeShowcase4(envHit);
                        float pdfBsdf = cosNL * kInvPi * (1.0f - specProb);
                        float wLight = (pdfLight * pdfLight) / max(1e-12f, pdfLight * pdfLight + pdfBsdf * pdfBsdf);
                        float factor = (cosNL * kInvPi) * (wLight / max(1e-7f, pdfLight));
                        L += convertSpectral4(evalSpectralNee4(specThroughput, diffWeight, envRad, factor, lambdas, enSpectral), lambdas, enSpectral);
                        if (trainSuffixActive)
                        {
                            trainSuffixL += convertSpectral4(evalSpectralNee4(trainSuffixTp, diffWeight, envRad, factor, lambdas, enSpectral), lambdas, enSpectral);
                        }
                    }
                }
            }

            float xi = rand01(seed);
            if (xi < specProb && specProb > 1e-6f)
            {
                float wardW;
                float3 specDir = sampleWardGlossyDir4(curRd, n, mat.roughness, seed, wardW);
                if (wardW <= 1e-6f) break;
                float3 sMul = (specWeight / specProb) * wardW;
                specThroughput = mulSpectralRgb4(specThroughput, sMul, lambdas, enSpectral);
                if (trainSuffixActive) trainSuffixTp = mulSpectralRgb4(trainSuffixTp, sMul, lambdas, enSpectral);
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
                specThroughput = mulSpectralRgb4(specThroughput, dMul, lambdas, enSpectral);
                if (trainSuffixActive) trainSuffixTp = mulSpectralRgb4(trainSuffixTp, dMul, lambdas, enSpectral);
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = newDir;
                prevBsdfPdf = pdfDiff * (1.0f - specProb);
                skipBoxEnvDirect = (bounce == 0u);
                prevWasSpecularOrPrimary = (insideDielectricMat >= 0);
                prevFromPedestalDiffuse = onPedestalTop;
                pathIsPedestalCaustic = false;
            }
            else break;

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
                if (slot < kNrcMaxSamples) gNrcSamples[slot] = trainSample;
            }
        }
    }

    // 4. Heterogeneous Volumetric Eucalyptus Grove God-Rays along primary ray
    if (fogDensity > 1e-4f)
    {
        float3 volScatter;
        float volTr;
        float volMaxDist = (hit.hit && !hit.isBoxEnv) ? hit.t : 100.0f;
        integrateEucalyptusMist(bRo, bRd, volMaxDist, fogDensity, fogAnisotropy, timeSec, tRay, seed, volScatter, volTr);
        L = L * volTr + volScatter;
    }

    // 5. Optional CLAS cluster wireframe/partition visualization overlay
    if ((tier4Flags & 64u) != 0u && hit.hit && hit.clusterId != 0xFFFFFFFFu)
    {
        uint h = pcgHash(hit.clusterId ^ 0xA511E9B3u);
        float3 clusterCol = float3(
            0.25f + 0.75f * float((h >> 0) & 0xFFu) / 255.0f,
            0.25f + 0.75f * float((h >> 8) & 0xFFu) / 255.0f,
            0.25f + 0.75f * float((h >> 16) & 0xFFu) / 255.0f);
        L = lerp(L, clusterCol * 2.5f, 0.35f);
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
        outL = max(L, float3(0.0f, 0.0f, 0.0f));
    }
    gOutColorNoisy[pix] = float4(outL, 1.0f);
}

[shader("closesthit")]
void chTier4Main(inout PathPayload4 pl, BuiltInTriangleIntersectionAttributes attr)
{
    if (InstanceID() == 3u)
    {
        uint cid = GetClusterID();
        uint triIdx = gClasClusterTriBase[cid] + PrimitiveIndex();
        GpuVertex v0 = gClasDynVertices[gClasTriVertIndices[triIdx * 3u + 0u]];
        GpuVertex v1 = gClasDynVertices[gClasTriVertIndices[triIdx * 3u + 1u]];
        GpuVertex v2 = gClasDynVertices[gClasTriVertIndices[triIdx * 3u + 2u]];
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
void msTier4(inout PathPayload4 pl) {}
