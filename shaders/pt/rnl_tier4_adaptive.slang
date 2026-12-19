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
[[vk::binding(13, 0)]] Texture3D<float4> gSpectralLut;
[[vk::binding(14, 0)]] Texture2D<float4> gCausticMap;
[[vk::binding(15, 0)]] StructuredBuffer<GpuVertex> gClasDynVertices;
[[vk::binding(16, 0)]] StructuredBuffer<uint> gClasClusterTriBase;
[[vk::binding(17, 0)]] StructuredBuffer<uint> gClasTriVertIndices;
[[vk::binding(18, 0)]] ByteAddressBuffer gNrcInferWeightsFp16;
[[vk::binding(19, 0)]] ByteAddressBuffer gNrcInferWeightsFp8;
[[vk::binding(20, 0)]] StructuredBuffer<uint> gStaticSphereMap;
[[vk::binding(21, 0)]] StructuredBuffer<uint> gHeroSphereMap;
[[vk::binding(22, 0)]] StructuredBuffer<uint> gActivePixels;
[[vk::binding(23, 0)]] StructuredBuffer<uint> gActiveCounter;
[[vk::binding(24, 0)]] RWTexture2D<float4> gOutColorNoisy;
[[vk::binding(25, 0)]] ConstantBuffer<Tier4ExtraParams> gTier4;

struct AdaptPayload
{
    float3 geomNormal;
    uint materialId;
    uint isBoxEnv;
    uint clusterId;
};

struct AdaptHit
{
    bool hit;
    float t;
    float3 worldPos;
    float3 geomNormal;
    uint materialId;
    int sphereIdx;
    bool isBoxEnv;
    uint clusterId;
};

float3 xformHeroAdapt(float3 p, float tRay)
{
    float3 p0 = xformHeroPos4(p, gTier4.heroT.x, gTier4.heroT.y);
    float3 p1 = xformHeroPos4(p, gTier4.heroT.z, gTier4.heroT.w);
    return lerp(p0, p1, saturate(tRay));
}

bool isCornerSphereAdapt(uint sphereIdx)
{
    uint cnt, str;
    gStaticSphereMap.GetDimensions(cnt, str);
    for (uint i = 0u; i < cnt; ++i)
    {
        if (gStaticSphereMap[i] == sphereIdx) return true;
    }
    return false;
}

float3 getSphereCenterAdapt(uint sphereIdx, float tRay)
{
    GpuSphereMeta sp = gSpheres[sphereIdx];
    if (isCornerSphereAdapt(sphereIdx)) return sp.center;
    return xformHeroAdapt(sp.center, tRay);
}

float3 lssNormalAdapt(float3 p, float3 p0, float r0, float3 p1, float r1)
{
    float3 d = p1 - p0;
    float dr = r1 - r0;
    float denom = max(1e-10f, dot(d, d) - dr * dr);
    float u = clamp((dot(p - p0, d) + r0 * dr) / denom, 0.0f, 1.0f);
    return normalize(p - lerp(p0, p1, u));
}

float raySphereExitAdapt(float3 ro, float3 rd, float3 center, float radius)
{
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = max(0.0f, b * b - c);
    return max(1e-5f, -b + sqrt(disc));
}

HitObject traceRayHoAdapt(float3 origin, float3 dir, float tMin, float tMax, float tRay)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    AdaptPayload pl;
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

AdaptHit hoToHitAdapt(HitObject ho, float3 origin, float3 dir, float tMax, float tRay)
{
    AdaptHit info;
    info.hit = ho.IsHit();
    info.t = tMax;
    info.worldPos = origin;
    info.geomNormal = float3(0, 1, 0);
    info.materialId = 0;
    info.sphereIdx = -1;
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
        info.geomNormal = lssNormalAdapt(info.worldPos, ends[0].xyz, ends[0].w, ends[1].xyz, ends[1].w);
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
            ? xformHeroAdapt(gSpheres[realIdx].center, tRay)
            : gSpheres[realIdx].center;
        info.geomNormal = normalize(info.worldPos - ctr);
        info.materialId = gSpheres[realIdx].materialId;
        info.sphereIdx = int(realIdx);
    }
    else if (ho.GetInstanceID() == 3u)
    {
        AdaptPayload pl;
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

float3 sampleProbeSunAdapt(float3 worldDir)
{
    float3 dRot = rotY4(normalize(worldDir), -gTier4.optics.w);
    float3 rad = gProbeShowcase.SampleLevel(gMipSamp, angmapUvTopDown(dRot), 0.0f).rgb;
    float lum = max(0.0f, 0.2651f * rad.r + 0.6701f * rad.g + 0.0648f * rad.b);
    return rad * lerp(1.0f, gTier4.volEnv.x, smoothstep(4.0f, 16.0f, lum));
}

float3 sampleEnvDirAdapt(inout uint seed, out float pdf)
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

float envPdfAdapt(float3 worldDir)
{
    uint pw, ph;
    gProbeRaw.GetDimensions(pw, ph);
    float2 uv = angmapUvTopDown(rotY4(normalize(worldDir), -gTier4.optics.w));
    int px = clamp(int(uv.x * float(pw)), 0, int(pw) - 1);
    int py = clamp(int(uv.y * float(ph)), 0, int(ph) - 1);
    return gProbeAlias[uint(py) * pw + uint(px)].pdf;
}

float3 sampleWardAdapt(float3 rd, float3 n, float roughness, inout uint seed, out float weight)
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

float3 convertSpecAdapt(float4 specVal, float4 lambdas, bool enSpec)
{
    return enSpec ? heroToLinearRec709(specVal, lambdas) : float3(specVal.x, specVal.y, specVal.z);
}

float4 mulSpecAdapt(float4 curSpec, float3 linRgb, float4 lambdas, bool enSpec)
{
    return enSpec ? (curSpec * evalSpectralHero(gSpectralLut, gLinearSamp, linRgb, lambdas))
                  : float4(curSpec.xyz * linRgb, 0.0f);
}

float4 evalSpectralNeeAdapt(float4 curSpec, float3 diffWeight, float3 envRad, float scalarFactor, float4 lambdas, bool enSpec)
{
    if (!enSpec) return float4(curSpec.xyz * diffWeight * envRad * scalarFactor, 0.0f);
    float4 sDiff = evalSpectralHero(gSpectralLut, gLinearSamp, diffWeight, lambdas);
    float4 sEnv  = evalSpectralHero(gSpectralLut, gLinearSamp, envRad, lambdas);
    return curSpec * sDiff * sEnv * scalarFactor;
}

bool isPedestalTopSurfaceAdapt(GpuMaterial mat, AdaptHit h)
{
    return (mat.texture == TEX_MARBLE) && (h.geomNormal.y > 0.7f) &&
           (h.worldPos.y > -0.10f) && (h.worldPos.y < 0.15f) &&
           (abs(h.worldPos.x) < 3.98f) && (abs(h.worldPos.z) < 3.98f);
}

float henyeyGreensteinAdapt(float cosTheta, float g)
{
    float gc = clamp(g, -0.92f, 0.92f);
    float denom = max(1e-4f, 1.0f + gc * gc - 2.0f * gc * cosTheta);
    float ph = (1.0f - gc * gc) / (4.0f * kPi * denom * sqrt(denom));
    return min(ph, 6.0f);
}

void integrateEucalyptusMistAdapt(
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
            float3 lDir = sampleEnvDirAdapt(seed, pdfL);
            AdaptHit sh = hoToHitAdapt(traceRayHoAdapt(p, lDir, 1e-3f, 2000.0f, tRay), p, lDir, 2000.0f, tRay);
            if (!sh.hit || sh.isBoxEnv)
            {
                float3 envRad = sampleProbeSunAdapt(lDir);
                float phase = henyeyGreensteinAdapt(dot(rd, lDir), fogAnisotropy);
                float3 scatterTint = float3(0.86f, 0.94f, 0.90f);
                outInScatter += scatterTint * envRad * (stepTr * sigma * phase * ds / max(1e-6f, pdfL));
            }
        }
    }
    float peakV = max(outInScatter.r, max(outInScatter.g, outInScatter.b));
    if (peakV > 24.0f) outInScatter *= (24.0f / peakV);
}

void computeCameraRayAtShutterAdapt(float2 pxPos, float2 jitter, float tShutter, out float3 ro, out float3 rd)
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
void rgTier4Adaptive()
{
    uint idx = DispatchRaysIndex().x;
    uint activeCount = gActiveCounter[1];
    if (idx >= activeCount) return;

    uint packed = gActivePixels[idx];
    uint2 pix = uint2(packed & 0xFFFFu, packed >> 16);
    if (pix.x >= gParams.width || pix.y >= gParams.height) return;

    uint tier4Flags = gTier4.nrcBiasOffsets.w;
    uint nrcReadySteps = gTier4.nrcWeightOffsets.w;
    bool enMotion = (tier4Flags & 1u) != 0u;
    bool enCaustics = (tier4Flags & 2u) != 0u;
    bool enNrc = (tier4Flags & 4u) != 0u;
    bool enSpectral = (tier4Flags & 8u) != 0u;
    bool enFp8 = (tier4Flags & 16u) != 0u;
    bool enVol = (tier4Flags & 32u) != 0u;
    bool enSer = (gParams.showcaseFlags & 1u) != 0u;
    bool temporalReset = (gParams.showcaseFlags & 16u) != 0u;
    bool accumStatic = (gParams.showcaseFlags & 32u) != 0u;

    float dispersionStrength = gTier4.optics.x;
    float causticIntensity = gTier4.optics.y;
    float shutterSpeed = gTier4.optics.z;
    float fogDensity = enVol ? gTier4.volEnv.y : 0.0f;
    float fogAnisotropy = gTier4.volEnv.z;
    float timeSec = gTier4.volEnv.w;

    uint seed = pcgHash(pix.x * 7919u ^ pix.y * 44497u ^ gParams.showcaseTemporalId * 15485863u ^ 0x9E3779B9u);

    uint fp16WOff[3] = { gTier4.nrcWeightOffsets.x, gTier4.nrcWeightOffsets.y, gTier4.nrcWeightOffsets.z };
    uint fp16BOff[3] = { gTier4.nrcBiasOffsets.x, gTier4.nrcBiasOffsets.y, gTier4.nrcBiasOffsets.z };
    uint fp8WOff[3]  = { gTier4.nrcFp8WeightOffsets.x, gTier4.nrcFp8WeightOffsets.y, gTier4.nrcFp8WeightOffsets.z };
    uint fp8BOff[3]  = { gTier4.nrcFp8BiasOffsets.x, gTier4.nrcFp8BiasOffsets.y, gTier4.nrcFp8BiasOffsets.z };

    float2 jitter = gParams.jitterNearFar.xy;
    float3 sumExtra = float3(0.0f, 0.0f, 0.0f);
    const uint kExtraSpp = 2u;

    for (uint s = 0u; s < kExtraSpp; ++s)
    {
        float tRay = 1.0f;
        float3 ro, rd;
        if (enMotion && shutterSpeed > 0.01f)
        {
            float uShutter = rand01(seed);
            tRay = uShutter;
            float camShutterAlpha = lerp(saturate(1.0f - shutterSpeed), 1.0f, uShutter);
            computeCameraRayAtShutterAdapt(float2(pix) + 0.5f, jitter, camShutterAlpha, ro, rd);
        }
        else
        {
            computeRadianceRayOffset(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, jitter, ro, rd);
        }

        HitObject pHo = traceRayHoAdapt(ro, rd, 1e-4f, 2000.0f, tRay);
        AdaptHit primaryHit = hoToHitAdapt(pHo, ro, rd, 2000.0f, tRay);
        if (enSer)
        {
            ReorderThread(pHo, primaryHit.hit ? (primaryHit.materialId & 0xFFu) : 0u, 8u);
        }
        AdaptHit curHit = primaryHit;

        float uHero = rand01(seed);
        float l0 = kSpecLambdaMin + kSpecSpan * uHero;
        float4 lambdas = float4(
            l0,
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 100.0f, kSpecSpan),
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 200.0f, kSpecSpan),
            kSpecLambdaMin + fmod(l0 - kSpecLambdaMin + 300.0f, kSpecSpan));
        float4 specTp = float4(1, 1, 1, 1);
        bool heroDisp = false;

        float3 L = float3(0, 0, 0);
        int insideMat = -1;
        int insideSph = -1;
        float3 curRo = ro;
        float3 curRd = rd;
        bool prevSpec = true;
        bool prevFromPedestalDiffuse = false;
        bool pathIsPedestalCaustic = false;
        float prevPdf = 0.0f;

        for (uint bounce = 0u; bounce <= gParams.maxBounces + 1u; ++bounce)
        {
            if (bounce > 0u)
            {
                if (insideSph >= 0)
                {
                    GpuSphereMeta inS = gSpheres[uint(insideSph)];
                    float3 inCtr = getSphereCenterAdapt(uint(insideSph), tRay);
                    float tExit = raySphereExitAdapt(curRo, curRd, inCtr, inS.radius);
                    HitObject inHo = traceRayHoAdapt(curRo, curRd, 2e-4f, max(3e-4f, tExit - 1e-4f), tRay);
                    AdaptHit inner = hoToHitAdapt(inHo, curRo, curRd, max(3e-4f, tExit - 1e-4f), tRay);
                    if (inner.hit && inner.sphereIdx != insideSph)
                    {
                        curHit = inner;
                    }
                    else
                    {
                        curHit.hit = true;
                        curHit.t = tExit;
                        curHit.worldPos = curRo + curRd * tExit;
                        curHit.geomNormal = normalize(curHit.worldPos - inCtr);
                        curHit.materialId = inS.materialId;
                        curHit.sphereIdx = insideSph;
                        curHit.isBoxEnv = false;
                        curHit.clusterId = 0xFFFFFFFFu;
                    }
                }
                else
                {
                    HitObject secHo = traceRayHoAdapt(curRo, curRd, 2e-4f, 2000.0f, tRay);
                    curHit = hoToHitAdapt(secHo, curRo, curRd, 2000.0f, tRay);
                }

                if (insideMat >= 0)
                {
                    float3 trCol = clamp(gMaterials[uint(insideMat)].color, 1e-4f, 1.0f);
                    if (enSpectral)
                    {
                        specTp *= pow(clamp(evalSpectralHero(gSpectralLut, gLinearSamp, trCol, lambdas), 1e-4f, 1.0f), curHit.t);
                    }
                    else
                    {
                        specTp.xyz *= pow(trCol, curHit.t);
                    }
                }

                if (!curHit.hit || curHit.isBoxEnv)
                {
                    if (!(enCaustics && pathIsPedestalCaustic))
                    {
                        float3 envPos = curHit.hit ? curHit.worldPos : intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envRad = sampleProbeSunAdapt(envPos);
                        if (prevSpec)
                        {
                            L += convertSpecAdapt(mulSpecAdapt(specTp, envRad, lambdas, enSpectral), lambdas, enSpectral);
                        }
                        else
                        {
                            float pdfL = envPdfAdapt(curRd);
                            float wB = (prevPdf * prevPdf) / max(1e-12f, prevPdf * prevPdf + pdfL * pdfL);
                            L += convertSpecAdapt(mulSpecAdapt(specTp, envRad, lambdas, enSpectral), lambdas, enSpectral) * wB;
                        }
                    }
                    break;
                }
            }
            else if (!curHit.hit || curHit.isBoxEnv)
            {
                float3 envPos = curHit.hit ? curHit.worldPos : intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                L += sampleProbeSunAdapt(envPos);
                break;
            }

            GpuMaterial mat = gMaterials[curHit.materialId];
            if (mat.type == MAT_GLOW)
            {
                L += convertSpecAdapt(mulSpecAdapt(specTp, mat.color, lambdas, enSpectral), lambdas, enSpectral);
                break;
            }
            if (mat.type == MAT_DIELECTRIC)
            {
                bool entering = (curHit.sphereIdx >= 0) ? (insideSph != curHit.sphereIdx) : (dot(curRd, curHit.geomNormal) < 0.0f);
                float3 n = entering ? curHit.geomNormal : -curHit.geomNormal;
                float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);
                float dispIor = enSpectral ? dispersionIor(mat.specularity, lambdas.x, dispersionStrength) : mat.specularity;
                float nratio = entering ? (1.0f / dispIor) : dispIor;
                float refl, cos2;
                bool tir;
                evalDielectricFresnel(cos1, nratio, refl, cos2, tir);
                if (tir || rand01(seed) < refl)
                {
                    if (enSpectral && !heroDisp)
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
                        specTp *= fresScale;
                    }
                    curRo = curHit.worldPos + n * 2e-4f;
                    curRd = normalize(reflect(curRd, n));
                }
                else
                {
                    if (enSpectral && !heroDisp)
                    {
                        heroDisp = true;
                        specTp = float4(specTp.x * 4.0f, 0, 0, 0);
                    }
                    if (prevFromPedestalDiffuse) pathIsPedestalCaustic = true;
                    curRd = normalize(nratio * curRd + (nratio * cos1 - cos2) * n);
                    curRo = curHit.worldPos - n * 2e-4f;
                    if (entering) { insideMat = int(curHit.materialId); insideSph = curHit.sphereIdx; }
                    else { insideMat = -1; insideSph = -1; }
                }
                prevSpec = true;
                continue;
            }

            float3 baseCol = mat.color;
            if (mat.texture == TEX_MARBLE)
            {
                if (bounce == 0u)
                {
                    float pd = max(0.08f, abs(dot(-curRd, curHit.geomNormal)));
                    float3 dPdx = (curHit.t / pd) * (gParams.camHvec.xyz * gParams.invRenderSize.x);
                    float3 dPdy = (curHit.t / pd) * (gParams.camVvec.xyz * gParams.invRenderSize.y);
                    baseCol *= sampleMarbleShowcase(gMarbleTex, gMipSamp, curHit.worldPos, dPdx, dPdy);
                }
                else
                {
                    baseCol *= sampleMarbleRef(gMarbleTex, curHit.worldPos);
                }
            }
            float3 n = (dot(curRd, curHit.geomNormal) < 0.0f) ? curHit.geomNormal : -curHit.geomNormal;
            float pdot = max(0.0f, dot(-curRd, n));
            float3 diffW, specW;
            float specP;
            evalNormalBrdf(mat, baseCol, pdot, true, diffW, specW, specP);
            float3 tpRgb = convertSpecAdapt(specTp, lambdas, enSpectral);
            float roughV = (mat.roughness > 0.0f) ? clamp(mat.roughness, 0.04f, 0.95f) : ((mat.specularity > 0.02f) ? 0.04f : 0.92f);
            float specF = (mat.type == MAT_METAL) ? 1.0f : 0.0f;

            if (enNrc && bounce >= 2u && roughV >= 0.20f && nrcReadySteps >= 4u && !heroDisp)
            {
                float3 nrcR = enFp8
                    ? evalNrcRadianceFp8(gNrcInferWeightsFp8, fp8WOff, fp8BOff, curHit.worldPos, n, -curRd, diffW, specW, roughV, specF)
                    : evalNrcRadiance(gNrcInferWeightsFp16, fp16WOff, fp16BOff, curHit.worldPos, n, -curRd, diffW, specW, roughV, specF);
                L += tpRgb * nrcR;
                break;
            }

            bool onPedestalTop = isPedestalTopSurfaceAdapt(mat, curHit);
            if (enCaustics && onPedestalTop && any(diffW > 1e-5f))
            {
                float2 cuv = (curHit.worldPos.xz + 4.0f) / 8.0f;
                float3 causticIrr = gCausticMap.SampleLevel(gLinearSamp, cuv, 0.0f).rgb * causticIntensity;
                L += convertSpecAdapt(evalSpectralNeeAdapt(specTp, diffW, causticIrr, kInvPi, lambdas, enSpectral), lambdas, enSpectral);
            }

            if (insideMat < 0 && any(diffW > 1e-6f))
            {
                float pdfL;
                float3 lDir = sampleEnvDirAdapt(seed, pdfL);
                float cosNL = dot(n, lDir);
                if (cosNL > 0.0f)
                {
                    AdaptHit sh = hoToHitAdapt(traceRayHoAdapt(curHit.worldPos + n * 2e-4f, lDir, 2e-4f, 2000.0f, tRay), curHit.worldPos, lDir, 2000.0f, tRay);
                    if (!sh.hit || sh.isBoxEnv)
                    {
                        float3 envPt = intersectBoxEnvPoint(curHit.worldPos, lDir, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envR = sampleProbeSunAdapt(envPt);
                        float pdfB = cosNL * kInvPi * (1.0f - specP);
                        float wL = (pdfL * pdfL) / max(1e-12f, pdfL * pdfL + pdfB * pdfB);
                        float factor = (cosNL * kInvPi) * (wL / max(1e-7f, pdfL));
                        L += convertSpecAdapt(evalSpectralNeeAdapt(specTp, diffW, envR, factor, lambdas, enSpectral), lambdas, enSpectral);
                    }
                }
            }

            float xi = rand01(seed);
            if (xi < specP && specP > 1e-6f)
            {
                float wardW;
                float3 specDir = sampleWardAdapt(curRd, n, mat.roughness, seed, wardW);
                if (wardW <= 1e-6f) break;
                specTp = mulSpecAdapt(specTp, (specW / specP) * wardW, lambdas, enSpectral);
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = specDir;
                prevSpec = true;
                prevFromPedestalDiffuse = false;
                pathIsPedestalCaustic = false;
            }
            else if ((1.0f - specP) > 1e-6f)
            {
                float pdfD;
                float3 nd = sampleCosineHemisphere(rand02(seed), n, pdfD);
                specTp = mulSpecAdapt(specTp, diffW / (1.0f - specP), lambdas, enSpectral);
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = nd;
                prevPdf = pdfD * (1.0f - specP);
                prevSpec = (insideMat >= 0);
                prevFromPedestalDiffuse = onPedestalTop;
                pathIsPedestalCaustic = false;
            }
            else break;

            float maxT = max(max(specTp.x, specTp.y), max(specTp.z, specTp.w));
            if (bounce >= 2u)
            {
                float pS = clamp(maxT, 0.05f, 0.95f);
                if (rand01(seed) > pS) break;
                specTp /= pS;
            }
        }

        if (fogDensity > 1e-4f)
        {
            float3 volScatter;
            float volTr;
            float volMaxDist = (primaryHit.hit && !primaryHit.isBoxEnv) ? primaryHit.t : 100.0f;
            integrateEucalyptusMistAdapt(ro, rd, volMaxDist, fogDensity, fogAnisotropy, timeSec, tRay, seed, volScatter, volTr);
            L = L * volTr + volScatter;
        }
        if ((tier4Flags & 64u) != 0u && primaryHit.hit && primaryHit.clusterId != 0xFFFFFFFFu)
        {
            uint h = pcgHash(primaryHit.clusterId ^ 0xA511E9B3u);
            float3 clusterCol = float3(
                0.25f + 0.75f * float((h >> 0) & 0xFFu) / 255.0f,
                0.25f + 0.75f * float((h >> 8) & 0xFFu) / 255.0f,
                0.25f + 0.75f * float((h >> 16) & 0xFFu) / 255.0f);
            L = lerp(L, clusterCol * 2.5f, 0.35f);
        }

        float pk = max(L.r, max(L.g, L.b));
        if (pk > 64.0f) L *= (64.0f / pk);
        sumExtra += L;
    }

    float3 extraAvg = sumExtra / float(kExtraSpp);
    float3 baseCol = gOutColorNoisy[pix].rgb;
    float baseSamples = (accumStatic && !temporalReset && gParams.accumCount > 0u)
        ? float(gParams.accumCount + 1u)
        : 1.0f;
    float wExtra = float(kExtraSpp) / (baseSamples + float(kExtraSpp));
    float3 blended = lerp(baseCol, extraAvg, wExtra);
    if (!accumStatic)
    {
        blended = max(blended, float3(0.0f, 0.0f, 0.0f));
    }
    gOutColorNoisy[pix] = float4(blended, 1.0f);
}

[shader("closesthit")]
void chTier4AdaptiveMain(inout AdaptPayload pl, BuiltInTriangleIntersectionAttributes attr)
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
void msTier4Adaptive(inout AdaptPayload pl) {}
