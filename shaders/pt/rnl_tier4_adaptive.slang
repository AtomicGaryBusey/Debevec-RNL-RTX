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
    float a = lerp(gTier4.heroT.x, gTier4.heroT.z, tRay);
    float l = lerp(gTier4.heroT.y, gTier4.heroT.w, tRay);
    return xformHeroPos4(p, a, l);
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
        info.geomNormal = normalize(info.worldPos - getSphereCenterAdapt(realIdx, tRay));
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

float3 sampleWardAdapt(float3 rd, float3 n, float roughness, inout uint seed)
{
    if (roughness <= 1e-4f) return normalize(reflect(rd, n));
    float alpha2 = roughness * roughness;
    float2 u = rand02(seed);
    float phi = 2.0f * kPi * u.x;
    float d = sqrt(max(0.0f, -alpha2 * log(max(1e-6f, 1.0f - u.y))));
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    float3 h = normalize(n + d * (cos(phi) * t + sin(phi) * b));
    float3 refl = normalize(reflect(rd, h));
    return (dot(refl, n) <= 1e-4f) ? normalize(reflect(rd, n)) : refl;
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
    bool enSer = (gParams.showcaseFlags & 1u) != 0u;

    float dispersionStrength = gTier4.optics.x;
    float causticIntensity = gTier4.optics.y;
    float shutterSpeed = gTier4.optics.z;
    float fogDensity = gTier4.volEnv.y;

    uint seed = pcgHash(pix.x * 7919u ^ pix.y * 44497u ^ gParams.showcaseTemporalId * 15485863u ^ 0x9E3779B9u);

    uint fp16WOff[3] = { gTier4.nrcWeightOffsets.x, gTier4.nrcWeightOffsets.y, gTier4.nrcWeightOffsets.z };
    uint fp16BOff[3] = { gTier4.nrcBiasOffsets.x, gTier4.nrcBiasOffsets.y, gTier4.nrcBiasOffsets.z };
    uint fp8WOff[3]  = { gTier4.nrcFp8WeightOffsets.x, gTier4.nrcFp8WeightOffsets.y, gTier4.nrcFp8WeightOffsets.z };
    uint fp8BOff[3]  = { gTier4.nrcFp8BiasOffsets.x, gTier4.nrcFp8BiasOffsets.y, gTier4.nrcFp8BiasOffsets.z };

    float3 sumExtra = float3(0.0f, 0.0f, 0.0f);
    const uint kExtraSpp = 2u;

    for (uint s = 0u; s < kExtraSpp; ++s)
    {
        float tRay = enMotion ? lerp(max(0.0f, 1.0f - shutterSpeed), 1.0f, rand01(seed)) : 1.0f;
        float2 jit = rand02(seed) - 0.5f;
        float3 ro, rd;
        computeRadianceRayOffset(gParams, float(pix.x) + 0.5f, float(pix.y) + 0.5f, jit, ro, rd);

        HitObject pHo = traceRayHoAdapt(ro, rd, 1e-4f, 2000.0f, tRay);
        AdaptHit curHit = hoToHitAdapt(pHo, ro, rd, 2000.0f, tRay);
        if (enSer)
        {
            ReorderThread(pHo, curHit.hit ? (curHit.materialId & 0xFFu) : 0u, 8u);
        }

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
        bool skipBox = false;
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
                    if (!skipBox)
                    {
                        float3 envPos = curHit.hit ? curHit.worldPos : intersectBoxEnvPoint(curRo, curRd, gParams.boxEnvMin.xyz, gParams.boxEnvMax.xyz);
                        float3 envRad = sampleProbeSunAdapt(envPos);
                        if (prevSpec)
                        {
                            L += convertSpecAdapt(mulSpecAdapt(specTp, envRad, lambdas, enSpectral), lambdas, enSpectral);
                        }
                        else
                        {
                            float pdfL = envPdfAdapt(normalize(envPos));
                            float wB = (prevPdf * prevPdf) / max(1e-12f, prevPdf * prevPdf + pdfL * pdfL);
                            L += convertSpecAdapt(mulSpecAdapt(specTp, envRad, lambdas, enSpectral), lambdas, enSpectral) * wB;
                        }
                    }
                    break;
                }
                skipBox = false;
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
                bool entering = (insideSph != curHit.sphereIdx) && (dot(curRd, curHit.geomNormal) < 0.0f);
                float3 n = entering ? curHit.geomNormal : -curHit.geomNormal;
                float cos1 = clamp(abs(dot(curRd, n)), 0.0f, 1.0f);
                float dispIor = enSpectral ? dispersionIor(mat.specularity, lambdas.x, dispersionStrength) : mat.specularity;
                float nratio = entering ? (1.0f / dispIor) : dispIor;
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
                    if (enSpectral && !heroDisp)
                    {
                        heroDisp = true;
                        specTp = float4(specTp.x * 4.0f, 0, 0, 0);
                    }
                    curRd = normalize(nratio * curRd + (nratio * cos1 - cos2) * n);
                    curRo = curHit.worldPos - n * 2e-4f;
                    if (entering) { insideMat = int(curHit.materialId); insideSph = curHit.sphereIdx; }
                    else { insideMat = -1; insideSph = -1; }
                }
                prevSpec = true;
                skipBox = false;
                continue;
            }

            float3 baseCol = mat.color;
            if (mat.texture == TEX_MARBLE) baseCol *= sampleMarbleRef(gMarbleTex, curHit.worldPos);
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

            if (enCaustics && (curHit.clusterId != 0xFFFFFFFFu || mat.texture == TEX_MARBLE) && any(diffW > 1e-5f))
            {
                if (abs(curHit.worldPos.x) < 3.98f && abs(curHit.worldPos.z) < 3.98f && curHit.worldPos.y > -0.15f)
                {
                    float2 cuv = (curHit.worldPos.xz + 4.0f) / 8.0f;
                    L += tpRgb * diffW * (gCausticMap.SampleLevel(gLinearSamp, cuv, 0.0f).rgb * causticIntensity * kInvPi);
                }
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
                        L += convertSpecAdapt(mulSpecAdapt(specTp, diffW * (cosNL * kInvPi) * envR, lambdas, enSpectral), lambdas, enSpectral) * (wL / max(1e-7f, pdfL));
                    }
                }
            }

            float xi = rand01(seed);
            if (xi < specP && specP > 1e-6f)
            {
                specTp = mulSpecAdapt(specTp, specW / specP, lambdas, enSpectral);
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = sampleWardAdapt(curRd, n, mat.roughness, seed);
                prevSpec = true;
                skipBox = false;
            }
            else if ((1.0f - specP) > 1e-6f)
            {
                float pdfD;
                float3 nd = sampleCosineHemisphere(rand02(seed), n, pdfD);
                specTp = mulSpecAdapt(specTp, diffW / (1.0f - specP), lambdas, enSpectral);
                curRo = curHit.worldPos + n * 2e-4f;
                curRd = nd;
                prevPdf = pdfD * (1.0f - specP);
                skipBox = (bounce == 0u);
                prevSpec = (insideMat >= 0);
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
        L *= exp(-fogDensity * 1.15f);
        float pk = max(L.r, max(L.g, L.b));
        if (pk > 64.0f) L *= (64.0f / pk);
        sumExtra += L;
    }

    float3 extraAvg = sumExtra / float(kExtraSpp);
    float3 baseCol = gOutColorNoisy[pix].rgb;
    gOutColorNoisy[pix] = float4(lerp(baseCol, extraAvg, 0.55f), 1.0f);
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
