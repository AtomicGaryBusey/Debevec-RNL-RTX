#pragma once

static const float kPi = 3.14159265358979323846f;
static const float kInvPi = 0.31830988618379067154f;
static const float kInvTwoPi = 0.15915494309189533577f;

static const uint MAT_PLASTIC = 0u;
static const uint MAT_METAL = 1u;
static const uint MAT_DIELECTRIC = 2u;
static const uint MAT_GLOW = 3u;

static const uint TEX_NONE = 0u;
static const uint TEX_MARBLE = 1u;
static const uint TEX_ENV_PROBE = 2u;

struct GpuMaterial
{
    float3 color;
    uint type;
    float specularity;
    float roughness;
    uint texture;
    float pad;
};

struct GpuVertex
{
    float3 pos;
    uint materialId;
    float3 normal;
    uint objectFlags; // bit 0: boxenv, bit 1: pedestal
};

struct GpuSphereMeta
{
    float3 center;
    float radius;
    uint materialId;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GpuLssSegment
{
    float3 p0;
    float r0;
    float3 p1;
    float r1;
    uint materialId;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GpuAliasEntry
{
    float prob;
    uint aliasIdx;
    float pdf;
    float luminance;
};

struct EnvReservoir
{
    float3 sampleDir;
    float wSum;
    float targetPdf;
    uint M;
    float hitDist;
    uint pad;
};

struct RnlFrameParams
{
    uint width;
    uint height;
    uint frameIndex;
    uint accumCount;

    uint sampleBatch;
    uint mode; // 0 = Reference Parity, 1 = Interactive Showcase, 2 = Tier 3 Spectral/Caustics
    uint maxBounces;
    uint genwormLssCount;

    float4 camVp;    // xyz + vfore
    float4 camVdir;  // xyz + hoff (-vs)
    float4 camHvec;  // xyz + voff (-vl)
    float4 camVvec;  // xyz + pixelJitter

    float4 boxEnvMin; // xyz + boxEnvMaterialId (as float/uint)
    float4 boxEnvMax; // xyz + splitWipeX (0..1)

    float pflareHaFrac;
    float pflareShoulder;
    float pflareVigR0;
    float pflareVigR1;

    float pflareGamma;
    float exposureScale;
    uint useShowcaseMips;
    uint enableDampedMv;

    float4 prevCamVp;
    float4 prevCamVdir;
    float4 prevCamHvec;
    float4 prevCamVvec;

    float4 jitterNearFar;    // xy = subpixel jitter in px [-0.5, 0.5], z = nearPlane, w = farPlane
    uint showcaseFlags;      // bit0=SER, bit1=ReSTIR-DI, bit2=VirtualMV, bit3=HDR/scRGB, bit4=TemporalReset
    uint showcaseTemporalId; // monotonic frame counter for ReSTIR / Halton
    float2 invRenderSize;    // 1/renderW, 1/renderH
};

// ---------------- RNG (PCG-3D / Wang-style hash) ----------------

uint pcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed)
{
    seed = pcgHash(seed);
    return float(seed) * 2.3283064365386963e-10f; // / 2^32
}

float2 rand02(inout uint seed)
{
    return float2(rand01(seed), rand01(seed));
}

// ---------------- Basis & Sampling ----------------

void buildOrthonormalBasis(float3 n, out float3 t, out float3 b)
{
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float bx = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * bx, -s * n.x);
    b = float3(bx, s + n.y * n.y * a, -n.y);
}

float3 sampleCosineHemisphere(float2 u, float3 n, out float pdf)
{
    float r = sqrt(u.x);
    float phi = 2.0f * kPi * u.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u.x));
    pdf = z * kInvPi;
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    return normalize(t * x + b * y + n * z);
}

// ---------------- Camera Ray (exact Radiance viewray) ----------------

void computeRadianceRayOffset(RnlFrameParams p, float px, float py, float2 jitterPx, out float3 orig, out float3 dir)
{
    float xNorm = (px + jitterPx.x) / float(p.width);
    float yNorm = (float(p.height) - (py + jitterPx.y)) / float(p.height);
    float x = xNorm + p.camVdir.w - 0.5f;
    float y = yNorm + p.camHvec.w - 0.5f;
    float3 d = p.camVdir.xyz + x * p.camHvec.xyz + y * p.camVvec.xyz;
    orig = p.camVp.xyz + d * p.camVp.w;
    dir = normalize(d);
}

void computeRadianceRay(RnlFrameParams p, float px, float py, out float3 orig, out float3 dir)
{
    computeRadianceRayOffset(p, px, py, float2(0.0f, 0.0f), orig, dir);
}

bool projectWorldToUv(
    float3 worldPos,
    float4 camVp,
    float4 camVdir,
    float4 camHvec,
    float4 camVvec,
    out float2 outUv,
    out float outViewZ)
{
    float3 wRel = worldPos - camVp.xyz;
    float z = dot(wRel, camVdir.xyz);
    outViewZ = z;
    if (z <= 1e-4f)
    {
        outUv = float2(0.5f, 0.5f);
        return false;
    }
    float hSq = max(1e-9f, dot(camHvec.xyz, camHvec.xyz));
    float vSq = max(1e-9f, dot(camVvec.xyz, camVvec.xyz));
    float x = dot(wRel, camHvec.xyz) / (z * hSq);
    float y = dot(wRel, camVvec.xyz) / (z * vSq);
    float xNorm = x + 0.5f - camVdir.w;
    float yNorm = y + 0.5f - camHvec.w;
    outUv = float2(xNorm, 1.0f - yNorm);
    return true;
}

// ---------------- Pole-safe angmap.cal & boxenv intersection ----------------

float2 angmapUvTopDown(float3 dir)
{
    float3 d = normalize(dir);
    float s = length(d.xy);
    if (s <= 1e-6f)
    {
        return (d.z >= 0.0f) ? float2(0.5f, 0.5f) : float2(1.0f, 0.5f);
    }
    float theta = atan2(s, clamp(d.z, -1.0f, 1.0f));
    float r = kInvTwoPi * theta / s;
    float sb_u = 0.5f + d.x * r;
    float sb_v = 0.5f + d.y * r;
    return float2(sb_u, 1.0f - sb_v);
}

float3 probeUvTopDownToDir(float2 uvTopDown, out bool validDisk)
{
    float dx = uvTopDown.x - 0.5f;
    float dy = (1.0f - uvTopDown.y) - 0.5f;
    float r = sqrt(dx * dx + dy * dy);
    if (r > 0.5f)
    {
        validDisk = false;
        return float3(0.0f, 0.0f, -1.0f);
    }
    validDisk = true;
    float theta = 2.0f * kPi * r;
    float dz = cos(theta);
    if (r < 1e-7f) return float3(0.0f, 0.0f, 1.0f);
    float scale = sin(theta) / r;
    return normalize(float3(dx * scale, dy * scale, dz));
}

float3 intersectBoxEnvPoint(float3 ro, float3 rd, float3 bmin, float3 bmax)
{
    float3 invD = 1.0f / select(abs(rd) > 1e-8f, rd, float3(1e-8f, 1e-8f, 1e-8f));
    float3 t0 = (bmin - ro) * invD;
    float3 t1 = (bmax - ro) * invD;
    float3 tmaxV = max(t0, t1);
    float tExit = min(tmaxV.x, min(tmaxV.y, tmaxV.z));
    tExit = max(tExit, 0.01f);
    return ro + rd * tExit;
}

float3 dataInterp2D(Texture2D<float4> tex, uint w, uint h, float xNorm, float yBottomUp)
{
    // Matches Radiance data.c getpict + data_interp (bottom-up scanlines mapped to top-down texture)
    float fx = clamp(xNorm, 0.0f, 1.0f) * float(w - 1u);
    float fy = clamp(yBottomUp, 0.0f, 1.0f) * float(h - 1u);

    int ix = clamp(int(fx), 0, int(w) - 2);
    int iy = clamp(int(fy), 0, int(h) - 2);
    float tx = fx - float(ix);
    float ty = fy - float(iy);

    int row0 = int(h - 1u) - iy;
    int row1 = int(h - 1u) - (iy + 1);

    float3 c00 = tex.Load(int3(ix, row0, 0)).rgb;
    float3 c10 = tex.Load(int3(ix + 1, row0, 0)).rgb;
    float3 c01 = tex.Load(int3(ix, row1, 0)).rgb;
    float3 c11 = tex.Load(int3(ix + 1, row1, 0)).rgb;

    float3 b = lerp(c00, c10, tx);
    float3 t = lerp(c01, c11, tx);
    return lerp(b, t, ty);
}

float3 sampleMarbleRef(Texture2D<float4> marbleTex, float3 worldPos)
{
    uint w, h;
    marbleTex.GetDimensions(w, h);
    float x = 0.5f + 0.06f * (worldPos.x - worldPos.z + worldPos.y);
    float y = 0.5f + 0.045f * (worldPos.x + worldPos.z);
    return dataInterp2D(marbleTex, w, h, frac(x), frac(y));
}

float3 sampleMarbleShowcase(Texture2D<float4> marbleTex, SamplerState samp, float3 worldPos, float3 dPdx, float3 dPdy)
{
    float x = 0.5f + 0.06f * (worldPos.x - worldPos.z + worldPos.y);
    float y = 0.5f + 0.045f * (worldPos.x + worldPos.z);
    float2 uv = float2(frac(x), 1.0f - frac(y));
    float2 duvdx = float2(0.06f * (dPdx.x - dPdx.z + dPdx.y), -0.045f * (dPdx.x + dPdx.z));
    float2 duvdy = float2(0.06f * (dPdy.x - dPdy.z + dPdy.y), -0.045f * (dPdy.x + dPdy.z));
    return marbleTex.SampleGrad(samp, uv, duvdx, duvdy).rgb;
}

float3 sampleEnvProbe(Texture2D<float4> probeTex, bool exactRefInterp, SamplerState mipSamp, float3 worldPosOrDir, bool useFinitePos)
{
    float2 uv = angmapUvTopDown(worldPosOrDir);
    if (exactRefInterp)
    {
        uint w, h;
        probeTex.GetDimensions(w, h);
        // Radiance angmap.cal uses top-down tex flipped back to bottom-up in data_interp
        return dataInterp2D(probeTex, w, h, uv.x, 1.0f - uv.y);
    }
    return probeTex.SampleLevel(mipSamp, uv, 0.0f).rgb;
}

// ---------------- Normal.c & Dielectric.c ----------------

float radianceFresne(float pdot)
{
    return max(0.0f, exp(-5.85f * pdot) - 0.00287989916f);
}

void evalNormalBrdf(
    GpuMaterial mat,
    float3 modColor,
    float pdot,
    bool applyFresne,
    out float3 diffWeight,
    out float3 specWeight,
    out float specProb)
{
    float rspec = mat.specularity;
    float fest = 0.0f;
    if (applyFresne && mat.roughness == 0.0f && rspec >= 0.017999f)
    {
        fest = radianceFresne(pdot);
        rspec = rspec + fest * (1.0f - rspec);
    }
    float rdiff = max(0.0f, 1.0f - rspec);
    diffWeight = modColor * rdiff;

    if (mat.type != MAT_METAL)
    {
        specWeight = float3(rspec, rspec, rspec);
    }
    else if (fest > 1e-6f)
    {
        float d = mat.specularity * (1.0f - fest);
        specWeight = fest + modColor * d;
    }
    else
    {
        specWeight = modColor * rspec;
    }

    float dl = 0.2651f * diffWeight.r + 0.6701f * diffWeight.g + 0.0648f * diffWeight.b;
    float sl = 0.2651f * specWeight.r + 0.6701f * specWeight.g + 0.0648f * specWeight.b;
    float tot = dl + sl;
    specProb = (tot > 1e-7f) ? clamp(sl / tot, 0.0f, 1.0f) : 0.0f;
}

float3 radianceExtinction(float3 transColor)
{
    float3 c = clamp(transColor, float3(1e-30f, 1e-30f, 1e-30f), float3(1.0f, 1.0f, 1.0f));
    return -log(c);
}

void evalDielectricFresnel(
    float cos1,
    float nratio,
    out float refl,
    out float cos2,
    out bool totalInternalRefl)
{
    float d2 = 1.0f - nratio * nratio * max(0.0f, 1.0f - cos1 * cos1);
    if (d2 < 1e-6f)
    {
        refl = 1.0f;
        cos2 = 0.0f;
        totalInternalRefl = true;
        return;
    }
    totalInternalRefl = false;
    cos2 = sqrt(d2);
    float rs = (cos1 - nratio * cos2) / max(1e-7f, cos1 + nratio * cos2);
    float invC1 = 1.0f / max(1e-6f, cos1);
    float rp = (invC1 - nratio / max(1e-6f, cos2)) / max(1e-7f, invC1 + nratio / max(1e-6f, cos2));
    refl = clamp(0.5f * (rs * rs + rp * rp), 0.0f, 1.0f);
}

// Encodes linear view Z for DLSS-RR (kBufferTypeLinearDepth) or inverted-Z NDC for DLSS-SR (bit 64).
float encodeDlssDepth(float viewZ, float4 jitterNearFar, uint showcaseFlags)
{
    if ((showcaseFlags & 64u) != 0u)
    {
        float nearP = max(1e-4f, jitterNearFar.z);
        float farP = max(nearP + 1.0f, jitterNearFar.w);
        float z = max(nearP, viewZ);
        return clamp((-nearP + (farP * nearP) / z) / (farP - nearP), 0.0f, 1.0f);
    }
    return viewZ;
}
