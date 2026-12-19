#pragma once

struct Tier4ExtraParams
{
    uint4 nrcWeightOffsets;     // xyz = fp16 weight offs, w = nrcReadySteps
    uint4 nrcBiasOffsets;       // xyz = fp16 bias offs,   w = tier4Flags
    uint4 nrcFp8WeightOffsets;  // xyz = fp8 weight offs,  w = adaptMaxBudget
    uint4 nrcFp8BiasOffsets;    // xyz = fp8 bias offs,    w = pad
    float4 optics;              // x=dispersion, y=causticIntensity, z=shutterSpeed, w=probeYawRad
    float4 volEnv;              // x=sunBoost, y=fogDensity, z=fogAnisotropy, w=timeSec
    float4 heroT;               // x=angleT0, y=liftT0, z=angleT1, w=liftT1
    float4 prevHero;            // x=prevAngle, y=prevLift, z=photonWidth, w=photonHeight
    float4 caustExtra;          // x=mapSize, y=frameCounter, z=causticBoost, w=prevProbeYawRad
};

// tier4Flags bits:
// bit 0 (1):   Motion Blur ON
// bit 1 (2):   Dynamic Caustics ON
// bit 2 (4):   Online NRC ON
// bit 3 (8):   Hero Spectral Dispersion ON
// bit 4 (16):  FP8 CoopVec NRC Inference ON
// bit 5 (32):  Volumetric Eucalyptus Mist & God-Rays ON
// bit 6 (64):  Cluster/CLAS Heatmap Overlay ON
// bit 7 (128): Hardware TraceMotionRay supported/bound

float3 rotY4(float3 p, float angleRad)
{
    float c, s;
    sincos(angleRad, s, c);
    return float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

float3 xformHeroPos4(float3 p, float angleRad, float liftY)
{
    float3 r = rotY4(p, angleRad);
    r.y += liftY;
    return r;
}

float3 invXformHeroPos4(float3 p, float angleRad, float liftY)
{
    float3 q = float3(p.x, p.y - liftY, p.z);
    return rotY4(q, -angleRad);
}
