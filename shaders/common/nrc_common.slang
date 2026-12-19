#pragma once

import CooperativeVectorFunctions;
import Activation;
import MLP;

static const int kNrcHiddenLayers = 2;
static const int kNrcInputNeurons = 32;
static const int kNrcHiddenNeurons = 64;
static const int kNrcOutputNeurons = 4;
static const uint kNrcMaxSamples = 16384u;
static const float kNrcLossScale = 128.0f;

// 96-byte scalar-aligned training sample emitted by Tier 3 raygen
struct NrcTrainSample
{
    float3 worldPos;
    float roughness;
    float3 normal;
    float specFlag;
    float3 viewDir;
    float pad0;
    float3 diffAlbedo;
    float pad1;
    float3 specAlbedo;
    float pad2;
    float3 targetRad;
    uint valid;
};

struct NrcCounters
{
    uint sampleCount;
    uint lossFixedSum;
    float lossSum;
    uint lossCount;
};

// Bounded [-1, 1] 32-feature encoding of world position (3 frequency octaves covering pedestal/column + orbs)
// plus normal, view direction, diffuse albedo, specular albedo, roughness, and material flag.
CoopVec<half, kNrcInputNeurons> encodeNrcInput(
    float3 worldPos,
    float3 normal,
    float3 viewDir,
    float3 diffAlbedo,
    float3 specAlbedo,
    float roughness,
    float specFlag)
{
    float3 pNorm = saturate((worldPos - float3(-4.5f, -18.5f, -4.5f)) / float3(9.0f, 23.5f, 9.0f));
    var outV = CoopVec<half, kNrcInputNeurons>(half(0.0));
    const float kPiNrc = 3.14159265f;

    // 18 positional frequency channels (3 coords * 3 octaves * sin/cos)
    [ForceUnroll]
    for (int axis = 0; axis < 3; ++axis)
    {
        float p = pNorm[axis];
        float s0, c0;
        sincos(p * kPiNrc, s0, c0);
        int base = axis * 6;
        outV[base + 0] = half(s0);
        outV[base + 1] = half(c0);
        float s1 = 2.0f * s0 * c0;
        float c1 = 2.0f * c0 * c0 - 1.0f;
        outV[base + 2] = half(s1);
        outV[base + 3] = half(c1);
        float s2 = 2.0f * s1 * c1;
        float c2 = 2.0f * c1 * c1 - 1.0f;
        outV[base + 4] = half(s2);
        outV[base + 5] = half(c2);
    }

    float3 n = normalize(normal);
    float3 v = normalize(viewDir);
    outV[18] = half(n.x);
    outV[19] = half(n.y);
    outV[20] = half(n.z);
    outV[21] = half(v.x);
    outV[22] = half(v.y);
    outV[23] = half(v.z);

    float3 da = clamp(diffAlbedo, 0.0f, 1.0f);
    float3 sa = clamp(specAlbedo, 0.0f, 1.0f);
    outV[24] = half(da.r);
    outV[25] = half(da.g);
    outV[26] = half(da.b);
    outV[27] = half(sa.r);
    outV[28] = half(sa.g);
    outV[29] = half(sa.b);
    outV[30] = half(clamp(roughness, 0.0f, 1.0f));
    outV[31] = half(clamp(specFlag, 0.0f, 1.0f));
    return outV;
}

float3 evalNrcRadiance(
    ByteAddressBuffer inferWeightsBuf,
    uint weightOffsets[3],
    uint biasOffsets[3],
    float3 worldPos,
    float3 normal,
    float3 viewDir,
    float3 diffAlbedo,
    float3 specAlbedo,
    float roughness,
    float specFlag)
{
    var x = encodeNrcInput(worldPos, normal, viewDir, diffAlbedo, specAlbedo, roughness, specFlag);
    var model = rtxns::mlp::InferenceMLP<
        half,
        kNrcHiddenLayers,
        kNrcInputNeurons,
        kNrcHiddenNeurons,
        kNrcOutputNeurons,
        CoopVecMatrixLayout::InferencingOptimal,
        CoopVecComponentType::Float16>(inferWeightsBuf, weightOffsets, biasOffsets);

    var hiddenAct = rtxns::mlp::LeakyReLUAct<half, kNrcHiddenNeurons>(half(0.01));
    var outAct = rtxns::mlp::LeakyReLUAct<half, kNrcOutputNeurons>(half(0.01));
    var y = model.forward(x, hiddenAct, outAct);
    float3 rad = float3(float(y[0]), float(y[1]), float(y[2]));
    return all(isfinite(rad)) ? clamp(rad, float3(0.0f, 0.0f, 0.0f), float3(32.0f, 32.0f, 32.0f)) : float3(0.0f, 0.0f, 0.0f);
}

// Blackwell hardware FP8 (FloatE4M3) Cooperative Vector inference path
float3 evalNrcRadianceFp8(
    ByteAddressBuffer inferWeightsFp8Buf,
    uint weightOffsets[3],
    uint biasOffsets[3],
    float3 worldPos,
    float3 normal,
    float3 viewDir,
    float3 diffAlbedo,
    float3 specAlbedo,
    float roughness,
    float specFlag)
{
    var x = encodeNrcInput(worldPos, normal, viewDir, diffAlbedo, specAlbedo, roughness, specFlag);

    var fp8Lo = CoopVec<half, kNrcHiddenNeurons>(half(-240.0));
    var fp8Hi = CoopVec<half, kNrcHiddenNeurons>(half(240.0));

    var h0 = coopVecMatMulAdd<half, kNrcHiddenNeurons>(
        x, CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, weightOffsets[0], CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, biasOffsets[0], CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
    h0 = min(max(max(h0, h0 * half(0.01)), fp8Lo), fp8Hi);

    var h1 = coopVecMatMulAdd<half, kNrcHiddenNeurons>(
        h0, CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, weightOffsets[1], CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, biasOffsets[1], CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
    h1 = min(max(max(h1, h1 * half(0.01)), fp8Lo), fp8Hi);

    var y = coopVecMatMulAdd<half, kNrcOutputNeurons>(
        h1, CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, weightOffsets[2], CoopVecComponentType::FloatE4M3,
        inferWeightsFp8Buf, biasOffsets[2], CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0);
    y = max(y, y * half(0.01));

    float3 rad = float3(float(y[0]), float(y[1]), float(y[2]));
    return all(isfinite(rad)) ? clamp(rad, float3(0.0f, 0.0f, 0.0f), float3(32.0f, 32.0f, 32.0f)) : float3(0.0f, 0.0f, 0.0f);
}
