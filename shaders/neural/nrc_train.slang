#include "../common/nrc_common.slang"

import CooperativeVectorFunctions;
import Activation;
import MLP;
import Loss;

struct NrcTrainPush
{
    uint4 weightOffsets; // .xyz = 3 layer matrix offsets
    uint4 biasOffsets;   // .xyz = 3 layer bias offsets
    uint maxSamples;
    float learningRate;
    float currentStep;
    uint totalHalfParams;
};
[[vk::push_constant]] ConstantBuffer<NrcTrainPush> pc;

[[vk::binding(0, 0)]] ByteAddressBuffer gWeightsTrain;
[[vk::binding(1, 0)]] RWByteAddressBuffer gGradsTrain;
[[vk::binding(2, 0)]] StructuredBuffer<NrcTrainSample> gSamples;
[[vk::binding(3, 0)]] RWStructuredBuffer<NrcCounters> gCounters;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gStepState;

[shader("compute")]
[numthreads(64, 1, 1)]
void csNrcTrain(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint avail = min(gCounters[0].sampleCount, min(pc.maxSamples, kNrcMaxSamples));
    if (avail == 0u || idx >= avail) return;
    if (idx == 0u)
    {
        gStepState[0] = gStepState[0] + 1u;
    }

    NrcTrainSample s = gSamples[idx];
    if (s.valid == 0u || any(!isfinite(s.targetRad)) || any(!isfinite(s.worldPos))) return;

    var x = encodeNrcInput(s.worldPos, s.normal, s.viewDir, s.diffAlbedo, s.specAlbedo, s.roughness, s.specFlag);

    uint wOff[3] = { pc.weightOffsets.x, pc.weightOffsets.y, pc.weightOffsets.z };
    uint bOff[3] = { pc.biasOffsets.x, pc.biasOffsets.y, pc.biasOffsets.z };

    var model = rtxns::mlp::TrainingMLP<
        half,
        kNrcHiddenLayers,
        kNrcInputNeurons,
        kNrcHiddenNeurons,
        kNrcOutputNeurons,
        CoopVecMatrixLayout::TrainingOptimal,
        CoopVecComponentType::Float16>(gWeightsTrain, gGradsTrain, wOff, bOff);

    var hiddenAct = rtxns::mlp::LeakyReLUAct<half, kNrcHiddenNeurons>(half(0.01));
    var outAct = rtxns::mlp::LeakyReLUAct<half, kNrcOutputNeurons>(half(0.01));

    var predVec = model.forward(x, hiddenAct, outAct);

    float4 target = float4(clamp(s.targetRad, float3(0.0f, 0.0f, 0.0f), float3(32.0f, 32.0f, 32.0f)), 0.0f);
    float4 pred = float4(float(predVec[0]), float(predVec[1]), float(predVec[2]), float(predVec[3]));
    if (any(!isfinite(pred))) return;

    // Detached-prediction relative L2 loss (Mueller et al. 2021): unbiased on noisy 1-SPP MC targets
    float invBatch = kNrcLossScale / float(max(1u, avail));
    float3 predPos = max(float3(0.0f, 0.0f, 0.0f), pred.xyz);
    float relDenom = dot(predPos, predPos) + 0.01f;
    float4 grad = float4((pred.xyz - target.xyz) * (2.0f * invBatch / relDenom), 0.0f);
    if (any(!isfinite(grad))) return;

    grad = clamp(grad, float4(-64.0f, -64.0f, -64.0f, -64.0f), float4(64.0f, 64.0f, 64.0f, 64.0f));
    model.backward(x, hiddenAct, outAct, CoopVec<half, 4>(half(grad.x), half(grad.y), half(grad.z), half(0.0)));

    float3 diff = predPos - target.xyz;
    float relErr = dot(diff, diff) / relDenom;
    if (isfinite(relErr) && idx < 64u)
    {
        // Lightweight diagnostic loss telemetry from first 64 threads to avoid heavy atomic contention
        float cur = clamp(relErr, 0.0f, 10.0f);
        uint fixedVal = uint(cur * 1000.0f);
        uint prev;
        InterlockedAdd(gCounters[0].lossCount, 1u, prev);
        uint waveFixed = WaveActiveSum(fixedVal);
        if (WaveIsFirstLane())
        {
            uint dummy;
            InterlockedAdd(gCounters[0].lossFixedSum, waveFixed, dummy);
        }
    }
}
