#include "../common/nrc_common.slang"

import Optimizers;

struct NrcTrainPush
{
    uint4 weightOffsets;
    uint4 biasOffsets;
    uint maxSamples;
    float learningRate;
    float currentStep;
    uint totalHalfParams;
};
[[vk::push_constant]] ConstantBuffer<NrcTrainPush> pc;

[[vk::binding(0, 0)]] RWByteAddressBuffer gWeightsTrain;
[[vk::binding(1, 0)]] RWByteAddressBuffer gGradsTrain;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gWeightsMasterFp32;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gAdamMoments1;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gAdamMoments2;
[[vk::binding(5, 0)]] StructuredBuffer<NrcCounters> gCounters;
[[vk::binding(6, 0)]] StructuredBuffer<uint> gStepState;

struct StructuredFloatAccessor : optimizers::IBufferAccessor
{
    RWStructuredBuffer<float> buf;
    __init(RWStructuredBuffer<float> b) { buf = b; }
    float get(uint index) { return buf[index]; }
    void set(uint index, float value) { buf[index] = value; }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void csNrcAdam(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= pc.totalHalfParams) return;

    float grad = float(gGradsTrain.Load<half>(i * 2u));
    gGradsTrain.Store<half>(i * 2u, half(0.0));

    // Skip optimizer update on 0-sample (e.g. sky-only) frames so weights and Adam moments stay clean
    if (gCounters[0].sampleCount == 0u) return;

    float wCur = gWeightsMasterFp32[i];
    if (!isfinite(wCur))
    {
        wCur = float(gWeightsTrain.Load<half>(i * 2u));
        if (!isfinite(wCur)) wCur = 0.0f;
    }

    // Recover from any poisoned Adam moments automatically
    if (!isfinite(gAdamMoments1[i])) gAdamMoments1[i] = 0.0f;
    if (!isfinite(gAdamMoments2[i]) || gAdamMoments2[i] < 0.0f) gAdamMoments2[i] = 0.0f;

    float effStep = float(max(1u, gStepState[0]));

    if (isfinite(grad))
    {
        // Clamp unscaled grad safely after AdamAccessor unscales by kNrcLossScale inside step()
        grad = clamp(grad, -kNrcLossScale, kNrcLossScale);

        var m1 = StructuredFloatAccessor(gAdamMoments1);
        var m2 = StructuredFloatAccessor(gAdamMoments2);
        var adam = optimizers::AdamAccessor<StructuredFloatAccessor>(m1, m2, pc.learningRate, kNrcLossScale);

        float nextW = adam.step(wCur, i, grad, effStep);
        if (isfinite(nextW))
        {
            nextW = clamp(nextW, -8.0f, 8.0f);
            gWeightsMasterFp32[i] = nextW;
            gWeightsTrain.Store<half>(i * 2u, half(nextW));
            return;
        }
        gAdamMoments1[i] = 0.0f;
        gAdamMoments2[i] = 0.0f;
    }
    gWeightsMasterFp32[i] = wCur;
    gWeightsTrain.Store<half>(i * 2u, half(wCur));
}
