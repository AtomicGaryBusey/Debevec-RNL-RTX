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

    float wCur = (pc.currentStep <= 1.5f) ? float(gWeightsTrain.Load<half>(i * 2u)) : gWeightsMasterFp32[i];
    if (!isfinite(wCur)) wCur = 0.0f;

    if (isfinite(grad))
    {
        // Clamp unscaled grad safely after AdamAccessor unscales by kNrcLossScale inside step()
        grad = clamp(grad, -kNrcLossScale, kNrcLossScale);

        var m1 = StructuredFloatAccessor(gAdamMoments1);
        var m2 = StructuredFloatAccessor(gAdamMoments2);
        var adam = optimizers::AdamAccessor<StructuredFloatAccessor>(m1, m2, pc.learningRate, kNrcLossScale);

        float nextW = adam.step(wCur, i, grad, pc.currentStep);
        if (isfinite(nextW))
        {
            nextW = clamp(nextW, -8.0f, 8.0f);
            gWeightsMasterFp32[i] = nextW;
            gWeightsTrain.Store<half>(i * 2u, half(nextW));
            return;
        }
    }
    gWeightsMasterFp32[i] = wCur;
    gWeightsTrain.Store<half>(i * 2u, half(wCur));
}
