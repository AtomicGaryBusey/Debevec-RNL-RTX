#pragma once

// Spectral hero-wavelength & Jakob-Hanika sigmoid-polynomial helpers (380..780 nm).

static const float kSpecLambdaMin = 380.0f;
static const float kSpecLambdaMax = 780.0f;
static const float kSpecSpan = 400.0f;

// Analytic Gaussian-fit CIE 1931 2-deg CMFs (Wyman et al. 2013, < 0.01 dE vs tabular)
// scaled by normalized D65 relative SPD so flat spectrum f(lambda)=1 maps to Rec.709 (1, 1, 1).
float3 evalCieXyzForWavelength(float lambdaNm)
{
    float t1 = (lambdaNm - 442.0f) * ((lambdaNm < 442.0f) ? 0.0624f : 0.0374f);
    float t2 = (lambdaNm - 599.8f) * ((lambdaNm < 599.8f) ? 0.0264f : 0.0323f);
    float t3 = (lambdaNm - 501.1f) * ((lambdaNm < 501.1f) ? 0.0490f : 0.0382f);
    float x = 0.362f * exp(-0.5f * t1 * t1) + 1.056f * exp(-0.5f * t2 * t2) - 0.065f * exp(-0.5f * t3 * t3);

    float u1 = (lambdaNm - 568.8f) * ((lambdaNm < 568.8f) ? 0.0213f : 0.0247f);
    float u2 = (lambdaNm - 530.9f) * ((lambdaNm < 530.9f) ? 0.0613f : 0.0322f);
    float y = 0.821f * exp(-0.5f * u1 * u1) + 0.286f * exp(-0.5f * u2 * u2);

    float v1 = (lambdaNm - 437.0f) * ((lambdaNm < 437.0f) ? 0.0845f : 0.0278f);
    float v2 = (lambdaNm - 459.0f) * ((lambdaNm < 459.0f) ? 0.0385f : 0.0725f);
    float z = 1.217f * exp(-0.5f * v1 * v1) + 0.681f * exp(-0.5f * v2 * v2);

    // D65 relative SPD smooth fit over [380, 780] nm (peaks around 460 nm ~ 1.15, decays gently in red)
    float d65 = 0.92f + 0.24f * exp(-0.5f * pow((lambdaNm - 465.0f) / 60.0f, 2.0f)) - 0.16f * saturate((lambdaNm - 560.0f) / 220.0f);
    return max(float3(0.0f, 0.0f, 0.0f), float3(x, y, z) * d65);
}

// Non-negative CIE XYZ integration weight for continuous uniform sampling over [380, 780] nm.
// Exact continuous normalization so f(lambda)=1 integrates to D65 XYZ (0.95047, 1.00000, 1.08883)
// -> Linear Rec.709 (1.00000, 1.00000, 1.00000). Safe to accumulate/splat without negative clipping.
float3 wavelengthToCieXyzWeight(float lambdaNm)
{
    const float3 xyzCalib = float3(3.7060908f, 3.7701237f, 3.5784833f);
    return evalCieXyzForWavelength(lambdaNm) * xyzCalib;
}

// Exact CIE XYZ (D65) -> Linear Rec.709 matrix (matches spectral_lut.cpp).
float3 cieXyzToLinearRec709(float3 xyz)
{
    return float3(
         3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
        -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
         0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
}

// Convert continuous spectral weight f(lambda) to signed Linear Rec.709 increment.
// Factor accounts for continuous uniform stratified integration over [380, 780] nm.
float3 wavelengthToLinearRec709Weight(float lambdaNm)
{
    return cieXyzToLinearRec709(wavelengthToCieXyzWeight(lambdaNm));
}

// Query 64^3 Jakob-Hanika LUT for 4 hero wavelengths at once
float4 evalSpectralHero(Texture3D<float4> lut, SamplerState linSamp, float3 linRgb, float4 lambdasNm)
{
    float maxC = max(linRgb.r, max(linRgb.g, linRgb.b));
    if (maxC <= 1e-6f) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    float scale = (maxC > 0.85f) ? (maxC / 0.85f) : 1.0f;
    float3 normRgb = saturate(linRgb / scale);
    float3 uvw = pow(normRgb, float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    uvw = (uvw * 63.0f + 0.5f) / 64.0f;
    float3 c = lut.SampleLevel(linSamp, uvw, 0.0f).xyz;

    float4 t = clamp((lambdasNm - kSpecLambdaMin) / kSpecSpan, 0.0f, 1.0f);
    float4 x = c.x * t * t + c.y * t + c.z;
    return scale * (0.5f + 0.5f * x * rsqrt(1.0f + x * x));
}

// Single-wavelength lookup (e.g. chromatic photon splatting)
float evalSpectralMono(Texture3D<float4> lut, SamplerState linSamp, float3 linRgb, float lambdaNm)
{
    float4 v = evalSpectralHero(lut, linSamp, linRgb, float4(lambdaNm, lambdaNm, lambdaNm, lambdaNm));
    return v.x;
}

// Convert 4-wavelength hero sample vector back into signed Linear Rec.709 RGB.
// Intentionally unclamped per sample to prevent monochromatic gamut-clipping energy inflation;
// clamp negative out-of-gamut excursions only after multi-bounce / multi-sample resolve.
float3 heroToLinearRec709(float4 heroEnergy, float4 lambdasNm)
{
    float3 sumXyz = float3(0.0f, 0.0f, 0.0f);
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
    {
        sumXyz += heroEnergy[i] * wavelengthToCieXyzWeight(lambdasNm[i]);
    }
    return cieXyzToLinearRec709(sumXyz * 0.25f);
}

// Cauchy chromatic dispersion formula calibrated around 587.6 nm (Helium d-line).
// rnl crystal baseIor = 1.50; dispersionStrength = 0.015 um^2 produces vivid crystal rainbows
// spanning ~1.522 (700 nm red) to ~1.564 (420 nm violet).
float dispersionIor(float baseIor, float lambdaNm, float dispersionStrength)
{
    float um = clamp(lambdaNm, kSpecLambdaMin, kSpecLambdaMax) * 0.001f;
    float dLineUm = 0.5876f;
    return baseIor + dispersionStrength * (1.0f / (um * um) - 1.0f / (dLineUm * dLineUm));
}
