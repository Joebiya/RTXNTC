/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

// FSR1 EASU (Edge-Adaptive Spatial Upsampling) Compute Shader
// Based on AMD FidelityFX Super Resolution 1.0
// This is a proper implementation of the Lanczos-based edge-adaptive upsampling

// Constants from CPU
cbuffer FSR1Constants : register(b0)
{
    uint4 Const0; // [0]=inputWidth, [1]=inputHeight, [2]=outputWidth, [3]=outputHeight
    uint4 Const1; // Reserved
    uint4 Const2; // Reserved
    uint4 Const3; // Reserved
}

// Input/Output textures
#if SINGLE_CHANNEL
Texture2D<float> InputTexture : register(t0);
RWTexture2D<float> OutputTexture : register(u0);
#else
Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);
#endif

SamplerState LinearSampler : register(s0);

// Helper functions
float AF1_AU1(uint a) { return asfloat(a); }

// Get texture dimensions
uint2 GetInputDimensions()
{
    uint w, h;
    InputTexture.GetDimensions(w, h);
    return uint2(w, h);
}

// Safe texture fetch with boundary clamping
#if SINGLE_CHANNEL
float3 FetchInput(int2 pos, uint2 dims)
{
    pos = clamp(pos, int2(0, 0), int2(dims) - int2(1, 1));
    float v = InputTexture.Load(int3(pos, 0));
    return float3(v, v, v);
}
#else
float3 FetchInput(int2 pos, uint2 dims)
{
    pos = clamp(pos, int2(0, 0), int2(dims) - int2(1, 1));
    return InputTexture.Load(int3(pos, 0)).rgb;
}
#endif

// Compute luma from RGB
float Luma(float3 c)
{
    return dot(c, float3(0.299, 0.587, 0.114));
}

// FSR1 EASU: 12-tap Lanczos-like filter with edge-adaptive weights
// The algorithm samples a 4x3 or 3x4 region and uses directional weights
float3 FsrEasuF(float2 pp, uint2 inputDims, float2 inputSize, float2 outputSize)
{
    // Calculate the position in the input texture
    float2 fp = pp * inputSize / outputSize;  // Position in input space
    
    // Get the integer and fractional parts
    float2 tc = floor(fp - 0.5) + 0.5;  // Center of the nearest input texel
    float2 frac = fp - tc;               // Fractional offset from center
    
    // Fetch 12 samples in a cross pattern (optimized for cache)
    //     sB sC
    //   sE sF sG sH
    //   sI sJ sK sL
    //     sN sO
    
    int2 base = int2(tc) - int2(1, 1);
    
    float3 sB = FetchInput(base + int2(1, 0), inputDims);
    float3 sC = FetchInput(base + int2(2, 0), inputDims);
    float3 sE = FetchInput(base + int2(0, 1), inputDims);
    float3 sF = FetchInput(base + int2(1, 1), inputDims);
    float3 sG = FetchInput(base + int2(2, 1), inputDims);
    float3 sH = FetchInput(base + int2(3, 1), inputDims);
    float3 sI = FetchInput(base + int2(0, 2), inputDims);
    float3 sJ = FetchInput(base + int2(1, 2), inputDims);
    float3 sK = FetchInput(base + int2(2, 2), inputDims);
    float3 sL = FetchInput(base + int2(3, 2), inputDims);
    float3 sN = FetchInput(base + int2(1, 3), inputDims);
    float3 sO = FetchInput(base + int2(2, 3), inputDims);
    
    // Compute luma for edge detection
    float bL = Luma(sB);
    float cL = Luma(sC);
    float eL = Luma(sE);
    float fL = Luma(sF);
    float gL = Luma(sG);
    float hL = Luma(sH);
    float iL = Luma(sI);
    float jL = Luma(sJ);
    float kL = Luma(sK);
    float lL = Luma(sL);
    float nL = Luma(sN);
    float oL = Luma(sO);
    
    // Compute local gradients for edge detection
    // Horizontal and vertical gradients
    float2 dir = float2(0.0, 0.0);
    
    // Accumulate gradient direction from 2x2 quads
    // Quad 1: sB,sC,sF,sG
    float2 dir1;
    dir1.x = (cL - bL) + (gL - fL);
    dir1.y = (fL - bL) + (gL - cL);
    
    // Quad 2: sF,sG,sJ,sK
    float2 dir2;
    dir2.x = (gL - fL) + (kL - jL);
    dir2.y = (jL - fL) + (kL - gL);
    
    // Quad 3: sE,sF,sI,sJ
    float2 dir3;
    dir3.x = (fL - eL) + (jL - iL);
    dir3.y = (iL - eL) + (jL - fL);
    
    // Quad 4: sG,sH,sK,sL
    float2 dir4;
    dir4.x = (hL - gL) + (lL - kL);
    dir4.y = (kL - gL) + (lL - hL);
    
    // Weight quads by distance to sample point
    float w1 = (1.0 - frac.x) * (1.0 - frac.y);
    float w2 = frac.x * (1.0 - frac.y);
    float w3 = (1.0 - frac.x) * frac.y;
    float w4 = frac.x * frac.y;
    
    dir = dir1 * w1 + dir2 * w2 + dir3 * w3 + dir4 * w4;
    
    // Normalize direction
    float dirLen = length(dir);
    dir = dirLen > 0.0001 ? dir / dirLen : float2(1.0, 0.0);
    
    // FSR1 Logic Update: Use Gradient Magnitude (dirLen) instead of Contrast
    // Contrast (max-min) is high for both edges and high-freq noise.
    // dirLen is high only for coherent edges.
    // This prevents blurring (stretching) on texture details.
    
    // Scale dirLen to match FSR1 sensitivity. 
    // A value of 0.5 luma difference is a very strong edge.
    float stretch = 1.0 + saturate(dirLen * 4.0);
    
    // Calculate weights for each sample based on distance to the interpolation point
    float3 samples[12];
    float2 offsets[12];
    
    samples[0] = sB;  offsets[0] = float2(0.0, -1.0) - frac;
    samples[1] = sC;  offsets[1] = float2(1.0, -1.0) - frac;
    samples[2] = sE;  offsets[2] = float2(-1.0, 0.0) - frac;
    samples[3] = sF;  offsets[3] = float2(0.0, 0.0) - frac;
    samples[4] = sG;  offsets[4] = float2(1.0, 0.0) - frac;
    samples[5] = sH;  offsets[5] = float2(2.0, 0.0) - frac;
    samples[6] = sI;  offsets[6] = float2(-1.0, 1.0) - frac;
    samples[7] = sJ;  offsets[7] = float2(0.0, 1.0) - frac;
    samples[8] = sK;  offsets[8] = float2(1.0, 1.0) - frac;
    samples[9] = sL;  offsets[9] = float2(2.0, 1.0) - frac;
    samples[10] = sN; offsets[10] = float2(0.0, 2.0) - frac;
    samples[11] = sO; offsets[11] = float2(1.0, 2.0) - frac;
    
    // Compute weights with edge-adaptive stretching
    float totalWeight = 0.0;
    float3 result = float3(0.0, 0.0, 0.0);
    
    // FSR1 Clamping: Use the nearest 4 samples (bilinear neighborhood) to prevent ringing
    // Since frac is in [0, 1], the nearest 4 samples are sF(3), sG(4), sJ(7), sK(8)
    float3 minC = min(min(samples[3], samples[4]), min(samples[7], samples[8]));
    float3 maxC = max(max(samples[3], samples[4]), max(samples[7], samples[8]));
    
    [unroll]
    for (int idx = 0; idx < 12; idx++)
    {
        // Apply directional stretch along the edge
        float2 stretched = offsets[idx];
        
        // Stretch perpendicular to edge direction
        float2 perp = float2(-dir.y, dir.x);
        float perpDist = dot(stretched, perp);
        float paraDist = dot(stretched, dir);
        
        // Apply less weight perpendicular to edges (sharpen along edges)
        stretched = perp * perpDist / stretch + dir * paraDist;
        
        // Compute distance
        float dist2 = dot(stretched, stretched);
        
        // FSR1 Lanczos approximation
        // w(x) = (25/16) * ( (2/5)*x^2 - 1 )^2 - (9/16)
        // This allows negative lobes which are essential for preserving sharpness
        float wt = 0.0;
        if (dist2 < 4.0)
        {
            float wc = 0.4 * dist2 - 1.0;
            wt = 1.5625 * (wc * wc) - 0.5625;
        }
        
        totalWeight += wt;
        result += samples[idx] * wt;
    }
    
    // Normalize
    result = totalWeight > 0.0 ? result / totalWeight : sF;
    
    // Clamp to neighborhood bounds to prevent ringing/noise
    result = clamp(result, minC, maxC);
    
    return result;
}

[numthreads(16, 16, 1)]
void main(uint3 DTid : SV_DispatchThreadID)
{
    // Get dimensions from constants
    float inputWidth = AF1_AU1(Const0.x);
    float inputHeight = AF1_AU1(Const0.y);
    float outputWidth = AF1_AU1(Const0.z);
    float outputHeight = AF1_AU1(Const0.w);
    
    // Skip if outside output bounds
    if (DTid.x >= uint(outputWidth) || DTid.y >= uint(outputHeight))
        return;
    
    uint2 inputDims = uint2(uint(inputWidth), uint(inputHeight));
    float2 inputSize = float2(inputWidth, inputHeight);
    float2 outputSize = float2(outputWidth, outputHeight);
    
    // Position in output texture (center of pixel)
    float2 pp = float2(DTid.xy) + 0.5;
    
    // Apply FSR EASU
    float3 color = FsrEasuF(pp, inputDims, inputSize, outputSize);
    
#if SINGLE_CHANNEL
    OutputTexture[DTid.xy] = color.r;
#else
    // Preserve alpha from bilinear sample
    float2 uv = pp / outputSize;
    float alpha = InputTexture.SampleLevel(LinearSampler, uv, 0).a;
    OutputTexture[DTid.xy] = float4(color, alpha);
#endif
}
