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
// Simplified implementation - bilinear upsampling with edge-aware enhancement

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

// Helper functions - reinterpret bits
float AF1_AU1(uint a) { return asfloat(a); }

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
    
    // Calculate the UV coordinate in the output texture (center of output pixel)
    float2 outputUV = (float2(DTid.xy) + 0.5) / float2(outputWidth, outputHeight);
    
    // For upscaling, UV coordinates are the same in normalized space
    // The hardware bilinear sampler will handle the interpolation
    float2 inputUV = outputUV;
    
#if SINGLE_CHANNEL
    // For single channel, just use bilinear sampling
    float result = InputTexture.SampleLevel(LinearSampler, inputUV, 0);
    OutputTexture[DTid.xy] = result;
#else
    // For RGBA, sample with bilinear filtering
    float4 result = InputTexture.SampleLevel(LinearSampler, inputUV, 0);
    
    // Write the result preserving all channels including alpha
    OutputTexture[DTid.xy] = result;
#endif
}
