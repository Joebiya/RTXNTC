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

// FSR1 RCAS (Robust Contrast Adaptive Sharpening) Compute Shader
// Based on AMD FidelityFX CAS/RCAS algorithm

// Constants from CPU
cbuffer FSR1Constants : register(b0)
{
    uint4 Const0; // Const0.x = sharpness (as float bits), 0.0 = max, 1.0 = none
}

// Input/Output textures
#if SINGLE_CHANNEL
Texture2D<float> InputTexture : register(t0);
RWTexture2D<float> OutputTexture : register(u0);
#else
Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);
#endif

// Helper functions
float AF1_AU1(uint a) { return asfloat(a); }

// Get texture dimensions
uint2 GetTextureDimensions()
{
    uint w, h;
    InputTexture.GetDimensions(w, h);
    return uint2(w, h);
}

// Safe texture load with boundary clamping
#if SINGLE_CHANNEL
float3 SafeLoad(int2 pos, uint2 dims)
{
    pos = clamp(pos, int2(0, 0), int2(dims) - int2(1, 1));
    float v = InputTexture.Load(int3(pos, 0));
    return float3(v, v, v);
}
#else
float3 SafeLoad(int2 pos, uint2 dims)
{
    pos = clamp(pos, int2(0, 0), int2(dims) - int2(1, 1));
    return InputTexture.Load(int3(pos, 0)).rgb;
}
#endif

// FSR1 RCAS: Contrast Adaptive Sharpening
// Uses a 3x3 neighborhood to apply edge-aware sharpening
float3 FsrRcasF(int2 pos, uint2 dims, float sharpness)
{
    // If sharpness >= 1.0, no sharpening - return center pixel
    if (sharpness >= 1.0)
    {
        return SafeLoad(pos, dims);
    }
    
    // Load 3x3 neighborhood (cross pattern is sufficient for RCAS)
    //   a b c
    //   d e f
    //   g h i
    
    float3 a = SafeLoad(pos + int2(-1, -1), dims);
    float3 b = SafeLoad(pos + int2( 0, -1), dims);
    float3 c = SafeLoad(pos + int2( 1, -1), dims);
    float3 d = SafeLoad(pos + int2(-1,  0), dims);
    float3 e = SafeLoad(pos, dims);  // Center
    float3 f = SafeLoad(pos + int2( 1,  0), dims);
    float3 g = SafeLoad(pos + int2(-1,  1), dims);
    float3 h = SafeLoad(pos + int2( 0,  1), dims);
    float3 i = SafeLoad(pos + int2( 1,  1), dims);
    
    // Compute min/max of the cross (b, d, e, f, h)
    float3 mnCross = min(min(min(b, d), min(e, f)), h);
    float3 mxCross = max(max(max(b, d), max(e, f)), h);
    
    // Compute min/max including corners
    float3 mn = min(min(min(a, c), min(g, i)), mnCross);
    float3 mx = max(max(max(a, c), max(g, i)), mxCross);
    
    // Compute the sharpening amount based on local contrast
    // FSR1 RCAS Logic: Limit sharpening based on available headroom (distance to min/max)
    // This prevents the sharpened pixel from exceeding the local neighborhood bounds.
    float3 range = mx - mn;
    // Avoid division by zero if range is tiny
    // Use step() for vector-compatible conditional logic and max() for safe division
    float3 amp = step(1.0e-6, range) * saturate(min(mx - e, e - mn) / max(range, 1.0e-6));
    
    // The sharpening weight - negative means sharpening
    // We compute: output = e + w * (e - avg_neighbors)
    // Which is equivalent to: output = e * (1 + 4w) - w * (b + d + f + h)
    
    // Base sharpening strength (0 to 0.25)
    // AMD's RCAS uses about 0.25 max
    float baseStrength = 0.25 * (1.0 - sharpness);
    
    // Modulate by local contrast (per-channel)
    float3 w = amp * baseStrength;
    
    // Apply sharpening using Laplacian
    // Laplacian = center - average of neighbors
    // For cross pattern: Laplacian = 4*e - (b + d + f + h)
    float3 laplacian = 4.0 * e - (b + d + f + h);
    
    // Add sharpening
    float3 result = e + w * laplacian * 0.25;
    
    // Clamp to prevent ringing artifacts
    // The result should stay within [mn, mx] of the neighborhood
    result = clamp(result, mn, mx);
    
    return result;
}

[numthreads(16, 16, 1)]
void main(uint3 DTid : SV_DispatchThreadID)
{
    uint2 dims = GetTextureDimensions();
    
    // Skip if outside texture bounds
    if (DTid.x >= dims.x || DTid.y >= dims.y)
        return;
    
    // Get sharpness from constants
    float sharpness = AF1_AU1(Const0.x);
    
    // Apply RCAS
    float3 color = FsrRcasF(int2(DTid.xy), dims, sharpness);
    
#if SINGLE_CHANNEL
    OutputTexture[DTid.xy] = color.r;
#else
    // Preserve alpha
    float alpha = InputTexture.Load(int3(DTid.xy, 0)).a;
    OutputTexture[DTid.xy] = float4(color, alpha);
#endif
}
