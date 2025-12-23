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
// Based on AMD FidelityFX Super Resolution 1.0

// Constants from CPU
cbuffer FSR1Constants : register(b0)
{
    uint4 Const0; // Sharpening parameters
}

// Input/Output textures
#if SINGLE_CHANNEL
Texture2D<float> InputTexture : register(t0);
RWTexture2D<float> OutputTexture : register(u0);
#else
Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);
#endif

// Helper functions - reinterpret bits
float AF1_AU1(uint a) { return asfloat(a); }

// Main RCAS function
float3 FsrRcasF(uint2 ip, uint4 con0)
{
    // Load center and neighbors
    int2 sp = int2(ip);
    
#if SINGLE_CHANNEL
    float b = InputTexture.Load(int3(sp.x, sp.y - 1, 0));
    float d = InputTexture.Load(int3(sp.x - 1, sp.y, 0));
    float e = InputTexture.Load(int3(sp, 0));
    float f = InputTexture.Load(int3(sp.x + 1, sp.y, 0));
    float h = InputTexture.Load(int3(sp.x, sp.y + 1, 0));
    
    float3 bC = float3(b, b, b);
    float3 dC = float3(d, d, d);
    float3 eC = float3(e, e, e);
    float3 fC = float3(f, f, f);
    float3 hC = float3(h, h, h);
#else
    float3 bC = InputTexture.Load(int3(sp.x, sp.y - 1, 0)).rgb;
    float3 dC = InputTexture.Load(int3(sp.x - 1, sp.y, 0)).rgb;
    float3 eC = InputTexture.Load(int3(sp, 0)).rgb;
    float3 fC = InputTexture.Load(int3(sp.x + 1, sp.y, 0)).rgb;
    float3 hC = InputTexture.Load(int3(sp.x, sp.y + 1, 0)).rgb;
#endif
    
    // Luma times 2
    float bL = bC.g + 0.5 * (bC.r + bC.b);
    float dL = dC.g + 0.5 * (dC.r + dC.b);
    float eL = eC.g + 0.5 * (eC.r + eC.b);
    float fL = fC.g + 0.5 * (fC.r + fC.b);
    float hL = hC.g + 0.5 * (hC.r + hC.b);
    
    // Noise detection
    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    nz = saturate(abs(nz) * rcp(max(max(max(bL, dL), max(eL, fL)), hL) - min(min(min(bL, dL), min(eL, fL)), hL) + (1.0/256.0)));
    nz = -0.5 * nz + 1.0;
    
    // Min and max of ring
    float3 mn4 = min(min(bC, dC), min(fC, hC));
    float3 mx4 = max(max(bC, dC), max(fC, hC));
    
    // Immediate constants for peak sharpening
    float2 peakC = float2(1.0, -4.0);
    
    // Limiters
    float3 hitMin = mn4 * rcp(4.0 * mx4);
    float3 hitMax = (peakC.x - mx4) * rcp(4.0 * mn4 + peakC.y);
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-AF1_AU1(con0.x), min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * nz;
    
    // Apply
    float rcpL = rcp(4.0 * lobe + 1.0);
    float3 pix = (lobe * (bC + dC + fC + hC) + eC) * rcpL;
    
    return pix;
}

[numthreads(16, 16, 1)]
void main(uint3 DTid : SV_DispatchThreadID)
{
    float3 color = FsrRcasF(DTid.xy, Const0);
    
#if SINGLE_CHANNEL
    OutputTexture[DTid.xy] = color.r;
#else
    OutputTexture[DTid.xy] = float4(color, 1.0);
#endif
}
