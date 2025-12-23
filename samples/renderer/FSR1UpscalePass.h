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

#pragma once

#include <nvrhi/nvrhi.h>
#include <donut/engine/BindingCache.h>

// FSR1 EASU (Edge-Adaptive Spatial Upsampling) constants
struct FSR1EasuConstants
{
    uint32_t const0[4]; // Input size info
    uint32_t const1[4]; // Output size info
    uint32_t const2[4]; // Filter constants
    uint32_t const3[4]; // Filter constants
};

// FSR1 RCAS (Robust Contrast Adaptive Sharpening) constants
struct FSR1RcasConstants
{
    uint32_t const0[4]; // Sharpening parameters
};

// FSR1 Upscale Pass for texture super-resolution
// This class implements AMD FSR1 algorithm for texture upscaling during NTC decompression
class FSR1UpscalePass
{
public:
    FSR1UpscalePass(nvrhi::IDevice* device)
        : m_device(device)
        , m_bindingCache(device)
    { }

    // Initialize the FSR1 upscale pass (create pipelines, layouts, etc.)
    bool Init();

    // Execute FSR1 EASU pass to upscale texture from half resolution to full resolution
    // @param commandList - Command list to record the dispatch
    // @param inputTexture - Half resolution input texture (from NTC decompression)
    // @param outputTexture - Full resolution output texture
    // @param inputWidth - Width of input texture
    // @param inputHeight - Height of input texture  
    // @param outputWidth - Width of output texture
    // @param outputHeight - Height of output texture
    // @param inputMipLevel - Mip level to read from input texture
    // @param outputMipLevel - Mip level to write to output texture
    // @param numChannels - Number of channels (1 for R8, 4 for RGBA8)
    // @param isSRGB - Whether to use sRGB color space
    bool ExecuteEASU(nvrhi::ICommandList* commandList,
                     nvrhi::ITexture* inputTexture,
                     nvrhi::ITexture* outputTexture,
                     uint32_t inputWidth, uint32_t inputHeight,
                     uint32_t outputWidth, uint32_t outputHeight,
                     uint32_t inputMipLevel = 0,
                     uint32_t outputMipLevel = 0,
                     int numChannels = 4,
                     bool isSRGB = false);

    // Execute FSR1 RCAS pass for sharpening (optional, can be used after EASU)
    // @param commandList - Command list to record the dispatch
    // @param inputTexture - Input texture to sharpen
    // @param outputTexture - Sharpened output texture  
    // @param width - Width of the texture
    // @param height - Height of the texture
    // @param sharpness - Sharpening strength (0.0 = max sharpening, 1.0 = no sharpening)
    // @param mipLevel - Mip level to process
    // @param numChannels - Number of channels (1 for R8, 4 for RGBA8)
    bool ExecuteRCAS(nvrhi::ICommandList* commandList,
                     nvrhi::ITexture* inputTexture,
                     nvrhi::ITexture* outputTexture,
                     uint32_t width, uint32_t height,
                     float sharpness = 0.25f,
                     uint32_t mipLevel = 0,
                     int numChannels = 4);

    void ClearBindingSetCache() { m_bindingCache.Clear(); }

private:
    nvrhi::DeviceHandle m_device;
    donut::engine::BindingCache m_bindingCache;
    
    // EASU pipeline and layouts
    nvrhi::ComputePipelineHandle m_easuPipeline_RGBA;
    nvrhi::ComputePipelineHandle m_easuPipeline_R;
    nvrhi::BindingLayoutHandle m_easuBindingLayout;
    
    // RCAS pipeline and layouts
    nvrhi::ComputePipelineHandle m_rcasPipeline_RGBA;
    nvrhi::ComputePipelineHandle m_rcasPipeline_R;
    nvrhi::BindingLayoutHandle m_rcasBindingLayout;
    
    // Constant buffer
    nvrhi::BufferHandle m_constantBuffer;
    
    // Sampler for input texture
    nvrhi::SamplerHandle m_linearSampler;
    
    // Helper functions to setup FSR1 constants
    void SetupEasuConstants(FSR1EasuConstants& constants,
                           uint32_t inputWidth, uint32_t inputHeight,
                           uint32_t outputWidth, uint32_t outputHeight);
    void SetupRcasConstants(FSR1RcasConstants& constants, float sharpness);
};
