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

#include <libntc/ntc.h>
#include <nvrhi/nvrhi.h>
#include <filesystem>
#include <unordered_map>
#include <ntc-utils/DeviceUtils.h>

#include "feedbackmanager/include/FeedbackManager.h"

struct TextureTranscodeTask;
struct NtcMaterial;
class GraphicsDecompressionPass;
class GraphicsBlockCompressionPass;
class FSR1UpscalePass;

// Bitmask enum for selecting which texture types should use FSR1 upscaling
// (decompress to mip level 1 resolution, then upscale via FSR1 EASU)
enum FSR1TextureTypeMask : uint32_t
{
    FSR1_TEXTURE_NONE           = 0,
    FSR1_TEXTURE_BASE_COLOR     = (1 << 0),  // Albedo / Base Color texture
    FSR1_TEXTURE_NORMAL         = (1 << 1),  // Normal map
    FSR1_TEXTURE_METALROUGH     = (1 << 2),  // Metallic-Roughness / Specular-Glossiness
    FSR1_TEXTURE_OCCLUSION      = (1 << 3),  // Ambient Occlusion
    FSR1_TEXTURE_EMISSIVE       = (1 << 4),  // Emissive texture
    FSR1_TEXTURE_TRANSMISSION   = (1 << 5),  // Transmission texture
    FSR1_TEXTURE_OPACITY        = (1 << 6),  // Opacity / Alpha Mask texture

    // Convenience combinations
    FSR1_TEXTURE_ALL            = 0x7F,      // All texture types
    FSR1_TEXTURE_COLOR_ONLY     = FSR1_TEXTURE_BASE_COLOR,  // Only base color
    FSR1_TEXTURE_COLOR_AND_AO   = FSR1_TEXTURE_BASE_COLOR | FSR1_TEXTURE_OCCLUSION,  // Base color + AO (default)
};

#define MAX_TILES_PER_FRAME 32
#define TRANSCODE_BATCH_SIZE 8

namespace donut::engine
{
    struct LoadedTexture;
    class Scene;
}

struct TranscodeTileInfo
{
    NtcMaterial* material;
    nvfeedback::FeedbackTextureTileInfo tileInfo;
};

namespace ntc
{
    class IContext;
    class IStream;
    class ITextureSetMetadata;
}

struct MaterialChannelMap
{
    std::array<ntc::ShuffleSource, NTC_MAX_CHANNELS> swizzle;
};

typedef std::array<int, size_t(ntc::InferenceWeightType::Count)> WeightTypeHistogram;

class NtcMaterialLoader
{
public:
    NtcMaterialLoader(nvrhi::IDevice* device)
        : m_device(device)
    { }
    
    bool Init(bool enableCoopVec, bool enableGpuDeflate, bool debug, nvrhi::ITexture* dummyTexture,
              bool enableFSR1Upscale = false);
    
    // Enable/disable FSR1 upscaling for texture decompression
    void SetFSR1UpscaleEnabled(bool enabled) { m_enableFSR1Upscale = enabled; }
    bool IsFSR1UpscaleEnabled() const { return m_enableFSR1Upscale; }

    // Get/Set which texture types should use FSR1 upscaling
    // This is a bitmask of FSR1TextureTypeMask values
    void SetFSR1TextureTypeMask(uint32_t mask) { m_fsr1TextureTypeMask = mask; }
    uint32_t GetFSR1TextureTypeMask() const { return m_fsr1TextureTypeMask; }

    bool IsCooperativeVectorSupported() const { return m_coopVec; }

    bool LoadMaterialsForScene(donut::engine::Scene& scene, std::filesystem::path const& materialDir, 
        bool enableInferenceOnLoad, bool enableBlockCompression, bool enableInferenceOnSample,
        bool enableInferenceOnFeedback, std::shared_ptr<nvfeedback::FeedbackManager> feedbackManager);

    bool TranscodeTiles(const std::vector<TranscodeTileInfo>& tiles, nvrhi::ICommandList* commandList,
        bool enableBlockCompression);

    WeightTypeHistogram const& GetWeightTypeHistogram() const { return m_weightTypeHistogram; }

private:
    nvrhi::DeviceHandle m_device;
    nvrhi::CommandListHandle m_commandList;

    ntc::ContextWrapper m_ntcContext;

    std::unique_ptr<GDeflateFeatures> m_gdeflateFeatures;

    bool m_coopVec = false;
    WeightTypeHistogram m_weightTypeHistogram;

    std::shared_ptr<donut::engine::LoadedTexture> m_dummyTexture;

    std::shared_ptr<GraphicsDecompressionPass> m_graphicsDecompressionPass;
    std::shared_ptr<GraphicsBlockCompressionPass> m_graphicsBlockCompressionPass;
    std::shared_ptr<FSR1UpscalePass> m_fsr1UpscalePass;
    bool m_enableFSR1Upscale = false;
    uint32_t m_fsr1TextureTypeMask = FSR1_TEXTURE_COLOR_AND_AO;  // Default: only base color and AO use FSR1

    nvrhi::BufferHandle m_weightUploadBuffer;

    // Textures for tile-based decompression and recompression
    uint32_t m_texTileColorR8Offset = 0;
    uint32_t m_texTileColorRGBAOffset = 0;
    uint32_t m_texTileBlocksRGOffset = 0;
    uint32_t m_texTileBlocksRGBAOffset = 0;
    std::vector<nvrhi::TextureHandle> m_texTranscodeTiles;

    bool TranscodeMaterial(ntc::IContext* context, ntc::IStream* ntcFile,
        ntc::ITextureSetMetadata* textureSetMetadata, NtcMaterial& material, nvrhi::ICommandList* commandList,
        bool enableBlockCompression);
    
    // New version with FSR1 upscaling support:
    // Decompress to half resolution, then upscale to full resolution using FSR1
    bool TranscodeMaterialWithFSR1(ntc::IContext* context, ntc::IStream* ntcFile,
        ntc::ITextureSetMetadata* textureSetMetadata, NtcMaterial& material, nvrhi::ICommandList* commandList,
        bool enableBlockCompression);

    bool PrepareMaterialForInferenceOnSample(ntc::IStream* ntcFile,
        ntc::ITextureSetMetadata* textureSetMetadata, NtcMaterial& material, nvrhi::ICommandList* commandList);

    bool PrepareFeedbackMaterial(std::shared_ptr<nvfeedback::FeedbackManager> feedbackManager,
        ntc::ITextureSetMetadata* textureSetMetadata, NtcMaterial& material, bool enableBlockCompression);

    bool CreateAndLoadModeBufferForTexture(ntc::IContext* ntcContext, ntc::IStream* ntcFile,
        ntc::ITextureSetMetadata* textureSetMetadata, TextureTranscodeTask& transcodeTask,
        nvrhi::ICommandList* commandList, std::string const& materialTextureName);
};