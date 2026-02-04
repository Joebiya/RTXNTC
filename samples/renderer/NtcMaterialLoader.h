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
#include <functional>
#include <ntc-utils/DeviceUtils.h>

#include <memory>

#include "feedbackmanager/include/FeedbackManager.h"

#if defined(NTC_ENABLE_TENSORRT_SR) && NTC_ENABLE_TENSORRT_SR
#include "SuperResolutionTRT.h"
#endif

struct TextureTranscodeTask;
struct NtcMaterial;
class GraphicsDecompressionPass;
class GraphicsBlockCompressionPass;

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

    ~NtcMaterialLoader();
    
    bool Init(bool enableCoopVec, bool enableGpuDeflate, bool debug, nvrhi::ITexture* dummyTexture,
        bool enableTensorRtSr = true, const char* srEnginePath = nullptr, bool enableSrTimings = true, bool enableSrDump = true);

    bool IsCooperativeVectorSupported() const { return m_coopVec; }

    bool LoadMaterialsForScene(donut::engine::Scene& scene, std::filesystem::path const& materialDir, 
        bool enableInferenceOnLoad, bool enableBlockCompression, bool enableInferenceOnSample,
        bool enableInferenceOnFeedback, std::shared_ptr<nvfeedback::FeedbackManager> feedbackManager);

    bool TranscodeTiles(const std::vector<TranscodeTileInfo>& tiles, nvrhi::ICommandList* commandList,
        bool enableBlockCompression);

    WeightTypeHistogram const& GetWeightTypeHistogram() const { return m_weightTypeHistogram; }

#if defined(NTC_ENABLE_TENSORRT_SR) && NTC_ENABLE_TENSORRT_SR
    // 重置每帧 SR 处理计数器（应在每帧开始时调用）
    void ResetSrFrameCounters()
    {
        m_srTilesProcessedThisFrame = 0;
        m_srPixelsProcessedThisFrame = 0;
    }

    // Per-resolution SR timing statistics
    struct SrResolutionTimings
    {
        uint64_t imageCount = 0;
        double totalCopyInMs = 0.0;
        double totalInferMs = 0.0;
        double totalCopyOutMs = 0.0;

        double GetAvgInferMs() const { return imageCount ? (totalInferMs / double(imageCount)) : 0.0; }
        double GetAvgCopyInMs() const { return imageCount ? (totalCopyInMs / double(imageCount)) : 0.0; }
        double GetAvgCopyOutMs() const { return imageCount ? (totalCopyOutMs / double(imageCount)) : 0.0; }
    };

    // Key for resolution-based statistics: (srcWidth, srcHeight) -> (dstWidth, dstHeight)
    struct SrResolutionKey
    {
        uint32_t srcWidth;
        uint32_t srcHeight;
        uint32_t dstWidth;
        uint32_t dstHeight;

        bool operator==(const SrResolutionKey& other) const
        {
            return srcWidth == other.srcWidth && srcHeight == other.srcHeight &&
                   dstWidth == other.dstWidth && dstHeight == other.dstHeight;
        }
    };

    struct SrResolutionKeyHash
    {
        std::size_t operator()(const SrResolutionKey& key) const
        {
            // Combine hash values using a common technique
            std::size_t h1 = std::hash<uint32_t>{}(key.srcWidth);
            std::size_t h2 = std::hash<uint32_t>{}(key.srcHeight);
            std::size_t h3 = std::hash<uint32_t>{}(key.dstWidth);
            std::size_t h4 = std::hash<uint32_t>{}(key.dstHeight);
            return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
        }
    };

    struct SrGlobalTimings
    {
        uint64_t imageCount = 0;
        double totalCopyInMs = 0.0;
        double totalInferMs = 0.0;
        double totalCopyOutMs = 0.0;

        // Per-resolution statistics
        std::unordered_map<SrResolutionKey, SrResolutionTimings, SrResolutionKeyHash> perResolutionTimings;

        double GetAvgInferMs() const { return imageCount ? (totalInferMs / double(imageCount)) : 0.0; }

        // Add timing for a specific resolution
        void AddTiming(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH,
                       double copyInMs, double inferMs, double copyOutMs)
        {
            // Update global totals
            imageCount += 1;
            totalCopyInMs += copyInMs;
            totalInferMs += inferMs;
            totalCopyOutMs += copyOutMs;

            // Update per-resolution statistics
            SrResolutionKey key{srcW, srcH, dstW, dstH};
            auto& resTimings = perResolutionTimings[key];
            resTimings.imageCount += 1;
            resTimings.totalCopyInMs += copyInMs;
            resTimings.totalInferMs += inferMs;
            resTimings.totalCopyOutMs += copyOutMs;
        }
    };

    SrGlobalTimings GetSrGlobalTimings() const { return m_srGlobalTimings; }
    bool IsTensorRtSrEnabled() const { return m_enableTensorRtSr; }
    bool IsTensorRtSrInitialized() const
    {
        return m_enableTensorRtSr && m_superResolution && m_superResolution->IsInitialized();
    }
#endif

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

    nvrhi::BufferHandle m_weightUploadBuffer;

    // Textures for tile-based decompression and recompression
    uint32_t m_texTileColorR8Offset = 0;
    uint32_t m_texTileColorRGBAOffset = 0;
    uint32_t m_texTileBlocksRGOffset = 0;
    uint32_t m_texTileBlocksRGBAOffset = 0;
    std::vector<nvrhi::TextureHandle> m_texTranscodeTiles;

#if defined(NTC_ENABLE_TENSORRT_SR) && NTC_ENABLE_TENSORRT_SR
    // SR staging textures for feedback mode (mip1 input and mip0 output)
    // These are created on-demand for the max tile size
    nvrhi::TextureHandle m_srFeedbackMip1Staging;  // mip1 区域 staging
    nvrhi::TextureHandle m_srFeedbackMip0Staging;  // mip0 输出 staging
    nvrhi::StagingTextureHandle m_srFeedbackMip1ReadbackStaging;  // CPU 读回 staging
    uint32_t m_srFeedbackStagingMaxWidth = 0;
    uint32_t m_srFeedbackStagingMaxHeight = 0;

    // SR feedback 限流控制
    // 每帧最多处理的 SR tile 数量（超过则延后处理）
    static constexpr uint32_t kMaxSrTilesPerFrame = 1024;
    // 每帧 SR 处理的像素预算（超过则跳过后续 SR tile）
    static constexpr uint64_t kMaxSrPixelsPerFrame = 2 * 1024 * 1024;  // 2M pixels
    // 当前帧已处理的 SR tile 计数
    uint32_t m_srTilesProcessedThisFrame = 0;
    // 当前帧已处理的 SR 像素数
    uint64_t m_srPixelsProcessedThisFrame = 0;

    // 检查纹理是否满足 SR 条件（用于 feedback 模式）
    bool IsTileSrEligible(const NtcMaterial& material, const TextureTranscodeTask& task,
        uint32_t textureWidth, uint32_t textureHeight, uint32_t mips) const;
    
    // 确保 SR staging 资源已创建且尺寸足够
    bool EnsureSrFeedbackStagingResources(uint32_t requiredWidth, uint32_t requiredHeight);

    // 执行单个 tile 的 SR 处理（mip1 -> mip0）
    bool ProcessTileSR(nvrhi::ICommandList* commandList,
        const NtcMaterial& material,
        const TextureTranscodeTask& transcodeTask,
        const nvfeedback::FeedbackTextureTileInfo& mip0TileInfo,
        nvrhi::ITexture* mip1ColorTexture,
        nvrhi::ITexture* destTexture,
        bool enableBlockCompression);

    // Optional super-resolution module used for load-mode texture transcoding.
    std::unique_ptr<ntc::SuperResolutionTRT> m_superResolution;
#endif

    bool m_enableTensorRtSr = true;
    bool m_enableSrTimings = false;
    bool m_enableSrDump = true;

#if defined(NTC_ENABLE_TENSORRT_SR) && NTC_ENABLE_TENSORRT_SR
    SrGlobalTimings m_srGlobalTimings;
#endif

    bool TranscodeMaterial(ntc::IContext* context, ntc::IStream* ntcFile,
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