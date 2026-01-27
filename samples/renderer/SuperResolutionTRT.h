/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ntc
{
    struct SrTimings
    {
        double copyInMs = 0.0;
        double inferMs = 0.0;
        double copyOutMs = 0.0;
    };

    // A minimal TensorRT wrapper intended for "load mode" integration.
    // First version uses CPU staging (no D3D/Vulkan-CUDA interop) for simplicity.
    class SuperResolutionTRT
    {
    public:
        SuperResolutionTRT();
        ~SuperResolutionTRT();

        SuperResolutionTRT(const SuperResolutionTRT&) = delete;
        SuperResolutionTRT& operator=(const SuperResolutionTRT&) = delete;

        bool Initialize(const std::wstring& enginePath, std::string* error = nullptr);
        void Shutdown();

        bool IsInitialized() const;

        // Returns tensor names discovered in the engine (TRT10 tensor API).
        std::string GetInputTensorName() const;
        std::string GetOutputTensorName() const;

        // Upscales an RGBA8 image from (srcW x srcH) to (dstW x dstH).
        // NOTE: This assumes the engine has exactly one input and one output.
        //       Pixel-to-tensor layout is inferred heuristically from tensor shapes.
        bool UpscaleRGBA8(
            const uint8_t* srcMip1RGBA,
            int srcW,
            int srcH,
            uint8_t* dstMip0RGBA,
            int dstW,
            int dstH,
            SrTimings* timings = nullptr,
            std::string* error = nullptr);

    private:
        struct Impl;
        Impl* m_impl = nullptr;
    };
}
