/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 */

#include "SuperResolutionTRT.h"

#include <donut/core/log.h>

#include <NvInfer.h>
#include <NvInferPlugin.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

namespace fs = std::filesystem;

namespace
{
    struct TrtDeleter
    {
        template <typename T>
        void operator()(T* p) const
        {
            // TensorRT 10 uses regular deletion semantics.
            delete p;
        }
    };

    template <typename T>
    using TrtUniquePtr = std::unique_ptr<T, TrtDeleter>;

    static std::string ToString(nvinfer1::DataType t)
    {
        switch (t)
        {
        case nvinfer1::DataType::kFLOAT: return "FLOAT";
        case nvinfer1::DataType::kHALF: return "HALF";
        case nvinfer1::DataType::kINT8: return "INT8";
        case nvinfer1::DataType::kINT32: return "INT32";
        case nvinfer1::DataType::kBOOL: return "BOOL";
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kUINT8: return "UINT8";
#endif
        default: return "UNKNOWN";
        }
    }

    static bool CudaOk(cudaError_t err, const char* what, std::string* error)
    {
        if (err == cudaSuccess)
            return true;

        if (error)
        {
            std::ostringstream oss;
            oss << what << " failed: " << cudaGetErrorString(err) << " (" << int(err) << ")";
            *error = oss.str();
        }
        return false;
    }

    struct CudaEventPair
    {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;

        bool Create(std::string* error)
        {
            if (!CudaOk(cudaEventCreate(&start), "cudaEventCreate(start)", error))
                return false;
            if (!CudaOk(cudaEventCreate(&stop), "cudaEventCreate(stop)", error))
                return false;
            return true;
        }

        void Destroy()
        {
            if (start)
                cudaEventDestroy(start);
            if (stop)
                cudaEventDestroy(stop);
            start = nullptr;
            stop = nullptr;
        }

        bool RecordStart(cudaStream_t stream, std::string* error)
        {
            return CudaOk(cudaEventRecord(start, stream), "cudaEventRecord(start)", error);
        }

        bool RecordStop(cudaStream_t stream, std::string* error)
        {
            return CudaOk(cudaEventRecord(stop, stream), "cudaEventRecord(stop)", error);
        }

        bool ElapsedMs(float* outMs, std::string* error)
        {
            if (!CudaOk(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)", error))
                return false;
            return CudaOk(cudaEventElapsedTime(outMs, start, stop), "cudaEventElapsedTime", error);
        }
    };

    class TrtLogger final : public nvinfer1::ILogger
    {
    public:
        void log(Severity severity, const char* msg) noexcept override
        {
            // Keep TensorRT noise down but surface errors.
            if (!msg)
                return;

            if (severity <= Severity::kERROR)
                donut::log::error("[TensorRT] %s", msg);
            else if (severity <= Severity::kWARNING)
                donut::log::warning("[TensorRT] %s", msg);
            else
                donut::log::debug("[TensorRT] %s", msg);
        }
    };

    enum class TensorLayout
    {
        Unknown,
        NCHW,
        NHWC
    };

    struct TensorInfo
    {
        std::string name;
        nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
        nvinfer1::Dims dims{};      // may contain -1 until shapes are set
        TensorLayout layout = TensorLayout::Unknown;

        int Channels() const
        {
            if (dims.nbDims == 4)
            {
                if (layout == TensorLayout::NCHW)
                    return dims.d[1];
                if (layout == TensorLayout::NHWC)
                    return dims.d[3];
            }
            if (dims.nbDims == 3)
                return dims.d[0];
            return -1;
        }
    };

    static TensorLayout GuessLayoutFromDims(const nvinfer1::Dims& dims)
    {
        if (dims.nbDims != 4)
            return TensorLayout::Unknown;

        // Heuristic: C is often 1/3/4.
        const int d1 = dims.d[1];
        const int d3 = dims.d[3];
        const bool d1LooksLikeC = (d1 == 1 || d1 == 3 || d1 == 4);
        const bool d3LooksLikeC = (d3 == 1 || d3 == 3 || d3 == 4);

        if (d1LooksLikeC && !d3LooksLikeC)
            return TensorLayout::NCHW;
        if (d3LooksLikeC && !d1LooksLikeC)
            return TensorLayout::NHWC;

        // Prefer NCHW if ambiguous.
        if (d1LooksLikeC)
            return TensorLayout::NCHW;

        return TensorLayout::Unknown;
    }

    static size_t ElementSize(nvinfer1::DataType dtype)
    {
        switch (dtype)
        {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kINT8: return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kBOOL: return 1;
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kUINT8: return 1;
#endif
        default: return 0;
        }
    }

    static bool IsSupportedIOType(nvinfer1::DataType dtype)
    {
        return dtype == nvinfer1::DataType::kFLOAT || dtype == nvinfer1::DataType::kHALF;
    }

    static size_t Volume(const nvinfer1::Dims& dims)
    {
        size_t v = 1;
        for (int i = 0; i < dims.nbDims; i++)
        {
            const int d = dims.d[i];
            if (d < 0)
                return 0;
            v *= size_t(d);
        }
        return v;
    }

    static std::string DimsToString(const nvinfer1::Dims& d)
    {
        std::ostringstream oss;
        oss << '[';
        for (int i = 0; i < d.nbDims; ++i)
        {
            if (i)
                oss << ',';
            oss << d.d[i];
        }
        oss << ']';
        return oss.str();
    }

    static bool IsStaticDims(const nvinfer1::Dims& d)
    {
        for (int i = 0; i < d.nbDims; ++i)
        {
            if (d.d[i] < 0)
                return false;
        }
        return true;
    }

    static bool SameDims(const nvinfer1::Dims& a, const nvinfer1::Dims& b)
    {
        if (a.nbDims != b.nbDims)
            return false;
        for (int i = 0; i < a.nbDims; ++i)
        {
            if (a.d[i] != b.d[i])
                return false;
        }
        return true;
    }

    static bool ReadWholeFile(const fs::path& path, std::vector<uint8_t>* outBytes, std::string* error)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            if (error)
                *error = "Failed to open engine file: " + path.string();
            return false;
        }

        file.seekg(0, std::ios::end);
        const std::streamoff size = file.tellg();
        file.seekg(0, std::ios::beg);

        if (size <= 0)
        {
            if (error)
                *error = "Engine file is empty: " + path.string();
            return false;
        }

        outBytes->resize(size_t(size));
        file.read(reinterpret_cast<char*>(outBytes->data()), size);
        if (!file)
        {
            if (error)
                *error = "Failed reading engine file: " + path.string();
            return false;
        }

        return true;
    }

    static bool ConvertRGBA8ToPlanarFloat(
        const uint8_t* rgba,
        int w,
        int h,
        int channels,
        bool nchw,
        std::vector<float>* out,
        std::string* error)
    {
        if (channels != 3 && channels != 4)
        {
            if (error)
                *error = "Unsupported channel count for RGBA8 conversion: " + std::to_string(channels);
            return false;
        }

        const size_t count = size_t(w) * size_t(h) * size_t(channels);
        out->resize(count);

        if (nchw)
        {
            // [C, H, W]
            const size_t plane = size_t(w) * size_t(h);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    const size_t srcIdx = (size_t(y) * size_t(w) + size_t(x)) * 4;
                    const size_t pix = size_t(y) * size_t(w) + size_t(x);

                    (*out)[0 * plane + pix] = float(rgba[srcIdx + 0]) / 255.f;
                    (*out)[1 * plane + pix] = float(rgba[srcIdx + 1]) / 255.f;
                    (*out)[2 * plane + pix] = float(rgba[srcIdx + 2]) / 255.f;
                    if (channels == 4)
                        (*out)[3 * plane + pix] = float(rgba[srcIdx + 3]) / 255.f;
                }
            }
        }
        else
        {
            // [H, W, C]
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    const size_t srcIdx = (size_t(y) * size_t(w) + size_t(x)) * 4;
                    const size_t dstIdx = (size_t(y) * size_t(w) + size_t(x)) * size_t(channels);

                    (*out)[dstIdx + 0] = float(rgba[srcIdx + 0]) / 255.f;
                    (*out)[dstIdx + 1] = float(rgba[srcIdx + 1]) / 255.f;
                    (*out)[dstIdx + 2] = float(rgba[srcIdx + 2]) / 255.f;
                    if (channels == 4)
                        (*out)[dstIdx + 3] = float(rgba[srcIdx + 3]) / 255.f;
                }
            }
        }

        return true;
    }

    static void ConvertPlanarFloatToRGBA8(
        const float* src,
        int w,
        int h,
        int channels,
        bool nchw,
        uint8_t* rgbaOut)
    {
        const int c = std::max(1, std::min(channels, 4));
        const size_t plane = size_t(w) * size_t(h);

        auto clamp8 = [](float v) -> uint8_t
        {
            v = std::max(0.f, std::min(1.f, v));
            return uint8_t(std::lround(v * 255.f));
        };

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                const size_t dstIdx = (size_t(y) * size_t(w) + size_t(x)) * 4;
                const size_t pix = size_t(y) * size_t(w) + size_t(x);

                float r = 0.f, g = 0.f, b = 0.f, a = 1.f;

                if (nchw)
                {
                    r = src[0 * plane + pix];
                    if (c > 1) g = src[1 * plane + pix];
                    if (c > 2) b = src[2 * plane + pix];
                    if (c > 3) a = src[3 * plane + pix];
                }
                else
                {
                    const size_t srcIdx = pix * size_t(c);
                    r = src[srcIdx + 0];
                    if (c > 1) g = src[srcIdx + 1];
                    if (c > 2) b = src[srcIdx + 2];
                    if (c > 3) a = src[srcIdx + 3];
                }

                rgbaOut[dstIdx + 0] = clamp8(r);
                rgbaOut[dstIdx + 1] = clamp8(g);
                rgbaOut[dstIdx + 2] = clamp8(b);
                rgbaOut[dstIdx + 3] = clamp8(a);
            }
        }
    }

    static void ConvertHalfToFloat(const half* in, size_t count, std::vector<float>* out)
    {
        out->resize(count);
        for (size_t i = 0; i < count; i++)
            (*out)[i] = __half2float(in[i]);
    }

    static void ConvertFloatToHalf(const float* in, size_t count, std::vector<half>* out)
    {
        out->resize(count);
        for (size_t i = 0; i < count; i++)
            (*out)[i] = __float2half(in[i]);
    }
}

namespace ntc
{
    struct SuperResolutionTRT::Impl
    {
        TrtLogger logger;
        TrtUniquePtr<nvinfer1::IRuntime> runtime;
        TrtUniquePtr<nvinfer1::ICudaEngine> engine;
        TrtUniquePtr<nvinfer1::IExecutionContext> context;

        cudaStream_t stream = nullptr;

        TensorInfo input;
        TensorInfo output;

        void* deviceInput = nullptr;
        void* deviceOutput = nullptr;
        size_t deviceInputBytes = 0;
        size_t deviceOutputBytes = 0;

        // CPU staging (float/half)
        std::vector<float> hostInputFloat;
        std::vector<float> hostOutputFloat;
        std::vector<half> hostInputHalf;
        std::vector<half> hostOutputHalf;

        CudaEventPair evCopyIn;
        CudaEventPair evInfer;
        CudaEventPair evCopyOut;

        bool initialized = false;

        void Reset()
        {
            initialized = false;

            if (deviceInput)
                cudaFree(deviceInput);
            if (deviceOutput)
                cudaFree(deviceOutput);
            deviceInput = nullptr;
            deviceOutput = nullptr;
            deviceInputBytes = 0;
            deviceOutputBytes = 0;

            if (stream)
                cudaStreamDestroy(stream);
            stream = nullptr;

            evCopyIn.Destroy();
            evInfer.Destroy();
            evCopyOut.Destroy();

            context.reset();
            engine.reset();
            runtime.reset();

            input = {};
            output = {};

            hostInputFloat.clear();
            hostOutputFloat.clear();
            hostInputHalf.clear();
            hostOutputHalf.clear();
        }

        bool EnsureDeviceBuffers(size_t inBytes, size_t outBytes, std::string* error)
        {
            if (inBytes == 0 || outBytes == 0)
            {
                if (error)
                    *error = "Invalid buffer sizes (inBytes/outBytes == 0)";
                return false;
            }

            if (inBytes > deviceInputBytes)
            {
                if (deviceInput)
                    cudaFree(deviceInput);
                deviceInput = nullptr;
                deviceInputBytes = 0;

                if (!CudaOk(cudaMalloc(&deviceInput, inBytes), "cudaMalloc(deviceInput)", error))
                    return false;
                deviceInputBytes = inBytes;
            }

            if (outBytes > deviceOutputBytes)
            {
                if (deviceOutput)
                    cudaFree(deviceOutput);
                deviceOutput = nullptr;
                deviceOutputBytes = 0;

                if (!CudaOk(cudaMalloc(&deviceOutput, outBytes), "cudaMalloc(deviceOutput)", error))
                    return false;
                deviceOutputBytes = outBytes;
            }

            return true;
        }

        bool DiscoverSingleIO(std::string* error)
        {
            const int numIO = engine->getNbIOTensors();
            if (numIO < 2)
            {
                if (error)
                    *error = "Engine has fewer than 2 IO tensors.";
                return false;
            }

            std::vector<std::string> inputs;
            std::vector<std::string> outputs;
            inputs.reserve(size_t(numIO));
            outputs.reserve(size_t(numIO));

            for (int i = 0; i < numIO; i++)
            {
                const char* name = engine->getIOTensorName(i);
                if (!name)
                    continue;

                const auto mode = engine->getTensorIOMode(name);
                if (mode == nvinfer1::TensorIOMode::kINPUT)
                    inputs.emplace_back(name);
                else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
                    outputs.emplace_back(name);
            }

            if (inputs.size() != 1 || outputs.size() != 1)
            {
                if (error)
                {
                    std::ostringstream oss;
                    oss << "Engine must have exactly 1 input and 1 output for this wrapper. Found inputs="
                        << inputs.size() << ", outputs=" << outputs.size();
                    *error = oss.str();
                }
                return false;
            }

            input.name = inputs[0];
            output.name = outputs[0];

            input.dtype = engine->getTensorDataType(input.name.c_str());
            output.dtype = engine->getTensorDataType(output.name.c_str());

            if (!IsSupportedIOType(input.dtype) || !IsSupportedIOType(output.dtype))
            {
                if (error)
                {
                    std::ostringstream oss;
                    oss << "Unsupported IO data types. input=" << ToString(input.dtype)
                        << ", output=" << ToString(output.dtype)
                        << " (supported: FLOAT/HALF)";
                    *error = oss.str();
                }
                return false;
            }

            input.dims = engine->getTensorShape(input.name.c_str());
            output.dims = engine->getTensorShape(output.name.c_str());

            input.layout = GuessLayoutFromDims(input.dims);
            output.layout = GuessLayoutFromDims(output.dims);

            return true;
        }

        bool SetInputShapeForImage(int w, int h, std::string* error)
        {
            // Supports common shapes:
            //  - NCHW: [N,C,H,W]
            //  - NHWC: [N,H,W,C]
            //  - CHW:  [C,H,W]

            nvinfer1::Dims in = engine->getTensorShape(input.name.c_str());

            if (in.nbDims == 4)
            {
                TensorLayout layout = GuessLayoutFromDims(in);
                if (layout == TensorLayout::Unknown)
                    layout = TensorLayout::NCHW;

                const int c = (layout == TensorLayout::NCHW) ? in.d[1] : in.d[3];
                if (c <= 0 || c > 4)
                {
                    if (error)
                        *error = "Cannot infer channel count from input dims.";
                    return false;
                }

                if (layout == TensorLayout::NCHW)
                {
                    in.d[0] = 1;
                    in.d[1] = c;
                    in.d[2] = h;
                    in.d[3] = w;
                }
                else
                {
                    in.d[0] = 1;
                    in.d[1] = h;
                    in.d[2] = w;
                    in.d[3] = c;
                }
                input.layout = layout;
            }
            else if (in.nbDims == 3)
            {
                // Assume CHW
                const int c = in.d[0];
                if (c <= 0 || c > 4)
                {
                    if (error)
                        *error = "Input CHW dims have unsupported channels.";
                    return false;
                }
                in.d[0] = c;
                in.d[1] = h;
                in.d[2] = w;
                input.layout = TensorLayout::NCHW;
            }
            else
            {
                if (error)
                    *error = "Unsupported input rank. Expected 3D or 4D tensor.";
                return false;
            }

            // If the engine uses a static input shape, fail early with a descriptive message.
            const nvinfer1::Dims engineIn = engine->getTensorShape(input.name.c_str());
            if (IsStaticDims(engineIn) && !SameDims(engineIn, in))
            {
                if (error)
                {
                    std::ostringstream oss;
                    oss << "Static input dimension mismatch for '" << input.name << "'. Provided=" << DimsToString(in)
                        << " Expected=" << DimsToString(engineIn);
                    *error = oss.str();
                }
                return false;
            }

            if (!context->setInputShape(input.name.c_str(), in))
            {
                if (error)
                {
                    std::ostringstream oss;
                    oss << "context->setInputShape failed for input tensor '" << input.name << "'. Provided="
                        << DimsToString(in) << " Engine=" << DimsToString(engineIn);
                    *error = oss.str();
                }
                return false;
            }

            // After setting input shape, TensorRT can infer output shape.
            input.dims = context->getTensorShape(input.name.c_str());
            output.dims = context->getTensorShape(output.name.c_str());
            output.layout = GuessLayoutFromDims(output.dims);

            return true;
        }

        bool BindIO(std::string* error)
        {
            if (!context->setTensorAddress(input.name.c_str(), deviceInput))
            {
                if (error)
                    *error = "Failed to setTensorAddress for input.";
                return false;
            }

            if (!context->setTensorAddress(output.name.c_str(), deviceOutput))
            {
                if (error)
                    *error = "Failed to setTensorAddress for output.";
                return false;
            }

            return true;
        }

        bool Enqueue(std::string* error)
        {
            if (!context->enqueueV3(stream))
            {
                if (error)
                    *error = "enqueueV3 failed.";
                return false;
            }
            return true;
        }
    };

    SuperResolutionTRT::SuperResolutionTRT()
        : m_impl(new Impl())
    {
    }

    SuperResolutionTRT::~SuperResolutionTRT()
    {
        Shutdown();
        delete m_impl;
        m_impl = nullptr;
    }

    bool SuperResolutionTRT::Initialize(const std::wstring& enginePath, std::string* error)
    {
        if (!m_impl)
            return false;

        Shutdown();

        std::string localError;

        // Required for plugin layers.
        if (!initLibNvInferPlugins(&m_impl->logger, ""))
            donut::log::warning("TensorRT plugin initialization returned false.");

        const fs::path path(enginePath);
        std::vector<uint8_t> bytes;
        if (!ReadWholeFile(path, &bytes, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        m_impl->runtime.reset(nvinfer1::createInferRuntime(m_impl->logger));
        if (!m_impl->runtime)
        {
            if (error) *error = "createInferRuntime failed.";
            return false;
        }

        m_impl->engine.reset(m_impl->runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!m_impl->engine)
        {
            if (error) *error = "deserializeCudaEngine failed (engine incompatible with this TensorRT build?)";
            return false;
        }

        m_impl->context.reset(m_impl->engine->createExecutionContext());
        if (!m_impl->context)
        {
            if (error) *error = "createExecutionContext failed.";
            return false;
        }

        if (!CudaOk(cudaStreamCreate(&m_impl->stream), "cudaStreamCreate", &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->evCopyIn.Create(&localError) || !m_impl->evInfer.Create(&localError) || !m_impl->evCopyOut.Create(&localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->DiscoverSingleIO(&localError))
        {
            if (error) *error = localError;
            return false;
        }

        m_impl->initialized = true;
        return true;
    }

    void SuperResolutionTRT::Shutdown()
    {
        if (!m_impl)
            return;
        m_impl->Reset();
    }

    bool SuperResolutionTRT::IsInitialized() const
    {
        return m_impl && m_impl->initialized;
    }

    std::string SuperResolutionTRT::GetInputTensorName() const
    {
        if (!m_impl) return {};
        return m_impl->input.name;
    }

    std::string SuperResolutionTRT::GetOutputTensorName() const
    {
        if (!m_impl) return {};
        return m_impl->output.name;
    }

    bool SuperResolutionTRT::UpscaleRGBA8(
        const uint8_t* srcMip1RGBA,
        int srcW,
        int srcH,
        uint8_t* dstMip0RGBA,
        int dstW,
        int dstH,
        SrTimings* timings,
        std::string* error)
    {
        if (!IsInitialized())
        {
            if (error)
                *error = "SuperResolutionTRT is not initialized.";
            return false;
        }

        if (!srcMip1RGBA || !dstMip0RGBA)
        {
            if (error)
                *error = "Null input/output pointer.";
            return false;
        }

        if (dstW != srcW * 2 || dstH != srcH * 2)
        {
            if (error)
                *error = "UpscaleRGBA8 expects dstW=2*srcW and dstH=2*srcH.";
            return false;
        }

        std::string localError;

        // Set dynamic shapes for this image.
        if (!m_impl->SetInputShapeForImage(srcW, srcH, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        const int inC = m_impl->input.Channels();
        if (inC != 3 && inC != 4)
        {
            if (error)
                *error = "Input tensor channels are not 3/4 (got " + std::to_string(inC) + ")";
            return false;
        }

        const bool inNCHW = (m_impl->input.layout != TensorLayout::NHWC);

        // Compute IO volumes.
        const nvinfer1::Dims inDims = m_impl->context->getTensorShape(m_impl->input.name.c_str());
        const nvinfer1::Dims outDims = m_impl->context->getTensorShape(m_impl->output.name.c_str());

        const size_t inElems = Volume(inDims);
        const size_t outElems = Volume(outDims);
        if (inElems == 0 || outElems == 0)
        {
            if (error)
                *error = "Invalid tensor volume (shapes not fully specified?)";
            return false;
        }

        const size_t inBytes = inElems * ElementSize(m_impl->input.dtype);
        const size_t outBytes = outElems * ElementSize(m_impl->output.dtype);

        if (!m_impl->EnsureDeviceBuffers(inBytes, outBytes, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->BindIO(&localError))
        {
            if (error) *error = localError;
            return false;
        }

        // Host-side conversion into float.
        std::vector<float> inputFloat;
        if (!ConvertRGBA8ToPlanarFloat(srcMip1RGBA, srcW, srcH, inC, inNCHW, &inputFloat, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        // Copy-in and run.
        float ms = 0.f;

        if (!m_impl->evCopyIn.RecordStart(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (m_impl->input.dtype == nvinfer1::DataType::kFLOAT)
        {
            if (!CudaOk(cudaMemcpyAsync(m_impl->deviceInput, inputFloat.data(), inBytes, cudaMemcpyHostToDevice, m_impl->stream),
                "cudaMemcpyAsync(H2D input)", &localError))
            {
                if (error) *error = localError;
                return false;
            }
        }
        else
        {
            ConvertFloatToHalf(inputFloat.data(), inElems, &m_impl->hostInputHalf);
            if (!CudaOk(cudaMemcpyAsync(m_impl->deviceInput, m_impl->hostInputHalf.data(), inBytes, cudaMemcpyHostToDevice, m_impl->stream),
                "cudaMemcpyAsync(H2D input half)", &localError))
            {
                if (error) *error = localError;
                return false;
            }
        }

        if (!m_impl->evCopyIn.RecordStop(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->evInfer.RecordStart(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->Enqueue(&localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->evInfer.RecordStop(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (!m_impl->evCopyOut.RecordStart(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        if (m_impl->output.dtype == nvinfer1::DataType::kFLOAT)
        {
            m_impl->hostOutputFloat.resize(outElems);
            if (!CudaOk(cudaMemcpyAsync(m_impl->hostOutputFloat.data(), m_impl->deviceOutput, outBytes, cudaMemcpyDeviceToHost, m_impl->stream),
                "cudaMemcpyAsync(D2H output)", &localError))
            {
                if (error) *error = localError;
                return false;
            }
        }
        else
        {
            m_impl->hostOutputHalf.resize(outElems);
            if (!CudaOk(cudaMemcpyAsync(m_impl->hostOutputHalf.data(), m_impl->deviceOutput, outBytes, cudaMemcpyDeviceToHost, m_impl->stream),
                "cudaMemcpyAsync(D2H output half)", &localError))
            {
                if (error) *error = localError;
                return false;
            }
        }

        if (!m_impl->evCopyOut.RecordStop(m_impl->stream, &localError))
        {
            if (error) *error = localError;
            return false;
        }

        // Wait for everything.
        if (!CudaOk(cudaStreamSynchronize(m_impl->stream), "cudaStreamSynchronize", &localError))
        {
            if (error) *error = localError;
            return false;
        }

        // Fill timings (GPU elapsed time from events).
        if (timings)
        {
            if (m_impl->evCopyIn.ElapsedMs(&ms, &localError))
                timings->copyInMs = double(ms);
            if (m_impl->evInfer.ElapsedMs(&ms, &localError))
                timings->inferMs = double(ms);
            if (m_impl->evCopyOut.ElapsedMs(&ms, &localError))
                timings->copyOutMs = double(ms);
        }

        // Convert output to float for final conversion.
        const bool outNCHW = (m_impl->output.layout != TensorLayout::NHWC);
        const int outC = (m_impl->output.dims.nbDims == 4)
            ? (outNCHW ? m_impl->output.dims.d[1] : m_impl->output.dims.d[3])
            : (m_impl->output.dims.nbDims == 3 ? m_impl->output.dims.d[0] : 3);

        const int outChannels = (outC == 4 || outC == 3) ? outC : 3;

        if (m_impl->output.dtype == nvinfer1::DataType::kHALF)
            ConvertHalfToFloat(m_impl->hostOutputHalf.data(), outElems, &m_impl->hostOutputFloat);

        ConvertPlanarFloatToRGBA8(
            m_impl->hostOutputFloat.data(),
            dstW,
            dstH,
            outChannels,
            outNCHW,
            dstMip0RGBA);

        return true;
    }
}
