// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// C64/D48/G8 stereo kernels. See README.md for contracts and provenance.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <new>
using namespace nvinfer1;

template <class T> __device__ float read(T x) { return float(x); }
template <> __device__ float read(__half x) { return __half2float(x); }
template <class T> __device__ T cast(float x) { return T(x); }
template <> __device__ __half cast(float x) { return __float2half_rn(x); }

template <class T>
__device__ float feature(T const *a, int b, int c, int p, int hw, bool hwc8) {
  return read(a[hwc8 ? (int64_t(b) * hw + p) * 64 + c
                     : (int64_t(b) * 64 + c) * hw + p]);
}

// A thread builds two adjacent disparity bins for one pixel, generating all
// consumer layouts directly. Round each GWC element before downstream means.
template <class T>
__global__ void layoutsKernel(T const *left, T const *right, T *mean,
                              T *geometry, T *pooled, int bsz, int h, int w,
                              bool hwc8) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int hw = h * w;
  if (i >= int64_t(bsz) * hw * 24)
    return;
  int d = (i % 24) * 2, pixel = i / 24, b = pixel / hw, p = pixel % hw,
      x = p % w;
  float m0 = 0, m1 = 0;
  for (int g = 0; g < 8; ++g) {
    float s0 = 0, s1 = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float l = feature(left, b, g * 8 + c, p, hw, hwc8);
      if (x >= d)
        s0 += read(cast<T>(l * feature(right, b, g * 8 + c, p - d, hw, hwc8)));
      if (x >= d + 1)
        s1 += read(cast<T>(l * feature(right, b, g * 8 + c, p - d - 1, hw, hwc8)));
    }
    T v0 = cast<T>(s0 / 8.f), v1 = cast<T>(s1 / 8.f);
    geometry[(int64_t(pixel) * 8 + g) * 48 + d] = v0;
    geometry[(int64_t(pixel) * 8 + g) * 48 + d + 1] = v1;
    pooled[(int64_t(pixel) * 8 + g) * 24 + d / 2] =
        cast<T>((read(v0) + read(v1)) * .5f);
    m0 += read(v0);
    m1 += read(v1);
  }
  mean[(int64_t(b) * 48 + d) * hw + p] = cast<T>(m0 / 8.f);
  mean[(int64_t(b) * 48 + d + 1) * hw + p] = cast<T>(m1 / 8.f);
}

template <class T>
__device__ float sample(T const *src, int64_t row, int width, float x) {
  // Match align_corners=True normalization and unnormalization in FP32.
  float grid = 2.f * x / float(width - 1) - 1.f;
  x = ((grid + 1.f) * .5f) * float(width - 1);
  if (!isfinite(x) || x <= -1.f || x >= float(width))
    return 0.f;
  int lo = int(floorf(x));
  float t = x - float(lo);
  float a = lo >= 0 && lo < width ? read(src[row * width + lo]) : 0.f;
  float b =
      lo + 1 >= 0 && lo + 1 < width ? read(src[row * width + lo + 1]) : 0.f;
  return a * (1.f - t) + b * t;
}
// Load nearby geometry samples together, then transpose a 32x32 tile in shared
// memory so the final NCHW stores are also contiguous.
template <class T>
__global__ void lookupTiledKernel(T const *geo0, T const *corr0,
                                  T const *geo1, T const *corr1,
                                  float const *disparity, T *output,
                                  int bsz, int h, int w) {
  __shared__ float tile[32][33];
  int hw = h * w, pixel0 = blockIdx.x * 32, channel0 = blockIdx.y * 32;
  int channel = channel0 + threadIdx.x;
  for (int j = 0; j < 32; j += 8) {
    int local_pixel = threadIdx.y + j, pixel = pixel0 + local_pixel;
    float v = 0;
    if (pixel < bsz * hw && channel < 162) {
      int p = pixel % hw, level = channel / 81, local = channel % 81,
          offset = local % 9 - 4;
      float scale = level ? 2.f : 1.f, d = disparity[pixel] / scale;
      if (local < 72)
        v = sample(level ? geo1 : geo0, int64_t(pixel) * 8 + local / 9,
                   level ? 24 : 48, d + offset);
      else
        v = sample(level ? corr1 : corr0, pixel, level ? w / 2 : w,
                   float(p % w) / scale - d + offset);
    }
    tile[local_pixel][threadIdx.x] = v;
  }
  __syncthreads();
  int pixel = pixel0 + threadIdx.x, p = pixel % hw, b = pixel / hw;
  for (int j = 0; j < 32; j += 8) {
    int local_channel = threadIdx.y + j, ch = channel0 + local_channel;
    if (pixel < bsz * hw && ch < 162)
      output[(int64_t(b) * 162 + ch) * hw + p] =
          cast<T>(tile[threadIdx.x][local_channel]);
  }
}

extern "C" int run_layouts(int half, int hwc8, void const *left,
                           void const *right, void *mean, void *geo,
                           void *pooled, int b, int h, int w, void *stream) {
  int blocks = (int64_t(b) * h * w * 24 + 255) / 256;
  if (half)
    layoutsKernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__half const *)left, (__half const *)right, (__half *)mean,
        (__half *)geo, (__half *)pooled, b, h, w, hwc8);
  else
    layoutsKernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (float const *)left, (float const *)right, (float *)mean, (float *)geo,
        (float *)pooled, b, h, w, hwc8);
  return cudaPeekAtLastError();
}
extern "C" int run_lookup_tiled(int half, void const *g0, void const *c0,
                                void const *g1, void const *c1, void const *disp,
                                void *out, int b, int h, int w, void *stream) {
  auto grid = dim3((b * h * w + 31) / 32, 6);
  if (half)
    lookupTiledKernel<<<grid, dim3(32, 8), 0, (cudaStream_t)stream>>>(
        (__half const *)g0, (__half const *)c0, (__half const *)g1,
        (__half const *)c1, (float const *)disp, (__half *)out, b, h, w);
  else
    lookupTiledKernel<<<grid, dim3(32, 8), 0, (cudaStream_t)stream>>>(
        (float const *)g0, (float const *)c0, (float const *)g1,
        (float const *)c1, (float const *)disp, (float *)out, b, h, w);
  return cudaPeekAtLastError();
}

// Mode 0 emits all three GWC consumer layouts. Mode 1 samples the two geometry
// and correlation levels. Each mode has a distinct TensorRT plugin name.
template <int Mode>
class StereoPlugin final : public IPluginV3,
                           public IPluginV3OneCore,
                           public IPluginV3OneBuild,
                           public IPluginV3OneRuntime {
  static_assert(Mode == 0 || Mode == 1);
  static constexpr int kInputs = Mode == 0 ? 2 : 5;
  static constexpr int kOutputs = Mode == 0 ? 3 : 1;
  PluginFieldCollection fields_{};

  static bool shape(PluginTensorDesc const &value, int a, int b, int c, int d) {
    auto const &s = value.dims;
    return s.nbDims == 4 && s.d[0] == a && s.d[1] == b && s.d[2] == c &&
           s.d[3] == d;
  }

public:
  static char const *name() {
    return Mode == 0 ? "SceneFieldsStereoDirectLayoutsC64" : "SceneFieldsStereoGeometryLookupTiled";
  }
  IPluginCapability *
  getCapabilityInterface(PluginCapabilityType type) noexcept override {
    if (type == PluginCapabilityType::kCORE)
      return static_cast<IPluginV3OneCore *>(this);
    if (type == PluginCapabilityType::kBUILD)
      return static_cast<IPluginV3OneBuild *>(this);
    if (type == PluginCapabilityType::kRUNTIME)
      return static_cast<IPluginV3OneRuntime *>(this);
    return nullptr;
  }
  IPluginV3 *clone() noexcept override {
    return new (std::nothrow) StereoPlugin();
  }
  char const *getPluginName() const noexcept override { return name(); }
  char const *getPluginVersion() const noexcept override { return "1"; }
  char const *getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return kOutputs; }

  int32_t configurePlugin(DynamicPluginTensorDesc const *, int32_t ni,
                          DynamicPluginTensorDesc const *,
                          int32_t no) noexcept override {
    return ni == kInputs && no == kOutputs ? 0 : -1;
  }
  int32_t getOutputDataTypes(DataType *out, int32_t no, DataType const *in,
                             int32_t ni) const noexcept override {
    if (ni != kInputs || no != kOutputs)
      return -1;
    for (int i = 0; i < no; ++i)
      out[i] = in[0];
    return 0;
  }
  int32_t getOutputShapes(DimsExprs const *in, int32_t ni, DimsExprs const *,
                          int32_t, DimsExprs *out, int32_t no,
                          IExprBuilder &eb) noexcept override {
    if (ni != kInputs || no != kOutputs || in[Mode == 0 ? 0 : 4].nbDims != 4)
      return -1;
    if constexpr (Mode == 0) {
      out[0] = in[0];
      out[0].d[1] = eb.constant(48);
      auto hw =
          eb.operation(DimensionOperation::kPROD, *in[0].d[2], *in[0].d[3]);
      auto pixels = eb.operation(DimensionOperation::kPROD, *in[0].d[0], *hw);
      for (int j = 1; j < 3; ++j) {
        out[j].nbDims = 4;
        out[j].d[0] = pixels;
        out[j].d[1] = eb.constant(8);
        out[j].d[2] = eb.constant(1);
        out[j].d[3] = eb.constant(j == 1 ? 48 : 24);
      }
    } else {
      out[0] = in[4];
      out[0].d[1] = eb.constant(162);
    }
    return 0;
  }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const *io,
                                 int32_t ni, int32_t no) noexcept override {
    if (ni != kInputs || no != kOutputs || pos < 0 || pos >= ni + no)
      return false;
    auto const &current = io[pos].desc;
    if constexpr (Mode == 1) {
      auto type = io[0].desc.type;
      return (type == DataType::kFLOAT || type == DataType::kHALF) &&
             current.type == (pos == 4 ? DataType::kFLOAT : type) &&
             current.format == TensorFormat::kLINEAR;
    } else {
      auto type = io[0].desc.type;
      if (type != DataType::kFLOAT && type != DataType::kHALF)
        return false;
      if (current.type != type)
        return false;
      if (pos < 2)
        return current.format == io[0].desc.format &&
               (current.format == TensorFormat::kLINEAR ||
                (type == DataType::kHALF &&
                 current.format == TensorFormat::kHWC8));
      return current.format == TensorFormat::kLINEAR;
    }
  }
  size_t getWorkspaceSize(DynamicPluginTensorDesc const *, int32_t,
                          DynamicPluginTensorDesc const *,
                          int32_t) const noexcept override {
    return 0;
  }
  int32_t onShapeChange(PluginTensorDesc const *in, int32_t ni,
                        PluginTensorDesc const *out,
                        int32_t no) noexcept override {
    if (ni != kInputs || no != kOutputs)
      return -1;
    auto const &d = in[Mode == 0 ? 0 : 4].dims;
    if (d.nbDims != 4 || d.d[0] <= 0 || d.d[2] <= 0 || d.d[3] < 2 || d.d[3] % 2)
      return -1;
    int b = d.d[0], h = d.d[2], w = d.d[3];
    int64_t pixels64 = int64_t(b) * h * w;
    if (pixels64 > INT32_MAX / 162)
      return -1;
    int pixels = int(pixels64);
    if constexpr (Mode == 0) {
      return shape(in[0], b, 64, h, w) && shape(in[1], b, 64, h, w) &&
                     shape(out[0], b, 48, h, w) &&
                     shape(out[1], pixels, 8, 1, 48) &&
                     shape(out[2], pixels, 8, 1, 24)
                 ? 0
                 : -1;
    } else {
      return shape(in[0], pixels, 8, 1, 48) && shape(in[1], pixels, 1, 1, w) &&
                     shape(in[2], pixels, 8, 1, 24) &&
                     shape(in[3], pixels, 1, 1, w / 2) &&
                     shape(in[4], b, 1, h, w) && shape(out[0], b, 162, h, w)
                 ? 0
                 : -1;
    }
  }
  int32_t enqueue(PluginTensorDesc const *desc, PluginTensorDesc const *,
                  void const *const *in, void *const *out, void *,
                  cudaStream_t stream) noexcept override {
    auto const &d = desc[Mode == 0 ? 0 : 4].dims;
    int status;
    if constexpr (Mode == 0) {
      status =
          run_layouts(desc[0].type == DataType::kHALF,
                      desc[0].format == TensorFormat::kHWC8, in[0], in[1],
                      out[0], out[1], out[2], d.d[0], d.d[2], d.d[3], stream);
    } else {
      status = run_lookup_tiled(desc[0].type == DataType::kHALF, in[0], in[1], in[2], in[3], in[4], out[0],
                                d.d[0], d.d[2], d.d[3], stream);
    }
    return status == cudaSuccess ? 0 : -1;
  }
  IPluginV3 *attachToContext(IPluginResourceContext *) noexcept override {
    return clone();
  }
  PluginFieldCollection const *getFieldsToSerialize() noexcept override {
    return &fields_;
  }
};

template <int Mode> class Creator : public IPluginCreatorV3One {
  PluginFieldCollection fields_{};

public:
  IPluginV3 *createPlugin(char const *, PluginFieldCollection const *,
                          TensorRTPhase) noexcept override {
    return new (std::nothrow) StereoPlugin<Mode>();
  }
  PluginFieldCollection const *getFieldNames() noexcept override {
    return &fields_;
  }
  char const *getPluginName() const noexcept override {
    return StereoPlugin<Mode>::name();
  }
  char const *getPluginVersion() const noexcept override { return "1"; }
  char const *getPluginNamespace() const noexcept override { return ""; }
};
class LayoutCreator final : public Creator<0> {};
class LookupTiledCreator final : public Creator<1> {};
REGISTER_TENSORRT_PLUGIN(LayoutCreator);


REGISTER_TENSORRT_PLUGIN(LookupTiledCreator);
