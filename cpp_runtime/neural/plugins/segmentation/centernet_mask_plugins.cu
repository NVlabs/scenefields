// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fixed-shape center decoding and packed, FP32-coordinate ROI sampling.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <climits>
#include <cstdint>
#include <cstring>
#include <new>

using namespace nvinfer1;

template <class T>
__device__ float center_heat(T value) {
  return 1.f / (1.f + expf(-float(value)));
}

template <class T>
__global__ void center_decode_kernel(T const* heat, T const* offsets,
                                     T const* sizes, float* quality,
                                     float* boxes, int b, int h, int w,
                                     int image_h, int image_w) {
  int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int hw = h * w;
  if (index >= int64_t(b) * hw) return;
  int batch = index / hw, pixel = index % hw, y = pixel / w, x = pixel % w;
  float score = center_heat(heat[index]);
  bool peak = true;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      int iy = y + dy, ix = x + dx;
      if (iy >= 0 && iy < h && ix >= 0 && ix < w &&
          center_heat(heat[int64_t(batch) * hw + iy * w + ix]) > score)
        peak = false;
    }
  quality[index] = peak ? float(heat[index]) : -100.f;
  float cx = float(x) + float(offsets[int64_t(batch) * 2 * hw + pixel]);
  float cy = float(y) + float(offsets[(int64_t(batch) * 2 + 1) * hw + pixel]);
  float sx = fmaxf(float(sizes[int64_t(batch) * 2 * hw + pixel]), 0.f) / 2.f;
  float sy =
      fmaxf(float(sizes[(int64_t(batch) * 2 + 1) * hw + pixel]), 0.f) / 2.f;
  boxes[index * 4 + 0] =
      fminf(fmaxf((cx - sx) * 4.f / float(image_w), 0.f), 1.f);
  boxes[index * 4 + 1] =
      fminf(fmaxf((cy - sy) * 4.f / float(image_h), 0.f), 1.f);
  boxes[index * 4 + 2] =
      fminf(fmaxf((cx + sx) * 4.f / float(image_w), 0.f), 1.f);
  boxes[index * 4 + 3] =
      fminf(fmaxf((cy + sy) * 4.f / float(image_h), 0.f), 1.f);
}

template <class T>
__device__ float roi_pixel(T const* image, int c, int y, int x, int h, int w) {
  return y >= 0 && y < h && x >= 0 && x < w
             ? float(image[(int64_t(c) * h + y) * w + x])
             : 0.f;
}

template <class T>
__global__ void roi_sample_kernel(T const* image, float const* boxes,
                                  float* output, int b, int c, int h, int w,
                                  int k, int r) {
  int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= int64_t(b) * k * c * r * r) return;
  int ox = index % r, oy = (index / r) % r, ch = (index / (r * r)) % c;
  int roi = (index / (int64_t(c) * r * r)) % k,
      batch = index / (int64_t(k) * c * r * r);
  float const* box = boxes + (int64_t(batch) * k + roi) * 4;
  float u = (float(ox) + .5f) / float(r), v = (float(oy) + .5f) / float(r);
  float gx = 2.f * (box[0] + u * (box[2] - box[0])) - 1.f;
  float gy = 2.f * (box[1] + v * (box[3] - box[1])) - 1.f;
  float fx = ((gx + 1.f) * float(w) - 1.f) / 2.f,
        fy = ((gy + 1.f) * float(h) - 1.f) / 2.f;
  int x0 = int(floorf(fx)), y0 = int(floorf(fy));
  float dx = fx - float(x0), dy = fy - float(y0);
  T const* src = image + int64_t(batch) * c * h * w;
  float result = roi_pixel(src, ch, y0, x0, h, w) * (1.f - dx) * (1.f - dy);
  result += roi_pixel(src, ch, y0, x0 + 1, h, w) * dx * (1.f - dy);
  result += roi_pixel(src, ch, y0 + 1, x0, h, w) * (1.f - dx) * dy;
  result += roi_pixel(src, ch, y0 + 1, x0 + 1, h, w) * dx * dy;
  output[index] = result;
}

extern "C" int run_center_decode(int half, void const* heat,
                                 void const* offsets, void const* sizes,
                                 void* quality, void* boxes, int b, int h,
                                 int w, int image_h, int image_w,
                                 void* stream) {
  if (!heat || !offsets || !sizes || !quality || !boxes || b <= 0 || h <= 0 ||
      w <= 0 || image_h <= 0 || image_w <= 0 ||
      int64_t(b) * h * w > INT_MAX / 4)
    return cudaErrorInvalidValue;
  int blocks = (int64_t(b) * h * w + 255) / 256;
  if (half)
    center_decode_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__half const*)heat, (__half const*)offsets, (__half const*)sizes,
        (float*)quality, (float*)boxes, b, h, w, image_h, image_w);
  else
    center_decode_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (float const*)heat, (float const*)offsets, (float const*)sizes,
        (float*)quality, (float*)boxes, b, h, w, image_h, image_w);
  return cudaPeekAtLastError();
}

extern "C" int run_roi_sample(int half, void const* image, void const* boxes,
                              void* output, int b, int c, int h, int w, int k,
                              int r, void* stream) {
  if (!image || !boxes || !output || b <= 0 || c <= 0 || h <= 0 || w <= 0 ||
      k <= 0 || r <= 0 || int64_t(b) * k * c * r * r > INT_MAX)
    return cudaErrorInvalidValue;
  int blocks = (int64_t(b) * k * c * r * r + 255) / 256;
  if (half)
    roi_sample_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__half const*)image, (float const*)boxes, (float*)output, b, c, h, w,
        k, r);
  else
    roi_sample_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (float const*)image, (float const*)boxes, (float*)output, b, c, h, w, k,
        r);
  return cudaPeekAtLastError();
}

class CenterMaskPlugin final : public IPluginV3,
                               public IPluginV3OneCore,
                               public IPluginV3OneBuild,
                               public IPluginV3OneRuntime {
  int32_t kind_, image_h_, image_w_, size_;
  std::array<PluginField, 3> storage_;
  PluginFieldCollection fields_{};

 public:
  CenterMaskPlugin(int kind, int h, int w, int size)
      : kind_(kind), image_h_(h), image_w_(w), size_(size) {
    storage_ = {{{"image_h", &image_h_, PluginFieldType::kINT32, 1},
                 {"image_w", &image_w_, PluginFieldType::kINT32, 1},
                 {"size", &size_, PluginFieldType::kINT32, 1}}};
    fields_.nbFields = 3;
    fields_.fields = storage_.data();
  }
  IPluginCapability* getCapabilityInterface(
      PluginCapabilityType t) noexcept override {
    if (t == PluginCapabilityType::kCORE)
      return static_cast<IPluginV3OneCore*>(this);
    if (t == PluginCapabilityType::kBUILD)
      return static_cast<IPluginV3OneBuild*>(this);
    if (t == PluginCapabilityType::kRUNTIME)
      return static_cast<IPluginV3OneRuntime*>(this);
    return nullptr;
  }
  IPluginV3* clone() noexcept override {
    return new (std::nothrow)
        CenterMaskPlugin(kind_, image_h_, image_w_, size_);
  }
  char const* getPluginName() const noexcept override {
    return kind_ == 0 ? "SceneFieldsCenterDecode"
                      : "SceneFieldsPackedROISample";
  }
  char const* getPluginVersion() const noexcept override { return "1"; }
  char const* getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return kind_ == 0 ? 2 : 1; }
  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
                          DynamicPluginTensorDesc const*,
                          int32_t no) noexcept override {
    return ni == (kind_ == 0 ? 3 : 2) && no == getNbOutputs() ? 0 : -1;
  }
  int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const*,
                             int32_t ni) const noexcept override {
    if (ni != (kind_ == 0 ? 3 : 2) || no != getNbOutputs()) return -1;
    for (int i = 0; i < no; ++i) out[i] = DataType::kFLOAT;
    return 0;
  }
  int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*,
                          int32_t, DimsExprs* out, int32_t no,
                          IExprBuilder& eb) noexcept override {
    if (ni != (kind_ == 0 ? 3 : 2) || no != getNbOutputs() || in[0].nbDims != 4)
      return -1;
    if (kind_ == 0) {
      for (int i = 0; i < 2; ++i) {
        out[i].nbDims = 3;
        out[i].d[0] = in[0].d[0];
        out[i].d[1] =
            eb.operation(DimensionOperation::kPROD, *in[0].d[2], *in[0].d[3]);
        out[i].d[2] = eb.constant(i == 0 ? 1 : 4);
      }
    } else {
      if (in[1].nbDims != 3) return -1;
      out[0].nbDims = 5;
      out[0].d[0] = in[0].d[0];
      out[0].d[1] = in[1].d[1];
      out[0].d[2] = in[0].d[1];
      out[0].d[3] = out[0].d[4] = eb.constant(size_);
    }
    return 0;
  }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
                                 int32_t ni, int32_t no) noexcept override {
    if (ni != (kind_ == 0 ? 3 : 2) || no != getNbOutputs() || pos < 0 ||
        pos >= ni + no || io[pos].desc.format != TensorFormat::kLINEAR)
      return false;
    auto type = io[pos].desc.type;
    if (pos >= ni || (kind_ == 1 && pos == 1)) return type == DataType::kFLOAT;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    return type == io[0].desc.type;
  }
  size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                          DynamicPluginTensorDesc const*,
                          int32_t) const noexcept override {
    return 0;
  }
  int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
                        PluginTensorDesc const* out,
                        int32_t no) noexcept override {
    if (ni != (kind_ == 0 ? 3 : 2) || no != getNbOutputs()) return -1;
    auto const& d = in[0].dims;
    if (d.nbDims != 4 || d.d[0] <= 0 || d.d[1] <= 0 || d.d[2] <= 0 ||
        d.d[3] <= 0)
      return -1;
    if (kind_ == 0) {
      if (d.d[1] != 1 || d.d[2] != (image_h_ + 3) / 4 ||
          d.d[3] != (image_w_ + 3) / 4)
        return -1;
      for (int i = 1; i < 3; ++i) {
        auto const& s = in[i].dims;
        if (s.nbDims != 4 || s.d[0] != d.d[0] || s.d[1] != 2 ||
            s.d[2] != d.d[2] || s.d[3] != d.d[3])
          return -1;
      }
      for (int i = 0; i < 2; ++i) {
        auto const& s = out[i].dims;
        if (s.nbDims != 3 || s.d[0] != d.d[0] || s.d[1] != d.d[2] * d.d[3] ||
            s.d[2] != (i == 0 ? 1 : 4))
          return -1;
      }
      if (int64_t(d.d[0]) * d.d[2] * d.d[3] > INT_MAX / 4) return -1;
    } else {
      auto const& boxes = in[1].dims;
      if (boxes.nbDims != 3 || boxes.d[0] != d.d[0] || boxes.d[1] <= 0 ||
          boxes.d[2] != 4 || size_ <= 0)
        return -1;
      auto const& s = out[0].dims;
      if (s.nbDims != 5 || s.d[0] != d.d[0] || s.d[1] != boxes.d[1] ||
          s.d[2] != d.d[1] || s.d[3] != size_ || s.d[4] != size_ ||
          int64_t(s.d[0]) * s.d[1] * s.d[2] * size_ * size_ > INT_MAX)
        return -1;
    }
    return 0;
  }
  int32_t enqueue(PluginTensorDesc const* desc, PluginTensorDesc const*,
                  void const* const* in, void* const* out, void*,
                  cudaStream_t stream) noexcept override {
    auto const& d = desc[0].dims;
    int status;
    if (kind_ == 0)
      status = run_center_decode(desc[0].type == DataType::kHALF, in[0], in[1],
                                 in[2], out[0], out[1], d.d[0], d.d[2], d.d[3],
                                 image_h_, image_w_, stream);
    else
      status = run_roi_sample(desc[0].type == DataType::kHALF, in[0], in[1],
                              out[0], d.d[0], d.d[1], d.d[2], d.d[3],
                              desc[1].dims.d[1], size_, stream);
    return status == cudaSuccess ? 0 : -1;
  }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    return clone();
  }
  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    return &fields_;
  }
};

template <int Kind>
class CenterMaskCreator : public IPluginCreatorV3One {
  std::array<PluginField, 3> storage_{
      {{"image_h", nullptr, PluginFieldType::kINT32, 1},
       {"image_w", nullptr, PluginFieldType::kINT32, 1},
       {"size", nullptr, PluginFieldType::kINT32, 1}}};
  PluginFieldCollection fields_{3, storage_.data()};

 public:
  IPluginV3* createPlugin(char const*, PluginFieldCollection const* fields,
                          TensorRTPhase) noexcept override {
    int h = 0, w = 0, size = 0;
    if (!fields) return nullptr;
    for (int i = 0; i < fields->nbFields; ++i) {
      auto const& f = fields->fields[i];
      if (!f.name || !f.data || f.type != PluginFieldType::kINT32 ||
          f.length != 1)
        return nullptr;
      int value = *static_cast<int32_t const*>(f.data);
      if (!std::strcmp(f.name, "image_h"))
        h = value;
      else if (!std::strcmp(f.name, "image_w"))
        w = value;
      else if (!std::strcmp(f.name, "size"))
        size = value;
      else
        return nullptr;
    }
    if ((Kind == 0 && (h <= 0 || w <= 0)) || (Kind == 1 && size <= 0))
      return nullptr;
    return new (std::nothrow) CenterMaskPlugin(Kind, h, w, size);
  }
  PluginFieldCollection const* getFieldNames() noexcept override {
    return &fields_;
  }
  char const* getPluginName() const noexcept override {
    return Kind == 0 ? "SceneFieldsCenterDecode" : "SceneFieldsPackedROISample";
  }
  char const* getPluginVersion() const noexcept override { return "1"; }
  char const* getPluginNamespace() const noexcept override { return ""; }
};
class CenterDecodeCreator final : public CenterMaskCreator<0> {};
class PackedROICreator final : public CenterMaskCreator<1> {};
REGISTER_TENSORRT_PLUGIN(CenterDecodeCreator);
REGISTER_TENSORRT_PLUGIN(PackedROICreator);
