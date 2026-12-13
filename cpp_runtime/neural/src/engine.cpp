// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <neural_perception/engine.h>
#include <NvInfer.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

namespace neural_perception::runtime {
namespace {
void load_bundled_perception_plugin(const std::string& engine_path) {
  auto path = std::filesystem::path(engine_path).parent_path() / "libscenefields_perception.so";
  if (!std::filesystem::is_regular_file(path)) return;
  // TensorRT's global creator registry retains plugin objects. Keep the library
  // loaded for the process lifetime, including after the last engine is closed.
  static std::mutex mutex;
  static std::map<std::string, void*> handles;
  std::lock_guard<std::mutex> guard(mutex);
  const auto key = std::filesystem::canonical(path).string();
  if (handles.count(key)) return;
  void* handle = dlopen(key.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!handle) throw std::runtime_error("Cannot load perception plugin: " + std::string(dlerror()));
  handles.emplace(key, handle);
}
}  // namespace
int tensorrt_version() { return getInferLibVersion(); }
struct EngineExecutor::Impl {
  struct Logger : nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
      if (severity <= Severity::kWARNING) std::cerr << "TensorRT: " << message << '\n';
    }
  };
  static Logger& logger() { static Logger instance; return instance; }
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::vector<EngineTensor> tensors;
  std::set<std::string> bound;
  int device;
};

EngineExecutor::EngineExecutor(const std::string& path, int device) : impl_(new Impl) {
  impl_->device = device;
  if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("Invalid CUDA device");
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("Cannot read TensorRT engine: " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  load_bundled_perception_plugin(path);
  impl_->runtime.reset(nvinfer1::createInferRuntime(Impl::logger()));
  if (!impl_->runtime) throw std::runtime_error("Cannot create TensorRT runtime");
  impl_->engine.reset(impl_->runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!impl_->engine) throw std::runtime_error("Cannot deserialize engine; verify GPU, TensorRT, and plugins");
  impl_->context.reset(impl_->engine->createExecutionContext());
  if (!impl_->context) throw std::runtime_error("Cannot create TensorRT execution context");
  for (int i = 0; i < impl_->engine->getNbIOTensors(); ++i) {
    const char* name = impl_->engine->getIOTensorName(i);
    const auto dims = impl_->engine->getTensorShape(name);
    EngineTensor tensor{name, {}, static_cast<int>(impl_->engine->getTensorDataType(name)),
                        impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT};
    for (int j = 0; j < dims.nbDims; ++j) {
      if (dims.d[j] <= 0) throw std::runtime_error("Fixed positive dimensions required: " + tensor.name);
      tensor.shape.push_back(dims.d[j]);
    }
    impl_->tensors.push_back(tensor);
  }
}
EngineExecutor::~EngineExecutor() = default;
const std::vector<EngineTensor>& EngineExecutor::tensors() const { return impl_->tensors; }
void EngineExecutor::bind(const std::string& name, void* buffer) {
  if (cudaSetDevice(impl_->device) != cudaSuccess) throw std::runtime_error("Cannot select engine device");
  bool found = false;
  for (const auto& tensor : impl_->tensors) found |= tensor.name == name;
  if (!found || !buffer || !impl_->context->setTensorAddress(name.c_str(), buffer))
    throw std::runtime_error("Cannot bind engine tensor: " + name);
  impl_->bound.insert(name);
}
void EngineExecutor::enqueue(cudaStream_t stream) {
  if (cudaSetDevice(impl_->device) != cudaSuccess || impl_->bound.size() != impl_->tensors.size())
    throw std::runtime_error("Engine tensors must all be bound on the configured device");
  if (!impl_->context->enqueueV3(stream)) throw std::runtime_error("TensorRT enqueue failed");
}
}
