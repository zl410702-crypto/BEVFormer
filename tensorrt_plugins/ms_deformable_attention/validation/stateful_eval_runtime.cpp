#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <array>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) last_error = message;
  }
  static thread_local std::string last_error;
};
thread_local std::string Logger::last_error;
thread_local std::string error;

template <typename T> struct Destroy {
  void operator()(T* p) const { if (p) p->destroy(); }
};

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

const std::array<const char*, 6> inputs = {
    "images", "prev_bev", "can_bus", "shift", "lidar2img", "use_prev_bev"};
const std::array<const char*, 3> outputs = {
    "all_cls_scores", "all_bbox_preds", "bev_embed"};

struct Runtime {
  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime, Destroy<nvinfer1::IRuntime>> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine, Destroy<nvinfer1::ICudaEngine>> engine;
  std::unique_ptr<nvinfer1::IExecutionContext, Destroy<nvinfer1::IExecutionContext>> context;
  std::vector<void*> bindings;
  std::vector<size_t> sizes;
  std::array<int, 6> input_ids;
  std::array<int, 3> output_ids;

  Runtime(const char* path, const char* plugin) {
    if (!dlopen(plugin, RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open engine");
    auto length = file.tellg();
    if (length <= 0) throw std::runtime_error("empty engine");
    std::vector<char> bytes(static_cast<size_t>(length));
    file.seekg(0);
    if (!file.read(bytes.data(), length)) throw std::runtime_error("cannot read engine");
    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime) throw std::runtime_error("cannot create TensorRT runtime");
    engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine) throw std::runtime_error("cannot deserialize engine");
    context.reset(engine->createExecutionContext());
    if (!context) throw std::runtime_error("cannot create execution context");
    if (engine->getNbBindings() != 9) throw std::runtime_error("expected nine bindings");
    for (size_t i = 0; i < inputs.size(); ++i) {
      input_ids[i] = engine->getBindingIndex(inputs[i]);
      if (input_ids[i] < 0 || !engine->bindingIsInput(input_ids[i]))
        throw std::runtime_error(std::string("missing input ") + inputs[i]);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      output_ids[i] = engine->getBindingIndex(outputs[i]);
      if (output_ids[i] < 0 || engine->bindingIsInput(output_ids[i]))
        throw std::runtime_error(std::string("missing output ") + outputs[i]);
    }
    bindings.resize(9, nullptr);
    sizes.resize(9);
    for (int i = 0; i < 9; ++i) {
      if (engine->getBindingDataType(i) != nvinfer1::DataType::kFLOAT)
        throw std::runtime_error("expected FP32 bindings");
      auto dims = context->getBindingDimensions(i);
      size_t count = 1;
      for (int d = 0; d < dims.nbDims; ++d) {
        if (dims.d[d] <= 0) throw std::runtime_error("dynamic binding unsupported");
        count *= dims.d[d];
      }
      sizes[i] = count * sizeof(float);
    }
    const size_t expected[] = {6*3*480*800, 2500*256, 18, 2, 6*4*4, 1,
                               6*900*10, 6*900*10, 2500*256};
    for (size_t i = 0; i < 6; ++i)
      if (sizes[input_ids[i]] != expected[i]*sizeof(float))
        throw std::runtime_error(std::string("input size mismatch: ") + inputs[i]);
    for (size_t i = 0; i < 3; ++i)
      if (sizes[output_ids[i]] != expected[i+6]*sizeof(float))
        throw std::runtime_error(std::string("output size mismatch: ") + outputs[i]);
    try {
      for (int i = 0; i < 9; ++i) check(cudaMalloc(&bindings[i], sizes[i]));
    } catch (...) {
      for (void* p : bindings) if (p) cudaFree(p);
      throw;
    }
  }
  ~Runtime() { for (void* p : bindings) if (p) cudaFree(p); }
};
}

extern "C" const char* bev_eval_error() { return error.c_str(); }
extern "C" void* bev_eval_create(const char* engine, const char* plugin) {
  try { return new Runtime(engine, plugin); }
  catch (const std::exception& e) { error = e.what(); return nullptr; }
}
extern "C" int bev_eval_run(void* handle, const void** in, void** out) {
  try {
    auto* r = static_cast<Runtime*>(handle);
    for (size_t i = 0; i < 6; ++i) {
      int id = r->input_ids[i];
      check(cudaMemcpy(r->bindings[id], in[i], r->sizes[id], cudaMemcpyHostToDevice));
    }
    if (!r->context->executeV2(r->bindings.data()))
      throw std::runtime_error("TensorRT execution failed");
    for (size_t i = 0; i < 3; ++i) {
      int id = r->output_ids[i];
      check(cudaMemcpy(out[i], r->bindings[id], r->sizes[id], cudaMemcpyDeviceToHost));
    }
    return 0;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
extern "C" void bev_eval_destroy(void* handle) { delete static_cast<Runtime*>(handle); }
