#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct StatefulInputSpec
{
    std::string name;
    std::vector<int32_t> dimensions;
    std::size_t bytes;
};

std::vector<StatefulInputSpec> bevformerStatefulInputSpecs();

class StatefulInt8Calibrator final : public nvinfer1::IInt8EntropyCalibrator2
{
public:
    StatefulInt8Calibrator(std::string calibrationRoot,
                           std::string scenesFile,
                           std::string cachePath,
                           std::vector<StatefulInputSpec> inputs);
    ~StatefulInt8Calibrator() noexcept override;

    int32_t getBatchSize() const noexcept override;
    bool getBatch(void* bindings[], char const* names[], int32_t nbBindings) noexcept override;
    void const* readCalibrationCache(std::size_t& length) noexcept override;
    void writeCalibrationCache(void const* cache, std::size_t length) noexcept override;

    std::size_t consumedBatches() const noexcept;
    bool failed() const noexcept;
    bool cacheWritten() const noexcept;
    std::string const& error() const noexcept;

private:
    std::string calibrationRoot_;
    std::string cachePath_;
    std::vector<StatefulInputSpec> inputs_;
    std::vector<std::string> frameDirectories_;
    std::vector<void*> deviceBuffers_;
    std::size_t nextFrame_{0};
    bool failed_{false};
    bool cacheWritten_{false};
    std::string error_;

    void fail(std::string const& message) noexcept;
};
