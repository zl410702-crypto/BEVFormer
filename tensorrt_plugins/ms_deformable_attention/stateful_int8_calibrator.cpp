#include "stateful_int8_calibrator.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace
{
std::size_t elementCount(std::vector<int32_t> const& dimensions)
{
    std::size_t count = 1;
    for (int32_t dimension : dimensions)
    {
        if (dimension <= 0 || count > static_cast<std::size_t>(-1) /
                                          static_cast<std::size_t>(dimension))
        {
            throw std::invalid_argument("input dimensions must be positive and fit size_t");
        }
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

std::string frameDirectory(std::string const& root,
                           std::string const& scene,
                           int32_t frame)
{
    std::ostringstream name;
    name << root << '/' << scene << "/frame_";
    if (frame < 10)
    {
        name << "00";
    }
    else if (frame < 100)
    {
        name << '0';
    }
    name << frame;
    return name.str();
}

std::vector<char> readBinary(std::string const& path, std::size_t expectedBytes)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
    {
        throw std::runtime_error("cannot open calibration tensor: " + path);
    }
    std::streamoff const fileBytes = input.tellg();
    if (fileBytes < 0 || static_cast<std::size_t>(fileBytes) != expectedBytes)
    {
        throw std::runtime_error("calibration tensor byte-size mismatch: " + path);
    }
    input.seekg(0);
    std::vector<char> data(expectedBytes);
    if (!input.read(data.data(), static_cast<std::streamsize>(expectedBytes)))
    {
        throw std::runtime_error("cannot read calibration tensor: " + path);
    }
    return data;
}

int32_t inputIndex(std::vector<StatefulInputSpec> const& inputs,
                   std::string const& name)
{
    for (std::size_t index = 0; index < inputs.size(); ++index)
    {
        if (inputs[index].name == name)
        {
            return static_cast<int32_t>(index);
        }
    }
    return -1;
}
} // namespace

std::vector<StatefulInputSpec> bevformerStatefulInputSpecs()
{
    std::vector<StatefulInputSpec> inputs{
        {"images", {1, 6, 3, 480, 800}, 0},
        {"prev_bev", {2500, 1, 256}, 0},
        {"can_bus", {1, 18}, 0},
        {"shift", {1, 2}, 0},
        {"lidar2img", {1, 6, 4, 4}, 0},
        {"use_prev_bev", {1}, 0},
    };
    for (StatefulInputSpec& input : inputs)
    {
        input.bytes = elementCount(input.dimensions) * sizeof(float);
    }
    return inputs;
}

StatefulInt8Calibrator::StatefulInt8Calibrator(
    std::string calibrationRoot,
    std::string scenesFile,
    std::string cachePath,
    std::vector<StatefulInputSpec> inputs)
    : calibrationRoot_(std::move(calibrationRoot)),
      cachePath_(std::move(cachePath)),
      inputs_(std::move(inputs))
{
    if (inputs_.size() != 6)
    {
        throw std::invalid_argument("stateful calibrator requires six network inputs");
    }

    std::ifstream scenes(scenesFile);
    if (!scenes)
    {
        throw std::runtime_error("cannot open calibration scenes file: " + scenesFile);
    }
    std::set<std::string> uniqueScenes;
    std::string scene;
    while (std::getline(scenes, scene))
    {
        if (scene.empty())
        {
            continue;
        }
        if (!uniqueScenes.insert(scene).second)
        {
            throw std::invalid_argument("duplicate scene in calibration list: " + scene);
        }
        for (int32_t frame = 0; frame < 10; ++frame)
        {
            frameDirectories_.push_back(frameDirectory(calibrationRoot_, scene, frame));
        }
    }
    if (frameDirectories_.size() != 400)
    {
        throw std::invalid_argument("calibration list must contain 40 scenes x 10 frames");
    }

    deviceBuffers_.reserve(inputs_.size());
    for (StatefulInputSpec const& input : inputs_)
    {
        void* device = nullptr;
        cudaError_t const status = cudaMalloc(&device, input.bytes);
        if (status != cudaSuccess)
        {
            for (void* allocated : deviceBuffers_)
            {
                cudaFree(allocated);
            }
            deviceBuffers_.clear();
            throw std::runtime_error(std::string("cudaMalloc failed: ") +
                                     cudaGetErrorString(status));
        }
        deviceBuffers_.push_back(device);
    }
}

StatefulInt8Calibrator::~StatefulInt8Calibrator() noexcept
{
    for (void* device : deviceBuffers_)
    {
        if (device != nullptr)
        {
            cudaFree(device);
        }
    }
}

int32_t StatefulInt8Calibrator::getBatchSize() const noexcept
{
    return 1;
}

bool StatefulInt8Calibrator::getBatch(void* bindings[],
                                      char const* names[],
                                      int32_t nbBindings) noexcept
{
    if (failed_ || nextFrame_ >= frameDirectories_.size())
    {
        return false;
    }
    if (bindings == nullptr || names == nullptr ||
        nbBindings != static_cast<int32_t>(inputs_.size()))
    {
        fail("TensorRT calibration binding count does not match the six-input contract");
        return false;
    }

    try
    {
        std::vector<bool> seen(inputs_.size(), false);
        std::string const& directory = frameDirectories_[nextFrame_];
        for (int32_t binding = 0; binding < nbBindings; ++binding)
        {
            if (names[binding] == nullptr)
            {
                throw std::runtime_error("TensorRT supplied a null calibration binding name");
            }
            int32_t const index = inputIndex(inputs_, names[binding]);
            if (index < 0 || seen[static_cast<std::size_t>(index)])
            {
                throw std::runtime_error(std::string("unexpected calibration input: ") + names[binding]);
            }
            seen[static_cast<std::size_t>(index)] = true;
            StatefulInputSpec const& input = inputs_[static_cast<std::size_t>(index)];
            std::vector<char> data = readBinary(
                directory + '/' + input.name + ".bin", input.bytes);
            cudaError_t const status = cudaMemcpy(
                deviceBuffers_[static_cast<std::size_t>(index)], data.data(), input.bytes,
                cudaMemcpyHostToDevice);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(std::string("calibration cudaMemcpy failed: ") +
                                         cudaGetErrorString(status));
            }
            bindings[binding] = deviceBuffers_[static_cast<std::size_t>(index)];
        }
        if (std::find(seen.begin(), seen.end(), false) != seen.end())
        {
            throw std::runtime_error("TensorRT omitted a required calibration input");
        }
        ++nextFrame_;
        return true;
    }
    catch (std::exception const& error)
    {
        fail(error.what());
        return false;
    }
}

void const* StatefulInt8Calibrator::readCalibrationCache(std::size_t& length) noexcept
{
    length = 0;
    return nullptr;
}

void StatefulInt8Calibrator::writeCalibrationCache(void const* cache,
                                                   std::size_t length) noexcept
{
    try
    {
        if (cache == nullptr || length == 0)
        {
            fail("TensorRT returned an empty calibration cache");
            return;
        }
        std::ofstream output(cachePath_, std::ios::binary | std::ios::trunc);
        if (!output || !output.write(static_cast<char const*>(cache),
                                     static_cast<std::streamsize>(length)))
        {
            fail("failed to write calibration cache: " + cachePath_);
            return;
        }
        cacheWritten_ = true;
    }
    catch (std::exception const& error)
    {
        fail(error.what());
    }
}

std::size_t StatefulInt8Calibrator::consumedBatches() const noexcept
{
    return nextFrame_;
}

bool StatefulInt8Calibrator::failed() const noexcept
{
    return failed_;
}

bool StatefulInt8Calibrator::cacheWritten() const noexcept
{
    return cacheWritten_;
}

std::string const& StatefulInt8Calibrator::error() const noexcept
{
    return error_;
}

void StatefulInt8Calibrator::fail(std::string const& message) noexcept
{
    failed_ = true;
    error_ = message;
    std::cerr << "Calibration error: " << message << '\n';
}
