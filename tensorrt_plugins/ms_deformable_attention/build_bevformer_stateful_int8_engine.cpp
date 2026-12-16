#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <dlfcn.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "stateful_int8_calibrator.h"

namespace
{
class Logger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* message) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TensorRT] " << static_cast<int32_t>(severity)
                      << ": " << message << '\n';
        }
    }
};

template <typename T>
struct TrtDestroy
{
    void operator()(T* value) const noexcept
    {
        if (value != nullptr)
        {
            value->destroy();
        }
    }
};

template <typename T>
using TrtPtr = std::unique_ptr<T, TrtDestroy<T>>;

struct Options
{
    std::string model;
    std::string plugin;
    std::string calibrationRoot;
    std::string scenesFile;
    std::string engine;
    std::string cache;
    uint64_t workspaceMiB{1024};
    int32_t minTimingIterations{1};
    int32_t avgTimingIterations{1};
    int32_t expectedPluginLayers{12};
};

bool exists(std::string const& path)
{
    std::ifstream input(path, std::ios::binary);
    return input.good();
}

Options parseOptions(int argc, char** argv)
{
    if (argc < 7)
    {
        throw std::invalid_argument("six positional arguments are required");
    }
    Options options;
    options.model = argv[1];
    options.plugin = argv[2];
    options.calibrationRoot = argv[3];
    options.scenesFile = argv[4];
    options.engine = argv[5];
    options.cache = argv[6];
    for (int32_t i = 7; i < argc; ++i)
    {
        std::string const argument(argv[i]);
        if (argument.rfind("--workspace-mib=", 0) == 0)
        {
            options.workspaceMiB = std::stoull(argument.substr(16));
            if (options.workspaceMiB == 0 || options.workspaceMiB > 65536)
            {
                throw std::invalid_argument("workspace MiB must be in [1,65536]");
            }
        }
        else if (argument.rfind("--expected-plugin-layers=", 0) == 0)
        {
            options.expectedPluginLayers = std::stoi(argument.substr(25));
            if (options.expectedPluginLayers < 0 || options.expectedPluginLayers > 1024)
            {
                throw std::invalid_argument("expected plugin layer count is invalid");
            }
        }
        else if (argument.rfind("--min-timing-iterations=", 0) == 0)
        {
            options.minTimingIterations = std::stoi(argument.substr(24));
        }
        else if (argument.rfind("--avg-timing-iterations=", 0) == 0)
        {
            options.avgTimingIterations = std::stoi(argument.substr(24));
        }
        else
        {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }
    if (options.minTimingIterations < 1 || options.minTimingIterations > 100 ||
        options.avgTimingIterations < 1 || options.avgTimingIterations > 100)
    {
        throw std::invalid_argument("timing iterations must be in [1,100]");
    }
    return options;
}

bool sameShape(nvinfer1::Dims const& actual,
               std::vector<int32_t> const& expected)
{
    if (actual.nbDims != static_cast<int32_t>(expected.size()))
    {
        return false;
    }
    for (int32_t i = 0; i < actual.nbDims; ++i)
    {
        if (actual.d[i] != expected[static_cast<std::size_t>(i)])
        {
            return false;
        }
    }
    return true;
}

bool save(std::string const& path, nvinfer1::IHostMemory const& engine)
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    return output && output.write(static_cast<char const*>(engine.data()),
                                  static_cast<std::streamsize>(engine.size())).good();
}

void printUsage(char const* program)
{
    std::cerr << "Usage: " << program
              << " model.onnx plugin.so calibration_root scenes.txt engine cache"
              << " [--workspace-mib=N] [--min-timing-iterations=N]"
              << " [--avg-timing-iterations=N] [--expected-plugin-layers=N]\n";
}
} // namespace

int main(int argc, char** argv)
{
    Options options;
    try
    {
        options = parseOptions(argc, argv);
    }
    catch (std::exception const& error)
    {
        printUsage(argv[0]);
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
    if (!exists(options.model) || !exists(options.plugin) ||
        !exists(options.scenesFile) || exists(options.engine) || exists(options.cache))
    {
        std::cerr << "missing input or refusing to overwrite engine/cache\n";
        return 2;
    }

    void* plugin = dlopen(options.plugin.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (plugin == nullptr)
    {
        std::cerr << "dlopen failed: " << dlerror() << '\n';
        return 1;
    }

    Logger logger;
    TrtPtr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    uint32_t const flags = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    TrtPtr<nvinfer1::INetworkDefinition> network{
        builder == nullptr ? nullptr : builder->createNetworkV2(flags)};
    TrtPtr<nvonnxparser::IParser> parser{
        network == nullptr ? nullptr : nvonnxparser::createParser(*network, logger)};
    if (builder == nullptr || network == nullptr || parser == nullptr)
    {
        std::cerr << "failed to create TensorRT builder/network/parser\n";
        return 1;
    }
    if (!parser->parseFromFile(options.model.c_str(),
            static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING)))
    {
        std::cerr << "ONNX parse failed with " << parser->getNbErrors() << " errors\n";
        return 1;
    }

    std::vector<StatefulInputSpec> const inputSpecs = bevformerStatefulInputSpecs();
    if (network->getNbInputs() != static_cast<int32_t>(inputSpecs.size()))
    {
        std::cerr << "expected six stateful network inputs, got "
                  << network->getNbInputs() << '\n';
        return 1;
    }
    for (StatefulInputSpec const& expected : inputSpecs)
    {
        nvinfer1::ITensor* actual = nullptr;
        for (int32_t i = 0; i < network->getNbInputs(); ++i)
        {
            if (expected.name == network->getInput(i)->getName())
            {
                actual = network->getInput(i);
                break;
            }
        }
        if (actual == nullptr ||
            actual->getType() != nvinfer1::DataType::kFLOAT ||
            !sameShape(actual->getDimensions(), expected.dimensions))
        {
            std::cerr << "stateful input contract mismatch: " << expected.name << '\n';
            return 1;
        }
    }

    int32_t pluginLayers = 0;
    for (int32_t i = 0; i < network->getNbLayers(); ++i)
    {
        if (network->getLayer(i)->getType() == nvinfer1::LayerType::kPLUGIN_V2)
        {
            ++pluginLayers;
        }
    }
    if (pluginLayers != options.expectedPluginLayers)
    {
        std::cerr << "expected " << options.expectedPluginLayers
                  << " plugin layers, got " << pluginLayers << '\n';
        return 1;
    }
    std::cout << "Parser: PASS\nStateful inputs: " << network->getNbInputs()
              << "\nPluginV2 layers: " << pluginLayers << '\n';

    StatefulInt8Calibrator calibrator(options.calibrationRoot, options.scenesFile,
                                      options.cache, inputSpecs);
    TrtPtr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (config == nullptr)
    {
        std::cerr << "failed to create builder config\n";
        return 1;
    }
    config->setMaxWorkspaceSize(options.workspaceMiB << 20);
    config->setMinTimingIterations(options.minTimingIterations);
    config->setAvgTimingIterations(options.avgTimingIterations);
    config->setFlag(nvinfer1::BuilderFlag::kINT8);
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
    config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    config->setInt8Calibrator(&calibrator);

    std::cout << "Precision flags: INT8 + FP16 fallback\n"
              << "Calibration frames: 400\n"
              << "Workspace MiB: " << options.workspaceMiB << '\n';
    TrtPtr<nvinfer1::IHostMemory> serialized{
        builder->buildSerializedNetwork(*network, *config)};
    if (serialized == nullptr || calibrator.failed() ||
        calibrator.consumedBatches() != 400 || !calibrator.cacheWritten())
    {
        std::cerr << "INT8 engine build/calibration failed; frames consumed: "
                  << calibrator.consumedBatches() << "; error: "
                  << calibrator.error() << '\n';
        return 1;
    }
    if (!save(options.engine, *serialized))
    {
        std::cerr << "failed to save engine: " << options.engine << '\n';
        return 1;
    }
    std::cout << "INT8/FP16 engine: PASS\nCalibration batches: "
              << calibrator.consumedBatches() << "\nEngine bytes: "
              << serialized->size() << '\n';
    (void)plugin;
    return 0;
}
