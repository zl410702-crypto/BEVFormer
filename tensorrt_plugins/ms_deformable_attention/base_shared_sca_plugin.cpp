// TensorRT wrapper for the FP32 shared-projection SCA sampler.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <new>
#include <string>

extern "C" int launchBaseSharedSCA(cudaStream_t, float const*, float const*,
    int32_t const*, float const*, float const*, int32_t const*, int32_t const*,
    int32_t*, float*, int, int, int, int, int, int, int, int);

namespace
{
using namespace nvinfer1;
constexpr char kName[] = "BaseSharedSCA";
constexpr char kVersion[] = "1";

bool valid(PluginTensorDesc const* x)
{
    auto const& v = x[0].dims;
    auto const& r = x[1].dims;
    auto const& m = x[2].dims;
    auto const& o = x[3].dims;
    auto const& w = x[4].dims;
    auto const& s = x[5].dims;
    auto const& l = x[6].dims;
    if (v.nbDims != 4 || r.nbDims != 4 || m.nbDims != 3 || o.nbDims != 6
        || w.nbDims != 4 || s.nbDims != 2 || l.nbDims != 1)
        return false;
    int const cameras = v.d[0], queries = r.d[1], anchors = r.d[2];
    int const heads = v.d[2], channels = v.d[3], levels = w.d[2], points = w.d[3];
    return cameras > 0 && queries > 0 && anchors > 0 && v.d[1] > 0
        && heads > 0 && channels > 0 && heads * channels <= 1024
        && levels > 0 && points > 0 && points % anchors == 0
        && r.d[0] == cameras && r.d[3] == 2
        && m.d[0] == cameras && m.d[1] == queries && m.d[2] == anchors
        && o.d[0] == queries && o.d[1] == heads && o.d[2] == levels
        && o.d[3] == points / anchors && o.d[4] == anchors && o.d[5] == 2
        && w.d[0] == queries && w.d[1] == heads
        && s.d[0] == levels && s.d[1] == 2 && l.d[0] == levels;
}

class BaseSharedSCA final : public IPluginV2DynamicExt
{
public:
    char const* getPluginType() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return kVersion; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DimsExprs getOutputDimensions(int32_t index, DimsExprs const* in,
        int32_t count, IExprBuilder& builder) noexcept override
    {
        DimsExprs out{};
        if (index != 0 || count != 7 || in[0].nbDims != 4 || in[1].nbDims != 4)
            return out;
        out.nbDims = 2;
        out.d[0] = in[1].d[1];
        out.d[1] = builder.operation(DimensionOperation::kPROD, *in[0].d[2], *in[0].d[3]);
        return out;
    }
    bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* in,
        int32_t count, int32_t outputs) noexcept override
    {
        if (count != 7 || outputs != 1 || pos < 0 || pos > count) return false;
        auto const type = pos == 2 ? DataType::kINT32 :
            (pos == 5 || pos == 6 ? DataType::kINT32 : DataType::kFLOAT);
        return in[pos].type == type && in[pos].format == TensorFormat::kLINEAR;
    }
    void configurePlugin(DynamicPluginTensorDesc const*, int32_t,
        DynamicPluginTensorDesc const*, int32_t) noexcept override {}
    size_t getWorkspaceSize(PluginTensorDesc const* in, int32_t count,
        PluginTensorDesc const*, int32_t) const noexcept override
    {
        return count == 7 && valid(in) ?
            static_cast<size_t>(in[1].dims.d[1]) * (in[0].dims.d[0] + 1) * sizeof(int32_t) : 0;
    }
    int32_t enqueue(PluginTensorDesc const* d, PluginTensorDesc const*,
        void const* const* x, void* const* y, void* work, cudaStream_t stream) noexcept override
    {
        if (!valid(d) || !work) return 1;
        return launchBaseSharedSCA(stream, static_cast<float const*>(x[0]),
            static_cast<float const*>(x[1]), static_cast<int32_t const*>(x[2]),
            static_cast<float const*>(x[3]), static_cast<float const*>(x[4]),
            static_cast<int32_t const*>(x[5]), static_cast<int32_t const*>(x[6]),
            static_cast<int32_t*>(work), static_cast<float*>(y[0]),
            d[0].dims.d[0], d[1].dims.d[1], d[0].dims.d[1], d[0].dims.d[2],
            d[0].dims.d[3], d[4].dims.d[2], d[4].dims.d[3], d[1].dims.d[2]);
    }
    DataType getOutputDataType(int32_t, DataType const*, int32_t) const noexcept override
    { return DataType::kFLOAT; }
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    void destroy() noexcept override { delete this; }
    BaseSharedSCA* clone() const noexcept override
    {
        auto* p = new (std::nothrow) BaseSharedSCA;
        if (p) p->setPluginNamespace(getPluginNamespace());
        return p;
    }
    void setPluginNamespace(char const* ns) noexcept override { mNamespace = ns; }
    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    std::string mNamespace;
};

class BaseSharedSCACreator final : public IPluginCreator
{
public:
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return kVersion; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFields; }
    IPluginV2* createPlugin(char const*, PluginFieldCollection const* fields) noexcept override
    { return fields && fields->nbFields == 0 ? make() : nullptr; }
    IPluginV2* deserializePlugin(char const*, void const*, size_t length) noexcept override
    { return length == 0 ? make() : nullptr; }
    void setPluginNamespace(char const* ns) noexcept override { mNamespace = ns; }
    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    IPluginV2* make() const noexcept
    {
        auto* p = new (std::nothrow) BaseSharedSCA;
        if (p) p->setPluginNamespace(mNamespace.c_str());
        return p;
    }
    PluginFieldCollection mFields{};
    std::string mNamespace;
};

REGISTER_TENSORRT_PLUGIN(BaseSharedSCACreator);
} // namespace
