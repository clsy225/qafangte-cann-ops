#include "../op_kernel/rms_norm_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    RmsNormCustomTilingData* tiling = context->GetTilingData<RmsNormCustomTilingData>();
    const gert::StorageShape* x_shape = context->GetInputShape(0);   // x [..., H]
    int64_t x_rank = x_shape->GetStorageShape().GetDimNum();
    int64_t hidden = (x_rank > 0) ? x_shape->GetStorageShape().GetDim(x_rank - 1) : 0;
    int64_t total = 1;
    for (int64_t d = 0; d < x_rank; ++d) {
        total *= x_shape->GetStorageShape().GetDim(d);
    }
    tiling->hidden = static_cast<uint32_t>(hidden);
    tiling->rows = static_cast<uint32_t>((hidden > 0) ? (total / hidden) : 1);
    tiling->invH = (hidden > 0) ? (1.0f / static_cast<float>(hidden)) : 0.0f;
    context->SetBlockDim(8);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class RmsNormCustom : public OpDef {
public:
    explicit RmsNormCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(RmsNormCustom);
}
