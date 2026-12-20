#include "../op_kernel/w8_a16_gemv_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    W8A16GemvCustomTilingData* tiling = context->GetTilingData<W8A16GemvCustomTilingData>();
    const gert::StorageShape* w_shape = context->GetInputShape(1);   // w [N, K]
    const gert::StorageShape* x_shape = context->GetInputShape(0);   // x [..., K]
    int64_t x_rank = x_shape->GetStorageShape().GetDimNum();
    int64_t w_rank = w_shape->GetStorageShape().GetDimNum();
    int64_t hidden = (x_rank > 0) ? x_shape->GetStorageShape().GetDim(x_rank - 1) : 0;
    int64_t outDim = (w_rank > 0) ? w_shape->GetStorageShape().GetDim(0) : 0;
    if (w_rank > 1) {
        int64_t wk = w_shape->GetStorageShape().GetDim(w_rank - 1);
        if (wk != hidden && wk > 0) {
            hidden = wk;
        }
    }
    int64_t total = 1;
    for (int64_t d = 0; d < x_rank; ++d) {
        total *= x_shape->GetStorageShape().GetDim(d);
    }
    tiling->hidden = static_cast<uint32_t>(hidden);
    tiling->outDim = static_cast<uint32_t>(outDim);
    tiling->rows = static_cast<uint32_t>((hidden > 0) ? (total / hidden) : 1);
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
    const gert::Shape* s_shape = context->GetInputShape(2);   // scale [N]
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    if (y_shape->GetDimNum() > 0 && s_shape->GetDimNum() > 0) {
        y_shape->SetDim(y_shape->GetDimNum() - 1, s_shape->GetDim(s_shape->GetDimNum() - 1));
    }
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class W8A16GemvCustom : public OpDef {
public:
    explicit W8A16GemvCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale")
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

OP_ADD(W8A16GemvCustom);
}
