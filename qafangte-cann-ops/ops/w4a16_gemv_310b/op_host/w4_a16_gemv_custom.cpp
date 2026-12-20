#include "../op_kernel/w4_a16_gemv_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    W4A16GemvCustomTilingData* tiling = context->GetTilingData<W4A16GemvCustomTilingData>();
    const gert::StorageShape* w_shape = context->GetInputShape(1);   // w [N, K/2]
    const gert::StorageShape* x_shape = context->GetInputShape(0);   // x [..., K]
    int64_t x_rank = x_shape->GetStorageShape().GetDimNum();
    int64_t w_rank = w_shape->GetStorageShape().GetDimNum();
    int64_t hidden = (x_rank > 0) ? x_shape->GetStorageShape().GetDim(x_rank - 1) : 0;
    int64_t outDim = (w_rank > 0) ? w_shape->GetStorageShape().GetDim(0) : 0;
    if (w_rank > 1) {
        int64_t wk = w_shape->GetStorageShape().GetDim(w_rank - 1);
        // w 的最后一维是 K/2（打包字节数），优先用它推 K（x 为动态 shape 时更可靠）
        if (wk > 0) {
            hidden = wk * 2;
        }
    }
    int64_t total = 1;
    for (int64_t d = 0; d < x_rank; ++d) {
        total *= x_shape->GetStorageShape().GetDim(d);
    }
    if (hidden < 1) {
        hidden = 128;
    }
    if (outDim < 1) {
        outDim = 16;
    }
    int64_t rows = (hidden > 0) ? (total / hidden) : 1;
    if (rows < 1) {
        rows = 1;
    }
    int64_t groups = hidden / 128;
    if (groups < 1) {
        groups = 1;
    }
    int64_t groupsPad = (groups + 15) / 16 * 16;
    // scale 形状 [N, gcp_actual]；v2 行宽 = GcPad+16（GcPad 随 group=128/64/32 变化）→ 按行宽识别 group
    const gert::StorageShape* s_shape = context->GetInputShape(2);
    int64_t s_rank = s_shape->GetStorageShape().GetDimNum();
    int64_t s_last = (s_rank > 0) ? s_shape->GetStorageShape().GetDim(s_rank - 1) : 0;
    int64_t format = 0;
    int64_t groupSize = 128;
    const int64_t cands[3] = {128, 64, 32};
    for (int ci = 0; ci < 3; ++ci) {
        int64_t gs = cands[ci];
        int64_t gc = hidden / gs;
        if (gc < 1) {
            continue;
        }
        int64_t gp = (gc + 15) / 16 * 16;
        if (s_last == gp + 16) {
            format = 1;
            groupSize = gs;
            groups = gc;
            groupsPad = s_last;
            break;
        }
    }
    if (format == 0) {
        if (s_last == groupsPad + 32) {
            format = 2;                  // debug dump
            groupsPad = s_last;
        } else if (s_last == groupsPad + 16) {
            format = 1;                  // v2 half-pair（group=128）
            groupsPad = s_last;
        } else if (s_last > 0) {
            groupsPad = s_last;
        }
    }

    tiling->hidden = static_cast<uint32_t>(hidden);
    tiling->outDim = static_cast<uint32_t>(outDim);
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->groups = static_cast<uint32_t>(groups);
    tiling->groupsPad = static_cast<uint32_t>(groupsPad);
    tiling->format = static_cast<uint32_t>(format);
    tiling->groupSize = static_cast<uint32_t>(groupSize);

    context->SetBlockDim(8);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    const gert::Shape* s_shape = context->GetInputShape(1);   // w [N, K/2]：用第 0 维作 N
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    if (y_shape->GetDimNum() > 0 && s_shape->GetDimNum() > 0) {
        y_shape->SetDim(y_shape->GetDimNum() - 1, s_shape->GetDim(0));
    }
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class W4A16GemvCustom : public OpDef {
public:
    explicit W4A16GemvCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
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
OP_ADD(W4A16GemvCustom);
}  // namespace ops
