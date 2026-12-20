#include "../op_kernel/rope_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    RopeCustomTilingData* tiling = context->GetTilingData<RopeCustomTilingData>();
    int64_t B = 1;
    int64_t H = 1;
    int64_t S = 1;
    int64_t D = 64;
    int64_t Sc = 1;

    const gert::StorageShape* q_shape = context->GetInputShape(0);
    if (q_shape != nullptr) {
        const gert::Shape& qd = q_shape->GetStorageShape();
        const int64_t rank = qd.GetDimNum();
        if (rank == 4) {
            B = qd.GetDim(0);
            H = qd.GetDim(1);
            S = qd.GetDim(2);
            D = qd.GetDim(3);
        } else if (rank == 3) {
            H = qd.GetDim(0);
            S = qd.GetDim(1);
            D = qd.GetDim(2);
        } else if (rank == 2) {
            S = qd.GetDim(0);
            D = qd.GetDim(1);
        }
    }
    const gert::StorageShape* c_shape = context->GetInputShape(1);
    if (c_shape != nullptr) {
        const gert::Shape& cd = c_shape->GetStorageShape();
        const int64_t rank = cd.GetDimNum();
        if (rank == 4) {
            Sc = cd.GetDim(2);
        } else if (rank == 3) {
            Sc = cd.GetDim(1);
        } else if (rank == 2) {
            Sc = cd.GetDim(0);
        }
    }

    // 兜底：动态 shape 阶段可能拿到 -1/0，按 Qwen2.5-0.5B 的 head_dim 64 与 Sc=1 处理。
    if (B < 1) {
        B = 1;
    }
    if (H < 1) {
        H = 1;
    }
    if (S < 1) {
        S = 1;
    }
    if (Sc < 1) {
        Sc = 1;
    }
    if (D < 2) {
        D = 64;
    }
    if ((D % 2) != 0) {
        D = D - 1;
    }

    tiling->batch = static_cast<uint32_t>(B);
    tiling->heads = static_cast<uint32_t>(H);
    tiling->seq = static_cast<uint32_t>(S);
    tiling->cosSeq = static_cast<uint32_t>(Sc);
    tiling->headDim = static_cast<uint32_t>(D);
    tiling->halfDim = static_cast<uint32_t>(D / 2);
    tiling->rows = static_cast<uint32_t>(B * H * S);

    context->SetBlockDim(8);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* q_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *q_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class RopeCustom : public OpDef {
public:
    explicit RopeCustom(const char* name) : OpDef(name)
    {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cos")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sin")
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
OP_ADD(RopeCustom);
}  // namespace ops
