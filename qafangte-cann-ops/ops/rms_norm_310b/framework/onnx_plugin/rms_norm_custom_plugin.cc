#include "register/register.h"

namespace domi {
Status ParseParamRmsNormCustom(const ge::Operator& op_src, ge::Operator& op_dest) {
    return SUCCESS;
}

REGISTER_CUSTOM_OP("RmsNormCustom")
    .FrameworkType(ONNX)
    .OriginOpType("ai.onnx::17::RmsNormCustom")
    .ParseParamsByOperatorFn(ParseParamRmsNormCustom);
}  // namespace domi
