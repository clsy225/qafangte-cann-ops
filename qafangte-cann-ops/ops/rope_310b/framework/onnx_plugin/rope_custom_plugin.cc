#include "register/register.h"

namespace domi {
Status ParseParamRopeCustom(const ge::Operator& op_src, ge::Operator& op_dest) {
    return SUCCESS;
}

REGISTER_CUSTOM_OP("RopeCustom")
    .FrameworkType(ONNX)
    .OriginOpType("ai.onnx::17::RopeCustom")
    .ParseParamsByOperatorFn(ParseParamRopeCustom);
}  // namespace domi
