#include "register/register.h"

namespace domi {
Status ParseParamW4A16GemvCustom(const ge::Operator& op_src, ge::Operator& op_dest) {
    return SUCCESS;
}

REGISTER_CUSTOM_OP("W4A16GemvCustom")
    .FrameworkType(ONNX)
    .OriginOpType("ai.onnx::17::W4A16GemvCustom")
    .ParseParamsByOperatorFn(ParseParamW4A16GemvCustom);
}  // namespace domi
