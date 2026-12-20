#include "register/register.h"

namespace domi {
Status ParseParamW8A16GemvCustom(const ge::Operator& op_src, ge::Operator& op_dest) {
    return SUCCESS;
}

REGISTER_CUSTOM_OP("W8A16GemvCustom")
    .FrameworkType(ONNX)
    .OriginOpType("ai.onnx::17::W8A16GemvCustom")
    .ParseParamsByOperatorFn(ParseParamW8A16GemvCustom);
}  // namespace domi
