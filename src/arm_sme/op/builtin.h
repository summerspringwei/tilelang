/*! \brief Arm ACLE operations and CPU target variant selection. */
#ifndef TILELANG_ARM_SME_OP_BUILTIN_H_
#define TILELANG_ARM_SME_OP_BUILTIN_H_

#include <tvm/ir/op.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>

namespace tvm {
namespace tl {

const Op &sme_acle();
const Op &sme2_acle();

inline bool IsSMECall(const tirx::CallNode *call) {
  return call &&
         (call->op.same_as(sme_acle()) || call->op.same_as(sme2_acle()));
}

inline int SMEVersion(const Target &target) {
  if (target->kind->name != "c")
    return 0;
  int version = 0;
  for (const auto &key : target->keys) {
    if (key == "sme2")
      return 2;
    if (key == "sme")
      version = 1;
  }
  return version;
}

} // namespace tl
} // namespace tvm
#endif
