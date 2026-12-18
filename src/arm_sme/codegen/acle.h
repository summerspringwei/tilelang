/*! \brief ACLE expressions use C++ type inference for sizeless values. */
#ifndef TILELANG_ARM_SME_CODEGEN_ACLE_H_
#define TILELANG_ARM_SME_CODEGEN_ACLE_H_

#include "arm_sme/op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

template <typename Printer>
void PrintSMECall(const tirx::CallNode *op, int version, Printer print,
                  std::ostream &os) {
  ICHECK_GE(version, op->op.same_as(tl::sme2_acle()) ? 2 : 1)
      << "Arm SME intrinsic requires target "
      << (op->op.same_as(tl::sme2_acle()) ? "sme2" : "sme or sme2");
  ICHECK_GT(op->args.size(), 0);
  const auto *symbol = op->args[0].as<tirx::StringImmNode>();
  ICHECK(symbol);
  std::string name = symbol->value;
  ICHECK(name.rfind("sv", 0) == 0 &&
         name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
             std::string::npos)
      << "Invalid Arm ACLE intrinsic " << name;
  os << name << "(";
  for (size_t i = 1; i < op->args.size(); ++i) {
    if (i > 1)
      os << ", ";
    // The CPU ABI uses half.hpp for FP16 storage. ACLE expects __fp16.
    if (i == 2 &&
        (name.rfind("svld1_f16", 0) == 0 || name.rfind("svst1_f16", 0) == 0 ||
         name.rfind("svstnt1_f16", 0) == 0)) {
      os << "reinterpret_cast<float16_t *>(" << print(op->args[i]) << ")";
    } else if (name == "svprfw" && i == 3) {
      os << "static_cast<svprfop>(" << print(op->args[i]) << ")";
    } else {
      os << print(op->args[i]);
    }
  }
  os << ")";
}

} // namespace codegen
} // namespace tvm
#endif
