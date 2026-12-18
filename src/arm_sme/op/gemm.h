/*! \brief Instruction selection for dense SME outer products. */
#ifndef TILELANG_ARM_SME_OP_GEMM_H_
#define TILELANG_ARM_SME_OP_GEMM_H_

#include "arm_sme/op/builtin.h"
#include "op/gemm.h"

namespace tvm {
namespace tl {

inline bool CanUseSMEGemm(const GemmNode &op, const Target &target) {
  if (!SMEVersion(target) || op.a_->dtype != op.b_->dtype)
    return false;
  auto input = op.a_->dtype;
  auto output = op.c_->dtype;
  bool fp = (input == DataType::Float(32) || input == DataType::Float(16) ||
             input == DataType::BFloat(16)) &&
            output == DataType::Float(32);
  bool halfwords = SMEVersion(target) == 2 &&
                   (input == DataType::Int(16) || input == DataType::UInt(16));
  bool integer =
      (input == DataType::Int(8) || input == DataType::UInt(8) || halfwords) &&
      output == DataType::Int(32);
  if (!fp && !integer)
    return false;
  for (const auto &buffer : {op.a_, op.b_, op.c_}) {
    if (buffer->shape.size() != 2 ||
        (!buffer->strides.empty() && !tirx::is_one(buffer->strides.back())))
      return false;
  }
  // Bound the total stack allocation for packed panels to 128 KiB. Each
  // element of an outer product operand packs one, two or four K values.
  int pack = 32 / input.bits();
  int64_t packed_m = pack == 1 && op.transA_ ? 0 : op.m_;
  int64_t packed_n = pack == 1 && !op.transB_ ? 0 : op.n_;
  int64_t groups = (int64_t(op.k_) + pack - 1) / pack;
  return (packed_m + packed_n) * groups <= 32768;
}

} // namespace tl
} // namespace tvm
#endif
