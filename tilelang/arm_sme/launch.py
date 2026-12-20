"""Parallel independent SME invocations outside locally-streaming functions."""

from .target import is_sme


def parallel_call(target, index, args, signature, invocation):
    """The named int32 scalar is an extent at the host and a zero-based index on device."""
    if not is_sme(target) or not any(a["name"] == index and a["type"] == "int32_t" for a in args):
        raise ValueError("tl.sme_parallel requires an SME target and a named int32 task argument")
    return f"""
#include <atomic>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif
extern "C" int32_t call({signature}) {{
  if ({index} <= 0) return -1;
  std::atomic<int32_t> tl_status{{0}};
  auto tl_invoke = [&](int32_t {index}) {{
    int32_t tl_result = {invocation};
    if (tl_result) tl_status.store(tl_result, std::memory_order_relaxed);
  }};
#if defined(__APPLE__)
  if ({index} > 1) {{
    dispatch_apply_f({index}, DISPATCH_APPLY_AUTO, &tl_invoke, [](void *ctx, size_t i) {{
      (*static_cast<decltype(tl_invoke)*>(ctx))(static_cast<int32_t>(i));
    }});
  }} else
#endif
  {{
    for (int32_t i = 0; i < {index}; ++i) tl_invoke(i);
  }}
  return tl_status.load(std::memory_order_relaxed);
}}
"""
