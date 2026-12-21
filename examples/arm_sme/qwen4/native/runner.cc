// Synchronous host replay for TileLang SME kernels. Each call still owns its
// streaming state. No SME state is shared between libdispatch workers.
#include <chrono>
#include <cstdint>
#include <cstring>

using Word = uintptr_t;
struct Call {
  Word opcode, address, position_arg, length_arg;
  Word args[16];
};

static_assert(sizeof(Word) == 8 && sizeof(Call) == 20 * sizeof(Word));

static int invoke(Call &op, int32_t position) {
  auto *a = op.args;
  if (op.position_arg) a[op.position_arg - 1] = position;
  if (op.length_arg) a[op.length_arg - 1] = position + 1;
  switch (op.opcode) {
    case 0: {  // Append a KV row to a preallocated prefix.
      std::memcpy(reinterpret_cast<void *>(a[0] + a[2] * position),
                  reinterpret_cast<const void *>(a[1]), a[2]);
      return 0;
    }
    case 1: {  // Deinterleave the two halves of each Q/gate head.
      for (Word i = 0; i < a[3]; ++i) {
        std::memcpy(reinterpret_cast<void *>(a[1] + a[4] * i),
                    reinterpret_cast<const void *>(a[0] + a[4] * (2 * i)), a[4]);
        std::memcpy(reinterpret_cast<void *>(a[2] + a[4] * i),
                    reinterpret_cast<const void *>(a[0] + a[4] * (2 * i + 1)), a[4]);
      }
      return 0;
    }
    case 2: {  // Select the memory-mapped n-gram shard for each hash at run time.
      auto *ids = reinterpret_cast<int64_t *>(a[0]);
      auto *shards = reinterpret_cast<uint8_t **>(a[1]);
      auto *lut = reinterpret_cast<uint16_t *>(a[2]);
      auto *out = reinterpret_cast<uint16_t *>(a[3]);
      using Lookup = int32_t (*)(int64_t *, uint8_t *, uint16_t *, uint16_t *, int32_t, int32_t);
      auto lookup = reinterpret_cast<Lookup>(op.address);
      for (Word i = 0; i < a[4]; ++i) {
        if (ids[i] < 0 || Word(ids[i]) / a[5] >= a[6]) return -2;
        int32_t owner = ids[i] / a[5];
        int32_t rc = lookup(ids+i, shards[owner], lut, out+i*a[7], owner, 1);
        if (rc) return rc;
      }
      return 0;
    }
    // TYPED_CALLS
    default: return -3;
  }
}

extern "C" int32_t replay(Call *calls, int32_t count, int32_t position,
                          int32_t capacity, int64_t *input, int64_t token,
                          int32_t *selected, int64_t *elapsed) {
  if (position < 0 || position >= capacity) return -1;
  *input = token;
  using Clock = std::chrono::steady_clock;
  for (int32_t i = 0; i < count; ++i) {
    Clock::time_point start;
    if (elapsed) start = Clock::now();
    int32_t rc = invoke(calls[i], position);
    if (rc) return -2-i;
    if (elapsed) elapsed[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count();
  }
  return *selected;
}
