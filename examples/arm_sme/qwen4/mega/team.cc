// A team sleeps between tokens. Every participating thread owns private ZA/ZT0
// and enters the same streaming function once for the full instruction stream.
#include <arm_sme.h>
#include <tl_templates/cpu/common.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <memory>
#include <thread>
#include <vector>

#define INLINE static inline __attribute__((always_inline))
#define STREAM __arm_streaming __arm_inout("za", "zt0")
using Word = uintptr_t;
struct Call {
  Word opcode, address, pos, length;
  Word a[16];
};
static_assert(sizeof(Call) == 160);
struct Region {
  int kind, start, width;
};
// SCHEDULE

// STAGES

// Keep small copies in streaming mode. Calling libc for each Q/gate head
// would add hundreds of out-of-line calls per token.
INLINE void copy_row(Word dst, Word src, Word bytes) STREAM {
  auto *d = reinterpret_cast<uint8_t *>(dst);
  auto *s = reinterpret_cast<const uint8_t *>(src);
  const auto all = svptrue_c8();
  Word i = 0;
  for (; i + 4 * svcntb() <= bytes; i += 4 * svcntb())
    svst1_u8_x4(all, d + i, svld1_u8_x4(all, s + i));
  for (; i < bytes; i += svcntb()) {
    auto p = svwhilelt_b8(uint64_t(i), uint64_t(bytes));
    svst1_u8(p, d + i, svld1_u8(p, s + i));
  }
}
INLINE int32_t append(Word *a, int position) STREAM {
  copy_row(a[0] + a[2] * position, a[1], a[2]);
  return 0;
}
INLINE int32_t split(Word *a, int) STREAM {
  for (Word i = 0; i < a[3]; ++i) {
    for (Word side = 0; side < 2; ++side) {
      copy_row(a[1 + side] + a[4] * i, a[0] + a[4] * (2 * i + side), a[4]);
    }
  }
  return 0;
}
INLINE int32_t lookup(Word *a, int) STREAM {
  auto *ids = reinterpret_cast<int64_t *>(a[0]);
  auto **shards = reinterpret_cast<uint8_t **>(a[1]);
  auto *lut = reinterpret_cast<uint16_t *>(a[2]);
  auto *out = reinterpret_cast<uint16_t *>(a[3]);
  for (Word i = 0; i < a[4]; ++i) {
    if (ids[i] < 0 || Word(ids[i]) / a[5] >= a[6]) return -2;
    int32_t owner = ids[i] / a[5];
    // LOOKUP
  }
  return 0;
}

struct alignas(128) Signal {
  int value = 0;
  int rc = 0;
};
struct Sync {
  Signal ready, done[workers];
};
INLINE void publish(Signal &s, int v) STREAM {
  __atomic_store_n(&s.value, v, __ATOMIC_RELEASE);
}
INLINE int wait_for(Signal &s, int v) STREAM {
  int n;
  while ((n = __atomic_load_n(&s.value, __ATOMIC_ACQUIRE)) < v)
    asm volatile("yield");
  return n;
}
INLINE int64_t now() STREAM {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

__arm_locally_streaming __arm_new("za", "zt0")
static int32_t mega(Sync &sync, int lane, Call *calls, int position, int64_t *elapsed) {
  int epoch = 0;
  for (auto region : schedule) {
    ++epoch;
    if (lane >= region.width) continue;
    int i = region.start;
    int64_t start = 0;
    int rc;
    if (!lane) {
      if (elapsed) start = now();
      if (region.width > 1) publish(sync.ready, epoch);
    } else if (wait_for(sync.ready, epoch) == INT32_MAX) {
      return 0;
    }
    switch (region.kind) {
      // REGIONS
    }
  }
  return 0;
}

// A generation number prevents missed wakeups, including a token submitted
// before a newly created worker reaches wait(). No GCD queue is held at a barrier.
struct Team {
  std::mutex mutex;
  std::condition_variable work;
  std::vector<std::thread> threads;
  alignas(128) std::atomic<unsigned long> generation{0};
  bool stop = false;
  alignas(128) std::atomic<int> pending{0};
  Sync sync;
  Call *calls;
  int position;

  void worker(int lane) {
    unsigned long seen = 0;
    for (;;) {
      // Keep the worker warm for back-to-back decode steps. Sleep on longer
      // gaps (prefill, streaming to the user, idle requests).
      for (int spin = 0; spin < 50000; ++spin) {
        if (generation.load(std::memory_order_acquire) != seen) break;
        asm volatile("yield");
      }
      if (generation.load(std::memory_order_acquire) == seen) {
        std::unique_lock<std::mutex> lock(mutex);
        work.wait(lock, [&] { return stop || generation != seen; });
        if (stop) return;
      }
      seen = generation.load(std::memory_order_acquire);
      mega(sync, lane, calls, position, nullptr);
      pending.fetch_sub(1, std::memory_order_release);
    }
  }

  ~Team() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
    }
    work.notify_all();
    for (auto &t : threads) t.join();
  }
};

extern "C" Team *create_team() {
  try {
    auto t = std::make_unique<Team>();
    for (int i = 1; i < workers; ++i)
      t->threads.emplace_back(&Team::worker, t.get(), i);
    return t.release();
  } catch (...) {
    return nullptr;
  }
}
extern "C" void destroy_team(Team *t) { delete t; }

extern "C" int32_t decode(Team *t, Call *calls, int position, int capacity,
                          int64_t *input, int64_t token, int32_t *selected, int64_t *elapsed) {
  if (position < 0 || position >= capacity) return -1;
  *input = token;
  // PATCHES
  {
    std::lock_guard<std::mutex> lock(t->mutex);
    t->calls = calls;
    t->position = position;
    t->sync = {};
    t->pending = workers - 1;
    ++t->generation;
  }
  t->work.notify_all();
  int rc = mega(t->sync, 0, calls, position, elapsed);
  if (rc) __atomic_store_n(&t->sync.ready.value, INT32_MAX, __ATOMIC_RELEASE);
  while (t->pending.load(std::memory_order_acquire)) asm volatile("yield");
  return rc ? rc : *selected;
}
