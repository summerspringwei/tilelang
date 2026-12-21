// Independent macOS CPU control for bandwidth.py. No SME instructions.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { elements = 768 * 1024 * 1024 / sizeof(float), groups = 16, samples = 51 };
static const float *input;
static float output[48][groups * 4];

static void reduce(void *context, size_t task) {
  const size_t count = *(const size_t *)context;
  const float *x = input + task * count;
  float32x4_t sum[groups] = {0};
  for (size_t i = 0; i < count; i += groups * 4) {
#pragma clang loop unroll(full)
    for (int j = 0; j < groups; ++j)
      sum[j] = vaddq_f32(sum[j], vld1q_f32(x + i + 4 * j));
  }
  for (int j = 0; j < groups; ++j)
    vst1q_f32(output[task] + 4 * j, sum[j]);
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

int main(void) {
  float *data = malloc(elements * sizeof(float));
  if (!data)
    return 1;
  for (size_t i = 0; i < elements; ++i)
    data[i] = 1.0f;
  input = data;
  const int tasks[] = {1, 2, 4, 8, 12, 16, 24, 32, 48};
  puts("tasks,sample,elapsed_ns");
  for (size_t k = 0; k < sizeof(tasks) / sizeof(tasks[0]); ++k) {
    size_t count = elements / tasks[k];
    uint64_t until = now() + 1000000000;
    while (now() < until)
      dispatch_apply_f(tasks[k], DISPATCH_APPLY_AUTO, &count, reduce);
    for (int r = 0; r < samples; ++r) {
      uint64_t start = now();
      dispatch_apply_f(tasks[k], DISPATCH_APPLY_AUTO, &count, reduce);
      uint64_t elapsed = now() - start;
      for (int t = 0; t < tasks[k]; ++t)
        for (int j = 0; j < groups * 4; ++j)
          if (output[t][j] != (float)(count / (groups * 4)))
            return 2;
      printf("%d,%d,%llu\n", tasks[k], r, (unsigned long long)elapsed);
    }
  }
  free(data);
  return 0;
}
