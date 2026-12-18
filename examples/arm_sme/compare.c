// Benchmark-only bridge to an unmodified ZAStencil translation unit.
// The JIT kernel is passed as a function pointer and never links ZAStencil.
#define main original_main
#include ZAS_PROGRAM
#undef main

typedef int (*kernel_t)(float *, float *, float *);

void prepare(float *weights) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#ifndef STAR
  memcpy(kern, weights, sizeof(kern));
#if KR > 1
  prepare_pad_w(pw, kern);
#endif
#endif
}

static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

// Both sides run the same timing loop with no Python dispatch inside it.
double measure(kernel_t kernel, float *src, float *weights, float *dst, int n,
               int stride, double window) {
  int count = 0;
  const double start = seconds();
  double elapsed;
  do {
    if (kernel) {
      if (kernel(src, weights, dst) != 0)
        return -1;
    } else {
#ifdef STAR
      w_zastencil(src, weights, dst, n + 2 * RADIUS, n + 2 * RADIUS, stride);
#else
      w_zastencil(src, dst, n, stride);
#endif
    }
    ++count;
    elapsed = seconds() - start;
  } while (elapsed < window);
  return elapsed * 1e6 / count;
}
