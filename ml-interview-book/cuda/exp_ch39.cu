// Exponentials on the special function unit, on the FP32 units, and on both.
// nvcc -O3 -std=c++17 -arch=sm_86 -ccbin g++-11 exp_ch39.cu -o exp_ch39
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::printf("%s\n", cudaGetErrorString(e)); std::exit(1); } } while (0)

// [poly]
// 2^x for x <= 0: whole part into the exponent, cubic for the rest.
__device__ __forceinline__ float exp2_cubic(float x) {
  x = fmaxf(x, -126.0f);
  // Adding 1.5 * 2^23 with rounding towards minus infinity leaves floor(x)
  // in the lowest bits of the sum.
  float big = __fadd_rd(x, 12582912.0f);
  float f = x - (big - 12582912.0f);
  float p = fmaf(fmaf(fmaf(0.07705805f, f, 0.22764558f), f, 0.69512289f), f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(big) << 23));
}
__device__ __forceinline__ float exp2_unit(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// [end]

// SOFT of every 8 values use the cubic. Each value depends on its predecessor.
template <int SOFT>
__global__ void rate(float* out, int rounds) {
  float v[8];
  int id = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = -0.001f * float(id % 977) - 0.1f * i;
  for (int r = 0; r < rounds; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = -(i < SOFT ? exp2_cubic(v[i]) : exp2_unit(v[i]));
  }
  float s = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += v[i];
  out[id] = s;
}

__global__ void apply(const float* x, float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { a[i] = exp2_cubic(x[i]); b[i] = exp2_unit(x[i]); }
}

template <int SOFT>
void measure(float* out, int sms) {
  const int rounds = 20000, blocks = sms * 6, threads = 256;
  std::vector<float> t;
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  for (int i = 0; i < 18; ++i) {
    CHECK(cudaEventRecord(a));
    rate<SOFT><<<blocks, threads>>>(out, rounds);
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    float ms; CHECK(cudaEventElapsedTime(&ms, a, b));
    if (i >= 3) t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  double n = 8.0 * rounds * blocks * threads;
  std::printf("%d of 8 in software: %.3f ms (%.3f-%.3f), %.2f 10^12 per second\n",
              SOFT, t[7], t[0], t[14], n / t[7] / 1e9);
}

int main() {
  cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));
  const int n = 1 << 20;
  std::vector<float> x(n), a(n), b(n);
  std::mt19937 gen(39);
  std::uniform_real_distribution<float> u(-30.f, 0.f);
  for (auto& v : x) v = u(gen);
  float *dx, *da, *db;
  CHECK(cudaMalloc(&dx, n * 4)); CHECK(cudaMalloc(&da, n * 4)); CHECK(cudaMalloc(&db, n * 4));
  CHECK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
  apply<<<n / 256, 256>>>(dx, da, db, n);
  CHECK(cudaMemcpy(a.data(), da, n * 4, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(b.data(), db, n * 4, cudaMemcpyDeviceToHost));
  double ea = 0, eb = 0;
  for (int i = 0; i < n; ++i) {
    double want = std::exp2(double(x[i]));
    ea = std::max(ea, std::fabs(a[i] / want - 1)); eb = std::max(eb, std::fabs(b[i] / want - 1));
  }
  std::printf("largest relative error: cubic %.2e, special function unit %.2e\n", ea, eb);
  measure<0>(da, prop.multiProcessorCount); measure<1>(da, prop.multiProcessorCount);
  measure<2>(da, prop.multiProcessorCount); measure<3>(da, prop.multiProcessorCount);
  measure<4>(da, prop.multiProcessorCount); measure<5>(da, prop.multiProcessorCount);
  measure<6>(da, prop.multiProcessorCount); measure<8>(da, prop.multiProcessorCount);
}
