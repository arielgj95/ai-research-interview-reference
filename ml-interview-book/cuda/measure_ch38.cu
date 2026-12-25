// Measurements for Chapter 38. Every kernel is compared with a CPU result.
// nvcc -O3 -std=c++17 -arch=sm_86 -ccbin g++-11 measure_ch38.cu -o measure
// Run: ./measure [repetitions [divide sizes by]]
// Exit code 0: all checks passed, 77: no GPU.
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda/pipeline>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(call)                                                          \
  do {                                                                       \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
      std::fprintf(stderr, "%s, line %d\n", cudaGetErrorString(err_),     \
                   __LINE__);                                                \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

typedef unsigned int uint;
static int failures = 0;
static int repetitions = 15;
// A second argument divides the sizes, for runs under a slow sanitizer.
static int smaller = 1;

// [vadd]
__global__ void vector_add(const float* x, const float* y, float* z, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    z[i] = x[i] + y[i];
}
// [end]

// [who]
__global__ void who_am_i(int* block, int* warp, int* lane, int* sm, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int here;
  // The number of the multiprocessor on which this thread runs.
  asm volatile("mov.u32 %0, %%smid;" : "=r"(here));
  if (i < n) {
    block[i] = blockIdx.x;
    warp[i] = threadIdx.x / 32;
    lane[i] = threadIdx.x % 32;
    sm[i] = here;
  }
}
// [end]

// [stride]
__global__ void sum_strided(const uint* x, uint* partial, size_t n, size_t stride) {
  uint sum = 0;
  size_t step = size_t(blockDim.x) * gridDim.x;
  size_t first = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = first; i < n; i += step)
    sum += x[i * stride];
  partial[first] = sum;
}
// [end]

// [flight]
__device__ uint words(uint v) { return v; }
__device__ uint words(uint4 v) { return v.x + v.y + v.z + v.w; }
__device__ uint top_bit(uint v) { return v >> 31; }
__device__ uint top_bit(uint4 v) { return v.x >> 31; }

// T is uint (4 bytes) or uint4 (16 bytes). K loads are requested together.
// All values are small, so top_bit is zero. The compiler does not know this.
// Therefore the next group of loads cannot start before the last one arrived.
template <class T, int K>
__global__ void sum_in_flight(const T* x, uint* partial, size_t n) {
  uint sum = 0;
  size_t step = size_t(blockDim.x) * gridDim.x;
  size_t first = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = first; i < n;) {
    T v[K];
    #pragma unroll
    for (int k = 0; k < K; ++k)
      v[k] = x[i + k * step];
    uint wait = 0;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      sum += words(v[k]);
      wait |= top_bit(v[k]);
    }
    i += K * step + wait;
  }
  partial[first] = sum;
}
// [end]

// [chase]
__global__ void chase_global(const uint* next, uint* out, int steps) {
  uint p = 0;
  for (int i = 0; i < steps; ++i)
    p = next[p];
  long long start = clock64();
  for (int i = 0; i < steps; ++i)
    p = next[p];
  long long stop = clock64();
  out[0] = uint(stop - start);
  out[1] = p;
}
// [end]
__global__ void chase_shared(uint* out, int steps) {
  __shared__ uint next[1024];
  for (int i = 0; i < 1024; ++i)
    next[i] = (i + 33) % 1024;
  uint p = 0;
  long long start = clock64();
  for (int i = 0; i < steps; ++i)
    p = next[p];
  long long stop = clock64();
  out[0] = uint(stop - start);
  out[1] = p;
}

// [bank]
// LAYOUT 0: rows of 32 words; 1: rows of 33 words; 2: rows of 32, column XOR row.
template <int LAYOUT>
__device__ int word_of(int row, int col) {
  if (LAYOUT == 1)
    return 33 * row + col;
  if (LAYOUT == 2)
    return 32 * row + (col ^ row);
  return 32 * row + col;
}
template <int LAYOUT>
__global__ void read_columns(uint* out, int rounds) {
  __shared__ uint tile[32 * 33];
  int lane = threadIdx.x % 32;
  for (int e = threadIdx.x; e < 1024; e += blockDim.x)
    tile[word_of<LAYOUT>(e / 32, e % 32)] = e;
  __syncthreads();
  uint sum = 0;
  int col = threadIdx.x / 32;
  for (int r = 0; r < rounds; ++r) {
    // The next column depends on the value, so no load can be left out.
    uint v = tile[word_of<LAYOUT>(lane, col)];
    sum += v;
    col = (v + 1) & 31;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
// [end]

// [chunk]
// 32 rows of 8 chunks with 16 bytes each. Lane l reads one chunk of row l, or,
// as a reference, chunk l of the tile, which is free of conflicts.
// WAY 0: same chunk column; 1: column XOR row; 2: neighbouring chunks.
template <int WAY>
__global__ void read_chunks(uint* out, int rounds) {
  __shared__ uint4 tile[256];
  for (int e = threadIdx.x; e < 256; e += blockDim.x)
    tile[e] = make_uint4(1, 2, 3, 4);
  __syncthreads();
  int lane = threadIdx.x % 32;
  int j = threadIdx.x / 32;
  uint sum = 0;
  for (int r = 0; r < rounds; ++r) {
    int place = 8 * lane + (WAY == 1 ? j ^ (lane & 7) : j);
    if (WAY == 2)
      place = 32 * j + lane;
    uint4 v = tile[place];
    sum += v.x + v.w;
    j = (j + v.x) & 7;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
// [end]

// [transpose]
template <int LAYOUT>
__global__ void transpose(const uint* in, uint* out, int rows, int cols) {
  __shared__ uint tile[32 * 33];
  int c = blockIdx.x * 32 + threadIdx.x;
  int r = blockIdx.y * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += blockDim.y)
    if (r + j < rows && c < cols)
      tile[word_of<LAYOUT>(threadIdx.y + j, threadIdx.x)] =
          in[size_t(r + j) * cols + c];
  __syncthreads();
  c = blockIdx.y * 32 + threadIdx.x;
  r = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += blockDim.y)
    if (r + j < cols && c < rows)
      out[size_t(r + j) * rows + c] =
          tile[word_of<LAYOUT>(threadIdx.x, threadIdx.y + j)];
}
// [end]

// [diverge]
template <int PATH>
__device__ __noinline__ uint work(uint v, int rounds) {
  for (int i = 0; i < rounds; ++i)
    v = v * (2 * PATH + 3) + PATH;
  return v;
}
__global__ void choose_path(uint* out, int paths, int rounds, bool mixed) {
  int lane = threadIdx.x % 32;
  int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int path = (mixed ? lane : warp) % paths;
  uint v = 1;
  switch (path) {
    case 0: v = work<0>(v, rounds); break;
    case 1: v = work<1>(v, rounds); break;
    case 2: v = work<2>(v, rounds); break;
    case 3: v = work<3>(v, rounds); break;
    case 4: v = work<4>(v, rounds); break;
    case 5: v = work<5>(v, rounds); break;
    case 6: v = work<6>(v, rounds); break;
    default: v = work<7>(v, rounds); break;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}
// [end]

// [hist]
__global__ void histogram_global(const unsigned char* data, uint* hist, size_t n) {
  size_t step = size_t(blockDim.x) * gridDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
    atomicAdd(&hist[data[i]], 1u);
}
__global__ void histogram_private(const unsigned char* data, uint* hist, size_t n) {
  __shared__ uint local[256];
  for (int b = threadIdx.x; b < 256; b += blockDim.x)
    local[b] = 0;
  __syncthreads();
  size_t step = size_t(blockDim.x) * gridDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
    atomicAdd(&local[data[i]], 1u);
  __syncthreads();
  for (int b = threadIdx.x; b < 256; b += blockDim.x)
    if (local[b] > 0)
      atomicAdd(&hist[b], local[b]);
}
// [end]

// [handover]
using Flag = cuda::atomic<int, cuda::thread_scope_device>;
// Block 0 writes 64 numbers and then raises a flag. Block 1 waits for the flag.
__global__ void hand_over(int* data, Flag* ready, int* result) {
  int t = threadIdx.x;
  if (blockIdx.x == 0) {
    data[t] = 100 + t;
    __syncthreads();
    if (t == 0)
      ready->store(1, cuda::memory_order_release);
  } else {
    if (t == 0)
      while (ready->load(cuda::memory_order_acquire) == 0) {}
    __syncthreads();
    result[t] = data[t];
  }
}
// [end]

// [compact]
// Keeps the positive numbers of one block's piece (at most 1024) in their order.
__global__ void compact_block(const int* in, int* out, int* count, int n) {
  __shared__ int position[1025];
  int t = threadIdx.x;
  int keep = (t < n && in[t] > 0) ? 1 : 0;
  position[t] = keep;
  __syncthreads();
  // Hillis-Steele: after the round with distance d, position[t] is the sum
  // of the flags t-2d+1 ... t.
  for (int d = 1; d < int(blockDim.x); d *= 2) {
    int left = (t >= d) ? position[t - d] : 0;
    __syncthreads();
    position[t] += left;
    __syncthreads();
  }
  // position[t] counts the kept elements up to and including t.
  if (keep)
    out[position[t] - 1] = in[t];
  if (t == int(blockDim.x) - 1)
    *count = position[t];
}
// [end]

// [stages]
constexpr int WIDE = 256;
// One block walks through its own chunks of 256 uint4 (4096 bytes each).
// STAGES buffers in shared memory: one is used while the others are filled.
template <int STAGES>
__global__ void process_chunks(const uint4* x, uint* out, int chunks, int rounds) {
  __shared__ uint4 stage[STAGES][WIDE];
  int t = threadIdx.x;
  const uint4* mine = x + size_t(blockIdx.x) * chunks * WIDE;
  auto pipe = cuda::make_pipeline();
  auto request = [&] (int c) {
    pipe.producer_acquire();
    cuda::memcpy_async(&stage[c % STAGES][t], &mine[size_t(c) * WIDE + t],
                       sizeof(uint4), pipe);
    pipe.producer_commit();
  };
  for (int c = 0; c < STAGES && c < chunks; ++c)
    request(c);
  uint v = 0;
  for (int c = 0; c < chunks; ++c) {
    // Wait for my own copy of chunk c, then for those of the other threads.
    pipe.consumer_wait();
    __syncthreads();
    for (int r = 0; r < rounds; ++r)
      v = 3 * v + stage[c % STAGES][(t + r) % WIDE].x;
    // Nobody may read this buffer any more when it is filled again.
    __syncthreads();
    pipe.consumer_release();
    if (c + STAGES < chunks)
      request(c + STAGES);
  }
  out[blockIdx.x * blockDim.x + t] = v;
}
// [end]

// Keeps one thread busy for a given number of ticks, to learn the clock rate.
__global__ void wait_ticks(long long ticks, uint* out) {
  long long start = clock64();
  while (clock64() - start < ticks) {}
  out[0] = 1;
}

__global__ void add_one(uint* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] += 1;
}

// ---------------------------------------------------------------- host side
template <class T> T* on_gpu(size_t n) {
  T* p;
  CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T> void to_gpu(T* d, const std::vector<T>& h) {
  CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> to_host(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
void expect(bool ok, const char* what) {
  if (!ok) {
    ++failures;
    std::printf("CHECK FAILED: %s\n", what);
  }
}
struct Times { double low, median, high; };
// Milliseconds on the device between two events around the launch.
template <class F> Times time_device(F launch) {
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  launch();
  launch();
  std::vector<double> t;
  for (int r = 0; r < repetitions; ++r) {
    CHECK(cudaEventRecord(a));
    launch();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  CHECK(cudaEventDestroy(a));
  CHECK(cudaEventDestroy(b));
  return {t.front(), t[t.size() / 2], t.back()};
}
uint total(const uint* d, size_t n) {
  std::vector<uint> h = to_host(d, n);
  return std::accumulate(h.begin(), h.end(), 0u);
}
double wall_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc > 1)
    repetitions = std::atoi(argv[1]);
  if (argc > 2)
    smaller = std::atoi(argv[2]);
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    return 77;
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  int sms = prop.multiProcessorCount;
  std::printf("%s, %d SMs, capability %d.%d, L2 %d KB, %d repetitions\n", prop.name,
              sms, prop.major, prop.minor, prop.l2CacheSize / 1024, repetitions);
  std::mt19937 rng(38);

  {  // 1. Who does what?
    int n = 200, grid = 4;
    std::vector<float> hx(n), hy(n);
    for (int i = 0; i < n; ++i) { hx[i] = i; hy[i] = 0.5f * i; }
    float *x = on_gpu<float>(n), *y = on_gpu<float>(n), *z = on_gpu<float>(n);
    to_gpu(x, hx);
    to_gpu(y, hy);
    vector_add<<<grid, 64>>>(x, y, z, n);
    auto hz = to_host(z, n);
    bool ok = true;
    for (int i = 0; i < n; ++i) ok &= hz[i] == hx[i] + hy[i];
    expect(ok, "vector_add");
    int* w = on_gpu<int>(4 * n);
    for (int run = 0; run < 3; ++run) {
      who_am_i<<<grid, 64>>>(w, w + n, w + 2 * n, w + 3 * n, n);
      auto h = to_host(w, 4 * n);
      std::printf("1. run %d:", run);
      for (int b = 0; b < grid; ++b)
        std::printf(" block %d on SM %d,", b, h[3 * n + 64 * b]);
      std::printf("\n");
      if (run == 0)
        for (int i : {0, 31, 32, 100, 199})
          std::printf("1. element %3d: block %d, warp %d, lane %2d\n", i, h[i],
                      h[n + i], h[2 * n + i]);
      for (int i = 0; i < n; ++i)
        ok &= h[i] == i / 64 && h[n + i] == (i % 64) / 32 && h[2 * n + i] == i % 32;
    }
    expect(ok, "who_am_i");
    cudaFree(x); cudaFree(y); cudaFree(z); cudaFree(w);
  }

  {  // 2. Stride: the same number of values, more and more bytes apart.
    size_t n = (size_t(1) << 23) / smaller;
    std::vector<uint> h(n * 32);
    for (auto& v : h) v = rng() & 1023;
    uint* x = on_gpu<uint>(h.size());
    to_gpu(x, h);
    int grid = sms * 6;
    uint* part = on_gpu<uint>(size_t(grid) * 256);
    for (size_t s : {1, 2, 3, 4, 6, 8, 16, 32}) {
      Times t = time_device([&] { sum_strided<<<grid, 256>>>(x, part, n, s); });
      uint ref = 0;
      for (size_t i = 0; i < n; ++i) ref += h[i * s];
      expect(total(part, size_t(grid) * 256) == ref, "sum_strided");
      std::printf("2. stride %2zu: %.3f ms [%.3f, %.3f], useful %.0f GB/s\n", s,
                  t.median, t.low, t.high, 4.0 * n / t.median / 1e6);
    }
    cudaFree(x); cudaFree(part);
  }

  {  // 3. Bytes in flight.
    size_t n = (size_t(1) << 26) / smaller;
    std::vector<uint> h(n + 4096 * 1024);
    for (auto& v : h) v = rng() & 1023;
    uint* x = on_gpu<uint>(h.size());
    to_gpu(x, h);
    uint ref = std::accumulate(h.begin(), h.begin() + n, 0u);
    uint* part = on_gpu<uint>(size_t(sms) * 2048);
    auto run = [&](const char* name, int blocks, int threads, int bytes, auto launch) {
      int grid = sms * blocks;
      Times t = time_device([&] { launch(grid, threads); });
      double flight = double(grid) * threads / 32 * bytes;
      expect(total(part, size_t(grid) * threads) == ref, name);
      std::printf("3. %-9s %2d warps/SM: %7.1f KB in flight, %.3f ms [%.3f, %.3f], "
                  "%.0f GB/s\n", name, blocks * threads / 32, flight / 1000, t.median,
                  t.low, t.high, 4.0 * n / t.median / 1e6);
    };
    // A grid-stride pass with K loads must not leave the array: the length is cut
    // into whole groups, so grid * threads * K divides the padded length.
    auto whole = [&](size_t items, size_t group) {
      return (items + group - 1) / group * group;
    };
    std::vector<uint> zero(h.size() - n, 0);
    CHECK(cudaMemcpy(x + n, zero.data(), zero.size() * 4, cudaMemcpyHostToDevice));
    int plan[][2] = {{1, 32}, {1, 64}, {1, 128}, {2, 128},
                     {3, 128}, {4, 128}, {6, 128}, {6, 256}};
    for (auto& p : plan)
      run("1 x 4 B", p[0], p[1], 128, [&](int g, int t) {
        sum_in_flight<uint, 1><<<g, t>>>(x, part, whole(n, size_t(g) * t)); });
    for (auto& p : plan)
      run("4 x 4 B", p[0], p[1], 512, [&](int g, int t) {
        sum_in_flight<uint, 4><<<g, t>>>(x, part, whole(n, size_t(g) * t * 4)); });
    for (auto& p : plan)
      run("1 x 16 B", p[0], p[1], 512, [&](int g, int t) {
        size_t items = whole(n / 4, size_t(g) * t);
        sum_in_flight<uint4, 1><<<g, t>>>((uint4*)x, part, items); });
    cudaFree(x); cudaFree(part);
  }

  {  // 4. Latency: one thread follows a chain of addresses.
    uint* out = on_gpu<uint>(2);
    int steps = 4096;
    chase_shared<<<1, 1>>>(out, steps);
    auto o = to_host(out, 2);
    expect(o[1] == uint(size_t(steps) * 33 % 1024), "chase_shared");
    std::printf("4. shared memory: %.0f ticks\n", double(o[0]) / steps);
    for (size_t kb : {16, 64, 1024, 3072, 65536, 524288}) {
      size_t lines = kb * 1024 / 128;
      std::vector<uint> order(lines), h(lines * 32, 0);
      std::iota(order.begin(), order.end(), 0u);
      std::shuffle(order.begin() + 1, order.end(), rng);
      for (size_t i = 0; i < lines; ++i)
        h[size_t(order[i]) * 32] = order[(i + 1) % lines] * 32;
      uint* next = on_gpu<uint>(h.size());
      to_gpu(next, h);
      int count = int(std::max<size_t>(1024, std::min<size_t>(lines, 65536)));
      std::vector<double> t;
      for (int r = 0; r < repetitions; ++r) {
        chase_global<<<1, 1>>>(next, out, count);
        o = to_host(out, 2);
        t.push_back(double(o[0]) / count);
      }
      uint p = 0;
      for (int i = 0; i < 2 * count; ++i) p = h[p];
      expect(o[1] == p, "chase_global");
      std::sort(t.begin(), t.end());
      std::printf("4. %6zu KB: %.0f ticks [%.0f, %.0f]\n", kb, t[t.size() / 2],
                  t.front(), t.back());
      cudaFree(next);
    }
    cudaFree(out);
  }

  {  // 5. Bank conflicts, alone and inside a transpose.
    int grid = sms * 4, rounds = 4096 / smaller;
    uint* out = on_gpu<uint>(size_t(grid) * 256);
    std::vector<uint> ref(256);
    for (int t = 0; t < 256; ++t) {
      uint sum = 0;
      int col = t / 32;
      for (int r = 0; r < rounds; ++r) {
        sum += 32 * (t % 32) + col;
        col = (col + 1) & 31;
      }
      ref[t] = sum;
    }
    auto show = [&](const char* name, Times t) {
      auto h = to_host(out, size_t(grid) * 256);
      bool ok = true;
      for (size_t i = 0; i < h.size(); ++i) ok &= h[i] == ref[i % 256];
      expect(ok, name);
      std::printf("5. columns, %-8s: %.3f ms [%.3f, %.3f]\n", name, t.median, t.low,
                  t.high);
    };
    show("plain", time_device([&] { read_columns<0><<<grid, 256>>>(out, rounds); }));
    show("padded", time_device([&] { read_columns<1><<<grid, 256>>>(out, rounds); }));
    show("swizzled", time_device([&] { read_columns<2><<<grid, 256>>>(out, rounds); }));
    auto chunks = [&](const char* name, Times t) {
      auto h = to_host(out, size_t(grid) * 256);
      bool ok = true;
      for (uint v : h) ok &= v == uint(5 * rounds);
      expect(ok, name);
      std::printf("5. chunks, %-14s: %.3f ms [%.3f, %.3f]\n", name, t.median, t.low,
                  t.high);
    };
    chunks("same column",
           time_device([&] { read_chunks<0><<<grid, 256>>>(out, rounds); }));
    chunks("column XOR row",
           time_device([&] { read_chunks<1><<<grid, 256>>>(out, rounds); }));
    chunks("neighbours",
           time_device([&] { read_chunks<2><<<grid, 256>>>(out, rounds); }));
    cudaFree(out);
    int rows = 8192 / smaller, cols = 4096 / smaller + 40;
    std::vector<uint> h(size_t(rows) * cols);
    for (auto& v : h) v = rng();
    uint *a = on_gpu<uint>(h.size()), *b = on_gpu<uint>(h.size());
    to_gpu(a, h);
    dim3 g((cols + 31) / 32, (rows + 31) / 32), t8(32, 8);
    auto check_t = [&](const char* name, Times t) {
      auto r = to_host(b, h.size());
      bool ok = true;
      for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
          ok &= r[size_t(j) * rows + i] == h[size_t(i) * cols + j];
      expect(ok, name);
      std::printf("5. transpose, %-8s: %.3f ms [%.3f, %.3f], %.0f GB/s\n", name,
                  t.median, t.low, t.high, 8.0 * h.size() / t.median / 1e6);
      CHECK(cudaMemset(b, 0, h.size() * 4));
    };
    check_t("plain", time_device([&] { transpose<0><<<g, t8>>>(a, b, rows, cols); }));
    check_t("padded", time_device([&] { transpose<1><<<g, t8>>>(a, b, rows, cols); }));
    check_t("swizzled",
            time_device([&] { transpose<2><<<g, t8>>>(a, b, rows, cols); }));
    cudaFree(a); cudaFree(b);
  }

  {  // 6. Divergence.
    int grid = sms * 6, rounds = 20000 / smaller;
    uint* out = on_gpu<uint>(size_t(grid) * 256);
    for (bool mixed : {true, false})
      for (int k : {1, 2, 4, 8}) {
        Times t = time_device(
            [&] { choose_path<<<grid, 256>>>(out, k, rounds, mixed); });
        std::vector<uint> ref(k);
        for (int p = 0; p < k; ++p) {
          uint v = 1;
          for (int i = 0; i < rounds; ++i) v = v * (2 * p + 3) + p;
          ref[p] = v;
        }
        auto h = to_host(out, size_t(grid) * 256);
        bool ok = true;
        for (size_t i = 0; i < h.size(); ++i)
          ok &= h[i] == ref[(mixed ? i % 32 : i / 32) % k];
        expect(ok, "choose_path");
        std::printf("6. %d paths, %s: %.3f ms [%.3f, %.3f]\n", k,
                    mixed ? "mixed in a warp" : "one per warp   ", t.median, t.low,
                    t.high);
      }
    cudaFree(out);
  }

  {  // 7. Histogram: contention.
    size_t n = (size_t(1) << 24) / smaller;
    unsigned char* d = on_gpu<unsigned char>(n);
    uint* hist = on_gpu<uint>(256);
    int grid = sms * 6;
    for (int kind = 0; kind < 2; ++kind) {
      std::vector<unsigned char> h(n, 7);
      if (kind == 0) for (auto& v : h) v = rng() & 255;
      to_gpu(d, h);
      std::vector<uint> ref(256, 0);
      for (auto v : h) ++ref[v];
      for (int method = 0; method < 2; ++method) {
        Times t = time_device([&] {
          if (method == 0) histogram_global<<<grid, 256>>>(d, hist, n);
          else histogram_private<<<grid, 256>>>(d, hist, n);
        });
        CHECK(cudaMemset(hist, 0, 1024));
        if (method == 0) histogram_global<<<grid, 256>>>(d, hist, n);
        else histogram_private<<<grid, 256>>>(d, hist, n);
        expect(to_host(hist, 256) == ref, "histogram");
        std::printf("7. %s, %s: %.3f ms [%.3f, %.3f]\n",
                    kind ? "all in one bin" : "random bytes  ",
                    method ? "private counters" : "global counters ", t.median, t.low,
                    t.high);
      }
    }
    cudaFree(d); cudaFree(hist);
  }

  {  // 8. Compaction.
    std::vector<int> h{3, -1, 0, 5, 8, -2, 7, 1};
    for (int n : {8, 100, 1000}) {
      while (int(h.size()) < n) h.push_back(int(rng() % 9) - 4);
      std::vector<int> ref;
      for (int i = 0; i < n; ++i) if (h[i] > 0) ref.push_back(h[i]);
      int *in = on_gpu<int>(n), *out = on_gpu<int>(n), *count = on_gpu<int>(1);
      to_gpu(in, std::vector<int>(h.begin(), h.begin() + n));
      compact_block<<<1, 1024>>>(in, out, count, n);
      int c = to_host(count, 1)[0];
      expect(c == int(ref.size()) && to_host(out, c) == ref, "compact_block");
      std::printf("8. compaction: %d of %d elements kept\n", c, n);
      cudaFree(in); cudaFree(out); cudaFree(count);
    }
  }

  {  // 8b. A message from one block to another.
    int *data = on_gpu<int>(64), *result = on_gpu<int>(64);
    Flag* ready = on_gpu<Flag>(1);
    int wrong = 0;
    for (int r = 0; r < 200; ++r) {
      CHECK(cudaMemset(data, 0, 256));
      CHECK(cudaMemset(ready, 0, 4));
      hand_over<<<2, 64>>>(data, ready, result);
      auto h = to_host(result, 64);
      for (int t = 0; t < 64; ++t) wrong += h[t] != 100 + t;
    }
    expect(wrong == 0, "hand_over");
    std::printf("8. message between blocks: %d wrong numbers in 200 runs\n", wrong);
    cudaFree(data); cudaFree(result); cudaFree(ready);
  }

  {  // 9. Transfers and launches (wall clock).
    size_t bytes = size_t(256) << 20;
    void *pinned, *dev = on_gpu<char>(bytes);
    CHECK(cudaMallocHost(&pinned, bytes));
    std::vector<char> pageable(bytes, 1);
    std::fill_n((char*)pinned, bytes, 1);
    for (int kind = 0; kind < 2; ++kind) {
      std::vector<double> t;
      for (int r = 0; r < repetitions + 1; ++r) {
        CHECK(cudaDeviceSynchronize());
        double t0 = wall_ms();
        CHECK(cudaMemcpy(dev, kind ? pinned : pageable.data(), bytes,
                         cudaMemcpyHostToDevice));
        CHECK(cudaDeviceSynchronize());
        if (r) t.push_back(bytes / (wall_ms() - t0) / 1e6);
      }
      std::sort(t.begin(), t.end());
      std::printf("9. host to device, %s: %.1f GB/s [%.1f, %.1f]\n",
                  kind ? "pinned  " : "pageable",
                  t[t.size() / 2], t.front(), t.back());
    }
    CHECK(cudaFreeHost(pinned));
    cudaFree(dev);
    int n = 1024, kernels = 200;
    uint* x = on_gpu<uint>(n);
    CHECK(cudaMemset(x, 0, 4 * n));
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < kernels; ++k) add_one<<<4, 256, 0, stream>>>(x, n);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int kind = 0; kind < 2; ++kind) {
      std::vector<double> host, all;
      for (int r = 0; r < repetitions + 1; ++r) {
        CHECK(cudaStreamSynchronize(stream));
        double t0 = wall_ms();
        if (kind) CHECK(cudaGraphLaunch(exec, stream));
        else for (int k = 0; k < kernels; ++k) add_one<<<4, 256, 0, stream>>>(x, n);
        double t1 = wall_ms();
        CHECK(cudaStreamSynchronize(stream));
        double t2 = wall_ms();
        if (r) {
          host.push_back((t1 - t0) * 1000 / kernels);
          all.push_back((t2 - t0) * 1000 / kernels);
        }
      }
      std::sort(host.begin(), host.end());
      std::sort(all.begin(), all.end());
      std::printf("9. %d small kernels, %s: host busy %.2f us, complete %.2f us "
                  "[%.2f, %.2f] per kernel\n",
                  kernels, kind ? "graph     " : "one by one", host[host.size() / 2],
                  all[all.size() / 2], all.front(), all.back());
    }
    expect(to_host(x, 1)[0] == uint(2 * (repetitions + 1) * kernels), "add_one");
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaStreamDestroy(stream));
    cudaFree(x);
  }
  {  // 10. Asynchronous copies with one to four buffers.
    int chunks = smaller > 1 ? 12 : 256;
    std::vector<uint> h(size_t(sms) * chunks * WIDE * 4);
    for (auto& v : h) v = rng();
    uint* x = on_gpu<uint>(h.size());
    to_gpu(x, h);
    uint* out = on_gpu<uint>(sms * WIDE);
    for (int rounds : {8, 32, 128}) {
      std::vector<uint> ref(sms * WIDE, 0);
      for (int b = 0; b < sms; ++b)
        for (int t = 0; t < WIDE; ++t)
          for (int c = 0; c < chunks; ++c)
            for (int r = 0; r < rounds; ++r)
              ref[b * WIDE + t] = 3 * ref[b * WIDE + t] +
                  h[((size_t(b) * chunks + c) * WIDE + (t + r) % WIDE) * 4];
      auto show = [&](int stages, Times t) {
        expect(to_host(out, ref.size()) == ref, "process_chunks");
        CHECK(cudaMemset(out, 0, ref.size() * 4));
        std::printf("10. %3d rounds, %d buffers: %.3f ms [%.3f, %.3f], %.0f ns "
                    "per chunk\n",
                    rounds, stages, t.median, t.low, t.high, t.median * 1e6 / chunks);
      };
      const uint4* q = (const uint4*)x;
      show(1, time_device(
          [&] { process_chunks<1><<<sms, WIDE>>>(q, out, chunks, rounds); }));
      show(2, time_device(
          [&] { process_chunks<2><<<sms, WIDE>>>(q, out, chunks, rounds); }));
      show(3, time_device(
          [&] { process_chunks<3><<<sms, WIDE>>>(q, out, chunks, rounds); }));
      show(4, time_device(
          [&] { process_chunks<4><<<sms, WIDE>>>(q, out, chunks, rounds); }));
      show(6, time_device(
          [&] { process_chunks<6><<<sms, WIDE>>>(q, out, chunks, rounds); }));
      show(8, time_device(
          [&] { process_chunks<8><<<sms, WIDE>>>(q, out, chunks, rounds); }));
    }
    long long ticks = 20000000;
    Times t = time_device([&] { wait_ticks<<<1, 1>>>(ticks, out); });
    std::printf("10. clock of the multiprocessors: %.0f MHz\n",
                ticks / t.median / 1000);
    cudaFree(x); cudaFree(out);
  }

  std::printf("%d failed checks\n", failures);
  return failures != 0;
}
