// Reference CUDA kernels for Chapters 38 and 39.
//
// Build (CUDA 11.8+, any GPU with compute capability >= 7.0 for the WMMA kernel):
//   nvcc -O3 -std=c++17 -arch=sm_86 -lineinfo -ccbin g++-11 kernels.cu -o kernels
// Run:  ./kernels            (exit code 0: all checks passed; 1: a check failed; 77: no GPU)
//
// Each kernel is a teaching implementation with an explicit contract, checked against a
// double-precision CPU reference. They are not replacements for cuBLAS, CUB, or FlashAttention.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1);} } while (0)

static int g_failures = 0;
static void check(const char* name, double err, double tol) {
  bool ok = err <= tol; if (!ok) ++g_failures;
  std::printf("  %-34s max error %.3e (tol %.1e) %s\n", name, err, tol, ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------------------------
// 1. SAXPY with a grid-stride loop. Contract: x, y device arrays of n floats, disjoint.
// ---------------------------------------------------------------------------------------------
__global__ void saxpy(const float* __restrict__ x, float* __restrict__ y, float a, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    y[i] = a * x[i] + y[i];
}

// ---------------------------------------------------------------------------------------------
// 2. Reductions. Output: per-block partial sums (then a second pass), or one float via atomics.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;  // lane 0 holds the warp's sum
}

// Shared-memory tree reduction (blockDim must be a power of two).
__global__ void reduce_shared(const float* __restrict__ x, float* __restrict__ partial, size_t n) {
  extern __shared__ float s[];
  float v = 0.f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) v += x[i];
  s[threadIdx.x] = v;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();                       // every thread reaches every barrier
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// Warp-shuffle reduction: one shared slot per warp instead of per thread.
__global__ void reduce_warp(const float* __restrict__ x, float* __restrict__ partial, size_t n) {
  __shared__ float warp_sums[32];
  float v = 0.f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) v += x[i];
  v = warp_reduce_sum(v);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) / 32;
  v = (threadIdx.x < nwarps) ? warp_sums[threadIdx.x] : 0.f;
  if (warp == 0) v = warp_reduce_sum(v);
  if (threadIdx.x == 0) partial[blockIdx.x] = v;
}

// ---------------------------------------------------------------------------------------------
// 3. Block-level exclusive scan (Blelloch), 2*blockDim elements per block, n <= 2*blockDim.
// ---------------------------------------------------------------------------------------------
__global__ void scan_block_exclusive(const float* __restrict__ in, float* __restrict__ out, int n) {
  extern __shared__ float t[];
  int tid = threadIdx.x, m = 2 * blockDim.x;
  t[2 * tid]     = (2 * tid < n) ? in[2 * tid] : 0.f;
  t[2 * tid + 1] = (2 * tid + 1 < n) ? in[2 * tid + 1] : 0.f;
  int offset = 1;
  for (int d = m >> 1; d > 0; d >>= 1) {          // up-sweep (reduce)
    __syncthreads();
    if (tid < d) { int ai = offset * (2 * tid + 1) - 1, bi = offset * (2 * tid + 2) - 1; t[bi] += t[ai]; }
    offset <<= 1;
  }
  if (tid == 0) t[m - 1] = 0.f;
  for (int d = 1; d < m; d <<= 1) {               // down-sweep
    offset >>= 1; __syncthreads();
    if (tid < d) { int ai = offset * (2 * tid + 1) - 1, bi = offset * (2 * tid + 2) - 1;
      float tmp = t[ai]; t[ai] = t[bi]; t[bi] += tmp; }
  }
  __syncthreads();
  if (2 * tid < n) out[2 * tid] = t[2 * tid];
  if (2 * tid + 1 < n) out[2 * tid + 1] = t[2 * tid + 1];
}

// ---------------------------------------------------------------------------------------------
// 4. Matrix transpose: naive (uncoalesced writes) and tiled with padding (no bank conflicts).
//    in: rows x cols row-major; out: cols x rows row-major.
// ---------------------------------------------------------------------------------------------
constexpr int TT = 32, TROWS = 8;
__global__ void transpose_naive(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
  int c = blockIdx.x * TT + threadIdx.x, r = blockIdx.y * TT + threadIdx.y;
  for (int j = 0; j < TT; j += TROWS)
    if (r + j < rows && c < cols) out[size_t(c) * rows + r + j] = in[size_t(r + j) * cols + c];
}
__global__ void transpose_tiled(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
  __shared__ float tile[TT][TT + 1];               // +1 column of padding
  int c = blockIdx.x * TT + threadIdx.x, r = blockIdx.y * TT + threadIdx.y;
  for (int j = 0; j < TT; j += TROWS)
    if (r + j < rows && c < cols) tile[threadIdx.y + j][threadIdx.x] = in[size_t(r + j) * cols + c];
  __syncthreads();
  c = blockIdx.y * TT + threadIdx.x; r = blockIdx.x * TT + threadIdx.y;   // swapped block indices
  for (int j = 0; j < TT; j += TROWS)
    if (r + j < cols && c < rows) out[size_t(r + j) * rows + c] = tile[threadIdx.x][threadIdx.y + j];
}

// ---------------------------------------------------------------------------------------------
// 5. SGEMM C = A B, A: M x K, B: K x N, C: M x N, row-major fp32.
// ---------------------------------------------------------------------------------------------
__global__ void sgemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
  int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < M && c < N) { float acc = 0.f; for (int k = 0; k < K; ++k) acc += A[size_t(r) * K + k] * B[size_t(k) * N + c];
    C[size_t(r) * N + c] = acc; }
}
constexpr int ST = 32;
__global__ void sgemm_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[ST][ST], Bs[ST][ST];
  int r = blockIdx.y * ST + threadIdx.y, c = blockIdx.x * ST + threadIdx.x; float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += ST) {
    As[threadIdx.y][threadIdx.x] = (r < M && k0 + threadIdx.x < K) ? A[size_t(r) * K + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && c < N) ? B[size_t(k0 + threadIdx.y) * N + c] : 0.f;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ST; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();                                  // do not overwrite tiles still being read
  }
  if (r < M && c < N) C[size_t(r) * N + c] = acc;
}
// Register-blocked SGEMM: 64x64 block tile, 16x16 threads, each thread computes a 4x4 micro-tile.
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
__global__ void sgemm_regblock(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[BK][BM];                      // stored transposed: As[k][m]
  __shared__ float Bs[BK][BN];
  int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[TM][TN] = {0.f}, a_reg[TM], b_reg[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += 256) {      // cooperative tile loads
      int m = i / BK, k = i % BK; int gr = row0 + m, gk = k0 + k;
      As[k][m] = (gr < M && gk < K) ? A[size_t(gr) * K + gk] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += 256) {
      int k = i / BN, n = i % BN; int gk = k0 + k, gc = col0 + n;
      Bs[k][n] = (gk < K && gc < N) ? B[size_t(gk) * N + gc] : 0.f;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int i = 0; i < TM; ++i) a_reg[i] = As[k][ty * TM + i];
      #pragma unroll
      for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][tx * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a_reg[i] * b_reg[j];   // TM*TN FMAs per TM+TN loads
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) {
    int gr = row0 + ty * TM + i, gc = col0 + tx * TN + j;
    if (gr < M && gc < N) C[size_t(gr) * N + gc] = acc[i][j];
  }
}

// ---------------------------------------------------------------------------------------------
// 6. Tensor-core GEMM with WMMA: fp16 inputs, fp32 accumulation. M, N, K multiples of 16.
//    One warp computes one 16x16 output tile. A row-major M x K, B row-major K x N.
// ---------------------------------------------------------------------------------------------
__global__ void hgemm_wmma(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
  using namespace nvcuda;
  int warp_m = (blockIdx.y * blockDim.y + threadIdx.y);
  int warp_n = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (warp_m * 16 >= M || warp_n * 16 >= N) return;   // whole warp exits together
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + size_t(warp_m) * 16 * K + k, K);
    wmma::load_matrix_sync(b, B + size_t(k) * N + warp_n * 16, N);
    wmma::mma_sync(c, a, b, c);
  }
  wmma::store_matrix_sync(C + size_t(warp_m) * 16 * N + warp_n * 16, c, N, wmma::mem_row_major);
}

// ---------------------------------------------------------------------------------------------
// 7. Row softmax, one warp per row, online (single pass for max and sum), then a write pass.
// ---------------------------------------------------------------------------------------------
__global__ void softmax_warp(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;                           // whole warp exits together
  const float* xr = x + size_t(row) * cols;
  float m = -INFINITY, s = 0.f;
  for (int j = lane; j < cols; j += 32) {           // per-lane online max and rescaled sum
    float v = xr[j], m_new = fmaxf(m, v);
    s = s * __expf(m - m_new) + __expf(v - m_new); m = m_new;
  }
  for (int off = 16; off > 0; off >>= 1) {          // merge (m, s) pairs across lanes
    float m2 = __shfl_xor_sync(0xffffffffu, m, off), s2 = __shfl_xor_sync(0xffffffffu, s, off);
    float mm = fmaxf(m, m2);
    s = (m == -INFINITY ? 0.f : s * __expf(m - mm)) + (m2 == -INFINITY ? 0.f : s2 * __expf(m2 - mm)); m = mm;
  }
  float inv = 1.f / s;
  for (int j = lane; j < cols; j += 32) y[size_t(row) * cols + j] = __expf(xr[j] - m) * inv;
}

// ---------------------------------------------------------------------------------------------
// 8. LayerNorm forward, one warp per row, Welford statistics merged across lanes (Chan et al.).
// ---------------------------------------------------------------------------------------------
__global__ void layernorm_warp(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                               float* __restrict__ y, float* __restrict__ mean_out, float* __restrict__ rstd_out,
                               int rows, int cols, float eps) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + size_t(row) * cols;
  float n = 0.f, mu = 0.f, m2 = 0.f;
  for (int j = lane; j < cols; j += 32) { float v = xr[j]; n += 1.f; float d = v - mu; mu += d / n; m2 += d * (v - mu); }
  for (int off = 16; off > 0; off >>= 1) {
    float nb = __shfl_xor_sync(0xffffffffu, n, off), mub = __shfl_xor_sync(0xffffffffu, mu, off), m2b = __shfl_xor_sync(0xffffffffu, m2, off);
    float nt = n + nb; if (nt > 0.f) { float d = mub - mu; mu += d * nb / nt; m2 += m2b + d * d * n * nb / nt; n = nt; }
  }
  float rstd = rsqrtf(m2 / cols + eps);
  for (int j = lane; j < cols; j += 32) y[size_t(row) * cols + j] = (xr[j] - mu) * rstd * gamma[j] + beta[j];
  if (lane == 0) { mean_out[row] = mu; rstd_out[row] = rstd; }
}

// ---------------------------------------------------------------------------------------------
// 9. Fused bias + GELU (tanh approximation), vectorized with float4 when cols % 4 == 0.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float gelu_tanh(float v) {
  const float k = 0.7978845608028654f;              // sqrt(2/pi)
  return 0.5f * v * (1.f + tanhf(k * (v + 0.044715f * v * v * v)));
}
__global__ void bias_gelu_vec4(const float4* __restrict__ x, const float4* __restrict__ bias, float4* __restrict__ y,
                               size_t n4, int cols4) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(blockDim.x) * gridDim.x) {
    float4 v = x[i], b = bias[i % cols4];
    y[i] = make_float4(gelu_tanh(v.x + b.x), gelu_tanh(v.y + b.y), gelu_tanh(v.z + b.z), gelu_tanh(v.w + b.w));
  }
}

// ---------------------------------------------------------------------------------------------
// 10. Shared-memory histogram with privatization (shared atomics, then one global atomic per bin).
// ---------------------------------------------------------------------------------------------
constexpr int NBINS = 256;
__global__ void histogram_shared(const unsigned char* __restrict__ data, unsigned* __restrict__ hist, size_t n) {
  __shared__ unsigned local[NBINS];
  for (int b = threadIdx.x; b < NBINS; b += blockDim.x) local[b] = 0;
  __syncthreads();
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    atomicAdd(&local[data[i]], 1u);
  __syncthreads();
  for (int b = threadIdx.x; b < NBINS; b += blockDim.x) if (local[b]) atomicAdd(&hist[b], local[b]);
}

// ---------------------------------------------------------------------------------------------
// 11. Flash-attention-style forward (fp32, single head, causal optional, head dim D <= 64).
//     One block handles BQ query rows; K/V tiles of BKV rows are streamed through shared memory;
//     each thread owns one query row and keeps (m, l, acc[D]) in registers (online softmax).
// ---------------------------------------------------------------------------------------------
constexpr int FA_BQ = 64, FA_BKV = 64, FA_D = 64;
__global__ void flash_attn_fwd(const float* __restrict__ Q, const float* __restrict__ Kt, const float* __restrict__ V,
                               float* __restrict__ O, float* __restrict__ LSE, int S, int D, bool causal) {
  __shared__ float Ks[FA_BKV][FA_D], Vs[FA_BKV][FA_D];
  int q = blockIdx.x * FA_BQ + threadIdx.x;
  float qreg[FA_D], acc[FA_D];
  float scale = rsqrtf(float(D)), m = -INFINITY, l = 0.f;
  for (int d = 0; d < D; ++d) { qreg[d] = (q < S) ? Q[size_t(q) * D + d] * scale : 0.f; acc[d] = 0.f; }
  int kv_end = causal ? min(S, (blockIdx.x + 1) * FA_BQ) : S;
  for (int k0 = 0; k0 < kv_end; k0 += FA_BKV) {
    for (int i = threadIdx.x; i < FA_BKV * D; i += blockDim.x) {      // load K and V tiles
      int r = i / D, d = i % D; bool ok = k0 + r < S;
      Ks[r][d] = ok ? Kt[size_t(k0 + r) * D + d] : 0.f; Vs[r][d] = ok ? V[size_t(k0 + r) * D + d] : 0.f;
    }
    __syncthreads();
    if (q < S) {
      for (int j = 0; j < FA_BKV && k0 + j < S; ++j) {
        if (causal && k0 + j > q) break;
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += qreg[d] * Ks[j][d];
        float m_new = fmaxf(m, s), corr = __expf(m - m_new), p = __expf(s - m_new);
        l = l * corr + p;
        for (int d = 0; d < D; ++d) acc[d] = acc[d] * corr + p * Vs[j][d];
        m = m_new;
      }
    }
    __syncthreads();
  }
  if (q < S) { for (int d = 0; d < D; ++d) O[size_t(q) * D + d] = acc[d] / l; LSE[q] = m + logf(l); }
}

// =============================================================================================
// Host-side tests
// =============================================================================================
template <class T> static T* dalloc(size_t n) { T* p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); return p; }
static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return ms; }

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("No CUDA device: skipping (exit 77)\n"); return 77; }
  cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s, CC %d.%d, %d SMs, %.1f GB, warpSize %d, smem/block %zu KB, regs/SM %d\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1e9,
              prop.warpSize, prop.sharedMemPerBlock / 1024, prop.regsPerMultiprocessor);
  std::mt19937 rng(0); std::normal_distribution<float> nd(0.f, 1.f);
  cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

  // --- SAXPY and bandwidth ------------------------------------------------------------------
  {
    size_t n = size_t(1) << 26; std::vector<float> hx(n), hy(n); for (size_t i = 0; i < n; ++i) { hx[i] = nd(rng); hy[i] = nd(rng); }
    float *x = dalloc<float>(n), *y = dalloc<float>(n);
    CUDA_CHECK(cudaMemcpy(x, hx.data(), n * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(y, hy.data(), n * 4, cudaMemcpyHostToDevice));
    int grid = prop.multiProcessorCount * 8;
    saxpy<<<grid, 256>>>(x, y, 2.f, n); CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e0)); saxpy<<<grid, 256>>>(x, y, 2.f, n); CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    std::vector<float> out(n); CUDA_CHECK(cudaMemcpy(out.data(), y, n * 4, cudaMemcpyDeviceToHost));
    double err = 0; for (size_t i = 0; i < n; i += 997) err = std::max(err, std::fabs(out[i] - (hy[i] + 4.0 * hx[i])));
    std::printf("SAXPY (n = 2^26): %.2f ms, effective bandwidth %.0f GB/s (3 x 4 bytes per element)\n",
                time_ms(e0, e1), 12.0 * n / (time_ms(e0, e1) * 1e6));
    check("saxpy (applied twice)", err, 1e-5);
    CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(y));
  }
  // --- Reductions ---------------------------------------------------------------------------
  {
    size_t n = size_t(1) << 24; std::vector<float> h(n); double ref = 0; for (size_t i = 0; i < n; ++i) { h[i] = nd(rng); ref += h[i]; }
    float* x = dalloc<float>(n); CUDA_CHECK(cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice));
    int grid = prop.multiProcessorCount * 4; float* part = dalloc<float>(grid); float* fin = dalloc<float>(1);
    for (int variant = 0; variant < 2; ++variant) {
      CUDA_CHECK(cudaEventRecord(e0));
      if (variant == 0) { reduce_shared<<<grid, 256, 256 * 4>>>(x, part, n); reduce_shared<<<1, 256, 256 * 4>>>(part, fin, grid); }
      else { reduce_warp<<<grid, 256>>>(x, part, n); reduce_warp<<<1, 256>>>(part, fin, grid); }
      CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1)); CUDA_CHECK(cudaGetLastError());
      float got; CUDA_CHECK(cudaMemcpy(&got, fin, 4, cudaMemcpyDeviceToHost));
      std::printf("Reduction %-7s: %.3f ms, sum %.4f vs fp64 %.4f\n", variant ? "warp" : "shared", time_ms(e0, e1), got, ref);
      check(variant ? "reduce_warp (relative)" : "reduce_shared (relative)", std::fabs(got - ref) / std::sqrt(double(n)), 1e-3);
    }
    CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(part)); CUDA_CHECK(cudaFree(fin));
  }
  // --- Scan ---------------------------------------------------------------------------------
  {
    int n = 1000; std::vector<float> h(n); for (auto& v : h) v = float(rng() % 10);
    float *in = dalloc<float>(n), *out = dalloc<float>(n); CUDA_CHECK(cudaMemcpy(in, h.data(), n * 4, cudaMemcpyHostToDevice));
    scan_block_exclusive<<<1, 512, 1024 * 4>>>(in, out, n); CUDA_CHECK(cudaGetLastError());
    std::vector<float> o(n); CUDA_CHECK(cudaMemcpy(o.data(), out, n * 4, cudaMemcpyDeviceToHost));
    double run = 0, err = 0; for (int i = 0; i < n; ++i) { err = std::max(err, std::fabs(o[i] - run)); run += h[i]; }
    check("Blelloch exclusive scan", err, 0.0);
    CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out));
  }
  // --- Transpose ----------------------------------------------------------------------------
  {
    int R = 4096, Cc = 4096; size_t n = size_t(R) * Cc; std::vector<float> h(n); for (auto& v : h) v = nd(rng);
    float *in = dalloc<float>(n), *out = dalloc<float>(n); CUDA_CHECK(cudaMemcpy(in, h.data(), n * 4, cudaMemcpyHostToDevice));
    dim3 block(TT, TROWS), grid((Cc + TT - 1) / TT, (R + TT - 1) / TT);
    for (int variant = 0; variant < 2; ++variant) {
      if (variant == 0) transpose_naive<<<grid, block>>>(in, out, R, Cc); else transpose_tiled<<<grid, block>>>(in, out, R, Cc);
      CUDA_CHECK(cudaEventRecord(e0));
      if (variant == 0) transpose_naive<<<grid, block>>>(in, out, R, Cc); else transpose_tiled<<<grid, block>>>(in, out, R, Cc);
      CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
      std::vector<float> o(n); CUDA_CHECK(cudaMemcpy(o.data(), out, n * 4, cudaMemcpyDeviceToHost));
      double err = 0; for (int r = 0; r < R; r += 7) for (int c = 0; c < Cc; c += 5) err = std::max(err, double(std::fabs(o[size_t(c) * R + r] - h[size_t(r) * Cc + c])));
      std::printf("Transpose %-6s: %.3f ms, %.0f GB/s\n", variant ? "tiled" : "naive", time_ms(e0, e1), 8.0 * n / (time_ms(e0, e1) * 1e6));
      check(variant ? "transpose_tiled" : "transpose_naive", err, 0.0);
    }
    CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out));
  }
  // --- SGEMM variants and WMMA --------------------------------------------------------------
  {
    int M = 1024, N = 1024, K = 1024; std::vector<float> ha(size_t(M) * K), hb(size_t(K) * N);
    for (auto& v : ha) v = nd(rng); for (auto& v : hb) v = nd(rng);
    float *A = dalloc<float>(ha.size()), *B = dalloc<float>(hb.size()), *C = dalloc<float>(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(A, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(B, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    std::vector<double> ref(size_t(64) * N, 0.0);                      // reference for the first 64 rows
    for (int r = 0; r < 64; ++r) for (int k = 0; k < K; ++k) { double a = ha[size_t(r) * K + k]; for (int c = 0; c < N; ++c) ref[size_t(r) * N + c] += a * hb[size_t(k) * N + c]; }
    auto verify = [&](const char* name, double tol) {
      std::vector<float> o(size_t(M) * N); CUDA_CHECK(cudaMemcpy(o.data(), C, o.size() * 4, cudaMemcpyDeviceToHost));
      double err = 0; for (size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::fabs(o[i] - ref[i])); check(name, err, tol);
    };
    const char* names[3] = {"sgemm_naive", "sgemm_tiled", "sgemm_regblock"};
    for (int v = 0; v < 3; ++v) {
      auto launch = [&]() {
        if (v == 0) sgemm_naive<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(A, B, C, M, N, K);
        else if (v == 1) sgemm_tiled<<<dim3((N + ST - 1) / ST, (M + ST - 1) / ST), dim3(ST, ST)>>>(A, B, C, M, N, K);
        else sgemm_regblock<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), dim3(16, 16)>>>(A, B, C, M, N, K);
      };
      launch(); CUDA_CHECK(cudaEventRecord(e0)); for (int it = 0; it < 5; ++it) launch(); CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
      CUDA_CHECK(cudaGetLastError());
      std::printf("%-15s: %.3f ms, %.0f GFLOP/s\n", names[v], time_ms(e0, e1) / 5, 2.0 * M * N * K / (time_ms(e0, e1) / 5 * 1e6));
      verify(names[v], 2e-3);
    }
    if (prop.major >= 7) {
      std::vector<half> ha16(ha.size()), hb16(hb.size());
      for (size_t i = 0; i < ha.size(); ++i) ha16[i] = __float2half(ha[i]); for (size_t i = 0; i < hb.size(); ++i) hb16[i] = __float2half(hb[i]);
      half *A16 = dalloc<half>(ha.size()), *B16 = dalloc<half>(hb.size());
      CUDA_CHECK(cudaMemcpy(A16, ha16.data(), ha.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(B16, hb16.data(), hb.size() * 2, cudaMemcpyHostToDevice));
      dim3 block(128, 4), grid((N / 16 + 3) / 4, (M / 16 + 3) / 4);    // 4 warps in x, 4 in y: 16 warps per block
      hgemm_wmma<<<grid, block>>>(A16, B16, C, M, N, K);
      CUDA_CHECK(cudaEventRecord(e0)); for (int it = 0; it < 5; ++it) hgemm_wmma<<<grid, block>>>(A16, B16, C, M, N, K);
      CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1)); CUDA_CHECK(cudaGetLastError());
      std::printf("%-15s: %.3f ms, %.0f GFLOP/s (fp16 in, fp32 accumulate)\n", "hgemm_wmma", time_ms(e0, e1) / 5, 2.0 * M * N * K / (time_ms(e0, e1) / 5 * 1e6));
      verify("hgemm_wmma (fp16 inputs)", 0.25);       // dominated by fp16 rounding of inputs, ~sqrt(K)*2^-11
      CUDA_CHECK(cudaFree(A16)); CUDA_CHECK(cudaFree(B16));
    }
    CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(B)); CUDA_CHECK(cudaFree(C));
  }
  // --- Softmax, LayerNorm, bias+GELU ----------------------------------------------------------
  {
    int rows = 4096, cols = 1000; size_t n = size_t(rows) * cols; std::vector<float> h(n); for (auto& v : h) v = 5.f * nd(rng);
    float *x = dalloc<float>(n), *y = dalloc<float>(n); CUDA_CHECK(cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice));
    softmax_warp<<<(rows + 7) / 8, 256>>>(x, y, rows, cols); CUDA_CHECK(cudaGetLastError());
    std::vector<float> o(n); CUDA_CHECK(cudaMemcpy(o.data(), y, n * 4, cudaMemcpyDeviceToHost));
    double err = 0; for (int r = 0; r < rows; r += 31) { double m = -1e300, s = 0; for (int c = 0; c < cols; ++c) m = std::max(m, double(h[size_t(r) * cols + c]));
      for (int c = 0; c < cols; ++c) s += std::exp(h[size_t(r) * cols + c] - m);
      for (int c = 0; c < cols; ++c) err = std::max(err, std::fabs(o[size_t(r) * cols + c] - std::exp(h[size_t(r) * cols + c] - m) / s)); }
    check("softmax_warp (online)", err, 1e-5);
    std::vector<float> g(cols), b(cols); for (int c = 0; c < cols; ++c) { g[c] = 1.f + 0.1f * nd(rng); b[c] = 0.1f * nd(rng); }
    for (auto& v : h) v = v + 100.f;                     // large mean: one-pass E[x^2]-E[x]^2 would cancel badly
    CUDA_CHECK(cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice));
    float *dg = dalloc<float>(cols), *db = dalloc<float>(cols), *mu = dalloc<float>(rows), *rs = dalloc<float>(rows);
    CUDA_CHECK(cudaMemcpy(dg, g.data(), cols * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(db, b.data(), cols * 4, cudaMemcpyHostToDevice));
    layernorm_warp<<<(rows + 7) / 8, 256>>>(x, dg, db, y, mu, rs, rows, cols, 1e-5f); CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(o.data(), y, n * 4, cudaMemcpyDeviceToHost)); err = 0;
    for (int r = 0; r < rows; r += 31) { double m = 0, v = 0; for (int c = 0; c < cols; ++c) m += h[size_t(r) * cols + c]; m /= cols;
      for (int c = 0; c < cols; ++c) { double d = h[size_t(r) * cols + c] - m; v += d * d; } v /= cols; double rstd = 1 / std::sqrt(v + 1e-5);
      for (int c = 0; c < cols; ++c) err = std::max(err, std::fabs(o[size_t(r) * cols + c] - ((h[size_t(r) * cols + c] - m) * rstd * g[c] + b[c]))); }
    check("layernorm_warp (Welford, mean 100)", err, 1e-3);
    int cols4 = 1024 / 4; size_t n4 = size_t(rows) * cols4; std::vector<float> hb(1024); for (auto& v : hb) v = nd(rng);
    float *bias = dalloc<float>(1024), *z = dalloc<float>(n4 * 4), *w = dalloc<float>(n4 * 4);
    std::vector<float> hz(n4 * 4); for (auto& v : hz) v = nd(rng);
    CUDA_CHECK(cudaMemcpy(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(bias, hb.data(), 1024 * 4, cudaMemcpyHostToDevice));
    bias_gelu_vec4<<<prop.multiProcessorCount * 8, 256>>>((float4*)z, (float4*)bias, (float4*)w, n4, cols4); CUDA_CHECK(cudaGetLastError());
    std::vector<float> ow(n4 * 4); CUDA_CHECK(cudaMemcpy(ow.data(), w, ow.size() * 4, cudaMemcpyDeviceToHost)); err = 0;
    for (size_t i = 0; i < ow.size(); i += 13) { double v = hz[i] + hb[i % 1024]; double ref = 0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
      err = std::max(err, std::fabs(ow[i] - ref)); }
    check("bias_gelu_vec4", err, 1e-5);
    for (float* p : {x, y, dg, db, mu, rs, bias, z, w}) CUDA_CHECK(cudaFree(p));
  }
  // --- Histogram ----------------------------------------------------------------------------
  {
    size_t n = size_t(1) << 24; std::vector<unsigned char> h(n); std::vector<unsigned> ref(NBINS, 0);
    for (size_t i = 0; i < n; ++i) { h[i] = (unsigned char)(std::min(255.0, double(std::fabs(nd(rng))) * 60.0)); ++ref[h[i]]; }
    unsigned char* d = dalloc<unsigned char>(n); unsigned* hist = dalloc<unsigned>(NBINS);
    CUDA_CHECK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemset(hist, 0, NBINS * 4));
    histogram_shared<<<prop.multiProcessorCount * 4, 256>>>(d, hist, n); CUDA_CHECK(cudaGetLastError());
    std::vector<unsigned> o(NBINS); CUDA_CHECK(cudaMemcpy(o.data(), hist, NBINS * 4, cudaMemcpyDeviceToHost));
    double err = 0; for (int b = 0; b < NBINS; ++b) err = std::max(err, std::fabs(double(o[b]) - ref[b]));
    check("histogram_shared (privatized)", err, 0.0);
    CUDA_CHECK(cudaFree(d)); CUDA_CHECK(cudaFree(hist));
  }
  // --- Flash-attention-style forward --------------------------------------------------------
  {
    int S = 300, D = 64; size_t n = size_t(S) * D; std::vector<float> hq(n), hk(n), hv(n);
    for (size_t i = 0; i < n; ++i) { hq[i] = nd(rng); hk[i] = nd(rng); hv[i] = nd(rng); }
    float *q = dalloc<float>(n), *k = dalloc<float>(n), *v = dalloc<float>(n), *o = dalloc<float>(n), *lse = dalloc<float>(S);
    CUDA_CHECK(cudaMemcpy(q, hq.data(), n * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(k, hk.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v, hv.data(), n * 4, cudaMemcpyHostToDevice));
    for (int causal = 0; causal < 2; ++causal) {
      flash_attn_fwd<<<(S + FA_BQ - 1) / FA_BQ, FA_BQ>>>(q, k, v, o, lse, S, D, causal); CUDA_CHECK(cudaGetLastError());
      std::vector<float> ho(n); CUDA_CHECK(cudaMemcpy(ho.data(), o, n * 4, cudaMemcpyDeviceToHost));
      double err = 0;
      for (int i = 0; i < S; ++i) {
        int jmax = causal ? i + 1 : S; std::vector<double> s(jmax); double m = -1e300;
        for (int j = 0; j < jmax; ++j) { double t = 0; for (int d = 0; d < D; ++d) t += double(hq[size_t(i) * D + d]) * hk[size_t(j) * D + d]; s[j] = t / std::sqrt(double(D)); m = std::max(m, s[j]); }
        double z = 0; for (int j = 0; j < jmax; ++j) { s[j] = std::exp(s[j] - m); z += s[j]; }
        for (int d = 0; d < D; ++d) { double acc = 0; for (int j = 0; j < jmax; ++j) acc += s[j] * hv[size_t(j) * D + d]; err = std::max(err, std::fabs(ho[size_t(i) * D + d] - acc / z)); }
      }
      check(causal ? "flash_attn_fwd (causal)" : "flash_attn_fwd (full)", err, 1e-4);
    }
    for (float* p : {q, k, v, o, lse}) CUDA_CHECK(cudaFree(p));
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "ALL CHECKS PASSED", g_failures);
  return g_failures ? 1 : 0;
}
