// Teaching kernel: deterministic block reduction, arbitrary row stride, tails.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void checked(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

// Contract: blockDim.x == 256; rows, cols >= 0; stride >= cols.
// Input has rows*stride floats. Output has rows disjoint floats.
__global__ void row_sum(const float* __restrict__ x,
                        float* __restrict__ out,
                        int rows, int cols, size_t stride) {
  const int row = blockIdx.x;
  if (row >= rows) return;  // Uniform across every thread in this block.
  __shared__ float scratch[256];
  float acc = 0.f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x)
    acc += x[size_t(row)*stride + col];
  scratch[threadIdx.x] = acc;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (threadIdx.x < step)
      scratch[threadIdx.x] += scratch[threadIdx.x + step];
    __syncthreads();  // Inactive lanes still participate in the barrier.
  }
  if (threadIdx.x == 0) out[row] = scratch[0];
}

int main() {
  int devices = 0;
  cudaError_t available = cudaGetDeviceCount(&devices);
  if (available != cudaSuccess || devices == 0) {
    std::puts("SKIP: usable CUDA driver/device unavailable");
    return 77;
  }
  cudaStream_t copies, compute;
  cudaEvent_t input_ready;
  checked(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
  checked(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  checked(cudaEventCreateWithFlags(&input_ready, cudaEventDisableTiming));
  int cases = 0;
  for (int rows : {0, 1, 3}) {
    for (int cols : {0, 1, 31, 32, 33, 255, 256, 257, 1003}) {
      size_t stride = size_t(cols) + 7;
      std::vector<float> host(std::max<size_t>(1, rows*stride), 12345.f);
      std::vector<double> expected(rows, 0.0);
      for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col) {
          float value = float((col*13+row*7)%29-14)/8.f;
          host[size_t(row)*stride+col] = value;
          expected[row] += value;
        }
      float *input = nullptr, *output = nullptr;
      checked(cudaMalloc(&input, host.size()*sizeof(float)));
      checked(cudaMalloc(&output, std::max(1, rows)*sizeof(float)));
      float *staging = nullptr, *result = nullptr;
      checked(cudaMallocHost(&staging, host.size()*sizeof(float)));
      checked(cudaMallocHost(&result, std::max(1, rows)*sizeof(float)));
      std::copy(host.begin(), host.end(), staging);
      checked(cudaMemcpyAsync(input, staging, host.size()*sizeof(float),
                              cudaMemcpyHostToDevice, copies));
      checked(cudaEventRecord(input_ready, copies));
      checked(cudaStreamWaitEvent(compute, input_ready, 0));
      // A zero-sized CUDA grid is invalid: the host skips empty output.
      for (int launch = 0; rows > 0 && launch < 2; ++launch) {
        // All-one bytes encode a NaN in a CUDA float. Missing writes must fail.
        checked(cudaMemsetAsync(output, 0xFF, rows*sizeof(float), compute));
        row_sum<<<rows, 256, 0, compute>>>(input, output, rows, cols, stride);
        checked(cudaGetLastError());
        checked(cudaMemcpyAsync(result, output, rows*sizeof(float),
                                cudaMemcpyDeviceToHost, compute));
        checked(cudaStreamSynchronize(compute));
        for (int row = 0; row < rows; ++row)
          if (!std::isfinite(result[row]) || std::abs(double(result[row])-expected[row]) > 1e-5) {
            std::fprintf(stderr, "wrong row sum: rows=%d cols=%d row=%d launch=%d\n",
                         rows, cols, row, launch);
            return 1;
          }
      }
      checked(cudaStreamSynchronize(compute));  // Also waits for the copy when rows == 0.
      std::vector<float> after(host.size());
      checked(cudaMemcpy(after.data(), input, host.size()*sizeof(float), cudaMemcpyDeviceToHost));
      if (after != host) {
        std::fputs("input/padding changed\n", stderr);
        return 1;
      }
      checked(cudaFree(input));
      checked(cudaFree(output));
      checked(cudaFreeHost(staging));
      checked(cudaFreeHost(result));
      ++cases;
    }
  }
  checked(cudaEventDestroy(input_ready));
  checked(cudaStreamDestroy(compute));
  checked(cudaStreamDestroy(copies));
  std::printf("strided row reduction: %d shape cases pass\n", cases);
}
