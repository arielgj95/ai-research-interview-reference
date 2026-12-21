# GPU architecture and CUDA programming

Modern machine learning runs on GPUs, and the difference between a model that trains in a week and one that trains in a month is often a matter of how well its operations use the hardware. Interviews for ML systems, research engineering, and performance roles ask candidates to write CUDA kernels, reason about memory coalescing and bank conflicts, compute occupancy, explain why an operation is memory-bound, and design a reduction or a tiled matrix multiplication. This chapter builds that knowledge from the hardware up: the GPU execution and memory model, the CUDA programming model and how to write a kernel with an explicit correctness contract, global-memory coalescing, shared memory and bank conflicts, synchronization and the memory model, atomics and warp-level primitives, occupancy and latency hiding, the roofline model, the canonical algorithms (reduction, scan, transpose, histogram, tiled and register-blocked matrix multiplication, tensor cores), streams and asynchronous execution, CUDA graphs, errors and sanitizers, and profiling. A theory part then derives the performance models a performance engineer is expected to reconstruct (peak rates from per-SM rates, Little's law as a model of achieved bandwidth, the hierarchical roofline and GEMM tile sizes, the I/O lower bound for matrix multiplication, wave quantisation, split-K and Stream-K, and coalescing and bank conflicts as counting problems), and a section on Hopper and Blackwell explains asynchronous copies, multistage pipelines, warp specialisation, asynchronous tensor-core instructions and tensor memory, and the asymmetric scaling of hardware units that reshaped attention kernels. Chapter 39 applies this to ML-specific kernels (softmax, normalization, fused operations, FlashAttention, quantized matrix multiplication) and to Triton and compilers.

Every kernel in this chapter is part of `cuda/kernels.cu`, listed in full in Appendix B. They were compiled with CUDA 11.8 for compute capability 8.6 and run on an NVIDIA RTX 3090; all 17 numerical checks passed against double-precision CPU references, and `compute-sanitizer` reported no memory errors and no shared-memory races (the run log is in `audit/cuda-validation.json`). Timings quoted from that run are single measurements on a shared workstation, illustrative rather than benchmarks. The laboratories of the theory sections run on the CPU and test cost models and counting arguments, not hardware; the hardware figures they use are cited from datasheets and papers.

## The GPU as a throughput machine

### Latency versus throughput

A CPU core is designed to make one thread fast: large caches, branch prediction, out-of-order execution, and speculative prefetching hide memory latency for a single instruction stream. A GPU is designed to make many threads fast in aggregate. It has far less control logic per arithmetic unit and hides memory latency not by avoiding stalls but by switching among thousands of resident threads, so that while some wait for memory others compute. A global-memory access takes hundreds of clock cycles; if enough independent work is resident, the arithmetic units stay busy anyway. This is the central design principle, and almost every performance rule in this chapter follows from it: expose enough parallelism to hide latency, and arrange data accesses so that the memory system delivers bytes efficiently.

### Streaming multiprocessors, warps, and SIMT

A GPU consists of streaming multiprocessors (SMs): 82 on an RTX 3090, 108 on an A100, 132 on an H100 SXM. Each SM has its own register file (65,536 32-bit registers on recent architectures), on-chip shared memory and L1 cache (configurable, up to 228 KB per SM on H100), several warp schedulers, integer and floating-point units, special-function units for transcendentals, load-store units, and tensor cores for matrix multiplication.

Threads execute in groups of 32 called warps. A warp issues one instruction at a time for all its threads (single instruction, multiple threads: SIMT). Each thread has its own registers and program counter state, and threads in a warp may follow different branches; when they do, the warp executes each path in turn with an active mask, and inactive lanes idle (warp divergence). Divergence costs time only within a warp: two warps taking different branches run independently. Since the Volta architecture, independent thread scheduling allows threads within a warp to interleave and reconverge more flexibly, which means programmers must not assume implicit lockstep execution; warp-level communication requires explicit synchronization primitives with participation masks (below).

### The memory hierarchy

| Level | Scope | Typical size | Latency | Bandwidth (order of magnitude) |
|---|---|---|---|---|
| Registers | thread | 255 per thread max; 256 KB per SM | ~1 cycle | highest |
| Shared memory / L1 | block (shared), SM (L1) | up to 100 KB (3090) to 228 KB (H100) per SM | ~20-30 cycles | ~tens of TB/s aggregate |
| L2 cache | device | 6 MB (3090), 40 MB (A100), 50 MB (H100) | ~200 cycles | several TB/s |
| Global memory (HBM/GDDR) | device | 24 GB (3090), 80 GB (A100/H100) | ~400-800 cycles | 0.9 TB/s (3090), 2.0 TB/s (A100 80GB), 3.35 TB/s (H100 SXM) |
| Host memory over PCIe / NVLink | system | hundreds of GB | ~1-10 µs | PCIe 4.0 with 16 lanes: 32 GB/s per direction; H100 NVLink: 900 GB/s total |

Registers are private to a thread and fastest. If a kernel needs more registers than are available, the compiler spills to local memory, which despite its name is thread-private addressing backed by global memory and caches, and is slow. Shared memory is explicitly managed on-chip storage visible to all threads of a block, with the block's lifetime; it is the programmer's tool for reuse and cooperation. Global memory is large and slow, accessed through L2 and (for some loads) L1 caches. Constant memory is a small read-only space with a broadcast cache, efficient when all threads of a warp read the same address. Texture and read-only data paths can help particular access patterns but do not make irregular accesses coalesced.

Two numbers frame most performance reasoning: peak arithmetic throughput and memory bandwidth. An RTX 3090 delivers about 35.6 TFLOP/s of FP32 non-tensor arithmetic and 936 GB/s of memory bandwidth, so it can perform about 38 FP32 operations per byte loaded from memory. An H100 SXM delivers about 989 TFLOP/s of dense BF16 tensor-core arithmetic and 3.35 TB/s, about 295 operations per byte. Any kernel that performs fewer operations per byte than this ratio cannot use the arithmetic units fully, whatever its code looks like.

## The CUDA programming model

### Kernels, grids, blocks, and threads

A kernel is a function marked `__global__`, launched from the host over a grid of thread blocks:

```cpp
kernel<<<gridDim, blockDim, dynamicSharedBytes, stream>>>(args...);
```

The grid and blocks can be one-, two-, or three-dimensional. Inside the kernel, built-in variables identify the thread: `threadIdx` (position within the block), `blockIdx` (position of the block in the grid), `blockDim`, and `gridDim`. A block is scheduled onto one SM and stays there until it finishes; its threads can cooperate through shared memory and barriers. Blocks are independent: the hardware may run them in any order, in parallel or sequentially, and a correct kernel cannot depend on the order or on two blocks being resident at the same time. This independence is what lets the same kernel scale from a GPU with 10 SMs to one with 132. Blocks contain at most 1,024 threads; warp size is 32, so block sizes are multiples of 32, commonly 128 or 256.

A kernel launch is asynchronous with respect to the host: the call returns immediately, and the kernel runs later on the device in launch order within its stream. Errors in the launch configuration are reported by `cudaGetLastError()`; errors during execution surface at the next synchronizing call.

### A kernel contract

A correct kernel needs more than the intended formula. Its contract specifies input and output shapes, strides, and data types; which pointers may alias; which threads participate and which outputs each thread owns; synchronization requirements; numerical tolerance; and behaviour at edges (sizes not divisible by the block size, empty inputs). Consider $y_i\leftarrow ax_i+y_i$ for $0\le i< n$, with $x$ and $y$ contiguous float arrays on the device and disjoint (partial overlap would create dependencies between threads; exact aliasing $x=y$ can be made valid for this elementwise operation, but the contract here forbids it so that each output has exactly one owner and inputs stay unchanged during the launch):

```cpp
__global__ void saxpy(const float* __restrict__ x, float* __restrict__ y, float a, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    y[i] = a * x[i] + y[i];
}
```

**The grid-stride loop.** The first index a thread handles is $i_0=\mathrm{blockIdx.x}\cdot\mathrm{blockDim.x}+\mathrm{threadIdx.x}$, and it then advances by the total number of threads $s=\mathrm{gridDim.x}\cdot\mathrm{blockDim.x}$. Every nonnegative integer $i$ has a unique residue modulo $s$, and the thread whose starting index equals that residue visits $i$ exactly once, so the loop covers every index in $[0,n)$ exactly once whatever $n$ and the launch size are. The grid can therefore be sized to the hardware (a few blocks per SM) instead of to the data. Indices are computed in `size_t` before multiplication: `blockIdx.x * blockDim.x` in 32-bit arithmetic overflows for arrays beyond $2^{31}$ elements, which modern tensors exceed (Chapter 6). With $n=1000$, 4 blocks of 256 threads expose 1,024 starting indices; threads 1,000 to 1,023 do nothing. With 2 blocks, 512 threads cover the array in two iterations. Both are correct; their speeds differ. A zero-sized input should be handled on the host as a no-op; a launch with zero blocks is an error.

`__restrict__` promises the compiler that the pointers do not alias, enabling it to keep values in registers and use read-only cache paths. It is part of the contract, and violating it is undefined behaviour.

**Strided and broadcast tensors.** A tensor view with shape $(d_0,\ldots,d_{k-1})$ and element strides $(s_0,\ldots,s_{k-1})$ addresses $\mathrm{base}+\sum_ji_js_j$ (Chapter 1). A kernel written for contiguous rows gives wrong answers on a transposed view unless it accepts strides, or the caller materializes a contiguous copy. Broadcast dimensions have stride zero, so many logical elements share one address: fine for reading, but a kernel that writes to a broadcast output races.

On the RTX 3090, SAXPY over $2^{26}$ elements moved $12$ bytes per element (two reads and one write) in 1.01 ms, an effective bandwidth of 794 GB/s, 85% of the 936 GB/s peak. SAXPY performs 2 FLOPs per 12 bytes, so it is entirely memory-bound; no amount of arithmetic optimization can speed it up.

## Global memory and coalescing

When a warp executes a load, the memory system combines the 32 lanes' addresses into as few transactions as possible. Global memory is accessed in 32-byte sectors, grouped into 128-byte cache lines. If the 32 lanes read 32 consecutive aligned floats, the warp needs exactly 128 bytes, four sectors: a perfectly coalesced access. If lanes read with a stride of 2 floats, the warp touches 256 bytes to use 128, halving efficiency; with a stride of 32 floats or more, each lane's value lies in a different sector, and the warp moves $32\times32=1{,}024$ bytes to use 128. Random gathers are worst. Define effective bandwidth as useful bytes divided by elapsed time, and transaction efficiency as useful bytes divided by bytes actually transferred; a kernel can show high DRAM throughput in a profiler while wasting most of it.

**Count sectors from addresses.** A 4-byte float starting at address $a$ touches every sector from $\lfloor a/32\rfloor$ to $\lfloor(a+3)/32\rfloor$, inclusive. Start with a 32-byte-aligned base and number lanes from 0 to 31. Addresses $4i$ touch sectors 0 through 3. Shift the base by 4 bytes, so the addresses become $4+4i$. The last lane starts at byte 128, in sector 4. The warp still asks for 128 useful bytes, now spread over five sectors, giving $128/(5\cdot32)=0.8$ sector utilization. Adjacent warps may reuse a sector through cache. Compare the sector count with measured traffic before attributing the full extra sector to DRAM. [NVIDIA, CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

The rule is that consecutive threads should access consecutive addresses. For a row-major matrix, threads with consecutive `threadIdx.x` should index consecutive columns. Arrays of structures (`struct {float x, y, z;} p[n]`) make lane $i$'s `p[i].x` lie 12 bytes from lane $i+1$'s, wasting bandwidth; structures of arrays (`float x[n], y[n], z[n]`) keep each field contiguous. Vectorized loads (`float4`, 16 bytes per lane) reduce the number of instructions for the same bytes and help bandwidth-bound kernels, provided addresses are 16-byte aligned (pointers from `cudaMalloc` are aligned to at least 256 bytes; offsets into them need not be).

Coalescing describes how the addresses of one warp combine. It is different from reuse: loading a value once and using it many times from registers or shared memory, which reduces the number of bytes needed in the first place. Matrix multiplication is fast because of reuse; transposition is fast or slow because of coalescing.

## Shared memory

### Tiling for reuse

Shared memory lets a block load data from global memory once, coalesced, and then read it many times or in a different order. The canonical example is matrix transposition. Reading a row-major matrix row by row is coalesced, but writing the transpose then scatters each warp's values down a column of the output, uncoalesced. The tiled transpose loads a $32\times32$ tile into shared memory with coalesced reads, synchronizes, and writes the tile out transposed with coalesced writes, reading shared memory down a column instead:

```cpp
constexpr int TT = 32, TROWS = 8;               // 32x32 tile, 32x8 threads, 4 rows per thread
__global__ void transpose_tiled(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
  __shared__ float tile[TT][TT + 1];             // +1 column of padding
  int c = blockIdx.x * TT + threadIdx.x, r = blockIdx.y * TT + threadIdx.y;
  for (int j = 0; j < TT; j += TROWS)
    if (r + j < rows && c < cols) tile[threadIdx.y + j][threadIdx.x] = in[size_t(r + j) * cols + c];
  __syncthreads();
  c = blockIdx.y * TT + threadIdx.x; r = blockIdx.x * TT + threadIdx.y;   // swapped block indices
  for (int j = 0; j < TT; j += TROWS)
    if (r + j < cols && c < rows) out[size_t(r + j) * rows + c] = tile[threadIdx.x][threadIdx.y + j];
}
```

On a $4096\times4096$ matrix, the naive transpose ran at 262 GB/s and the tiled one at 785 GB/s, three times faster and close to the device's bandwidth limit.

### Bank conflicts

Shared memory is divided into 32 banks, each delivering one 4-byte word per cycle; successive words belong to successive banks, so word $w$ lies in bank $w\bmod32$. If the 32 lanes of a warp access 32 different banks, the access completes in one cycle. If several lanes access different addresses in the same bank, the accesses serialize: an $n$-way bank conflict takes $n$ cycles. Several lanes reading the same address is a broadcast, not a conflict.

In the transpose, reading a column of `float tile[32][32]` makes lane $\ell$ access word $32\ell+c$, which lies in bank $(32\ell+c)\bmod32=c$: all 32 lanes hit the same bank, a 32-way conflict. Padding the row to 33 words places the element at word $33\ell+c$, in bank $(33\ell+c)\bmod32=(\ell+c)\bmod32$, which is different for every lane: no conflict. This argument assumes 4-byte accesses and 32 banks; 8- or 16-byte vector accesses and other layouts need their own analysis. Swizzling, permuting the column index by XOR with the row index, avoids conflicts without wasting padding and is used in high-performance libraries.

Shared memory per block is limited (48 KB statically, more with opt-in dynamic allocation up to the SM's capacity), and using more of it reduces how many blocks fit on an SM (occupancy, below).

## Synchronization and the memory model

### Barriers

`__syncthreads()` is a block-wide barrier: no thread proceeds until all threads of the block have reached it, and shared- and global-memory writes made before it by threads of the block are visible to threads of the block after it. Every thread of the block must reach the same barrier; a barrier inside a branch that some threads skip is undefined behaviour (usually a hang or corrupted results). This pattern is wrong:

```cpp
if (global_index >= n) return;                   // some threads exit...
shared[threadIdx.x] = input[global_index];
__syncthreads();                                 // ...and never reach the barrier
```

For a partial tile, keep all threads in the cooperative region and assign an identity value:

```cpp
shared[threadIdx.x] = global_index < n ? input[global_index] : 0.0f;
__syncthreads();
```

In the tiled matrix multiplication below, two barriers per iteration are both necessary: one after loading the tiles, so no thread reads a tile element before it is written, and one after computing, so no thread overwrites a tile for the next iteration while another still reads it. Removing the second one creates a race that `compute-sanitizer --tool racecheck` reports.

There is no barrier across blocks within a kernel. A "global barrier" implemented by spinning on a counter in global memory can deadlock, because blocks waiting at it may occupy all SMs while blocks that have not yet started can never become resident. Multi-phase algorithms use separate kernel launches (a launch boundary in a stream is a global synchronization point) or cooperative launches with grid synchronization, which guarantee co-residency within documented limits.

### Atomics and memory ordering

An atomic read-modify-write (`atomicAdd`, `atomicMax`, `atomicCAS`) performs its operation indivisibly at a given scope (block, device, or system). Atomics on the same address serialize, so heavy contention is slow: a reduction where every thread atomically adds into one global float is correct but limited by the throughput of a single address. Privatization reduces contention: accumulate in shared memory (fast atomics within the block) and then add each block's result to global memory once, as the histogram kernel does:

```cpp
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
```

Floating-point atomic accumulation produces a result that depends on the order in which threads arrive, so it is nondeterministic in its last bits (Chapter 6); integer atomics are deterministic.

An atomic makes its own operation indivisible; it does not by itself make other memory writes visible to other threads. Producer-consumer protocols (one block writes data, then sets a flag that another block polls) need a release operation on the producer side and an acquire on the consumer side at the right scope, available through `cuda::atomic` and `cuda::atomic_ref` with memory-order arguments in libcu++, or fences (`__threadfence()`), which order memory operations but are not barriers and do not make a data race valid. The CUDA C++ memory model in the programming guide defines these precisely; most ML kernels avoid inter-block communication entirely.

### Warp-level primitives

Threads of a warp can exchange register values directly with shuffles, without shared memory: `__shfl_sync(mask, v, src)` reads `v` from lane `src`, `__shfl_down_sync(mask, v, d)` from lane `lane+d`, `__shfl_xor_sync(mask, v, d)` from lane `lane^d` (a butterfly). The mask names the participating lanes; all named lanes must execute the call. A warp sum takes five shuffle steps:

```cpp
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;  // lane 0 holds the warp's sum
}
```

After the step with offset 16, lane $i<16$ holds $v_i+v_{i+16}$; after offset 8, lane $i<8$ holds the sum of four values; after five steps, lane 0 holds the sum of all 32. With `__shfl_xor_sync` every lane ends with the full sum (an all-reduce within the warp). Vote functions (`__ballot_sync`, `__any_sync`, `__all_sync`) combine predicates across lanes, and `__match_any_sync` finds lanes with equal values. Cooperative groups provide a typed interface for these operations on warps, tiles of a warp, blocks, and grids.

## Occupancy and latency hiding

### What limits residency

Occupancy is the ratio of resident warps on an SM to the maximum the SM supports (48 warps, 1,536 threads, on compute capability 8.6; 64 warps on 8.0 and 9.0). Resident warps are limited by four resources, and the tightest wins. Each block consumes registers (registers per thread times threads per block), shared memory, and a block slot. The block-slot limit depends on the device. For example, it is 32 on compute capability 8.0 and 16 on 8.6. Threads also count against the thread limit. [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#occupancy).

**Worked example (compute capability 8.6: 65,536 registers, 100 KB shared memory, 1,536 threads per SM).** A kernel uses 64 registers per thread with blocks of 256 threads and 16 KB of shared memory per block. Registers allow $65536/(64\cdot256)=4$ blocks; shared memory allows $\lfloor100/16\rfloor=6$ blocks; threads allow $1536/256=6$. Registers bind: 4 blocks, 32 warps, occupancy $`32/48=67\%`$. Reducing to 48 registers would allow 5 blocks (40 warps). The register-blocked GEMM in this chapter compiled to 66 registers per thread with 8 KB of shared memory; with 256-thread blocks, registers allow $\lfloor65536/(66\cdot256)\rfloor=3$ blocks, 24 warps, 50% occupancy. (Register allocation granularity rounds 66 up to 72 per thread in practice, which still gives 3 blocks.) `nvcc -Xptxas=-v` reports registers and shared memory per kernel, and the occupancy calculator or Nsight Compute computes the limits.

### Why maximum occupancy is not the goal

Occupancy matters only as a means of hiding latency. By Little’s law, the average amount of data in flight equals the byte rate times the average time a byte spends in flight. To sustain 1 TB/s at 500 ns of latency requires about $10^{12}\cdot 500	imes10^{-9}=500{,}000$ bytes outstanding across the device. If outstanding transfers each carry 32 bytes, that corresponds to about 15,625 transactions on average. These are illustrative counts. Transaction size, cache behavior and the workload’s latency distribution determine how much concurrency is needed in a measurement. This can come from many warps each with one outstanding load (thread-level parallelism) or from fewer warps each with several independent loads in flight (instruction-level parallelism, achieved by unrolling loops and loading several values before using them). High-performance matrix multiplication kernels deliberately run at low occupancy, using many registers per thread to hold a large tile of accumulators and achieving latency hiding through ILP and asynchronous copies. Low occupancy is a problem when a kernel has neither enough warps nor enough independent operations per warp, which shows in profilers as stalls waiting on memory with idle issue slots.

**Wave quantization.** A grid of blocks executes in waves of (blocks per SM × SMs). With 82 SMs and 4 blocks per SM, a wave is 328 blocks; a grid of 330 blocks runs one full wave and then a second wave with only 2 blocks, nearly doubling the time of the 328-block grid. Choosing tile sizes so that the number of tiles fills whole waves, or using persistent kernels that loop over work items, avoids the tail.

## The roofline model

Imagine that a kernel is slower than expected. Before tuning it, count two things: the arithmetic it performs and the data it transfers. The processor needs time for both. Let $F$ be the number of floating-point operations and $B$ the number of bytes moved across the memory interface we are analyzing, such as the interface to device DRAM. Count a multiply-add as two floating-point operations. If the peak rate for the relevant operations is $P$ FLOP/s and the peak transfer rate is $W$ bytes/s, the runtime $t$ obeys

```math
t\ge F/P,\qquad t\ge B/W.
```

These bounds hold even if transfers and arithmetic overlap. For $F,B>0$, divide $F$ by the larger of the two lower bounds to get the roofline ceiling,

```math
\frac{F}{t}\le\min\!\left(P,\ \frac{F}{B}\,W\right).
```

The ratio $F/B$ is arithmetic intensity in FLOP per byte. The two ceilings cross at $P/W$ FLOP per byte. Below that value, the bandwidth ceiling is tighter. Above it, the arithmetic ceiling is tighter. A real kernel can run below both ceilings because of latency, synchronization, scheduling, or inefficient use of memory transactions.

**Worked example.** Assume a device can perform $20$ trillion FP32 operations per second and transfer $1$ trillion bytes per second to and from DRAM. The crossover is $20$ FLOP per byte. In the vector update $y_i\leftarrow a x_i+y_i$, each entry needs one multiplication and one addition. If $x_i$ and $y_i$ are each read once from DRAM and the new $y_i$ is written once, FP32 data move $4+4+4=12$ bytes per entry, ignoring the shared scalar $a$. The intensity is $2/12=1/6$ FLOP per byte and the DRAM roof is $(1/6)\cdot10^{12}$ FLOP/s. A measured rate of $0.1\cdot10^{12}$ FLOP/s would be $`60\%`$ of that estimated roof. Use measured traffic if some values are cached or if write behavior creates extra transfers.

For a square FP32 matrix product of size $n$, there are approximately $2n^3$ operations. If each of the two inputs is read from DRAM once and a fresh output is written once, the traffic is $12n^2$ bytes, giving intensity $n/6$. That is an idealized data movement count. A tiled implementation tries to reuse tiles from on-chip memory, but it may reload some tiles many times. Reading a previous output or part of an accumulator through DRAM increases traffic as well. A roofline calculated from ideal bytes tells you what reuse could buy. A roofline based on profiler bytes tells you the limit at the reuse the kernel achieved.

### Compare two matrix products with the same operation count

Multiply $(8192\times4096)$ by $(4096\times4096)$, then compare with $(64\times4096)$ by $(4096\times524288)$. Write the three dimensions as $M,K,N$. Each output has $K$ multiply-adds, so both products require $2MKN=274{,}877{,}906{,}944$ floating-point operations when counting a multiply-add as two. Assume FP16 storage and an ideal pass that reads each input once and writes each output once. The bytes are $2(MK+KN+MN)$. The first product has 167,772,160 bytes and the second 4,362,600,448 bytes. Their intensities are therefore 1,638.4 and about 63.0 operations per byte.

On an example machine rated at 989 TFLOP/s and 3.35 TB/s, divide to get a ridge point of about 295 operations per byte. Under this ideal traffic model the first product lies on the compute side and the second on the bandwidth side. Real performance also depends on tile fit, the number of blocks ready to run, cache reuse, accumulator storage and dispatch overhead. Profile both at the same precision and compare the measured bytes with the compulsory count.

**Scaling the whole program.** If the kernel consumes a fraction $f$ of end-to-end time and becomes $s$ times faster, normalize the old runtime to one. The new runtime is $(1-f)+f/s$ and the speedup is its reciprocal, $1/[(1-f)+f/s]$. This is Amdahl's law. If a kernel takes $`5\%`$ of the step and becomes infinitely fast, the end-to-end time drops by at most $`5\%`$, giving a speedup of at most $1/0.95\approx1.053$.

## Canonical parallel algorithms

### Reduction

Summing $n$ numbers in parallel takes $O(\log n)$ steps of pairwise combination. A block-level shared-memory tree reduction loads a strided partial sum per thread (the grid-stride loop already adds many elements per thread, reducing the work in the tree), then halves the number of active threads each step. This listing requires a positive power-of-two block size and one shared float per thread. An arbitrary input length is fine: unused lanes contribute zero. A block of three lanes would lose the third partial in the first merge.

```cpp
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
```

Each block writes one partial sum; a second launch reduces the partials. Two classic inefficiencies of naive versions are avoided here: interleaved addressing (`if (tid % (2*stride) == 0)`), which causes divergence within warps and bank conflicts, is replaced by sequential addressing; and idle threads in the first iteration are avoided by having each thread accumulate many elements before the tree. The warp-shuffle version replaces the last five tree levels (and most barriers) with register shuffles, keeping one shared slot per warp. Its full participation mask requires a block size that is a positive multiple of 32. Lanes beyond the input tail still participate with zero. This differs from a block whose last warp itself lacks lanes.

```cpp
__global__ void reduce_warp(const float* __restrict__ x, float* __restrict__ partial, size_t n) {
  __shared__ float warp_sums[32];
  float v = 0.f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) v += x[i];
  v = warp_reduce_sum(v);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  int nwarps = blockDim.x / 32;
  v = (threadIdx.x < nwarps) ? warp_sums[threadIdx.x] : 0.f;
  if (warp == 0) v = warp_reduce_sum(v);
  if (threadIdx.x == 0) partial[blockIdx.x] = v;
}
```

On $2^{24}$ floats the shared-memory version took 0.20 ms and the warp version 0.10 ms; the warp version moves 64 MB in 0.1 ms, 670 GB/s, close to the bandwidth limit, as a reduction should be. Both agreed with a float64 sum to a relative error of about $2\times10^{-7}$ when normalized by $\sqrt n$: tree summation has error growing like $\log n$ rather than $n$ (Chapter 6). The result depends on the launch configuration, since the order of additions changes with the number of blocks; for bitwise reproducibility, fix the grid size and avoid atomics. Libraries (CUB's `DeviceReduce`) implement tuned versions; write your own only for fusion or to learn.

**Ownership argument.** Correctness of a reduction rests on two facts: every input element is added into exactly one thread's partial sum (by the grid-stride coverage argument), and every partial sum is combined exactly once in the tree (at each level, element $t$ for $t< \mathrm{stride}$ absorbs element $t+\mathrm{stride}$, so after the levels the sum of all initial values is in element 0, because addition is associative in exact arithmetic). Floating point is not associative, which is why the result differs in the last bits from a sequential sum.

### Scan

A prefix sum (scan) computes $y_i=\sum_{j< i}x_j$ (exclusive) or $\sum_{j\le i}x_j$ (inclusive). It is the building block of stream compaction (selecting elements by predicate and packing them), radix sort, sparse matrix construction, and linear recurrences (Chapter 19). The work-efficient Blelloch scan performs an up-sweep that builds partial sums in a tree, sets the root to zero, and a down-sweep that propagates prefixes back down, $O(n)$ additions in $2\log_2 n$ steps. The listing uses a power-of-two block size, takes up to twice that many values, and zero-pads a short tile before the scan:

```cpp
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
```

The Hillis-Steele scan instead does $O(n\log n)$ work in $\log_2n$ steps, simpler and better when there are more processors than elements (it is the warp-level scan with shuffles). Large arrays are scanned hierarchically: scan each block, scan the block totals, and add each block's offset back; decoupled look-back (CUB) does this in a single pass. This kernel's addressing has bank conflicts at larger strides, which production versions remove with padding.

### Matrix multiplication

**Naive.** One thread per output element computes a dot product of a row of $A$ and a column of $B$, loading $2K$ values from global memory for $2K$ FLOPs. Each element of $A$ and $B$ is loaded $N$ and $M$ times respectively.

**Tiled.** A block computes a $32\times32$ tile of $C$. It iterates over $K$ in chunks of 32: the block loads a $32\times32$ tile of $A$ and one of $B$ into shared memory (each thread loads one element of each, coalesced), synchronizes, and each thread accumulates 32 multiply-adds from shared memory, then synchronizes again before the next chunk:

```cpp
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
```

Each element loaded from global memory is now reused 32 times from shared memory, so global traffic falls by a factor of the tile size. Out-of-range loads are replaced with zeros so that partial tiles contribute nothing, and every thread reaches both barriers.

**Register blocking.** Shared memory itself has bandwidth limits: in the tiled kernel each multiply-add needs two shared-memory reads. Having each thread compute a small $T_M\times T_N$ micro-tile of outputs and hold it in registers changes the ratio: per step of $k$, a thread loads $T_M$ values of $A$ and $T_N$ of $B$ into registers and performs $T_MT_N$ multiply-adds, so for $4\times4$ micro-tiles, 16 FMAs per 8 shared-memory reads instead of 1 per 2. The chapter's kernel uses a $64\times64$ block tile, $16\times16$ threads, $4\times4$ micro-tiles, and $K$-chunks of 16, with $A$'s tile stored transposed in shared memory so that each thread's $T_M$ values are contiguous:

```cpp
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
// inner loop of sgemm_regblock (full kernel in Appendix B)
for (int k = 0; k < BK; ++k) {
  for (int i = 0; i < TM; ++i) a_reg[i] = As[k][ty * TM + i];
  for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][tx * TN + j];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] += a_reg[i] * b_reg[j];   // TM*TN FMAs per TM+TN loads
}
```

Measured on $1024^3$: naive 2.2 TFLOP/s (the L1 and L2 caches already capture much of the reuse at this size, so the naive kernel is far better than its theoretical traffic suggests), tiled 2.5 TFLOP/s, register-blocked 6.9 TFLOP/s, about 19% of the 35.6 TFLOP/s FP32 peak. On the same GPU, cuBLAS (called through PyTorch, with TF32 disabled) reached 18.4 TFLOP/s at $1024^3$ and 21.8 TFLOP/s at $4096^3$, 52% and 61% of the FP32 peak; production SGEMM gets there with larger micro-tiles (8×8), double-buffered shared memory so loads of the next tile overlap computation of the current one, vectorized 128-bit loads, swizzled layouts free of bank conflicts, and warp-level tiling that matches the hardware. The progression from naive to production follows the same idea at every level of the memory hierarchy: move data once to the faster level and reuse it as many times as possible.

**Library first.** For standard matrix multiplications, use cuBLAS or cuBLASLt (through PyTorch); write custom GEMM kernels only for fusion (an epilogue applying bias, activation, or quantization), unusual data types, or research. Matrix dimensions that are multiples of 64 or 128 (and of 8 or 16 for tensor cores) let libraries use their best kernels; padding a vocabulary of 50,257 to 50,304 measurably speeds the output projection. Skinny matrix multiplications (one dimension small, as in decode with batch 1) are memory-bound and use different kernels (GEMV or split-K).

### Tensor cores

Tensor cores perform small matrix multiply-accumulate operations on tiles in one instruction: on Ampere, a warp computes $D=AB+C$ for $16\times16\times16$ tiles (among other shapes) with fp16 or bf16 inputs and fp32 accumulation, at many times the throughput of FP32 CUDA cores. The WMMA API exposes this at warp level: fragments are opaque register tiles owned collectively by the warp, loaded with `load_matrix_sync`, multiplied with `mma_sync`, and stored with `store_matrix_sync`:

```cpp
#include <mma.h>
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
```

This simple kernel, which loads directly from global memory without shared-memory staging, reached 12.6 TFLOP/s on $1024^3$, about twice the register-blocked FP32 kernel; staging through shared memory, double buffering, and larger warp tiles bring production kernels much closer to the tensor-core peak. Its maximum error against the FP64 reference was 0.045 on outputs of typical magnitude $\sqrt{1024}=32$, a relative error of about $10^{-3}$, consistent with rounding the inputs to fp16 (unit roundoff $2^{-11}\approx4.9\times10^{-4}$, Chapter 6), not with the fp32 accumulation. The early return is legal because whole warps exit together; WMMA operations require all 32 lanes. Lower-level `mma.sync` PTX instructions (Ampere) and asynchronous warp-group `wgmma` instructions (Hopper) give more control and are what CUTLASS and FlashAttention use.

## Streams, transfers, and asynchrony

### Streams and events

A stream is a queue of operations (kernel launches, memory copies) executed in order. Operations in different streams may run concurrently, subject to resources. Overlapping requires independence: a kernel that consumes the result of a copy must follow it in the same stream or wait on an event recorded after it. Events (`cudaEventRecord`) mark points in a stream; `cudaStreamWaitEvent` makes one stream wait for an event in another; `cudaEventElapsedTime` measures elapsed device time between two events, the correct way to time kernels (host timers measure launch overhead plus queueing unless the device is synchronized). The legacy default stream synchronizes with other streams; per-thread default streams avoid that.

### Host-device transfers

`cudaMemcpy` from pageable host memory is synchronous and staged through a pinned buffer by the driver. Pinned (page-locked) host memory, allocated with `cudaMallocHost`, allows true asynchronous transfers with `cudaMemcpyAsync` that overlap with computation in other streams, and reaches higher PCIe bandwidth; PyTorch's `pin_memory=True` in data loaders and `tensor.to(device, non_blocking=True)` use this. A typical pipeline triple-buffers: while batch $i$ computes, batch $i+1$ is copied to the device and batch $i+2$ is prepared on the host. Pinned memory is a scarce system resource; allocating too much degrades the host.

**Synchronization points.** Some operations silently synchronize the host with the device and stall the pipeline: copying a tensor to the host (`.item()`, `.cpu()`, printing a GPU tensor), `cudaMemcpy` without `Async`, allocations in some allocators, and data-dependent control flow on device values. In training loops, a stray `loss.item()` every step forces the CPU to wait for the GPU, removing the CPU's lead in queueing work.

**Unified and managed memory.** Unified virtual addressing gives host and device allocations distinct addresses in one space. Managed memory (`cudaMallocManaged`) migrates pages on demand between host and device, simplifying code but incurring page faults and migration costs unless prefetched (`cudaMemPrefetchAsync`); it does not make access latency uniform.

**Allocation.** `cudaMalloc` and `cudaFree` are expensive and synchronizing; frameworks use caching allocators that keep freed blocks for reuse. PyTorch's caching allocator can fragment memory, which shows as "reserved but unallocated" memory in `torch.cuda.memory_summary()`; expandable segments and stream-ordered allocation (`cudaMallocAsync`) reduce fragmentation. Memory freed in one stream while another stream still uses it must be protected by events (`record_stream` in PyTorch).

### CUDA graphs

Each kernel launch costs a few microseconds of CPU time. When kernels are small, as in decode steps of LLM inference with tens of small kernels per layer, the CPU cannot launch them fast enough and the GPU idles between kernels. A CUDA graph captures a sequence of launches and copies once (stream capture) and replays the whole sequence with one launch call, removing per-kernel CPU overhead. Graphs require static shapes, addresses, and control flow: memory addresses are baked into the graph, so inputs must be copied into fixed buffers, and dynamic shapes require one graph per shape (inference servers capture graphs for a set of batch sizes and pad to the nearest). Training graphs are harder because of dynamic control flow, memory allocation, and CPU-GPU synchronization in optimizers and loss scaling; `torch.compile(mode="reduce-overhead")` uses graphs where possible.

## Errors, sanitizers, and validation

Every CUDA API call returns an error code that must be checked; kernel launches report configuration errors through `cudaGetLastError()` and execution errors (illegal address, misaligned access, assertion) asynchronously at a later synchronizing call, often far from the cause. During debugging, `CUDA_LAUNCH_BLOCKING=1` makes launches synchronous so errors are reported at the offending launch. After an execution error the context is usually corrupted and the process must restart.

`compute-sanitizer` checks correctness dynamically: `memcheck` detects out-of-bounds and misaligned accesses and leaks, `racecheck` detects shared-memory data races, `initcheck` detects reads of uninitialized global memory, and `synccheck` detects illegal barrier use (such as divergent `__syncthreads()`). They slow execution by one to two orders of magnitude, so they run on small inputs in tests. The chapter's kernels passed `memcheck` and `racecheck` with zero errors.

**Validation evidence.** A kernel claim should state which of these were established: compiled for a stated architecture; executed on a stated device; compared with a high-precision reference on a stated set of shapes, including edge cases (sizes not divisible by tile sizes, size 1, empty, maximum sizes approaching index limits); passed sanitizers; and benchmarked under stated conditions (warm-up runs, multiple repetitions, clock state, concurrent load). For host wall-clock timing, synchronize once before starting the timer and again after the measured launches. Synchronizing only after the work can charge previously queued kernels to this interval. Events in the same stream can time device execution independently of host queue time. Compilation confirms that a toolchain accepts the code. Functional and timing evidence come from execution. Tolerances must follow from an error model: a dot product of length $K$ in fp32 has rounding error of order $K\thinspace u\thinspace \sum|a_ib_i|$ in the worst case and $\sqrt K\thinspace u$ typically; fp16 inputs dominate the error of tensor-core results.

## Profiling

**Nsight Systems** profiles the whole application timeline: CPU threads, CUDA API calls, kernel launches, memory copies, NCCL communication, and NVTX ranges marked by the application. It answers system-level questions: is the GPU idle between kernels, are copies overlapped with computation, is the CPU or data loader the bottleneck, where are synchronization points. **Nsight Compute** profiles individual kernels in detail: achieved occupancy, memory throughput at each level, cache hit rates, warp stall reasons, instruction mix, bank conflicts, and a roofline chart. It replays kernels many times to collect counters, so its timings are perturbed and it should be used for analysis, not wall-clock measurement. The PyTorch profiler integrates both views at the operator level and exports traces.

A defensible optimization workflow: measure end to end first; profile the timeline to find where time goes; choose the largest consumer; classify it with the roofline (memory-bound, compute-bound, or latency/launch-bound); change one thing; verify correctness against the reference; re-measure with warm-up and repeated runs, reporting variability; and stop when the kernel is near its roofline bound or no longer matters by Amdahl's law. The bad workflow optimizes kernels chosen by intuition, measures without warm-up or synchronization, compares runs on different shapes, and claims speedups from single runs.

Common profile signatures: many tiny kernels with gaps between them (launch-bound: fuse kernels or use CUDA graphs); a memory-bound elementwise kernel at low bandwidth (uncoalesced access, insufficient parallelism, or lack of vectorization); a GEMM below expected tensor-core throughput (unfavourable shapes, wrong data type, or misaligned dimensions); high L1 hit rate on a kernel that is still slow (hit rate is not throughput: a kernel can hit in cache and still stall on bank conflicts or instruction issue).

## Performance theory in depth

The earlier sections state the rules of GPU performance; this part derives them. It builds the cost models a performance engineer is expected to reconstruct at a whiteboard: where peak rates come from, why bandwidth needs concurrency, what the roofline looks like when every level of the memory hierarchy has its own ceiling, the lower bound that limits every schedule of matrix multiplication, how tiles map onto waves of thread blocks, and how coalescing and bank conflicts reduce to counting. The laboratory at the end of the next section checks each derivation on the CPU. Hardware figures are datasheet or paper values used for arithmetic and are attributed; nothing in these sections was measured on a GPU.

### Peak rates are products of per-SM rates

A datasheet peak is a product of four numbers: the number of SMs, the number of units of one kind per SM, the operations each unit completes per clock, and the clock frequency. The A100 has 108 SMs with four tensor cores each; each tensor core completes 256 FP16 fused multiply-adds per clock, and the boost clock is 1.41 GHz, so the dense FP16 peak is $108\times4\times256\times2\times1.41\times10^9=311.9$ TFLOP/s, the published 312. The same SMs have 64 FP32 lanes each, giving $108\times64\times2\times1.41\times10^9=19.5$ TFLOP/s of non-tensor FP32.

The decomposition matters for three reasons. It shows that a peak assumes every SM busy at the boost clock, so a kernel that occupies 100 of 108 SMs, or runs at a power-limited clock, has a lower ceiling before any inefficiency of its own. It gives ceilings that datasheets do not print, such as the rate of special-function instructions: the CUDA programming guide gives 16 such operations per SM per clock, and the FlashAttention-3 authors multiply by 132 SMs and 1,830 MHz to obtain 3.9 Tops/s on the H100 SXM5, against 989 TFLOP/s of dense FP16 matrix multiplication (Shah et al., 2024). And it exposes ratios between units, which change across generations faster than any single number: on the B200, the FlashAttention-4 authors derive 8,192 BF16 tensor-core operations per SM per clock, twice Hopper's 4,096, from 2.25 PFLOP/s, 148 SMs and 1,850 MHz, while the multi-function unit still completes 16 exponentials per SM per clock (Zadouri et al., 2026). The consequences for attention are derived in the next section.

### Little's law as a model of achieved bandwidth

Little's law states that, for any stable system, the long-run average number of items in it equals their arrival rate times the average time each spends in it. Applied to memory, the items are bytes requested and not yet returned. If a kernel keeps $c$ bytes in flight on average and a request takes $R$ seconds from issue to return, the achieved bandwidth is $X=c/R$. The response time is at least the unloaded latency $L$, and the achieved bandwidth cannot exceed the peak $B$, so

```math
X\le\min\Big(B,\ \frac cL\Big).
```

The bound has two regimes. Below $c^\ast=BL$ bytes in flight the kernel is concurrency-limited: bandwidth grows linearly with $c$, and coalescing or cache tuning cannot help, because the memory system is idle waiting for requests. Above $c^\ast$ requests queue, and the excess concurrency appears as longer response time rather than more bandwidth, $R=c/B>L$. The concurrency is a product of three factors under the programmer's control,

```math
c=(\text{resident warps})\times(\text{independent requests per warp})\times(\text{bytes per request}),
```

which is why thread-level parallelism (more warps), instruction-level parallelism (more independent loads per warp before their results are used) and wider accesses (16-byte vector loads instead of 4-byte loads) are interchangeable ways of hiding latency (Volkov, 2010).

The laboratory simulates a first-in, first-out memory pipe of 2 TB/s with an assumed unloaded latency of 600 ns, so $c^\ast=1.2$ MB, and warps that issue their requests, wait for all of them, and issue again. With one 128-byte request per warp, 2,048 warps reach 437 GB/s, exactly $c/L$, and 8,192 warps reach 1,747 GB/s. Then 2,048 warps with four independent requests each, and 2,048 warps with one 512-byte request each, reach the same 1,747 GB/s, so the three factors trade one for one. With 8.4 MB in flight the pipe saturates at 2,000 GB/s and the mean time a request spends in the system rises from 600 ns to 4,194 ns, which is $c/B$: the extra concurrency turns into queueing. The arithmetic also shows how much concurrency a modern GPU needs. An A100 holds at most $108\times64=6{,}912$ resident warps; at one 128-byte request each that is 0.88 MB, below the 1.2 MB of this model, so a streaming kernel built from scalar 4-byte loads with no instruction-level parallelism cannot saturate HBM even at full occupancy, while the same kernel with `float4` loads can. The 600 ns latency is an assumption of the order reported by microbenchmark studies, not a measured value for a device, and the model omits caches and DRAM page effects. It is the first-order model behind the advice of the occupancy section.

### The hierarchical roofline and the size of a GEMM tile

The roofline of the earlier section has one memory ceiling. Every level of the hierarchy has its own: operands pass from DRAM through L2 into shared memory and from shared memory into registers, each path with its own bandwidth, and the kernel needs enough arithmetic intensity relative to each level's traffic. Writing $I_\ell$ for the FLOPs per byte moved at level $\ell$ and $B_\ell$ for that level's bandwidth, the attainable rate is

```math
F\le\min\big(P,\ I_{\mathrm{DRAM}}B_{\mathrm{DRAM}},\ I_{\mathrm{L2}}B_{\mathrm{L2}},\ I_{\mathrm{smem}}B_{\mathrm{smem}}\big).
```

Different levels bind for different kernels, and the tile sizes of a matrix multiplication are set by these ceilings.

*Shared memory to registers.* An SM's shared memory has 32 banks of 4 bytes and delivers at most 128 bytes per clock, which on the A100 is $108\times128\times1.41\times10^9=19.5$ TB/s. Against the 312 TFLOP/s tensor-core peak the ridge point is 16 FLOP/byte. A warp computing a $W_m\times W_n$ output tile with BF16 operands reads $2(W_m+W_n)$ bytes from shared memory per step of $k$ and performs $2W_mW_n$ FLOPs, an intensity of $W_mW_n/(W_m+W_n)$. A $32\times32$ warp tile reaches 16, exactly the ridge, and a $64\times64$ tile reaches 32. The accumulators of a $64\times64$ tile are 4,096 FP32 values, 128 registers per thread of the warp, so reaching the shared-memory ridge costs registers and occupancy: this is the quantitative reason high-performance GEMMs run at low occupancy. The ridge also moves with each generation, because tensor throughput per SM has doubled twice while shared-memory bandwidth per SM has stayed at 128 bytes per clock: about 2,049 FLOP per clock per SM on the A100, 4,096 on the H100 and 8,192 on the B200 give shared-memory ridges of 16, 32 and 64 FLOP/byte. A tile that was comfortably compute-bound on Ampere is shared-memory-bound on Blackwell, which is one motivation for Blackwell's larger MMA tiles and for reading one operand from tensor memory (next section).

*DRAM and L2 to shared memory.* A thread block computing a $B_M\times B_N$ tile loads $(B_M+B_N)B_K$ BF16 operand elements per step of $B_K$ and performs $2B_MB_NB_K$ FLOPs, an intensity of $B_MB_N/(B_M+B_N)$ FLOP/byte. A $128\times128$ tile gives 64, below the A100's DRAM ridge of $312/2.04\approx153$. Taken alone, a $128\times128$ tile would be memory-bound. It is not in practice, because tiles running at the same time share operands through L2: tiles in the same row of the output read the same panel of $A$, and tiles in the same column the same panel of $B$. If the $S$ tiles of one wave (one per SM) cover $R$ distinct row panels and $C$ distinct column panels, and each panel slice is read from DRAM once per wave, the wave's DRAM intensity is

```math
I_{\mathrm{wave}}=\frac{S\cdot B_MB_N}{RB_M+CB_N}=\frac{128\thinspace S}{R+C}\quad(B_M=B_N=128),
```

which is largest when $R+C$ is smallest, about $2\sqrt S$, that is, when the tiles of a wave form a square. The laboratory evaluates this for 108 SMs. Launching tiles in row-major order over a $64\times64$ grid of tiles, the first wave covers 2 row panels and 64 column panels, an intensity of 209 FLOP/byte; over a $64\times256$ grid (a wide output) it covers 1 and 108, only 127, below the ridge; the grouped order of Triton's matrix-multiplication tutorial and CUTLASS's threadblock swizzle, column-major within groups of 8 row panels, covers 8 and 14 and reaches 628. The launch order of tiles is part of the algorithm: it decides whether the DRAM ceiling binds. The model assumes that L2 keeps a panel slice while all tiles of a wave consume it, which holds when the tiles advance through $K$ at similar rates, and it ignores the L2 bandwidth ceiling.

### The I/O lower bound for matrix multiplication

Tiling divides traffic by the tile size, and a larger fast memory allows a larger tile. The question an expert should be able to answer is whether a cleverer schedule could do better. The answer is a lower bound that every schedule of the classical algorithm obeys.

The model is Hong and Kung's red–blue pebble game (1981): a fast memory of $M$ words, an unbounded slow memory, and a computation that operates only on values in fast memory; moving one word between the memories costs one unit of I/O. The computation is classical matrix multiplication $C=AB$ of $n\times n$ matrices: the $n^3$ products $a_{ik}b_{kj}$ are summed into the $c_{ij}$ in any order. Algorithms such as Strassen's compute different intermediate values and are outside the model.

*A counting bound.* Divide the execution into consecutive segments that each contain exactly $M$ I/O operations, except possibly the last. An entry of $A$ used during a segment is either in fast memory when the segment starts or loaded during it, so a segment uses at most $2M$ distinct entries of $A$, and likewise of $B$. A partial sum $c_{ij}$ updated during the segment is either resident at its start, or created during it and then either still resident at its end or stored, so at most $2M$ entries of $C$ are touched as well (partial sums that are evicted and reloaded need one more step of the argument, which the standard proof supplies; Irony, Toledo and Tiskin, 2004). Identify each multiply-add with the lattice point $(i,j,k)$. The set $V$ of points executed in the segment projects onto the $(i,k)$, $(k,j)$ and $(i,j)$ planes into subsets of the entries of $A$, $B$ and $C$ that it used. The discrete Loomis–Whitney inequality says that every finite set of lattice points in three dimensions satisfies

```math
|V|^2\le|\pi_{ik}(V)|\thinspace|\pi_{kj}(V)|\thinspace|\pi_{ij}(V)|,
```

so a segment performs at most $(2M)^{3/2}$ multiply-adds. All $n^3$ must be performed, so there are at least $n^3/(2M)^{3/2}$ segments, all but the last with $M$ I/O operations, and

```math
Q\ \ge\ M\Big(\frac{n^3}{(2M)^{3/2}}-1\Big)=\frac{n^3}{2\sqrt2\thinspace\sqrt M}-M.
```

The argument uses nothing about the order of operations, so no tiling, recursion or reordering of the classical algorithm can beat $\Omega(n^3/\sqrt M)$ transfers.

*Attainability and the constant.* The square-tile schedule keeps a $b\times b$ block of $C$ in fast memory and, for each $k$, loads a column of $b$ entries of $A$ and a row of $b$ entries of $B$. It needs $b^2+2b\le M$ words, performs $2n^3/b$ loads and $n^2$ stores, and therefore achieves $2n^3/\sqrt M$ to leading order. Kwasniewski et al. (2019) proved that this is tight: their Theorem 1 states that any schedule needs at least $2mnk/\sqrt M+mn$ I/O operations for an $m\times k$ by $k\times n$ product whose three matrices are each larger than the fast memory (improving the additive term of a bound by Smith and van de Geijn, 2017), and their parallel version gives a per-processor communication of order $mnk/(p\sqrt M)$ for $p$ processors with $M$ words each. The leading term should be read as applying when all three dimensions are at least of order $\sqrt M$. If the inner dimension $k$ is smaller, a block of about $M/k$ rows of $A$ can stay resident while every column of $B$ streams past it, each output is completed in one pass, and the loads fall to $mk+mnk^2/M$, below $2mnk/\sqrt M$ whenever $k<2\sqrt M$; Chapter 39 shows that this is exactly the regime of attention, where $k$ is the head dimension. A rectangular $b_1\times b_2$ tile loads $n^3(1/b_1+1/b_2)$ words, which for a fixed area $b_1b_2$ is smallest when $b_1=b_2$: the square tile is optimal for the same reason as the square wave of the previous subsection.

The laboratory executes tiled schedules against a fast memory of exactly $M$ words that raises an error on overflow, checks the computed product, and counts transfers. For $n=48$, a $12\times12$ tile with $M=168$ performs 20,736 I/O operations against the bound $2n^3/\sqrt M+n^2=19{,}369$, a ratio of 1.071 that falls toward 1 as the tile grows (1.214 for $4\times4$, 1.108 for $8\times8$), while rectangular tiles of similar area do worse (1.394 for $4\times16$, 2.220 for $2\times24$). The gap for small tiles comes from the $2b$ words that hold the operand slices. The Loomis–Whitney inequality is checked on random lattice sets.

On a GPU the bound applies at each level of the hierarchy. Applied to each SM's share of the products with $M$ equal to the H100's 228 KB of shared memory per SM ($\sqrt M\approx342$ BF16 elements), it says that the traffic into shared memory of a $4096^3$ BF16 product is at least 0.80 GB, eight times the 0.10 GB of reading $A$ and $B$ and writing $C$ once. That traffic is served by L2, whose 50 MB holds a substantial fraction of the operands, so the DRAM traffic of a well-ordered GEMM approaches the compulsory minimum while the L2-to-shared-memory traffic sits near the pebble-game bound. Chapter 39 uses the same argument for FlashAttention.

### Work decomposition: waves, split-K and Stream-K

A GEMM kernel with $B_M\times B_N$ output tiles launches $T=\lceil M/B_M\rceil\lceil N/B_N\rceil$ thread blocks. With $P$ SMs each running one block at a time, which is typical for large tensor-core tiles, the blocks run in $\lceil T/P\rceil$ waves, and wave quantisation alone limits the utilisation to

```math
U_{\mathrm{wave}}=\frac{T}{P\lceil T/P\rceil}.
```

Tile quantisation multiplies in the fraction of the launched tiles' area that lies inside the matrix, $MN/(\lceil M/B_M\rceil B_M\lceil N/B_N\rceil B_N)$. On 132 SMs with $128\times128$ tiles the laboratory gives $U_{\mathrm{wave}}=0.485$ for $M=N=1024$ (64 tiles: half the SMs idle), 0.545 for 1,536 (144 tiles: one full wave and 12 blocks in a second), 0.640 for 1,664, and 0.970 for 2,048 and 4,096. The losses are large precisely for the moderate shapes of small batches and narrow layers.

Two remedies change the unit of work. *Split-K* divides the inner dimension into $S$ slices, launching $ST$ blocks that each compute a partial tile, followed by a reduction of the $S$ partial results of each output; it fills the machine when $T$ is small, at the cost of $S$ times the output traffic in FP32 partial sums plus the reduction. *Stream-K* (Osama et al., 2023) treats the work as $W=T\lceil K/B_K\rceil$ inner-loop iterations and gives each SM an equal contiguous range of them. A range can start in the middle of one tile and end in the middle of another; tiles split between SMs are completed by a fix-up step that adds the partial accumulators. Before fix-up its utilisation is $W/(P\lceil W/P\rceil)$, which for $K=4096$ and $B_K=64$ ($W=64T$) is 0.970 at $M=N=1024$, 0.997 at 1,536 and 0.999 at 1,664 in the laboratory. The fix-up costs at most a bounded number of partial-tile exchanges per SM, so Stream-K trades a small fixed overhead for the quantisation tail. Persistent kernels, which launch one block per SM and loop over work items handed out by a tile scheduler, are the general form of the idea, and they are how Hopper and Blackwell GEMM and attention kernels schedule work.

### Coalescing and bank conflicts as counting problems

*Sectors.* The memory system serves a warp's load in 32-byte sectors. If lane $\ell$ accesses the bytes $[a_\ell,a_\ell+w)$, the number of sectors is the number of distinct values of $\lfloor x/32\rfloor$ over all accessed bytes $x$, and the transaction efficiency is $32w$ divided by 32 times the number of sectors. For 4-byte elements at a stride of $s$ elements from an aligned base, the 32 lanes span $124s+4$ bytes; for $s\le8$ the spacing is at most one sector, every sector in the span is touched, and the warp needs $\lceil(124s+4)/32\rceil$ sectors, while for $s\ge8$ every lane has its own sector. The efficiency therefore falls to $1/8$ already at a stride of 8 floats (32 bytes), and the coarser statement earlier in the chapter, about strides of 32 floats or more, is not the threshold. The laboratory's counter gives 4 sectors (100%) at unit stride, 5 (80%) when the base is offset by one float, 8 (50%) at stride 2, 32 (12.5%) at stride 8 and beyond, 12 (33.3%) for the `.x` field of a 12-byte structure, and 16 sectors at 100% efficiency for `float4` loads, which move four times the bytes in one instruction.

*Banks.* A warp's shared-memory access needs as many passes as the largest number of distinct words that fall in one bank. Padding a $32\times32$ float tile to rows of 33 words removes the column-read conflict, as shown earlier, at the cost of 32 unused words and of a layout whose row stride is no longer a power of two. The alternative used by CUTLASS and by the TMA hardware is a swizzle: store element $(r,c)$ at word $32r+(c\oplus r)$, where $\oplus$ is the bitwise exclusive or of the 5-bit indices. For a fixed row $r$, the map $c\mapsto c\oplus r$ is a bijection of $\lbrace0,\dots,31\rbrace$, so a row read touches 32 distinct banks; for a fixed column $c$, the map $r\mapsto c\oplus r$ is also a bijection, so a column read touches 32 distinct banks as well; and the tile occupies exactly $32\times32$ words, so nothing is wasted. The same construction works on 16-byte chunks, the granularity at which tensor-core operand tiles are stored: a 128-byte row holds 8 chunks, and a matrix load in which 8 lanes read chunk $j$ of 8 consecutive rows hits the same four banks 8 times unless the chunk index is stored as $j\oplus(r\bmod8)$. The laboratory counts a 32-way conflict for column reads of the unpadded tile and none for the padded or swizzled ones; for 16-byte chunks, under a model in which one phase serves 8 lanes, it counts an 8-way conflict without the swizzle and none with it. The phase model for wide accesses follows the CUDA programming guide's description; the phase structure of a particular instruction should be checked in its documentation.

## Hopper and Blackwell: asynchronous execution

Features beyond the classic SIMT model require checking the device's compute capability and toolkit version; compute capability identifies supported features, not performance. The features of Hopper (compute capability 9.0) and Blackwell (10.x) change how fast kernels are structured, not only how fast they run: data movement and tensor-core work become asynchronous operations issued by a few threads, and the kernel becomes a set of cooperating pipelines rather than a loop executed in lockstep.

### Asynchronous copies, transaction barriers and multistage pipelines

Ampere's `cp.async` copies global memory directly into shared memory without passing through registers, so loads of the next tile overlap computation on the current one. Hopper's Tensor Memory Accelerator (TMA) goes further: a single thread issues a bulk copy of a multidimensional tile described by a tensor map (base address, shape, strides, box size and swizzle mode), the hardware generates the addresses and fills out-of-bounds elements with zeros, and completion is signalled on an *mbarrier*, a shared-memory barrier object that counts both arriving threads and expected bytes (its transaction count). Thread-block clusters group blocks scheduled on nearby SMs, which can read each other's shared memory (distributed shared memory) and receive the same TMA load by multicast.

A multistage software pipeline keeps $s$ buffers in shared memory with a *full* and an *empty* barrier for each. The producer waits until stage $j\bmod s$ is empty, issues the TMA load for iteration $j$ with the stage's expected byte count, and moves on; a consumer waits until the full barrier of stage $j\bmod s$ completes its phase, computes on the stage, and arrives on its empty barrier to release it. This is the bounded-buffer producer–consumer protocol, and its two invariants are the kernel's correctness argument: the producer never overwrites a stage that a consumer has not released, and a consumer never reads a stage whose bytes have not all arrived. The number of stages follows from Little's law. If a load takes $L$ cycles and computing one stage takes $t_c$ cycles, the load for iteration $j+s-1$, issued when iteration $j$ starts, must be complete $(s-1)t_c$ cycles later, so

```math
s\ \ge\ 1+\Big\lceil\frac L{t_c}\Big\rceil .
```

A $128\times128\times64$ BF16 step on an H100 SM performs $2\cdot128\cdot128\cdot64$ FLOPs at 4,096 FLOP per clock, $t_c=512$ cycles. For assumed load latencies of 600 and 1,000 cycles the formula gives 3 stages and 96 KB of shared memory, and for 1,500 cycles 4 stages and 128 KB, within the 228 KB per SM. The formula gives the minimum; production kernels choose the stage count from the shared memory left after the epilogue's needs, often more than this minimum, because latency varies under load.

### Warp specialisation and register reallocation

In a warp-specialised kernel the warps of a block take fixed roles: producer warps only issue TMA loads, and consumer warpgroups (groups of four warps) only issue tensor-core instructions and the arithmetic around them. Separating the roles removes the need to interleave loads and math in one instruction stream, which compilers schedule poorly. Since a TMA load needs a single thread, the producer needs few registers, and Hopper's `setmaxnreg` lets the producer warpgroup release registers to the consumers, which hold the accumulators (Shah et al., 2024). FlashAttention-3 adds *ping-pong* scheduling between two consumer warpgroups, synchronised by named barriers, so that one warpgroup computes its softmax while the other runs its matrix multiplications, and *intra-warpgroup* overlap, in which the softmax of one iteration is computed while the asynchronous GEMMs of the next are in flight. Chapter 39 derives why attention needs these overlaps.

### Asynchronous tensor-core instructions

Hopper's `wgmma.mma_async` is issued by a warpgroup of 128 threads for an $M=64$ tile per warpgroup; operand $B$ is read from shared memory through a descriptor, operand $A$ from registers or shared memory, and the FP32 accumulators live in the warpgroup's registers. The instruction is asynchronous: a warpgroup issues several and then waits for a group of them to complete, which is what allows the GEMM of one tile to overlap other work. Blackwell's tensor-core instructions (`tcgen05` in the PTX documentation) are issued by a single thread and write their accumulators to *tensor memory*, a 256 KB on-chip memory per SM dedicated to tensor-core results, allocated in 32-column granules of 16 KB; the basic MMA tile per block doubles to $128\times128$ from Hopper's $64\times128$ (Zadouri et al., 2026). Accumulators in tensor memory no longer occupy registers, which removes the register-pressure limit on tile size that the previous section derived. In the *2-CTA* mode, two blocks on a pair of SMs in a cluster compute one larger tile cooperatively, each staging half of operand $B$, which halves the shared-memory traffic for $B$ per SM. Block-scaled variants consume a scale factor for every 32 (MX formats) or 16 (NVFP4) elements along $K$ in hardware (Chapter 40 treats the numerics). The instruction descriptions above are summarised from NVIDIA's PTX documentation and the FlashAttention-3 and -4 papers; their exact shapes and constraints change between architectures and should be checked for the target.

### Asymmetric scaling: why the exponential and shared memory become bottlenecks

Attention's forward pass performs, for each query–key score, $2d$ FLOPs in $QK^\top$ and $2d$ in $PV$ on the tensor cores, and one exponential in the softmax on the multi-function unit. The time of the exponentials relative to the matrix multiplications is therefore

```math
\frac{T_{\exp}}{T_{\mathrm{mm}}}=\frac{R_{\mathrm{mm}}}{4d\thinspace R_{\exp}},
```

with $R_{\mathrm{mm}}$ and $R_{\exp}$ the two peak rates. With the H100 figures above ($989$ TFLOP/s and 3.86 Tops/s) this is 0.50 for head dimension $d=128$, the "50% of the cycle" of the FlashAttention-3 paper, and 1.00 for $d=64$. With the B200 figures (2,243 TFLOP/s and 4.38 Tops/s) it is 1.00 for $d=128$ and 2.00 for $d=64$: on Blackwell, unless the exponentials overlap the matrix multiplications completely or are computed elsewhere, they take as long as both GEMMs. Shared memory has the same problem, as the shared-memory ridge doubling from 32 to 64 FLOP/byte showed. These two ratios, not the tensor-core peak, set the design of Blackwell attention kernels: FlashAttention-4 evaluates part of the exponentials with a polynomial on the FMA units, skips most online-softmax rescalings, keeps intermediate results in tensor memory and uses the 2-CTA mode to cut shared-memory traffic (Chapter 39). The B300 is reported to double the exponential rate to 32 per SM per clock (Zadouri et al., 2026), which shows that the ratio is a design choice of each generation, not a constant.

### Research state, 2024–2026

Kernels for Hopper and Blackwell are increasingly written with tile-level abstractions rather than raw CUDA C++. CUTLASS 3 and its CuTe layout algebra describe tensors, thread mappings and copy atoms as composable layouts (Chapter 39); the CuTe DSL embeds the same model in Python, and FlashAttention-4 is implemented in it with compile times reported to be 20 to 30 times shorter than with C++ templates (Zadouri et al., 2026). ThunderKittens (Spector et al., 2024) builds kernels from a small set of tile types mapped to warps, warpgroups and blocks, and Triton exposes some Hopper and Blackwell features through its compiler (Chapter 39). Microbenchmark studies of Hopper (Luo et al., 2024) and Blackwell (Jarmusch et al., 2025) measure latencies and throughputs that datasheets omit; they are the source to consult before trusting a number such as the 600-cycle latency assumed above. The open problem these efforts share is portability: each generation changes the ratios between units, and kernels tuned to one balance lose much of their efficiency on the next.

### Laboratory: performance models, lower bounds and layouts

The checks below run on the CPU in about a second. They evaluate the peak-rate products, simulate a memory pipe to test Little's law, compute the hierarchical-roofline intensities and the effect of tile ordering, execute tiled matrix-multiplication schedules against a bounded fast memory and compare their I/O with the lower bound, compute wave and Stream-K utilisations, count sectors and bank conflicts, and evaluate the pipeline-stage formula. They test the mathematics of the cost models; they do not measure a GPU.

```python
# Checks for the performance-theory sections. CPU only: cost models, counting arguments and simulations;
# no GPU is used and no hardware throughput is measured here.
import heapq, math
import numpy as np
g38_rng = np.random.default_rng(3801)

# 1. Peak rates from per-SM rates (datasheet and paper figures, not measurements).
g38_a100_tc = 108 * 4 * 256 * 2 * 1.41e9          # SMs x tensor cores x FP16 FMA/clock x 2 FLOP x clock
g38_a100_fp32 = 108 * 64 * 2 * 1.41e9             # SMs x FP32 lanes x 2 FLOP x clock
print(f"1. A100 dense FP16 tensor peak {g38_a100_tc / 1e12:.1f} TFLOP/s, FP32 peak {g38_a100_fp32 / 1e12:.1f} TFLOP/s")
g38_chips = {"H100": (989e12, 16 * 132 * 1.83e9), "B200": (8192 * 148 * 1.85e9, 16 * 148 * 1.85e9)}
for g38_name, (g38_mm, g38_ex) in g38_chips.items():
    for g38_d in (64, 128):
        g38_ratio = (1 / g38_ex) / (4 * g38_d / g38_mm)   # exp time / matmul time per attention score
        print(f"1. {g38_name}: matmul {g38_mm / 1e12:.0f} TFLOP/s, exp {g38_ex / 1e12:.2f} Tops/s; "
              f"head dim {g38_d}: exponential time = {g38_ratio:.2f} x matmul time")

# 2. Little's law: achieved bandwidth with W warps each keeping k independent requests in flight.
def g38_memsim(warps, k, req_bytes, bw, lat, rounds=40, stagger=True):
    """FIFO memory pipe of bandwidth bw (bytes/ns) and fixed latency lat (ns). Each warp issues k requests,
    waits for all of them, then issues the next k. Returns achieved bandwidth (bytes/ns) and the mean time
    a request spends in the system (ns), measured over the second half of the run."""
    starts = g38_rng.uniform(0, lat, warps) if stagger else np.zeros(warps)
    ready = [(float(t), w) for w, t in enumerate(starts)]; heapq.heapify(ready)
    pipe_free, issued, resp, t_half, bytes_half = 0.0, 0, [], None, 0
    while ready:
        t, w = heapq.heappop(ready)
        finish = t
        for _ in range(k):                           # requests enter the pipe in order of issue
            start = max(t, pipe_free); pipe_free = start + req_bytes / bw
            finish = max(finish, pipe_free + lat)
            if t_half is not None: resp.append(pipe_free + lat - t); bytes_half += req_bytes
        issued += 1
        if t_half is None and issued == warps * rounds // 2: t_half = finish
        if issued < warps * rounds: heapq.heappush(ready, (finish, w))
    return bytes_half / (pipe_free + lat - t_half), float(np.mean(resp))
g38_bw, g38_lat = 2000.0, 600.0                      # 2 TB/s = 2000 bytes/ns; 600 ns assumed latency
print(f"2. bytes in flight needed: {g38_bw * g38_lat / 1e6:.2f} MB")
for g38_w, g38_k, g38_b in ((2048, 1, 128), (8192, 1, 128), (2048, 4, 128), (2048, 1, 512), (4096, 4, 512)):
    g38_sim, g38_R = g38_memsim(g38_w, g38_k, g38_b, g38_bw, g38_lat)
    g38_pred = min(g38_bw, g38_w * g38_k * g38_b / g38_lat)
    print(f"2. warps {g38_w:5d}, {g38_k} x {g38_b:3d} B in flight: simulated {g38_sim:6.0f} B/ns, bound min(B, c/L) = {g38_pred:6.0f} B/ns, "
          f"mean time in system {g38_R:5.0f} ns")
# 3. Hierarchical roofline for an A100-class GPU: shared-memory and DRAM ceilings for a tiled GEMM.
g38_smem_bw = 108 * 128 * 1.41e9                       # 32 banks x 4 bytes per clock per SM
g38_dram_bw = 2.039e12
print(f"3. ridge vs shared memory {g38_a100_tc / g38_smem_bw:.1f} FLOP/B, vs DRAM {g38_a100_tc / g38_dram_bw:.0f} FLOP/B")
for g38_chip, g38_flop_clk in (("A100", 312e12 / 108 / 1.41e9), ("H100", 4096), ("B200", 8192)):
    print(f"3. {g38_chip}: tensor FLOP per clock per SM {g38_flop_clk:.0f}, shared-memory ridge {g38_flop_clk / 128:.0f} FLOP/B")
for g38_t in (16, 32, 64, 128):
    print(f"3. warp tile {g38_t}x{g38_t} (bf16 operands from shared memory): intensity {g38_t * g38_t / (2 * g38_t):.0f} FLOP/B")
def g38_wave_rows_cols(order, tiles_m, tiles_n, wave, group=8):
    ids = []
    if order == "row-major":
        ids = [(i, j) for i in range(tiles_m) for j in range(tiles_n)]
    else:                                              # grouped ("swizzled") rasterisation: column-major within row groups
        for g0 in range(0, tiles_m, group):
            ids += [(i, j) for j in range(tiles_n) for i in range(g0, min(g0 + group, tiles_m))]
    first = ids[:wave]
    return len({i for i, _ in first}), len({j for _, j in first})
for g38_order, g38_tm, g38_tn in (("row-major", 64, 64), ("row-major", 64, 256), ("grouped", 64, 256)):
    g38_R, g38_C = g38_wave_rows_cols(g38_order, g38_tm, g38_tn, 108)
    print(f"3. {g38_order:9s} order, {g38_tm}x{g38_tn} tiles of 128x128: first wave touches {g38_R} row panels and "
          f"{g38_C} column panels; DRAM intensity {108 * 128 / (g38_R + g38_C):.0f} FLOP/B (single tile alone: 64)")

# 4. I/O lower bound: Loomis-Whitney, and a two-level memory that executes tiled schedules and counts transfers.
for _ in range(3):
    g38_n = 12; g38_V = {tuple(x) for x in g38_rng.integers(0, g38_n, (int(g38_rng.integers(50, 900)), 3))}
    g38_pxy = {(a, b) for a, b, c in g38_V}; g38_pyz = {(b, c) for a, b, c in g38_V}; g38_pxz = {(a, c) for a, b, c in g38_V}
    print(f"4. Loomis-Whitney: |V|^2 = {len(g38_V) ** 2} <= |xy||yz||xz| = {len(g38_pxy) * len(g38_pyz) * len(g38_pxz)}")
class G38Fast:
    """Fast memory of M words; loads and stores are counted, capacity is enforced."""
    def __init__(s, M): s.M, s.mem, s.loads, s.stores = M, {}, 0, 0
    def load(s, key, val):
        if key not in s.mem:
            assert len(s.mem) < s.M, "fast memory overflow"; s.mem[key] = val; s.loads += 1
    def evict(s, key): s.mem.pop(key)
def g38_tiled(A, B, b1, b2, M):
    n = A.shape[0]; F = G38Fast(M); C = np.zeros((n, n))
    for i0 in range(0, n, b1):
        for j0 in range(0, n, b2):
            for i in range(i0, i0 + b1):
                for j in range(j0, j0 + b2): F.mem[("C", i, j)] = 0.0       # accumulators live in fast memory
            for k in range(n):
                for i in range(i0, i0 + b1): F.load(("A", i, k), A[i, k])
                for j in range(j0, j0 + b2): F.load(("B", k, j), B[k, j])
                for i in range(i0, i0 + b1):
                    for j in range(j0, j0 + b2): F.mem[("C", i, j)] += F.mem[("A", i, k)] * F.mem[("B", k, j)]
                for i in range(i0, i0 + b1): F.evict(("A", i, k))
                for j in range(j0, j0 + b2): F.evict(("B", k, j))
            for i in range(i0, i0 + b1):
                for j in range(j0, j0 + b2): C[i, j] = F.mem.pop(("C", i, j)); F.stores += 1
    return C, F.loads, F.stores
g38_n = 48; g38_A, g38_B = g38_rng.standard_normal((g38_n, g38_n)), g38_rng.standard_normal((g38_n, g38_n))
for g38_b1, g38_b2 in ((4, 4), (8, 8), (12, 12), (4, 16), (2, 24)):
    g38_M = g38_b1 * g38_b2 + g38_b1 + g38_b2
    g38_C, g38_ld, g38_st = g38_tiled(g38_A, g38_B, g38_b1, g38_b2, g38_M)
    assert np.allclose(g38_C, g38_A @ g38_B)
    g38_lb = 2 * g38_n ** 3 / math.sqrt(g38_M) + g38_n ** 2
    print(f"4. tile {g38_b1:2d}x{g38_b2:2d}, M={g38_M:3d}: loads {g38_ld:6d} (= n^3(1/b1+1/b2) = {g38_n ** 3 * (1 / g38_b1 + 1 / g38_b2):.0f}), "
          f"I/O {g38_ld + g38_st:6d} vs bound 2n^3/sqrt(M)+n^2 = {g38_lb:.0f} (ratio {(g38_ld + g38_st) / g38_lb:.3f})")
g38_Msm = 228 * 1024 / 2                                   # H100 shared memory per SM in bf16 elements
print(f"4. 4096^3 bf16 GEMM: traffic into shared memory >= 2n^3/sqrt(M) = {2 * 4096 ** 3 / math.sqrt(g38_Msm) * 2 / 1e9:.2f} GB "
      f"(sqrt(M) = {math.sqrt(g38_Msm):.0f}); reading A, B and writing C once = {3 * 4096 ** 2 * 2 / 1e9:.2f} GB")

# 5. Wave quantisation versus Stream-K on 132 SMs, 128x128 output tiles, K = 4096 in chunks of 64.
g38_sms, g38_iters = 132, 4096 // 64
for g38_mn in (1024, 1536, 1664, 2048, 4096):
    g38_T = math.ceil(g38_mn / 128) ** 2
    g38_dp = g38_T / (g38_sms * math.ceil(g38_T / g38_sms))
    g38_sk = g38_T * g38_iters / (g38_sms * math.ceil(g38_T * g38_iters / g38_sms))
    print(f"5. M=N={g38_mn}: {g38_T:4d} tiles, data-parallel utilisation {g38_dp:.3f}, Stream-K (before fix-up) {g38_sk:.3f}")

# 6. Coalescing: 32-byte sectors touched by one warp.
def g38_sectors(byte_addrs, width):
    return len({a // 32 for addr in byte_addrs for a in range(addr, addr + width, 32)} |
               {(addr + width - 1) // 32 for addr in byte_addrs})
g38_cases = {"float, stride 1": ([4 * l for l in range(32)], 4), "float, stride 1, offset 4 B": ([4 + 4 * l for l in range(32)], 4),
             "float, stride 2": ([8 * l for l in range(32)], 4), "float, stride 8": ([32 * l for l in range(32)], 4),
             "float, stride 32": ([128 * l for l in range(32)], 4), "AoS .x of 12-byte struct": ([12 * l for l in range(32)], 4),
             "float4 vector load": ([16 * l for l in range(32)], 16)}
assert g38_sectors([4 * lane for lane in range(32)], 4) == 4
assert g38_sectors([4 + 4 * lane for lane in range(32)], 4) == 5
for g38_case, (g38_addr, g38_wd) in g38_cases.items():
    g38_s = g38_sectors(g38_addr, g38_wd)
    print(f"6. {g38_case:27s}: {g38_s:2d} sectors, efficiency {32 * g38_wd / (32 * g38_s):.1%}")

# 7. Bank conflicts: padding and XOR swizzle on a 32x32 float tile; 16-byte chunks with an 8-row XOR swizzle.
def g38_degree(words):                                  # max number of distinct words in one bank
    per = {}
    for w in set(words): per.setdefault(w % 32, set()).add(w)
    return max(len(v) for v in per.values())
g38_layouts = {"row 32, no padding": lambda r, c: 32 * r + c, "row 33, padded": lambda r, c: 33 * r + c,
               "row 32, XOR swizzle": lambda r, c: 32 * r + (c ^ r)}
for g38_name, g38_f in g38_layouts.items():
    g38_col = max(g38_degree([g38_f(l, c) for l in range(32)]) for c in range(32))
    g38_row = max(g38_degree([g38_f(r, l) for l in range(32)]) for r in range(32))
    assert sorted(g38_f(r, c) for r in range(32) for c in range(32)) == sorted(set(g38_f(r, c) for r in range(32) for c in range(32)))
    print(f"7. {g38_name:20s}: column read {g38_col}-way, row read {g38_row}-way")
assert g38_degree([32 * row for row in range(32)]) == 32
assert g38_degree([33 * row for row in range(32)]) == 1
assert g38_degree([0] * 32) == 1  # Same word broadcast.

shape_a, shape_b = (8192, 4096, 4096), (64, 4096, 524288)
assert all(2 * m * k * n == 274_877_906_944 for m, k, n in (shape_a, shape_b))
assert [2 * (m*k + k*n + m*n) for m, k, n in (shape_a, shape_b)] == [167_772_160, 4_362_600_448]
def g38_chunk_degree(swizzle):                          # 8 lanes read 16-byte chunk j of rows 0..7 (one 128-byte phase)
    worst = 0
    for j in range(8):
        words = [32 * r + 4 * ((j ^ r) if swizzle else j) + q for r in range(8) for q in range(4)]
        worst = max(worst, g38_degree(words))
    return worst
print(f"7. 16-byte chunk column of a 128-byte-row bf16 tile: {g38_chunk_degree(False)}-way without swizzle, {g38_chunk_degree(True)}-way with chunk XOR row")

# 8. Pipeline stages needed to hide load latency behind one k-step of a 128x128x64 bf16 tile on an H100-class SM.
g38_kstep_clk = 2 * 128 * 128 * 64 / 4096                # FLOPs / (FLOP per clock per SM)
for g38_lat_clk in (600, 1000, 1500):
    g38_s = 1 + math.ceil(g38_lat_clk / g38_kstep_clk)
    print(f"8. latency {g38_lat_clk} clk, k-step {g38_kstep_clk:.0f} clk: {g38_s} stages, shared memory {g38_s * (128 + 128) * 64 * 2 / 1024:.0f} KB")
```

## Embeddings and other irregular operations

Not every operation is a dense matrix multiplication. An embedding lookup gathers rows of a large table indexed by token IDs: no arithmetic, purely memory-bound, with irregular access (each row is contiguous, so a warp reading one row is coalesced, but rows are scattered). Its backward pass scatters gradients into rows, with collisions when the same token appears several times, requiring atomics or a sort-then-segmented-reduce approach for determinism. Sparse operations, top-$`k`$ selection, sorting, and dynamic routing (mixture of experts, Chapter 20) have similar irregularity and benefit from sorting by destination to make accesses contiguous.

## A complete kernel contract: ownership, tails, and stream lifetime

![A partial row changes data participation; it does not remove threads from the block barriers.](../diagrams/cuda-row-ownership.pdf)


A kernel's formula does not specify its legal executions. Before optimizing, write the input shape, physical layout, dtype, aliasing restrictions, output ownership, launch geometry, synchronization scope and numerical tolerance. The row-reduction laboratory below computes $y_r=\sum_{c=0}^{C-1}x_{r,c}$ from a row-strided matrix. It assumes `stride >= cols`, exactly 256 threads per block, one block per output row, finite representable input values, and disjoint input/output storage. It accepts zero columns and handles their sum as zero. The host skips launch when there are zero rows because a zero-sized grid is not a valid way to represent empty work.

These conditions explain the implementation. A thread owns columns `threadIdx.x`, `threadIdx.x + 256`, and so on. Out-of-range columns contribute the additive identity, zero. All 256 threads store a partial sum, including threads with no data. The shared-memory tree then combines pairs. At every stage, every participating thread reaches the barrier; the `if` controls arithmetic, not barrier participation. A thread-local early return for `col >= cols` would be incorrect here because later communication assumes the block participates. The row check is safe because every thread in the same block has the same row index and therefore takes the same return.

One block owns each output, so it needs no atomic update. The input pointer uses `size_t` in row-address arithmetic to avoid overflowing a 32-bit product when the allocation is large; the caller must still ensure that the allocation and computed addresses are valid. `__restrict__` promises the declared access paths do not alias in a way that violates its contract. It is an optimization promise, not a runtime overlap check. Removing it does not automatically make an in-place algorithm correct: writes to one row's output could still corrupt data another block has not read.

### Warp operations are a separate proof obligation

Replacing the shared-memory tree with warp shuffles can reduce overhead, but the participation mask must describe the lanes that really take part in the instruction. A full-warp shuffle pattern is simplest when every lane participates and invalid data are replaced by an identity. A sparse set of active lanes is not automatically a compact logical vector: `shuffle_down` by one addresses the next physical lane, which may not participate. An “active mask” does not invent missing source values or repair a reduction algorithm designed for a contiguous full warp.

Likewise, do not infer cross-warp ordering from the fact that all threads belong to one block. A warp-level barrier does not publish a different warp's shared writes. Use the synchronization primitive with the correct participant scope and memory ordering. Atomics make specified accesses atomic; they do not collectively mean “all producers have finished.” A kernel boundary in an appropriately ordered stream is often a simpler global phase boundary than a home-grown device-wide spin barrier, which can deadlock when waiting blocks occupy all available resources.

### Asynchrony extends the contract beyond the launch

Launching a kernel normally queues work. The host must keep its input and output allocations alive until the stream has finished using them. A host function returning successfully is not proof that the GPU has consumed its buffers. In an asynchronous pipeline, connect producer and consumer streams with events or another supported dependency. Avoid using a blanket device synchronization as the only correctness mechanism unless the intended design accepts serializing unrelated work.

Pinned host memory can support useful transfer overlap, but it does not prove overlap occurred. The device copy engine, stream dependencies, buffer reuse and computation schedule decide that. A double-buffered input loop needs an ownership transition: host fills buffer A, transfer reads A, device computation consumes A, and only then may the host overwrite the corresponding storage. Reusing a buffer merely because its Python reference still exists is not sufficient; conversely, keeping a reference forever leaks capacity. The exact framework stream-lifetime rules matter when tensors cross streams.

### Validate semantics before throughput

Test lengths immediately below, equal to and above warp and block boundaries. Test zero output work, one element, ragged rows, noncontiguous row strides, repeated launches and padding sentinels. Compare against a higher-precision reference and an independent library. Add mixed-magnitude and cancellation examples when studying error; the small exactly representable inputs below deliberately isolate indexing and synchronization behavior from a broad floating-point-error study.

Check the immediate launch error and a synchronization point that observes asynchronous faults. Use a memory sanitizer for invalid accesses and a race checker for unsupported communication, but do not treat a clean sanitizer run as a proof of algorithmic correctness. A wrong address that remains inside a valid allocation may evade a bounds checker. A numerically wrong but race-free reduction also passes a race checker. The reference and invariant remain necessary.

The complete implementation is included here and maintained as one source file. It was compiled during this consolidation; a usable NVIDIA driver was unavailable, so its device execution and sanitizer checks are explicitly pending. Earlier kernels in this book retain their separately dated device-run evidence. Compilation is not presented as GPU numerical verification.

{{include:cuda/strided_rows.cu|cpp}}

Compile with a compiler and target supported by the local toolkit, for example:

```bash
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -O2 -arch=sm_70 \
  ml-interview-book/cuda/strided_rows.cu -o /tmp/strided-rows
/tmp/strided-rows
compute-sanitizer --tool memcheck /tmp/strided-rows
compute-sanitizer --tool racecheck /tmp/strided-rows
```

The example target is a build choice, not a claim that every GPU supports it. The program returns 77 when there is no usable device. A passing numerical run should report 27 shape cases. Performance measurement requires additional warmup, event timing and representative shapes; this teaching kernel makes no claim to beat a tuned library.

**Exercise 38.R1 (zero identity).** A row has 33 elements. Can 223 threads return before the reduction? **Solution.** No. Those threads must contribute zero and participate in the shared-memory reduction's barriers. Returning only the block as a whole when its row is out of range is a different, uniform control-flow decision.

**Exercise 38.R2 (a valid-address bug).** The stride is 40 but the logical width is 33. A kernel reads all 40 values and stays within the allocation. What detects the error? **Solution.** A semantic reference using only the first 33 columns and padding sentinels catches it. An address sanitizer need not, since the extra reads are allocated. The logical shape is part of correctness independently of memory safety.

**Exercise 38.R3 (one output, many blocks).** Why can two blocks both assigning `out[0] = partial` produce a result that varies? **Solution.** They race to overwrite the same output, and neither combines the two partial sums. Use a second reduction phase or an explicitly specified atomic accumulation with initialization and completion ordering. An atomic sum has its own floating-point reproducibility and contention consequences.

**Exercise 38.R4 (lifetime).** A transfer is queued on stream A and a kernel reads the destination on stream B. Does launch order on the host guarantee the data are ready? **Solution.** Not under a general independent-stream contract. Establish a dependency from A's completed transfer to B's consumer, for example with an event and wait. State any special default-stream semantics if relying on them; a portable explanation should not hide the dependency.


## Implementation laboratory

The complete kernel file with its test harness is in Appendix B. To build and run it:

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -lineinfo -ccbin g++-11 -Xptxas=-v cuda/kernels.cu -o kernels
./kernels                                     # exit 0 if all checks pass, 77 if no GPU
compute-sanitizer --tool memcheck ./kernels
compute-sanitizer --tool racecheck ./kernels
```

Replace `sm_86` with the target device's compute capability (`nvidia-smi --query-gpu=compute_cap --format=csv`). The following PyTorch snippet reproduces the bandwidth and roofline reasoning from Python, timing with CUDA events:

```python
import torch
# Runs only on a CUDA device; the results quoted in the text are from the RTX 3090 run.
if not torch.cuda.is_available():
    print("GPU laboratory skipped: no CUDA device")
else:
    dev = torch.device("cuda")
    def time_ms(fn, iters=20):
        fn(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters): fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    n = 1 << 26
    x, y = torch.randn(n, device=dev), torch.randn(n, device=dev)
    ms = time_ms(lambda: y.add_(x, alpha=2.0))
    print(f"axpy: {12 * n / (ms * 1e6):.0f} GB/s")          # memory-bound: near peak bandwidth

    for N in [256, 1024, 4096]:
        a, b = torch.randn(N, N, device=dev), torch.randn(N, N, device=dev)
        for dtype in [torch.float32, torch.float16]:
            a2, b2 = a.to(dtype), b.to(dtype)
            ms = time_ms(lambda: a2 @ b2)
            intensity = 2 * N ** 3 / (3 * N * N * a2.element_size())
            print(f"GEMM N={N:5d} {str(dtype):14s}: {2 * N ** 3 / (ms * 1e9):7.1f} TFLOP/s, ideal intensity {intensity:6.0f} FLOP/B")

    # Coalesced versus strided access: reading a transposed view forces a strided copy.
    m = torch.randn(8192, 8192, device=dev)
    print("contiguous copy GB/s:", round(2 * m.numel() * 4 / (time_ms(lambda: m.clone()) * 1e6)))
    print("transposed copy GB/s:", round(2 * m.numel() * 4 / (time_ms(lambda: m.t().contiguous()) * 1e6)))
```

## Interview questions with model answers

**"Explain the CUDA thread hierarchy and why blocks must be independent."** Threads form warps of 32 that execute in SIMT fashion; warps form blocks that share memory and barriers on one SM; blocks form a grid. Blocks may run in any order and need not be co-resident, so a kernel cannot synchronize across blocks; this lets it scale across GPUs with different SM counts.

**"What is memory coalescing?"** The combination of a warp's addresses into the fewest memory transactions; consecutive lanes accessing consecutive aligned addresses use every fetched byte, while strided or scattered accesses waste bandwidth.

**"What is a bank conflict, and how do you fix the transpose's?"** Shared memory has 32 banks; lanes accessing different addresses in one bank serialize. Reading a column of a 32-wide float tile puts all lanes in one bank; padding rows to 33 words maps lane $\ell$ to bank $(\ell+c)\bmod32$.

**"Compute occupancy for 64 registers per thread, 256-thread blocks, 16 KB shared memory on compute capability 8.6."** Registers allow 4 blocks, shared memory 6, threads 6: 4 blocks, 32 of 48 warps, 67%.

**"Is this kernel memory- or compute-bound?"** Compute its FLOPs per byte and compare with the device's peak FLOP/s over bandwidth; elementwise operations, normalization, and decode GEMV are memory-bound, large GEMMs and attention with good tiling are compute-bound.

**"Write a block reduction."** Accumulate a grid-stride partial sum per thread, reduce within warps by shuffles, write one value per warp to shared memory, reduce those in the first warp, and write one partial per block; finish with a second launch. Every thread must reach every barrier.

**"Why might a kernel at 30% occupancy be fast?"** Latency can be hidden by instruction-level parallelism and asynchronous copies instead of many warps; high-performance GEMMs use many registers per thread for large accumulator tiles at low occupancy.

**"Why use CUDA graphs?"** To remove per-launch CPU overhead when many small kernels run in sequence, as in LLM decoding; they require static shapes and addresses.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. GPU questions for research engineers usually ask for a back-of-the-envelope analysis: where a kernel sits on the roofline, how much parallelism is needed to hide latency, and how to measure correctly. Hardware figures below are nominal datasheet values for the H100 SXM and are used only for arithmetic.

**Q1 (math). "Where do an elementwise addition and a large matrix multiplication sit on the roofline of an H100?"** The roofline bounds attainable throughput by the smaller of the peak FLOP rate and bandwidth times arithmetic intensity, where intensity is FLOPs per byte moved to and from memory. With about $989$ TFLOP/s of dense bfloat16 tensor-core throughput and $3.35$ TB/s of HBM bandwidth, the ridge point is about $295$ FLOP/byte. Adding two bfloat16 vectors performs one FLOP per element and moves six bytes (two reads, one write), an intensity of $1/6$, so it runs at most at $3.35\times10^{12}/6\approx5.6\times10^{11}$ FLOP/s, less than 0.1% of peak: completely memory-bound, and its time is set by bytes. A square $4096^3$ bfloat16 matrix multiplication performs $2\times4096^3$ FLOPs and, ideally, moves the three matrices once, $3\times4096^2\times2$ bytes, an intensity of about $1{,}365$ FLOP/byte. At that ideal traffic the modeled compute ceiling is tighter. An implementation that reloads tiles from HBM can have a lower measured intensity, so this arithmetic does not diagnose the observed bottleneck by itself. A matrix–vector product ($M=1$, as in single-sequence decoding) has intensity of about one FLOP per byte, memory-bound again. Placing a kernel on the roofline before optimizing tells you whether to reduce bytes (fusion, lower precision) or improve compute efficiency (tiling, tensor cores).

**Q2 (math). "Use Little's law to explain why a GPU needs so many threads in flight."** Little's law says the average number of items in a system equals arrival rate times time in the system. For memory, the bytes that must be in flight to sustain bandwidth $B$ with latency $L$ are $B\times L$. With $3.35$ TB/s and a latency of roughly 600 ns to HBM, that is about $2$ MB in flight. Spread over 132 streaming multiprocessors, each must have about $15$ KB of outstanding loads at all times, for example 3,800 four-byte loads, far more than one warp can issue. Latency is hidden by having many warps resident (occupancy), each with independent loads, and by instruction-level parallelism within a thread (several independent loads before using the results), or by asynchronous bulk copies (the Tensor Memory Accelerator on Hopper). This explains why low occupancy can still be fast when each thread has enough independent work (the short questions above), and why small kernels with little parallelism cannot reach peak bandwidth.

**Q3 (debugging). "You time a CUDA kernel with Python's `time.time()` around the call and get a few microseconds regardless of input size. What is wrong?"** CUDA kernel launches are asynchronous: the Python call returns once the kernel is queued, so the measurement captures launch overhead, not execution. For elapsed host time, synchronize before starting the timer so earlier submissions have finished. Launch the measured work, synchronize again, then stop the timer. To isolate elapsed device time on one stream, record a CUDA event before and after the operation, wait for the second event, and measure the interval between them. Further rules: run warm-up iterations first (the first call includes context creation, memory allocation, autotuning, and JIT compilation); repeat many times and report a median or a distribution; flush or account for the L2 cache when timing memory-bound kernels on small inputs (repeated calls on data that fits in the 50 MB L2 overstate bandwidth); fix clocks or at least note thermal throttling; and compare against a roofline estimate, so a result that exceeds the hardware limit is recognized as a measurement error.

**Q4 (depth). "Why do matrix dimensions that are multiples of 8, 16, or 64 run faster?"** Tensor cores operate on fixed tile shapes (for example $16\times8\times16$ for some bfloat16 instructions), and libraries tile matrices into blocks of 64 or 128 elements per thread block. Dimensions that are not multiples of the tile sizes require padding or masked tail handling, which wastes compute and can force less efficient kernels; for bfloat16, cuBLAS historically required leading dimensions that are multiples of 8 elements (16 bytes) to use tensor cores at all. Memory alignment matters too: 16-byte aligned rows allow vectorized loads. Another effect is wave quantization: a matrix multiplication split into a number of tiles slightly above a multiple of the number of SMs leaves most SMs idle during the last wave (Chapter 46's short questions). This is why vocabulary sizes are padded to multiples of 64 or 128 and why hidden sizes such as $11{,}008$ are chosen.

**Q5 (depth). "What does kernel fusion save for a bias-add followed by GELU after a matrix multiplication?"** Unfused, the matrix multiplication writes its output to HBM, a bias-add kernel reads and writes it, and a GELU kernel reads and writes it again: for an output of $N$ elements in bfloat16, the two elementwise kernels move $8N$ bytes in addition to the matrix multiplication's own output write. Fusing the bias-add and GELU into the matrix multiplication's epilogue applies them to the output tile while it is still in registers, so the extra traffic disappears, and two kernel launches are saved. For a $4096\times16384$ MLP activation in bfloat16 ($N=6.7\times10^7$), that is about 537 MB of avoidable traffic, roughly 0.16 ms at 3.35 TB/s, per layer per micro-batch, comparable to the cost of the matrix multiplication itself at small batch sizes. Compilers (torch.compile with Triton, XLA) perform such fusions automatically for elementwise chains; epilogue fusion into matrix multiplications is done by libraries such as cuBLASLt and CUTLASS.

**Q6 (depth). "What is warp divergence, and how much can it cost?"** The 32 threads of a warp execute the same instruction at the same time. When threads take different branches of a conditional, the warp executes both branches one after the other, with the inactive threads masked, so the cost is the sum of the branches' costs instead of the cost of one. In the worst case, a 32-way switch on the thread index serializes the warp completely, a 32-fold slowdown for that code. Divergence matters only within a warp; different warps taking different paths is free. Remedies are reorganizing data so that threads of a warp take the same path (sorting or bucketing work items by type), replacing branches with arithmetic selection for short computations, and moving divergent work to separate kernels. Volta and later GPUs have independent thread scheduling, which allows divergent threads to make progress independently for correctness (for example with locks), but does not remove the throughput cost.

**Q7 (math). "Prove that no schedule of classical matrix multiplication can move fewer than order $n^3/\sqrt M$ words through a fast memory of $M$ words, and say which schedule attains it."** Split the execution into segments of $M$ transfers. In one segment at most $2M$ entries each of $A$, $B$ and $C$ can be used, because each was resident at the start or moved during the segment. The multiply-adds of the segment form a set of lattice points $(i,j,k)$ whose three projections lie inside those entries, and the Loomis–Whitney inequality bounds the size of such a set by the square root of the product of the projections, $(2M)^{3/2}$. Hence there are at least $n^3/(2M)^{3/2}$ segments and at least $n^3/(2\sqrt2\sqrt M)-M$ transfers. The square-tile schedule, which keeps a $b\times b$ block of $C$ resident with $b\approx\sqrt M$ and streams a column of $A$ and a row of $B$ per step of $k$, moves $2n^3/b+n^2$ words, and Kwasniewski et al. (2019) proved the matching bound $2n^3/\sqrt M+n^2$, so the square tile is optimal to leading order. The follow-ups an interviewer usually asks are the assumptions (the classical algorithm, a two-level memory, no recomputation), why rectangular tiles are worse ($n^3(1/b_1+1/b_2)$ is minimised at fixed area by $b_1=b_2$), and what the bound means on a GPU, where it applies separately to registers, shared memory and L2. The laboratory's bounded fast memory reaches 1.071 times the bound with a $12\times12$ tile and 2.220 times with a $2\times24$ tile.

**Q8 (math). "A bandwidth-bound elementwise kernel reaches 40% of HBM peak at full occupancy. What does Little's law tell you, and what would you change?"** Achieved bandwidth is at most the bytes in flight divided by the latency. If occupancy is already full, the kernel's in-flight bytes per warp are too few: with one 4-byte load per thread, a warp has 128 bytes outstanding, and the device-wide total ($6{,}912$ warps on an A100, 0.88 MB) falls short of the bandwidth–latency product (1.2 MB at 2 TB/s and 600 ns in the chapter's model). The remedies raise the other two factors: wider loads (`float4`, four times the bytes per request) and more independent loads per thread before their results are used (unrolling a grid-stride loop so that each thread issues two to four loads first). The check is the profiler's long-scoreboard stall reason dominating the warp states with the DRAM throughput low, and the confirmation is that bandwidth rises roughly in proportion to the bytes in flight until it saturates. If bandwidth stays low with more bytes in flight, the problem is elsewhere: uncoalesced access (count sectors per request), partition camping, or a working set that thrashes L2.

**Q9 (depth). "A $128\times128$ GEMM tile has an arithmetic intensity of 64 FLOP/byte, while the A100's DRAM ridge is about 153. Why are such kernels compute-bound in practice?"** The intensity of one tile counts its operand loads as if no other tile shared them. Tiles that run in the same wave share panels of $A$ (same output row) and $B$ (same output column) through L2, so the DRAM traffic of the wave is set by the number of distinct panels it touches, $R+C$, and its intensity is $128S/(R+C)$ for $S$ concurrent tiles. With 108 tiles arranged nearly square, $R+C$ is about $2\sqrt{108}$ and the intensity exceeds 600 FLOP/byte. The arrangement is not automatic: row-major launch order over a wide output touches 1 row and 108 column panels, an intensity of 127, which is below the ridge. This is why GEMM libraries rasterise tiles in grouped or swizzled orders. The answer should also name the next ceilings: L2 bandwidth, which now carries the reuse, and shared-memory bandwidth, which a $64\times64$ warp tile clears with intensity 32 against a ridge of 16.

**Q10 (debugging). "A $1536\times1536\times4096$ BF16 GEMM on an H100 runs at about half the throughput of a $2048\times2048\times4096$ one. Why, and what can you do?"** With $128\times128$ tiles the smaller problem has 144 tiles for 132 SMs: one full wave and a second wave of 12 tiles during which 120 SMs idle, a wave-quantisation utilisation of 0.545 against 0.970 for 256 tiles. Choices are a different tile shape (for example $128\times192$ or $192\times128$ changes the count), split-K to multiply the number of work units, or Stream-K, which divides the $144\times64$ inner-loop iterations evenly among the SMs (utilisation 0.997 before fix-up in the laboratory) at the price of combining partial tiles. Libraries choose among these by heuristics or autotuning, so the first step is to check which kernel the library selected (from the profiler's kernel name) and whether a Stream-K or split-K variant exists for the shape. The same effect explains much of the advice to make dimensions multiples of large powers of two.

**Q11 (depth). "Why did attention kernels need redesigning for Blackwell when matrix multiplications did not?"** Attention mixes tensor-core work with work on other units. Per score it performs $4d$ tensor-core FLOPs and one exponential, so the exponential's share of time is $R_{\mathrm{mm}}/(4dR_{\exp})$. On the H100 this is 0.5 at $d=128$, which FlashAttention-3 hides by overlapping the softmax of one warpgroup with the GEMMs of another. On the B200 tensor throughput per SM doubled while the multi-function unit stayed at 16 exponentials per SM per clock, so the ratio is 1.0 at $d=128$ and 2.0 at $d=64$: even perfect overlap leaves the exponential as long as the matrix work, and shared-memory traffic grows relative to compute in the same way. FlashAttention-4's answers follow directly: compute a fraction of the exponentials with a polynomial on FMA units, avoid rescalings that are not needed, and keep intermediates in tensor memory with the 2-CTA mode to reduce shared-memory traffic. Pure GEMMs only need larger tiles, which Blackwell's $128\times128$ MMA and tensor-memory accumulators provide.

**Q12 (debugging). "Nsight Compute reports an 8-way bank conflict on the shared-memory loads of a tensor-core GEMM's $B$ tile, stored with 128-byte rows. What is the cause and the fix?"** A warp-level matrix load reads 16-byte chunks: in each phase 8 lanes read the same chunk column $j$ of 8 consecutive rows. With 128-byte rows, chunk $j$ of every row starts at the same bank, so the 8 reads hit the same four banks: an 8-way conflict. Padding each row by 16 bytes shifts consecutive rows by four banks and removes it, but breaks the power-of-two stride that TMA and vectorised stores prefer. The standard fix is an XOR swizzle of the chunk index, storing chunk $j$ of row $r$ at chunk position $j\oplus(r\bmod8)$, which is a bijection within each row and maps the 8 rows of a phase to 8 different chunk positions. The swizzle must be applied consistently by the writer (TMA's swizzle mode or the store code) and the reader (the address computation of the matrix load), and the laboratory's counter shows the 8-way conflict disappearing.

```python
# Checks for the interview answers of this section.
peak, bw = 989e12, 3.35e12

# Q1: arithmetic intensities and roofline bounds.
ridge = peak / bw; print(f"Q1 ridge point {ridge:.0f} FLOP/byte")
ai_add = 1 / 6; print(f"Q1 vector add: AI {ai_add:.3f}, bound {bw * ai_add / 1e12:.2f} TFLOP/s ({bw * ai_add / peak:.4%} of peak)")
n = 4096; ai_mm = 2 * n ** 3 / (3 * n * n * 2); print(f"Q1 4096^3 matmul: AI {ai_mm:.0f} FLOP/byte")
ai_mv = 2 * n * n / ((n * n + 2 * n) * 2); print(f"Q1 matrix-vector: AI {ai_mv:.2f} FLOP/byte")

# Q2: Little's law.
inflight = bw * 600e-9; print(f"Q2 bytes in flight {inflight / 1e6:.2f} MB, per SM {inflight / 132 / 1e3:.1f} KB, 4-byte loads per SM {inflight / 132 / 4:.0f}")

# Q5: avoidable traffic from fusing bias-add and GELU.
N = 4096 * 16384; extra = 8 * N; print(f"Q5 avoidable bytes {extra / 1e6:.0f} MB, time at full bandwidth {extra / bw * 1e3:.3f} ms")

# Q3: asynchronous launches: an unsynchronized timer measures launch time only (runs only if a GPU is present).
import time, torch
if torch.cuda.is_available():
    x = torch.randn(8192, 8192, device='cuda'); torch.cuda.synchronize()
    for _ in range(3): x @ x
    torch.cuda.synchronize(); t0 = time.perf_counter(); y = x @ x; t_async = time.perf_counter() - t0
    torch.cuda.synchronize(); t_sync = time.perf_counter() - t0
    print(f"Q3 timer without sync {t_async * 1e3:.3f} ms, with sync {t_sync * 1e3:.3f} ms (sync time >> async time: {t_sync > 5 * t_async})")
else:
    print("Q3 skipped: no GPU")
```

## Exercises

**Exercise 38.1.** A warp reads `float` elements at indices `base + 2*lane`. How many bytes are transferred per warp, and what is the transaction efficiency?

*Solution.* The warp spans 64 floats, 256 bytes, eight 32-byte sectors, and uses 128 bytes: 50% efficiency.

**Exercise 38.2.** In `__shared__ double tile[32][32]`, does reading a column conflict? (Assume 32 banks of 4 bytes and that the hardware serves 8-byte accesses in two half-warp phases.)

*Solution.* Each double occupies two banks; element $(\ell,c)$ starts at word $2(32\ell+c)$, bank $2c\bmod32$, the same for every lane: conflicts. Padding to 33 doubles gives start word $2(33\ell+c)$, bank $(2\ell+2c)\bmod32$, distinct within each half-warp of 16 lanes.

**Exercise 38.3.** Estimate the time of a LayerNorm over a $16384\times4096$ bf16 tensor on a GPU with 2 TB/s, assuming one read and one write.

*Solution.* $16384\cdot4096\cdot2$ bytes $\cdot2=268$ MB; at 2 TB/s, about 0.13 ms at best. Three passes (mean, variance, normalize) unfused would take about 0.27 to 0.4 ms.

**Exercise 38.4.** Why does the tiled SGEMM need a barrier after the inner product loop?

*Solution.* Without it, a fast thread could start loading the next $K$-chunk into `As` and `Bs` while slower threads are still reading the current chunk, corrupting their sums: a shared-memory write-after-read race.

**Exercise 38.5.** A grid of 400 blocks runs on 82 SMs with 4 blocks resident per SM. How many waves, and what fraction of the second wave's capacity is used?

*Solution.* One wave holds 328 blocks; the remaining 72 form a second wave using $`72/328\approx22\%`$ of capacity. Total time is close to that of 656 blocks.

**Exercise 38.6.** A training step calls `loss.item()` for logging every iteration and runs 20% slower than expected. Why?

*Solution.* `.item()` copies to the host and synchronizes, so the CPU waits for all queued GPU work to finish before it can enqueue the next step's kernels; the GPU then idles while the CPU issues launches. Log asynchronously or every $N$ steps.

**Exercise 38.7.** Using 16 special-function operations per SM per clock, compute the exponential throughput of an A100 (108 SMs, 1.41 GHz) and the ratio of exponential time to matrix-multiplication time in attention with $d=128$ at the 312 TFLOP/s tensor peak.

*Solution.* $16\times108\times1.41\times10^9=2.44\times10^{12}$ exponentials per second. The ratio is $312\times10^{12}/(4\times128\times2.44\times10^{12})\approx0.25$, half the H100's 0.5, which is why the exponential was not yet the limiting unit on Ampere.

**Exercise 38.8.** Show that the Loomis–Whitney inequality is an equality for a box $V=\lbrace0,\dots,a-1\rbrace\times\lbrace0,\dots,b-1\rbrace\times\lbrace0,\dots,c-1\rbrace$, and explain what this says about the optimal shape of a segment of a matrix-multiplication schedule.

*Solution.* $|V|=abc$ and the projections have sizes $ab$, $bc$ and $ac$, whose product is $(abc)^2$. Boxes are the extremal sets; among boxes with given projection budgets $2M$ each, the cube with sides $\sqrt{2M}$ maximises the volume. A segment that uses its budget fully therefore looks like a cube in $(i,j,k)$, which is what a square tile with a $K$-slice of length comparable to the tile side achieves.

**Exercise 38.9.** A warp reads 4-byte elements at stride 3 from a base address offset by 8 bytes from a 32-byte boundary. How many sectors does it touch, and what is the efficiency?

*Solution.* The bytes span $[8,8+12\cdot31+4)=[8,384)$, which touches sectors 0 to 11, all of them because the spacing of 12 bytes is less than a sector: 12 sectors, efficiency $`128/384=33.3\%`$. Without the offset the span is $[0,376)$, also 12 sectors.

**Exercise 38.10.** A $16\times16$ tile of floats is stored with rows of 16 words. Which conflicts do row and column reads by 16 lanes have, and does the swizzle $c\oplus r$ remove them?

*Solution.* Word $16r+c$ lies in bank $(16r+c)\bmod32$, so rows $r$ and $r+2$ share banks. A column read of 16 rows touches only banks $c$ and $c+16$: an 8-way conflict. With word $16r+(c\oplus r)$ for 4-bit indices, the bank is $16(r\bmod2)+(c\oplus r)$, whose low four bits are $c\oplus r$; for fixed $c$ these differ for every $r$, so the 16 lanes hit 16 distinct banks: conflict-free. Row reads stay conflict-free because $c\mapsto c\oplus r$ is a bijection.

**Exercise 38.11.** A $256\times256\times16384$ BF16 GEMM runs on 132 SMs with $128\times128$ tiles. Compare the utilisation of the data-parallel decomposition with split-K into $S=32$ slices, and estimate the extra traffic of the split.

*Solution.* There are 4 tiles, so the data-parallel decomposition uses 4 SMs, a utilisation of $`4/132=3\%`$. Split-K with $S=32$ creates 128 work units, $`128/132=97\%`$ of the SMs in one wave. Each unit writes a partial $128\times128$ FP32 tile, $32\times4\times64$ KB $=8$ MB of partial sums written and read once by the reduction, against 16 MB of operands; the extra traffic is affordable because the problem was latency- and parallelism-bound, not bandwidth-bound.

## Fundamentals and follow-up

### Indexing GPU work

**Fundamentals.** Blocks of 32 threads index a one-dimensional array of length 70. How many whole blocks are needed to visit every position?

**Follow-up.** Use zero-based block index $b$ and thread index $t$ within a block. Derive a safe write rule and prove each array element is assigned once.

### Worked solutions

**Fundamentals.** Two blocks supply 64 threads, so three are required. The third block has six active elements and 26 extra threads.

**Follow-up.** The global index is $i=32b+t$. Write only if $i<70$. Integer division and remainder give $b=\lfloor i/32\rfloor$ and $t=i-32b$ uniquely for every index in range, which proves both coverage and one writer per element.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The NVIDIA CUDA C++ Programming Guide, especially the sections on the programming model, memory hierarchy, SIMT architecture, compute capabilities, and the CUDA C++ memory model, and the CUDA C++ Best Practices Guide are the primary references (linked rather than reproduced). Kirk, Hwu, and El Hajj, *Programming Massively Parallel Processors* (4th ed., 2022), is the standard textbook. Harris, "Optimizing parallel reduction in CUDA" (NVIDIA, 2007), and "An efficient matrix transpose in CUDA C/C++" (NVIDIA developer blog) are classic case studies; Merrill and Garland (2016) for single-pass scan with decoupled look-back; Williams, Waterman, and Patterson, "Roofline" (CACM, 2009); Volkov, "Better performance at lower occupancy" (GTC 2010); CUTLASS documentation for GEMM hierarchies. For the theory sections: Hong and Kung, "I/O complexity: the red-blue pebble game" (STOC 1981); Irony, Toledo and Tiskin, "Communication lower bounds for distributed-memory matrix multiplication" (JPDC 2004); Smith and van de Geijn, "A tight I/O lower bound for matrix multiplication" (2017); Kwasniewski et al., "Red-blue pebbling revisited: near optimal parallel matrix-matrix multiplication" (SC 2019, [arXiv:1908.09606](https://arxiv.org/abs/1908.09606)); Little, "A proof for the queuing formula L = λW" (Operations Research, 1961); Osama et al., "Stream-K" (PPoPP 2023, [arXiv:2301.03598](https://arxiv.org/abs/2301.03598)); Shah et al., "FlashAttention-3" ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608)) and Zadouri et al., "FlashAttention-4" ([arXiv:2603.05451](https://arxiv.org/abs/2603.05451)) for the Hopper and Blackwell execution model and the per-SM rates used here; Luo et al., "Benchmarking and dissecting the Nvidia Hopper GPU architecture" ([arXiv:2402.13499](https://arxiv.org/abs/2402.13499)) and Jarmusch et al., "Dissecting the NVIDIA Blackwell architecture with microbenchmarks" ([arXiv:2507.10789](https://arxiv.org/abs/2507.10789)); Spector et al., "ThunderKittens" ([arXiv:2410.20399](https://arxiv.org/abs/2410.20399)); and NVIDIA's PTX ISA documentation for `cp.async.bulk`, mbarriers, `wgmma` and `tcgen05`. The MIT 6.7960 lecture "Hacker's guide to deep learning" ([B03](source:B03)) covers practical performance reasoning, and *Dive into Deep Learning* ([B02](source:B02)) has a chapter on computational performance.
