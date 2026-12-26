# GPU architecture and CUDA programming

Lena has a program that adds two long lists of numbers, element by element. On the graphics card of her computer it runs at 35 GB per second. The data sheet promises 936. She changes nothing in the mathematics. She only asks for more numbers at the same time, and the same card delivers 848. Then a colleague tells her that a certain table in her matrix program is badly laid out and that every read from it is sixteen times too slow. She repairs it. The program becomes 17 percent faster, and not sixteen times.

Both stories are true. We shall measure them in this chapter on a real card. And both can be explained with a pencil, if we know how such a chip works. This knowledge is what interviews for machine-learning systems, research engineering and performance roles ask for: write a small kernel, say how it touches the memory, compute how many threads fit, find out what limits the speed, and design a reduction or a matrix product.

We begin with eight additions on a toy machine that fits on a sheet of paper. From there we go step by step to the real machine: threads and their groups, the kinds of memory, how a program is written and why it is correct, and how one predicts its speed. Then come the standard algorithms, the work between processor and graphics card, finding errors, and measuring. A theory part derives the performance models. The last part explains what newer chips changed and why the programs for them look so different.

**What you should know.** You need to read simple C or C++. Knowledge of graphics cards is not needed. Chapter 98 treats the performance of whole training jobs, networks and server rooms, and introduces some of the same ideas with fewer details. Chapter 39 builds the kernels of machine learning, such as softmax, normalization and attention, on the foundation of this chapter, and explains the language Triton.

**Where the numbers come from.** There are four sources, and we shall always say which one is meant. Limits and unit counts come from NVIDIA's documentation, read in December 2026: the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) 13.5, the [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), the [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), white papers and data sheets. The *older run* means the reference kernels in [`cuda/kernels.cu`](../cuda/kernels.cu). They were compiled with CUDA 11.8 for compute capability 8.6 and run on an NVIDIA RTX 3090. All 17 numerical checks passed against double-precision references on the CPU, and `compute-sanitizer` reported no memory errors and no races in shared memory. Its times are single measurements on a workstation in normal use. The *December run* means new measurements for this edition with the program [`cuda/measure_ch38.cu`](../cuda/measure_ch38.cu), on an RTX 3090 with driver 580.178.04 and the same compiler, 11.8.89. That card also drove a desktop. Each time was taken 15 times and the program was started three times. We quote the median of the three medians. Finally, the Python programs run without a graphics card. They count and simulate. They test our reasoning and not a device.

## Eight additions on a toy machine

### The task and two ways to do it

We want to add two lists of eight numbers:

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| x | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| y | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
| z = x + y | 11 | 22 | 33 | 44 | 55 | 66 | 77 | 88 |

The lists lie in a large, slow memory. Our machine works in **ticks**. In one tick it can start one instruction. A number that is requested from the memory arrives ten ticks later.

One worker does the task alone. For position 0 he requests x, requests y in the next tick, waits, adds, and sends the result away. This takes $1+10+1+1=13$ ticks. For eight positions he needs $8\cdot13=104$ ticks. In almost all of them he waits.

We could hire a faster worker. But his speed is not the problem. It would be better to let eight workers do the eight positions at the same time. Everybody waits, but they all wait for the same ten ticks. This is the main idea of a graphics processor, and nearly everything else in this chapter follows from it.

### Threads, warps, blocks and the grid

Such a worker is called a **thread**: one flow of instructions with its own small set of numbers. All threads execute the same program. The program is called a **kernel**. The threads differ only in their position number, and from this number each finds out which data it has to handle.

It would be expensive to give each thread its own unit that reads and decodes instructions. So the machine takes a few threads together and gives one instruction to all of them. Such a group is a **warp**, and the place of a thread within it is its **lane**. In our toy machine a warp has 4 threads. In all NVIDIA processors of today it has 32.

One or more warps form a **thread block**. The threads of a block are special for each other: they live on the same part of the chip and can exchange numbers there. All blocks together form the **grid**.

The part of the chip on which a block lives is a **streaming multiprocessor**, in short **SM**. It holds the arithmetic units, the unit that issues instructions, and a small fast memory. Our toy has two SMs. An RTX 3090 has 82.

![The toy machine with two multiprocessors, and the four kinds of storage.](../diagrams/gpu-toy-hierarchy.svg)

For the eight additions we choose blocks of 4 threads and a grid of 2 blocks. Each thread computes its position as

```math
i=\text{block number}\cdot\text{threads per block}+\text{thread number}.
```

Block 1, thread 2 gets $1\cdot4+2=6$ and adds $7+70$.

### What the memory sees

Four threads of warp 0 request x at the positions 0, 1, 2 and 3. Each number has 4 bytes, so these are the bytes 0 to 15. Our toy memory always hands out pieces of 16 bytes. One piece is therefore enough for all four threads. Such a delivery of one piece is a **transaction**.

Now suppose that the threads had to work on the positions 0, 4, 8 and 12. They would need the bytes 0 to 3, 16 to 19, 32 to 35 and 48 to 51. These lie in four different pieces, so the memory delivers 64 bytes, of which 16 are used. The kernel looks the same and performs the same number of additions, but moves four times as much. The question "which bytes do the threads of one warp want at the same moment?" decides about a large part of the speed of real programs.

### The timetable

Each warp has four instructions: load x, load y, add, store z. We use a simple memory that can begin one transaction in every tick and answers after ten. An SM issues one instruction per tick. Here is the whole run, one warp on each SM:

| tick | SM 0 | SM 1 |
|---|---|---|
| 0 | load x | load x |
| 1 | load y | load y |
| 2–11 | wait | wait |
| 12 | add | wait |
| 13 | store | add |
| 14 | – | store |

After 15 ticks everything is done, and not after 104. The second SM is one tick later because both ask the same memory, which begins only one transaction per tick.

Between the ticks 2 and 11 both SMs still do nothing. The remedy is not a better memory. It is more work: while warp 0 waits, the SM could issue the instructions of another warp, if one were there. The next program tries this. It gives the machine longer lists and lets several warps live on an SM at the same time.

```python
from collections import deque

def toy_gpu(warps, sms=2, latency=10, slots=8):
    """Each warp does: load x, load y, add, store. One SM issues one instruction
    per tick. The memory starts one transaction per tick and answers `latency`
    ticks later. At most `slots` warps live on one SM at the same time."""
    waiting = deque(range(warps))
    living = [[] for _ in range(sms)]
    state = {}
    tick = memory_free = transactions = done = last = busy = 0
    log = []
    while done < warps:
        while waiting and min(map(len, living)) < slots:
            w = waiting.popleft()
            min(living, key=len).append(w)
            # Next step, and the tick at which each operand is there.
            state[w] = [0, 0, 0]
        for sm in range(sms):
            for w in list(living[sm]):
                step, x_there, y_there = state[w]
                if step == 2 and max(x_there, y_there) > tick:
                    continue
                if step in (0, 1, 3):
                    start = max(tick, memory_free)
                    memory_free = start + 1
                    transactions += 1
                if step in (0, 1):
                    state[w][1 + step] = start + latency
                if step == 3:
                    living[sm].remove(w)
                    done += 1
                    last = max(last, start + 1)
                log.append((tick, sm, w, ("load x", "load y", "add", "store")[step]))
                state[w][0] += 1
                busy += 1
                # Move the warp to the end, so that the others get their turn.
                if step < 3:
                    living[sm].remove(w)
                    living[sm].append(w)
                break
        tick += 1
    return last, transactions, busy / (sms * last), log

ticks, moved, busy, log = toy_gpu(warps=2)
for entry in log:
    print("tick %2d: SM %d, warp %d: %s" % entry)
print(f"8 additions: {ticks} ticks, {moved} transactions")
print("one thread alone, element after element:", 8 * (1 + 10 + 1 + 1), "ticks")
print("elements  warps  slots  ticks  ticks per element  busy")
for warps, slots in ((2, 8), (16, 1), (16, 2), (16, 8), (256, 1), (256, 4), (256, 8)):
    ticks, _, busy, _ = toy_gpu(warps, slots=slots)
    print(f"{4 * warps:8d} {warps:6d} {slots:6d} {ticks:6d} {ticks / (4 * warps):14.2f}"
          f" {busy:9.0%}")
```

| elements | warps | places per SM | ticks | ticks per element | SMs busy |
|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 8 | 15 | 1.88 | 27% |
| 64 | 16 | 1 | 109 | 1.70 | 29% |
| 64 | 16 | 2 | 69 | 1.08 | 46% |
| 64 | 16 | 8 | 48 | 0.75 | 67% |
| 1,024 | 256 | 1 | 1,669 | 1.63 | 31% |
| 1,024 | 256 | 4 | 774 | 0.76 | 66% |
| 1,024 | 256 | 8 | 768 | 0.75 | 67% |

Look at three things. With one place per SM, a longer list does not help much, because each warp still waits alone. With four places, the time per element falls by more than half, although the memory still answers after ten ticks. The waiting has not become shorter. It is *hidden* behind the work of other warps. And between four and eight places almost nothing changes any more. Why? Four elements need three transactions, two loads and one store, and the memory begins one per tick. So $3/4$ tick per element is the least possible. The memory is now fully busy, and further warps can only queue.

These are already the central questions of the whole chapter. How many bytes does the memory move for the useful ones? Are enough requests on the way to hide the waiting? And which unit is the limit when both are in order?

### The same kernel in CUDA

**CUDA** is NVIDIA's system for programming its processors. It extends C++ by a few words. This is a complete program. It was compiled and run for this edition:

```cpp
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__global__ void vector_add(const float* x, const float* y, float* z, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    z[i] = x[i] + y[i];
}

void check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

int main() {
  const int n = 1000, threads = 256;
  std::vector<float> x(n, 1.0f), y(n, 2.0f), z(n);
  float *dx, *dy, *dz;
  // Reserve memory on the device and copy the input there.
  check(cudaMalloc(&dx, n * sizeof(float)));
  check(cudaMalloc(&dy, n * sizeof(float)));
  check(cudaMalloc(&dz, n * sizeof(float)));
  check(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  check(cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  // Enough blocks for all elements: 1000 / 256, rounded up, is 4.
  int blocks = (n + threads - 1) / threads;
  vector_add<<<blocks, threads>>>(dx, dy, dz, n);
  check(cudaGetLastError());
  // This copy waits until the kernel has finished.
  check(cudaMemcpy(z.data(), dz, n * sizeof(float), cudaMemcpyDeviceToHost));
  std::printf("%d blocks, z[0] = %g, z[999] = %g\n", blocks, z[0], z[999]);
  check(cudaFree(dx));
  check(cudaFree(dy));
  check(cudaFree(dz));
}
```

The word `__global__` marks the kernel. The memory of the graphics card is separate from that of the computer, so the program first reserves space there and copies the input. The line with the triple brackets starts the kernel: first the number of blocks, then the threads per block. Inside, `blockIdx.x` is the number of the block, `blockDim.x` the threads per block and `threadIdx.x` the number of the thread within the block. The fourth block has 256 threads but only $1000-768=232$ elements left. The `if` keeps the other 24 threads from writing behind the end of the list. The program is compiled with

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -ccbin g++-11 hello.cu -o hello
```

where `sm_86` stands for the *compute capability* 8.6 of the RTX 3090. This number says which instructions and limits a chip has. It is not a measure of speed.

A small second kernel asks each thread who it is:

```cpp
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
```

We started it with 4 blocks of 64 threads for 200 elements. Element 31 was handled by block 0, warp 0, lane 31, and element 32 by block 0, warp 1, lane 0. Element 100 belongs to block 1, warp 1, lane 4. Check it: $100=1\cdot64+1\cdot32+4$. So warps consist of threads with consecutive numbers, as the manual promises. The four blocks ran on the SMs 0, 2, 4 and 6 in all three attempts. The manual does *not* promise this, and no correct program may rely on it.

**Quick exercise.** The toy machine adds two lists of 10 numbers with blocks of 4 threads. How many blocks are needed, which threads do nothing, and how many bytes do the transactions of the last warp move for x?

**Solution.** Three blocks. The threads 2 and 3 of block 2 would have the positions 10 and 11 and do nothing. The other two need the bytes 32 to 39. They lie in one piece, so 16 bytes are moved and 8 are used.

## The GPU as a throughput machine

### Latency versus throughput

A **graphics processing unit (GPU)** and a normal processor (**CPU**) solve the same difficulty in opposite ways. The difficulty is that memory is slow. On both, a number from the main memory arrives after hundreds of ticks.

A core of a CPU is built to finish *one* flow of instructions as early as possible. It keeps large copies of recently used data nearby, guesses which way a branch will go, fetches data before they are requested, and executes instructions in a different order if one of them has to wait. All this takes space on the chip.

A GPU does not try to finish one thread early. It uses the space for arithmetic units and accepts that every thread waits. When a warp waits, the SM continues with another one. This change costs nothing, because the numbers of all resident warps stay in their registers. NVIDIA's guide says it plainly: the SMs issue instructions in order and do neither branch prediction nor speculative execution.

The time until one result is there is the **latency**. The number of results per second is the **throughput**. A bus has a worse latency than a taxi and a much better throughput. So a GPU is the right tool if there are thousands of equal and independent pieces of work, and the wrong one for a long chain in which each step needs the one before. Two rules follow, and most of this chapter explains them: offer enough parallel work to hide the latency, and arrange the data so that the memory delivers useful bytes.

### Streaming multiprocessors, warps, and SIMT

A real SM is itself divided. On the RTX 3090 it has four parts, and each has its own scheduler, its own registers and its own arithmetic units ([white paper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)). In every tick, each scheduler chooses a warp whose next instruction has all its inputs, and issues this instruction. There are units for integers and floating-point numbers, load and store units, a slower *special function unit* for exponentials, logarithms, sines and reciprocals, and **tensor cores**, which multiply small matrices.

| chip (compute capability) | SMs | resident warps per SM | register file per SM | shared memory per SM, at most | FP32 multiply-adds per tick and SM |
|---|---:|---:|---:|---:|---:|
| A100 (8.0) | 108 | 64 | 256 KB | 164 KB | 64 |
| RTX 3090 (8.6) | 82 | 48 | 256 KB | 100 KB | 128 |
| H100 SXM (9.0) | 132 | 64 | 256 KB | 228 KB | 128 |
| B200 (10.0) | 148 | 64 | 256 KB | 228 KB | 128 |
| Rubin (10.7) | 224 | 32 | 256 KB | 328 KB | not listed |

The limits per SM come from the tables 33 and 34 of the programming guide, the arithmetic from the throughput table of the Best Practices Guide. The 148 SMs of the B200 are the number used in the FlashAttention-4 paper, the 224 of Rubin come from [NVIDIA's description](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/). In these tables KB means 1,024 bytes. Notice the column with the warps. The newest chip keeps *fewer* warps than its predecessors. We shall see why this need not be a loss.

A warp executes one instruction at a time for its 32 threads. This style is called **single instruction, multiple threads** (**SIMT**). It resembles the vector instructions of a CPU, where one instruction handles, for example, eight numbers (SIMD, single instruction, multiple data). The difference lies in what the programmer writes. With SIMD she writes instructions for vectors of a fixed length. With SIMT she writes the program for a single thread, and the hardware forms the group. Each thread has its own registers and may even take its own branches. For correctness one can almost forget the warp. For speed one cannot.

### When the threads of a warp disagree

What happens at an `if` that is true for some lanes and false for others? The warp has only one instruction at a time. So it first executes one branch while the other lanes are switched off, and then the other branch with the roles exchanged. A pattern of 32 bits, the **active mask**, says which lanes take part. This is **divergence**. Afterwards the lanes come together again.

Take a branch A with 10 instructions and a branch B with 30. If all lanes choose A, the warp needs 10 issues. If one single lane chooses B, it needs $10+30=40$. The number of lanes that disagree does not matter, only the set of paths that occur in the warp. With $k$ paths of equal length the cost is $k$ times that of one, and at most 32 paths can occur.

Divergence costs only *within* a warp. If warp 0 chooses A and warp 1 chooses B, nothing is lost. The December run shows both cases. Each thread runs one of $k$ loops of 20,000 rounds:

| paths | all paths in every warp | one path per warp | ratio |
|---:|---:|---:|---:|
| 1 | 0.046 ms | 0.046 ms | 1.0 |
| 2 | 0.109 ms | 0.055 ms | 2.0 |
| 4 | 0.260 ms | 0.071 ms | 3.7 |
| 8 | 0.558 ms | 0.075 ms | 7.4 |

The loops contain different constants and are not equally fast, which explains why the third column also grows. The ratio between the two columns is close to $k$. A preprint by Dale (2026) reports the same linear law from Pascal, a chip of 2016, to Blackwell: $k$ paths take about $k$ times as long, whatever the occupancy.

There are three remedies. The best one is to sort the work, so that the threads of a warp do the same. The second is to compute both short branches and choose afterwards. The compiler does this itself with **predication**: each instruction carries a condition, and lanes for which it is false simply do not write their result. Then there is no jump at all. For two short branches this is cheap; for long ones it is a waste. The third is to put rare, long cases on a list and treat them in another kernel.

**An old habit that is wrong today.** On chips before Volta (compute capability 7.0) all threads of a warp shared one program counter. Many programs relied on the lanes marching in step. Since then each thread has its own counter, and lanes may separate and meet again at any place. This is called *independent thread scheduling*. It makes some programs possible, for example those in which one lane waits for a lock that another lane holds. But it does not make divergence cheaper, and it means that lanes that exchange data must say so with an instruction for this purpose. We come to these instructions below.

### The memory hierarchy

An SM can compute only with numbers in its registers. Everything else must be brought there. The table shows the stations on the way, with sizes from NVIDIA's documents and the latencies that we measured on the RTX 3090.

| Level | Who can use it | Size | Latency on the RTX 3090 | Speed |
|---|---|---|---|---|
| Registers | one thread | 256 KB per SM, at most 255 numbers of 4 bytes per thread | none beyond the instruction itself | all operands in every tick |
| Shared memory | one block | up to 100 KB per SM (3090), 228 KB (H100) | 29 ticks | 128 bytes per tick and SM |
| L1 cache | one SM | the same storage, whatever is not used as shared memory | 39 ticks | same storage and paths |
| L2 cache | all SMs | 6 MB (3090), 40 MB (A100), 50 MB (H100) | about 256 ticks | 5,120 bytes per tick on the A100 |
| Global memory | all SMs | 24 GB (3090), 80 GB (A100, H100), 288 GB (Rubin) | about 550 ticks, 290 ns | 0.94, 2.0, 3.35 and up to 22 TB/s |
| Memory of the computer | the whole system | hundreds of GB | not measured | 12.3 GB/s measured with our card; PCIe 5.0 offers 64 GB/s in each direction |

The latencies are the time of one load when each load depends on the one before. The kernel follows a chain of addresses in random order and reads the clock of the SM before and after:

```cpp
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
```

Since the next address is the result of the last load, nothing can overlap. We used chains of different total length. A chain of 64 KB fits into the L1 cache, one of 1 MB only into the L2 cache, and one of 512 MB into neither. (With 3 MB, half of the L2 cache, single runs varied between 256 and more than 500 ticks, so a part was already missing there.) The numbers depend on the chip and on the clock, 1.93 GHz in our run. Before you use them for another device, measure again.

Now the levels one by one.

**Registers** belong to one thread. The compiler distributes them. If a kernel needs more than it may have, the compiler moves some values out and brings them back later. This is called **spilling**, and the place is *local memory*. Its name misleads many candidates. "Local" means that only one thread sees it. Physically it lies in the slow global memory and passes through the caches.

**Shared memory** lies in the SM and lives as long as the block. All threads of the block can read and write it. The programmer decides what is stored there and when. It is the workbench on which threads cooperate and on which data are kept that will be used again.

**L1 cache** and shared memory are one physical storage of 128 KB on the RTX 3090, divided when a kernel starts. A **cache** keeps copies of recently used data without being asked. What a kernel takes as shared memory is no longer available as cache.

**L2 cache** is common to all SMs. All traffic with the global memory goes through it.

**Global memory** is the large memory of the card. It consists of chips of the type HBM (high-bandwidth memory) or GDDR. All kernels can reach it, and its contents stay until the program frees them.

**Constant memory** is a small area of 64 KB for values that no thread changes. Each SM has a cache of 8 KB for it. It is fast if all lanes read the same address, because one read serves the whole warp. Kernel arguments travel this way. **Texture memory** was once useful as an additional cached path. The present guide says that it brings no advantage for other than graphics loads on any supported GPU. The older edition of this chapter, like many tutorials, recommended it for particular patterns.

### Two numbers that say almost everything

The RTX 3090 performs at most $35.6\cdot10^{12}$ operations per second with 32-bit floating-point numbers (**FP32**), without its tensor cores. Its memory delivers at most $936\cdot10^9$ bytes per second. Divide the two:

```math
\frac{35.6\cdot10^{12}\ \text{operations/s}}{0.936\cdot10^{12}\ \text{bytes/s}}\approx38\ \text{operations per byte}.
```

An FP32 number has 4 bytes. So each number that comes from the memory should be used in about 150 operations. If a kernel does fewer, the arithmetic units wait, however well it is written. Our addition does one operation for 12 bytes. It can use $1/456$ of the arithmetic.

For an H100 with the 16-bit format BF16 on its tensor cores, the numbers are $989\cdot10^{12}$ operations and $3.35\cdot10^{12}$ bytes per second, so about 295 operations per byte. The section on the roofline model makes a tool out of this quotient.

## The CUDA programming model

### Kernels, grids, blocks, and threads

A kernel is a function marked with `__global__`. The program on the CPU, called the **host**, starts it:

```cpp
kernel<<<gridDim, blockDim, dynamicSharedBytes, stream>>>(args...);
```

The first argument in the brackets is the grid, the second the block. The third and fourth may be left out. They give the bytes of shared memory that are fixed only at the start, and the stream, a queue that we meet later. Grid and blocks can have one, two or three dimensions. For a matrix, two dimensions are convenient. For the speed the dimensions do not matter, since the threads are simply numbered through, with x running fastest.

Every thread can read four built-in variables: `threadIdx`, its place in the block; `blockIdx`, the place of its block in the grid; and the sizes `blockDim` and `gridDim`. A block has at most 1,024 threads. The warp has 32, so block sizes should be multiples of 32. With 40 threads, the second warp would run with 24 empty lanes.

A block is placed on one SM and normally stays there until its end. All its threads live there at the same time. This is why they can cooperate. Between blocks there is no such promise. The hardware may run them in any order, together or one after the other. A correct kernel does not depend on that order, and in particular no block waits for another. This independence looks like a restriction, but it is a gift: the same program runs on a chip with 10 SMs and on one with 224, because the hardware simply hands out more blocks at a time.

Starting a kernel is **asynchronous** for the host. The call returns at once, and the kernel runs when its turn comes. A wrong launch, for example with too many threads, is reported by `cudaGetLastError()`. An error *during* the run, such as a forbidden address, appears only later, at the next call that waits for the device.

### From numbers of threads to places in a matrix

A matrix with $C$ columns that is stored row after row has the entry of row $r$ and column $c$ at the place $rC+c$. Going back from a place $i$, the row is the whole part of $i/C$ and the column the remainder. The same two formulas number the threads of a two-dimensional block: thread $(x,y)$ of a block with $X$ columns has the number $yX+x$, and its warp is the whole part of this number divided by 32.

Try it with blocks of $16\times8$ threads. Thread $(3,5)$ has the number $5\cdot16+3=83$. It is lane 19 of warp 2, because $83=2\cdot32+19$. So warp 2 consists of the rows 4 and 5 of the block. If its threads read the matrix entries $(r_0+y,\ c_0+x)$, the warp asks for two pieces of 16 neighbouring numbers in two different rows. With blocks of $32\times4$ it would ask for one piece of 32. This is why a block for matrices usually gets an x-size of 32 or a multiple.

### A kernel contract

Before the first line of code, one should write down what the kernel promises and what it demands. This is its **contract**: the shapes and types of the arrays, the distance between rows, whether two pointers may point to the same data, which thread writes which output, where threads must wait for each other, how large the numerical error may be, and what happens at the edges, for example with a length that is no multiple of the block size or with no data at all.

Take the operation $y_i\leftarrow ax_i+y_i$ for all $i$ from 0 to $n-1$. Its old name is **SAXPY**, "single-precision a times x plus y". Contract: x and y are contiguous arrays of $n$ FP32 numbers on the device, they do not overlap, and each output is written by exactly one thread.

```cpp
__global__ void saxpy(const float* __restrict__ x, float* __restrict__ y, float a, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    y[i] = a * x[i] + y[i];
}
```

This kernel is more flexible than our `vector_add`. There, the grid had to be large enough for all elements. Here each thread runs a loop.

**The grid-stride loop.** Let $s$ be the number of all threads of the launch, `blockDim.x * gridDim.x`. A thread first handles the element with its own number $i_0$, then $i_0+s$, then $i_0+2s$, and so on. Is every element handled exactly once? Divide any index $i$ by $s$. There is exactly one remainder $i_0$ between 0 and $s-1$, and exactly one thread has this number. This thread visits $i_0,i_0+s,i_0+2s,\dots$, and $i$ is one of these numbers. No other thread visits it, because all indices of another thread have another remainder. So every element has one and only one owner, whatever $n$ and the launch are.

With $n=1000$ and 4 blocks of 256 threads there are 1,024 starting numbers, and the threads 1,000 to 1,023 do nothing. With 2 blocks, 512 threads go through the array in two rounds. Both are correct. So the size of the grid can now follow the hardware, for example a few blocks for each SM, and not the data.

The program checks the argument by counting, and then shows a trap.

```python
import numpy as np

def visits(n, blocks, threads):
    """How often does the grid-stride loop of saxpy touch each element?"""
    count = np.zeros(n, dtype=int)
    step = blocks * threads
    for block in range(blocks):
        for thread in range(threads):
            for i in range(block * threads + thread, n, step):
                count[i] += 1
    return count

for n in (1, 31, 32, 1000, 1024, 1025):
    for blocks, threads in ((1, 32), (2, 256), (4, 256), (3, 96)):
        assert (visits(n, blocks, threads) == 1).all()
print("every element was visited exactly once in all 24 cases")

# The same product in 32 and in 64 bits, for the last block of a large tensor.
block, threads = 12_000_000, 256
exact = block * threads
as_unsigned = exact % 2**32
as_signed = (exact + 2**31) % 2**32 - 2**31
print("exact", exact, " 32-bit unsigned", as_unsigned, " 32-bit signed", as_signed)
block = 20_000_000
print("exact", block * threads, " 32-bit unsigned", block * threads % 2**32)
```

All 24 combinations visit each element once. The second part multiplies block number and block size for a large tensor. The product 3,072,000,000 still fits into an unsigned number of 32 bits, but not into a signed one, which turns it into $-1{,}222{,}967{,}296$. With 20 million blocks even the unsigned number is wrong. For this reason the kernel converts to `size_t`, which has 64 bits, *before* it multiplies. Writing `size_t(blockIdx.x * blockDim.x)` would be too late. (`blockIdx.x` is unsigned, so the limit of this one product is $2^{32}$ elements; in most programs the result is then stored in an `int`, and the limit is $2^{31}$.)

If there is no data, the host should not start the kernel at all. A launch with zero blocks is an error.

**The word `__restrict__`** promises to the compiler that the arrays do not overlap. Then it may keep a loaded value in a register although something has been written through another pointer meanwhile. It is a promise and not a check. If it is false, the behaviour is undefined.

**Strided and broadcast tensors.** In a framework such as PyTorch, a tensor is a starting address, a shape and one distance per dimension, the **strides** (Chapter 1). The element $(i_0,i_1,\dots)$ lies at $\mathrm{base}+\sum_j i_js_j$, where $s_j$ is the stride of dimension $j$. The transpose of a matrix is the same storage with the two strides exchanged. A kernel that assumes neighbouring columns gives wrong results for it. So it must either accept strides, or the caller must first make a contiguous copy. A dimension that was only repeated has stride 0: many positions share one address. This is harmless for reading. If a kernel writes to such a tensor, several threads write to the same place, and the result depends on chance.

In the older run SAXPY for $2^{26}$ elements took 1.01 ms. Each element moves 12 bytes, two numbers in and one out. This gives 794 GB/s, or 85 percent of the 936 of the data sheet. There are only 2 operations for 12 bytes, so no better arithmetic could make it faster.

### Choosing the block and the grid

How many threads should a block have? There is no single best number, but four considerations lead to a good first choice.

The size must be a multiple of 32. The number of blocks that can live on an SM is limited, 16 on the RTX 3090 and 32 on the H100. Blocks of 32 threads would fill only 16 of the 48 possible warps of the RTX 3090. With 128 or 256 threads this limit is out of the way. If the threads of a block share data, the shape of the data decides: a tile of $64\times64$ numbers with 16 numbers per thread needs 256 threads. And very large blocks are clumsy, because a whole block must find place at once. An SM with room for 1,536 threads takes one block of 1,024 and leaves a third empty.

So 128 or 256 is the usual beginning. After that one measures. The next kernels show how little the size may matter as long as enough requests are on the way.

## Global memory and coalescing

### From 32 addresses to a few transactions

When a warp executes a load, 32 addresses leave at the same time. The hardware combines them into as few transactions as possible. This combining is called **coalescing**. The unit of the real memory is a **sector** of 32 bytes; four neighbouring sectors form a cache line of 128 bytes. A sector that is touched at all is moved completely.

If the lanes read 32 neighbouring FP32 numbers from an address divisible by 32, they need 128 bytes, which are exactly 4 sectors. Nothing is wasted. If they read every second number, the same 128 useful bytes are spread over 256, or 8 sectors, and half of the traffic is waste. If the numbers are 8 places apart, the distance is $8\cdot4=32$ bytes. Then each lane has its own sector: 32 sectors with 1,024 bytes for 128 useful ones. It cannot get worse than this for one load. A stride of 100 costs as many sectors as a stride of 8.

We define two quantities. The **transaction efficiency** is the useful bytes divided by the bytes that are moved. The **effective bandwidth** is the useful bytes divided by the time. A profiler can report a busy memory with 870 GB/s, while the kernel receives only 110 GB/s of numbers that it uses.

**Count sectors from addresses.** A number of 4 bytes at the address $a$ touches the sectors from $\lfloor a/32\rfloor$ to $\lfloor(a+3)/32\rfloor$, where $\lfloor\ \rfloor$ means rounding down. Let lane $\ell$ read the address $4\ell$. These are the sectors 0 to 3. Now shift all addresses by 4 bytes. Lane 31 then starts at byte 128, in sector 4. The warp still wants 128 bytes, but they lie in five sectors, so the efficiency is $128/160=0.8$. The next warp may find the fifth sector in the cache, so the real traffic can be smaller than this count says. Compare the count with measured traffic before you blame the memory. NVIDIA explains the rule in its [guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html).

The practical rule is short: **neighbouring threads should read neighbouring addresses.** In a matrix stored by rows, `threadIdx.x` should move along the columns of one row. The order within a sector does not matter. If lane 0 wants element 5 and lane 1 element 2, the hardware sorts this out.

### Two ways to store a million points

Suppose each point has the coordinates x, y, z and a weight. One can store the points one after another, each with its four numbers. This is an **array of structures**. Or one stores first all x, then all y, and so on, a **structure of arrays**.

A kernel that needs only x reads, in the first layout, numbers that are 16 bytes apart: 16 sectors per warp for 128 useful bytes, 25 percent. In the second layout, it reads neighbours and wastes nothing. With three coordinates per point the distance is 12 bytes, and the efficiency is 33 percent.

And if the kernel needs all four numbers of each point? Then the traffic of both layouts is the same. The first layout has even an advantage: a thread can load all four numbers with one instruction as a `float4` of 16 bytes. The warp then asks for 512 bytes at once. This is called a **vectorized load**. It needs an address that is divisible by 16. An array from `cudaMalloc` starts at such an address, but an arbitrary place inside it may not.

```python
def sectors(addresses, width):
    """32-byte pieces of memory touched by one instruction of one warp."""
    touched = set()
    for a in addresses:
        touched.update(range(a // 32, (a + width - 1) // 32 + 1))
    return len(touched)

lanes = range(32)
print("stride  sectors  useful share")
measured = {1: 762, 2: 415, 3: 285, 4: 217, 6: 146, 8: 110, 16: 110, 32: 103}
for stride, useful in measured.items():
    s = sectors([4 * stride * lane for lane in lanes], 4)
    share = 128 / (32 * s)
    print(f"{stride:6d} {s:8d} {share:12.1%}   measured useful {useful} GB/s,"
          f" so about {useful / share:.0f} GB/s really moved")

# One million points with the fields x, y, z and weight; the kernel needs 1 or 4.
def traffic(layout, fields, points=1 << 20):
    total = 0
    for field in range(fields):
        if layout == "structures":
            a = [16 * lane + 4 * field for lane in lanes]
        else:
            a = [4 * lane for lane in lanes]
        total += 32 * sectors(a, 4)
    return total * (points // 32) / 1e6
for fields in (1, 4):
    a, b = traffic("structures", fields), traffic("arrays", fields)
    print(f"{fields} field(s): array of structures {a:.1f} MB, structure of arrays"
          f" {b:.1f} MB")
```

| stride in numbers | sectors | useful share | useful GB/s, measured | GB/s that this means for the memory |
|---:|---:|---:|---:|---:|
| 1 | 4 | 100% | 762 | 762 |
| 2 | 8 | 50% | 415 | 830 |
| 3 | 12 | 33.3% | 285 | 855 |
| 4 | 16 | 25% | 217 | 868 |
| 8 | 32 | 12.5% | 110 | 880 |
| 16 | 32 | 12.5% | 110 | 880 |
| 32 | 32 | 12.5% | 103 | 824 |

The fourth column belongs to the December run. The kernel read $2^{23}$ numbers that lay further and further apart, and added them:

```cpp
__global__ void sum_strided(const uint* x, uint* partial, size_t n, size_t stride) {
  uint sum = 0;
  size_t step = size_t(blockDim.x) * gridDim.x;
  size_t first = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = first; i < n; i += step)
    sum += x[i * stride];
  partial[first] = sum;
}
```

Compare the last column. If our counting is right, the memory should be equally busy in all rows, and nearly it is. The useful speed falls just as the count predicts, and it stops falling at a stride of 8. At a stride of 32 something small is added that the count does not know. The numbers are then spread over 1 GB, and we suspect the translation of addresses, but we have not tested it. The first row is a little low because the kernel is so short, 0.044 ms, that starting and ending it counts.

### Coalescing is not reuse

Two ideas are often mixed up. *Coalescing* asks how well the addresses of one instruction fit together. *Reuse* asks how often a number is used after it has been fetched. Transposing a matrix uses every number once; only coalescing can help. A matrix product uses every number many times; there, reuse is the great lever. A good answer in an interview names which of the two is meant.

**Quick exercise.** The columns of a matrix with 1,000 rows and 64 columns of FP32 numbers, stored by rows, are to be added up. In version A each warp reads 32 neighbours of one row. In version B lane $\ell$ reads row $\ell$ of one fixed column. How many sectors per load?

**Solution.** A needs 4. In B the addresses are $64\cdot4=256$ bytes apart, so 32. For the whole matrix, A moves 256 KB and B, without the help of a cache, 2 MB.

## Shared memory

### Tiling for reuse

What if the task itself wants a bad order? Transposing is the classical example. Entry $(r,c)$ of the input goes to $(c,r)$ of the output. If a warp reads along a row, it must write along a column, and the 32 outputs lie in 32 different sectors. If it writes well, it reads badly.

The way out is to collect a small square piece first. A block copies a **tile** of $32\times32$ numbers into its shared memory. It reads row by row, so well coalesced. Then all threads wait until the tile is complete. Then each warp writes one *row of the output*, which is a *column of the tile*. The bad access has moved from the slow memory into the shared memory, where every word can be reached equally fast.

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

Follow the tile of block $(1,0)$, that is `blockIdx.x = 1` and `blockIdx.y = 0`. It reads the rows 0 to 31 and the columns 32 to 63. In the output these numbers belong to the rows 32 to 63 and the columns 0 to 31. Therefore the two block numbers are exchanged after the barrier. Each of the $32\times8$ threads handles 4 rows, one after another, so that a block with 256 threads suffices for 1,024 numbers.

In the older run with a matrix of $4096\times4096$, the direct transpose reached 262 GB/s and this one 785 GB/s, three times as much and near the limit of the memory.

### Bank conflicts

Why is the declaration `tile[TT][TT + 1]`, with one unused column? Shared memory has a rule of its own. It consists of 32 **banks**. Think of 32 counters in a post office. Each bank can hand out one number of 4 bytes per tick. Neighbouring numbers lie in neighbouring banks: word $w$ is in bank $w\bmod32$, the remainder after division by 32.

If the 32 lanes want words from 32 different banks, all are served together. If two lanes want *different* words from the same bank, one of them has to wait for another round. This is a **bank conflict**. If $n$ different words are wanted from one bank, the access takes $n$ rounds. If several lanes want the *same* word, there is no conflict. The bank reads it once and distributes it.

Now read a column of `tile[32][32]`. Lane $\ell$ wants row $\ell$ and column $c$, so the word $32\ell+c$. Its remainder is $c$ for every lane. All 32 queue at the same counter: a 32-way conflict. With 33 words per row, lane $\ell$ wants word $33\ell+c$. Since $33=32+1$, the bank is

```math
(33\ell+c)\bmod32=(\ell+c)\bmod32 ,
```

and this is different for each lane. One unused column removes the conflict. For row reads nothing changes, since 32 neighbours are always in 32 banks.

The argument holds for numbers of 4 bytes and for 32 banks, which is the number for all chips in the present manual. Numbers of 8 or 16 bytes occupy several banks each and need their own count, which we do in the theory part. There we also meet a second remedy, the **swizzle**. It wastes no space: the number of row $r$ and column $c$ is stored in column $c\oplus r$, where $\oplus$ compares the binary digits of both numbers and writes a 1 where they differ. Large libraries use this.

Shared memory is scarce. A declaration in the kernel can use up to 48 KB per block. More, up to the limit of the chip, must be requested when the kernel is started and allowed explicitly with `cudaFuncSetAttribute`. And the more a block takes, the fewer blocks fit on the SM.

### How much does a conflict really cost?

Every tutorial says that bank conflicts are expensive. How expensive? The December run asked twice. The first kernel does nothing but read columns, 4,096 times:

```cpp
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
```

The second is a transpose as above, for $8192\times4136$ numbers, with the same three layouts. These are the medians, with the range over all 45 runs:

| layout | only column reads | whole transpose |
|---|---:|---:|
| 32 words per row | 2.171 ms (2.171–2.819) | 0.399 ms (0.392–0.406) |
| 33 words per row | 0.140 ms (0.139–0.141) | 0.342 ms (0.339–0.356) |
| 32 words, swizzled | 0.141 ms (0.140–0.142) | 0.342 ms (0.338–0.345) |

In the first kernel the conflict costs a factor of 15.5. We can convert the times into ticks. The SM performed 131,072 loads in 2.171 ms at 1.93 GHz, which is 32 ticks for each. So the 32 rounds really take place, one per tick. Without a conflict a load took 2 ticks and not one, so the gain is 16 and not 32. In the transpose, the same 32-way conflict costs only 17 percent. The transpose spends its time with the global memory, and most of the rounds at the banks are hidden behind it.

So the rule "avoid bank conflicts" is right, and padding costs nothing. But the statement "this kernel is slow because it has a 32-way conflict" needs evidence. Ask first which unit the kernel waits for. NVIDIA's own guide says that shared memory is usually worth optimizing only when there are many conflicts. This experiment shows an even milder case: many conflicts, and still another unit decided.

## Synchronization and the memory model

### Barriers

Threads of a block run at different speeds. If one thread needs what another has written, it must be sure that the writing is over. `__syncthreads()` gives this certainty. It is a **barrier**: nobody passes until all have come. Moreover, everything that a thread of the block has written before the barrier, in shared or global memory, can be read by the others after it.

A small simulation makes the rules visible. A thread is a Python generator, and each `yield` is a barrier. Between two barriers the threads run in random order. Everything that goes right must go right in *every* order.

```python
import random

class Broken(Exception):
    pass

def run_block(program, threads, seed=0):
    """Runs one block. A thread is a generator, and `yield name` is a barrier.
    Between two barriers the threads run in a random order. As in the manual, a
    barrier waits for all threads that have not ended."""
    order = random.Random(seed)
    alive = [program(t) for t in range(threads)]
    rounds = 0
    while alive:
        order.shuffle(alive)
        waiting = {}
        for thread in alive:
            try:
                waiting.setdefault(next(thread), []).append(thread)
            except StopIteration:
                pass
        if len(waiting) > 1:
            raise Broken({name: len(w) for name, w in waiting.items()})
        alive = [t for group in waiting.values() for t in group]
        rounds += len(waiting)
    return rounds

def reversed_copy(x, with_barrier, seed):
    n = len(x)
    box, out = [0] * n, [0] * n
    def thread(t):
        box[t] = x[t]
        if with_barrier:
            yield "all written"
        out[t] = box[n - 1 - t]
    run_block(thread, n, seed)
    return out == x[::-1]

x = [3, 1, 4, 1, 5, 9, 2, 6]
for barrier in (True, False):
    right = sum(reversed_copy(x, barrier, seed) for seed in range(100))
    print("with a barrier" if barrier else "without a barrier", right, "of 100 right")

def tree_sum(values, end_early=False, trace=False):
    # Shared memory starts with whatever the last block left there.
    n = 8
    s = [1000] * n
    def thread(t):
        if t >= len(values):
            if end_early:
                return
            s[t] = 0
        else:
            s[t] = values[t]
        yield "values are there"
        stride = n // 2
        while stride > 0:
            if t < stride:
                s[t] += s[t + stride]
            yield f"stride {stride} is done"
            if trace and t == 0:
                print("  stride", stride, "->", s[:stride])
            stride //= 2
    rounds = run_block(thread, n, seed=1)
    return s[0], rounds

print("sum and barriers:", tree_sum(x, trace=True))
print("five values, others store zero:", tree_sum(x[:5])[0])
print("five values, others end early: ", tree_sum(x[:5], end_early=True)[0])

def skip(t):
    if t < 5:
        yield "first"
    yield "second"
try:
    run_block(skip, 8)
except Broken as problem:
    print("threads wait at different barriers:", problem)
```

The first task writes eight numbers into shared memory and reads them in reverse. With the barrier all 100 random orders are right, and without it none is. Then comes a sum by pairs, to which we return under "Reduction". The last three lines show what happens if threads do not take part, and here one must be exact.

**What if a thread ends early?** Many texts say that the block then hangs, because the missing thread never reaches the barrier. The older edition of this chapter said so too. The present manual says something else: the function waits until all threads *that have not ended* reach the same call or end. So this piece of code does not hang:

```cpp
if (global_index >= n) return;                   // some threads exit...
shared[threadIdx.x] = input[global_index];
__syncthreads();                                 // ...and never reach the barrier
```

It is usually wrong nevertheless, for another reason. The threads that have left have not written their places in shared memory. The next step reads what the previous block left there. In the simulation the sum of five values becomes 3,014 and not 14. So the remedy of the old edition remains the right one. All threads stay and put a value there that does not change the result, the **identity** of the operation. For a sum it is zero:

```cpp
shared[threadIdx.x] = global_index < n ? input[global_index] : 0.0f;
__syncthreads();
```

**What if a thread skips a barrier but lives on?** Then some threads wait at one barrier and the others at another. This is forbidden. A barrier may stand inside an `if` only if the condition has the same value for the whole block. The manual warns that otherwise the program may hang or do something unintended.

"May" is the dangerous word. We wrote both mistakes on purpose, and also a kernel without a needed barrier, and ran them on the RTX 3090. All three gave the right result every time. The section on errors shows what the checking tools said about them. A test that passes does not show that the synchronization is right.

In the tiled matrix product that comes later, each round has two barriers. The first stands between filling the tiles and reading them. The second stands between reading and filling them again. If the second is missing, a fast thread may overwrite a number that a slower one still needs. This is a **race**: two threads use the same place, at least one of them writes, and nothing fixes the order.

### Between blocks

Within a kernel there is no barrier for all blocks. Can one build it, with a counter in the global memory on which every block waits? Imagine a grid of 1,000 blocks on a chip with room for 300. The first 300 arrive and wait for the other 700. These cannot start, because no place becomes free. The program waits forever. This is a **deadlock**.

So an algorithm with several phases starts several kernels, one after another in the same queue. Kernels in one queue run in order, and the second sees everything that the first has written. Newer chips offer two exceptions. **Cooperative launches** guarantee that all blocks of a grid live at the same time, if the grid is small enough. **Clusters** (compute capability 9.0 and later) are small groups of neighbouring blocks, portable up to 8 blocks, that are placed together and may synchronize.

### Atomics and memory ordering

Two threads want to add 1 to the same counter that contains 5. Both read 5, both compute 6, both write 6. One addition is lost. An **atomic operation** such as `atomicAdd` performs reading, changing and writing as one step that nobody can interrupt. Both additions then count. There are also `atomicMax`, `atomicCAS` (compare and swap: write the new value only if the old one is still what I expected) and others.

Atomic operations on the *same* address must be done one after another. If a million threads add to one number, the result is right and the speed is that of a single address. This is **contention**. The remedy is **privatization**: every block counts in its own shared memory, and adds its result to the global one only once at the end. A **histogram**, which counts how often each value occurs, shows the pattern:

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

The December run compared this with direct counting in global memory, for $2^{24}$ bytes:

| data | counters in global memory | private counters |
|---|---:|---:|
| random bytes, 256 values | 4.5 ms | 0.048 ms |
| all bytes equal | 9.5 ms | 0.046 ms |

Private counters are 90 and 200 times faster. The second row surprised us in one point. We expected that equal bytes, where all 32 lanes hit the same counter, would also slow down the private version. They did not. We have not found out why, and only note that intuition about contention should be measured.

Adding *floating-point* numbers atomically has another disadvantage. Rounding makes the sum depend on the order (Chapter 6), and the order in which threads arrive changes from run to run. The last digits then differ between runs. Integers do not have this problem.

**Being atomic is not enough to pass on a message.** Block 0 writes 64 numbers and then sets a flag. Block 1 waits for the flag and reads the numbers. Even if the flag is atomic, block 1 might see the flag *before* it sees the numbers, because the hardware may let writes to different addresses become visible in another order. Two words repair this. The writer sets the flag with **release**: everything I have written before must be visible to whoever sees this flag. The reader reads it with **acquire**: nothing that follows may be read earlier. Together they put "written" before "read".

```cpp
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
```

In 200 runs no number was wrong. (The two blocks must live at the same time. With a grid of two on an empty card this was so, but the programming model does not promise it.)

**How far must the news travel?** A second choice is the **scope**. It names the threads that are concerned: the block, the cluster, the device or the whole system. A device-wide release must bring the writes to the L2 cache, where all SMs can see them. A release within the block needs only the SM. Choose the smallest scope that contains all partners. A preprint by Biglari and Zhao (2026) measured this cost in programs for language models: on an H100, the fence that orders a write took more than three times as long as a read from the shared memory of a neighbouring SM.

A **fence**, `__threadfence()` or `cuda::atomic_thread_fence`, orders the memory operations of one thread. It is not a barrier, for it waits for nobody, and it does not repair a race between ordinary reads and writes.

### Warp-level primitives

The lanes of a warp can exchange numbers directly between their registers, without any memory. This is a **shuffle**. `__shfl_sync(mask, v, s)` gives each lane the value `v` of lane `s`. `__shfl_down_sync(mask, v, d)` takes it from the lane that is `d` higher, and `__shfl_xor_sync(mask, v, d)` from the lane whose number differs in the binary digit `d`.

The mask has one bit for each lane that takes part. All these lanes must execute the call with the same mask (lanes that have ended are ignored). For a whole warp it is `0xffffffff`.

With shuffles a warp can add its 32 numbers in five steps:

```cpp
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;  // lane 0 holds the warp's sum
}
```

Try it with 8 lanes and the numbers 3, 1, 4, 1, 5, 9, 2, 6. The distances are then 4, 2 and 1. After distance 4 the first four lanes hold $3+5=8$, $1+9=10$, $4+2=6$ and $1+6=7$. After distance 2, lanes 0 and 1 hold $8+6=14$ and $10+7=17$. After distance 1, lane 0 holds 31. (The other lanes hold sums that nobody needs.) With the `xor` version every lane ends with 31.

Other functions let the warp vote. `__ballot_sync` collects one yes or no from each lane in a number of 32 bits, `__any_sync` and `__all_sync` tell whether somebody or everybody said yes, and `__match_any_sync` finds the lanes with equal values. Since compute capability 8.0 some reductions of integers over a warp are a single instruction. **Cooperative groups** are a C++ library that offers all this with types for warps, parts of warps, blocks and grids.

## Occupancy and latency hiding

### What limits residency

In the toy machine, more places per SM hid more waiting. The number of warps that live on a real SM, divided by the largest possible number, is called **occupancy**. A block lives on an SM only if everything it needs is free. There are four conditions, and the tightest one decides.

First the registers. An SM has 65,536 registers of 4 bytes. A block with 256 threads and 64 registers per thread needs $256\cdot64=16{,}384$, so four blocks fit. Then the shared memory: divide what the SM has by what the block takes. Then the number of warps, 48 on the RTX 3090 and 64 on the H100. And finally the number of blocks, 16 and 32.

**Worked example.** On the RTX 3090 a kernel needs 64 registers per thread, 256 threads per block and 16 KB of shared memory. The registers allow 4 blocks, the shared memory $\lfloor100/16\rfloor=6$, and the warps $48/8=6$. The registers decide. Four blocks have 32 warps, and the occupancy is $`32/48=67\%`$. If the compiler managed with 48 registers, five blocks would fit, and the occupancy would be 83 percent. The register-blocked matrix product below was compiled to 66 registers and uses 8 KB. The registers are handed out in groups of 8 per thread, so 66 counts as 72. Then $65536/(72\cdot256)=3.6$, so three blocks fit, with 24 warps and an occupancy of 50 percent.

```python
# Limits of one multiprocessor from the CUDA Programming Guide 13.5, tables 33, 34.
LIMITS = {
    "8.0 (A100)": dict(blocks=32, warps=64, shared_kb=164),
    "8.6 (RTX 3090)": dict(blocks=16, warps=48, shared_kb=100),
    "9.0 (H100)": dict(blocks=32, warps=64, shared_kb=228),
    "10.7 (Rubin)": dict(blocks=16, warps=32, shared_kb=328),
}

def occupancy(chip, threads, registers, shared_kb):
    """Resident blocks, warps, share of the maximum, and the tightest limit.
    Registers are handed out in steps of 8 per thread."""
    limit = LIMITS[chip]
    warps = -(-threads // 32)
    registers = -(-registers // 8) * 8
    fits = {
        "registers": 65536 // (registers * 32 * warps),
        "warps": limit["warps"] // warps,
        "block slots": limit["blocks"],
    }
    if shared_kb:
        fits["shared memory"] = int(limit["shared_kb"] // shared_kb)
    tightest = min(fits, key=fits.get)
    blocks = fits[tightest]
    return blocks, blocks * warps, blocks * warps / limit["warps"], tightest

cases = [("8.6 (RTX 3090)", 256, 64, 16), ("8.6 (RTX 3090)", 256, 48, 16),
         ("8.6 (RTX 3090)", 256, 66, 8), ("8.6 (RTX 3090)", 32, 16, 0),
         ("8.6 (RTX 3090)", 256, 16, 48), ("9.0 (H100)", 256, 32, 0),
         ("9.0 (H100)", 384, 168, 96), ("10.7 (Rubin)", 256, 32, 0)]
for chip, threads, registers, shared in cases:
    b, w, share, why = occupancy(chip, threads, registers, shared)
    print(f"{chip:15s} {threads:4d} threads {registers:4d} registers {shared:3d} KB:"
          f" {b:2d} blocks {w:2d} warps {share:4.0%}  limit: {why}")
```

| chip | block | registers | shared | blocks that fit | occupancy | limit |
|---|---:|---:|---:|---:|---:|---|
| RTX 3090 | 256 | 64 | 16 KB | 4 | 67% | registers |
| RTX 3090 | 256 | 48 | 16 KB | 5 | 83% | registers |
| RTX 3090 | 256 | 66 | 8 KB | 3 | 50% | registers |
| RTX 3090 | 32 | 16 | – | 16 | 33% | number of blocks |
| RTX 3090 | 256 | 16 | 48 KB | 2 | 33% | shared memory |
| H100 | 256 | 32 | – | 8 | 100% | registers and warps |
| H100 | 384 | 168 | 96 KB | 1 | 19% | registers |
| Rubin | 256 | 32 | – | 4 | 100% | warps |

The compiler reports registers and shared memory with `nvcc -Xptxas=-v` or `--resource-usage`. The function `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and the program Nsight Compute do the calculation for you.

### Why maximum occupancy is not the goal

Occupancy is a means. The goal is to hide the waiting. **Little's law** tells how much must be on its way at every moment. Suppose that a street lets 10 cars per minute pass and each car needs 5 minutes for it. Then 50 cars are on the street. In the same way,

```math
\text{bytes on their way}=\text{bytes per second}\cdot\text{seconds that each needs}.
```

For 1 TB/s and 500 ns these are $10^{12}\cdot500\cdot10^{-9}=500{,}000$ bytes. If each request carries 32 bytes, about 15,600 requests must be open at every moment.

Where do they come from? There are three sources, and they multiply:

```math
c=(\text{resident warps})\cdot(\text{open requests per warp})\cdot(\text{bytes per request}).
```

One can keep more warps on the SM. One can let each warp request several numbers before it uses the first; this is called **instruction-level parallelism**. Or one can load 16 bytes per lane instead of 4. For the memory it is all the same. But the first way needs registers for every warp, and the others may need fewer.

The December run tested this on the RTX 3090. The kernel adds numbers. The program decides how many warps live on each SM, how many loads a warp requests at once, and how wide they are:

```cpp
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
```

The trick is the variable `wait`. It is always zero, but the compiler cannot know this. So no warp can request the next group before the last one has arrived, and the number of open requests is exactly what we want.

| warps per SM (occupancy) | one load of 4 bytes | four loads of 4 bytes | one load of 16 bytes |
|---:|---:|---:|---:|
| 1 (2%) | 35 GB/s | 123 | 132 |
| 2 (4%) | 69 | 240 | 261 |
| 4 (8%) | 137 | 454 | 498 |
| 8 (17%) | 269 | 745 | 802 |
| 12 (25%) | 394 | 838 | 854 |
| 16 (33%) | 511 | 862 | 863 |
| 24 (50%) | 703 | 872 | 874 |
| 48 (100%) | 848 | 874 | 874 |

Within a start of the program, single runs were up to about 30 percent slower than the median, mostly in the slow first rows; we suspect the desktop. The medians of the three starts agreed within 1 percent, except for the very first entry, where they were 32, 35 and 35.

This is Lena's first story. With one warp per SM she gets 35 GB/s, although nothing is wrong with her code. And the table contains the answer to a favourite interview question. A kernel with 25 percent occupancy and wide loads (854) is as fast as one with 100 percent and narrow loads (848). At 50 percent, everything is reached. More occupancy brings nothing.

Can we predict these numbers? The first row gives the time of a round trip. There are 82 warps with 128 bytes each on the way, and they achieve 35 GB/s:

```math
\frac{82\cdot128\ \text{bytes}}{35\cdot10^9\ \text{bytes/s}}\approx300\ \text{ns}.
```

This agrees well with the chain of addresses from the first part of this chapter, 554 ticks at 1.93 GHz, which is about 287 ns. The two measurements have nothing in common except the memory. Now assume that the time stays the same and that the speed cannot exceed 874 GB/s, the largest value that we observed:

```python
# Measured on an RTX 3090 (see the text): warps per SM -> useful GB/s.
one_word = {1: 35, 2: 69, 4: 137, 8: 269, 12: 394, 16: 511, 24: 703, 48: 848}
four_loads = {1: 123, 2: 240, 4: 454, 8: 745, 12: 838, 16: 862, 24: 872, 48: 874}
wide_load = {1: 132, 2: 261, 4: 498, 8: 802, 12: 854, 16: 863, 24: 874, 48: 874}
sms, peak = 82, 874
# The slowest point fixes the time of one round trip.
round_trip = sms * 128 / one_word[1]
print(f"round trip from the first point: {round_trip:.0f} ns")
print(f"bytes in flight needed for {peak} GB/s: {peak * round_trip / 1000:.0f} KB")
for name, data, size in (("1 x 4 bytes", one_word, 128),
                         ("4 x 4 bytes", four_loads, 512),
                         ("1 x 16 bytes", wide_load, 512)):
    for warps, got in data.items():
        flight = sms * warps * size
        predicted = min(peak, flight / round_trip)
        print(f"{name:12s} {warps:2d} warps/SM {flight / 1000:7.1f} KB: "
              f"predicted {predicted:4.0f}, measured {got:4d}, "
              f"ratio {got / predicted:.2f}")
```

![Measured bandwidth against the bytes in flight. All three ways to reach the same number lie near one curve.](../diagrams/gpu-bytes-in-flight.svg)

With a single calibration, 24 measured points are predicted with an error of at most 19 percent. The largest errors lie at the bend, where requests begin to wait for each other and the assumption of a constant time fails. The simple law is not the whole truth, but it tells where to look.

Why do we take 874 as the limit and not 936? During the measurement, `nvidia-smi` reported a memory clock of 9,501 MHz. The data sheet number belongs to a data rate of 19.5 billion transfers per second, which would be 9,750 MHz. The card lowers this clock for compute programs. At 9,501 MHz the peak is $2\cdot9.501\cdot10^9\cdot48\approx912\cdot10^9$ bytes per second, and we reach 96 percent of it.

High-performance matrix products go this way to the end. They run with few warps and very many registers per thread, hold large pieces of the result there, and hide the waiting with many loads per warp and with copies in the background. Low occupancy is a problem only if there are *also* too few open requests. In a profile this looks as follows: the warps wait for memory, the issue slots are empty, and the memory itself is not busy.

**Wave quantization.** A grid runs in waves. If each of 82 SMs takes 4 blocks, a wave has 328 blocks. A grid with 330 blocks needs a second wave for the last two, and in the simplest picture twice the time. Either choose sizes that fill the waves, or let a few long-living blocks fetch one piece of work after another. In the theory part we calculate this.

**Quick exercise.** A kernel on an H100 uses 256 threads per block, 40 registers per thread and 60 KB of shared memory. What is its occupancy, and which change helps most?

**Solution.** Registers: $65536/(40\cdot256)=6.4$, so 6. Shared memory: $228/60=3.8$, so 3. Warps: 8. Three blocks fit, 24 of 64 warps, 37.5 percent. Fewer registers would change nothing. With 57 KB, four blocks would fit. But first ask whether the kernel waits for memory at all.

## The roofline model

### Two limits

A kernel is slower than hoped. Before changing it, count two things: the arithmetic and the bytes. Let $W$ be the number of floating-point operations and $Q$ the number of bytes that pass the boundary we look at, for example between the global memory and the chip. A multiply-add counts as two operations. Let $\Pi$ be the highest rate of the arithmetic in operations per second and $\beta$ the highest rate of the memory in bytes per second. The time $t$ is at least the time for each of the two alone:

```math
t\ge\frac W\Pi,\qquad t\ge\frac Q\beta .
```

This holds even if both happen at the same time, for then the longer one still has to be finished. What does it mean for the speed $W/t$? Divide $W$ by each of the two times. The first gives $\Pi$. The second gives $W\beta/Q$. The speed is below both:

```math
\frac Wt\le\min\left(\Pi,\ I\beta\right),\qquad I=\frac WQ .
```

The quotient $I$, operations per byte, is the **arithmetic intensity**. This is the **roofline model** of Williams, Waterman and Patterson (2009). For small $I$ the limit rises with $I$: the kernel is **memory-bound**. For large $I$ it is flat at $\Pi$: the kernel is **compute-bound**. The two parts meet at $I^\star=\Pi/\beta$, the **ridge point**. For the RTX 3090 with FP32 this is the 38 that we calculated, and for the H100 with BF16 it is 295. (Chapter 98 uses the same letters.)

![The roofline of an H100 for BF16 with four kernels of this chapter. Both axes are logarithmic.](../diagrams/gpu-roofline.svg)

A kernel can lie *below* the roof for many reasons: too few bytes on their way, waiting at barriers, sectors that are only partly used. It cannot lie above. If a measurement does, something was counted wrongly, or the data came from a cache.

**Worked example.** A device can do 20 trillion FP32 operations and move 1 trillion bytes per second. The ridge is at 20. SAXPY does 2 operations per element. It reads two numbers and writes one, 12 bytes. So $I=2/12=1/6$, and the roof is at $\frac16\cdot10^{12}$ operations per second, less than one percent of the peak. If one measures $0.1\cdot10^{12}$, this is 60 percent of what is possible for this kernel. Use the measured bytes if a part of the data comes from a cache.

A product of two $n\times n$ matrices needs about $2n^3$ operations. If both inputs are read once and the output is written once, $12n^2$ bytes move in FP32, and $I=n/6$. For $n=60$ this is 10 and for $n=6{,}000$ it is 1,000. The operations grow faster than the data. This is why matrix products can use the arithmetic of a GPU, and additions of vectors cannot. But the count assumes that every number is fetched only once. A bad program fetches it many times. Then the roof from the *ideal* bytes tells what good reuse could bring, and the roof from the *measured* bytes tells what is possible with the reuse that the kernel has.

### Compare two matrix products with the same operation count

Multiply an $8192\times4096$ matrix by a $4096\times4096$ matrix. Then multiply a $64\times4096$ matrix by one of size $4096\times524288$. Call the three sizes $M$, $K$ and $N$, where $K$ is the inner one. Each of the $MN$ outputs needs $K$ multiply-adds, so there are $2MNK$ operations. Both products have the same number, 274,877,906,944.

Now the bytes in FP16, with 2 bytes per number: $2(MK+KN+MN)$. The first product moves 167,772,160 bytes, the second 4,362,600,448. The intensities are 1,638 and 63.

On a machine with 989 TFLOP/s and 3.35 TB/s, the ridge is at 295. So the first product can be limited by the arithmetic, and the second is limited by the memory, at $63\cdot3.35=211$ TFLOP/s. The same number of operations, the same type of numbers, and the best possible speeds differ by almost a factor of five. The shape decides. In reality the size of the tiles, the number of blocks and the caches also matter. Measure both, and compare the measured bytes with this count.

**Scaling the whole program.** Suppose that a kernel takes the share $f$ of the total time and becomes $s$ times faster. Set the old time to 1. The rest, $1-f$, stays, and the kernel now takes $f/s$. The program becomes faster by the factor

```math
\frac1{(1-f)+f/s} .
```

This is **Amdahl's law**. If a kernel takes 5 percent of the step and becomes infinitely fast, the program gains a factor of $1/0.95\approx1.053$. So look first at how much time a kernel takes, and only then at how bad it is.

## Canonical parallel algorithms

Almost every kernel is built from a few patterns: adding many numbers to one, prefix sums, packing, counting, sorting, and matrix products. We take them in this order, because each one uses the one before.

### Reduction

We want the sum of $n$ numbers. One worker needs $n-1$ additions, one after another. With many workers we add in pairs: 8 numbers become 4 sums, then 2, then 1. In general $\log_2n$ rounds are enough. The simulation above showed the rounds for the numbers 3, 1, 4, 1, 5, 9, 2, 6: first 8, 17, 6, 7, then 14, 17, then 31. Operations of this kind, which turn many numbers into one, are called **reductions**. The maximum and the product are others.

A real kernel does not begin with the pairs. First every thread runs through its own part of the array with the grid-stride loop and adds what it finds. With 256 threads and a million numbers this is nearly the whole work, and nobody waits. Only then are the 256 partial sums combined:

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

The block size must be a power of two. With three threads, the first `stride` would be 1, and the third partial sum would be lost. The length of the array can be anything, because a thread without data contributes zero. Note where the `if` stands: it decides who adds, not who waits. All threads reach every barrier.

Two weaknesses of older versions are avoided. If the partners in a round are `tid` and `tid + stride` with growing distances, the active threads are scattered over all warps, and each warp is partly empty. Here the active threads are always the first ones, so whole warps are either busy or idle. And no thread is idle at the beginning, because each one has first added many numbers.

Each block leaves one partial sum. A second start of the same kernel, with a single block, adds these.

**With shuffles.** The last five rounds of the tree happen inside one warp. They need no shared memory and no barriers. In the second version each warp first adds its 32 numbers with shuffles, writes one number to the shared memory, and then the first warp adds these numbers, again with shuffles:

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

Here the block size must be a multiple of 32, because the mask names all 32 lanes. (The array has 32 places, one for each warp of the largest possible block.)

In the older run with $2^{24}$ numbers, the first version took 0.20 ms and the second 0.10 ms. The second moves 67 MB in 0.1 ms, so about 670 GB/s. It is near the limit of the memory, where a reduction should be. Both results agreed with a sum in 64 bits; the difference divided by $\sqrt n$ was about $2\cdot10^{-7}$. The tree is not only fast but also more exact than a loop. A rounding error is made in every addition, and each number passes through about $\log_2n$ additions of the tree and through up to $n$ of the loop (Chapter 6).

**Ownership argument.** Why is the result right? Two facts are enough. Every element is added to exactly one partial sum; this is the argument of the grid-stride loop. And in every round, place $t$ with $t$ smaller than the stride takes in place $t+\text{stride}$, so each of the upper places is used exactly once and the sum of the lower places stays the total. When the stride is done with 1, place 0 holds everything. The argument exchanges the order of additions. For exact numbers this is allowed. For floating-point numbers it changes the last digits. So the result depends on the number of blocks. If the bits must be the same in every run, fix the launch and use no floating-point atomics.

For real work use the library **CUB** (`DeviceReduce`), which is tuned for each chip. Write your own version to learn, or to merge the reduction with another kernel.

### Scan

A **prefix sum** or **scan** replaces each number by the sum of those before it. For 3, 1, 4, 1, 5, 9, 2, 6 the *exclusive* scan is 0, 3, 4, 8, 9, 14, 23, 25; the *inclusive* one also counts the number itself. As a formula, $y_i=\sum_{j< i}x_j$ or $\sum_{j\le i}x_j$.

What is it good for? If each of many threads produces a different number of outputs, the scan of these counts tells each thread where its outputs begin. So one can pack results without gaps, sort, and build sparse matrices. A recurrence, in which each step needs the one before, can sometimes be written as a scan too (Chapter 19).

At first sight a scan looks hopelessly sequential, because the last output needs all inputs. The method of Blelloch goes through a tree twice. *Upward*, neighbouring sums are added in pairs, as in the reduction. *Downward*, each node learns the sum of everything to its left. The root has nothing to its left, so it gets 0. A node passes its own prefix to its left child. The right child has in addition the whole left child before it, so it gets the prefix plus the sum of the left child.

```python
from itertools import accumulate

def scan_steps(x, trace=False):
    """Exclusive sums with the tree of Blelloch; the length is a power of two."""
    t, m = list(x), len(x)
    additions, d = 0, 1
    while d < m:
        # Upward: every pair of neighbouring sums of length d becomes one.
        for end in range(2 * d - 1, m, 2 * d):
            t[end] += t[end - d]
            additions += 1
        d *= 2
        if trace:
            print("  up  ", t)
    t[m - 1] = 0
    while d > 1:
        d //= 2
        # Downward: the left child gets the prefix of its parent, the right
        # child gets this prefix plus the sum of the left child.
        for end in range(2 * d - 1, m, 2 * d):
            t[end - d], t[end] = t[end], t[end] + t[end - d]
            additions += 1
        if trace:
            print("  down", t)
    return t, additions

x = [3, 1, 4, 1, 5, 9, 2, 6]
sums, additions = scan_steps(x, trace=True)
assert sums == [0] + list(accumulate(x))[:-1]
print("additions:", additions)

def split_by_bit(keys, bit):
    """Moves keys with a zero at this bit to the front and keeps the order."""
    zero = [1 - (k >> bit & 1) for k in keys]
    before = [0] + list(accumulate(zero))[:-1]
    zeros = sum(zero)
    out = [None] * len(keys)
    for i, k in enumerate(keys):
        # A one stands behind all zeros and behind the ones before it.
        out[before[i] if zero[i] else zeros + i - before[i]] = k
    return out

keys = [5, 3, 6, 1, 4, 2, 7, 0]
for bit in range(3):
    keys = split_by_bit(keys, bit)
    print("sorted by the lowest", bit + 1, "bit(s):", keys)
assert keys == sorted(keys)
```

The first six lines of the output show the array after each round. The upward rounds end with 31 at the last place. It is replaced by 0, and three downward rounds give the result. The method needs $n-1$ additions upward and as many downward, 14 for 8 numbers. A single worker needs 7. So the total work is only twice as large, and there are $2\log_2n$ rounds. In CUDA, two numbers per thread:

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

Compare it with the Python version. The variables `ai` and `bi` are the ends of the left and the right child. The barrier at the beginning of each round makes sure that the last round is complete.

There is a simpler method by **Hillis and Steele**. In round one everybody adds the number at distance 1 to the left, then at distance 2, 4 and so on. It needs only $\log_2n$ rounds, but up to $n$ additions in each. If there are as many processors as numbers, for example in a warp, it is the better choice.

An array larger than a block is scanned in pieces: scan each block, scan the totals of the blocks, and add to each block the total of all blocks before it. CUB does it in one pass. Each block looks back at the published totals of the blocks before it instead of waiting for a separate step ("decoupled look-back", Merrill and Garland, 2016). The kernel above has bank conflicts when the distances grow. Production versions add unused places as in the transpose.

### Packing, counting and sorting

**Compaction** keeps only the elements with a certain property and packs them. Give each element a flag, 1 for keep and 0 for drop. The inclusive scan of the flags counts the kept elements up to each place. So an element that is kept goes to the place "count minus one". This kernel does it within one block, with the method of Hillis and Steele:

```cpp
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
```

By hand for 3, −1, 0, 5, 8, −2, 7, 1. The flags are 1, 0, 0, 1, 1, 0, 1, 1. After distance 1: 1, 1, 0, 1, 2, 1, 1, 2. After distance 2: 1, 1, 1, 2, 2, 2, 3, 3. After distance 4: 1, 1, 1, 2, 3, 3, 4, 5. So 3 goes to place 0, 5 to place 1, 8 to place 2, 7 to place 3 and 1 to place 4. The kernel gave the same as a loop on the CPU for 8, 100 and 1,000 numbers.

Why are there two barriers in each round? Each thread first reads its left partner's *old* value into a register. After the first barrier all have read, and everybody may write. After the second all have written, and the next round may begin. With one barrier, a thread could read a value that has already been changed in this round.

**Histograms** we have seen: private counters, then one addition per value and block.

**Sorting** can be built from compaction. Look only at the lowest binary digit of each key. Move all keys with a 0 to the front and those with a 1 behind them, and keep the order otherwise. Then do the same with the next digit. After the last digit the keys are sorted. This is **radix sort**. In the program above, the keys 5, 3, 6, 1, 4, 2, 7, 0 become 6, 4, 2, 0, 5, 3, 1, 7 after the first digit, then 4, 0, 5, 1, 6, 2, 3, 7, and then 0 to 7. Keeping the order is essential. Otherwise the second pass would destroy what the first has achieved. Real versions take several digits at a time, for example 8, with a histogram of 256 values and a scan of it. For keys with 32 digits these are 4 passes, each of which reads and writes all data once.

### Matrix multiplication

Let $A$ have the size $M\times K$ and $B$ the size $K\times N$. The product $C$ has $MN$ entries, and each is a sum of $K$ products. We follow the way from a simple kernel to a good one.

**Naive.** One thread computes one entry of $C$. It loads $2K$ numbers from global memory for $2K$ operations. Each element of $A$ is loaded $N$ times and each element of $B$ $M$ times, unless a cache helps. The intensity is a quarter operation per byte.

**Tiled.** A block computes a square of $32\times32$ outputs. It goes through the inner dimension in steps of 32. In each step it loads a $32\times32$ piece of $A$ and one of $B$ into shared memory, one element of each per thread. Then every thread does 32 multiply-adds with numbers from the shared memory:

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

Each number that comes from the global memory is now used by 32 threads. The traffic falls by a factor of 32. Places outside the matrix are filled with zeros, so that all threads can do the same.

**Register blocking.** Now the shared memory becomes the limit. For every multiply-add a thread reads two numbers from it. The same idea helps again, one level higher. Let each thread compute a small square of $T_M\times T_N$ outputs and keep them in registers. For one value of $k$ it needs $T_M$ numbers of $A$ and $T_N$ of $B$, and performs $T_MT_N$ multiply-adds. With $4\times4$ these are 16 multiply-adds for 8 reads, not 1 for 2. The kernel in `cuda/kernels.cu` uses blocks of $64\times64$ outputs, $16\times16$ threads and steps of 16 along $K$. The piece of $A$ is stored transposed, so that the four numbers a thread needs lie side by side:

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

These are the results of the older run for $1024\times1024\times1024$:

| program | speed | share of the FP32 peak, 35.6 TFLOP/s |
|---|---:|---:|
| naive | 2.2 TFLOP/s | 6% |
| tiled | 2.5 TFLOP/s | 7% |
| register-blocked | 6.9 TFLOP/s | 19% |
| cuBLAS through PyTorch, $1024^3$ | 18.4 TFLOP/s | 52% |
| cuBLAS through PyTorch, $4096^3$ | 21.8 TFLOP/s | 61% |

The naive kernel is better than its count suggests, because at this size the caches provide much of the reuse. (With a quarter operation per byte and 936 GB/s, only 0.23 TFLOP/s would be possible.) NVIDIA's library **cuBLAS** gets much further. Libraries of this kind use larger squares in the registers, load the next tile while they compute the current one, use loads of 16 bytes and conflict-free layouts, and distribute the work over the warps to suit the hardware. All of it is the same idea at every level: *bring a number once to the faster place and use it as often as possible there.*

**Library first.** For an ordinary matrix product use cuBLAS or cuBLASLt, for example through PyTorch. Write your own only to merge further operations into it (a bias, an activation, a quantization), for unusual formats, or for research. Help the library with good sizes: multiples of 64 or 128 allow full tiles. A vocabulary of 50,257 entries is often filled up to 50,304, which is a multiple of 64. Products with one very small dimension, as when a language model writes one token at a time, are limited by memory and need other kernels.

### Tensor cores

A **tensor core** is a unit that multiplies whole small matrices. On Ampere chips a warp can compute $D=AB+C$ for $16\times16$ matrices with one instruction. The inputs are FP16 or BF16, and the sums are collected in FP32, so that not every addition rounds to 16 bits. One such instruction contains $16^3=4{,}096$ multiply-adds.

The programming interface **WMMA** (warp matrix multiply-accumulate) works for whole warps. A *fragment* is a small matrix that is spread over the registers of the 32 threads. Which thread holds which element is not revealed. There are three functions, one to load a fragment, one to multiply and one to store:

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

Each warp computes one $16\times16$ square of the output and reads directly from global memory. If a warp has no work, all its lanes end together. This is necessary: the PTX manual declares the matrix instructions undefined if some lanes of the warp have ended.

This simple kernel reached 12.6 TFLOP/s in the older run, almost twice the register-blocked FP32 version. The peak of the RTX 3090 for FP16 inputs with FP32 sums is 71 TFLOP/s. So it uses 18 percent. A better kernel would collect the data in shared memory, load in the background and give each warp a larger square.

The largest error against a computation in 64 bits was 0.045, with outputs of a typical size of $\sqrt{1024}=32$. This is a relative error of about $10^{-3}$. It has the size that one expects from rounding the inputs to FP16. FP16 has a relative rounding error of up to $2^{-11}\approx4.9\cdot10^{-4}$, and FP32 sums are far more exact.

Below WMMA there are PTX instructions, `mma.sync` since Ampere and `wgmma` on Hopper, with more control. Libraries such as CUTLASS use them. The last part of this chapter explains the newer ones.

## Streams, transfers, and asynchrony

Up to now we looked into one kernel. A program is a sequence of copies and kernels, directed by the host. Here the most common waste is an idle GPU.

### Streams and events

A **stream** is a queue of work for the GPU: copies, kernels and markers. What is in one stream runs in order. What is in different streams *may* overlap, if the hardware has free units.

Overlap requires independence. If a kernel needs the result of a copy, both belong in the same stream, or the dependency must be stated. For this there are **events**. `cudaEventRecord` puts a marker into a stream. `cudaStreamWaitEvent` lets another stream wait until the marker has been passed. Two events can also measure time: `cudaEventElapsedTime` gives the time between them on the device. That is the right way to time a kernel. The clock of the host would only measure how long it takes to put the kernel into the queue.

A kernel started without a stream goes into the *default stream*. In its old form this stream waits for the others and makes the others wait. A program with several streams should create them explicitly or choose the per-thread default stream when it is compiled.

**By hand.** A batch needs 3 ms to be copied and 8 ms to be computed. In one stream each batch takes 11 ms. With one stream for copies and one for kernels, batch 2 is copied while batch 1 is computed. After the start a result appears every 8 ms. Now two buffers are needed, one that is being read by the kernel and one that is being filled. If the CPU needs additional 7 ms to prepare a batch, that can overlap as well, with a third buffer. The slowest of the three steps decides, and the other two are hidden.

### Host-device transfers

Ordinary memory of the host is *pageable*. The operating system may move it or write it to the disk. A copy unit cannot work with memory that may disappear. So the driver first copies the data into a buffer of its own. **Pinned** (page-locked) memory, requested with `cudaMallocHost`, stays where it is. The copy unit reads it directly, and only with pinned memory does `cudaMemcpyAsync` really run in the background. With pageable memory it works correctly but, as the guide says, falls back to synchronous behaviour.

In the December run a copy of 268 MB to the device reached 9.8 GB/s from pageable and 12.3 GB/s from pinned memory. The difference in speed is moderate. The more important gain is the overlap. In PyTorch, `pin_memory=True` in the data loader and `tensor.to(device, non_blocking=True)` are the two switches, and both are needed. Pinned memory is taken away from the operating system. Too much of it makes the whole computer slow.

**Synchronization points.** Some lines look harmless and make the host wait until the GPU has finished everything: `.item()`, `.cpu()`, printing a tensor, an `if` that depends on a value of a GPU tensor, `cudaMemcpy` without `Async`. The host normally runs ahead and keeps the queue full. A `loss.item()` in every step takes this lead away, and the GPU then waits for the host between the steps.

**Unified and managed memory.** Host and device share one range of addresses, so an address tells where the data lie. **Managed memory**, from `cudaMallocManaged`, goes further. Both sides may use it, and the pages move to whoever touches them. This is convenient. But a page that is missing interrupts the kernel until it has arrived. `cudaMemPrefetchAsync` brings the pages beforehand. On systems in which CPU and GPU are joined by NVLink-C2C, such as Grace Hopper, the hardware can also read the other memory without moving pages.

One address space does not mean one speed. Graddon and colleagues (preprint, 2026) measured on a GB200 a simple vector kernel of 256 MB with managed memory: 14 GB/s when the data had last been touched by the CPU, and more than 4,500 GB/s after prefetching. The program was the same. Only the place of the data differed.

**Allocation.** `cudaMalloc` and `cudaFree` are slow and can make the host wait. Frameworks therefore keep freed memory and give it out again. PyTorch's allocator does this in blocks. If the free pieces are too small for a new tensor, one gets an "out of memory" error although enough memory is free in total. This is **fragmentation**. `torch.cuda.memory_summary()` shows it as memory that is reserved but not allocated. Expandable segments and `cudaMallocAsync`, which allocates in the order of a stream, reduce it. And if a tensor is freed while a kernel in *another* stream still reads it, the memory could be given away too early. An event must protect it; in PyTorch `record_stream` does this.

### CUDA graphs

Each start of a kernel costs the host some time. If the kernels are long, nobody notices. In a language model that writes one token at a time, there are many kernels of a few microseconds. If the host cannot start them as fast as the GPU finishes them, the GPU waits.

In the December run, 200 tiny kernels were started one after another. The host needed 0.96 microseconds per kernel, and with the work itself each took 1.60. A **CUDA graph** records such a sequence once and then starts all of it with one call. The host was then busy for 0.01 microseconds per kernel, and each took 0.92 in total. The gain was 0.68 microseconds per kernel. For a kernel of 5 microseconds this would be important, for one of 5 milliseconds it is nothing.

A graph contains the sequence of kernels, their sizes and their arguments, including the addresses. Therefore frameworks copy the input into fixed buffers before the start, and a server records one graph for each batch size and fills up to the next larger one. The older edition said that all this is fixed for ever. That is no longer exact. `cudaGraphExecUpdate` changes arguments and addresses of a graph if its structure stays the same, and newer versions have nodes for conditions and loops. In PyTorch, `torch.compile(mode="reduce-overhead")` uses graphs where it can.

A related feature works on the device itself. Normally a kernel that needs the result of the one before starts only after it has ended completely. From compute capability 9.0 on, *programmatic dependent launch* lets the second kernel start early, do its preparations, and wait only at the point where it needs the data. This hides the time that starting takes.

### One GPU for several users, several GPUs for one

**Multi-instance GPU (MIG)** divides a large GPU into up to seven smaller ones. Each has its own SMs and its own part of the L2 cache and of the memory channels, so a neighbour cannot take its bandwidth. This suits small models in a server. The opposite, one job on many GPUs, needs fast links. Through a PCIe 5.0 slot 64 GB/s flow in each direction. NVLink between GPUs of one server offers, with both directions added, 900 GB/s on the H100, 1.8 TB/s on the B200 and 3.6 TB/s on Rubin according to NVIDIA. Compare this with the memory of the same chips, 3.35, 8 and 22 TB/s: even the best link is several times slower than the own memory. Chapter 98 calculates what this means for training.

## Errors, sanitizers, and validation

### When does an error show itself?

Every function of CUDA returns an error code, and one must look at it. A wrong *launch* is reported at once by `cudaGetLastError()`. An error *during* a kernel, such as an address outside the memory, is discovered later, at some call that happens to wait. The message then names an innocent line. With the environment variable `CUDA_LAUNCH_BLOCKING=1` each launch waits for its end, and the message appears at the right place. This is for searching errors and not for daily use. After such an error the state of the process is lost, and it must be started again.

### Broken kernels that pass their tests

Many errors give no message at all. We wrote four wrong kernels on purpose and ran them on the RTX 3090.

The first writes 64 numbers into shared memory and reads them in reverse order, *without the barrier* between the two steps. It was started 1,200 times and gave the right result every time. The second writes one element *behind the end* of an array of 256 bytes. The launch and the waiting call both reported "no error". The third lets some threads *end before a barrier*, and the fourth lets some threads *skip a barrier*. Both gave the right numbers.

`compute-sanitizer` watches a program while it runs. It has four tools. **Memcheck** finds accesses outside of allocated memory, misaligned addresses and leaks. **Racecheck** finds races in shared memory. **Initcheck** finds reads from global memory that was never written. **Synccheck** finds wrong use of barriers. Here is what they said:

| mistake | plain run | tool | its answer |
|---|---|---|---|
| no barrier between writing and reading | right | racecheck | race between the write and the read, 256 hazards |
| one element behind the end | no error | memcheck | invalid write of 4 bytes, by thread 0 of block 1 |
| threads skip a barrier | right | synccheck | barrier error, divergent threads in a warp |
| threads end before a barrier | right | synccheck | no error |

The last answer agrees with the manual, for which threads that have ended do not count. A test that passes on one machine is weak evidence about synchronization. The order of the threads may change with another chip, another compiler or another load.

The tools are slow. Our measuring program takes about 7 seconds. Under racecheck it had not finished after 5 minutes; with inputs 256 times smaller it finished in 19 seconds without a finding. Memcheck found nothing in the full version either. So keep small inputs for such checks in the test suite. The older kernels in `cuda/kernels.cu` also passed memcheck and racecheck.

### What counts as evidence

**Validation evidence.** If somebody says "this kernel is correct and fast", ask which of the following has been done. It was compiled, for which chip? It ran, on which one? It was compared with a more exact reference, for which shapes? The interesting shapes are 0, 1, one less than a block, exactly a block, one more, and very large ones. It passed the sanitizers? The time was measured how: after a first run for warming up, repeated how often, at which clock, with what else on the machine?

If the clock of the host is used, wait for the GPU *before* starting the clock and again before stopping it. Without the first waiting, the time includes work that was already in the queue. That the compiler accepts a kernel proves only that it is a legal program.

How large may the difference to the reference be? This needs a reason and not a guess. A sum of $K$ products in a format with rounding error $u$ has an error of at most about $Ku\sum_i\vert a_ib_i\vert$, and typically about $\sqrt Ku$ times the size of the terms, because errors of both signs partly cancel. With FP16 inputs and FP32 sums, the rounding of the inputs dominates.

## Profiling

### Two different questions

"Why is my program slow?" contains two questions. *Is the GPU busy?* and *Is it busy with something useful?*

**Nsight Systems** answers the first. It draws a time axis with the calls on the host, the kernels, the copies and the communication, and with ranges that the program itself has marked (NVTX). There one sees gaps between kernels, copies that do not overlap, and a host that waits for data.

**Nsight Compute** answers the second for a single kernel. It counts occupancy, bytes at each level of the memory, hit rates of the caches, the reasons for which warps wait, bank conflicts, and it draws a roofline. For this it runs the kernel several times and saves and restores the memory in between. Use it to understand, not to measure times. The profiler of PyTorch shows both views for operators.

### Reading a profile

Here is an invented but typical report about a kernel on an RTX 3090 that computes $y=\max(x,0)$ for a large tensor and stores its result:

| quantity | value |
|---|---|
| time | 2.0 ms |
| useful data, read and written | 400 MB |
| global memory traffic | 1.6 GB at 800 GB/s |
| L2 hit rate | 4% |
| occupancy | 100% |
| most frequent reason for waiting | data from global memory |

The occupancy is perfect, and the memory works at 800 GB/s, near its limit. Many people would conclude that nothing can be done. But compare two lines. For 400 MB of useful data, 1,600 MB were moved. The efficiency is 25 percent, exactly what one gets if each lane reads a number 16 bytes away from its neighbour's. Probably the tensor is stored with four channels together, or it is a transposed view. With the right layout, the same memory would need $400/800=0.5$ ms. So the first question about a memory-bound kernel is not "how busy is the memory?" but "how much of the traffic is useful?"

Some other patterns are worth knowing. Many tiny kernels with gaps between them mean that the host is too slow; merge kernels or use a graph. A kernel on single elements with a memory that is *not* busy has too few bytes on their way; use wider loads or more warps. A matrix product far below the tensor-core peak suggests an unsuitable shape, a wrong number format or sizes that are no multiples of the tiles. A high hit rate in the L1 cache does not mean that the kernel is fast. It only tells where the data come from.

### A workflow that can be defended

Measure the whole program first. Find where the time goes. Take the largest part. Place it on the roofline, or find that it waits for launches. Change *one* thing. Check that the results are still right. Measure again, with warming up and repetitions, and report the spread. Stop when the kernel is near its roof, or when Amdahl's law says that it does not matter any more.

The bad workflow is easy to recognize. Somebody optimizes a kernel because it looks interesting, starts the clock without waiting for the GPU, compares two different shapes, and reports the best of three runs.

## Performance theory in depth

So far we have used rules. Now we derive them. In an interview for a performance role one is often asked to do this at the whiteboard: where does the peak in the data sheet come from? Why does bandwidth need many open requests? How large must a tile be? Could a cleverer order of the work beat tiling? Why is a problem of 1,536 columns slower per operation than one of 2,048? For each question we first look at a small case. The laboratory at the end of the part checks every result on the CPU. The hardware numbers here come from data sheets and papers.

### Peak rates are products of per-SM rates

The peak in a data sheet is a product of four numbers: how many SMs there are, how many units of the right kind each has, how many operations a unit finishes per tick, and how many ticks there are per second.

The A100 has 108 SMs with four tensor cores each. A tensor core performs 256 multiply-adds in FP16 per tick, and each counts as two operations. The clock runs at up to 1.41 GHz. So

```math
108\cdot4\cdot256\cdot2\cdot1.41\cdot10^9=311.9\cdot10^{12}\ \text{operations per second}.
```

The data sheet says 312. The ordinary FP32 units of the same chip, 64 per SM, give $108\cdot64\cdot2\cdot1.41\cdot10^9=19.5\cdot10^{12}$.

Why is it useful to take the product apart? First, one sees what the peak assumes: that *every* SM works in *every* tick at the highest clock. A kernel that uses 100 of 108 SMs, or a chip that lowers its clock to save power, has a lower limit from the beginning.

Second, one can calculate limits that no data sheet prints. The special function unit produces 16 exponentials per tick and SM on all chips in the table of the Best Practices Guide. For an H100 with 132 SMs at 1.83 GHz these are $16\cdot132\cdot1.83\cdot10^9\approx3.9\cdot10^{12}$ per second. This is the number that the authors of FlashAttention-3 use (Shah and colleagues, 2024). The tensor cores of the same chip do $989\cdot10^{12}$ operations.

Third, one sees how the *relations* between the units change from chip to chip. For the B200, the authors of FlashAttention-4 (Zadouri and colleagues, 2026) derive 8,192 tensor-core operations in BF16 per tick and SM from 2.25 PFLOP/s, 148 SMs and 1,850 MHz. This is twice the 4,096 of the H100. The unit for exponentials still produces 16. We shall see that this one relation changed the programs for attention.

### Little's law as a model of achieved bandwidth

Why is Little's law true? Look at the memory for a long time $T$. Let $X$ be the bytes per second that arrive and $R$ the seconds that each byte spends on its way. In the time $T$, $XT$ bytes pass. Each contributes $R$ seconds of "being on the way". Together these are $XTR$ byte-seconds. Now count the same quantity differently. If on average $c$ bytes are on the way, the time $T$ contributes $cT$ byte-seconds. Both counts must agree, apart from the bytes that were on the way at the beginning and at the end, and these do not matter for a long time. So $c=XR$. Nothing was assumed about the order or the randomness of the requests.

We solve for the bandwidth: $X=c/R$. The time $R$ is at least the latency $L$ of an idle memory. And $X$ cannot exceed the peak $\beta$. Therefore

```math
X\le\min\left(\beta,\ \frac cL\right).
```

The two limits meet at $c^\ast=\beta L$. **Below** $c^\ast$ the kernel has too few open requests. The memory is partly idle, and the speed grows in proportion to $c$. Better coalescing does not repair this if the useful bytes in flight remain the same. **Above** $c^\ast$ the memory is full. More requests only make the queue longer. The time of each request then grows to $R=c/\beta$.

This is the curve that we measured on the RTX 3090. The laboratory plays the same game with a simulated memory of 2 TB/s and an assumed latency of 600 ns, so $c^\ast=1.2$ MB. Its print-outs call the peak B.

| warps | open requests per warp | bytes | GB/s | time per request |
|---:|---:|---:|---:|---:|
| 2,048 | 1 | 128 | 437 | 600 ns |
| 8,192 | 1 | 128 | 1,747 | 600 ns |
| 2,048 | 4 | 128 | 1,747 | 600 ns |
| 2,048 | 1 | 512 | 1,747 | 600 ns |
| 4,096 | 4 | 512 | 2,000 | 4,194 ns |

Four times the warps, four times the requests, or four times the bytes give the same speed. In the last row 8.4 MB are on the way, seven times as many as needed, and only the time grows. (Volkov described this trade in 2010.)

A calculation with these numbers explains a common disappointment. An A100 keeps at most $108\cdot64=6{,}912$ warps. If each has one request of 128 bytes open, these are 0.88 MB. The model needs 1.2 MB. So a kernel that loads one FP32 number per thread and waits for it cannot fill the memory of this chip *even at full occupancy*. The 600 ns are an assumption of the usual size and not a measurement of an A100, and the model has no caches.

### The hierarchical roofline and the size of a GEMM tile

A matrix product is called **GEMM** in libraries (general matrix multiply). Its data pass several boundaries: from the global memory to L2, from there to the shared memory, and from there to the registers. Each boundary has its own bandwidth and its own intensity. The kernel must respect all of them:

```math
\text{speed}\le\min\left(\Pi,\ I_{\mathrm{mem}}\beta_{\mathrm{mem}},\ I_{\mathrm{L2}}\beta_{\mathrm{L2}},\ I_{\mathrm{sh}}\beta_{\mathrm{sh}}\right).
```

This is the **hierarchical roofline**. It tells how large the tiles must be, and we now calculate it for two boundaries.

**From shared memory to the registers.** The shared memory of an SM has 32 banks with 4 bytes each, so it can deliver at most 128 bytes per tick. The white paper of the RTX 3090 gives the same number. (In a small test on our card, loads of 16 bytes per lane reached about 100 to 115 bytes per tick, but loads of 4 bytes only 50 to 60. So even here wide loads pay.) On the A100 all SMs together get $108\cdot128\cdot1.41\cdot10^9=19.5\cdot10^{12}$ bytes per second. The tensor cores do $312\cdot10^{12}$ operations. So every byte must be used for $312/19.5=16$ operations.

Let a warp compute a square of $w\times w$ outputs. For one value of $k$ it reads $w$ numbers of $A$ and $w$ of $B$, in BF16 together $4w$ bytes. It performs $w^2$ multiply-adds, or $2w^2$ operations. The intensity is $2w^2/(4w)=w/2$. With $w=16$ it is 8, too little. With $w=32$ it is 16, exactly at the limit. With $w=64$ it is 32, comfortable. (For a rectangle of $w_1\times w_2$ the same count gives $w_1w_2/(w_1+w_2)$.)

What does a square of $64\times64$ cost? Its 4,096 sums in FP32 must stay in the registers, 128 for each of the 32 threads. That is why good matrix kernels need so many registers and have such a low occupancy. It is not carelessness. It is the price for a tile that the shared memory can feed.

Now look at the generations. The tensor cores do 2,048, 4,096 and 8,192 operations per tick and SM on the A100, H100 and B200. The shared memory delivers 128 bytes per tick on each of them. The required intensity therefore grows from 16 to 32 to 64. A warp tile that was comfortable on Ampere is too small on Blackwell. This is one reason why Blackwell multiplies larger tiles and has an additional memory for the sums.

**From global memory to the shared memory.** Let a block compute $128\times128$ outputs. For each value of $k$ it loads 256 numbers, 512 bytes, and does $2\cdot128^2=32{,}768$ operations. The intensity is 64. The global memory of the A100 with 2.04 TB/s asks for $312/2.04=153$. So this block, taken alone, would be limited by the memory. Nevertheless such kernels run near the peak. Why?

Because the blocks are not alone. All blocks in the same row of tiles need the same piece of $A$, and all blocks in the same column of tiles the same piece of $B$. The first block that asks brings the piece into the L2 cache, and the others find it there. Suppose that 108 blocks run at the same time, and that they lie in $R$ different rows and $C$ different columns of tiles. Then $R+C$ pieces come from the global memory instead of $2\cdot108$. Everything else is the same, so

```math
I_{\mathrm{wave}}=\frac{108\cdot2\cdot128^2}{2\cdot128\thinspace(R+C)}=\frac{128\cdot108}{R+C}.
```

If the blocks of a wave lie nearly in a square, about $10\times11$, then $R+C=21$ and the intensity is 658. If they lie in one long row, $R+C=109$ and it is 127, below the required 153. The best arrangement is the square, because for a fixed product $RC$ the sum $R+C$ is smallest when both are equal.

The hardware starts blocks in the order of their numbers. So the *numbering of the tiles* decides whether the memory becomes the limit:

| order of the tiles | grid of tiles | rows, columns in the first wave | operations per byte |
|---|---|---:|---:|
| row after row | $64\times64$ | 2, 64 | 209 |
| row after row | $64\times256$ | 1, 108 | 127 |
| column after column within groups of 8 rows | $64\times256$ | 8, 14 | 628 |

The last order is used in Triton's tutorial for matrix products and, under the name *threadblock swizzle*, in CUTLASS. (It has nothing to do with the swizzle of banks except the name.) The model assumes that L2 keeps a piece until all blocks of the wave have used it, which is plausible if they move through $K$ at about the same speed. It ignores the limit of L2 itself.

### The I/O lower bound for matrix multiplication

Tiling divides the traffic by the size of the tile, and the size is limited by the fast memory. Is there a cleverer order of the work that needs even less? The answer is no, and one can prove it for all orders at once. This proof is short enough for an interview.

**The rules of the game.** There is a fast memory for $M$ numbers and a slow one without limit. The processor can calculate only with numbers in the fast memory. Moving one number between the two costs one **transfer**. We want $C=AB$ for $n\times n$ matrices, computed in the classical way: all $n^3$ products $a_{ik}b_{kj}$ are formed and added to the right $c_{ij}$, in any order. This model is the *red-blue pebble game* of Hong and Kung (1981). Methods such as Strassen's, which need fewer multiplications, are not covered.

**Step 1: cut the work into segments.** Take any program and write down everything it does, one step after another. Cut this list into segments with exactly $M$ transfers each. Only the last may have fewer. We ask: *how many multiply-adds can happen in one segment?*

**Step 2: count the numbers a segment can use.** An element of $A$ that is used in the segment was either in the fast memory at its beginning, or it was brought in during the segment. At most $M$ numbers fit at the beginning, and at most $M$ are transferred. So at most $2M$ different elements of $A$ are used. For $B$ the same holds.

For $C$ look at the end of the segment. A sum $c_{ij}$ that was changed during the segment has a new value. This value must not be lost. So it is still in the fast memory at the end, at most $M$ of them, or it has been written to the slow memory during the segment, again at most $M$. So at most $2M$ different elements of $C$ are changed. It does not matter how often such a sum was moved back and forth in between.

**Step 3: a picture.** Think of each multiply-add as a small cube in space with the coordinates $(i,j,k)$. The segment is a heap $V$ of such cubes. If we look at the heap from one side, we see its shadow on the plane $(i,k)$. This shadow is exactly the set of elements $a_{ik}$ that were used. From another side we see the elements $b_{kj}$ and from the third the $c_{ij}$. So the heap has three shadows, and each has at most $2M$ squares. How many cubes can such a heap have?

**Step 4: the inequality of Loomis and Whitney.** For every finite heap $V$, with shadows of the sizes $S_A$, $S_B$ and $S_C$,

```math
|V|^2\le S_A\thinspace S_B\thinspace S_C .
```

For a box with the sides $a$, $b$ and $c$ this is an equality: the volume is $abc$ and the shadows are $ab$, $bc$ and $ac$. In general the proof goes layer by layer. Let $V_k$ be the cubes in the layer with height $k$. Let $a_k$ be the number of different $i$ in this layer and $b_k$ the number of different $j$. Two simple facts hold. The layer has at most $a_kb_k$ cubes, because each is given by its $i$ and $j$. And it has at most $S_C$ cubes, because looking from above every cube of a layer covers another square. If a number is below two bounds, it is also below the root of their product:

```math
|V_k|\le\sqrt{S_C}\thinspace\sqrt{a_k}\thinspace\sqrt{b_k}.
```

Now add all layers. The Cauchy–Schwarz inequality (Chapter 1) says $\sum_kx_ky_k\le\sqrt{\sum_kx_k^2}\sqrt{\sum_ky_k^2}$. With $x_k=\sqrt{a_k}$ and $y_k=\sqrt{b_k}$ this gives

```math
|V|\le\sqrt{S_C}\thinspace\sqrt{\sum_ka_k}\thinspace\sqrt{\sum_kb_k}=\sqrt{S_C\thinspace S_A\thinspace S_B}.
```

The last step uses that $\sum_ka_k$ counts all pairs $(i,k)$ that occur, which is the shadow $S_A$, and the same for $S_B$. This is the inequality.

**Step 5: put it together.** A segment has at most $\sqrt{(2M)^3}=(2M)^{3/2}$ multiply-adds. All $n^3$ must be done. So there are at least $n^3/(2M)^{3/2}$ segments, and all but the last have $M$ transfers. The number of transfers $Q$ satisfies

```math
Q\ \ge\ M\left(\frac{n^3}{(2M)^{3/2}}-1\right)=\frac{n^3}{2\sqrt2\thinspace\sqrt M}-M .
```

We never asked in which order the program works. So no tiling, no recursion and no trick with the order can need fewer than about $n^3/\sqrt M$ transfers. To halve the traffic one needs four times the fast memory. This argument with segments goes back to Hong and Kung and was used in this form by Irony, Toledo and Tiskin (2004).

**The best constant.** The factor $1/(2\sqrt2)\approx0.35$ is not the best. Two changes improve it to 2; the idea is that of Smith and colleagues (2017), and we carry it out for the operation $C\leftarrow C+AB$, in which every sum must first be loaded. Count only loads. And choose the length of the segments freely: each has $T$ loads. A number that is used in the segment, from any of the three matrices, was there at the beginning or was loaded. So the three shadows *together* have at most $M+T$ squares. A product of three numbers with a given sum is largest if all are equal. Hence $S_AS_BS_C\le\left((M+T)/3\right)^3$. The number of loads is at least $T$ times the number of full segments:

```math
T\left(\frac3{M+T}\right)^{3/2}n^3-T .
```

Which $T$ gives the strongest statement? The factor $T(M+T)^{-3/2}$ has the derivative zero where $M+T=\frac32T$, so at $T=2M$. Insert it: $2M\left(\frac3{3M}\right)^{3/2}=2/\sqrt M$. The number of loads is at least

```math
\frac{2n^3}{\sqrt M}-2M .
```

If $C$ starts from zero, the first loads of $C$ are not needed. They are at most $n^2$, so at least $2n^3/\sqrt M-2M-n^2$ loads remain. For large $n$ the first term decides in both cases.

**Does a program reach this?** Keep a square of $b\times b$ sums of $C$ in the fast memory. For each $k$ load the $b$ numbers of $A$ and the $b$ numbers of $B$ that belong to it, use them, and forget them. This needs $b^2+2b$ places. There are $(n/b)^2$ squares with $n$ steps of $2b$ loads, together $2n^3/b$, and finally $n^2$ numbers are stored. With $b\approx\sqrt M$ this is $2n^3/\sqrt M+n^2$. So the simple square tile is the best possible, up to smaller terms.

```python
import math

def tile_loads(n, b):
    """Loads for C := C + A B with b x b tiles of C kept in the fast memory."""
    loads = 0
    for _ in range((n // b) ** 2):
        loads += b * b
        for _ in range(n):
            loads += 2 * b
    return loads

n = 240
print("tile  fast memory  loads  lower bound  ratio")
for b in (4, 8, 12, 24):
    M = b * b + 2 * b
    bound = 2 * n**3 / math.sqrt(M) - 2 * M
    loads = tile_loads(n, b)
    assert loads == 2 * n**3 // b + n * n and loads >= bound
    print(f"{b:4d} {M:12d} {loads:6d} {bound:12.0f} {loads / bound:6.2f}")

# How long should a segment be? Loads per segment T, as a multiple of M.
M = 168
for factor in (0.5, 1, 2, 4, 8):
    T = factor * M
    segments = (3 / (M + T)) ** 1.5 * n**3
    print(f"T = {factor:3} M: at least {T * segments - T:6.0f} loads")

# A product with a short inner side: keep rows of A resident, stream B.
def tiles(m, n, k, M):
    return 2 * m * n * k / math.sqrt(M)
def stream(m, n, k, M):
    return m * k + m * n * k * k / M
N, M = 4096, 114_688
for d in (64, 128, 512, 1024):
    a, b = tiles(N, N, d, M), stream(N, N, d, M)
    print(f"inner side {d:4d}: tiles {a / 1e6:6.1f}, streaming {b / 1e6:6.1f}"
          " million words")
print("streaming wins below an inner side of about", round(2 * math.sqrt(M)))
```

| tile | fast memory | loads with $C\leftarrow C+AB$, $n=240$ | lower bound | ratio |
|---:|---:|---:|---:|---:|
| 4 | 24 | 6,969,600 | 5,643,576 | 1.23 |
| 8 | 80 | 3,513,600 | 3,090,980 | 1.14 |
| 12 | 168 | 2,361,600 | 2,132,754 | 1.11 |
| 24 | 624 | 1,209,600 | 1,105,558 | 1.09 |

The second part of the output confirms that segments with $T=2M$ give the strongest bound.

Kwasniewski and colleagues (2019) proved such a result for all shapes: an $m\times k$ matrix times a $k\times n$ matrix needs at least $2mnk/\sqrt M+mn$ transfers if each of the three matrices is larger than the fast memory. (We took the exact form of the theorem from the older edition of this chapter; for this one we read the abstract.) They also treat many processors.

**A rectangular tile is worse.** A tile of $b_1\times b_2$ sums loads $b_1+b_2$ numbers per step. For all steps these are $n^3\left(\frac1{b_1}+\frac1{b_2}\right)$. For the same area $b_1b_2$ the square is best. The laboratory runs the programs with a fast memory that refuses to hold too much. For $n=48$, the square $12\times12$ moves 20,736 numbers, 1.07 times the value $2n^3/\sqrt M+n^2$. A tile of $4\times16$ needs 1.39 times and one of $2\times24$ even 2.22 times this value.

**If the inner side is short.** The leading term $2mnk/\sqrt M$ belongs to matrices whose three sides are all large compared with $\sqrt M$. If $k$ is small, there is a better way. Keep about $M/k$ complete rows of $A$ in the fast memory. Let every column of $B$ pass by once. Each column then finishes its products with all these rows. For the $m$ rows one needs $mk/M$ rounds, and in each the whole matrix $B$ with $nk$ numbers passes. Together with the loads of $A$ these are

```math
mk+\frac{mnk^2}M .
```

Compare it with $2mnk/\sqrt M$: the streaming way is better if $k< 2\sqrt M$. In attention, $k$ is the size $d$ of a head, for example 128, and the outputs are the $N\times N$ scores. With $m=n=N$ the traffic is about $N^2d^2/M$. For $N=4{,}096$, $d=128$ and the shared memory of an H100, the program gives 2.9 million numbers against 12.7 million for square tiles. Chapter 39 shows that this is how FlashAttention works. The $mn$ outputs do not appear, because the scores are used at once and never stored.

**What it means for a GPU.** The bound holds at every boundary of the memory, with the size of the memory above it. Take the shared memory of one SM of the H100: 228 KB are 116,736 numbers in BF16, and $\sqrt M\approx342$. For a product of $4096^3$, the traffic into the shared memories is then at least $2\cdot4096^3/342$ numbers, or 0.80 GB. Reading $A$ and $B$ and writing $C$ once is only 0.10 GB. So most of the traffic into the SMs must be repeated reading. It comes from the L2 cache, which with 50 MB holds a large part of the matrices. The traffic with the global memory can therefore stay near the 0.10 GB. Good kernels are built like this: near the lower bound at each level.

### Work decomposition: waves, split-K and Stream-K

Now we distribute tiles over SMs. An $M\times N$ output with tiles of $128\times128$ gives $T=\lceil M/128\rceil\lceil N/128\rceil$ blocks, where $\lceil\ \rceil$ means rounding up. Let each of $P$ SMs run one block at a time, which is usual for large tiles. (In this section $M$ and $P$ are the rows of the output and the number of SMs.) The blocks then need $\lceil T/P\rceil$ waves. In each wave there is room for $P$ blocks, so the share of the room that is used is

```math
U=\frac T{P\thinspace\lceil T/P\rceil}.
```

Take the 132 SMs of the H100 and $M=N=1{,}536$. There are $12\cdot12=144$ tiles. The first wave is full. The second has 12 tiles, and 120 SMs watch. $U=144/264=0.545$. With $M=N=2{,}048$ there are 256 tiles for 264 places, 0.970. The larger problem is nearly twice as efficient. This is **wave quantization**. In addition there may be tiles that hang over the edge of the matrix and compute nothing useful there.

| $M=N$ | tiles | used share, one block per tile | used share, Stream-K |
|---:|---:|---:|---:|
| 1,024 | 64 | 0.485 | 0.970 |
| 1,536 | 144 | 0.545 | 0.997 |
| 1,664 | 169 | 0.640 | 0.999 |
| 2,048 | 256 | 0.970 | 0.993 |
| 4,096 | 1,024 | 0.970 | 0.999 |

What can one do? **Split-K** cuts the inner dimension into $S$ parts. Each tile is computed by $S$ blocks, each of which adds up its part of the sum. There are now $ST$ blocks, enough to fill the machine even if $T$ is small. The price: every output exists $S$ times as a partial sum in FP32, and these must be written, read and added.

**Stream-K** (Osama and colleagues, 2023) changes the unit of work. One tile consists of many steps along $K$, in our table $4096/64=64$. Put all steps of all tiles into one long list and give each SM an equal part of it. The first SM may do one whole tile and a bit of the second, the next SM continues in the middle of this one. A tile that was shared by two SMs is completed by adding two partial sums. In the case of 1,536 there are $144\cdot64=9{,}216$ steps for 132 SMs, 70 for each when rounded up, and $9216/(132\cdot70)=0.997$. The authors report a peak speedup of up to 14 times compared with CUTLASS and 6.7 times compared with cuBLAS over 32,824 shapes. Such a large factor belongs to very unfavourable shapes.

In both methods the number of blocks no longer follows from the output. The general form of the idea is a **persistent kernel**: start one block per SM, and let it fetch one piece of work after another until nothing is left. The fast kernels for Hopper and Blackwell work like this.

### Coalescing and bank conflicts as counting problems

Both rules were introduced with examples. Now we count in general.

**Sectors.** Let the lanes read numbers of 4 bytes with a stride of $s$ numbers, starting at an address that is divisible by 32. Lane 31 starts at byte $4s\cdot31=124s$ and ends 4 bytes later. So the warp spans $124s+4$ bytes. As long as $s\le8$, two neighbours are at most 32 bytes apart. Then no sector in between is skipped, and the number of sectors is $\lceil(124s+4)/32\rceil$. For $s=1$ this is $128/32=4$, for $s=2$ it is $\lceil252/32\rceil=8$, for $s=3$ it is $\lceil376/32\rceil=12$. From $s=8$ on every lane has its own sector: 32. So the worst case begins at a stride of 8 and not of 32, as is sometimes said. With loads of 16 bytes the warp needs 16 sectors for 512 useful bytes. The efficiency is again 100 percent, with four times as many bytes per instruction.

**Banks and the swizzle.** The number of rounds of an access is the largest number of *different* words that fall into one bank. For a tile with 32 words per row, a column read needs 32 rounds. Padding shifts each row by one bank. It wastes 32 words, which hardly matters. But the length of a row is then 33 words and no longer a power of two, and other parts of the program, such as wide loads or the copy unit of newer chips, prefer powers of two.

The swizzle keeps 32 words per row. It stores the number of row $r$ and column $c$ at the place $c\oplus r$ of its row. Write both numbers with 5 binary digits. The operation $\oplus$, "exclusive or" (XOR), gives a 1 where the digits differ. For example $5\oplus3=00101\oplus00011=00110=6$.

Why does this work in both directions? The important property is that XOR can be undone: $(c\oplus r)\oplus r=c$. Fix the row $r$. If two columns had the same place, $c\oplus r=c'\oplus r$, we could apply $r$ again to both sides and get $c=c'$. So different columns have different places, and a row read touches 32 different banks. Now fix the column $c$ and vary the row. The roles are exchanged, and the same argument shows that different rows give different places. So a column read is free of conflicts as well. The tile takes exactly $32\cdot32$ words.

For matrices in BF16 the unit is not a word but a **chunk** of 16 bytes, which is 4 words or 8 numbers. A row of 128 bytes has 8 chunks. When a tensor core loads its operand, 8 lanes read the chunk number $j$ of 8 consecutive rows. Without a swizzle, all these chunks begin in the same bank, and the 8 reads need 8 rounds. Store chunk $j$ of row $r$ at the place $j\oplus(r\bmod8)$. Within a row this is only a permutation. And for a fixed $j$ the 8 rows give 8 different places, because $r\bmod8$ takes 8 different values and XOR with a fixed $j$ keeps different values different. Eight different chunks of 4 words cover all 32 banks once. No conflict is left. This is the **chunk swizzle**, and the copy unit of Hopper can write tiles in this order by itself.

The laboratory counts all these cases: 32 rounds for columns without padding, 1 with padding or swizzle, and 8 against 1 for the chunks. For the chunks it assumes that 8 lanes with 16 bytes each are served in one round. We did not find such a description in the present guide, so the December run tested the consequence:

```cpp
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
```

| chunks that a warp reads | time for the same number of loads |
|---|---:|
| the same chunk column of 32 rows | 4.339 ms |
| the same column, stored with column XOR row | 0.546 ms |
| 32 neighbouring chunks | 0.546 ms |

The bad pattern takes 7.9 times as long, and with the swizzle a column is as cheap as neighbours. This agrees with the count of 8 against 1. The [guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) recommends the ready-made version of this pattern, `CU_TENSOR_MAP_SWIZZLE_128B`, for the copy unit of Hopper.

## Hopper and Blackwell: asynchronous execution

Up to Ampere, a fast kernel is usually a loop that all threads execute together: load, wait, compute, next round. Newer chips can still run such kernels. But their fastest kernels look different. A few threads give orders, special units copy data and multiply matrices in the background, and the kernel becomes a small factory with several stations. The generations are Hopper (compute capability 9.0, for example the H100), Blackwell (10.0 for the B200, 12.0 for the consumer cards) and Rubin (10.7).

One warning first. Since Hopper some features are *architecture-specific*. A program compiled with them, for a target such as `sm_100a`, runs only on this compute capability, and a later chip need not offer them. Two examples from the table in the present guide: the tensor cores since Hopper no longer accept INT4, and Rubin has no INT8 there. The compute capability tells which features exist. It does not tell the speed.

### Asynchronous copies, transaction barriers and multistage pipelines

Let us begin with the problem. A block works through many tiles. For each it loads, waits about 300 ns, and computes. If loading and computing alternate, the waiting is paid each time. We already know the remedy: request the next tile *before* it is needed. But an ordinary load puts its result into registers, and a thread has too few of them for a whole tile.

Ampere introduced a copy from global directly to shared memory, `cp.async` in PTX. A thread requests 16 bytes and goes on. The data arrive in the shared memory without touching a register. Later the thread asks whether they are there.

This allows a **multistage pipeline**. Take $s$ buffers in the shared memory. While the threads compute with buffer 0, the copies for buffers 1 to $s-1$ are under way. Then buffer 1 is used, and buffer 0 is filled with the next tile. How many buffers are needed? Let a copy take the time $L$ and the computation of one tile $t_c$. The copy for tile $j+s-1$ starts when the computation of tile $j$ starts. It must be complete when its turn comes, and that is after $s-1$ computations. So $(s-1)t_c\ge L$, or

```math
s\ge1+\left\lceil\frac L{t_c}\right\rceil .
```

If the copy is shorter than the computation, two buffers are enough. This kernel does it with the C++ interface of CUDA:

```cpp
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
```

`producer_acquire` and `producer_commit` enclose the order, `consumer_wait` waits until the oldest order is complete, and `consumer_release` gives the buffer back. Each thread waits only for its *own* copies. The barrier after it makes sure that those of the other threads are there too. On the RTX 3090, with one block per SM and tiles of 4,096 bytes, we measured:

| computation per tile | 1 buffer | 2 buffers | 3 buffers | 4 buffers |
|---|---:|---:|---:|---:|
| short (8 rounds) | 656 ns | 420 ns | 396 ns | 403 ns |
| medium (32 rounds) | 1,040 ns | 795 ns | 783 ns | 800 ns |
| long (128 rounds) | 2,620 ns | 2,388 ns | 2,376 ns | 2,392 ns |

The second buffer saves between 232 and 245 ns per tile, whatever the computation costs. This is the hidden waiting time, $L\approx250$ ns. A third buffer brings almost nothing, because even the shortest computation, about 400 ns, is longer than the copy. So the formula says $s=2$, and the measurement agrees. A simulation shows cases in which more are needed:

```python
def pipeline(chunks, stages, load, compute):
    """Time to work through all chunks. The load for chunk c can start as soon as
    its buffer is free, and loads do not disturb each other."""
    ready = [load] * min(stages, chunks) + [None] * max(0, chunks - stages)
    now = 0
    for c in range(chunks):
        now = max(now, ready[c]) + compute
        if c + stages < chunks:
            ready[c + stages] = now + load
    return now

print("buffers:      1     2     3     4     6")
for load, compute in ((250, 396), (250, 100), (1000, 512), (1500, 512)):
    per_chunk = [pipeline(256, s, load, compute) / 256 for s in (1, 2, 3, 4, 6)]
    needed = 1 - (-load // compute)
    print(f"L={load:4d} t={compute:3d}", *(f"{v:5.0f}" for v in per_chunk),
          f"  formula: {needed} buffers")
```

| copy | computation | 1 | 2 | 3 | 4 | 6 buffers | formula |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 396 | 646 | 397 | 397 | 397 | 397 | 2 |
| 250 | 100 | 350 | 175 | 118 | 101 | 101 | 4 |
| 1,000 | 512 | 1,512 | 758 | 516 | 516 | 516 | 3 |
| 1,500 | 512 | 2,012 | 1,008 | 676 | 518 | 518 | 4 |

For a matrix product on an H100, a step with a $128\times128$ tile and 64 values of $k$ has $2\cdot128\cdot128\cdot64$ operations. At 4,096 per tick this takes 512 ticks. If a copy takes 1,000 ticks (an assumption), three buffers are needed. One buffer holds a piece of $A$ and one of $B$, $2\cdot128\cdot64$ numbers of 2 bytes, or 32 KB. Three need 96 KB and fit into the 228 KB of the SM. In practice one often takes more buffers than the formula demands, because the copy time varies.

**Hopper's copy unit.** On Ampere every thread still orders its own 16 bytes. Hopper has a unit for large copies, the **Tensor Memory Accelerator (TMA)**. *One* thread orders a whole tile, of an array with up to five dimensions. It describes the array once in a *tensor map*: address, shape, strides, size of the piece, and the swizzle. The unit calculates all addresses and puts zeros where the piece hangs over the edge.

How does the block learn that everything has arrived? With a new kind of barrier in shared memory, the *mbarrier* of PTX. An ordinary barrier counts threads. This one also counts *bytes*. It is told how many bytes to expect, and it opens when the threads and the bytes are complete. Such a barrier is called a **transaction barrier**.

A pipeline now uses two barriers for each buffer, "full" and "empty". The *producer* waits until the buffer is empty, announces the number of bytes, orders the copy, and turns to the next buffer. A *consumer* waits until the buffer is full, computes, and reports that it is empty. Two sentences must always be true, and they are the whole proof of correctness. The producer never overwrites a buffer that a consumer still uses. And a consumer never reads a buffer whose bytes have not all arrived.

Blocks on neighbouring SMs can form a **cluster**. They may read each other's shared memory, and the TMA can deliver one tile to several of them with one read from the L2 cache ("multicast"). This is attractive for matrix products, where all blocks in a row need the same piece of $A$.

Is the TMA always the better choice? The authors of a preprint of October 2026 (Bose and colleagues) looked into this on an H100. They observe that the experts' kernels use it for some data and not for others, for example not for small scattered pieces, and that the advantage depends on the size of the transfer.

### Warp specialisation and register reallocation

If one thread can order a whole tile, why should all threads interrupt their work for it? In a kernel with **warp specialisation** the warps have fixed professions. A producer warp only orders copies. The other warps only compute. Both programs become simple loops, and the hardware overlaps them by itself whenever one side waits. Before, the programmer or the compiler had to interleave the two kinds of instructions by hand.

A **warpgroup** consists of four neighbouring warps, 128 threads. A producer needs only a few registers, and the consumers want as many as possible for their sums. Hopper has an instruction, `setmaxnreg`, with which a warpgroup gives registers back to its block and another takes them.

FlashAttention-3 (Shah and colleagues, 2024) adds two further overlaps for attention. Two consumer groups work alternately: while one calculates exponentials, the other uses the tensor cores ("ping-pong"). And within one group, the exponentials of one tile are calculated while the matrix product of the next already runs. The next section but one shows why this matters.

### Asynchronous tensor-core instructions

On Ampere the matrix instruction belongs to a warp, and the warp has to wait for its result in the usual way. Hopper's `wgmma.mma_async` belongs to a warpgroup. One instruction covers 64 rows of the output and between 8 and 256 columns. $B$ is read directly from the shared memory, $A$ from the shared memory or from registers, and the sums stay in the registers of the 128 threads. The group orders several such products, does something else, and later waits for them.

Blackwell goes a step further. On the B200 a *single thread* starts the matrix product with an instruction of the family `tcgen05`. The sums no longer lie in registers. They have their own storage in the SM, the **tensor memory**. The PTX manual describes it as 512 columns by 128 rows of 32 bits for each block, $512\cdot128\cdot4=262{,}144$ bytes. One reserves columns in units of 32, each unit with 16 KB, and their number must be a power of two. A square of $128\times128$ sums in FP32 needs 128 columns, a quarter.

This removes an old limit. We calculated that a warp tile of $64\times64$ sums costs 128 registers per thread. Now a tile can be large without taking registers. But the results have to come out again, through registers, to be processed or stored. According to a preprint of December 2026 (Li and colleagues), this path carries 256 bytes per tick for each quarter of an SM, on all four Blackwell products that they studied.

In addition two blocks on neighbouring SMs can work on one tile together. Each keeps half of $B$ in its shared memory, and so each needs to load less. And the tensor cores accept **block-scaled** formats, where a group of numbers shares one scale factor: 32 numbers in the MX formats and 16 in NVFP4 (Chapter 40).

On Rubin, NVIDIA says, a tensor core processes twice as many values along $K$ per tick. For the kernel this means half as many rounds of the inner loop. This is a statement of the vendor, and we know of no independent measurement of it.

### Asymmetric scaling: why the exponential and shared memory become bottlenecks

In attention every query meets every key. For one such pair, the tensor cores do $2d$ operations to obtain the score, where $d$ is the size of the head, and later $2d$ to add the weighted value vector. In between one exponential is needed for the softmax. So there are $4d$ tensor-core operations for one exponential.

Let $R_{\mathrm{mm}}$ be the rate of the tensor cores and $R_{\exp}$ that of the exponentials, both per second. The times for one pair are $4d/R_{\mathrm{mm}}$ and $1/R_{\exp}$. Their ratio is

```math
\frac{T_{\exp}}{T_{\mathrm{mm}}}=\frac{R_{\mathrm{mm}}}{4d\thinspace R_{\exp}}.
```

Take $d=128$, so $4d=512$. For the H100 we have $989/(512\cdot3.86)=0.50$: the exponentials need half as long as the matrix products. For the B200 the peak from the 8,192 operations per tick is 2,243 TFLOP/s and the rate of the exponentials 4.38 trillion. The ratio is $2243/(512\cdot4.38)=1.00$. Now they need the *same* time. With $d=64$ the numbers are 1.0 and 2.0. On the B200 with small heads, the unit for exponentials is the bottleneck, however good the matrix product is.

The reason is not that something became slower. One unit became twice as fast, and the others did not. This is what is meant by **asymmetric scaling**. The shared memory has the same problem, as we saw: 32 operations per byte are needed on the H100 and 64 on the B200.

The authors of FlashAttention-4 (Zadouri and colleagues, 2026) therefore changed the algorithm. A part of the exponentials is calculated with a polynomial on the ordinary FP32 units. Some corrections in the running softmax are left out when they are not needed. Intermediate results stay in the tensor memory, and pairs of blocks share $B$. They report up to 1,613 TFLOP/s on a B200, 71 percent of the peak. Chapter 39 explains the algorithm.

NVIDIA has reacted as well. According to its own table, Blackwell Ultra (B300) produces twice as many exponentials per tick and SM as Blackwell, and Rubin twice as many in FP32 and four times as many in BF16. So a relation between units is a decision that is made anew for every chip. A kernel that was balanced on one may have another bottleneck on the next.

### Number formats: how many operations per number?

Smaller formats bring two gains. Fewer bytes have to move, and a tensor core does more operations per tick. The present guide lists as inputs of the tensor cores FP64, TF32, BF16, FP16, FP8, FP6, FP4 and integers, but no chip has all of them. FP8 came with compute capability 8.9 and 9.0, FP6 and FP4 with 10.0. What do these formats do to the ridge?

```python
# Dense peak per GPU in TFLOP/s and memory bandwidth in TB/s, from NVIDIA's pages.
chips = {
    "RTX 3090": (0.936, {"FP32": 35.6, "FP16, FP32 sums": 71}),
    "A100 80 GB": (2.039, {"FP32": 19.5, "BF16": 312}),
    "H100 SXM": (3.35, {"BF16": 989, "FP8": 1979}),
    "B200": (8.0, {"BF16": 2250, "FP8": 4500, "FP4": 9000}),
    "Rubin": (22.0, {"BF16": 4000, "FP8": 17500, "NVFP4": 35000}),
}
size = {"FP32": 4, "FP16, FP32 sums": 2, "BF16": 2, "FP8": 1, "FP4": 0.5, "NVFP4": 0.5}
for chip, (bandwidth, peaks) in chips.items():
    for name, peak in peaks.items():
        ridge = peak / bandwidth
        print(f"{chip:10s} {name:16s} ridge {ridge:6.0f} FLOP/byte,"
              f" {ridge * size[name]:5.0f} operations per number")
```

| chip | format | peak, dense | memory | operations per byte | operations per number |
|---|---|---:|---:|---:|---:|
| RTX 3090 | FP32 | 35.6 TFLOP/s | 0.94 TB/s | 38 | 152 |
| A100 | BF16 | 312 | 2.04 | 153 | 306 |
| H100 | BF16 | 989 | 3.35 | 295 | 590 |
| H100 | FP8 | 1,979 | 3.35 | 591 | 591 |
| B200 | BF16 | 2,250 | 8 | 281 | 562 |
| B200 | FP4 | 9,000 | 8 | 1,125 | 562 |
| Rubin | BF16 | 4,000 | up to 22 | 182 | 364 |
| Rubin | NVFP4 | 35,000 | up to 22 | 1,591 | 795 |

The numbers for B200 and Rubin come from [NVIDIA's pages](https://www.nvidia.com/en-us/data-center/hgx/) and are claims of the vendor. We took the *dense* values. For Rubin, NVIDIA also advertises 50 PFLOP/s for inference, which rely on compressing zeros.

The last column is the useful one. It says how often each number that comes from the memory must be used if the arithmetic is to be busy. Halving the format doubles both the peak and the numbers per second, so within one chip this column hardly changes on the H100 and B200. A smaller format makes a kernel faster on *both* sides of the roofline. But the format alone does not turn a memory-bound kernel into a compute-bound one.

There is a catch. The sums must be kept in FP32, or a large error builds up. Conversion, scaling and activation functions stay in wider formats. So the parts around the matrix product do not become four times faster when the product does. In the preprint of Li and colleagues, replaying the matrix products of one decoding step gave a speedup of 2.3 for NVFP4 over BF16 on a B200, where an isolated benchmark had shown 3.2.

### Research state, 2024–2026

Writing such kernels in plain CUDA C++ has become hard. Several projects raise the level. **CUTLASS** describes tensors, threads and copies as *layouts* that can be combined (Chapter 39). Its language in Python was used for FlashAttention-4; the authors report compile times that are 20 to 30 times shorter than with C++ templates. **ThunderKittens** (Spector and colleagues, 2024) builds kernels from $16\times16$ tiles and a few operations on them. And in the CUDA Toolkit itself there is now a second way to write kernels. In the *tile* model, one program describes what a whole block does with pieces of data, and the compiler distributes it over the threads. The present guide describes it for Python and, from toolkit 13.3 on, for C++.

A second group of papers measures what the documents leave out. Luo and colleagues (2024) examined Hopper, Jarmusch and colleagues (2025) Blackwell. Li and colleagues (2026) warn about the method itself: speeds of isolated kernels predicted the speed in a serving program only if the memory use and the clock were the same. Liu and colleagues (2026) point to another limit. If a chip runs at its power limit, a kernel that moves less data can become faster *even when the waiting was already hidden*, because the saved energy allows a higher clock.

Third, language models write kernels. KernelBench (Ouyang and colleagues, 2025) asks for kernels that replace PyTorch code. KernelBench-Verified (Zhang and colleagues, 2026) repeated this with stricter tests and a stronger baseline. The authors report that models sometimes adapted to the test data and skipped calculations. With the usual test the best model seemed to reach 1.43 times the speed of PyTorch on average. With the stricter one it was 0.88 times, so its kernels were slower. This is a good lesson for human authors too. A speedup needs a strong baseline and tests that a wrong kernel cannot pass.

Except for the abstracts, we have not read or repeated these works. Those of 2026 are preprints.

### Laboratory: performance models, lower bounds and layouts

This program checks the calculations of the theory part. It runs on the CPU in a few seconds. It evaluates the peak rates, simulates the memory with open requests, calculates the intensities and the order of tiles, runs tiled matrix products in a memory that refuses to hold too much, and counts waves, sectors, bank conflicts and buffers. It tests our mathematics and no GPU. In its print-outs, B stands for the peak bandwidth, which we called $\beta$.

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

The tables of the theory part contain its results. Three details are worth a look. The class `G38Fast` stops with an error if a program uses more places than it has, so the counted transfers are honest. The products are compared with NumPy, so no program saves transfers by calculating something wrong. And the test of the Loomis–Whitney inequality with random heaps finds the left side far smaller than the right. Random heaps are far from boxes, and only boxes reach equality.

## Embeddings and other irregular operations

Not everything is a matrix product. An **embedding lookup** takes one row of a large table for each token. There is no arithmetic at all, so it is limited by memory. The rows lie at random places. Within a row the numbers are neighbours. If a warp reads one row of 1,024 numbers in BF16, it moves 2,048 bytes in 64 sectors, all useful. If the rows were only 8 bytes long, each would cost a whole sector, and 75 percent would be wasted. So for irregular access the question is: how long are the pieces?

In the backward pass the direction is reversed. Each token has a gradient that must be added to its row. If a token occurs several times, several threads add to the same row. One solution is atomic addition. It is correct but depends on the order in its last digits. The other is to sort the tokens by their number and then add each group with one owner. This costs a sort, and the result is the same in every run, if the sorting keeps the order of equal keys.

```python
import numpy as np
rng = np.random.default_rng(38)
rows, width, tokens = 1000, 8, 5000
ids = rng.zipf(1.3, tokens) % rows
grads = rng.normal(size=(tokens, width)).astype(np.float32)

def scatter(order):
    table = np.zeros((rows, width), np.float32)
    np.add.at(table, ids[order], grads[order])
    return table

def sort_then_sum():
    # A stable sort brings equal rows together and keeps their order.
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    first = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    table = np.zeros((rows, width), np.float32)
    table[sorted_ids[first]] = np.add.reduceat(grads[order], first, axis=0)
    return table

a, b = (scatter(rng.permutation(tokens)) for _ in range(2))
print("two arrival orders: equal bits", np.array_equal(a, b),
      " largest difference %.1e" % np.abs(a - b).max())
print("sorting, twice: equal bits", np.array_equal(sort_then_sum(), sort_then_sum()),
      " difference to the scatter %.1e" % np.abs(sort_then_sum() - a).max())
count = np.bincount(ids, minlength=rows)
print("most frequent row:", count.max(), "of", tokens, "tokens;",
      (count > 0).sum(), "different rows")
```

The program adds 5,000 gradients in two random orders. The two tables are not equal in all bits; the largest difference is $8\cdot10^{-5}$. With sorting, two runs agree exactly. The most frequent row receives 1,299 of the 5,000 gradients. With atomics, all of these would queue at one address. With sorting they are one long, pleasant sum.

Sparse matrices, the choice of the $k$ largest elements, and the distribution of tokens over experts (Chapter 20) are irregular in the same way. The remedy is often the same: sort the work by its destination, so that neighbours do the same or write to the same place.

## A complete kernel contract: ownership, tails, and stream lifetime

![A partial row changes data participation; it does not remove threads from the block barriers.](../diagrams/cuda-row-ownership.svg)

Here is one kernel with everything that belongs to it. It adds up each row of a matrix, $y_r=\sum_cx_{r,c}$ for the columns $c=0,\dots,C-1$. We write the contract first.

The rows need not lie directly one after another. Row $r$ begins at `r * stride`, and `stride` is at least the number of columns. A block has exactly 256 threads. One block handles one row and is the only one that writes $y_r$. Input and output do not overlap. The values are finite. A matrix without columns is allowed, and its sums are zero. For a matrix without rows the host does not start the kernel.

Now the program follows almost by itself. Thread $t$ adds the columns $t$, $t+256$, $t+512$ and so on. If the row has only 33 columns, the threads 33 to 255 have nothing to add. They store the zero with which their sum began. Then the tree combines 256 partial sums, and in each round everybody comes to the barrier. The `if` decides who calculates.

May a thread leave with `return` when its first column lies behind the end? The barrier would not hang, as we saw. But its place in the shared memory would contain an old number, and the tree would add it. So the answer is no. The test for the *row* at the beginning is another matter: all threads of a block have the same row number, so they all leave or all stay.

Since each output has one owner, no atomic operation is needed. The address calculation uses `size_t`, because the product of row and stride can exceed 32 bits. And `__restrict__` is a promise that the caller must keep. Leaving it out would not make the kernel correct for overlapping arrays: one block could overwrite numbers that another has not read yet.

### Warp operations are a separate proof obligation

One can replace a part of the tree by shuffles. Then a new question must be answered: do all lanes named in the mask really execute the shuffle? The simplest way is a full warp, in which lanes without data contribute zero.

It is not enough to pass the mask of the lanes that happen to be active. Suppose only the lanes 0, 5 and 9 have data. `__shfl_down_sync` with distance 1 asks lane 1 for its value, and not "the next active lane". The lanes do not close ranks. A reduction written for 32 neighbours is wrong for three scattered ones, whatever mask one passes.

A barrier for one warp, `__syncwarp()`, says nothing about other warps. If warp 0 reads what warp 1 has written, the block needs its barrier. And atomic operations do not mean "everybody is finished". They only protect the single number.

### Asynchrony extends the contract beyond the launch

When the call that starts a kernel returns, the kernel has usually not begun. So the host must not free or overwrite its data yet. The contract includes the time: *who may touch the buffer, and from when on?*

With two buffers for the input, ownership goes in a circle. The host fills buffer A. The copy reads it. When the copy is finished, and an event says so, the host may fill A again. On the device, the kernel reads the copy, and only after the kernel may the next copy overwrite it. If one of these transitions is missing, the program works nearly always and sometimes calculates with half of the wrong batch. In Python there is an additional trap. A tensor that is no longer referenced may be given to somebody else, although a kernel in another stream still reads it.

Pinned memory makes overlap possible. Whether it really happened is shown by the time axis of a profiler.

### Validate semantics before throughput

Test the lengths where something changes: 0, 1, 31, 32, 33, 255, 256, 257. Test rows with a gap between them, and fill the gap with large numbers, so that a kernel that reads too far gives a clearly wrong sum. Run the kernel twice in a row. Compare with a more exact reference and with an independent library.

The tools of the last sections complete this and do not replace it. A kernel that reads the gap stays inside its allocated memory, so memcheck is satisfied. A kernel that adds a column twice has no race, so racecheck is satisfied. Only the comparison with the right answer finds these.

The test below also shows a handoff between two streams. The host fills pinned memory and enqueues the upload on `copies`. It then records `input_ready` on that same stream, so the event completes after the upload. The wait on `compute` is queued before the kernel. The input is therefore ready when the kernel starts. The download runs on `compute` after the kernel, and `cudaStreamSynchronize(compute)` waits before the CPU reads the result or frees either buffer. This test synchronizes for each result. A pipeline uses separate buffers for successive batches so the next upload can overlap the current kernel. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)

Each launch starts with a NaN in every output slot. If a valid row is never written, the NaN survives. The check rejects non-finite values explicitly because a comparison such as `abs(NaN) > tolerance` is false. [Source file](../cuda/strided_rows.cu)

{{include:cuda/strided_rows.cu|cpp}}

It is compiled and tested with

```bash
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -O2 -arch=sm_70 \
  ml-interview-book/cuda/strided_rows.cu -o /tmp/strided-rows
/tmp/strided-rows
compute-sanitizer --tool memcheck /tmp/strided-rows
compute-sanitizer --tool racecheck /tmp/strided-rows
```

The option `sm_70` selects a target supported by the example. The program returns 77 if there is no usable device. An earlier version of this fixture passed all 27 shapes on an RTX 3090, with zero memcheck errors and zero racecheck hazards. The current fixture adds the two-stream handoff and checks each nonempty shape twice. The small, exactly representable inputs isolate indexing and synchronization from rounding effects.

**Exercise 38.R1 (zero identity).** A row has 33 elements. Can 223 threads return before the reduction? **Solution.** No. The barriers would not hang, because threads that have ended are not counted. But the tree adds the shared-memory places of all 256 threads, and those of the 223 would contain old values. They must store zero. If a *whole block* leaves because its row does not exist, this is fine: all its threads decide the same.

**Exercise 38.R2 (a valid-address bug).** The stride is 40, but a row has only 33 columns. A kernel adds all 40 values. What detects the error? **Solution.** The comparison with a reference that uses 33 columns, together with conspicuous values in the gap. Memcheck does not have to notice anything, since all 40 addresses belong to the array. The logical shape is a part of correctness.

**Exercise 38.R3 (one output, many blocks).** Two blocks both execute `out[0] = partial`. Why does the result change from run to run? **Solution.** They overwrite each other, and the last one wins. Neither result is the whole sum. Collect the partial sums in an array and add them in a second launch, or use an atomic addition to a number that was set to zero before. The latter gives the right sum, but for floating-point numbers the last digits can still vary.

**Exercise 38.R4 (lifetime).** A copy is put into stream A. Then a kernel that reads the copied data is started in stream B. Does the order of the two calls guarantee that the data are there? **Solution.** No. Different streams have no order. Record an event in A after the copy and let B wait for it. If a program relies on the special behaviour of the default stream, it should say so.

## The same ideas on other machines

A good way to test one's understanding is to describe another machine with the words of this one. We compare three.

**A CPU core** has few threads and hides the waiting with caches and guessing. Its vector unit handles, for example, 16 numbers of FP32 with one instruction (512 bits). What we called coalescing exists there as well: a cache line has 64 bytes, and a loop that uses one number per line wastes 15 of 16. A matrix product for a CPU is tiled for its caches in the same way as ours for the shared memory. If the work is small, full of branches or strictly sequential, the CPU wins.

**AMD's GPUs** follow nearly the same model with other names. The programming interface **HIP** resembles CUDA so closely that many programs are translated automatically. A warp is called *wavefront*, an SM *compute unit*, shared memory *local data share* (LDS). The important difference is a number. On the Instinct accelerators a wavefront has 64 lanes, on the Radeon cards 32 ([AMD's table](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)). The MI355X has 256 compute units with 160 KB of LDS each. A kernel with the constant `0xffffffff` as a mask, or with `threadIdx.x / 32`, is then wrong. So write the width of the warp as a variable from the beginning. Tile sizes must be chosen anew.

**Google's TPUs** think differently. Their main part is a large matrix unit, a **systolic array**: a grid of multiply-add cells through which the numbers move from neighbour to neighbour, so that a number read once is used in a whole row. According to [Google's documentation](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) this grid has $128\times128$ cells up to version 5 and $256\times256$ in the versions 6e and 7x. A separate vector unit does the activations. There are no thousands of threads. One usually writes no kernels but whole tensor programs, and the compiler XLA plans the data movement beforehand. Those who want control use Pallas, in which one describes the work of a tile. Shapes that do not fill the grid waste cells, so the advice on multiples of the tile size applies here even more strongly.

| idea | CPU | NVIDIA GPU | AMD GPU | TPU |
|---|---|---|---|---|
| unit of the program | thread with vectors | block of threads | work-group | tensor operation |
| numbers per instruction | for example 16 (FP32, 512 bits) | 32 lanes | 64 or 32 lanes | a tile of the matrix unit |
| who hides the waiting | caches, guessing | many warps, copies in the background | many wavefronts | the plan of the compiler |
| workbench on the chip | cache, automatic | shared memory, by hand | LDS, by hand | on-chip memory, by compiler or Pallas |
| usual ways to program | C++, OpenMP | CUDA, Triton, tiles | HIP, Triton | JAX, PyTorch/XLA, Pallas |

What remains the same everywhere is this: bytes are expensive, operations are cheap, numbers that have been fetched must be used often, and enough work must be on its way to cover the waiting.

## Implementation laboratory

The complete older kernels with their tests are in [`cuda/kernels.cu`](../cuda/kernels.cu). They are built and run like this:

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -lineinfo -ccbin g++-11 -Xptxas=-v cuda/kernels.cu -o kernels
./kernels                                     # exit 0 if all checks pass, 77 if no GPU
compute-sanitizer --tool memcheck ./kernels
compute-sanitizer --tool racecheck ./kernels
```

Replace `sm_86` by the compute capability of your card; `nvidia-smi --query-gpu=compute_cap --format=csv` shows it. For this edition we compiled the file again and ran it. All checks passed. The speeds were near the older ones, for example 809 GB/s for SAXPY, 261 and 800 GB/s for the two transposes, and 1.9, 2.7, 6.9 and 12.6 TFLOP/s for the four matrix products.

The new measurements come from `cuda/measure_ch38.cu`. Its first argument is the number of repetitions, 15 if none is given. A second argument divides the sizes, for runs under a slow sanitizer:

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -ccbin g++-11 cuda/measure_ch38.cu -o measure
./measure
compute-sanitizer --tool racecheck ./measure 1 256
```

It takes about 7 seconds and a little more than 1 GB of GPU memory. Try to predict each line before you run it. If your card gives other numbers, ask which quantity of the models has changed.

The following program measures from Python, with events. It shows three of our themes in a few lines: a vector operation near the limit of the memory, matrix products of growing size, and the copy of a transposed matrix.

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

On the machine of the December run (PyTorch 2.8) it printed 805 GB/s for the vector operation. The products with $N=256$, 1,024 and 4,096 reached 3.3, 18.9 and 22.7 TFLOP/s in FP32 and 3.5, 54.8 and 57.5 TFLOP/s in FP16. The last number is 81 percent of the 71 TFLOP/s in the white paper, where our simple tensor-core kernel had 18 percent. The small products are slow because the start of the kernel counts, and because there are too few tiles for 82 SMs. The contiguous copy reached 779 GB/s and the transposed one 306. PyTorch does not use a tiled kernel there, it seems. This was a single run. Without a GPU the program says so and ends.

The last program checks the calculations that were done by hand in the text and in the exercises. It prints one line if all are right.

```python
# The small hand calculations of this chapter.
from math import ceil, exp, sqrt

def near(x, y, tol=0.006):
    return abs(x - y) <= tol * abs(y) + 1e-12

# The toy machine and the memory table.
assert 8 * (1 + 10 + 1 + 1) == 104 and 100 == 1 * 64 + 1 * 32 + 4
assert near(35.6 / 0.936, 38) and near(35.6e12 / (0.936e12 / 12), 456)
assert near(554 / 1.93, 287) and near(82 * 128 / 35, 300)
assert near(2 * 9.501e9 * 48, 912e9) and near(874 / 912, 0.96)
assert 5 * 16 + 3 == 83 == 2 * 32 + 19 and near(12 * 2**26 / 1.01e-3 / 1e9, 797)
# Loads per SM and ticks per load in the bank experiment.
loads = 4 * 8 * 4096
assert loads == 131072 and near(2.171e-3 * 1.93e9 / loads, 32)
assert near(0.140e-3 * 1.93e9 / loads, 2.06) and near(2.171 / 0.140, 15.5)
assert near(0.399 / 0.342, 1.17) and near(4.339 / 0.546, 7.9)
# Occupancy.
assert 65536 / (256 * 64) == 4 and 65536 // (72 * 256) == 3 and 228 // 60 == 3
# Matrix products with equal operation counts.
for m, k, n, size, ratio in ((8192, 4096, 4096, 167772160, 1638.4),
                             (64, 4096, 524288, 4362600448, 63.0)):
    assert 2 * m * k * n == 274877906944
    assert 2 * (m * k + k * n + m * n) == size and near(274877906944 / size, ratio)
assert near(63 * 3.35, 211) and near(1 / 0.95, 1.053)
# Shuffles with 8 lanes.
v = [3, 1, 4, 1, 5, 9, 2, 6]
seen = []
for d in (4, 2, 1):
    v = [v[i] + (v[i + d] if i + d < 8 else 0) for i in range(8)]
    seen.append(v[:d])
assert seen == [[8, 10, 6, 7], [14, 17], [31]]
# Compaction with the method of Hillis and Steele.
p = [1, 0, 0, 1, 1, 0, 1, 1]
steps = []
for d in (1, 2, 4):
    p = [p[i] + (p[i - d] if i >= d else 0) for i in range(8)]
    steps.append(p)
assert steps == [[1, 1, 0, 1, 2, 1, 1, 2], [1, 1, 1, 2, 2, 2, 3, 3],
                 [1, 1, 1, 2, 3, 3, 4, 5]]
# Matrix kernels, tensor cores, transfers.
assert near(12.6 / 71, 0.18, 0.02) and near(57.5 / 71, 0.81) and 16**3 == 4096
assert near(18.4 / 35.6, 0.52, 0.01) and near(21.8 / 35.6, 0.61, 0.01)
assert 50304 % 64 == 0
assert near(6.9 / 35.6, 0.19, 0.03) and near(0.25 * 0.936, 0.234)
# Theory: tiles, waves, streaming, buffers.
assert near(128 * 108 / 21, 658) and near(128 * 108 / 109, 127)
assert near(144 / 264, 0.545) and near(9216 / (132 * 70), 0.997)
assert near(989 / (512 * 3.86), 0.5) and near(2243 / (512 * 4.38), 1.0)
M = 114 * 1024
assert near(4096**2 * 128**2 / M + 4096 * 128, 2.9e6, 0.02)
assert near(2 * 4096**2 * 128 / sqrt(M), 12.6e6, 0.01) and near(sqrt(M), 342)
assert 512 * 128 * 4 == 262144 and 32 * 128 * 4 == 16384 and 5 ^ 3 == 6
assert 2 * 128 * 128 * 64 / 4096 == 512 and 2 * 128 * 64 * 2 == 32768
# Interview questions.
assert near(3.35e12 * 600e-9 / 132 / 4, 3807) and near(0.8847 / 1.2, 0.74)
assert near(8 * 4096 * 16384 / 1e6, 537) and 11008 == 86 * 128
assert near(96 / 132, 0.73) and 1 + ceil(1 / 0.4) == 4
assert near(65536 / 0.4e-6 / 1e9, 164) and near(163.84 * 132 / 1000, 21.6)
# Exercises.
assert ceil(10000 / 128) == 79 and 79 * 128 - 10000 == 112
assert 65536 // 2048 == 32 and near(1.5e12 * 400e-9 / 128, 4690)
assert near((31 * 20 + 60) / 32, 21.25) and near(80 / 21.25, 3.8, 0.02)
assert near(312 / (4 * 128 * 2.436), 0.25) and near(8 + 12 * 31 + 3, 383)
assert near(2 * 128 * 132 * 1.83e9 / 1e12, 61.8) and near(61.8 / 3.35, 18.5)
assert near(240 / 296, 0.81) and near(480 / 592, 0.81) and near(120 / 148, 0.81)
assert near(1 / (2 * sqrt(6)), 0.204) and near(32 / 12, 2.7, 0.02)
tile = {32 * r + (0 ^ r % 32) for r in range(0, 64, 2)}
assert len(tile) == 32 and len({w % 32 for w in tile}) == 16
print("all small calculations of this chapter: passed")
```

## Interview questions with model answers

Short questions come first. They are often asked to see whether somebody has really used the machine. A good answer has two or three sentences, and one number.

**"Explain the CUDA thread hierarchy and why blocks must be independent."** Threads form warps of 32, which execute one instruction at a time. Warps form blocks. A block lives on one SM, shares its memory and can use barriers. The blocks form the grid. The hardware may run blocks in any order, and not all have to live at the same time. A block that waits for another could wait forever. This independence allows the same program to run on chips with 10 or 200 SMs.

**"What is memory coalescing?"** The hardware combines the 32 addresses of one load into as few pieces of 32 bytes as possible. 32 neighbouring FP32 numbers need 4 pieces. If they are 8 or more places apart, they need 32 pieces and use one eighth of what is moved.

**"What is a bank conflict, and how do you fix the transpose's?"** Shared memory has 32 banks, and each gives out one word of 4 bytes per tick. Different words from the same bank must wait for each other. A column of a tile with 32 words per row lies in a single bank. With 33 words per row, lane $\ell$ finds its word in bank $(\ell+c)\bmod32$, a different one for each lane. On our card this made column reads 15 times faster and the whole transpose 17 percent.

**"Compute occupancy for 64 registers per thread, 256-thread blocks, 16 KB shared memory on compute capability 8.6."** The registers allow $65536/(64\cdot256)=4$ blocks, the shared memory 6, the warps 6. So 4 blocks live there, with 32 of 48 warps, 67 percent.

**"Is this kernel memory- or compute-bound?"** Count its operations and the bytes it moves, and divide. Compare with the peak divided by the bandwidth of the chip. Operations on single elements, normalization and the matrix-vector products of decoding are memory-bound. Large matrix products are compute-bound. Then check with a profile, because a kernel can also be below both limits.

**"Write a block reduction."** Every thread adds up its part of the array with a grid-stride loop. Then the warps add their lanes with shuffles. Each warp writes one number to shared memory. After a barrier the first warp adds these. Each block writes one partial sum, and a second launch adds the partial sums. Threads without data contribute zero.

**"Why might a kernel at 30% occupancy be fast?"** Because occupancy is only one way to have enough bytes on their way. Several independent loads per warp, wide loads or copies in the background do the same. In our measurement 25 percent occupancy with loads of 16 bytes reached the bandwidth of 100 percent with loads of 4 bytes.

**"Why use CUDA graphs?"** To start many small kernels with one call. In our measurement this saved 0.7 microseconds per kernel. It matters for decoding, where kernels are short, and not for long ones. Shapes and addresses are recorded; addresses and arguments can be updated if the structure stays the same.

**"Half the threads in a warp take the `if` and half take the `else`. What happens?"** *(A similar question is described on techinterview.org, 2026, without a company, in our wording.)* The warp executes both branches one after another, each with the other lanes switched off. The time is the sum of both. If the halves were in different warps, nothing would be lost. For short branches the compiler uses predication; for long ones sort the work.

**"This kernel has 50 percent occupancy. How do you get it to 100?"** *(Described on techinterview.org, 2026, without a company, in our wording.)* First ask whether it is worth it. Is the memory already near its peak? Then more warps bring nothing. Do the warps wait for memory while the memory is idle? Then find the tightest limit: registers, shared memory, or the number of blocks. Fewer registers, smaller tiles or larger blocks may help. Often wider or additional independent loads are the cheaper solution.

**"What is the difference between shared memory, local memory and registers?"** Registers belong to one thread and are the fastest. Shared memory lies in the SM and belongs to a block. Local memory also belongs to one thread, but it lies in the slow global memory. The compiler uses it when the registers are not enough. If a kernel suddenly becomes slow after a small change, look whether it spills.

**"Does `__syncthreads()` make my writes visible to other blocks?"** It orders the accesses among the threads of the block. For other blocks one needs atomic operations with release and acquire at device scope, or simply a new kernel launch in the same stream.

## Hard interview questions with worked answers

Questions about GPUs for research engineers are usually small calculations on paper: where does a kernel lie on the roofline, how many requests must be open, how is a time measured correctly? Try each one before you read on. The numbers for the H100 SXM come from its data sheet and serve only for the arithmetic.

**Q1 (math). "Where do an elementwise addition and a large matrix multiplication sit on the roofline of an H100?"** The chip does 989 TFLOP/s in dense BF16 and its memory delivers 3.35 TB/s. The ridge is at 295 operations per byte.

The addition of two vectors does one operation per element and moves 6 bytes, two numbers in and one out. The intensity is $1/6$, and the limit $3.35/6=0.56$ TFLOP/s. This is less than 0.1 percent of the peak. The time is given by the bytes alone.

The product of two $4096\times4096$ matrices does $2\cdot4096^3$ operations and moves at least the three matrices once, $3\cdot4096^2\cdot2$ bytes. The intensity is $4096/3\approx1{,}365$. So the arithmetic is the limit, *if* each number is fetched only once. A poor program fetches tiles repeatedly and may still be limited by memory. A matrix times a single vector has an intensity of about 1 and is memory-bound again.

Say what follows from this. On the left side of the ridge, move fewer bytes: merge kernels, use smaller formats. On the right side, use the tensor cores better: larger tiles, better shapes.

**Q2 (math). "Use Little's law to explain why a GPU needs so many threads in flight."** To deliver $\beta$ bytes per second, each of which needs the time $L$, the memory must have $\beta L$ bytes on their way at every moment. With 3.35 TB/s and about 600 ns (an assumption) these are 2.0 MB. Divided among 132 SMs, each needs about 15 KB, or 3,800 open loads of 4 bytes. A warp with one load per lane has 32.

So a kernel needs many warps, or several independent loads per warp, or wide loads, or large copies in the background as with Hopper's TMA. The three factors multiply. This explains two observations at once. A kernel with few warps can be fast if each has much on its way. And a kernel with little parallel work cannot reach the bandwidth, however clean its code is. On an RTX 3090 we measured 35 GB/s with one warp per SM and one load, and 848 GB/s with 48 warps.

**Q3 (debugging). "You time a CUDA kernel with Python's `time.time()` around the call and get a few microseconds regardless of input size. What is wrong?"** The call only puts the kernel into a queue. The clock measures this and not the work. If the clock of the host is used, wait for the GPU *before* starting it, so that older work is finished, start the kernel, wait again, and stop. If only the time on the device is wanted, record an event before and after the kernel in the same stream, wait for the second, and ask for the time between them.

Then name the finer points. The first run contains preparations such as compiling and reserving memory. Repeat and report the median and the spread. With small inputs all data may lie in the L2 cache, 50 MB on the H100, and the bandwidth looks too good. The clock can change with the temperature. And compare with the roofline: a result above the roof is a mistake in the measurement.

**Q4 (depth). "Why do matrix dimensions that are multiples of 8, 16, or 64 run faster?"** For four reasons. The tensor cores multiply tiles of a fixed shape, for example $16\times8\times16$ for the `mma.sync` instructions with BF16, and the kernels combine them to tiles of 64 or 128 per block. A size that does not fit leaves part of a tile empty, or needs a second, slower kernel for the edge. Second, wide loads need addresses divisible by 16 bytes, so rows should start at such addresses. For FP16 and BF16 this means a multiple of 8 numbers. Third, the number of tiles should fill the waves; a few tiles too many cost a whole additional wave. Fourth, libraries have prepared their best kernels for the common sizes.

A calculation makes it concrete. A width of 4,097 with tiles of 128 needs 33 tiles instead of 32, about 3 percent more work for one additional column. For small matrices it is worse: 129 needs two tiles and wastes almost half. Therefore vocabularies are filled up to multiples of 64 or 128 and hidden sizes are chosen like 11,008, which is $86\cdot128$.

**Q5 (depth). "What does kernel fusion save for a bias-add followed by GELU after a matrix multiplication?"** Without fusion the product writes its result to memory. The next kernel reads it, adds the bias and writes it. The third reads it again, applies GELU and writes. For $N$ outputs in BF16, the two small kernels move $2\cdot2\cdot2N=8N$ bytes.

With fusion, bias and GELU are applied while the outputs are still in the registers. The $8N$ bytes and two launches disappear. For an activation of size $4096\times16384$, $N=6.7\cdot10^7$, these are 537 MB, or 0.16 ms at 3.35 TB/s, for each layer and each small batch. For a small matrix product this can be as long as the product itself. Compilers do such fusions for chains of small operations. Fusion with matrix products is offered by libraries such as cuBLASLt and CUTLASS.

**Q6 (depth). "What is warp divergence, and how much can it cost?"** All 32 threads of a warp execute one instruction at a time. If they take different branches, the warp executes one branch after another. The cost is the sum over all branches that occur. In the worst case, with 32 different paths, the code is 32 times slower. Between warps there is no such cost.

We measured 7.4 times the time for 8 paths. Remedies: sort the work so that a warp does the same, replace short branches by a selection, or treat the long cases in another kernel. Since Volta each thread has its own program counter. This allows threads to wait for each other in divergent code, but it does not remove the cost.

**Q7 (math). "Prove that no schedule of classical matrix multiplication can move fewer than order $`n^3/\sqrt M`$ words through a fast memory of $`M`$ words, and say which schedule attains it."** Cut the program into segments with $M$ transfers each. In one segment at most $2M$ different elements of $A$ can be used: they were there at the start or came in. The same holds for $B$. At most $2M$ elements of $C$ can be changed: their new values are still there at the end or were written out.

Each multiply-add is a point $(i,j,k)$. The three shadows of the points of a segment are the used elements of $A$, $B$ and $C$. By the inequality of Loomis and Whitney, the number of points is at most the root of the product of the shadows, $(2M)^{3/2}$. So there are at least $n^3/(2M)^{3/2}$ segments, and at least $n^3/(2\sqrt2\sqrt M)-M$ transfers.

A program that keeps a square of $b\times b$ sums with $b\approx\sqrt M$, and brings in one column piece of $A$ and one row piece of $B$ for each $k$, needs $2n^3/b+n^2$ transfers. This is the best possible to leading order.

Typical follow-ups: What was assumed? (The classical algorithm and two levels of memory, and no intermediate value is thrown away.) Why a square tile? (The loads are proportional to $1/b_1+1/b_2$.) What does it mean on a GPU? (It holds at each boundary separately.) In our counting program, the $12\times12$ tile needs 1.07 times the value $2n^3/\sqrt M+n^2$ and a $2\times24$ tile 2.22 times.

**Q8 (math). "A bandwidth-bound elementwise kernel reaches 40% of HBM peak at full occupancy. What does Little's law tell you, and what would you change?"** The bandwidth is at most the bytes in flight divided by the latency. The number of warps is already at its limit. So the bytes per warp are too few. With one load of 4 bytes per thread, a warp has 128 bytes on the way. On an A100 all 6,912 warps together have 0.88 MB, and with 2 TB/s and 600 ns one needs 1.2 MB. (These numbers would allow about 74 percent. At 40 percent, look for additional causes.)

Load 16 bytes at a time (`float4`), or let each thread request two to four numbers before it uses the first. Check with a profile: the warps should wait for memory while the memory is not busy. After the change, the bandwidth should grow almost in proportion until the memory is full. If it does not, the reason is another one: sectors that are only partly used, or a kernel that is so short that its start counts.

**Q9 (depth). "A $`128\times128`$ GEMM tile has an arithmetic intensity of 64 FLOP/byte, while the A100's DRAM ridge is about 153. Why are such kernels compute-bound in practice?"** The number 64 counts the loads of one tile as if no other tile needed the same data. But tiles in one row of tiles share a piece of $A$, and those in one column a piece of $B$. The first one brings it into the L2 cache. If 108 tiles run at the same time in $R$ rows and $C$ columns, the global memory delivers only $R+C$ pieces, and the intensity becomes $128\cdot108/(R+C)$. For a nearly square arrangement this exceeds 600.

It does not happen by itself. If the tiles are numbered row by row in a wide output, all 108 lie in one row, and the intensity is 127, below the ridge. Therefore libraries number them in groups. Then name the next limits: the bandwidth of the L2 cache, and that of the shared memory, for which a warp tile of $64\times64$ has an intensity of 32 where 16 are needed.

**Q10 (debugging). "A $`1536\times1536\times4096`$ BF16 GEMM on an H100 runs at about half the throughput of a $`2048\times2048\times4096`$ one. Why, and what can you do?"** Count the tiles of $128\times128$. The smaller problem has $12\cdot12=144$ for 132 SMs. One wave is full, and in the second only 12 SMs work. The used share is $144/264=0.545$. The larger problem has 256 tiles in two waves, 0.970.

One can choose another tile: $128\times192$ gives $12\cdot8=96$ tiles, one wave with 73 percent. One can divide $K$ (split-K), so that there are more pieces of work. Or one gives every SM an equal part of the $144\cdot64$ inner steps (Stream-K), with a share of 0.997 before the repair of divided tiles. Libraries choose with tables and measurements. So look first at the name of the kernel in the profile, to see what the library has chosen.

**Q11 (depth). "Why did attention kernels need redesigning for Blackwell when matrix multiplications did not?"** Attention needs two different units. For each pair of query and key there are $4d$ operations on the tensor cores and one exponential on another unit. The ratio of the times is $R_{\mathrm{mm}}/(4dR_{\exp})$. On the H100 it is 0.5 for $d=128$. FlashAttention-3 hides this by doing both at the same time. On the B200 the tensor cores became twice as fast per SM, and the exponentials did not. The ratio is 1.0, and for $d=64$ even 2.0. Then even perfect overlap does not hide them.

So the algorithm had to change: calculate a part of the exponentials as a polynomial on the FP32 units, leave out unneeded corrections, keep intermediate results in the tensor memory, and share the loads of $B$ between two blocks. A pure matrix product only needs larger tiles, and these are what the new chip offers.

**Q12 (debugging). "Nsight Compute reports an 8-way bank conflict on the shared-memory loads of a tensor-core GEMM's $`B`$ tile, stored with 128-byte rows. What is the cause and the fix?"** When the operand is loaded, 8 lanes read chunk $j$, 16 bytes, from 8 consecutive rows. Each row has 128 bytes, exactly 32 banks. So chunk $j$ of every row starts at the same bank, and the 8 reads want the same four banks.

Adding 16 bytes to each row would shift the rows against each other. It would also destroy the row length of a power of two, which copy units and wide loads like. The better solution stores chunk $j$ of row $r$ at the place $j\oplus(r\bmod8)$. Within a row this is a permutation, and in 8 consecutive rows the same chunk lies in 8 different places. The one who writes and the one who reads must use the same rule. On our card, reads of a chunk column became 8 times faster and as fast as reads of neighbours.

**Q13 (design). "Explain the CUDA execution model and occupancy, then write a single-precision matrix multiply and make it fast. How would you compare it with cuBLAS?"** *(Listed on PracHub; seen only as a search extract, in our wording.)* Begin with the hierarchy in three sentences and with the contract: shapes, row-major storage, edges. Then develop the kernel in stages and say for each what the limit is.

*Naive:* one thread per output, a quarter operation per byte, limited by the global memory. *Tiled:* blocks load $32\times32$ pieces into shared memory, the traffic falls by 32, two barriers per round; now two reads from shared memory for one multiply-add. *Register blocking:* $4\times4$ outputs per thread, 16 multiply-adds for 8 reads. *Then:* the next tile is loaded in the background, wide loads, no bank conflicts, tensor cores if the precision allows it.

For the comparison use the same shapes and formats, several sizes including awkward ones, warmed up and repeated, with events. Report the share of the peak. On an RTX 3090 our three stages reach 2.2, 2.5 and 6.9 TFLOP/s and cuBLAS 18.4 at $1024^3$, of 35.6 possible. Say honestly that you would use cuBLAS unless you need fusion.

**Q14 (depth). "What does the Tensor Memory Accelerator on Hopper do, and when does it help?"** *(Listed on PracHub under NVIDIA; seen only as a search extract, in our wording.)* It copies whole tiles between global and shared memory in the background. A single thread gives the order. The unit calculates the addresses from a description of the array, handles the edges, can write a conflict-free order and can deliver one tile to several blocks of a cluster. Completion is reported by a barrier that counts bytes.

It helps if the pieces are large and regular, if several blocks need the same piece, or if the threads would otherwise spend registers and instructions on loading. It helps little for small scattered pieces, where ordinary asynchronous copies are the simpler choice, and not at all if the kernel is limited by something else. Overlap is needed too: if the kernel orders one tile and waits for it, the unit has nothing to hide. A short calculation of the number of buffers, $1+\lceil L/t_c\rceil$, makes the answer convincing.

**Q15 (design). "Count the distinct strings in a large list with a hash table that you write yourself. Then parallelize it for a GPU."** *(Listed on PracHub under NVIDIA; seen only as a search extract, in our wording.)* On the CPU: an array of slots, a hash function, and linear search from the slot of the hash until the string or an empty slot is found. An empty slot means a new string.

On the GPU, strings of different length are unpleasant. Store all characters in one array and the beginnings in another. Each thread hashes one string. To insert, it tries `atomicCAS(&slot[h], EMPTY, my_index)`. If the answer is EMPTY, the thread owns the slot, and the string is new. If another index is there, compare the two *strings*, not only the hashes. If they are equal, stop; otherwise try the next slot. The characters were written before the kernel started, so no release is needed. The number of new strings is summed with a reduction and not with one global counter.

Then discuss the machine. Threads of a warp need different numbers of steps, which is divergence. The slots are at random places, so each access costs a sector for a few bytes. A table that is at most half full keeps the searches short. The alternative is to sort the 64-bit hashes with a library, compare neighbours, and check the strings in groups of equal hashes. It is regular, deterministic and often easier to defend.

**Q16 (debugging). "A kernel gives correct results on your RTX card in 10,000 runs and sometimes wrong ones on another GPU. The code uses shared memory. What do you check?"** A race is the first suspicion. On one chip the warps happen to run in an order that hides it. We left out a necessary barrier on purpose, and all 1,200 runs were right. Run racecheck on a small input, on the *same* card; it finds this without a wrong result.

Then look for assumptions about the chip: lanes that are expected to march in step without `__syncwarp`, a cooperative algorithm that expects all blocks to live at the same time, a fixed number of SMs, a warp size of 32 on another vendor's chip. Look for shared memory that is read before it was written; the old contents differ. And for a sum of floating-point numbers whose order depends on the grid size, "wrong" may only mean "other last digits". So ask first how large the difference is.

**Q17 (math). "Your tile pipeline loads 64 KB per step, and one step computes for 0.4 microseconds. A load takes 1 microsecond. How many buffers do you need? Is the memory fast enough?"** Two questions are mixed here, and good candidates separate them. The latency needs $1+\lceil1/0.4\rceil=4$ buffers, 256 KB. This is more than the 228 KB of an SM of the H100.

The bandwidth is another matter. Each SM needs 64 KB in 0.4 microseconds, 164 GB/s. For 132 SMs these are 21.6 TB/s. The global memory delivers 3.35. So no number of buffers helps, unless most of the data come from the L2 cache or are shared by several blocks. The tile must be used for more operations. Buffers hide latency and never create bandwidth.

**Q18 (depth). "A colleague shows a kernel, written by a language model, that is 1.4 times faster than PyTorch. How do you check the claim?"** Correctness first. Compare with a more exact reference on several kinds of inputs: random, large, tiny, constant, with zeros and negative numbers, and with awkward shapes. A program can recognize a favourite test, for example all values between 0 and 1, and skip the work. Run memcheck and racecheck.

Then the baseline. Is PyTorch allowed to use the tensor cores, for example with TF32? Are both sides warmed up, synchronized and repeated? Is the memory use the same? The authors of KernelBench-Verified report that the average speedup of the best model fell from 1.43 to 0.88 after such corrections. Finally compare with the roofline. If an operation on single elements was already at 90 percent of the bandwidth, a factor of 1.4 is impossible without moving fewer bytes.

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

The program recalculates the numbers of Q1, Q2 and Q5. With a GPU it also shows the effect of Q3. On our card the clock without waiting showed 0.08 ms for a matrix product that needed 47 ms.

## Exercises

The first exercises need one step, the last ones several. Numbers for chips are in the tables of this chapter.

**Exercise 38.1.** A warp reads `float` elements at indices `base + 2*lane`. How many bytes are transferred per warp, and what is the transaction efficiency?

*Solution.* The addresses are 8 bytes apart. From the first to the last they span $31\cdot8+4=252$ bytes. If the address of `base` is divisible by 32, they lie in 8 sectors, 256 bytes. 128 are used, 50 percent. With an unlucky beginning of `base`, 8 bytes or more behind such an address, a ninth sector is touched.

**Exercise 38.2.** In `__shared__ double tile[32][32]`, does reading a column conflict? (Assume 32 banks of 4 bytes and that the hardware serves 8-byte accesses in two half-warp phases.)

*Solution.* A `double` takes two words. Row $\ell$, column $c$ begins at word $2(32\ell+c)$. The remainder after division by 32 is $2c\bmod32$ for every lane, so all lanes conflict. With 33 numbers per row the first word is $2(33\ell+c)$ and the bank $(2\ell+2c)\bmod32$. For 16 lanes with consecutive $\ell$ these are 16 different even banks, and the second words take the odd ones. No conflict within a half warp.

**Exercise 38.3.** Estimate the time of a LayerNorm over a $16384\times4096$ bf16 tensor on a GPU with 2 TB/s, assuming one read and one write.

*Solution.* The tensor has $16384\cdot4096\cdot2$ bytes, 134 MB. Read and written once: 268 MB. At 2 TB/s this takes 0.13 ms. If mean, variance and normalization are three separate passes, the input is read three times and written once, 537 MB or 0.27 ms, and more if intermediate results are stored.

**Exercise 38.4.** Why does the tiled SGEMM need a barrier after the inner product loop?

*Solution.* Without it a fast thread could begin the next round and overwrite `As` and `Bs` while a slower thread still reads the old values. The slower thread would then add wrong products. This is a race between a read and a later write.

**Exercise 38.5.** A grid of 400 blocks runs on 82 SMs with 4 blocks resident per SM. How many waves, and what fraction of the second wave's capacity is used?

*Solution.* A wave has $82\cdot4=328$ blocks. The other 72 form a second wave and use $72/328=22$ percent of it. In the simple picture the time is that of 656 blocks.

**Exercise 38.6.** A training step calls `loss.item()` for logging every iteration and runs 20% slower than expected. Why?

*Solution.* `.item()` copies the value to the host and waits for all work before it. Then the queue of the GPU is empty. While the host starts the kernels of the next step, the GPU waits. Write the loss only every 100 steps, or collect the values on the device.

**Exercise 38.7.** Using 16 special-function operations per SM per clock, compute the exponential throughput of an A100 (108 SMs, 1.41 GHz) and the ratio of exponential time to matrix-multiplication time in attention with $d=128$ at the 312 TFLOP/s tensor peak.

*Solution.* $16\cdot108\cdot1.41\cdot10^9=2.44\cdot10^{12}$ per second. The ratio is $312/(4\cdot128\cdot2.44)=0.25$, half of the 0.5 of the H100. On Ampere the exponentials were not yet a problem.

**Exercise 38.8.** Show that the Loomis–Whitney inequality is an equality for a box with the sides $a$, $b$ and $c$, and explain what this says about the optimal shape of a segment of a matrix-multiplication schedule.

*Solution.* The box has $abc$ points and shadows with $ab$, $bc$ and $ac$ points. Their product is $(abc)^2$, the square of the volume. If each shadow may have at most $2M$ points, the largest box is a cube with the side $\sqrt{2M}$. So a program that uses its fast memory well works for a while on a cube of $(i,j,k)$. A square tile that advances through a stretch of $K$ of about its own size does this.

**Exercise 38.9.** A warp reads 4-byte elements at stride 3 from a base address offset by 8 bytes from a 32-byte boundary. How many sectors does it touch, and what is the efficiency?

*Solution.* The first byte is 8 and the last one $8+12\cdot31+3=383$. This is in sector 11. The addresses are 12 bytes apart, so no sector in between is skipped: 12 sectors, 384 bytes, efficiency 33.3 percent. Without the offset the last byte is 375, also in sector 11, so nothing changes.

**Exercise 38.10.** A $16\times16$ tile of floats is stored with rows of 16 words. Which conflicts do row and column reads by 16 lanes have, and does the swizzle $c\oplus r$ remove them?

*Solution.* Row $r$, column $c$ is the word $16r+c$. Its bank depends only on whether $r$ is even or odd: $c$ or $c+16$. A column read of 16 rows uses only these two banks, 8 times each: an 8-way conflict. With the swizzle the place in the row is $c\oplus r$, and for a fixed $c$ this is different in all 16 rows. So all 16 banks are different. Row reads were free of conflicts and stay so, because the swizzle only permutes a row.

**Exercise 38.11.** A $256\times256\times16384$ BF16 GEMM runs on 132 SMs with $128\times128$ tiles. Compare the utilisation of the data-parallel decomposition with split-K into 32 slices, and estimate the extra traffic of the split.

*Solution.* There are 4 tiles, so 4 of 132 SMs work, 3 percent. With 32 slices there are 128 pieces of work, 97 percent. Each piece writes $128\cdot128$ sums of 4 bytes, 64 KB. Together these are 8 MB written and 8 MB read again. The two inputs have $2\cdot256\cdot16384\cdot2$ bytes, 16 MB. The traffic about doubles, but the problem was limited by the idle SMs and not by the memory.

**Exercise 38.12.** A kernel is started with blocks of 128 threads for 10,000 elements, one thread for each. How many blocks are needed, and how many threads have nothing to do?

*Solution.* $10000/128=78.1$, so 79 blocks with 10,112 threads. 112 have nothing to do.

**Exercise 38.13.** In a block of $32\times8$ threads, which warp and lane has the thread with `threadIdx.x = 5` and `threadIdx.y = 3`? And in a block of $16\times16$?

*Solution.* First block: number $3\cdot32+5=101$, warp 3, lane 5. Each warp is one row of the block. Second block: number $3\cdot16+5=53$, warp 1, lane 21. Here a warp covers two rows.

**Exercise 38.14.** A chip has 65,536 registers and room for 64 warps per SM. How many registers may a thread have if all 64 warps are to live there?

*Solution.* 64 warps are 2,048 threads. $65536/2048=32$.

**Exercise 38.15.** A memory delivers 1.5 TB/s with a latency of 400 ns. Requests have 128 bytes. How many must be open at the same time?

*Solution.* $1.5\cdot10^{12}\cdot400\cdot10^{-9}=600{,}000$ bytes, so about 4,690 requests.

**Exercise 38.16.** A branch A has 20 instructions and a branch B has 60. In every warp, one lane out of 32 takes B. How much time is lost compared with a version in which the lanes are sorted?

*Solution.* Unsorted, each warp needs $20+60=80$ issues. Sorted, $31/32$ of the warps need 20 and $1/32$ need 60, on average 21.25. The unsorted version takes 3.8 times as long. Whether the sorting costs less than this gain must be checked.

**Exercise 38.17.** A kernel does 12 operations for each FP32 number that it reads and writes one FP32 number for every two that it reads. What is its intensity? How fast can it be on an RTX 3090?

*Solution.* For two numbers read: 24 operations, 8 bytes in and 4 out. The intensity is 2. The limit is $2\cdot0.936=1.9$ TFLOP/s, 5 percent of the peak.

**Exercise 38.18.** Give the exclusive scan of 2, 0, 3, 1 and follow the two trees.

*Solution.* Upward: 2, 2, 3, 4, then 2, 2, 3, 6. Set the last place to 0: 2, 2, 3, 0. Downward with distance 2: the left child (place 1) gets 0, and the right one gets $0+2=2$: 2, 0, 3, 2. With distance 1: places 0 and 1 become 0 and $0+2=2$, places 2 and 3 become 2 and $2+3=5$. Result: 0, 2, 2, 5.

**Exercise 38.19.** The numbers 4, −1, 6, 0, 2 are to be compacted to the positive ones. Write down flags, inclusive scan and target places.

*Solution.* Flags 1, 0, 1, 0, 1. Scan 1, 1, 2, 2, 3. The places are 0 for the 4, 1 for the 6 and 2 for the 2. Three elements are kept.

**Exercise 38.20.** Points are stored as structures of 8 FP32 numbers. A kernel needs three of them. Compare the bytes moved per point in this layout and in a structure of arrays.

*Solution.* A structure has 32 bytes, one sector. A warp needs 32 sectors, whichever of its numbers are read; so 32 bytes per point, if the three loads find the sector in the cache after the first. In the other layout 12 bytes per point are moved. Ratio 2.7.

**Exercise 38.21.** A loop of 1,000 small kernels takes 5 ms. Each kernel alone needs 2 microseconds on the GPU. What is wrong, and what can a graph achieve at best?

*Solution.* The kernels need only 2 ms. For 3 ms the GPU waits for the host, 3 microseconds per kernel. If a graph removes this, 2 ms remain, a factor of 2.5. If the kernels are merged into fewer ones, even a part of the 2 ms can disappear.

**Exercise 38.22.** Explain why a histogram with 256 bins in FP32 weights is not reproducible with atomics, and name two remedies.

*Solution.* Additions are rounded, so their order influences the last digits, and the order in which the threads arrive varies. First remedy: turn the weights into integers of 64 bits with a common scale and add those; integer sums do not depend on the order. Second: sort the elements by bin with a stable sort and add each bin with a fixed tree.

**Exercise 38.23.** For which strides (in FP32 numbers, base divisible by 32 bytes) has a warp an efficiency of exactly 50 percent?

*Solution.* It needs 8 sectors for its 128 bytes. $\lceil(124s+4)/32\rceil=8$ holds for $s=2$ (252 bytes). For $s=1$ there are 4 and for $s=3$ there are 12. So only for $s=2$.

**Exercise 38.24.** A pipeline has 2 buffers. Computing a tile takes 300 ticks and a copy 900. How long does one tile take on average after the start? And with 4 buffers?

*Solution.* With $s$ buffers, $s$ tiles can be finished in the time of one round, which consists of one computation and the wait for the copy that was ordered at its end: $300+900=1{,}200$ ticks for the reuse of one buffer. With 2 buffers this is $1200/2=600$ ticks per tile. With 4 buffers $1200/4=300$, which is the computation itself. The formula gives $1+900/300=4$.

**Exercise 38.25.** Why can a "global barrier" with a counter work in a test with 100 blocks and hang with 10,000?

*Solution.* If all 100 blocks fit on the chip at the same time, all arrive. With 10,000 only some fit. They wait for blocks that get no place until one of the waiting blocks ends. The test was too small to show the error.

**Exercise 38.26.** A GPU has 148 SMs. A matrix product has a $3072\times2560$ output and tiles of $128\times256$. Compute the share of the SMs that is used. Would $256\times128$ be better? And $128\times128$?

*Solution.* $24\cdot10=240$ tiles in 2 waves: $240/296=0.81$. With $256\times128$: $12\cdot20=240$, the same. With $128\times128$: $24\cdot20=480$ tiles in 4 waves, $480/592=0.81$. All are equal here. A tile of $256\times256$ gives 120 tiles in one wave, also 0.81. Only another division, such as Stream-K, helps.

**Exercise 38.27.** A shared-memory tile has 64 rows of 32 words. Lanes read the words of column 0 in the rows 0, 2, 4, …, 62. Does the swizzle with $c\oplus(r\bmod32)$ avoid conflicts?

*Solution.* No. The rows 0 and 32 have the same remainder, as have 2 and 34 and so on. The 32 lanes hit only 16 banks, each twice, a 2-way conflict. The swizzle protects any 32 consecutive rows and not every pattern. With $r\bmod32$ replaced by $(r/2)\bmod32$ this pattern would be free of conflicts, but consecutive rows would not be.

**Exercise 38.28.** Show with the Loomis–Whitney inequality: if the fast memory is large enough for all three matrices, the lower bound becomes empty. What is then the true minimum of the traffic?

*Solution.* With $M\ge3n^2$, the bound $n^3/(2\sqrt2\sqrt M)-M$ is at most $n^3/(2\sqrt6\thinspace n)-3n^2=0.2n^2-3n^2$, which is negative. A negative lower bound says nothing. The true minimum is to read the inputs once and to write the output once, $3n^2$. So a complete statement is the larger of both bounds.

**Exercise 38.29.** A kernel has an occupancy of 100 percent, the memory delivers 90 percent of its peak, and half of the moved bytes are useful. A colleague suggests 16-byte loads. Will they help?

*Solution.* Not by hiding more latency, for the memory is already full. If the wide loads also make the kernel use the other half of the bytes, for example because the four numbers of a structure belong together, the time falls to half. The point is the usefulness of the bytes and not their number in flight.

**Exercise 38.30.** Port a warp reduction with five shuffles to a chip with 64 lanes. What must change?

*Solution.* The distances begin at 32, so there are six steps. The mask has 64 bits. Every place with the number 32 or 31, such as `threadIdx.x / 32` and `& 31`, must use the real width. The block size must be a multiple of 64. A tail of 32 threads would now leave half a warp empty.

**Exercise 38.31.** On an H100 a kernel converts BF16 values to FP32, computes 30 multiply-adds on the FP32 units and writes a BF16 value. Is it memory-bound? (128 multiply-adds per tick and SM, 132 SMs, 1.83 GHz, 3.35 TB/s.)

*Solution.* The FP32 peak is $2\cdot128\cdot132\cdot1.83\cdot10^9=61.8$ TFLOP/s. The ridge for these units is at $61.8/3.35=18.5$ operations per byte. The kernel has 60 operations for 4 bytes, 15. It is slightly on the side of the memory. With 40 multiply-adds the arithmetic would be the limit. The lesson: use the peak of the unit that does the work, and not that of the tensor cores.

**Exercise 38.32.** Design an experiment that decides whether a slow kernel suffers from latency (too few open requests) or from bandwidth.

*Solution.* Change only one factor of the bytes in flight, for example the number of blocks per SM or the width of the loads, and keep the work the same. If the time falls in proportion, latency was the limit. If it does not change, look at the measured traffic: near the peak it was bandwidth, far below the peak it is something else. A second test lowers only the memory clock. A kernel limited by bandwidth slows down in proportion. Repeat each point and show the spread. The experiment does not tell *why* the requests are few; for that look at the reasons for waiting in the profile.

## Fundamentals and follow-up

### Indexing GPU work

**Fundamentals.** Blocks of 32 threads index a one-dimensional array of length 70. How many whole blocks are needed to visit every position?

**Follow-up.** Use zero-based block index $b$ and thread index $t$ within a block. Derive a safe write rule and prove each array element is assigned once.

### Worked solutions

**Fundamentals.** Two blocks supply 64 threads, which is fewer than 70. So three blocks are needed. Of the 32 threads of the third block, six have an element, and 26 have nothing to do.

**Follow-up.** The thread computes $i=32b+t$ and writes only if $i< 70$. Every index has exactly one representation of this form: $b$ is the whole part of $i/32$ and $t$ the remainder. So each element between 0 and 69 has a thread, because $b\le69/32$ gives a block number of at most 2. And no element has two threads, because quotient and remainder are unique. Since each element has exactly one writer, there is no race.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Revised in December 2026.* The NVIDIA pages below were opened on 26 December 2026, and the statements of this chapter were compared with them. For the arXiv papers the abstracts were read and compared; the full papers were not read, except where this chapter says that a number was taken from the older edition. None of their experiments was repeated. The works of 2026 are preprints without review.

**Documentation.** The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html), version 13.5 of 31 October 2026, is the main source: the chapters on [writing kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html), [advanced kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html), [asynchronous copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html), [CUDA graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), [the memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) and [compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) with all limits per chip. The [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) contains the throughput of each instruction. The [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) describes `cp.async`, `wgmma` and `tcgen05` exactly. The tuning guides for [Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) are short and readable. Tools: [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) and [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

**Hardware.** White papers of the [GA102 in the RTX 3090](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf) and the [A100](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf); NVIDIA's articles on [Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) and [Rubin](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/); the [HGX page](https://www.nvidia.com/en-us/data-center/hgx/) for the B200 and Rubin; [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html). AMD's [table of its GPUs](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html) and [hardware description for HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html); Google's [TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) and [Pallas](https://docs.jax.dev/en/latest/pallas/design/design.html). What vendors say about their newest chips has not been checked by us.

**Performance models and lower bounds.** Kwasniewski et al., ["Red-blue pebbling revisited"](https://arxiv.org/abs/1908.09606) (2019); Smith, Lowery, Langou and van de Geijn, ["A tight I/O lower bound for matrix multiplication"](https://arxiv.org/abs/1702.02017) (2017); Osama et al., ["Stream-K"](https://arxiv.org/abs/2301.03598) (2023).

**Hopper and Blackwell.** Shah et al., ["FlashAttention-3"](https://arxiv.org/abs/2407.08608) (2024); Zadouri et al., ["FlashAttention-4"](https://arxiv.org/abs/2603.05451) (2026); Luo et al., ["Benchmarking and dissecting the Nvidia Hopper GPU architecture"](https://arxiv.org/abs/2402.13499) (2024); Jarmusch, Graddon and Chandrasekaran, ["Dissecting the NVIDIA Blackwell architecture with microbenchmarks"](https://arxiv.org/abs/2507.10789) (2025); Jarmusch and Chandrasekaran, ["Microbenchmarking NVIDIA's Blackwell architecture"](https://arxiv.org/abs/2512.02189) (2025); Bose et al., ["When and why to use TMA"](https://arxiv.org/abs/2610.34907) (2026); Li, Zhou and Li, ["Dissecting NVIDIA Blackwell: Tensor Memory and the limits of isolated kernel benchmarks"](https://arxiv.org/abs/2612.19167) (2026); Biglari and Zhao, ["Characterizing GPU inter-SM synchronization in fused LLM inference"](https://arxiv.org/abs/2612.37482) (2026); Liu et al., ["Joule is FLOP"](https://arxiv.org/abs/2611.32440) (2026); Graddon, Jarmusch and Chandrasekaran, ["Understanding NVIDIA Grace-Blackwell unified memory through placement-controlled microbenchmarks"](https://arxiv.org/abs/2610.20354) (2026); Dale, ["Characterizing warp divergence from Pascal to Blackwell"](https://arxiv.org/abs/2607.23402) (2026).

**Writing kernels.** Spector et al., ["ThunderKittens"](https://arxiv.org/abs/2410.20399) (2024); An and Zhou, ["A simplified layout algebra for GPU kernels"](https://arxiv.org/abs/2610.13679) (2026); Yang et al., ["Taming bitwise behavior in GPU kernels with tensor core"](https://arxiv.org/abs/2609.11356) (2026), on sums whose bits do not depend on the tile size; Ouyang et al., ["KernelBench"](https://arxiv.org/abs/2502.10517) (2025); Zhang et al., ["KernelBench-Verified"](https://arxiv.org/abs/2607.16241) (2026); Saba, Si and Long, ["The price of control"](https://arxiv.org/abs/2612.39995) (2026), on the question in which language a model writes the best kernels.

**Books and classical texts,** cited from the older edition or from general knowledge and not opened again: Kirk, Hwu and El Hajj, *Programming Massively Parallel Processors* (4th ed., 2022), the standard textbook; Harris, "Optimizing parallel reduction in CUDA" (2007) and "An efficient matrix transpose in CUDA C/C++"; Hillis and Steele, "Data parallel algorithms" (1986); Blelloch, "Prefix sums and their applications" (1990); Merrill and Garland (2016) on the scan with decoupled look-back; Williams, Waterman and Patterson, "Roofline" (2009); Volkov, "Better performance at lower occupancy" (2010); Hong and Kung, "I/O complexity: the red-blue pebble game" (1981); Irony, Toledo and Tiskin, "Communication lower bounds for distributed-memory matrix multiplication" (2004); Loomis and Whitney, "An inequality related to the isoperimetric inequality" (1949); Little, "A proof for the queuing formula L = λW" (1961). The MIT 6.7960 lecture "Hacker's guide to deep learning" ([B03](source:B03)) covers practical performance reasoning, and *Dive into Deep Learning* ([B02](source:B02)) has a chapter on computational performance.

**Measurements.** The December run used one RTX 3090 (compute capability 8.6), driver 580.178.04 and nvcc 11.8.89 with g++ 11. During the test the SMs ran at 1.93 GHz, and `nvidia-smi` reported a memory clock of 9,501 MHz. The clocks were not fixed, and a desktop ran on the same card. Everything that needs a newer chip, such as the TMA, `wgmma` and tensor memory, is described from documents and was not tried.

**Reported questions.** The PracHub pages [on GEMM with tiling and coalescing](https://prachub.com/interview-questions/optimize-cuda-gemm-with-tiling-and-coalescing), [on the TMA](https://prachub.com/interview-questions/explain-the-tensor-memory-accelerator-tma-on-hopper-gpus-and-when-it-helps) and [on counting strings](https://prachub.com/interview-questions/count-distinct-strings-with-a-hand-built-hash-table-then-parallelize-it-for-gpus) could not be opened; only a search extract was read. The two others come from an article on [techinterview.org](https://www.techinterview.org/post/3233476826/cuda-questions-ai-infra-teams-actually-ask/). None of them was verified as a question of a real interview.
