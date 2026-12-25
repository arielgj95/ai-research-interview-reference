# Accelerator, kernel, and network performance for system designers

Nora's team trains a language model. On one accelerator, a training step takes 800 milliseconds. The data sheet says that the chip can do 989 trillion operations per second, and the step needs only 192 trillion. So it should take 194 milliseconds. Where are the other 606? Later the team repairs the program and moves to eight accelerators, and all is well. Then it moves to 1,024. Suddenly each step takes 40 percent longer, although every accelerator has the same amount of work as before. A new chip with twice the arithmetic speed is offered. Will it help?

This chapter answers such questions with a pencil. We need only a few ideas. A chip does not only calculate, it also fetches numbers, and often it waits for them. Many small tasks cost more than one large task. Machines that work together must send data and wait for the slowest. For each of these we find a simple formula, try it with small numbers, and compare it with a measurement. In the end we know which part of the work decides the time. Only this part is worth improving.

No knowledge about hardware is needed. Chapter 38 goes deeper into programming a GPU, Chapter 75 builds a complete training pipeline, and Chapter 89 uses the same ideas for serving a model.

**The running example.** The model has 2 billion parameters. Each accelerator processes 16,000 tokens (pieces of words) per step. Training needs about 6 operations per parameter and token: 2 in the forward pass, one multiplication and one addition, and 4 in the backward pass (Chapter 90 derives this). So a step costs $6\cdot2\cdot10^9\cdot16{,}000=1.92\cdot10^{14}$ operations on each accelerator. The accelerator is of the type NVIDIA H100, whose numbers we take from the [data sheet](https://www.nvidia.com/en-us/data-center/h100/). The measured times of the team are invented, but we shall choose them so that they fit together. This is the whole story in one table:

| Situation | Step | Tokens per second | Per accelerator |
|---|---|---|---|
| One accelerator, first version | 800 ms | 20,000 | 20,000 |
| One accelerator, repaired | 480 ms | 33,300 | 33,300 |
| Eight accelerators in one server | 494 ms | 259,000 | 32,400 |
| 1,024 accelerators, first version | 681 ms | 24.1 million | 23,500 |
| 1,024 accelerators, repaired | 511 ms | 32.1 million | 31,300 |

At the end of the chapter, you can calculate each row yourself.

## What a chip does with its time

### Operations, bytes and seconds

A computer stores numbers in **bytes**. One byte has eight **bits**, which are zeros or ones. A number in the format FP32 (floating point with 32 bits) needs 4 bytes. BF16 and FP16 need 2 bytes, and FP8 needs one. Memory sizes and speeds are given in large units: 1 GB is $10^9$ bytes and 1 TB is $10^{12}$ bytes. Operating systems often count in GiB, which is $2^{30}$ or about $1.074\cdot10^9$ bytes. This difference of 7 percent is a common reason why two correct calculations do not agree.

One addition or multiplication of such numbers is a **floating-point operation**, short FLOP. The speed of a chip is given in operations per second, written FLOP/s. A TFLOP/s is $10^{12}$ of them. (Be careful: “FLOPs” with a small s means a number of operations, and FLOP/s means a speed.)

Moving data has two properties. The **latency** is the time until the first byte arrives. The **bandwidth** is the number of bytes that arrive per second after that. Think of a long water pipe. The latency is the time that the water needs to run through the pipe, and the bandwidth is the thickness of the pipe. A thicker pipe does not make the first drop come earlier. If $\alpha$ is the latency and $\beta$ the bandwidth, $S$ bytes need the time

```math
T=\alpha+\frac S\beta .
```

With $\alpha=5$ microseconds and $\beta=50$ GB/s, a message of 1,000 bytes needs $5+0.02=5.02$ microseconds. Almost everything is latency. A message of 1 GB needs 20 milliseconds, and the latency does not matter. We will use this formula for memory, for cables and for whole networks.

There is one more trap. Networks are sold in *bits* per second. A connection with 400 gigabits per second, written 400 Gb/s, moves $400/8=50$ gigabytes per second, written 50 GB/s.

### Inside an accelerator

An **accelerator** is a chip that does the same simple calculation on very many numbers at the same time. A GPU (graphics processing unit) is the best-known kind, and Google's TPU is another. The normal processor of the computer, the **CPU**, runs the program and tells the accelerator what to do. We call the CPU with its memory the **host**.

All parts of a chip work to the beat of a **clock**. With 1.83 GHz, it ticks 1.83 billion times per second. In each tick, every small calculating unit can finish some operations. The H100 has 132 larger groups of such units, called **streaming multiprocessors** or SMs. Imagine 132 workshops in one factory. Each workshop has units that multiply small blocks of a matrix, the **tensor cores**. With BF16 numbers they finish together 4,096 operations per tick in each SM. So the **peak**, the largest possible speed, is

```math
132\cdot4{,}096\cdot1.83\cdot10^9\approx989\cdot10^{12}\ \text{operations per second}.
```

The data sheet shows 1,979 TFLOP/s for BF16, with a small star. The star says “with sparsity”. This number holds only if half of the entries are zeros in a special pattern. For normal, **dense** matrices, the speed is half of it, 989. Always look for such a star.

A program that runs on the accelerator is called a **kernel**. One matrix multiplication is a kernel, and so is one addition of two long vectors. The kernel is divided into many **threads**, each of which handles a few numbers. A GPU does not steer each thread alone. It takes 32 threads together as one **warp**, which executes the same instruction at the same time, like a rowing boat with 32 rowers. Several warps form a **thread block** (also thread group), which works in one SM and can share a small fast memory there. When one warp has to wait for data, the SM continues with another one. This is how the chip stays busy although each single access to memory is slow. Chapter 38 explains this in detail. For this chapter, one picture is enough: many workshops, a small shelf in each, and one large warehouse outside.

### Shelves and warehouses

The calculating units can only use numbers that lie directly beside them, in **registers**. All other numbers must be brought there. There are several kinds of memory, and the larger ones are slower:

| Place | Size on the H100 | Speed | Time to move 1 GB |
|---|---|---|---|
| Registers | 33.8 MB in total | with every tick | – |
| Shared memory in the SMs | up to 228 KB each, 30 MB in total | about 31 TB/s | 0.03 ms |
| L2 cache, common to all SMs | 50 MB | between the two | – |
| HBM, the large memory of the device | 80 GB | 3.35 TB/s | 0.3 ms |
| Another accelerator in the same server (NVLink) | its HBM | 450 GB/s in each direction | 2.2 ms |
| Memory of the host (PCIe) | 2 TB in a server | 64 GB/s in each direction | 16 ms |
| Another server (network) | – | 50 GB/s in each direction | 20 ms |

The sizes and speeds come from the data sheet, from NVIDIA's [description of the architecture](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) and from the [manual of a server with eight H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html). The 31 TB/s are calculated: each SM can read 128 bytes per tick from its shared memory (Chapter 38), and $132\cdot128\cdot1.83\cdot10^9=30.9\cdot10^{12}$. A **cache** is a small memory that keeps copies of recently used data by itself. If the data are needed again soon, the long way is saved. **HBM** means high-bandwidth memory. It consists of stacks of memory chips beside the processor, connected with thousands of wires. A normal data sheet for NVLink says 900 GB/s, because it adds both directions. We always count one direction, and we return to this trap later.

Look at the jump between the lines. From the shared memory to HBM, the speed falls by a factor of 9. From HBM to the neighbour it falls by 7, and from there to another server by 9. Good performance is mostly the art of not going down this table too often.

### A first surprise

How many numbers must the SMs do something with, for each number that comes from HBM? In one second, HBM delivers $3.35\cdot10^{12}$ bytes, and the units could do $989\cdot10^{12}$ operations. The ratio is

```math
\frac{989\cdot10^{12}}{3.35\cdot10^{12}}\approx295\ \text{operations per byte}.
```

A BF16 number has two bytes. So with every number that is fetched, about 590 operations should be done. If a kernel does fewer, the arithmetic units wait. Many kernels do only one or two. This single ratio explains a large part of the lost 606 milliseconds.

### Many requests at the same time

One access to HBM takes several hundred nanoseconds. How can 3.35 TB/s then be possible? Because very many accesses are on the way at the same time. Suppose that an access takes $L=600$ ns (an assumption of the usual order). In this time, a full pipe delivers

```math
\beta L=3.35\cdot10^{12}\cdot600\cdot10^{-9}\approx2.0\cdot10^6\ \text{bytes}.
```

So about 2 MB must be requested and not yet delivered at each moment. This is **Little's law**: the number of things on the way equals the rate times the time that each needs. If a kernel has only 0.5 MB on the way, it gets at most a quarter of the bandwidth, although nothing is wrong with the memory. Accelerators therefore need work that can be divided into very many independent parts. A long chain of steps, in which each needs the result of the one before, cannot fill the pipe. The same law tells how many messages a fast network must have on the way.

### Practice

**Question (units).** A data sheet promises a network with 800 Gb/s and a link with “1.8 TB/s bidirectional”. How long does it take to send 10 GB in one direction over each?

*Answer.* The network moves 100 GB/s, so 100 ms. The link moves 0.9 TB/s in one direction, so 11 ms.

**Question (latency).** A program fetches 10,000 values from another machine, one after the other. Each has 8 bytes, the latency is 5 microseconds and the bandwidth 50 GB/s. How long does it take? How long if all values travel in one message?

*Answer.* One after the other: about $10{,}000\cdot5$ microseconds, which is 50 ms. In one message: 5 microseconds plus $80{,}000/(50\cdot10^9)=1.6$ microseconds, so 6.6 microseconds. The better way is 7,600 times faster, and no hardware was changed.

## The roofline model

### One formula with two limits

A kernel does two things. It performs $W$ floating-point operations, and it moves $Q$ bytes between the large memory and the chip. The chip can do at most $\Pi$ operations per second, and the memory delivers at most $\beta$ bytes per second. So the operations need at least the time $W/\Pi$, and the transport at least $Q/\beta$.

Both can happen at the same time. While one block is calculated, the next one is already on its way. In the best case they overlap completely, and then the longer of the two decides:

```math
T\ge\max\left(\frac W\Pi,\ \frac Q\beta\right).
```

What speed does this allow? The speed is $P=W/T$. Dividing $W$ by the first time gives $\Pi$. Dividing it by the second gives $W\beta/Q$. The longer time gives the smaller speed. We write $I=W/Q$ for the operations per byte and get

```math
P\le\min\big(\Pi,\ I\thinspace\beta\big).
```

This is the **roofline model** of Williams, Waterman and Patterson (2009). $I$ is called the **arithmetic intensity**. If we draw the possible speed over $I$, we first see a rising line, where the memory is the limit, and then a flat line, where the arithmetic is the limit. The picture looks like a roof. The two lines meet at the **ridge point**

```math
I^\star=\frac\Pi\beta .
```

A kernel with $I< I^\star$ is **memory-bound**: it waits for bytes. A kernel with $I>I^\star$ is **compute-bound**: it has enough bytes and waits for arithmetic. For the H100 with dense BF16, $I^\star\approx295$. This is the ratio from the last section.

Check the units, because most mistakes happen there. Operations per byte times bytes per second gives operations per second. And the formula is a limit, not a prediction. A real kernel may be far below the roof, for example because it starts slowly or uses only some of the workshops. It cannot be above. If a measurement lies above the roof, the count of operations or bytes is wrong. Often the data were still in a cache and did not come from the large memory at all.

### Practice matching the roofline units

One kernel performs 80 billion operations and moves 40 GB between the accelerator and its main memory. The memory can sustain 1.5 TB/s, and the arithmetic 120 TFLOP/s in the chosen format. How fast can the kernel be?

The intensity is $80/40=2$ operations per byte. The memory allows $2\cdot1.5=3$ TFLOP/s. This is much less than 120, so the memory is the limit. The same with times: the arithmetic alone needs $80/120{,}000$ s $\approx0.67$ ms, and the transport alone $40/1{,}500$ s $\approx26.7$ ms. Even with perfect overlap, the kernel needs 26.7 ms, and without any overlap 27.3 ms. Here the overlap hardly matters, because one part is so much longer.

Now suppose that this kernel really consists of several small ones, which write intermediate results to memory and read them again. If they are joined into one kernel, 20 GB of this traffic disappear, while the operations stay the same. The limit falls to $20/1{,}500$ s $\approx13.3$ ms. Whether the measured time also halves must be tested. Perhaps some of the intermediate results had never left the cache. Then the saved bytes were not real bytes of the large memory.

### Matrix multiplication

An entry of the product of an $m\times k$ matrix and a $k\times n$ matrix is a sum of $k$ products. This needs $k$ multiplications and about $k$ additions, so $2k$ operations. There are $mn$ entries. The total is $W=2mkn$.

How many bytes must move at least? Both input matrices must be read once, and the result must be written once. With $b$ bytes per number, this is $Q=b\thinspace(mk+kn+mn)$. For square matrices of size $N$ with BF16, $b=2$, and

```math
I=\frac{2N^3}{2\cdot3N^2}=\frac N3 .
```

Try $N=4$: 128 operations and $2\cdot48=96$ bytes, so $4/3$. With $N=300$ we have 100 operations per byte, and with $N=3{,}000$ we have 1,000. The operations grow with the third power of the size and the bytes only with the second. This is why large matrices are the ideal work for an accelerator: each number that has been fetched is used $N$ times. On the H100 the ridge is reached at $N/3=295$, so at about 900.

This assumes that each number is fetched only once. With matrices that are larger than the fast memory, this is not automatic. The section on the memory hierarchy shows how to come close.

### One vector at a time

What if only one row is multiplied, $m=1$? This happens when a language model writes an answer. For each new token, a vector with $k$ numbers passes through a weight matrix. The operations are $2kn$. The bytes are about $2kn$ for the matrix, plus very little for the two vectors. So $I\approx1$. This is 295 times below the ridge. The chip could do 989 TFLOP/s and does at most 3.35.

If 64 answers are written at the same time, the matrix is read once and used 64 times. The intensity grows to almost 64, and so does the total speed, while the step takes hardly longer. This explains the great value of **batching** in Chapter 89. But 64 is still below 295. So even then, more bandwidth helps and more arithmetic does not.

### Operations on single elements

An activation function, the addition of a residual connection, or a normalization handles each number for itself. It reads a number, does a few operations and writes a number. For a layer normalization, let us count 8 operations per number. With BF16, 4 bytes are moved, so $I=2$. Such a kernel is always memory-bound, on every accelerator, and its time is simply the size of its tensors divided by the bandwidth. A chip with twice the arithmetic does nothing for it.

These kernels do only a tiny share of the operations, and yet they may need a large share of the time. Suppose that 99 percent of all operations are matrix products at 600 TFLOP/s, and 1 percent are such small operations at 6.7 TFLOP/s ($2\cdot3.35$). For 600 units of work the first part takes $594/600=0.99$, and the second $6/6.7=0.90$. Almost half of the time goes into one percent of the operations.

An **embedding lookup** takes some rows out of a large table, for example the vectors of the 16,000 tokens. There is almost no arithmetic, and the rows lie at random places. So this is pure memory traffic, and for tiny rows even the latency counts.

### Attention

In attention, each of $s$ tokens is compared with each other one (Chapter 16). For one head with vectors of length $d$, the $s\times s$ table of scores costs $2s^2d$ operations. Then each token collects a weighted sum of $s$ vectors, again $2s^2d$. Together this is $4s^2d$.

A simple program writes the table of scores into the large memory and reads it back. For $s=8{,}192$ and $d=128$, the table has 67 million entries, but the inputs and outputs together have only $4sd=4.2$ million. The bytes of the table dominate. The intensity is about 125, and the kernel is memory-bound. **FlashAttention** (Dao et al., 2022) calculates the table in small tiles, uses each tile immediately and forgets it. The table never leaves the chip. Now only the inputs and outputs travel, and the intensity rises to 4,096. The result is the same up to rounding. Chapter 39 derives the method.

### The operations of a model in one table

The program calculates the limit for each of these kernels. In the output, compare the intensity with the ridge.

```python
import numpy as np, time

# 1. Roofline for an H100-class accelerator (dense BF16 peak, HBM bandwidth).
peak, bw = 989e12, 3.35e12
ridge = peak / bw
def roofline(name, flops, bytes_):
    I = flops / bytes_
    attain = min(peak, I * bw)
    print(f"{name:42s} intensity {I:8.1f} FLOP/B -> {attain / 1e12:6.1f} TFLOP/s "
          f"({'compute' if I >= ridge else 'memory'}-bound)")
print(f"ridge point {ridge:.0f} FLOP/byte")
b = 2
for N in [128, 512, 1024, 8192]:
    roofline(f"GEMM {N}x{N}x{N}", 2 * N ** 3, b * 3 * N * N)
roofline("decode GEMV 1 x 8192 x 8192 (batch 1)", 2 * 8192 * 8192, b * (8192 * 8192 + 2 * 8192))
roofline("decode GEMM 64 x 8192 x 8192 (batch 64)", 2 * 64 * 8192 * 8192, b * (8192 * 8192 + 2 * 64 * 8192))
roofline("LayerNorm on 4096 x 8192 activations", 8 * 4096 * 8192, b * 2 * 4096 * 8192)
s, d = 8192, 128
roofline("naive attention scores, seq 8192, one head", 4 * s * s * d, b * (3 * s * d + 2 * s * s))
roofline("fused attention (no score matrix in HBM)", 4 * s * s * d, b * 4 * s * d)
```

| Kernel | Operations per byte | Highest speed | Limit |
|---|---|---|---|
| Matrix product, size 128 | 42.7 | 143 TFLOP/s | memory |
| Matrix product, size 512 | 170.7 | 572 | memory |
| Matrix product, size 1,024 | 341 | 989 | arithmetic |
| One vector times a matrix | 1.0 | 3.3 | memory |
| 64 vectors times a matrix | 63 | 211 | memory |
| Layer normalization | 2.0 | 6.7 | memory |
| Attention with stored scores | 125 | 419 | memory |
| Fused attention | 4,096 | 989 | arithmetic |

### What changes with another chip or another number format

The ridge point is a property of the chip, not of the kernel. If the next chip has twice the arithmetic and the same memory, the flat part of the roof rises and the ridge moves to the right. All kernels to the left of the old ridge gain nothing. This answers the question about the offered chip: it depends on which share of the step is compute-bound.

Now keep the chip and change the format from BF16 to FP8. The H100 does twice as many FP8 operations per second, and each number has half the bytes. So both times, $W/\Pi$ and $Q/\beta$, become half. In the ideal case, everything is twice as fast, whichever limit was active. In practice, less remains. Some operations stay in a higher precision, the sums are collected in FP32, scale factors must be calculated, and the parts of the step that were neither arithmetic nor transport do not change. And the quality of the model has to be checked (Chapters 40 and 45).

The model can also have more than one memory. The bytes between HBM and the chip are different from the bytes between the shared memory and the registers. For each boundary there is a bandwidth and an intensity, and the lowest roof counts. Always say which boundary you mean. The bytes that a program *asks for* may be many times those that pass through HBM, because caches answer a part of the requests.

**Practice.** (a) What is the intensity of a product of a $16{,}000\times4{,}096$ matrix with a $4{,}096\times4{,}096$ matrix in BF16? (b) A kernel reads two BF16 tensors, adds them and writes the result. What is its speed limit on the H100? (c) A kernel is measured at 40 TFLOP/s, and its intensity is 10. What do you conclude?

**Solutions.** (a) Operations: $2\cdot16{,}000\cdot4{,}096^2=5.37\cdot10^{11}$. Bytes: $2\thinspace(65.5+16.8+65.5)$ million, which is $295.7\cdot10^6$. The intensity is 1,816, far on the side of the arithmetic. (b) One operation for 6 bytes, so at most $3.35/6=0.56$ TFLOP/s. (c) The roof is $10\cdot3.35=33.5$ TFLOP/s. The measurement is above it, so something was counted wrongly. Probably a part of the data came from the cache, and the true number of bytes from HBM is smaller.

## The memory hierarchy

### Why the order of the work matters

Matrix multiplication has a simple recipe: for each entry of the result, multiply a row of $A$ with a column of $B$. A naive program follows it literally. Let us count how many numbers it fetches. We use a small model. There is a fast memory for $M$ numbers and a slow one for the rest, and only numbers in the fast memory can be used.

Take $4\times4$ matrices and a fast memory for only three numbers. For each of the 16 entries, 4 numbers of the row and 4 of the column are fetched. This is $16\cdot8=128$, plus 16 results that are written: 144 moves. Each matrix has only 16 numbers, but each number of $A$ is fetched four times.

Now cut each matrix into four blocks of $2\times2$. Then the product can be written with blocks as if they were numbers: the upper left block of the result is $A_{11}B_{11}+A_{12}B_{21}$. Let the fast memory hold three blocks, so 12 numbers. We keep the block of the result there, fetch $A_{11}$ and $B_{11}$, multiply them, throw them away, fetch $A_{12}$ and $B_{21}$, multiply and add. There are $2\cdot2\cdot2=8$ such block products, each fetching $4+4=8$ numbers: 64 instead of 128. With the 16 results we have 80 moves. The arithmetic is exactly the same. Only the order has changed.

### The general count

With matrices of size $n$ and blocks of size $b$, there are $n/b$ blocks in each direction, so $(n/b)^3$ block products. Each fetches two blocks with $b^2$ numbers:

```math
Q=\left(\frac nb\right)^3\cdot2b^2+n^2=\frac{2n^3}b+n^2 .
```

The first term becomes smaller when the block becomes larger. The limit is the fast memory, which must hold three blocks: $3b^2\le M$, so $b=\sqrt{M/3}$. Inserting it gives

```math
Q\approx\frac{2\sqrt3\thinspace n^3}{\sqrt M}+n^2 .
```

Four times as much fast memory halves the traffic. The constant can be improved from $2\sqrt3\approx3.5$ to 2 by fetching thin slices instead of whole blocks. Below this no order of the calculation can go, apart from smaller terms. This is a theorem, and Chapter 38 gives its proof. (Methods like that of Strassen, which need fewer multiplications, have other limits.)

The program contains a fast memory that counts each move and refuses to hold too much.

```python
import numpy as np

class FastMemory:
    """Fast memory for a few numbers. All numbers that enter or leave are counted."""
    def __init__(self, size):
        self.size, self.inside, self.moved = size, 0, 0
    def make_room(self, count):
        self.inside += count
        assert self.inside <= self.size, "the fast memory is full"
    def load(self, count):
        self.make_room(count)
        self.moved += count
    def drop(self, count, store=False):
        self.inside -= count
        self.moved += count if store else 0

def multiply_in_blocks(A, B, b, fast):
    n = len(A)
    C = np.zeros((n, n))
    for i in range(0, n, b):
        for j in range(0, n, b):
            # The sums of one output block stay in the fast memory.
            fast.make_room(b * b)
            block = np.zeros((b, b))
            for k in range(0, n, b):
                fast.load(2 * b * b)
                block += A[i:i+b, k:k+b] @ B[k:k+b, j:j+b]
                fast.drop(2 * b * b)
            C[i:i+b, j:j+b] = block
            fast.drop(b * b, store=True)
    return C

rng = np.random.default_rng(981)
n = 48
A, B = rng.integers(0, 9, (2, n, n))
print("block   needs   numbers moved   2n^3/b + n^2   operations per number")
for b in (1, 2, 4, 8, 16):
    fast = FastMemory(3 * b * b)
    assert np.array_equal(multiply_in_blocks(A, B, b, fast), A @ B)
    formula = 2 * n ** 3 // b + n ** 2
    assert fast.moved == formula
    print(f"{b:5d} {fast.size:7d} {fast.moved:15,d} {formula:14,d} "
          f"{2 * n ** 3 / fast.moved:12.1f}")
```

| Block | Fast memory needed | Numbers moved | Operations per moved number |
|---|---|---|---|
| 1 | 3 | 223,488 | 1.0 |
| 2 | 12 | 112,896 | 2.0 |
| 4 | 48 | 57,600 | 3.8 |
| 8 | 192 | 29,952 | 7.4 |
| 16 | 768 | 16,128 | 13.7 |

All five versions give the same product. The number of moves agrees exactly with the formula, and the last column shows what we win: the operations per number grow almost like $b$.

How large must a block be on the H100? With BF16 and large matrices, the block method does about $2n^3/(2n^3/b)=b$ operations per number, so $b/2$ per byte. The ridge asks for 295, so $b\approx590$. Three such blocks have $3\cdot590^2\cdot2$ bytes $\approx2.1$ MB. This does not fit into the 228 KB of one SM, but easily into the L2 cache. So real programs use blocks inside blocks, one size for each level: small tiles for the registers, larger ones for the shared memory, and an order of the work in which neighbouring SMs use the same pieces, so that the cache fetches them only once. Libraries such as cuBLAS do this for you. The general lesson remains: **bring data in, use them as often as possible, and only then let them go.** This is also the idea of FlashAttention.

### The same on a normal processor

The hierarchy can be felt on any computer. The next program reads arrays of different sizes, and then a large table in two directions. In memory, the numbers of one row lie side by side. The processor always fetches 64 neighbouring bytes at once, a **cache line**. If we go down a column of FP32 numbers, we use 4 of the 64 bytes and throw away the rest.

```python
import time
import numpy as np

# How fast can one CPU core read an array, depending on where the array lies?
print("array size    speed of reading (depends on the machine)")
for kilobytes in (128, 1_024, 16_384, 262_144):
    v = np.ones(kilobytes * 1024 // 8)
    repeats = max(3, int(4e8 // v.nbytes))
    v.sum()
    start = time.perf_counter()
    for _ in range(repeats):
        v.sum()
    seconds = (time.perf_counter() - start) / repeats
    print(f"{kilobytes:9,d} KB  {v.nbytes / seconds / 1e9:6.1f} GB/s")

# The same numbers, read in the order of the memory and across it.
m = np.ones((8192, 8192), dtype=np.float32)
for name, view in (("along the rows", m), ("down the columns", m.T)):
    start = time.perf_counter()
    total = sum(float(line.sum()) for line in view)
    print(f"{name:17s} {time.perf_counter() - start:6.3f} s")
    assert total == 8192 ** 2
```

On our machine, reading ran at 51 to 56 GB/s as long as the array fitted into a cache, and at 22 GB/s from the main memory. Reading the large table along the rows took 0.02 s, and down the columns 0.86 s, about 40 times as long for the same sum. Your numbers will be different. Therefore the program checks only the sum and not the time.

The next one measures matrix products of different sizes.

```python
# 2. Measured matrix-multiply throughput on this machine's CPU as a function of size.
rates = {}
for N in [32, 128, 512, 1024, 2048]:
    A = np.random.rand(N, N).astype(np.float32); B = np.random.rand(N, N).astype(np.float32)
    reps = max(1, int(2e9 / (2 * N ** 3)))
    A @ B
    t = time.perf_counter()
    for _ in range(reps): A @ B
    dt = (time.perf_counter() - t) / reps
    rates[N] = 2 * N ** 3 / dt / 1e9
    print(f"N={N:5d}: {rates[N]:8.1f} GFLOP/s")
print(f"large/small throughput ratio: {rates[2048] / rates[32]:.0f}x (small matrices are overhead- and memory-bound)")
```

In our run, the speed rose from 44 GFLOP/s for size 32 to 582 for size 2,048, a factor of 13. An earlier run of the same program on another occasion gave a factor of 27. The direction is always the same, but the factor depends on the machine and on what else is running. The small products are slow for two reasons. Each number is used only a few times, and each call of the function has a fixed cost. The second reason leads to the next section.

### Capacity is a different question

A memory has a speed, and it has a size. “Does it fit?” and “is it fast enough?” are separate questions, with separate remedies. Our model has 2 billion parameters. For training with the optimizer Adam, about 16 bytes per parameter are needed (Chapter 75), so 32 GB. This fits into 80 GB. The intermediate results that the backward pass needs, the **activations**, must also fit.

If something does not fit, one can exchange one resource for another. **Activation checkpointing** stores fewer intermediate results and calculates them again. It spends arithmetic to save capacity. **Offloading** moves data to the memory of the host. It gains capacity and pays with traffic over the slow PCIe connection: 32 GB take half a second there, longer than our whole step. Fewer bits per number save capacity and traffic, and cost precision. Before choosing, ask which resource is short. A full memory says nothing about the speed. The weights lie there even while the chip does nothing.

**Practice.** (a) A fast memory can hold 1,200 numbers. Which block size is possible, and how many numbers are moved for matrices of size 100? (b) By which factor does the traffic fall if the fast memory becomes 9 times as large?

**Solutions.** (a) $b=\sqrt{400}=20$, and $Q=2\cdot10^6/20+10^4=110{,}000$. Without blocks it would be 2,010,000. (b) The main term falls by $\sqrt9=3$. The term $n^2$ for the results stays.

## Kernel launch overhead, fusion, and compilation

### Two workers with one list

The program of Nora's team is written in Python. It runs on the CPU. When it reaches the line `y = a @ b`, the CPU does not multiply the matrices. It checks the shapes, chooses the right kernel, puts an order into a list and goes on at once to the next line. The accelerator works through the list in order. This is called **asynchronous** execution, and the list is a **stream** or queue.

It is like a kitchen. The waiter writes orders, and the cook prepares them. As long as the waiter is faster, there is always an order waiting, and the cook never stops. If the dishes are tiny, the cook is finished before the next order is written. Then more cooks do not help.

Writing one order, a **kernel launch**, costs the CPU and the driver some time. NVIDIA's documentation gives no number, but says that this overhead must be paid for each kernel, and that for short kernels it can be a significant part of the whole time. In a PyTorch program, several microseconds are usual. We calculate with 5 and measure in a moment.

Let $c$ be the time for one launch and $d$ the time of one kernel on the device. For $n$ equal kernels, the slower of the two workers decides:

```math
T\approx n\cdot\max(c,d)+\text{a short beginning and end}.
```

Now 2,000 kernels of 2 microseconds each contain 4 ms of work. But with $c=5$ microseconds they take 10 ms, and the device is idle for 60 percent of the time. Fifty large kernels of 400 microseconds need 20 ms. The launches cost only 0.25 ms, and nobody notices them. The program plays both cases, and two remedies.

```python
def run_queue(kernels, launch, record=0.0):
    """The CPU prepares kernels one after another; the device executes them in order.
    kernels: durations on the device; launch: CPU time per launch (microseconds)."""
    cpu = record
    device_free = 0.0
    busy = 0.0
    for duration in kernels:
        cpu += launch
        begin = max(cpu, device_free)
        device_free = begin + duration
        busy += duration
    return cpu, device_free, busy / device_free

cases = [
    ("2,000 kernels of 2", [2.0] * 2000, 5.0),
    ("500 fused kernels of 6", [6.0] * 500, 5.0),
    ("50 large kernels of 400", [400.0] * 50, 5.0),
]
print("times in microseconds        CPU ready   device ready   device busy")
for name, kernels, launch in cases:
    cpu, end, share = run_queue(kernels, launch)
    print(f"{name:26s} {cpu:10,.0f} {end:14,.0f} {share:12.0%}")
# A recorded graph: one launch, and then the device runs through its list alone.
cpu, end, share = run_queue([2.0 * 2000], 5.0)
print(f"{'graph with 2,000 kernels':26s} {cpu:10,.0f} {end:14,.0f} {share:12.0%}")
```

| Work | Finished after | Device busy |
|---|---|---|
| 2,000 kernels of 2 µs | 10.0 ms | 40 % |
| 500 fused kernels of 6 µs | 3.0 ms | 100 % |
| 50 kernels of 400 µs | 20.0 ms | 100 % |
| The 2,000 small ones, recorded as one graph | 4.0 ms | 100 % |

The second line assumes that four kernels are joined, and that the joined kernel needs 6 instead of 8 microseconds, because it reads less. The last line uses a recorded list. Both ideas follow now.

### Fusion: read once, write once

Take five small steps on the same tensor: add a bias, apply the activation, scale, limit the values, add the residual connection. As five kernels, each reads its input from HBM and writes its output there. Four of them read one tensor and write one. The last reads two and writes one. This gives $4\cdot2+3=11$ passes over the memory. In one **fused** kernel, each number is loaded into a register, goes through all five steps there, and is written once. This needs 2 reads and 1 write, so 3 passes. The operations are the same, the bytes are 3.67 times fewer, and there is one launch instead of five. All of these steps are memory-bound. So we expect a speed-up of about 3.67.

Typical fusions in a language model join the bias and the activation with the end of the matrix product, the normalization with the addition of the residual, the complete attention into one kernel, and the update of many small parameter tensors into one large update. Fusion is not always a win. A fused kernel needs more registers per thread. If they are not enough, numbers are written out to memory (this is called **spilling**), and the saving is lost. And fusion of two compute-bound kernels saves almost nothing, because the bytes were not the limit.

### Compilers and recorded graphs

Nobody wants to write all fused kernels by hand. A **compiler** does it. `torch.compile` records the operations of a Python function as a **graph**. In this graph, each node is an operation, and each arrow says who needs whose result. The compiler looks for groups that can be joined and generates kernels for them. XLA, the compiler behind JAX, and TensorRT work in a similar way. The first call is slow, because it compiles, and later calls use the finished kernels. Never include the first call in a measurement of the normal speed, but report it separately, since a user who waits for it feels it.

**CUDA graphs** solve the other problem. The complete list of launches is recorded once, and then replayed with a single launch. The work of the CPU per kernel disappears. This helps when many small kernels follow each other, as in the writing of single tokens. The price is rigidity. According to the [documentation of PyTorch](https://docs.pytorch.org/docs/2.16/notes/cuda.html), a replay always uses the same sizes, decisions that depend on the data are normally not allowed inside, and work of the CPU is not recorded and simply missing in the replay. So one records a few fixed sizes, for example 1, 2, 4 and 8 requests, and fills up the rest. Fusion reduces the bytes *and* the launches. A recorded graph reduces only the cost of the launches.

If the shapes change all the time, a compiler may have to compile again and again. `torch.compile` can keep up to 8 versions of a function by default before it gives up. Therefore one sorts sequences into a few length groups, so-called **buckets** (Chapter 76).

### Measuring without fooling yourself

Because the CPU only writes orders, a stopwatch around the line `a @ b` measures the writing of the order. To measure the work, one must wait until the device has finished, with `torch.cuda.synchronize()`, once before the start and once before the end. The following function does this, runs the work a few times to warm up, and reports the middle one of many times. The program works without a GPU too, but then the first comparison shows no difference, since a CPU executes the operation immediately.

```python
import subprocess
import time
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

def wait():
    if device == "cuda":
        torch.cuda.synchronize()

def timed(work, repeats=20, warm_up=5, synchronize=True):
    """Median time of work() in ms. Without synchronize it only times the queueing."""
    for _ in range(warm_up):
        work()
    samples = []
    for _ in range(repeats):
        wait()
        start = time.perf_counter()
        work()
        if synchronize:
            wait()
        samples.append(1e3 * (time.perf_counter() - start))
    return sorted(samples)[len(samples) // 2]

print("measured on", torch.cuda.get_device_name() if device == "cuda" else "the CPU")
half = torch.float16 if device == "cuda" else torch.float32
n = 4096 if device == "cuda" else 1024
a, b = (torch.randn(n, n, device=device, dtype=half) for _ in range(2))
wrong = timed(lambda: a @ b, synchronize=False)
right = timed(lambda: a @ b)
print(f"one product of size {n}: {wrong:.3f} ms without waiting, {right:.3f} ms with")

# Speed of matrix products of different sizes.
for size in (64, 256, 1024, n):
    x, y = a[:size, :size].contiguous(), b[:size, :size].contiguous()
    ms = timed(lambda: x @ y)
    print(f"  size {size:5d}: {2 * size ** 3 / ms / 1e9:8.3f} TFLOP/s")

# Many tiny kernels against one kernel that touches the same number of elements.
tiny = torch.zeros(1000, device=device)
large = torch.zeros(1_000_000, device=device)

def thousand_tiny():
    for _ in range(1000):
        tiny.add_(1.0)

print(f"1,000 additions to 1,000 numbers {timed(thousand_tiny):.2f} ms, "
      f"one addition to 1,000,000 numbers {timed(lambda: large.add_(1.0)):.3f} ms")

# Reading memory: the bytes moved by y = x + x, divided by the time.
v = torch.zeros(100_000_000, device=device)
out = torch.empty_like(v)
ms = timed(lambda: torch.add(v, 1.0, out=out))
print(f"adding 1 to 100 million numbers: {v.numel() * 8 / ms / 1e9:.2f} TB/s, "
      f"{v.numel() / ms / 1e9:.3f} TFLOP/s")
if device == "cuda":
    stop = time.time() + 2.5
    seen = 0
    while time.time() < stop:
        thousand_tiny()
        if stop - time.time() < 0.6 and not seen:
            seen = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                capture_output=True, text=True).stdout.strip()
    print("utilization that nvidia-smi reports during the tiny additions:", seen)
```

We ran it on an ordinary graphics card for games, a GeForce RTX 3090, and got these numbers. They vary from run to run.

| Measurement | Result |
|---|---|
| Product of size 4,096 without waiting | 0.006 ms |
| The same with waiting | 2.2 ms |
| Speed for size 64, 256, 1,024, 4,096 | 0.05, 2.8, 42, 62 TFLOP/s |
| 1,000 additions to 1,000 numbers each | 2.5 ms |
| One addition to 1,000,000 numbers | 0.009 ms |
| Adding 1 to 100 million numbers | 0.83 TB/s, 0.10 TFLOP/s |
| “GPU utilization” during the tiny additions | 82 to 86 % |

Each line teaches something. The wrong measurement is 370 times too small. The speed of a matrix product rises by more than a factor of 1,000 with its size, on the same chip. A million additions take 0.009 ms in one kernel and 2.5 ms in a thousand, so one launch costs about 2.5 microseconds here. The addition to a very long vector reaches 0.83 TB/s, close to the maximum of this memory. But that is only 0.1 TFLOP/s, because one operation per 8 bytes is all that the memory permits.

The last line is the most important one. The monitoring program `nvidia-smi` reports a busy GPU, with over 80 percent. But in these 2.5 ms only one million additions are done. This is 0.4 *billion* operations per second, on a chip that has just shown 62 *trillion*.

Now the fusion of the five steps, for 50 million numbers, with the compiler of PyTorch:

```python
def chain(x, residual):
    """Bias, activation, scaling, clipping, residual: five small operations."""
    h = x + 0.1
    h = torch.relu(h)
    h = h * 0.9
    h = torch.clamp(h, max=4.0)
    return h + residual

x = torch.randn(50_000_000, device=device)
residual = torch.randn(50_000_000, device=device)
fused = torch.compile(chain)
apart, together = timed(lambda: chain(x, residual)), timed(lambda: fused(x, residual))
assert torch.equal(chain(x, residual), fused(x, residual))
# Bytes: four operations read one tensor and write one, the last reads two.
gb = [x.numel() * 4 * tensors / 1e9 for tensors in (4 * 2 + 3, 2 + 1)]
print(f"five kernels: {gb[0]:.1f} GB, {apart:.2f} ms; "
      f"one fused kernel: {gb[1]:.1f} GB, {together:.2f} ms; "
      f"{gb[0] / gb[1]:.2f} times fewer bytes, "
      f"{apart / together:.2f} times faster")
del x, residual
```

In our run, the five kernels moved 2.2 GB in 2.9 ms, and the fused kernel 0.6 GB in 0.73 ms. The bytes fell by a factor of 3.67 and the time by 3.96. Our little theory predicted 3.67. Both versions run at about 0.8 TB/s, the speed of the memory. The kernel has not become better at calculating. It simply moves less.

### Decide which kernel optimization can change the total time

A profiler shows two kernels, one after the other, for one request. The first takes 4 ms and reads a large intermediate result from memory. The second takes 6 ms and mostly calculates. Preparation and synchronization take another 2 ms. In total, this is $4+6+2=12$ ms.

Suppose that the first kernel can be fused with the one that produces its input, and that this halves its time. The request then takes $2+6+2=10$ ms, a speed-up of $12/10=1.2$. Another improvement brings the second kernel from 6 to 4 ms. This also gives 10 ms. If both work independently, we get $2+4+2=8$ ms and a speed-up of $12/8=1.5$. This is a little more than $1.2\cdot1.2=1.44$: each change saves the same 2 ms, but the second one from a shorter total.

```python
from fractions import Fraction

baseline = 4 + 6 + 2
assert Fraction(baseline, 2 + 6 + 2) == Fraction(6, 5)
assert Fraction(baseline, 4 + 4 + 2) == Fraction(6, 5)
assert Fraction(baseline, 2 + 4 + 2) == Fraction(3, 2)
```

Before writing both, look at the limits. More arithmetic speed helps the second kernel only if arithmetic is its limit in this format and shape. Fusion can change when the next kernel can start, or need more memory, so that the batch must be smaller. The roofline tells which limit applies to a kernel, and the measured timeline tells whether the kernel matters for the request.

## Number formats, shapes and alignment

### Sizes that fit the hardware

A tensor core multiplies small blocks. If a matrix does not consist of whole blocks, the last ones are filled with zeros, and these are calculated too. NVIDIA's [guide for mixed precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) says that with FP16 all three dimensions of a product must be multiples of 8 in order to use the tensor cores. In practice, multiples of 64 or 128 are chosen, because the larger tiles that one thread block handles are of this order. A vocabulary of 50,257 words becomes 50,304, which is $786\cdot64$. The 47 extra entries cost nothing. (They must be excluded from the answers, Chapter 46.)

There is a second effect. Suppose that each of the 132 SMs calculates one tile of $128\times128$ results at a time. A result of size $2{,}048\times2{,}048$ has $16\cdot16=256$ tiles. The first **wave** handles 132 and the second 124. This is an efficient use, $256/264=97$ percent. Now somebody chooses the size 2,049. There are $17\cdot16=272$ tiles, two waves are not enough, and in the third wave 8 SMs work while 124 watch. One additional row costs a third of the speed.

```python
import math

def tiles(rows, columns, tile=128, workers=132):
    """Work per wave when each worker (SM) computes one tile of the output at a time."""
    count = math.ceil(rows / tile) * math.ceil(columns / tile)
    waves = math.ceil(count / workers)
    filled = rows * columns / (count * tile * tile)
    return count, waves, filled, filled * count / (waves * workers)

print("  output      tiles  waves  filled part of the tiles  used capacity")
for rows, columns in ((4096, 4096), (2048, 2048), (2049, 2048), (1536, 1536)):
    count, waves, filled, used = tiles(rows, columns)
    print(f"{rows:5d} x {columns:4d} {count:6d} {waves:6d} {filled:20.1%} {used:19.1%}")
```

| Result | Tiles | Waves | Used capacity |
|---|---|---|---|
| 4,096 × 4,096 | 1,024 | 8 | 97.0 % |
| 2,048 × 2,048 | 256 | 2 | 97.0 % |
| 2,049 × 2,048 | 272 | 3 | 64.7 % |
| 1,536 × 1,536 | 144 | 2 | 54.5 % |

The last line shows that a “nice” multiple of 128 is no guarantee either. The model is simple, and real libraries avoid the worst cases, for example by dividing the work differently (Chapter 38). It explains why the speed as a function of the size looks like a saw. Therefore measure a few neighbouring sizes before you fix the width of a model.

### Fewer bits

A format decides four things: how many bytes travel, how many operations the chip can do per second, how large the numbers may be, and how exact they are. BF16 has the same range as FP32 but only two to three correct decimal digits. FP16 has more than three, but overflows above 65,504. The step of the team uses BF16 for the products and keeps the sums and the master copy of the weights in FP32. Chapter 40 explains why.

It is tempting to say: half the bits, twice the speed. For one well-shaped product this can be almost true. For a complete program it rarely is. Suppose that 60 percent of a step are products that become twice as fast. The rest stays, and scaling the numbers costs an additional 3 percent. The new time is $0.60/2+0.40+0.03=0.73$, so the speed-up is 1.37. Before the change is accepted, the model must also show the same quality. Formats with 4 bits, which newer chips advertise with the largest numbers, are used mainly for serving. The training with them is an active field of research.

**Practice.** (a) A loop launches 300 kernels of 3 microseconds, and a launch costs 5. How long does it take, and what is the gain of a recorded graph? (b) Three operations each read one tensor of 2 GB and write one of 2 GB. How long do they take at 3.35 TB/s, separately and fused? (c) Should a fused kernel be recorded in a graph too?

**Solutions.** (a) $300\cdot5=1.5$ ms, and with a graph about 0.9 ms. (b) Separately 12 GB, thus 3.6 ms. Fused 4 GB, thus 1.2 ms. (c) It can help if many short kernels remain. For kernels of 1.2 ms, a launch of 5 microseconds is 0.4 percent, and the rigidity is not worth it.

## From a profiler trace to a defensible optimization

### Busy is not the same as useful

We have seen a GPU that is “82 percent utilized” and does almost nothing. This is no error of the tool. Its [manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html) defines the number as the percentage of time “during which one or more kernels was executing”. A single small kernel is enough. It is like a shop that counts as busy as soon as one customer is inside, whatever the size of the shop.

So several measures are needed, and each answers another question. The **utilization** tells whether the device had *any* work. A low value is a clear sign of trouble: the device waits for data, for the CPU or for other machines. A high value proves nothing. The **model FLOPs utilization**, MFU, compares the operations that the model needs with the peak of the chip. For the step of the team,

```math
\mathrm{MFU}=\frac{1.92\cdot10^{14}}{0.8\ \mathrm s\cdot989\cdot10^{12}/\mathrm s}=24\ \text{percent}.
```

The **fraction of the roof** compares a single kernel with its own limit. A normalization at 6 TFLOP/s reaches 90 percent of its roof of 6.7. Its share of the peak is only 0.6 percent, and still there is nothing to improve inside this kernel. One can only remove its traffic by fusion. Finally, **goodput** counts only useful results: tokens that really advanced the training and were not repeated after a failure, or requests that were answered in time.

### The step of Nora's team, piece by piece

A **profiler** records when each kernel, each copy and each message begins and ends. The picture of these events along a time axis is called a **trace** or timeline. The team records one step and adds up the pieces:

| Piece | First version | What was found | Repaired |
|---|---|---|---|
| Waiting for the batch | 120 ms | The text is cut into tokens only when the step asks for it | 0 ms |
| Matrix products | 330 ms | They reach 59 percent of the peak, a good value | 330 ms |
| Attention | 110 ms | The table of scores is written to memory | 50 ms |
| Normalizations, activations, additions | 130 ms | Many separate kernels | 60 ms |
| Gaps between kernels | 70 ms | The CPU cannot launch fast enough | 15 ms |
| Update of the parameters | 40 ms | One group of kernels per tensor | 25 ms |
| Sum | 800 ms | | 480 ms |

Let us check whether these numbers make sense. The matrix products contain nearly all of the $1.92\cdot10^{14}$ operations. In 330 ms this is 582 TFLOP/s, or 59 percent of the peak. This is a good value. Perhaps better shapes would give a little more, so the team leaves it for later. The other 470 ms contain almost no arithmetic. *This* is where the 606 lost milliseconds are, and not in slow multiplication: 136 of them in the products and 470 in the rest.

Each repair follows from one of the last sections. A second process prepares the next batch during the current step, so nobody waits. A fused attention keeps the scores on the chip. The compiler joins the small operations. This also removes most of the launches, so the gaps shrink. One combined update replaces hundreds of small ones. The new MFU is $1.92\cdot10^{14}/(0.48\cdot989\cdot10^{12})=40$ percent, and the step is 1.67 times as fast, on the same chip.

What would the offered chip bring, with twice the arithmetic and the same memory? Of the 480 ms, only the 330 ms are bound by arithmetic. At best they become 165, and the step 315 ms. This is a factor of 1.52 and not 2. For the first version it would have been $800/635=1.26$. The repairs are worth more than the chip, and they make the chip more valuable.

### Separate service time, exposed time and end-to-end time

So far the pieces followed each other, and we could add them. With several machines this is no longer true. Suppose that a step has 40 ms of calculation and one exchange over the network of 15 ms. If the exchange runs completely behind the calculation, the step takes 40 ms and not 55. The 15 ms are the **service time** of the exchange. The part during which nothing else runs, here 0 ms, is its **exposed time**. Only the exposed time appears in the length of the step.

The opposite also happens. An exchange that looks hidden in the picture can still slow down the calculation, because both use the same memory, or because the CPU is busy with it. Overlap is not automatically free. So compare the complete step with and without the overlap, instead of subtracting one sum from the other.

If a stage of 10 ms has only 2 ms of exposed time, then making the stage twice as fast cannot save 5 ms. It saves at most the 2 ms.

### The critical path

How do we find out what limits a step in which many things run at the same time? Write down for each task how long it takes and what it needs before it can begin. The tasks and their dependencies form a **graph**. A path is a chain of tasks, each of which needs the one before. The step can never be shorter than the longest path, however many machines there are, because the tasks of a chain cannot overlap. In addition, a device or a cable can do only one of our tasks at a time, so tasks may also have to wait for a free place. The chain of tasks and waits that determines the end is the **critical path**.

Take a small training step with a batch that is loaded (14 ms) and copied (2 ms), a forward pass (20), a backward pass in two halves (20 each), an all-reduce for each half (15 each) and an update (6). The sum is 112 ms. Now walk through it. The batch is ready at 16, the forward pass at 36, the first backward half at 56. Then two things begin: the second half on the device, until 76, and the first all-reduce on the network, until 71. The second all-reduce can start at 76 and ends at 91. The update ends at 97. So the step takes 97 ms, because 15 ms are hidden.

The program calculates this and then makes each task twice as fast, one at a time.

```python
def step_time(tasks):
    """tasks: name -> (milliseconds, resource, names of the tasks it waits for).
    Every resource works on one task at a time, in the order of the list."""
    finish, free, reason = {}, {}, {}
    for name, (duration, resource, needs) in tasks.items():
        ready = max([finish[n] for n in needs], default=0)
        start = max(ready, free.get(resource, 0))
        finish[name] = start + duration
        free[resource] = finish[name]
    return max(finish.values()), finish

step = {
    "load the batch":   (14, "CPU", []),
    "copy to device":   (2, "PCIe", ["load the batch"]),
    "forward":          (20, "device", ["copy to device"]),
    "backward, part 1": (20, "device", ["forward"]),
    "all-reduce 1":     (15, "network", ["backward, part 1"]),
    "backward, part 2": (20, "device", ["backward, part 1"]),
    "all-reduce 2":     (15, "network", ["backward, part 2"]),
    "update":           (6, "device", ["all-reduce 1", "all-reduce 2"]),
}
base, finish = step_time(step)
print(f"step {base} ms, sum of all durations {sum(t[0] for t in step.values())} ms")
for name in step:
    faster = dict(step)
    duration, resource, needs = step[name]
    faster[name] = (duration / 2, resource, needs)
    print(f"  {name:17s} {duration:3d} ms, ends at {finish[name]:3.0f}; twice as fast "
          f"saves {base - step_time(faster)[0]:4.1f} ms")
# Two batches ahead: the loader works during the step before.
prefetched = dict(step)
prefetched["load the batch"] = (0, "CPU", [])
prefetched["copy to device"] = (0, "PCIe", ["load the batch"])
print("with a batch that is already there:", step_time(prefetched)[0], "ms")
```

| Task | Duration | Saving if twice as fast |
|---|---|---|
| Load the batch | 14 ms | 7 ms |
| Copy to the device | 2 | 1 |
| Forward | 20 | 10 |
| Backward, part 1 | 20 | 10 |
| All-reduce 1 | 15 | 0 |
| Backward, part 2 | 20 | 5 |
| All-reduce 2 | 15 | 7.5 |
| Update | 6 | 3 |

The first all-reduce is not on the critical path, and improving it brings nothing. Halving the second half of the backward pass saves only 5 instead of 10 ms. After 5 ms another path becomes the longest: now the second all-reduce has to wait for the first one. Such a “what if” calculation is the most useful thing one can do with a trace. The last line of the output shows the effect of a batch that has been prepared in advance: 81 ms, without any change at the device.

### Amdahl's law

If the pieces do follow each other, a formula is enough. Let the share $f$ of the time become $s$ times faster. The new time, compared with the old one, is $(1-f)+f/s$. So the speed-up is

```math
\frac1{(1-f)+f/s} .
```

This is **Amdahl's law**. Even with $s\to\infty$ it is at most $1/(1-f)$. The attention of the team took 110 of 800 ms, so $f=0.1375$. The fused version was 2.2 times as fast. This gives $1/(0.8625+0.0625)=1.081$. An infinitely fast attention would have given 1.16. Before writing any code, calculate this upper limit. It costs one line and saves weeks.

### A numerical kernel trade-off

Here is the complete reasoning for a single kernel. It normalizes 4,096 rows of 1,024 numbers in FP32. It reads each number once and writes each once, so it moves at least $4{,}096\cdot1{,}024\cdot8=33{,}554{,}432$ bytes, which is 32 MiB. With an assumed bandwidth of 800 GB/s, this needs at least 41.9 microseconds. The profiler shows 90. What now?

This is no proof of bad arithmetic. The kernel may pass over the data twice, first for the mean and then for the result. It may include a launch. It may use too few threads, so that too few requests are on the way (Little's law from above). It may read its rows with gaps, or spill registers. So we look at the measured bytes. If they are 64 MiB instead of 32, there is a second pass. If they are 32, the bytes arrive too slowly, and the number of requests or the pattern of the access is the suspect.

Would it help to join it with the addition of a residual connection? Count before and after. Separately, the addition reads two tensors and writes one, and the normalization reads one and writes one: 5 passes. Fused, there are 2 reads and 1 write, so 3. If the backward pass needs the sum later, it must be written too, and we have 4 passes. The saving is then 20 percent and not 40. The exact list of what later steps need decides about the value of a fusion.

More threads are also no goal in themselves. They hide the waiting for memory. Once the pipe is full, further threads only make the shelves of each one smaller. Likewise a larger tile is used more often, but gives fewer tiles, and then some SMs have nothing to do.

### Read a trace with a program

For more than one machine, the eye is not enough. A trace is a list of intervals. Three operations on intervals answer most questions. The **union** joins overlapping intervals, so that nothing is counted twice. The exposed time of the messages is the union of messages and kernels, minus the union of the kernels alone. And the times at which each rank *enters* and *leaves* a common exchange tell who was late. (A **rank** is the number of one participating process, normally one per accelerator.)

For example, a kernel runs from 0 to 40 ms and a message from 30 to 50. The union has 50 ms, the kernel alone 40, so 10 ms are exposed.

```python
def union(intervals):
    """Join overlapping intervals; returns a sorted list without overlaps."""
    joined = []
    for start, end in sorted(intervals):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined

def length(intervals):
    return sum(end - start for start, end in union(intervals))

def exposed(hidden, cover):
    """Length of the part of `hidden` that is not covered by `cover`."""
    return length(hidden + cover) - length(cover)

def analyse(trace, step_end):
    """trace: rank -> list of (kind, start, end); times in ms since the step began."""
    print("rank  calculating  collective  exposed  idle   enters  leaves")
    entered, left = {}, {}
    for rank, events in trace.items():
        kernels = [(s, e) for kind, s, e in events if kind == "kernel"]
        network = [(s, e) for kind, s, e in events if kind == "collective"]
        idle = step_end - length(kernels + network)
        entered[rank], left[rank] = network[-1][0], network[-1][1]
        print(f"{rank:4d} {length(kernels):11.0f} {length(network):11.0f} "
              f"{exposed(network, kernels):8.0f} {idle:5.0f} "
              f"{entered[rank]:8.0f} {left[rank]:7.0f}")
    last = max(entered, key=entered.get)
    transfer = min(left.values()) - entered[last]
    others = sorted(entered.values())
    late = entered[last] - others[len(others) // 2]
    print(f"last to enter: rank {last}, {late:.0f} ms "
          f"after the median; the transfer itself takes {transfer:.0f} ms")

# Four ranks. Rank 2 waited for its batch, and everybody pays for it.
trace = {
    0: [("kernel", 5, 305), ("kernel", 310, 480), ("collective", 480, 660),
        ("kernel", 660, 680)],
    1: [("kernel", 4, 300), ("kernel", 306, 474), ("collective", 474, 660),
        ("kernel", 660, 680)],
    2: [("kernel", 128, 426), ("kernel", 432, 600), ("collective", 600, 660),
        ("kernel", 660, 680)],
    3: [("kernel", 6, 304), ("kernel", 311, 482), ("collective", 482, 660),
        ("kernel", 660, 680)],
}
analyse(trace, 680)
assert exposed([(30, 50)], [(0, 40)]) == 10
```

| Rank | Calculating | In the all-reduce | Idle | Enters | Leaves |
|---|---|---|---|---|---|
| 0 | 490 ms | 180 ms | 10 ms | 480 | 660 |
| 1 | 484 | 186 | 10 | 474 | 660 |
| 2 | 486 | 60 | 134 | 600 | 660 |
| 3 | 489 | 178 | 13 | 482 | 660 |

Three of four ranks spend about 180 ms in the all-reduce. If you look only at rank 0, you say: “The network is slow.” But the transfer itself takes 60 ms, as rank 2 shows. The others were waiting for rank 2, which was idle for 134 ms, before its first kernel began. The network is healthy, and rank 2 got its batch too late. The rank with the *shortest* all-reduce is the culprit. This is one of the most frequent mistakes in practice and a popular interview question.

### A measurement protocol with explicit exclusions

A number without its conditions is worthless. Before measuring, write down the shapes, the format, the versions of the software and the number of devices. Warm up exactly the shapes that you want to measure. Report the compilation separately. If the time is taken on the CPU, wait for the device before and after, or use the time stamps that the device itself records. Decide consciously whether the caches are warm.

Say what is included. If the claim is about a training system, then loading, copying, the update, the exchange between machines and the checkpoints belong to it. If the claim is about a single kernel, they do not. Both are allowed, but not the first claim with the second measurement. A test with one shape and one batch says little about a service with short and long requests. And a test that leaves out the longest requests can look faster while it does less useful work. So costs are given per successful request, per useful token or per finished experiment. The section “Measurement discipline” shows how to handle the chance in the measurements.

**Exercise 98.R1 (bandwidth bound).** A kernel must move 80 MB, and the memory sustains 400 GB/s. What is the least time for the transport? **Solution.** $0.08/400$ s, which is 200 microseconds. Launch and waiting are not included. If a measurement is faster, the assumed bytes or the bandwidth are wrong. Perhaps the data came from a cache.

**Exercise 98.R2 (Amdahl with a limit).** A stage has 30 percent of the time of a program without overlap. It becomes twice as fast. What is the total speed-up? **Solution.** The new time is $0.7+0.3/2=0.85$, so the speed-up is 1.176. This assumes that the other stages do not change. If the stages overlap, use the critical path instead.

**Exercise 98.R3 (precision promise).** In a benchmark, INT8 is twice as fast as FP16. In the real service, everything becomes only 10 percent faster. Give three explanations that can be checked. **Solution.** First, the matrix products are perhaps only a small part of the service time. With Amdahl, a factor of 2 on the share $f$ gives 1.10 if $f=0.18$. The trace shows this share. Second, the conversion between the formats may cost time. It appears as additional kernels. Third, the real shapes may have no fast INT8 kernel and use a slow replacement. The names of the kernels in the trace show it. Other candidates are a limit by memory or by communication. Measure both versions with the same requests and the same quality target.

## Storage, host, and other bottlenecks

### The accelerator waits for its food

Everything that the accelerator needs comes from the host, and the host gets it from a disk or from the network. Let us calculate what is needed. The team's step uses 16,000 tokens of 4 bytes, every 480 ms. This is 133 KB per second, which is nothing. And still the step waited 120 ms, because the text was turned into tokens at the last moment by a single process. So the *latency* of the preparation was the problem and not a bandwidth. Preparing one or two batches in advance hides it completely, as long as the preparation of a batch takes less time than a step.

For pictures the calculation looks different. Suppose that each accelerator processes 2,000 pictures per second, with 100 KB each. This is 200 MB/s for one, and 205 GB/s for 1,024. One picture needs 10 ms of a CPU core for unpacking and cropping (an assumption). So $2{,}000\cdot0.01=20$ cores work for each accelerator. A server with 8 accelerators and 112 cores has only 14 for each. The CPUs are the limit, and the accelerators can use at most 70 percent of their time. More accelerators would not help, but preparing the pictures once and storing them, doing the cropping on the accelerator, or using separate machines for the preparation would (Chapter 75).

A disk system that delivers many GB/s usually does so only for long, sequential reads by many readers at once. A million files of 100 KB are read much more slowly than 1,000 files of 100 MB, because each file must be opened. This is the formula $\alpha+S/\beta$ again. So examples are packed into larger files.

### The path from the host to the device

The host copies the batch over **PCIe**, the standard connection inside a computer. The fifth generation moves 64 GB/s in each direction. Normal memory of a program may be moved around by the operating system at any time. Therefore the driver first copies it to a safe place, and then to the device. **Pinned** memory is locked at its place, so the device can fetch it directly, while the CPU continues. In PyTorch this is `pin_memory=True` together with `non_blocking=True`. Too much pinned memory takes away space from the rest of the system.

The host also runs the Python program, launches the kernels, cuts texts into tokens and talks to the network. If all this shares too few cores, the launches become slow, and gaps appear between the kernels. Then a “GPU problem” is repaired by giving the process more CPU cores. In a server with two CPUs, it also matters *which* cores. Each accelerator and each network card is attached to one of the two. A process that runs on the other CPU sends everything through the connection between them. So each process should be bound to the cores and to the network card that lie near its accelerator.

### Checkpoints

From time to time, the complete state of the training is written to the disk, so that a failure does not destroy everything. How often? Let saving stop the training for $\delta$ seconds, and let a failure come every $M$ seconds on average. With an interval $\tau$, we lose the share $\delta/\tau$ for saving. After a failure, half an interval is lost on average, so the share $\tau/(2M)$. The sum is smallest where both are equal, at $\tau^\star=\sqrt{2\delta M}$ (Chapters 75 and 90 derive this and its limits).

An example with a large model of 200 billion parameters: a full-precision copy of the weights and the two averages of Adam have 12 bytes per parameter, together 2.4 TB. If the storage takes 100 GB/s, saving needs 24 s. With 1,024 accelerators that each fail once in 50,000 hours (an assumption), a failure comes every 48.8 hours. Then $\tau^\star=\sqrt{2\cdot24\cdot175{,}800}\approx2{,}900$ s, or 48 minutes, and 1.7 percent of the time is lost. If the disks take only 10 GB/s, it is 5.2 percent. The bandwidth of the storage is thus a part of the speed of the training. In practice one first copies the state to the memory of the host, continues, and writes it to the disk in the background.

### Heat, power and sick machines

A chip that becomes too hot or uses too much power lowers its clock. From outside it looks like any other, only slower. The tool `nvidia-smi` shows the reason, for example “SW Power Cap” or “HW Thermal Slowdown”. According to its manual, the latter can reduce the clock by a factor of two or more. In a job where all wait for all, a single hot chip slows down a thousand others.

Machines also fail completely, and rarely they fail silently: a chip calculates a wrong number and reports nothing. This is called **silent data corruption**. It costs time too, when a damaged run has to be repeated from an old checkpoint. Chapter 43 treats its detection.

## Interconnects and topology

### Links, network cards and switches

One accelerator is repaired. Now the team wants eight, and then 1,024. The accelerators must exchange numbers, and we have to know the roads between them.

A **link** is a direct connection between two devices. A **switch** is a box with many connectors, called **ports**. What comes in at one port is sent out at the right other port. So each device needs only one cable to the switch in order to reach all others.

Inside a server, the eight H100 are connected through **NVLink** and special switches, the **NVSwitches**. Each accelerator can send 450 GB/s and at the same time receive 450 GB/s, and it can reach each of the seven others with the full speed. In newer systems this fast region is larger than a server. In the [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72.md), 72 accelerators in one rack form a common NVLink domain, with 3.6 TB/s for each according to the data sheet (preliminary, and probably counted in both directions, as is usual for NVLink). One calls this *scale-up*: making the closely connected group larger. *Scale-out* means connecting many such groups by a network.

For the way to other servers, a computer needs a **network interface card**, a NIC. The server of our example has eight of them for the training, one for each accelerator, with 400 Gb/s or 50 GB/s each. Two kinds of network are common. **InfiniBand** was built for supercomputers. **Ethernet** is the network of normal data centres.

Normally the operating system is involved in each message. The data are copied from the program to the system and then to the card. This costs time and CPU work. With **RDMA** (remote direct memory access), a card reads the data directly from the memory of the program, and the other card writes them directly into the memory of the receiver. The operating systems only prepare this once. InfiniBand has RDMA from the beginning. **RoCE** (RDMA over Converged Ethernet) brings it to Ethernet. With **GPUDirect RDMA**, the card reads and writes the memory of the *accelerator*. In the words of the [documentation](https://networking-docs.nvidia.com/gpudirectrdma), this works “without the need to copy data to host memory”. If this is missing or wrongly configured, each message makes a detour through the memory of the host. This is a frequent reason for a network that reaches only half of its speed.

### Rails

How should 128 servers with 8 cards each be connected? We could put all eight cards of a server on the same switch. But then a switch with, for example, 32 free ports serves only 4 servers. A better idea is to give the switches numbers from 0 to 7. Card 0 of every server goes to switch 0, card 1 to switch 1, and so on. Now eight such switches together serve 32 servers instead of 4 each. One calls this a **rail-optimized** network, and the group of all cards with the same number is a **rail**.

Why does this help? In many programs, accelerator 3 of one server talks mostly to accelerator 3 of the other servers. The section on collectives shows this. All these messages stay on rail 3 and pass only one switch, as long as the job fits on the ports of this switch. And what if accelerator 3 wants to talk to accelerator 5 of another server? It first hands the data over to its neighbour 5 through the fast NVLink, and this one sends them along rail 5. Wang et al. (2023) go one step further and leave out the connection between the rails completely (**rail-only**). They report the same training performance with 38 to 77 percent less cost for the network. All-to-all traffic for mixtures of experts, which is forwarded through the servers, takes 8.2 to 11.2 percent longer.

### Placement: who sits beside whom

There are several ways to divide the training of a large model (Chapter 75), and they talk with different intensity. **Tensor parallelism** cuts each matrix into pieces. Its members must exchange results several times in every layer, and nobody can continue before the exchange is complete. So they belong together on NVLink. **Pipeline parallelism** gives each group some consecutive layers. A group only passes its result to the next one, which is moderate traffic between neighbours. **Data parallelism** gives each group different examples. The gradients are exchanged once per step, and this can hide behind the calculation. So it tolerates the longest way.

A calculation shows how large the difference is. A layer passes on the activations of 16,000 tokens with 4,096 numbers of 2 bytes each, which is 131 MB. Over NVLink this takes 0.3 ms, over the network 2.6 ms. With two exchanges in each of 40 layers, and the same again in the backward pass, there are 160 exchanges: 47 ms or 419 ms. They lie on the critical path. In a step of 480 ms, one is unpleasant, and the other a catastrophe.

So the scheduler of a cluster should give complete servers to a job, servers under the same switches if possible, and it should number the ranks in such a way that neighbours in the program are neighbours in the network. The same job can run with very different speed on the same number of accelerators. Traffic of other jobs on the same cables makes the times fluctuate too.

**Practice.** (a) A server has eight cards with 400 Gb/s. How many bytes can it send per second? Which share is this of what its eight H100 can send over NVLink? (b) A message of 100 MB goes from accelerator 0 of server A to accelerator 5 of server B, by first using NVLink. How long does it take, if the two parts follow one another?

**Solutions.** (a) $8\cdot50=400$ GB/s, against $8\cdot450=3{,}600$, so a ninth. (b) $0.1/450+0.1/50$ s $=0.22+2$ ms. The detour costs 11 percent, and less if the message is sent in small pieces that overlap.

## Collective communication

### Six exchanges by hand

When a group of ranks exchanges data together in a fixed pattern, this is called a **collective** operation. Let four ranks have one list each:

| Rank | Its list |
|---|---|
| 0 | 1, 2, 3, 4 |
| 1 | 10, 20, 30, 40 |
| 2 | 100, 200, 300, 400 |
| 3 | 1000, 2000, 3000, 4000 |

In a **broadcast** from rank 0, all get 1, 2, 3, 4. In an **all-reduce**, all get the sum: 1111, 2222, 3333, 4444. A data-parallel training uses this for the gradients. In a **reduce-scatter**, the sum is calculated too, but rank 0 gets only 1111, rank 1 only 2222, and so on. The opposite is the **all-gather**: each rank has one piece at the beginning, and all have all pieces at the end. So a reduce-scatter followed by an all-gather is an all-reduce. In an **all-to-all**, each rank has a separate piece for each other one. Rank 1 receives the second number of each list: 2, 20, 200, 2000. This is like turning a table by its diagonal. Mixtures of experts use it: each rank sends each token to the rank that holds the chosen expert, and gets the results back in the same way. The sixth is the **barrier**: nobody continues before all have arrived. It moves no data and still can take long, if one is late.

All ranks must call the same collectives in the same order. If one rank skips a call, the others wait forever. Such a **hang** is one of the most common failures of distributed programs (Chapter 41).

### The cost of one message

We use the formula from the beginning of the chapter. A message with $S$ bytes costs $\alpha+S/\beta$. This is called the **alpha–beta model** (α–β model). $\alpha$ contains everything that does not depend on the size: the start of the operation, the way through the switches, the software. For a network, a few microseconds are usual, and our examples use 5. We also assume that a rank can send one message and receive one message at the same time, and that messages between different pairs do not disturb each other. The time for adding the numbers is neglected. It is small on an accelerator, because the memory is much faster than the network.

### The ring

Let $p$ ranks sit in a circle. Each list is cut into $p$ pieces. In the first phase, each rank sends one piece to its right neighbour, who adds its own numbers and passes the sum on in the next step. After $p-1$ steps each piece has visited all ranks, and each rank has one complete sum. This is a reduce-scatter. In the second phase the finished sums travel around in the same way, which again takes $p-1$ steps. This is the all-gather. Chapter 75 plays it with three ranks and all numbers.

In each step, everybody sends $S/p$ bytes. There are $2(p-1)$ steps:

```math
T_{\text{ring}}=2(p-1)\thinspace\alpha+2\thinspace\frac{p-1}p\cdot\frac S\beta .
```

For large $p$, each rank sends almost $2S$ bytes, however many ranks there are. No method that only sends and adds can do better: Chapter 41 proves that some rank must receive at least this much. But the first term grows with $p$. With 1,024 ranks and 5 microseconds, the starts alone take 10 ms.

### Recursive doubling

For short lists, we want few steps. In the first step, neighbours form pairs, and each partner sends its *complete* list to the other. Both add. Now 0 and 1 have the sum of two lists, and so have 2 and 3. In the second step, 0 exchanges with 2, and 1 with 3. Everybody now has the sum of all four. With each step, the number of lists in the sum doubles. So $\log_2p$ steps are enough:

```math
T_{\text{doubling}}=\log_2p\left(\alpha+\frac S\beta\right).
```

For 1,024 ranks, these are 10 steps instead of 2,046. But the complete list is sent 10 times, instead of about twice.

### Halving and doubling

Can we have few steps and little traffic? Yes. Let us follow our four lists. In the first step, rank 0 works with rank 2, and rank 1 with rank 3. They divide the work: rank 0 will care for the first half of the list and rank 2 for the second. So rank 2 sends its first half, 100 and 200, and rank 0 sends 3 and 4. After adding, rank 0 has 101 and 202, and rank 2 has 303 and 404. In the same way, rank 1 has 1010 and 2020, and rank 3 has 3030 and 4040.

In the second step, 0 works with 1, and 2 with 3. They divide their halves again. Rank 0 keeps the first number: $101+1010=1111$. Rank 1 has $202+2020=2222$, rank 2 has 3333, and rank 3 has 4444. This was a reduce-scatter in 2 steps instead of 3.

Now everything goes backwards. Ranks 0 and 1 exchange their finished numbers, and so do 2 and 3. Then 0 and 2 exchange their halves, and so do 1 and 3. All have the complete sum. Each rank has sent $2+1+1+2=6$ numbers, as in a ring with four ranks, but in 4 steps instead of 6.

In general, the first phase sends $S/2$, then $S/4$, and so on down to $S/p$. The sum of these is $S(1-1/p)$, and the second phase sends the same again:

```math
T_{\text{halving}}=2\log_2p\cdot\alpha+2\thinspace\frac{p-1}p\cdot\frac S\beta .
```

On paper this is the best of the three for almost all sizes. Why is the ring still so popular? The ring talks only to neighbours, and one can place neighbours beside each other. In the halving, half of the data goes in the first step to a partner who is far away, and all ranks do this at the same moment. Then many messages want the same cables, and our assumption that they do not disturb each other fails. The simple form also needs a number of ranks that is a power of two.

### Trees

In a **tree**, sums go from the leaves to the root and the result goes back. Each of the two directions has $\log_2p$ levels, so a simple tree needs

```math
T_{\text{tree}}=2\log_2p\left(\alpha+\frac S\beta\right).
```

This is worse than recursive doubling, but it can be improved by **pipelining**. The list is cut into many small pieces, which follow each other through the tree like cars on a road. When the first piece is at the second level, the second one starts. For long lists the time then approaches the time for the transport over a single level, instead of the sum over all levels. NVIDIA's library NCCL uses two such trees at the same time, so that a rank that is an inner node in one tree is a leaf in the other, and all cables are used equally. Hu et al. (2025) describe how the library does this.

The program simulates three methods. The ranks exchange real messages, and the network counts bytes and steps.

```python
import numpy as np

class Network:
    """Ranks exchange messages in rounds. In each round everybody may send one message
    and receive one. A round costs alpha plus the largest message divided by beta."""
    def __init__(self, ranks, alpha=5e-6, beta=50e9):
        self.alpha, self.beta = alpha, beta
        self.sent = np.zeros(ranks)
        self.rounds, self.seconds = 0, 0.0
    def exchange(self, messages):
        """messages: list of (sender, receiver, bytes)"""
        senders = [m[0] for m in messages]
        receivers = [m[1] for m in messages]
        assert len(set(senders)) == len(senders)
        assert len(set(receivers)) == len(receivers)
        for sender, _, size in messages:
            self.sent[sender] += size
        self.rounds += 1
        self.seconds += self.alpha + max(m[2] for m in messages) / self.beta

def ring(data, net):
    p = len(data)
    parts = [np.array_split(d.copy(), p) for d in data]
    for phase in ("reduce-scatter", "all-gather"):
        for t in range(p - 1):
            shift = 0 if phase == "reduce-scatter" else 1
            packets = [(r, (r + 1) % p, (r + shift - t) % p) for r in range(p)]
            copies = [parts[r][c].copy() for r, _, c in packets]
            net.exchange([(r, to, x.nbytes) for (r, to, _), x in zip(packets, copies)])
            for (_, to, c), x in zip(packets, copies):
                parts[to][c] = parts[to][c] + x if shift == 0 else x
    return [np.concatenate(x) for x in parts]

def recursive_doubling(data, net):
    p, values, distance = len(data), [d.copy() for d in data], 1
    while distance < p:
        old = [v.copy() for v in values]
        net.exchange([(r, r ^ distance, old[r].nbytes) for r in range(p)])
        values = [old[r] + old[r ^ distance] for r in range(p)]
        distance *= 2
    return values

def halving_doubling(data, net):
    p, n = len(data), len(data[0])
    values = [d.copy() for d in data]
    ranges = [(0, n)] * p
    distance, history = p // 2, []
    while distance >= 1:
        # Keep one half of the own range, send the other half to the partner.
        old, new = [v.copy() for v in values], []
        for r in range(p):
            low, high = ranges[r]
            middle = (low + high) // 2
            new.append((middle, high) if r & distance else (low, middle))
        width = [8 * (high - low) for low, high in new]
        net.exchange([(r, r ^ distance, width[r ^ distance]) for r in range(p)])
        for r in range(p):
            keep = slice(*new[r])
            values[r][keep] = old[r][keep] + old[r ^ distance][keep]
        history.append((distance, ranges))
        ranges, distance = new, distance // 2
    for distance, larger in reversed(history):
        # Now the finished pieces are exchanged and the ranges grow again.
        old = [v.copy() for v in values]
        net.exchange([(r, r ^ distance, 8 * (ranges[r][1] - ranges[r][0]))
                      for r in range(p)])
        for r in range(p):
            other = slice(*ranges[r ^ distance])
            values[r][other] = old[r ^ distance][other]
        ranges = larger
    return values

methods = [ring, recursive_doubling, halving_doubling]
rng = np.random.default_rng(982)
for p, n in ((8, 1_024), (64, 1_024), (64, 524_288)):
    data = [rng.integers(0, 100, n).astype(float) for _ in range(p)]
    print(f"{p} ranks, {data[0].nbytes / 1e6:.3f} MB each")
    for method in methods:
        net = Network(p)
        result = method(data, net)
        assert all(np.array_equal(x, sum(data)) for x in result)
        print(f"  {method.__name__:19s} rounds {net.rounds:4d}, sent per rank "
              f"{net.sent.max() / data[0].nbytes:6.3f} S, {1e6 * net.seconds:7.1f} us")
```

| Ranks and size of the list | Method | Steps | Bytes sent per rank | Time |
|---|---|---|---|---|
| 8 ranks, 8 KB | ring | 14 | 1.750 S | 70 µs |
| | doubling | 3 | 3 S | 15 µs |
| | halving | 6 | 1.750 S | 30 µs |
| 64 ranks, 8 KB | ring | 126 | 1.969 S | 630 µs |
| | doubling | 6 | 6 S | 31 µs |
| | halving | 12 | 1.969 S | 60 µs |
| 64 ranks, 4.2 MB | ring | 126 | 1.969 S | 795 µs |
| | doubling | 6 | 6 S | 533 µs |
| | halving | 12 | 1.969 S | 225 µs |

For 8 KB, recursive doubling wins, because the messages are so short that only the number of steps counts. They are **latency-bound**. For 4 MB, the bytes begin to count. For very long lists, the ring and the halving approach each other and win: these messages are **bandwidth-bound**.

Where is the border? For the ring, both terms are equal if $2(p-1)\alpha=2\frac{p-1}pS/\beta$. So

```math
S=p\thinspace\alpha\thinspace\beta .
```

With 64 ranks, 5 microseconds and 50 GB/s, this is 16 MB, and with 1,024 ranks 256 MB. The product $\alpha\beta=250$ KB is the amount that flows during one latency. Each of the $p$ pieces should be at least this large.

This explains the **buckets** of data-parallel training. A model has hundreds of parameter tensors, and many are small. If each gradient has its own all-reduce, each pays the complete latency. If they are collected in buckets of some tens of megabytes, the start is paid only a few times (Chapter 75).

The next program compares the formulas of the ring and the simple tree for larger sizes. Its last part is the subject of the next section.

```python
# 3. alpha-beta model: ring vs tree all-reduce time across message sizes and ranks.
alpha, beta = 5e-6, 50e9                                     # 5 us latency, 50 GB/s per rank (400 Gb/s)
def ring(S, p): return 2 * (p - 1) * alpha + 2 * (p - 1) / p * S / beta
def tree(S, p): return 2 * np.log2(p) * alpha + 2 * np.log2(p) * S / beta   # simple binary tree, not bandwidth-optimal
for S in [64e3, 4e6, 256e6, 10e9]:
    for p in [64, 1024]:
        r, t = ring(S, p), tree(S, p)
        print(f"S={S/1e6:8.3f} MB, p={p:5d}: ring {r*1e3:9.3f} ms, tree {t*1e3:9.3f} ms -> {'ring' if r < t else 'tree'}")
# Hierarchical all-reduce: 8 GPUs per node on NVLink (450 GB/s), then a ring over nodes.
S, nodes = 10e9, 128
flat = ring(S, nodes * 8)
hier = (7 / 8) * S / 450e9 + ring(S / 8, nodes) + (7 / 8) * S / 450e9   # reduce-scatter in node, ring of shards, all-gather in node
print(f"10 GB over 1,024 GPUs: flat ring {flat:.2f} s, hierarchical {hier:.2f} s")
```

| Size | Ranks | Ring | Simple tree | Better |
|---|---|---|---|---|
| 64 KB | 64 | 0.63 ms | 0.08 ms | tree |
| 64 KB | 1,024 | 10.2 ms | 0.13 ms | tree |
| 4 MB | 64 | 0.79 ms | 1.02 ms | ring |
| 4 MB | 1,024 | 10.4 ms | 1.70 ms | tree |
| 256 MB | 64 | 10.7 ms | 61.5 ms | ring |
| 256 MB | 1,024 | 20.5 ms | 102.5 ms | ring |
| 10 GB | 64 | 394 ms | 2,400 ms | ring |
| 10 GB | 1,024 | 410 ms | 4,000 ms | ring |

One normally does not choose the method by hand. NCCL estimates the time of its possible methods for the size and the topology and takes the best. Its [documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) discourages users from setting the protocol by hand, except in order to switch one off while looking for an error.

### Using both kinds of road: hierarchical all-reduce

Nora's gradients have $S=2\cdot2\cdot10^9=4$ GB. On eight accelerators in one server, a ring over NVLink needs $2\cdot\frac78\cdot4/450$ s $=15.6$ ms. This hides easily behind a backward pass of 320 ms.

Now there are 128 servers with 1,024 accelerators. Suppose that all ranks form one long ring, server after server. Within a server, the messages use NVLink. But the messages from the last accelerator of one server to the first of the next must go through *one* network card, and all steps wait for this slowest connection. The time is $2\cdot4/50$ s $=160$ ms plus 10 ms for the starts. The other seven cards of each server do nothing. This is the expensive mistake of the first version.

A **hierarchical** all-reduce uses the structure. First, the eight accelerators of each server do a reduce-scatter over NVLink. Accelerator 3 then has the fourth eighth of the sum of its server, a piece of 0.5 GB. Second, all accelerators with the same number do an all-reduce of their pieces across the 128 servers. There are eight such groups, each uses its own network cards, and each lies on its own rail. Third, an all-gather within each server puts the pieces together. The times are

```math
\frac78\cdot\frac4{450}+2\cdot\frac{127}{128}\cdot\frac{0.5}{50}+\frac78\cdot\frac4{450}\ \mathrm s\approx7.8+19.8+7.8=35.4\ \text{ms},
```

plus 1.3 ms for the starts. The network carries only an eighth of the bytes per card. The result is four times faster than the long ring, with the same hardware.

One can reach the same with eight rings at the same time. Each carries an eighth of the data and crosses from server to server at a different accelerator. Then all eight cards work, and each carries $2\cdot0.5$ GB. This is a good picture of what a library does when it knows the topology. If it does not know it, for example because a virtual machine hides which card is near which accelerator, it may fall back to something worse. So check what the library has found. NCCL reports its detection of the topology with the settings `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=GRAPH`.

The program above does this calculation for 10 GB: 0.41 s with a flat ring and 0.09 s with the hierarchy. (In earlier editions of this chapter the local phases were counted twice, which gave 0.13 s. One reduce-scatter moves $\frac78S$ and not $2\cdot\frac78S$.)

A switch can also do additions. NVIDIA calls this SHARP, on the network as well as in the NVSwitches. Each rank then sends its $S$ bytes once and receives the sum once, instead of sending almost $2S$. In the best case this halves the time of long messages.

### Communication formulas need a direction convention

In a ring all-reduce, each rank *sends* $2(p-1)S/p$ bytes, and it *receives* the same amount. If $\beta$ is the speed in one direction, we divide the sent bytes by it, since sending and receiving happen at the same time. A monitoring program that adds both directions shows twice the bytes. And a data sheet that says “900 GB/s” for NVLink adds both directions too. Whoever divides the sent bytes by 900 gets half of the true time. Whoever divides sent plus received bytes by 450 gets twice the time. Neither error appears in any program. It appears only when the measurement does not fit.

A third convention is used by the tests of NCCL. They print a **bus bandwidth**. For an all-reduce of size $S$ in the time $t$, it is

```math
B_{\text{bus}}=2\thinspace\frac{p-1}p\cdot\frac St .
```

This is the number of bytes that each rank sends per second in a method such as the ring. It can be compared directly with the hardware, whatever $p$ is. For example, 4 GB on eight accelerators in 17 ms are $S/t=235$ GB/s, but the bus bandwidth is $1.75\cdot235=412$ GB/s. This is 92 percent of the 450 GB/s and thus a healthy result. The [description of the tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) gives the factors for each collective.

### All-to-all and mixtures of experts

Let each of $p$ ranks have $S$ bytes, a piece of $S/p$ for each rank. One piece stays at home. So each rank sends

```math
\frac{p-1}p\thinspace S\qquad\text{and}\qquad T\approx(p-1)\thinspace\alpha+\frac{p-1}p\cdot\frac S\beta ,
```

if it sends the pieces one after the other. There is no addition on the way, so there is also no hierarchical trick that reduces the bytes. What is meant for another server must cross the network completely.

Take 64 ranks in 8 servers with $S=512$ MB. Each piece has 8 MB. Of the 64 partners of a rank, 56 are in other servers. So 448 MB go through the network card, which takes 9.0 ms. If all 64 ranks were in one NVLink domain, 504 MB would go over NVLink in 1.1 ms. Now you see why large NVLink domains are praised for mixtures of experts.

There is a second problem. The pieces are equal only if all experts are equally popular. Suppose that one rank holds an expert that gets twice as many tokens as the average. This rank must *receive* twice as much: 896 MB in 18 ms. All others are finished after 9 ms and wait. An all-to-all is as slow as its most loaded rank. The remedies lie partly in the model: a term in the loss that rewards even use, limits for the number of tokens per expert, or a different placement of the popular experts (Chapters 20 and 42).

**Practice.** (a) An all-reduce of 100 MB runs over 16 ranks with $\alpha=5$ microseconds and $\beta=50$ GB/s. Compare the ring, recursive doubling and halving. (b) A test prints a bus bandwidth of 40 GB/s for an all-reduce of 1 GB on 4 ranks. How long did it take?

**Solutions.** (a) Ring: $30\cdot5$ µs $+\frac{30}{16}\cdot2$ ms $=0.15+3.75=3.9$ ms. Doubling: $4\cdot(0.005+2)=8.0$ ms. Halving: $0.04+3.75=3.8$ ms. (b) $S/t=40/1.5=26.7$ GB/s, so $t=37.5$ ms.

## Fat trees, rails and equal-cost paths

### Building a network from small switches

No switch has 1,000 ports with full speed for all of our cards, or if one exists, it does not have 100,000. So a large network is built from many small switches. Think of a tree. The servers are the leaves, and the root connects everything. The problem of a simple tree is its trunk. If half of the servers want to talk to the other half, all the traffic goes through the root. Its branches must be thicker, the closer they are to the root. This is a **fat tree**. Al-Fares, Loukissas and Vahdat (2008) showed how to build it from equal, cheap switches, by using many thin branches in parallel instead of one thick one.

Let each switch have $k$ ports. An **edge switch** uses half of its ports, $k/2$, for servers below and the other half for connections upwards. Thus as much can go up as comes from below. A group of $k/2$ edge switches and $k/2$ **aggregation switches** above them forms a **pod**. In a pod, each edge switch is connected with each aggregation switch. Each aggregation switch again has $k/2$ ports that lead upwards, to the **core switches**. Each core switch has one connection to every pod, so with $k$ ports there are $k$ pods.

Now count. A pod has $\frac k2\cdot\frac k2=k^2/4$ servers (more exactly: connections for network cards). With $k$ pods, this is $k^3/4$. Each pod has $k$ switches, so $k^2$ in total. And the $k^2/4$ connections that leave each pod upwards need $k^2/4$ core switches. Together there are $\frac54k^2$ switches. Try the smallest interesting case, $k=4$: 4 pods with 4 servers each, 16 servers, and $16+4=20$ switches. With $k=64$, we get 65,536 connections and 5,120 switches.

Cut the network into two halves with equally many servers. The **bisection bandwidth** is the traffic that can cross the cut. In the fat tree, all $k^3/8$ cards of one half can send to the other half at full speed. One says that it has **full bisection bandwidth**, or that it is non-blocking.

### Oversubscription

Many switches and cables are expensive. So one often saves in the upper levels. If a switch has 48 connections down and only 16 up, then the servers can send three times more than the way up can carry. This is an **oversubscription** of 3:1. If only a few talk, nobody notices. If all want to leave the group at the same time, each gets a third: 16.7 instead of 50 GB/s.

This gives the scaling of a job a typical shape. As long as the job fits into one group, everything is fast. At the moment when it becomes larger, the collectives suddenly need three times as long. If a measurement shows such a step at 256 or 512 accelerators, ask for the plan of the network before you search in the program.

### Many equal paths and a throw of dice

Between two edge switches of a fat tree there are many equally long paths. Which one should a message take? The simplest method is called **ECMP**, equal-cost multipath. The switch calculates a **hash**, a kind of random number, from the addresses in the header of the packet, and this number selects the path. All packets of one connection have the same addresses, so they take the same path and arrive in the correct order. For the web, with a million small connections, this works well. By chance, the paths get nearly the same load.

In training there are few connections, but each is huge. One calls them **elephant flows**. All start at the same moment, and the collective is finished only when the last one is finished. Let 64 flows each choose one of 64 paths at random. A given path is missed by one flow with probability $1-\frac1{64}$, and by all with $(1-\frac1{64})^{64}=0.365$. So more than a third of the paths stay empty. In general,

```math
\left(1-\frac1n\right)^n\to\frac1e\approx0.368 ,
```

and at most about 63.2 percent of the paths are used. And the busiest path? The number of flows on a path is nearly Poisson-distributed with mean 1. The probability of at least 4 flows is $1-e^{-1}(1+1+\frac12+\frac16)=0.019$. With 64 paths we expect $64\cdot0.019=1.2$ of such paths. For at least 5 flows, it is 0.23. So usually the busiest path carries 4 flows. Each of these gets a quarter of the speed, and all others wait for them. For very many paths, the maximum grows slowly, like $\ln n/\ln\ln n$. For realistic $n$, this formula is too small (2.9 for $n=64$), so simulate instead.

```python
import numpy as np

# Lab 98.B: fat-tree arithmetic, and elephant flows hashed onto equal-cost paths.
for r98b_k in (32, 64, 128):
    print(f"three-tier fat tree of {r98b_k}-port switches: {r98b_k**3//4:7d} hosts, {5*r98b_k**2//4:6d} switches, "
          f"full bisection {r98b_k**3//8:6d} host-links")

r98b_rng = np.random.default_rng(9811)
for r98b_n in (8, 64, 512):
    loads = np.array([np.bincount(r98b_rng.integers(0, r98b_n, r98b_n), minlength=r98b_n) for _ in range(2000)])
    used = (loads > 0).mean()
    mx = loads.max(axis=1).mean()
    print(f"{r98b_n:3d} flows on {r98b_n:3d} paths by hashing: {100*used:4.1f}% of paths used (limit 63.2%), "
          f"mean busiest path carries {mx:.2f} flows -> collective takes {mx:.2f}x the ideal time; "
          f"spraying or adaptive routing approach 1.00x")
```

| Flows and paths | Paths used | Flows on the busiest path |
|---|---|---|
| 8 | 65.8 % | 2.59 |
| 64 | 63.6 % | 3.96 |
| 512 | 63.3 % | 5.15 |

A network that was bought with full bisection bandwidth can thus run a collective four times slower than calculated, without any defect. The first lines of the output show the sizes of fat trees with 32, 64 and 128 ports: 8,192, 65,536 and 524,288 connections.

### How to spread the load

If the flows are too large, cut them. In RDMA, a connection is called a **queue pair**. If two cards use 16 queue pairs instead of one, there are 16 smaller flows that choose their paths independently. The extremes average out:

```python
import math
import numpy as np

rng = np.random.default_rng(983)

def busiest(flows, paths, pieces, trials=2000):
    """Mean load of the fullest path when each flow is cut into pieces, and every
    piece chooses a path at random. A load of 1 is the perfectly even one."""
    choice = rng.integers(0, paths, (trials, flows * pieces))
    loads = [np.bincount(c, minlength=paths).max() for c in choice]
    return np.mean(loads) / pieces * paths / flows

print("64 flows over 64 paths")
for pieces in (1, 4, 16, 64):
    print(f"  {pieces:3d} pieces per flow: fullest path {busiest(64, 64, pieces):.2f} "
          f"times the even load")
n = 64
used = [len(set(rng.integers(0, n, n))) / n for _ in range(4000)]
print(f"paths used: {np.mean(used):.3f}, formula {1 - (1 - 1 / n) ** n:.3f}, "
      f"limit {1 - 1 / math.e:.3f}")
```

| Pieces per flow | Load of the fullest path, compared with the even load |
|---|---|
| 1 | 4.0 |
| 4 | 2.4 |
| 16 | 1.6 |
| 64 | 1.3 |

The logical end is **packet spraying**: each single packet takes another path. Then the paths are almost even, but the packets arrive in the wrong order, and the receiving card must be able to handle this. In **adaptive routing**, the switch looks at its queues and sends the next packet to where there is space. Another way is to plan the paths, since the pattern of a collective is known in advance.

Meta describes in a [report on its RoCE clusters](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/) (Gangidi et al., 2024) that normal ECMP performed poorly for training. More queue pairs, together with switches that include their number in the hash, improved the all-reduce by up to 40 percent. Alibaba (Qian et al., 2024) reduced the number of levels to two and connected each server with two switches, so that there are fewer places where dice are thrown, and the failure of one switch does not stop a server. McClure et al. (2025) compared many methods and found that spraying packets is better than spreading whole flows or parts of flows.

### When too much arrives at once

Suppose that 16 cards send to the same card at the same moment. This is called **incast**. The switch can pass on only a sixteenth of what arrives. The rest waits in its buffer, and after some microseconds the buffer is full. Normal Ethernet then throws packets away, and the sender must repeat them. Early RDMA cards handled losses badly. So RoCE networks usually use **priority flow control**: a full switch tells the one before it to stop. This avoids the loss, but the stop can spread backwards, and flows that have nothing to do with the jam have to stand still too. It is like a traffic jam that blocks a crossing.

Better is to slow down early. The switch marks packets when its queue grows (**explicit congestion notification**), and the senders reduce their speed. Or the receiver gives permissions, and nobody sends without one. The report of Meta is instructive here: when the company adapted the usual control method to its 400 Gb/s networks, the performance became worse at first, and errors in the firmware of the cards appeared. So it turned the method off there. The receivers now control the flow with small messages of the collective library. The standard **Ultra Ethernet** (first version in June 2025) contains a transport protocol that was designed for such traffic (Hoefler et al., 2025).

A good collective avoids the problem by its pattern. In a ring, each rank receives from exactly one other. In an all-to-all, one arranges the steps so that in step $t$, rank $r$ sends to rank $r+t$. Then everybody receives one message at a time.

**Practice.** (a) A two-level network has edge switches with 64 ports, of which 48 go to servers. What is the oversubscription, and how fast can each card with 50 GB/s send if all send out of their group? (b) How many of 8 paths does one expect to be used by 8 random flows?

**Solutions.** (a) $48:16=3:1$, so 16.7 GB/s. (b) $8\cdot(1-(7/8)^8)=8\cdot0.656=5.3$.

## When communication hides, and why scaling collapses

### How much work must each machine have?

In data-parallel training, each group of accelerators that holds one complete copy of the model is a **replica**. A replica calculates the gradients for its own examples. Then all replicas exchange them with an all-reduce. The backward pass goes from the last layer to the first, so the first gradients are ready early, and their exchange can run while the calculation continues. When is there enough calculation to hide the exchange?

Let the model have $P$ parameters. A replica consists of $t$ accelerators, which have divided the matrices among themselves by tensor parallelism. The replica processes $b$ tokens per step. In a training with BF16, each accelerator holds the gradients of $P/t$ parameters, which are $2P/t$ bytes. It exchanges them with the corresponding accelerators of the other replicas in a ring. For many replicas it sends about twice this amount, $4P/t$ bytes. With the speed $\beta$, this takes $4P/(t\beta)$ seconds.

The backward pass costs 4 operations per parameter and token, so $4Pb/t$ for each accelerator. With an effective speed of $F$ operations per second, it takes $4Pb/(tF)$ seconds. (The whole step costs $6Pb/t$, and the backward pass is two thirds of it.) The exchange is hidden if it is not longer:

```math
\frac{4P}{t\thinspace\beta}\le\frac{4Pb}{t\thinspace F}\qquad\Longleftrightarrow\qquad b\ge\frac F\beta .
```

$P$ and $t$ have cancelled. **Each replica must process at least $F/\beta$ tokens per step.** With $F=4\cdot10^{14}$ operations per second and $\beta=50$ GB/s, this is 8,000 tokens. Behind an oversubscription of 3:1, $\beta$ is only a third, and we need 24,000. A larger model has more gradients, but also more calculation in the same proportion.

Where do the units go? Operations per second divided by bytes per second gives operations per byte. A token brings 4 operations per parameter, and each parameter costs 4 bytes of traffic. So one token brings one operation for each byte that is sent. $F/\beta$ is a ridge point again, this time of the network.

If the condition is not met, the formula also shows the ways out. We can raise $b$: larger batches, as long as they still help the learning (Chapter 75), or fewer and larger replicas. We can raise $\beta$: keep the heavy exchanges on fast connections, or avoid the collisions of the last section. And we can send fewer bytes: gradients in a shorter format, compressed gradients, or an exchange only after many local steps. In DiLoCo (Douillard et al., 2023), eight workers communicated 500 times less and reached the same quality as fully synchronous training in the tests of the authors.

### The same rule for a server with eight copies

Nora's model is small, so each accelerator is a complete replica, $t=1$. It has 16,000 tokens. With a flat ring this is enough for the full speed, 8,000, but not behind the oversubscription, 24,000. The exchange takes 480 ms plus 10 ms for the starts, the backward pass only 320. So 170 ms are exposed. This is what the team saw.

With the hierarchical method, the eight accelerators of a server first add their gradients among themselves, and each card carries only an eighth. So the condition becomes eight times easier: $b\ge F/(8\beta)$ per accelerator, which is 1,000 tokens, or 3,000 behind the oversubscription. In both cases the rule says the same for a complete server: 8,000 tokens per *server* at full speed. For $t=8$ the server is one replica, and for $t=1$ it contains eight. What counts is how many tokens stand behind one set of network cards. If somebody gives you such a rule in an interview, ask which method and which group it assumes.

### Sharded weights

If the weights do not fit, they are divided among the accelerators (FSDP or ZeRO stage 3, Chapter 41). Before a layer calculates, its weights are gathered with an all-gather, in the forward pass and again in the backward pass. After the backward pass of the layer, the gradients are added and divided with a reduce-scatter. Each of these three sends about $2P/t$ bytes. Together this is $6P/t$, one and a half times the $4P/t$ of the all-reduce.

Do we therefore need one and a half times as many tokens? If each exchange may hide only in its own phase, then no. The forward pass has $2P/t$ bytes behind $2Pb/t$ operations. The backward pass has $4P/t$ bytes behind $4Pb/t$ operations. Both give $b\ge F/\beta$ again. The additional traffic is hidden by the forward pass, which the all-reduce cannot use, since no gradient is ready then. (One often reads the factor 1.5. It compares both methods with the time of the *complete* step. Then the all-reduce would need only $\frac23F/\beta$.) In reality sharding is still more fragile. The weights must arrive *before* the layer starts, each layer has several small exchanges with their own latency, and with accumulation over several small batches, the gathering is repeated for each of them, while the all-reduce happens only once.

A good compromise is to divide the weights only within a small group with fast connections, and to exchange only gradients between the groups. This is called **hybrid sharding**.

### Laboratory: from 64 to 1,024 accelerators

**Laboratory.** The model has 200 billion parameters, with a tensor parallelism of 8. The effective speed is 400 TFLOP/s per accelerator, the network has 50 GB/s in pods of 256 accelerators and a third of it between pods. A step has one million tokens in total, however many accelerators there are. A message costs 10 microseconds, and the calculation times vary by 2 percent. The program compares the full sharding, the hybrid sharding, and a four times larger batch.

```python
# Lab 98.A: when data-parallel communication hides behind compute, and the 64 -> 1,024 GPU scaling collapse.
R98A_P, R98A_L, R98A_TP = 2.0e11, 100, 8          # parameters, layers, tensor parallelism inside a node
R98A_F = 4.0e14                                   # effective FLOP/s per GPU
R98A_BW, R98A_POD, R98A_OVERSUB = 50e9, 256, 3.0  # per-GPU network bytes/s, GPUs per full-bandwidth pod, upper-tier oversubscription
R98A_ALPHA = 10e-6                                # per-message latency (s)

def r98a_step(n_gpus, batch_tokens, mode='fsdp', jitter=0.02):
    n_dp = n_gpus//R98A_TP
    t_comp = 6*R98A_P*batch_tokens/(n_gpus*R98A_F)
    shard_bytes = 2*R98A_P/R98A_TP                # BF16 parameters (or gradients) held per tensor-parallel rank
    bw = R98A_BW if n_gpus <= R98A_POD else R98A_BW/R98A_OVERSUB
    if mode == 'fsdp':        # all-gather (forward), all-gather (backward), reduce-scatter: 3 passes over the shard
        volume, msgs = 3*shard_bytes*(n_dp - 1)/n_dp, 3*R98A_L
        t_comm = volume/bw + msgs*2*np.log2(max(n_dp, 2))*R98A_ALPHA
    else:                     # hybrid sharding: shard inside a pod at full bandwidth, all-reduce gradients across pods
        n_in = min(n_dp, R98A_POD//R98A_TP); n_out = max(n_dp//n_in, 1)
        t_in = 3*shard_bytes*(n_in - 1)/n_in/R98A_BW
        t_out = 2*(shard_bytes/n_in)*(n_out - 1)/n_out/bw if n_out > 1 else 0.0
        t_comm = t_in + t_out + 3*R98A_L*2*np.log2(max(n_in, 2))*R98A_ALPHA
    exposed = max(0.0, t_comm - t_comp)            # communication overlapped with compute where possible
    straggle = t_comp*jitter*np.sqrt(2*np.log(n_gpus))   # expected maximum of per-GPU jitter in a synchronous step
    return t_comp + exposed + straggle, t_comp, t_comm

R98A_B = 1_000_000                                # fixed global batch (tokens)
r98a_base = R98A_B/r98a_step(64, R98A_B)[0]
for r98a_mode, r98a_batch in (('fsdp', R98A_B), ('hybrid', R98A_B), ('hybrid', 4*R98A_B)):
    r98a_ref = r98a_batch/r98a_step(64, r98a_batch, r98a_mode)[0]
    print(f"{r98a_mode:6s}, global batch {r98a_batch/1e6:.0f}M tokens")
    for r98a_n in (64, 256, 1024):
        r98a_t, r98a_c, r98a_m = r98a_step(r98a_n, r98a_batch, r98a_mode)
        print(f"  {r98a_n:5d} GPUs: compute {r98a_c:6.2f} s, communication {r98a_m:6.2f} s, step {r98a_t:6.2f} s, "
              f"throughput x{r98a_batch/r98a_t/r98a_base:5.2f} vs 64 GPUs at 1M (ideal x{r98a_n/64*1:.0f}), "
              f"tokens per replica {r98a_batch/(r98a_n//R98A_TP):8.0f}")
print(f"overlap condition for a ring all-reduce of BF16 gradients: tokens per replica >= F/BW = {R98A_F/R98A_BW:.0f} "
      f"(full bandwidth) or {R98A_F/(R98A_BW/R98A_OVERSUB):.0f} (oversubscribed)")
```

| Method and batch | Accelerators | Calculation | Communication | Step | Throughput (ideal) |
|---|---|---|---|---|---|
| Full sharding, 1 million | 64 | 46.9 s | 2.6 s | 49.6 s | 1 |
| | 256 | 11.7 s | 2.9 s | 12.5 s | 3.97 (4) |
| | 1,024 | 2.9 s | 9.0 s | 9.2 s | 5.39 (16) |
| Hybrid, 1 million | 1,024 | 2.9 s | 3.1 s | 3.3 s | 15.05 (16) |
| Hybrid, 4 million | 1,024 | 11.7 s | 3.1 s | 12.6 s | 15.75 (16) |

With full sharding, sixteen times as many accelerators give only 5.39 times the throughput. Each replica has 7,812 tokens, and 24,000 would be needed over the slow connections. The ratio of the two is 3.07, and so is the ratio between communication and calculation, $8.97/2.93=3.06$. Our small formula and the program agree. The hybrid method keeps the weights inside the pods and reaches 15.05. The larger batch gives 15.75, but costs four times as many tokens per step, and this is useful only below the critical batch size (Chapter 75).

The model is coarse. It assumes perfect overlap up to the complete calculation time, a fixed cost per message, and a normal distribution for the variation of the times. Its value lies in the threshold and in the effect of the topology, not in the decimals.

### Strong and weak scaling

There are two different questions about scaling. In **weak scaling**, each accelerator keeps its amount of work, and the total grows. Nora's table was of this kind: 16,000 tokens for each. The ratio between communication and calculation hardly changes, so the efficiency stays high. In **strong scaling**, the total work is fixed and divided among more and more accelerators. The calculation of each becomes shorter, but the bytes of the gradients remain the same. At some point, $b$ falls below the threshold.

For Nora's model with 1,024,000 tokens in total and the hierarchical method, the program at the end of the chapter gives:

| Accelerators | Tokens for each | Calculation | All-reduce | Step | Speed-up |
|---|---|---|---|---|---|
| 64 | 16,000 | 480 ms | 33 ms | 502 ms | 61 |
| 256 | 4,000 | 120 ms | 35 ms | 127 ms | 242 |
| 512 | 2,000 | 60 ms | 36 ms | 64 ms | 483 |
| 1,024 | 1,000 | 30 ms | 37 ms | 49 ms | 631 |

Up to 512, nearly everything is fine. From 512 to 1,024 the speed grows only by a factor of 1.3 instead of 2. At 1,000 tokens we are exactly at the threshold of the bandwidth. The local phases over NVLink and the starts of the messages come on top, so 17 ms are exposed.

Amdahl's law belongs to strong scaling. If a share $f$ of the work of one machine can be divided and the rest cannot, then $N$ machines are $1/((1-f)+f/N)$ times faster. With 1 percent that cannot be divided, 1,024 machines reach only a factor of 91. For weak scaling the picture is friendlier. Let a parallel step on $N$ machines contain a share $g$ of divided work. One machine would need $(1-g)+gN$ times as long for the same work. This is **Gustafson's law**. With $g=0.99$ and $N=1{,}024$ the factor is 1,014. Both laws are correct. They answer different questions, so a scaling curve without the words “fixed total work” or “fixed work per machine” cannot be judged. And weak scaling of the throughput is not yet progress. What counts at the end is the time until the model reaches the wanted quality, and larger batches give less progress per token above a certain size.

### Stragglers: the maximum of many random times

In a synchronous step, all wait for the slowest. A machine that is slower than the others is called a **straggler**. Even when all machines are healthy, their times vary a little. How long is the *largest* of $N$ random times?

Let the times be normally distributed with mean $\mu$ and standard deviation $\sigma$. For one machine, the probability of being more than $x$ standard deviations above the mean is $q(x)$. Among $N$ machines, we expect $N\thinspace q(x)$ such cases. The largest value lies about where this number is 1. For large $x$, $q(x)$ falls roughly like $e^{-x^2/2}$. Setting $Ne^{-x^2/2}=1$ gives

```math
x\approx\sqrt{2\ln N},\qquad T_{\text{step}}\approx\mu+\sigma\sqrt{2\ln N}.
```

The estimate is a little too large, because we have neglected a factor in $q$. The next program calculates the exact mean of the maximum. It uses that the largest value lies below $x$ exactly if all $N$ values lie below $x$. This has the probability $\Phi(x)^N$, where $\Phi$ is the distribution function of the normal distribution.

```python
import numpy as np
from scipy.stats import norm

def expected_max(n):
    """Mean of the largest of n standard normal numbers, by numerical integration."""
    x = np.linspace(-8, 12, 200_001)
    # E[max] = integral over positive x of P(max > x) minus that of P(max < x) below 0.
    below = np.exp(n * norm.logcdf(x))
    dx = x[1] - x[0]
    return abs((1 - below)[x > 0].sum() - below[x < 0].sum()) * dx

print("workers   mean of the largest   sqrt(2 ln n)   chance of a slow worker")
for n in (1, 8, 64, 1024, 16384):
    print(f"{n:7d} {expected_max(n):18.2f} {np.sqrt(2 * np.log(n)):14.2f} "
          f"{1 - 0.999 ** n:22.1%}")
```

| Machines | Mean of the largest, in σ | $\sqrt{2\ln N}$ | A step is delayed if each machine is slow in 1 of 1,000 steps |
|---|---|---|---|
| 8 | 1.42 | 2.04 | 0.8 % |
| 64 | 2.34 | 2.88 | 6.2 % |
| 1,024 | 3.25 | 3.72 | 64.1 % |
| 16,384 | 3.97 | 4.41 | 100 % |

For Nora's step with 480 ms and a variation of 2 percent, $\sigma=9.6$ ms. On 1,024 accelerators the waiting is $3.25\cdot9.6=31$ ms. So the step takes 511 ms, although the average machine needs 480. The normal variation grows very slowly with $N$. The last column is more dangerous. Rare large delays, which nobody notices on one machine, hit most of the steps of a large job. If each such delay takes 200 ms, the mean step becomes longer by about 128 ms. Therefore large jobs need clean machines: no other programs on the CPUs, no garbage collection of Python at random moments, no hot chips.

Lin et al. (2025) analysed five months of training jobs at ByteDance. Their abstract states that stragglers are not always caused by hardware failures, but can come from several complex factors. So look at the data before you replace the hardware.

**Practice.** (a) An accelerator reaches 800 TFLOP/s and has 100 GB/s of network. How many tokens per replica hide the all-reduce? (b) A job has $\mu=300$ ms and $\sigma=6$ ms on 64 machines. How long is a step? (c) One tenth of a program cannot be parallelized. What is the highest speed-up?

**Solutions.** (a) $8\cdot10^{14}/10^{11}=8{,}000$. A faster chip needs a faster network, or everything stays as it was. (b) $300+2.34\cdot6=314$ ms. (c) 10, with any number of machines.

## Worked diagnosis: a 200-billion-parameter model that scales 2.5 times from 64 to 1,024 GPUs

**Situation.** A training runs well on 64 GPUs. On 1,024 GPUs, sixteen times as many, the throughput is only 2.5 times higher. What do you do? This question is asked in many forms, and it tests whether the candidate measures before guessing.

**First clarify.** Is the total batch the same (strong scaling) or the batch per GPU (weak scaling)? How are the weights divided? Which network connects the machines, and where does a pod end? Suppose that the answers are: the total batch is one million tokens, the weights are sharded over all GPUs, each server of eight uses tensor parallelism, and a pod has 256 GPUs with an oversubscription of 3:1 above.

**Calculate before looking.** With 64 GPUs there are 8 replicas with 125,000 tokens each. With 1,024 there are 128 with 7,800. The threshold is 8,000 inside a pod and 24,000 between pods. So we expect that the communication is hidden at 64 and exposed at 1,024. The laboratory above says a factor of 5.4 for this case. The measured 2.5 is *worse* than this. So there must be at least one further cause. This is a useful conclusion: without the calculation, one would have been satisfied with the first explanation.

**Possible causes.** The calculation per GPU has become 16 times shorter, but the gradients are as large as before. The job now crosses the slow upper level of the network, and with weights that are sharded over all GPUs, each layer has to gather its weights over these connections. The pieces per layer have become smaller, so the latency counts. There are 16 times as many machines, and thus more stragglers. Collisions of flows can halve the speed of the network. If pipeline parallelism is used, each pipeline has fewer pieces of the batch, and the empty times at the beginning and end, the **pipeline bubble**, weigh more. And 16 times as many readers ask the storage for data.

**Measure.** For each rank, record when it calculates, when it enters each collective and when it leaves. If all enter together and leave late, the network or the collective is slow. If one enters late, look at this machine. Run the test of NCCL on exactly the same machines with the same sizes. It tells what the network can do without the model. Look at the clocks and temperatures of all chips, and at the waiting times of the data loaders. Repeat the job with 128, 256 and 512 GPUs. If the efficiency breaks down exactly between 256 and 512, the end of the pod is the main suspect.

Suppose that we find: a step takes 19.8 s, of which 2.9 s are calculation. The collectives between pods run at 7.6 instead of 16.7 GB/s. The arrivals differ by only 0.1 s. Then the stragglers are innocent. The network between the pods delivers less than half of its already reduced speed, which points to colliding flows. At 7.6 GB/s the threshold rises to 52,600 tokens. The communication takes $2.93\cdot52{,}600/7{,}812=19.7$ s, and the step about as long. The throughput is $49.6/19.8=2.5$ times that of 64 GPUs. Now the numbers fit together.

**Repair.** The largest effect comes first. Keep the exchange of the weights inside the pods with hybrid sharding, and send only gradients between them. In the laboratory this gives 15 instead of 5.4. Spread the remaining traffic over more queue pairs, or use adaptive routing. Give the job complete servers and pods, and number the ranks in the order of the network. Use pipeline parallelism over a few neighbouring servers if the replicas should contain more GPUs, since then fewer replicas share the million tokens and each has more of them. Increase the total batch only if it is below the critical size, because otherwise the additional tokens bring little. Choose buckets of a size for which the latency does not matter. Replace machines that are always late.

**Check.** Predict the new step before the change, for example 3.3 s. Measure again at several sizes, and change one thing at a time. If the prediction is wrong, the explanation was wrong too, even if the step has become faster.

## Power, clocks and the cost of a unit of work

### Why a slower clock saves so much

A chip consists of billions of tiny switches. Each time a switch changes, a small amount of charge is moved, and this costs energy. The energy for one change is proportional to $V^2$, where $V$ is the electric voltage. The number of changes per second is proportional to the clock frequency $f$. So this **dynamic power** is proportional to $fV^2$.

A fast clock needs a higher voltage, because the switches must be finished earlier. In the usual working range, $V$ grows roughly in proportion to $f$. Then the dynamic power grows like $f\cdot f^2=f^3$. In addition there is a **static power**, which flows all the time, for example for the memory and through switches that are never completely closed. Let $f=1$ be the full clock. We write

```math
P(f)=P_s+(P_{\max}-P_s)\thinspace f^3 .
```

With $P_s=100$ W and $P_{\max}=700$ W (the 100 W are an assumption), how fast may the chip run with a limit of 400 W? We need $600f^3=300$, so $f=0.5^{1/3}=0.79$. The power falls by 43 percent, but the clock only by 21. Such a limit is called a **power cap**. The chip then chooses its clock itself.

### What the cap costs depends on the roofline

A compute-bound kernel becomes slower in proportion to the clock, so it keeps 79 percent of its speed. A memory-bound kernel waits for the memory, whose speed does not depend on the clock of the arithmetic. It loses nothing, until the clock is so low that the arithmetic becomes the limit. This has two consequences.

If a building has a fixed amount of electric power, as is increasingly the case, then the number of accelerators is not fixed. With 10 MW one can run 14,285 chips with 700 W or 25,000 with 400 W (counting only the chips). For memory-bound work, the 25,000 do 1.75 times as much. For compute-bound work, they do $25{,}000\cdot0.79=19{,}840$ units instead of 14,285, still 1.39 times as much. But one must buy 10,715 additional chips.

If, on the other hand, the price of the chips is the main cost, then an expensive chip should not run slowly. Let $c$ be the cost of owning one accelerator for an hour, $P$ its power in kW, and $c_{\text{energy}}$ the price of one kWh. The building needs additional power for cooling and losses. The factor for this is the **PUE** (power usage effectiveness), for example 1.3. Then

```math
\text{cost per unit of work}=\frac{c+P\cdot\mathrm{PUE}\cdot c_{\text{energy}}}{\text{speed}} .
```

With the assumptions $c=1.30$ dollars and 0.08 dollars per kWh, a chip at 700 W costs $1.30+0.7\cdot1.3\cdot0.08=1.373$ dollars per hour. The energy is only 5 percent of it. The program compares four caps.

```python
# Lab 98.C: power caps. Dynamic power ~ f^3 (voltage tracks frequency); compute-bound work slows with f, memory-bound barely.
R98C_PMAX, R98C_PSTATIC = 700.0, 100.0            # watts at full clock; static and uncore power
def r98c_clock(cap):                                # relative clock at a power cap, clamped to [0.4, 1]
    return float(np.clip(((cap - R98C_PSTATIC)/(R98C_PMAX - R98C_PSTATIC))**(1/3), 0.4, 1.0))
def r98c_speed(cap, kind):
    f = r98c_clock(cap)
    if kind == 'compute-bound': return f
    t_mem, t_comp = 1.0, 0.35/f                     # memory-bound: compute is 35% of memory time at full clock
    return 1.0/max(t_mem, t_comp)

R98C_FACILITY = 10e6                                 # watts available for accelerators
R98C_CAPEX, R98C_PRICE, R98C_PUE = 1.30, 0.08, 1.3  # $/GPU-hour (amortized hardware and network), $/kWh, PUE
for r98c_kind in ('compute-bound', 'memory-bound'):
    print(r98c_kind)
    for r98c_cap in (700, 550, 400, 300):
        sp = r98c_speed(r98c_cap, r98c_kind)
        n = int(R98C_FACILITY/r98c_cap)
        cost = (R98C_CAPEX + r98c_cap/1000*R98C_PUE*R98C_PRICE)/sp
        print(f"  cap {r98c_cap} W: clock {r98c_clock(r98c_cap):.2f}, speed {sp:.2f}; {n:6d} GPUs in 10 MW give "
              f"{n*sp/1000:6.2f}k GPU-equivalents; cost per unit of work ${cost:.3f} per GPU-hour-equivalent")
```

| Cap | Clock | Compute-bound: work in 10 MW | Dollars per unit | Memory-bound: work in 10 MW | Dollars per unit |
|---|---|---|---|---|---|
| 700 W | 1.00 | 14,290 | 1.373 | 14,290 | 1.373 |
| 550 W | 0.91 | 16,520 | 1.494 | 18,180 | 1.357 |
| 400 W | 0.79 | 19,840 | 1.690 | 25,000 | 1.342 |
| 300 W | 0.69 | 23,110 | 1.920 | 33,330 | 1.331 |

For compute-bound work, each cap makes the unit more expensive, although it saves energy. For memory-bound work, the cap costs nothing and saves a little.

### Which clock is best?

Let us ask more precisely for compute-bound work. A unit of work takes the time $1/f$. Its energy is proportional to

```math
E(f)=\frac{P_s+P_df^3}f=\frac{P_s}f+P_df^2,\qquad P_d=P_{\max}-P_s .
```

If the clock is slow, the static power flows for a long time. If it is fast, the dynamic part explodes. The derivative $-P_s/f^2+2P_df$ is zero at $f^3=P_s/(2P_d)$. With our numbers, $f=(100/1{,}200)^{1/3}=0.44$. So the chip needs the least *energy* per unit of work at less than half of its clock.

Now include the price of the chip. The 1.30 dollars per hour would buy $1.30/(0.08\cdot1.3)=12.5$ kW of electric power for the same hour. So in the formula, $P_s$ is replaced by $100+12{,}500$ W, and the best clock would be $(12{,}600/1{,}200)^{1/3}=2.2$. This is above the maximum, so the chip runs at full speed. The owner of the chips and the owner of the power station give different answers, and both have calculated correctly.

Our model is simple. Real chips switch on and off in a complicated way, and memory needs power too. Measurements show that one has to look closely. POLCA (Patel et al., 2023) found that inference clusters have a large reserve for more machines than the nominal power allows. Ma et al. (2026) report for an H200 that decoding often uses less than half of the 700 W anyway, so a cap does nothing there. Fixing a lower clock directly saved up to 32 percent of the energy for decoding, with little loss of speed. So a cap that never becomes active saves nothing.

**Practice.** (a) Which clock does a cap of 550 W allow in the model? (b) A step takes 480 ms at 700 W and processes 16,000 tokens. How much energy does one million tokens need, and what does it cost with a PUE of 1.3 and 0.08 dollars per kWh?

**Solutions.** (a) $(450/600)^{1/3}=0.91$, for 79 percent of the full power. (b) $0.48\cdot700=336$ J per step, 21 mJ per token, so 21 kJ per million, or 0.0058 kWh. With the PUE this costs 0.06 cents. The chip itself costs $1.30\cdot0.48/3600=0.000173$ dollars per step, thus 1.08 cents per million tokens.

## Accelerator choice and cost

### Compare chips at your own place on the roof

Here are the data of some accelerators, as given by their makers in December 2026. All speeds are for dense BF16 products.

| Accelerator | Peak | Memory | Bandwidth | Ridge point |
|---|---|---|---|---|
| NVIDIA H100 SXM | 989 TFLOP/s | 80 GB | 3.35 TB/s | 295 |
| Google TPU7x (Ironwood) | 2,307 | 192 GiB | 7.38 | 313 |
| NVIDIA Rubin (preliminary) | 4,000 | 288 GB | 22 | 182 |

(Sources: [H100](https://www.nvidia.com/en-us/data-center/h100/), [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Vera Rubin](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72.md).) The Rubin chip reaches much higher numbers in formats with 4 and 8 bits, which cannot be compared with the BF16 column. The sheets also differ in what they count: with or without sparsity, one or both directions, total or usable memory. First bring everything to the same definition.

What would the last chip do for Nora's repaired step? We cannot use one factor for everything. The products are limited by arithmetic, so their factor is at best $4{,}000/989=4.04$. The fused attention could be limited by either side, so we are careful and count it with the memory-bound parts, whose factor is $22/3.35=6.57$. The gaps between the kernels are made by the CPU and stay as they are.

| Piece | H100 | Limit | Factor | New |
|---|---|---|---|---|
| Matrix products | 330 ms | arithmetic | 4.04 | 82 ms |
| Attention, small operations | 110 ms | memory | 6.57 | 17 ms |
| Update | 25 ms | memory | 6.57 | 4 ms |
| Gaps | 15 ms | CPU | 1 | 15 ms |
| Sum | 480 ms | | 4.1 | 118 ms |

This is an optimistic estimate and not a measurement. It assumes that the program can use the new chip fully, and that the products reach the same share of the peak, 59 percent. It shows where the next problem will be: the gaps are now 13 percent of the step. And at $F=1.92\cdot10^{14}/0.118=1.6\cdot10^{15}$ operations per second, each server needs four times as many tokens or four times as much network to hide the all-reduce.

### Cost per result

The price per hour alone does not help. The step above costs less on the new chip as long as its hour costs less than 4.1 times as much. So for a decision, one measures the own program on both and calculates dollars per million tokens, at the required quality and, for a service, within the required response time.

The place on the roof tells what to look for. A service that writes single tokens needs memory bandwidth and enough capacity for the notes of all conversations. A large training needs arithmetic and a good network. A small model with few requests may be cheapest on CPUs. Then there are things that no data sheet shows: whether the needed kernels exist for this chip, how long it takes to move the program, how many chips are available and when, and how often they fail. The weeks of three engineers can cost more than the difference between two chips.

**Practice.** Chip A costs 2 dollars per hour and processes 30,000 tokens per second. Chip B costs 5 dollars and processes 90,000. What does a million tokens cost? What if the program reaches only half of the speed on B, because a kernel is missing?

**Solution.** A: $2/(3600\cdot0.03)=0.0185$ dollars. B: $5/(3600\cdot0.09)=0.0154$ dollars. With half the speed, B costs 0.0309 and is the more expensive chip.

## Measurement discipline

### From the prediction to the measurement

A good measurement begins with a prediction. Calculate with the roofline and the alpha–beta model what should come out. Then measure. If both agree, the explanation is probably right. If they differ by a factor of two, something interesting is hidden there: an unfused kernel, an exchange that does not overlap, a cable that was detected with half its speed.

There are tools for each level. **Nsight Systems** shows the timeline of the whole program, with kernels, copies and messages. **Nsight Compute** examines a single kernel, counts its bytes and places it under its roofline. The **PyTorch profiler** connects the kernels with the lines of the Python program. **Microbenchmarks** measure one ability alone: the products of matrices, the reading of memory, the collectives with the tests of NCCL. They tell what the machine at hand can really reach. This is often less than the data sheet says, and it is the fairer basis for a comparison.

The recorder itself costs time. The authors of ARGUS (Zhou et al., 2026) write that detailed profilers slow a job down by 5 to 30 percent. Their system records less, needs below 2 percent, and can therefore always stay on. So use the detailed tool for a few steps, and simple timers for all others.

### How sure is a difference?

The team tests a change that should save 10 ms per step. It measures 60 steps before and 60 after. The difference of the means is 14.6 ms. Because of the 60 steps, the statistical interval looks narrow: 9 to 20 ms. Is the matter settled?

No. The 60 steps of one run are not independent. Each start of the program has its own luck: other machines, other places in memory, other neighbours in the network, another temperature. This moves *all* steps of a run in the same direction. More steps in the same run make the interval narrower, but around the wrong value. What must be repeated is the complete run.

The next program imitates this. Each run has its own small shift with a standard deviation of 6 ms, the single steps vary by 4 ms, and 3 percent of the steps are much longer. The true saving is 10 ms. The interval comes from the **bootstrap**: draw from the measured differences with replacement, calculate the mean, repeat this many times, and take the middle 95 percent of the results (Chapter 4).

```python
import numpy as np

rng = np.random.default_rng(984)

def session(true_mean, steps=60):
    """One run: its own small offset, steps that vary, and now and then a long one."""
    offset = rng.normal(0, 6)
    times = true_mean + offset + rng.normal(0, 4, steps)
    return times + 80 * (rng.random(steps) < 0.03)

before = [session(480) for _ in range(8)]
after = [session(470) for _ in range(8)]
means = np.array([[np.mean(b), np.mean(a)] for b, a in zip(before, after)])

def interval(differences, draws=20_000):
    picks = rng.integers(0, len(differences), (draws, len(differences)))
    return np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])

one_run = before[0] - after[0]
print(f"one run each, 60 steps: saves {one_run.mean():5.1f} ms, "
      f"interval {np.round(interval(one_run), 1)}")
runs = means[:, 0] - means[:, 1]
print(f"eight runs each:        saves {runs.mean():5.1f} ms, "
      f"interval {np.round(interval(runs), 1)}")
# How often does each interval contain the true saving of 10 ms?
hits = np.zeros(2)
for _ in range(400):
    b, a = [session(480) for _ in range(8)], [session(470) for _ in range(8)]
    pairs = np.array([x.mean() - y.mean() for x, y in zip(b, a)])
    for k, d in enumerate((b[0] - a[0], pairs)):
        low, high = interval(d, 400)
        hits[k] += low <= 10 <= high
print(f"intervals that contain the truth: from steps {hits[0] / 400:.0%}, "
      f"from runs {hits[1] / 400:.0%}")
```

| Method | Estimated saving | 95 % interval | How often such intervals contain the truth |
|---|---|---|---|
| One run each, 60 steps as if independent | 14.6 ms | 9.1 to 20.2 | 40 % |
| Eight runs each | 6.6 ms | 0.5 to 12.7 | 88 % |

The first method claims 95 percent certainty and is right in only 40 percent of the cases. The second is honest about its uncertainty. (With only eight runs, the bootstrap is still a little too confident. An interval with the t distribution would be somewhat wider.) If one wants to show a saving of 10 ms reliably, more runs are needed, or less chance: the same machines for both versions, taken in turns (old, new, new, old), so that a slow drift hits both equally.

Report the median and a high percentile together with the mean. The mean decides about the total duration, because each long step counts. The median shows the normal case. If both differ, the difference is itself a finding. And change one thing at a time, with a trace before and after.

**Practice.** Five pairs of runs give savings of 12, 3, 9, 15 and 6 ms. Calculate the mean and its standard error. Is it certain that something is saved?

**Solution.** The mean is 9. The deviations are 3, $-6$, 0, 6, $-3$, their squares add up to 90, so the variance is $90/4=22.5$ and the standard deviation 4.74. The standard error is $4.74/\sqrt5=2.12$. With the factor 2.78 of the t distribution for four degrees of freedom, the interval is $9\pm5.9$, from 3.1 to 14.9. Zero is outside. So some saving is well supported, but its size is still uncertain.

## Worked incident: the job that became slower overnight

**Tuesday, 9:00.** Nora's training on 1,024 accelerators needed 511 ms per step yesterday. Since 2:14 at night, it needs 660. Nothing was changed in the program. The loss looks normal.

**What is certain?** The calculation of each step has the same size. 149 ms have been added. This happened suddenly and not slowly. A slow increase would point to a growing file, a memory leak or a slow heating. A jump points to an event.

**First question: who is late?** For ten steps the team compares when each rank enters the all-reduce and leaves it. The spread of the arrivals is 33 ms, as always. So there is no straggler in the calculation. But the all-reduce, which normally takes 76 ms (the network is oversubscribed), now takes 470. Of these, 320 hide behind the backward pass and 150 are exposed. This explains the 149.

**Second question: is everything slow, or one part?** The hierarchical all-reduce consists of the local phases and eight independent rings, one per rail. The local phases are normal. Seven of the rings finish in 60 ms. The ring of rail 5 needs over 450. So only this rail has a problem. A ring is as fast as its slowest connection. Therefore one bad cable is enough to slow down 128 servers.

**Third question: which cable?** The team runs the test of NCCL on rail 5 in halves: servers 0 to 63, then 64 to 127. The second half is slow. After six more halvings, server 91 remains. Its card 5 shows a speed of 50 Gb/s instead of 400, and since 2:14 its error counter has been growing. At 50 Gb/s, or 6.25 GB/s, a piece of 0.5 GB needs at least $2\cdot0.5/6.25$ s $=160$ ms. The measured time is even longer, because lost packets are sent again.

**Immediate action.** The job writes a checkpoint, leaves out server 91, puts a spare server into its place, and starts again. The step takes 511 ms. The cable is replaced later.

**What was learned?** The average utilization of all GPUs had stayed at 97 percent the whole night, because the kernels of the communication library run while they wait. Nobody was alarmed. The team adds three alarms: the step time compared with that of the last day, the time of each rail, and the negotiated speed and errors of each network card. Before each large job, a short test measures every link. A machine that fails gets no work.

**Practice.** Why does halving find the bad server in 7 tests, and when does the method fail?

**Solution.** Each test excludes half of the 128 servers, and $2^7=128$. It fails if the error appears only under the load of the complete job, or if it lies not in one server but in the combination of two, for example in a cable between two switches. Then one must test pairs of groups against each other.

## Research state, 2023–2026

The following papers were read at the level of their abstracts, unless the reading list says more. Results of authors about their own systems are given as they report them.

**Networks for training.** Operators have begun to publish how their networks are built. Gangidi et al. (2024, Meta) and Qian et al. (2024, Alibaba) were mentioned above, and so was the rail-only design of Wang et al. (2023). Google connects its TPUs directly with each other in a three-dimensional grid whose edges are closed to rings, a **torus**. Switches made of tiny mirrors, **optical circuit switches**, change the connections between the blocks of the grid. Jouppi et al. (2023) describe this for TPU v4 and report that these switches cost less than 5 percent of the system. A paper of 2026 (Jouppi et al.) looks back at five generations up to Ironwood. The open question is how often such a network should be rearranged during a job, since a rearrangement interrupts the traffic. Flux (Troch et al., 2026) hides it behind the calculation, and Han et al. (2026) arrange the steps of several collectives in such a way that fewer changes are needed.

**Spreading the load.** REPS (Bonato et al., 2024) lets the sender remember which paths worked well, and reuses them. McClure et al. (2026) prove that spraying without regard to the destination can build long queues in a fat tree, because the way down is fixed as soon as the way up is chosen. Their switch-based method Ofan takes the destination into account. In their tests with Llama 3 of 405 billion parameters, the additional time of the collectives was 16 to 39 times smaller than with existing methods.

**Better collectives.** ForestColl (Zhao et al., 2024) calculates a schedule with the best possible throughput for any given network, also for irregular ones. DualColl (Ballan and Cohen, 2026) attacks the all-reduce directly and proves how close it comes to the best schedule of its kind. Chen et al. (2026) treat a frequent case that resembles our incident: one server has lost a part of its bandwidth. In a ring, it slows down everybody. Their method stays within 2 to 6 percent of the time without a failure, when up to half of the bandwidth is lost. The tests were simulations. NCCL-BOT (Shteingart et al., 2026) learns from measured times which method the library should use. The authors say openly that they show no gain for a complete training.

**Finding the slow machine.** ARGUS (Zhou et al., 2026) watched more than 10,000 GPUs for over six months and found, among other things, slow machines that looked like communication problems. This is the trap of our trace with four ranks. PrismLLM (Jia et al., 2026) imitates a job on up to 8,192 GPUs with fewer than 1 percent of them, by running a few ranks really and replaying the others. The authors report an average error of 0.58 percent for the step time.

**Kernels.** KernelFuser (Wang et al., 2026) lets language models write fused kernels. A cost model first predicts whether the fusion can pay off, and fixed tests check that the training is not changed. On an industrial ranking model, several generated kernels raised the training throughput by more than 10 percent. Bolet et al. (2026) asked language models to estimate the arithmetic intensity of a program without running it. With the help of files from the compiler, only 26 to 32 percent of the estimates were within a factor of 1.2 of the measured value, but the decision between memory-bound and compute-bound was right in 78 to 92 percent of the cases. The difficult part is the traffic that depends on the cache.

**A roofline with a network.** Lv et al. (2026) add communication to the roofline as a third limit. For parts of an 8-billion-parameter model on several devices, the limit becomes 5.1 to 10.4 times lower than with the usual two. A program that seemed to reach 7 to 15 percent of its roof then reaches about 74 percent. This is the idea of our $F/\beta$ in a general form.

**Power.** Raina et al. (2026) plan the number of GPUs, their caps and their tasks together for a given amount of power. For training at 40 to 70 percent of the rated power, their plans were 1.21 to 1.46 times as fast as fewer GPUs at full power.

**What is open?** How should several large jobs share one network without disturbing each other? How can one train across several data centres, whose connections are hundreds of times slower (Chapter 41 discusses local updates as in DiLoCo)? How can a customer of a cloud find out which network speed the job really gets? And how can silent errors be found without calculating everything twice?

## Implementation laboratory

### The whole story in one model

We now have everything for the table at the beginning of the chapter. The program combines five parts: the operations of a step, the effective speed after the repairs, the ring and the hierarchical all-reduce, the overlap with the backward pass, and the waiting for the slowest of $N$ machines. Follow the function `step` line by line. Each line is a formula from this chapter.

```python
F, NIC, NVLINK, ALPHA = 4e14, 50e9, 450e9, 5e-6
P, GPUS_PER_SERVER = 2e9, 8

def all_reduce(gpus, method, network_share=1.0):
    """Seconds for the gradients (two bytes per parameter) of one step."""
    S, nic = 2 * P, NIC * network_share
    if gpus == 1:
        return 0.0
    ring = lambda size, p, beta: 2 * (p - 1) * ALPHA + 2 * (p - 1) / p * size / beta
    if gpus <= GPUS_PER_SERVER:
        return ring(S, gpus, NVLINK)
    if method == "flat ring":
        return ring(S, gpus, nic)
    inside = ring(S, GPUS_PER_SERVER, NVLINK)
    return inside + ring(S / GPUS_PER_SERVER, gpus // GPUS_PER_SERVER, nic)

def step(gpus, tokens_per_gpu, method="hierarchical", network_share=1.0):
    compute = 6 * P * tokens_per_gpu / F
    network = all_reduce(gpus, method, network_share)
    # The all-reduce can hide behind the backward pass, two thirds of the calculation.
    exposed = max(0.0, network - 2 / 3 * compute)
    waiting = 0.02 * compute * expected_max(gpus)
    return compute, network, exposed, waiting

def report(title, choices):
    print(title)
    one = 16_000 / sum(step(1, 16_000)[i] for i in (0, 2, 3))
    for gpus, tokens, method, share in choices:
        compute, network, exposed, waiting = step(gpus, tokens, method, share)
        total = compute + exposed + waiting
        speedup = gpus * tokens / total / one
        print(f"  {gpus:5d} x {tokens:6,d} tokens, {method:12s}, "
              f"network {share:4.0%}: calculate {1e3 * compute:4.0f}, "
              f"all-reduce {1e3 * network:4.0f}, "
              f"exposed {1e3 * exposed:4.0f}, wait {1e3 * waiting:3.0f}, "
              f"step {1e3 * total:4.0f} ms, speed-up {speedup:6.1f}")

report("the same work for each device (weak scaling)", [
    (1, 16_000, "hierarchical", 1), (8, 16_000, "hierarchical", 1),
    (1024, 16_000, "flat ring", 1), (1024, 16_000, "flat ring", 1 / 3),
    (1024, 16_000, "hierarchical", 1 / 3)])
report("1,024,000 tokens in total (strong scaling)", [
    (n, 1_024_000 // n, "hierarchical", 1) for n in (64, 256, 512, 1024)])
```

| Accelerators | Method, share of the network | All-reduce | Exposed | Waiting | Step | Speed-up |
|---|---|---|---|---|---|---|
| 1 | – | 0 | 0 | 0 | 480 ms | 1 |
| 8 | NVLink | 16 ms | 0 | 14 ms | 494 ms | 7.8 |
| 1,024 | flat ring, 100 % | 170 ms | 0 | 31 ms | 511 ms | 962 |
| 1,024 | flat ring, 33 % | 490 ms | 170 ms | 31 ms | 681 ms | 722 |
| 1,024 | hierarchical, 33 % | 76 ms | 0 | 31 ms | 511 ms | 962 |

The third and the last line give the same step, although one all-reduce takes more than twice as long as the other. As long as it is hidden, its duration does not matter. The team would not have noticed the flat ring in a network without oversubscription. Mistakes of this kind sleep until the circumstances change.

What does the model leave out? Perfect overlap is assumed. In reality the exchange also takes some memory bandwidth and some work of the CPU, and the last gradients become ready only at the end. Collisions of flows, the loading of data, checkpoints and failures are missing. So the model is a lower limit for the step. If the measurement is close to it, there is little to gain. If it is far away, there is something to find.

### Record a profile yourself

The last program records a small training with the profiler of PyTorch and gives names to the parts of a step.

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function

model = torch.nn.Sequential(*[torch.nn.Sequential(
    torch.nn.LayerNorm(512), torch.nn.Linear(512, 512), torch.nn.GELU())
    for _ in range(4)]).to(device)
optimizer = torch.optim.AdamW(model.parameters())

def training_step():
    with record_function("1 batch"):
        batch = torch.randn(2048, 512).to(device)
    with record_function("2 forward"):
        loss = model(batch).square().mean()
    with record_function("3 backward"):
        loss.backward()
    with record_function("4 update"):
        optimizer.step()
        optimizer.zero_grad()

for _ in range(5):
    training_step()
kinds = [ProfilerActivity.CPU]
if device == "cuda":
    kinds.append(ProfilerActivity.CUDA)
with profile(activities=kinds) as trace:
    for _ in range(10):
        training_step()
    wait()
for name in ("1 batch", "2 forward", "3 backward", "4 update"):
    total = max(r.cpu_time_total for r in trace.key_averages() if r.key == name)
    print(f"{name:11s} {total / 1e4:6.2f} ms on the CPU per step")
# The complete timeline can be opened in a browser: trace.export_chrome_trace("t.json")
```

In our run, the creation of the batch on the CPU needed 3.1 ms, and the three other parts together 1.5 ms. These are times on the CPU, thus the time for writing the orders, and not the work of the device. But the picture is clear: here the preparation of the data is the slowest part, as in the first version of Nora's program. If you write the trace to a file and open it in a trace viewer, you see the two workers of the kitchen as two rows, the CPU above and the device below, and between them the queue. Look for three things: gaps in the lower row, very many short kernels, and long kernels without arithmetic.

As an exercise in practical work, take a small model of your own. Predict the time of its matrix products from the measured speed for this size, and the time of the other operations from their bytes. Then compare the sum with the measured step.

## Interview questions with model answers

**“Is decoding compute-bound or memory-bound, and why does it matter?”** Memory-bound. For one new token of one request, each weight is read once, 2 bytes in BF16, and used for one multiplication and one addition. This is about 1 operation per byte. An H100 could do 295 for each byte that its memory delivers. So more arithmetic does not help. Useful are more requests in one batch, which share the reading of the weights, fewer bits per weight, a compact cache, and more memory bandwidth.

**“Why does FlashAttention speed up training?”** Simple attention writes a table with one score for each pair of tokens into the large memory and reads it again. For long texts, this table is much larger than inputs and outputs. FlashAttention calculates it in small tiles that stay on the chip, and uses each tile at once. The number of operations is the same, and the result is the same up to rounding, but far fewer bytes travel. A memory-bound kernel becomes a compute-bound one. In addition, the memory for the table is saved.

**“How long does an all-reduce of 10 GB take on 1,024 GPUs with 50 GB/s per GPU?”** With one ring, each rank sends about $2S=20$ GB, so 0.4 s, plus 10 ms for 2,046 starts of 5 microseconds. If the GPUs sit in servers of eight with NVLink and all hold the same kind of gradient, I first add within the servers. Then each network card carries only an eighth, 50 ms, and the local phases take about 40 ms, together 0.09 s. I would ask whether the 50 GB/s are per direction and whether they also hold between pods.

**“Why keep tensor parallelism within a server?”** Its members exchange activations several times in each layer, and the next layer cannot start before the exchange is finished. So these exchanges lie on the critical path and cannot hide. NVLink has nine times the bandwidth of the network card in our example. Data parallelism exchanges once per step and can hide behind the backward pass, so it gets the slow connections.

**“GPU utilization is 100 percent but MFU is 25 percent. Explain.”** Utilization only says that some kernel was running. MFU compares the useful operations with the peak. The difference lies in memory-bound kernels, small or badly shaped products, repeated calculations and kernels that wait for communication. I record a trace, sort the time by kinds of kernels, and compare each kind with its own limit from the roofline. Then I fuse the small operations, use a fused attention and check the shapes.

**“What is the difference between latency and bandwidth, and when does which one count?”** The time for a message is $\alpha+S/\beta$. For small messages the first part decides, for large ones the second. The border is at $S=\alpha\beta$, for example 250 KB for 5 microseconds and 50 GB/s. Therefore one collects small messages into large ones, and for tiny messages one prefers methods with few steps.

**“You time a matrix product on the GPU and get 10 microseconds. Do you believe it?”** Only if the size is tiny. The call returns as soon as the order is in the queue. I run the kernel a few times to warm up, wait for the device, take the time, run the kernel, wait again, and take the time again. Then I compare with the operations divided by the peak. For size 4,096 this is $1.37\cdot10^{11}/989\cdot10^{12}$ s $=139$ microseconds, so 10 is impossible.

**“How do you separate a slow data loader from launch overhead on the CPU, if there are gaps in the timeline of the GPU?”** *(Reported: IMC, PracHub, 2026, in our wording.)* I look at the position and the pattern of the gaps, and at what the CPU does during them. One long gap before the first kernel of each step, while the main process waits for the queue of batches, is the loader. As a test, I feed the same batch again and again from memory. If the gap disappears, it was the loader. Many short gaps between all kernels, while the CPU is busy in Python and in the driver, are launch overhead. This changes with fusion, a recorded graph or larger batches, but not with a faster disk. For each repair I say in advance which gap must disappear, and at the end I check the throughput of the complete program and that the results are unchanged.

**“What is the difference between strong and weak scaling?”** In strong scaling the total work is fixed, and more machines should finish it faster. It ends when the share of each machine is too small to hide the communication. In weak scaling each machine keeps its work, and the total grows. It looks better, but a larger batch does not always train the model faster. A curve must say which of the two it shows.

## Hard interview questions with worked answers

**Q1 (roofline). “The MLP layers of a model run at 70 percent of the peak, but the whole step has an MFU of 35 percent. Where is the rest?”** First I calculate how much time is missing. Suppose that the MLP layers contain two thirds of the operations. If the step at MFU 35 percent takes 1, then the operations at full peak would take 0.35. The MLP part takes $0.35\cdot\frac23/0.7=0.33$. So two thirds of the time go into the remaining third of the operations and into things without operations. The candidates are attention that writes its scores to memory, normalizations and additions, the update, gaps between the launches, exposed communication and waiting for data. A trace gives the time of each group. I begin with the largest one and calculate with Amdahl what it can bring. If the attention takes 0.25 and becomes twice as fast, the step becomes 1.14 times as fast.

**Q2 (MoE). “The step of a mixture-of-experts model is dominated by all-to-all. What do you do?”** First, compare the measured time with the formula. A rank with $S$ bytes sends $\frac{p-1}pS$, so I know what an even distribution over the given links would take. If the measurement is close to it, the transport itself is the limit. Then I bring the experts of a group into one fast domain, send fewer bits per activation, or let the exchange overlap with the calculation of another part. If the measurement is much longer, I look at the bytes that each rank *receives*. A popular expert makes one rank the bottleneck. Then a better balance helps: a term in the loss, a limit per expert, or a new placement that puts popular and unpopular experts together. I also check for many tiny messages: with small batches and hundreds of experts, the latency may dominate.

**Q3 (stragglers). “The step time varies from 1.0 to 1.6 seconds without a change of the work. Diagnose.”** I record for each rank and step when it enters the main collective and when it leaves. If one rank is always late, it is the machine: a hot chip, a lowered clock, another program on its CPU. If the late rank changes, it is the data or the software: batches of different length, a slow file, garbage collection. If all arrive together and leave late, the network is slow, perhaps because of other jobs. Is the variation tied to certain steps? Every hundredth step points to checkpoints or logging. Then I test the suspicion, for example by moving the job to other machines or by feeding constant data. The mean over all ranks would hide everything, because 1,023 of 1,024 may be normal.

**Q4 (scaling). “How many tokens per data-parallel replica do I need to hide gradient communication?”** At least $F/\beta$. The backward pass performs $4Pb/t$ operations, and a ring sends about $4P/t$ bytes for BF16 gradients. $P$ and $t$ cancel. With 400 TFLOP/s and 50 GB/s this is 8,000 tokens, behind an oversubscription of 3:1 it is 24,000. If several replicas share a server, a hierarchical all-reduce lowers the need per replica accordingly. With fully sharded weights there is 1.5 times the traffic, but a third of it can hide behind the forward pass, so the bandwidth condition is the same, while the latency and the order of the exchanges become more critical. I would plan with a reserve of two, because the overlap is never perfect.

**Q5 (network). “The all-reduce reaches only half of the bandwidth that nccl-tests shows on an idle cluster. What do you check?”** First, whether the comparison is fair: the same machines, the same size, the same definition of bandwidth. The tests show the bus bandwidth. Then collisions. If $n$ flows choose among $n$ paths at random, about 37 percent of the paths stay empty and the busiest carries several flows. I look at the counters of the switch ports: are some full and others empty? More queue pairs, adaptive routing or spraying help. Then other jobs, visible as a dependence on the time of day. Then the crossing into another pod with oversubscription, the numbering of the ranks, and a single card or cable with reduced speed. And finally the overlap: the all-reduce shares the memory and the CPU with the calculation, which was not the case in the test.

**Q6 (power). “The data centre has a fixed power budget. Should we cap the power of the GPUs?”** It depends on two things: whether power or chips are scarce, and where the work lies on the roofline. For decoding, which waits for memory, a lower clock costs little speed, so the same power feeds more GPUs. In our model a limit of 400 W gives 75 percent more work from the same megawatts. For compute-bound training, the speed falls to 79 percent, and the building still delivers 39 percent more in total, but only if we can buy 75 percent more chips. If chips are scarce, run them at full speed, since energy is only about 5 percent of the hourly cost in our example. In a synchronous job I would give all GPUs the same limit, otherwise the slowest decides. And I would measure whether the cap is ever reached.

**Q7 (sharding a product). “Model the performance of a matrix product that is divided over several accelerators: operations, memory, network. Which dimension do you cut?”** *(Reported: Anthropic, onsite, PracHub, 2026, in our wording. The page gives no numbers, so these are ours.)* Let $C=AB$ with $A$ of shape $m\times k$ and $B$ of shape $k\times n$, on $D$ devices. In each case a device does $2mkn/D$ operations. If I cut the rows of $A$, each device needs the complete $B$. If $B$ is distributed at first, an all-gather brings $\frac{D-1}Dkn$ numbers to each. If I cut the columns of $B$, each needs the complete $A$, which is $\frac{D-1}Dmk$ numbers. If I cut the inner dimension $k$, each device has a part of both and calculates a complete table $C$, but only with a part of the sums. The tables must then be added, and a reduce-scatter sends $\frac{D-1}Dmn$ numbers. So the rule is: the matrix that does *not* contain the cut dimension has to travel. Cut such that this is the smallest one. The program does the calculation for $m=k=8{,}192$ and $n=32{,}768$ on eight H100 with NVLink.

```python
PEAK, HBM, LINK, BYTES = 989e12, 3.35e12, 450e9, 2

def sharded_product(m, k, n, devices):
    """C = A B with A of shape m x k and B of shape k x n, cut along one dimension.
    For each cut: which data must travel, and how many bytes does each device send?"""
    others = (devices - 1) / devices
    flops = 2 * m * k * n / devices
    cuts = {
        # cut: (numbers read and written on one device, numbers sent by one device)
        "rows of A (m)": (m * k / devices + k * n + m * n / devices, others * k * n),
        "columns of B (n)": (m * k + (k * n + m * n) / devices, others * m * k),
        "inner dimension (k)": ((m * k + k * n) / devices + m * n, others * m * n),
    }
    print(f"{flops:.2e} operations per device, {1e3 * flops / PEAK:.2f} ms at the peak")
    for name, (touched, sent) in cuts.items():
        memory, network = touched * BYTES / HBM, sent * BYTES / LINK
        print(f"  cut {name:20s} memory {1e3 * memory:5.2f} ms, "
              f"links {1e3 * network:5.2f} ms")

sharded_product(m=8192, k=8192, n=32768, devices=8)
```

The arithmetic takes 0.56 ms at the peak and the memory at most 0.19 ms, so each device alone is compute-bound. But the links need 1.04 ms if $B$ or $C$ has to travel, and 0.26 ms for $A$. Cutting the columns of $B$ is the best choice, since $A$ is the smallest matrix. If $B$ is a weight matrix that is used again and again, its pieces simply stay where they are. This is the usual column-wise tensor parallelism. The follow-up is overlap: send $A$ in slices and multiply the slices that have already arrived.

**Q8 (two GPUs). “Design C = A × B for two GPUs. Both have A and B, and at the end the result should be available.”** *(Reported: Google, technical screen, PracHub, 2025, shortened, in our wording.)* Since both matrices are present on both devices, no input must be sent. I cut $C$ by columns or rows into two halves, so that each GPU does half of the work, with a cut at a multiple of the tile size. Each GPU calls the best available product on its part, without copying, by giving the start address and the distance between two rows in memory (the *leading dimension*). For the result I ask who needs it. If both need it, each sends its half to the other, which is an all-gather of $mn/2$ numbers per device. To overlap, I divide each half into a few strips. As soon as one strip is finished, a second stream sends it, while the first calculates the next. An event makes sure that a strip is sent only when it is complete. For size 16,384 in FP32, the half result has 537 MB: 1.2 ms over NVLink with 450 GB/s, and 8.4 ms over PCIe with 64 GB/s. The calculation has $4.4\cdot10^{12}$ operations per device. At an assumed 40 TFLOP/s in FP32 these are 110 ms, so the exchange hardly matters. For size 1,024 it is different, and a single GPU may be faster. Different ways of adding give slightly different rounding, so I compare results with a tolerance.

**Q9 (fusion). “Two memory-bound passes are fused into one. Does this always make the program faster?”** *(From a PracHub article with practice questions, 2026, in our wording.)* No. Let each pass read a number of 4 bytes, do 2 operations and write it. Separately there are 16 bytes and 4 operations per element, fused 8 bytes and 4 operations. With 400 GB/s, the memory needs 40 or 20 picoseconds per element. A chip with 600 GFLOP/s needs 6.7 for the arithmetic, so the time halves. A chip with 150 GFLOP/s needs 26.7. Now the fused kernel is compute-bound, and the gain is only $40/26.7=1.5$. If the fusion must repeat a calculation, for example because the second pass looks at neighbouring elements, it can even lose: with 38 operations per element the first chip needs 63 picoseconds, more than the 40 before. The break-even is at $40\cdot0.6=24$ operations. In addition there are registers that do not suffice. So I count bytes and operations before and after, and measure both on the real chip.

**Q10 (GPU speed-up). “We replace the GPUs by a generation with four times the peak, and the training becomes only 1.6 times faster. Were we cheated?”** Not necessarily. I divide the old step into parts with their limits. For example, let 50 percent be limited by arithmetic (factor 4), 30 percent by memory (factor 1.5), 10 percent by the network (factor 1) and 10 percent by the CPU (factor 1). The new time is $0.125+0.2+0.1+0.1=0.525$, so the speed-up is 1.9. If I measure 1.6, a tenth of the old time is still unexplained. I would look at the shapes, since larger chips need larger tiles, at new exposed communication, since the backward pass became shorter while the network stayed the same, and at kernels without a fast version for the new chip. I would also check whether the advertised factor compares equal formats, both without sparsity.

**Q11 (a trap). “We doubled the network bandwidth, and nothing changed. Why?”** Because the exchange was not on the critical path. Either it was already hidden behind the calculation, or the time in the collective was waiting for a late rank, which no cable can shorten. It could also be bound by latency, with many small messages. Or the bytes never used the new network, because the data go through the memory of the host or over a wrong card. I would have noticed all of this before the purchase, with the what-if calculation: set the transfer time to zero in the trace, and look at the step.

## Exercises

**Exercise 98.1.** What is the arithmetic intensity of a BF16 product of a $4{,}096\times4{,}096$ matrix with a $4{,}096\times128$ matrix, and is it compute-bound on an H100?

*Solution.* Operations: $2\cdot4{,}096\cdot4{,}096\cdot128\approx4.3\cdot10^9$. Bytes: $2\thinspace(4{,}096^2+2\cdot4{,}096\cdot128)\approx3.6\cdot10^7$. The intensity is about 120. This is below 295, so the kernel is memory-bound.

**Exercise 98.2.** With $\alpha=10$ microseconds and $\beta=25$ GB/s, for which size are the two terms of a ring all-reduce over 256 ranks equal?

*Solution.* $S=p\alpha\beta=256\cdot10^{-5}\cdot25\cdot10^9=64$ MB. Check: the latency term is $510\cdot10$ µs $=5.1$ ms, and the bandwidth term is $2\cdot\frac{255}{256}\cdot64/25{,}000$ s $=5.1$ ms.

**Exercise 98.3.** A model with 70 billion parameters in BF16 writes one token at a time for one user, on hardware with 3.35 TB/s. We pretend that one device can hold all weights. How many tokens per second are possible at most? Which batch size would reach the ridge point?

*Solution.* Each token reads 140 GB, so 42 ms, or about 24 tokens per second. The intensity is about equal to the batch size, so the ridge is reached at about 295 requests (without counting the reading of the caches). Long before this, the caches of the requests would fill the memory.

**Exercise 98.4.** Why are gradient all-reduces collected in buckets?

*Solution.* A model has many small tensors. Each separate all-reduce pays its starts, which for small sizes take longer than the transport. Buckets of some tens of megabytes pay them only a few times. One single bucket for everything would be wrong too, since it is complete only at the end of the backward pass and then cannot hide.

**Exercise 98.5.** A GPU sustains 800 TFLOP/s in training and has 100 GB/s of network. How many tokens per replica hide a ring all-reduce of BF16 gradients?

*Solution.* $F/\beta=8\cdot10^{14}/10^{11}=8{,}000$. If only the GPU became twice as fast and the network stayed at 50 GB/s, 16,000 would be needed.

**Exercise 98.6.** How many hosts does a three-level fat tree of 48-port switches connect, and how many switches does it need?

*Solution.* $48^3/4=27{,}648$ hosts and $5\cdot48^2/4=2{,}880$ switches.

**Exercise 98.7.** In the model $P=P_s+(P_{\max}-P_s)f^3$ with $P_s=100$ W and $P_{\max}=700$ W, which clock does a cap of 550 W allow?

*Solution.* $f=(450/600)^{1/3}\approx0.91$ of the full clock, with 79 percent of the full power.

### More practice, from easy to hard

**Exercise 98.8 (easy).** A network card has 200 Gb/s. How long does it take for 5 GB? How many GiB are 5 GB?

*Solution.* 25 GB/s, so 0.2 s. $5\cdot10^9/2^{30}=4.66$ GiB.

**Exercise 98.9 (easy).** A chip has 100 SMs, each with 2,048 operations per tick, at 1.5 GHz. What is its peak? With 2 TB/s of memory bandwidth, where is the ridge?

*Solution.* $100\cdot2{,}048\cdot1.5\cdot10^9=307$ TFLOP/s. The ridge is at 154 operations per byte.

**Exercise 98.10 (easy).** A step does $5\cdot10^{13}$ operations in 200 ms on a chip with a peak of $10^{15}$ per second. What is the MFU?

*Solution.* The chip delivers $2.5\cdot10^{14}$ per second, so 25 percent.

**Exercise 98.11 (easy).** The sharing of the time in a program without overlap: 50 percent products, 30 percent small operations, 20 percent loading. What brings more: products twice as fast or no loading at all?

*Solution.* Products: $1/0.75=1.33$. Loading: $1/0.8=1.25$. The products bring more, but a queue of prepared batches is much easier to write. Both together: $1/0.55=1.82$.

**Exercise 98.12 (easy).** A program launches 5,000 kernels of 4 microseconds. A launch costs 6. How long does it take, and which share of the time is the device busy? What happens with kernels of 10 microseconds?

*Solution.* $5{,}000\cdot6=30$ ms, of which 20 ms are work: 67 percent. With 10 microseconds, the device is the limit: 50 ms, 100 percent busy.

**Exercise 98.13 (easy).** Three ranks have the lists (1, 2, 3), (4, 5, 6) and (7, 8, 9). Give the results of an all-reduce, a reduce-scatter and an all-to-all.

*Solution.* All-reduce: all have (12, 15, 18). Reduce-scatter: 12, 15 and 18, one for each. All-to-all: (1, 4, 7), (2, 5, 8) and (3, 6, 9).

**Exercise 98.14 (easy).** A data sheet says 1,200 GB/s “bidirectional total” over six links for one chip. How many GB/s does one link carry in one direction?

*Solution.* $1{,}200/2/6=100$ GB/s.

**Exercise 98.15 (easy).** A training needs 3,000 pictures per second for each of 8 GPUs. One CPU core prepares 120 pictures per second. How many cores are needed? The server has 128. What do you do?

*Solution.* $24{,}000/120=200$ cores. Only 64 percent of the need can be served. One can store the pictures in a smaller, prepared form, let the GPU do the cropping, or add machines for the preparation.

**Exercise 98.16 (easy).** A message takes 8 microseconds for 1 KB and 28 for 1 MB. Estimate $\alpha$ and $\beta$.

*Solution.* The difference is 20 microseconds for 0.999 MB, so $\beta\approx50$ GB/s. $\alpha=8-0.02\approx8$ microseconds. Two points can always be fitted. For a real estimate, measure many sizes.

**Exercise 98.17 (medium).** A chain of four elementwise operations works on a tensor of 6 GB. The first two have one input, the last two have a second input of the same size. How many GB are moved separately and fused? What is the greatest speed-up?

*Solution.* Separately: $2+2+3+3=10$ passes, 60 GB. Fused: three inputs and one output, 4 passes, 24 GB. The factor is at most 2.5.

**Exercise 98.18 (medium).** Matrices of size 1,000 are multiplied with a fast memory for 30,000 numbers. Calculate the best block size and the traffic. Compare with the lower limit $2n^3/\sqrt M$.

*Solution.* $b=\sqrt{10{,}000}=100$. $Q=2\cdot10^9/100+10^6=2.1\cdot10^7$. The limit is $2\cdot10^9/173=1.15\cdot10^7$. The blocks need less than twice of it. Without blocks it would be $2\cdot10^9$.

**Exercise 98.19 (medium).** A kernel has one request of 128 bytes per thread group (warp) on the way, 8,000 warps, and a latency of 500 ns. The memory could deliver 3 TB/s. Which bandwidth does the kernel get? What would you change?

*Solution.* $8{,}000\cdot128=1.02$ MB on the way, so $1.02\cdot10^6/500\cdot10^{-9}=2.05$ TB/s. Each warp should have two independent requests on the way, or read wider pieces. Then the memory becomes the limit.

**Exercise 98.20 (medium).** Go through recursive halving and doubling for the lists of four ranks (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0) and (0, 0, 0, 1). What does each rank hold after the first step, and how many numbers has it sent at the end?

*Solution.* Ranks 0 and 2 exchange, and so do 1 and 3. Rank 0 has the first half of the sum of 0 and 2: (1, 0). Rank 2 has the second half: (1, 0). Rank 1 has the first half of 1 and 3: (0, 1). Rank 3 has the second: (0, 1). At the end all have (1, 1, 1, 1). Each has sent $2+1+1+2=6$ numbers.

**Exercise 98.21 (medium).** An all-reduce of 2 GB takes 90 ms on 32 ranks. What bus bandwidth would the tests of NCCL show? The card has 400 Gb/s. Is this good?

*Solution.* $S/t=22.2$ GB/s, times $2\cdot31/32=1.94$ gives 43.1 GB/s. This is 86 percent of 50 GB/s, which is good.

**Exercise 98.22 (medium).** A job runs on 16 servers with 8 accelerators each. The gradients have 8 GB. $\beta$ is 450 GB/s inside and 50 GB/s outside. Calculate the hierarchical all-reduce without latency, and compare it with one flat ring.

*Solution.* Inside: twice $\frac78\cdot8/450=15.6$ ms. Outside: $2\cdot\frac{15}{16}\cdot1/50=37.5$ ms. Together 68.6 ms. The flat ring needs $2\cdot\frac{127}{128}\cdot8/50=317.5$ ms, 4.6 times as long.

**Exercise 98.23 (medium).** Extend this to a network without the reduce-scatter inside: one accelerator per server collects the sum of its server, takes part in a ring of the 16 leaders with all 8 GB, and distributes the result. How long does the outer part take, and why is the method worse?

*Solution.* $2\cdot\frac{15}{16}\cdot8/50=300$ ms. Only one of eight cards works. The reduce-scatter matters because it divides the outer work evenly among all cards.

**Exercise 98.24 (medium).** 16 flows choose among 16 paths at random. How many paths stay empty on average? How large is the probability that all flows get different paths?

*Solution.* $16\cdot(15/16)^{16}=16\cdot0.356=5.7$. All different: $16!/16^{16}=1.1\cdot10^{-6}$. A perfect distribution practically never happens by chance.

**Exercise 98.25 (medium).** An edge switch has 64 ports. How many go down and how many up for an oversubscription of 1:1 and of 3:1? How many servers can a two-level network with such edge switches and 64-port spine switches connect in both cases?

*Solution.* 1:1: 32 and 32. 3:1: 48 and 16. A spine switch has 64 ports, so there are at most 64 edge switches. This gives $64\cdot32=2{,}048$ or $64\cdot48=3{,}072$ connections, with 32 or 16 spine switches.

**Exercise 98.26 (medium).** The mean calculation time is 400 ms with a standard deviation of 8 ms. How long is the mean step on 1 and on 1,024 machines? Which efficiency is this? How does it change if each machine first calculates four batches before the exchange, with independent variations?

*Solution.* 400 and $400+3.25\cdot8=426$ ms, so 94 percent. With four batches, the mean is 1,600 and the standard deviation $8\sqrt4=16$ ms. The step takes $1{,}600+52=1{,}652$ ms, thus 97 percent. The variations partly cancel. This does not help against a machine that is always slow.

**Exercise 98.27 (medium).** A step has 100 ms of forward, 200 ms of backward calculation and an all-reduce of 150 ms that can start when the first tenth of the backward pass is finished. How long is the step? Up to which duration is the all-reduce hidden?

*Solution.* The first gradients are ready at 120 ms. Suppose that the network then always has something to send. The all-reduce ends at 270 and the backward pass at 300, so the step takes 300 ms. It is hidden up to 180 ms.

**Exercise 98.28 (hard).** Derive the best clock for the cost per unit of compute-bound work with $P(f)=P_s+P_df^3$ and a capital cost that corresponds to $K$ watts of electric power. For which $K$ does it become worthwhile to run below full speed?

*Solution.* The cost is proportional to $(K+P_s+P_df^3)/f=(K+P_s)/f+P_df^2$. The derivative is zero at $f^3=(K+P_s)/(2P_d)$. This is below 1 if $K< 2P_d-P_s$. With $P_s=100$ and $P_d=600$ W, $K$ must be below 1,100 W. At 0.104 dollars per kWh (including the PUE) this is a chip that costs less than 11 cents per hour.

**Exercise 98.29 (hard).** Show that a rank in an all-reduce with sums of fixed size must send or receive at least about $2S$ bytes for large $p$ if the work is divided evenly.

*Solution.* Count partial sums. For each of the positions in the list there are $p$ values at first and one sum at the end. Each received number that is added reduces the count by one. So for the whole list, at least $(p-1)S$ bytes must be received while adding. If each finished sum exists only once, it must still reach $p-1$ other ranks, which is again $(p-1)S$ received bytes. Together $2(p-1)S$ for $p$ ranks, thus $2\frac{p-1}pS$ for each on average. (Chapter 41 gives the exact argument, also for the case that a sum is formed several times.)

**Exercise 98.30 (hard).** A pipeline moves a list of $S$ bytes through a chain of $h$ connections in $m$ equal pieces. Derive the time and the best $m$.

*Solution.* The first piece needs $h$ steps. Afterwards one further piece arrives in each step. So there are $h+m-1$ steps, each of $\alpha+S/(m\beta)$: $T=(h+m-1)\left(\alpha+\frac S{m\beta}\right)$. The parts that depend on $m$ are $m\alpha+(h-1)\frac S{m\beta}$. The derivative is zero at $m=\sqrt{(h-1)S/(\alpha\beta)}$. With $h=10$, $S=1$ GB, $\alpha=5$ µs and $\beta=50$ GB/s, $m=\sqrt{9\cdot4{,}000}=190$. Then $T=199\cdot(5+105.3)$ µs $=21.9$ ms, close to the 20 ms of a single connection. In one piece it would be 200 ms.

**Exercise 98.31 (hard).** A model has $P$ parameters, and a replica has $b$ tokens per step. The network speed is $\beta$ and the effective speed $F$. The gradients are now sent with 8 bits, and packing costs $e$ seconds per gradient byte before packing. When is this worth it if the exchange was exposed?

*Solution.* Before, the ring sends $4P$ bytes: $4P/\beta$. Afterwards $2P/\beta$, plus $2Pe$ for the packing of $2P$ bytes (with $e$ including the unpacking). The exchange becomes shorter if $e< 1/\beta$. With 50 GB/s, the packing must handle more than 50 GB/s. If the exchange was already hidden, that is $b\ge F/\beta$, nothing is gained, and the packing costs time of the accelerator. And the sums of 8-bit numbers must not overflow or lose too much, so the training has to be tested.

**Exercise 98.32 (hard).** A cluster has 64 ranks in 8 servers. Compare the outer traffic per card of an all-to-all with $S=800$ MB per rank and of a hierarchical all-reduce with the same $S$. What do you conclude for a mixture of experts?

*Solution.* All-to-all: $\frac{56}{64}\cdot800=700$ MB. All-reduce: $2\cdot\frac78\cdot100=175$ MB. The all-to-all needs four times as much, because nothing can be added up inside the server. Therefore expert groups should fit into the fast domain, while gradients may cross the network.

**Exercise 98.33 (hard, design).** You get the trace of one step on 512 accelerators. The step takes 900 ms. The calculation has 500 ms. The last rank enters the all-reduce at 560 ms, the median one at 520. All leave it at 880. The update takes 20 ms. A test shows that the all-reduce alone needs 150 ms on these machines. What do you examine, in which order?

*Solution.* The transfer takes $880-560=320$ ms instead of 150. This is the largest loss, 170 ms. In addition, 320 ms are completely exposed, so there is no overlap at all. First I look for the reason for the missing overlap: perhaps the exchange starts only after the backward pass, because all gradients are in one bucket. With overlap, even 320 ms could hide behind the backward pass of about 333 ms. Then I look for the reason of the factor 2.1 compared with the test: other jobs, collisions, sharing of the memory. The late rank costs 40 ms and comes third. After repairing the first point, the step should take about 580 ms, limited by the calculation, the last rank and the update.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import t as student

def near(x, y, tol=6e-3):
    return np.allclose(x, y, atol=0, rtol=tol)

# What a chip does with its time.
work = 6 * 2e9 * 16_000
assert near([work, work / 989e12, 0.8 - work / 989e12], [1.92e14, 0.194, 0.606])
assert near([16_000 / 0.8, 16_000 / 0.48, 8 * 16_000 / 0.494, 1024 * 16_000 / 0.681,
             1024 * 16_000 / 0.511], [20_000, 33_300, 259_000, 24.1e6, 32.1e6])
assert near([132 * 4096 * 1.83e9, 132 * 128 * 1.83e9, 989 / 3.35, 3.35e12 * 600e-9],
            [989e12, 30.9e12, 295, 2.0e6])
assert near([1 / 31, 1 / 3.35, 1e3 / 450, 1e3 / 64, 1e3 / 50],
            [0.032, 0.3, 2.2, 15.6, 20], 0.02)
assert near([10_000 * 5 / 6.6, 5 + 80_000 / 50e3], [7_600, 6.6])
# The roofline.
assert near([80 / 120, 40 / 1.5, 20 / 1.5], [0.67, 26.7, 13.3])
assert near([594 / 600, 6 / 6.7, 4 * 8192 * 128 / 1e6], [0.99, 0.90, 4.2])
a, b = 16_000 * 4096, 4096 ** 2
assert near([2 * 16_000 * b, 2 * (2 * a + b), 2 * 16_000 * b / (2 * (2 * a + b))],
            [5.37e11, 295.7e6, 1816])
# Blocks: three small counts, and the block for the H100.
moved = lambda n, b: 2 * n ** 3 / b + n ** 2
assert (moved(4, 1), moved(4, 2), moved(100, 20)) == (144, 80, 110_000)
assert near([2 * 295, 3 * 590 ** 2 * 2 / 1e6, 2 * 3 ** 0.5], [590, 2.1, 3.46])
# Launches, fusion, shapes, formats.
assert near([8 / 5.333, 1 / (0.6 / 2 + 0.4 + 0.03), 11 / 3], [1.5, 1.37, 3.67])
assert 786 * 64 == 50_304 and near([256 / 264, 12 / 3.35, 4 / 3.35], [0.97, 3.6, 1.2])
# The trace of the step.
before, after = [120, 330, 110, 130, 70, 40], [0, 330, 50, 60, 15, 25]
assert (sum(before), sum(after)) == (800, 480)
assert near([work / 0.33 / 989e12, work / 0.8 / 989e12, work / 0.48 / 989e12],
            [0.59, 0.243, 0.404])
assert near([480 / 315, 800 / 635, 1 / (0.8625 + 0.0625), 1 / 0.8625],
            [1.52, 1.26, 1.081, 1.16])
assert 4096 * 1024 * 8 == 33_554_432 and near(33_554_432 / 800e9, 41.9e-6)
# Host and checkpoints.
assert near([16_000 * 4 / 0.48 / 1e3, 2_000 * 1e5 * 1024 / 1e9, 14 / 20],
            [133, 205, 0.7])
mtbf = 50_000 / 1024 * 3600
assert near([mtbf / 3600, (48 * mtbf) ** 0.5, (48 / mtbf) ** 0.5, (480 / mtbf) ** 0.5],
            [48.8, 2_905, 0.0165, 0.052])
# Links and collectives.
layer = 16_000 * 4096 * 2
assert near([160 * layer / 450e9, 160 * layer / 50e9], [0.0466, 0.419])
ring = lambda S, p, beta, alpha=5e-6: 2 * (p - 1) * alpha + 2 * (p - 1) / p * S / beta
assert near([64 * 5e-6 * 50e9, 1024 * 5e-6 * 50e9], [16e6, 256e6])
assert near([ring(4e9, 8, 450e9, 0), ring(0.5e9, 128, 50e9, 0), ring(4e9, 1024, 50e9)],
            [15.6e-3, 19.8e-3, 170e-3])
assert near([4 / 0.017, 1.75 * 4 / 0.017, 448 / 50, 504 / 450], [235, 412, 9.0, 1.12])
assert near([ring(1e8, 16, 50e9), 4 * (5e-6 + 2e-3), 8 * 5e-6 + 3.75e-3],
            [3.9e-3, 8.0e-3, 3.79e-3])
# Halving and doubling with the four lists of the text.
lists = np.array([1, 10, 100, 1000])[:, None] * np.array([1, 2, 3, 4])
step1 = [lists[0, :2] + lists[2, :2], lists[1, :2] + lists[3, :2],
         lists[0, 2:] + lists[2, 2:], lists[1, 2:] + lists[3, 2:]]
assert [list(x) for x in step1] == [[101, 202], [1010, 2020], [303, 404], [3030, 4040]]
assert (step1[0] + step1[1]).tolist() + (step1[2] + step1[3]).tolist() == \
    lists.sum(0).tolist() == [1111, 2222, 3333, 4444]
# Fat trees and random paths.
assert (4 ** 3 // 4, 5 * 4 ** 2 // 4, 64 ** 3 // 4, 5 * 64 ** 2 // 4) == \
    (16, 20, 65_536, 5_120)
at_least = lambda k: 1 - sum(math.exp(-1) / math.factorial(i) for i in range(k))
assert near([(63 / 64) ** 64, at_least(4), 64 * at_least(4), 64 * at_least(5),
             math.log(64) / math.log(math.log(64)), 8 * (1 - (7 / 8) ** 8)],
            [0.365, 0.019, 1.2, 0.234, 2.92, 5.25], 0.013)
# Scaling, stragglers, the diagnosis.
assert near([4e14 / 50e9, 4e14 / 7.6e9, 2.93 * 52_600 / 7_812, 49.6 / 19.8],
            [8_000, 52_600, 19.7, 2.5])
assert near([1 / (0.01 + 0.99 / 1024), 0.01 + 0.99 * 1024, 3.25 * 9.6, 0.641 * 200],
            [91.2, 1014, 31.2, 128])
# Power and cost.
clock = lambda cap: ((cap - 100) / 600) ** (1 / 3)
assert near([clock(400), clock(550), (100 / 1200) ** (1 / 3), 1.30 / (0.08 * 1.3),
             (12_600 / 1200) ** (1 / 3)], [0.794, 0.909, 0.437, 12.5, 2.19])
joule = 0.48 * 700 / 16_000 * 1e6
assert near([joule, joule / 3.6e6 * 1.3 * 0.08, 1.3 * 0.48 / 3600 / 0.016],
            [21_000, 0.0006, 0.0108], 0.02)
assert near([2307 / 7.38, 4000 / 22, 4000 / 989, 22 / 3.35], [313, 182, 4.04, 6.57])
new = np.array([330 / 4.04, 110 / 6.57, 25 / 6.57, 15])
assert near([new.sum(), 480 / 118, 15 / 118], [117.2, 4.1, 0.127], 0.01)
assert near([2 / 108, 5 / 324, 5 / 162], [0.0185, 0.0154, 0.0309])
# Five pairs of runs.
d = np.array([12, 3, 9, 15, 6])
error = d.std(ddof=1) / 5 ** 0.5
assert near([d.mean(), error, student.ppf(0.975, 4) * error], [9, 2.12, 5.9])
# Answers and exercises.
assert near([2 * 4096 ** 3 / 989e12, 0.35 * 2 / 3 / 0.7, 1 / 0.875],
            [139e-6, 0.333, 1.143])
assert near([16_384 ** 2 * 2 / 450e9, 16_384 ** 2 * 2 / 64e9, 16_384 ** 3 / 40e12],
            [1.2e-3, 8.4e-3, 0.110])
assert near([50 / 4 / 100 + 0.3 / 1.5 + 0.2, 1 / 0.525, 4 / 0.15, 38 / 0.6],
            [0.525, 1.9, 26.7, 63.3])
assert near([2 * 4096 ** 2 * 128 / (2 * (4096 ** 2 + 2 * 4096 * 128)), 5e9 / 2 ** 30,
             100 * 2048 * 1.5e9 / 1e12, 307.2 / 2], [120.5, 4.66, 307, 154])
assert near([2e9 / 30_000 ** 0.5, 8_000 * 128 / 500e-9, 2 / 0.09 * 2 * 31 / 32],
            [1.15e7, 2.05e12, 43.1])
assert near([2 * 7 / 8 * 8 / 450 + 2 * 15 / 16 / 50, 2 * 127 / 128 * 8 / 50,
             2 * 15 / 16 * 8 / 50], [0.0686, 0.3175, 0.3])
assert near([16 * (15 / 16) ** 16, math.factorial(16) / 16 ** 16], [5.7, 1.13e-6], 0.01)
m = round((9 * 1e9 / (5e-6 * 50e9)) ** 0.5)
assert m == 190 and near((10 + m - 1) * (5e-6 + 1e9 / m / 50e9), 21.9e-3)
assert near([400 / 426, 1600 / 1652, 1100 / 1000 * 0.104], [0.94, 0.97, 0.114])
print("all small examples agree")
```

## Fundamentals and follow-up

### Device and network bottlenecks

**Fundamentals.** Workers each send 1 GB of data over links with usable throughput 10 GB/s. What lower bound does link transfer alone give for each worker?

**Follow-up.** Compute takes 180 ms and communication takes 100 ms. Give the possible combined times for complete overlap and no overlap. How would you measure actual overlap?

### Worked solutions

**Fundamentals.** At least $1/10=0.1$ seconds, if the rate can be kept up and no other traffic uses the links. If each worker must also receive 1 GB, this can happen at the same time, as long as the 10 GB/s are meant per direction.

**Follow-up.** With complete overlap, the longer part decides: $\max(180,100)=180$ ms. Without overlap it is 280 ms. In between, everything is possible. To measure it, record the kernels and the communication of each worker on one common time axis. The exposed time is the union of both kinds of intervals minus the union of the kernels. Then also compare the duration of the kernels with and without communication at the same time, because the two may slow each other down.

## Further reading

**The roofline and traffic between memories.** Samuel Williams, Andrew Waterman and David Patterson, ["Roofline: an insightful visual performance model for multicore architectures"](https://digicoll.lib.berkeley.edu/record/136692) (Communications of the ACM, 2009). Tri Dao et al., ["FlashAttention"](https://arxiv.org/abs/2205.14135) (NeurIPS 2022), and Tri Dao, ["FlashAttention-2"](https://arxiv.org/abs/2307.08691) (2023). Quanfeng Lv et al., ["A roofline analysis of communication in distributed LLM inference"](https://arxiv.org/abs/2612.26201) (2026). Gregory Bolet et al., ["Estimating GPU roofline arithmetic intensity with off-the-shelf LLMs and compiler artifacts"](https://arxiv.org/abs/2611.32975) (2026). Wenbin Wang et al., ["KernelFuser"](https://arxiv.org/abs/2612.21258) (2026).

**Manuals and data sheets.** NVIDIA, [H100](https://www.nvidia.com/en-us/data-center/h100/), ["NVIDIA Hopper architecture in-depth"](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), [the DGX H100 user guide](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html), [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72.md), [CUDA graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html), [the guide for mixed precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html), [GPUDirect RDMA](https://networking-docs.nvidia.com/gpudirectrdma), [the settings of NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) (version 2.32.3) and [the bandwidths shown by its tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md), [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html). Google, [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x). PyTorch 2.16, [the notes on CUDA](https://docs.pytorch.org/docs/2.16/notes/cuda.html) and [torch.compile](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html).

**Collectives.** Rajeev Thakur, Rolf Rabenseifner and William Gropp, "Optimization of collective communication operations in MPICH" (International Journal of High Performance Computing Applications, 2005), the source of the classical analysis with the alpha–beta model. Zhiyi Hu et al., ["Demystifying NCCL"](https://arxiv.org/abs/2507.04786) (2025). Liangyu Zhao et al., ["ForestColl"](https://arxiv.org/abs/2402.06787) (2024). Namir Ballan and Reuven Cohen, ["DualColl"](https://arxiv.org/abs/2610.15704) (2026). Peiqing Chen et al., ["Don’t let a few network failures slow the entire AllReduce"](https://arxiv.org/abs/2606.01680) (2026). Hanan Shteingart et al., ["NCCL-BOT"](https://arxiv.org/abs/2611.11303) (2026).

**Networks.** Mohammad Al-Fares, Alexander Loukissas and Amin Vahdat, ["A scalable, commodity data center network architecture"](https://www.cs.princeton.edu/courses/archive/fall10/cos597B/papers/fattree-sigcomm08.pdf) (SIGCOMM 2008). Christian Hopps, [RFC 2992](https://www.rfc-editor.org/rfc/rfc2992) (2000), on equal-cost paths. Adi Gangidi et al., "RDMA over Ethernet for distributed AI training at Meta scale" (SIGCOMM 2024), with [a report by the company](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/). Kun Qian et al., ["Alibaba HPN: a data center network for large language model training"](https://atscaleconference.com/?p=533620) (SIGCOMM 2024). Weiyang Wang et al., ["Rail-only"](https://arxiv.org/abs/2307.12169) (2023). Tommaso Bonato et al., ["REPS"](https://arxiv.org/abs/2407.21625) (2024). Sarah McClure et al., ["Load balancing for AI training workloads"](https://arxiv.org/abs/2507.21372) (2025) and ["Ofan: optimal load balancing for AI training"](https://arxiv.org/abs/2610.07230) (2026). Torsten Hoefler et al., ["Ultra Ethernet’s design principles and architectural innovations"](https://arxiv.org/abs/2508.08906) (2025), and [the announcement of version 1.0](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale/). Norman Jouppi et al., ["TPU v4"](https://arxiv.org/abs/2304.01433) (2023) and ["Google’s training supercomputers from TPU v2 to Ironwood"](https://arxiv.org/abs/2606.15870) (2026). Arno Troch et al., ["Flux"](https://arxiv.org/abs/2609.25949), and Xinchi Han et al., ["Minimizing optical circuit reconfigurations for concurrent collectives"](https://arxiv.org/abs/2611.34759) (both 2026).

**Large training jobs.** Deepak Narayanan et al., ["Efficient large-scale language model training on GPU clusters using Megatron-LM"](https://arxiv.org/abs/2104.04473) (2021). Yanli Zhao et al., ["PyTorch FSDP"](https://arxiv.org/abs/2304.11277) (2023). Ziheng Jiang et al., ["MegaScale"](https://arxiv.org/abs/2402.15627) (2024). Arthur Douillard et al., ["DiLoCo"](https://arxiv.org/abs/2311.08105) (2023). Jinkun Lin et al., ["Understanding stragglers in large model training using what-if analysis"](https://arxiv.org/abs/2505.05713) (2025). Jiasheng Zhou et al., ["ARGUS"](https://arxiv.org/abs/2606.20374) (2026). Boyi Jia et al., ["PrismLLM"](https://arxiv.org/abs/2605.15617) (2026). Jacob Austin et al., ["How to scale your model"](https://jax-ml.github.io/scaling-book/) (Google DeepMind, 2025), a free book that uses the same kind of calculation for TPUs and GPUs.

**Power and cost.** Pratyush Patel et al., ["POLCA"](https://arxiv.org/abs/2308.12908) (2023). Bole Ma et al., ["The illusion of power capping in LLM decode"](https://arxiv.org/abs/2605.11999) (2026). Anshu Raina et al., ["When power is the limit"](https://arxiv.org/abs/2612.35957) (2026). Luiz André Barroso, Urs Hölzle and Parthasarathy Ranganathan, *The Datacenter as a Computer* (3rd edition, 2018).

**In this book.** Chapters 38 and 39 explain the programming of GPUs and of the important kernels, Chapter 40 memory and number formats, Chapters 41 and 42 the parallel methods, Chapter 43 the practice of large training jobs, Chapter 46 models that fit the hardware, Chapter 75 training pipelines, Chapter 76 serving, Chapter 89 platforms for large models, Chapter 90 pretraining, and Chapter 145 networks and operating systems in general.

**What was checked.** The abstracts of all papers that are linked to arXiv were read in December 2026, and the statements in this chapter were compared with them. The complete papers were not read, and none of their results was repeated. The pages of NVIDIA, Google, PyTorch, Meta and the Ultra Ethernet Consortium were read in the same month, mostly as machine-made summaries with quotations, and long pages only in part. Of the paper on fat trees, single passages were read. The abstract of the paper by Qian et al. was read as a summary on the page of a conference. Of the RFC only the title and the abstract were read. The articles by Williams et al. and Thakur et al., the books and the SIGCOMM paper of Gangidi et al. were not opened. For the formulas from them, the derivations and programs of this chapter are the evidence. That priority flow control can spread a jam, how RDMA cards treat losses, and what the single tools of NVIDIA show is common technical knowledge and was not checked again in a primary source. The number of 4,096 operations per tick and SM and the 128 bytes per tick for the shared memory are taken from Chapter 38. The first is confirmed by the peak on the data sheet.

Measured on our own machine were only the programs that say so: on a processor Intel Core i9-12900KF and a graphics card GeForce RTX 3090, with PyTorch 2.8, in December 2026. No program ran on an H100, on several accelerators or on a real cluster network. The step times of Nora's team, the 5 microseconds per message and per launch, the memory latency of 600 ns, all prices, the static power, and the incident are invented or assumed, as the text says.

The questions marked as reported come from PracHub: [the profiler traces](https://prachub.com/interview-questions/diagnose-a-pytorch-training-bottleneck-from-profiler-traces) (IMC), [the sharded matrix product](https://prachub.com/interview-questions/performance-model-a-sharded-matrix-multiply-flops-memory-network-and-roofline) (Anthropic) and [the product on two GPUs](https://prachub.com/interview-questions/design-multi-gpu-matrix-multiplication) (Google). The question on fusion follows [an article on the same site](https://prachub.com/resources/gpu-roofline-interview-what-does-fusion-change), which names no company, and the trace with a late rank is similar to [another one](https://prachub.com/resources/gpu-training-interview-data-loading-or-all-reduce). The origin of these questions was not verified. The wording and the answers are ours. The years are those shown on the pages, which need not be the years of the interviews.

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05); [D10: Large-model training systems](source:D10).
