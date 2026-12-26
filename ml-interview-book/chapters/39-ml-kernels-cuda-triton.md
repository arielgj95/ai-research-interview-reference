# Writing ML kernels in CUDA and Triton

Lena stores the weights of a language model in 4 bits instead of 16. The file is now almost four times smaller. She expects the matrix product to run faster too, because one token at a time is limited by reading the weights. She writes the kernel, checks the results, and measures: 0.90 milliseconds, where the old version with 16 bits needed 0.18. Her kernel is five times *slower*. Then she changes nothing in the arithmetic and nothing in the number of bytes. She only stores the same half-bytes in another order. Now the kernel needs 0.09 milliseconds, ten times less than before and half of what 16 bits need.

We measured this story for the present chapter, and it contains the main theme. A kernel for machine learning is rarely slow because of its formulas. It is slow because numbers travel too often, or in an order that the machine does not like. So we shall ask the same question again and again: *which intermediate numbers must really go to the large slow memory, and which can stay near the arithmetic or be calculated a second time?*

We begin with four words that attend to four words. The whole calculation fits on a sheet of paper, and we count every number that moves. From this small table we develop online softmax, FlashAttention, its backward pass, and its successors. Then come normalization, activations, the loss with a large vocabulary, quantized products, optimizers and mixtures of experts. After that we write kernels in Triton, look at what its compiler decides, compare compilers and libraries, and test kernels. The end shows how to answer "write a kernel for X" in an interview.

**What you should know.** Chapter 38 explains the machine: threads, warps, blocks, shared memory, the roofline and Little's law. We use its words and its RTX 3090, and refer to its derivations instead of repeating them. Chapter 16 explains what attention is for, Chapter 6 how computers round, and Chapter 40 how much memory training needs.

**Where the numbers come from.** As in Chapter 38 there are several sources, and we say which one is meant. The *older run* means the CUDA kernels of [cuda/kernels.cu](../cuda/kernels.cu) and the two Triton listings of the earlier edition, on an NVIDIA RTX 3090. The *December run* means new measurements for this edition, on the RTX 3090 with driver 580.178.04, PyTorch 2.8.0, Triton 3.4.0, and nvcc 11.8.89 for the CUDA part. The programs are [cuda/measure_ch39.py](../cuda/measure_ch39.py) with its kernels in [cuda/kernels39.py](../cuda/kernels39.py), and [cuda/exp_ch39.cu](../cuda/exp_ch39.cu). The card also drove a desktop. Each time is the median of 15 repetitions on the clock of the device; the program was started three times, and we quote the median of the three medians. The programs called *laboratory* run without a graphics card. They count and check, and measure no speed. Everything about newer chips comes from papers and documents, and we name them.

## Four queries and four keys

### The table of scores

In attention every position asks a question, the **query**, and offers a **key** and a **value** (Chapter 16). The query of one position is compared with all keys. This gives a row of scores. The softmax turns the row into weights that add up to one. The output is the average of the values with these weights.

We take four positions and vectors with two entries:

| position | query | key | value |
|---|---|---|---|
| 0 | (1, 0) | (0, 1) | (1, 4) |
| 1 | (0, 1) | (1, 0) | (2, 3) |
| 2 | (1, 1) | (1, 1) | (3, 2) |
| 3 | (2, 0) | (2, 0) | (4, 1) |

The score of a query and a key is their inner product. For query 3 and key 3 it is $2\cdot2+0\cdot0=4$. The whole table is

| | key 0 | key 1 | key 2 | key 3 |
|---|---:|---:|---:|---:|
| query 0 | 0 | 1 | 1 | 2 |
| query 1 | 1 | 0 | 1 | 0 |
| query 2 | 1 | 1 | 2 | 2 |
| query 3 | 0 | 2 | 2 | 4 |

Usually the scores are divided by the root of the vector length and then put into $e^s$. To be able to calculate by hand we count the scores in units of $\ln2$. Then $e^{s\ln2}=2^s$, and all weights are powers of two. (Any positive factor would do. It only changes the scale.)

Take the last row. The scores 0, 2, 2, 4 become the weights 1, 4, 4, 16. Their sum is 25. So the first entry of the output is

```math
\frac{1\cdot1+4\cdot2+4\cdot3+16\cdot4}{25}=\frac{85}{25}=3.4 .
```

The other three rows give 27/9 = 3, 14/6 ≈ 2.333 and 34/12 ≈ 2.833. (The second entry is always 5 minus the first, because the two entries of each value add up to 5.)

### Three kernels move 96 numbers

The obvious program uses three kernels, one after another. A **kernel** is a program that many threads of the graphics processor execute together. What a kernel leaves in its registers and in its shared memory is lost when it ends. So each result must go to the **global memory**, the large and slow memory of the card, and the next kernel must fetch it there.

| kernel | reads | writes | numbers moved |
|---|---|---|---:|
| scores | Q and K, 8 + 8 | S, 16 | 32 |
| softmax | S, 16 | P, 16 | 32 |
| average | P and V, 16 + 8 | O, 8 | 32 |

Together these are 96 numbers. Inputs and output have only 32. The other 64 are the table of scores S and the table of weights P, each written once and read once. Nobody has asked for these two tables. They exist only because the work was cut into three programs.

With 4 positions this is harmless. But the tables grow with the *square* of the length. For $N$ positions and vectors of length $d$, inputs and output have $4Nd$ numbers and the two round trips $4N^2$. With 8,192 positions and $d=64$ these are 2 million against 268 million.

### The same result in tiles

Now one single kernel does everything. It cannot hold the whole table, so it works in **tiles**, small rectangles of the table, here two queries by two keys. The first program takes the queries 0 and 1, the second the queries 2 and 3. Each goes over the keys 0 and 1, and then 2 and 3.

There is a difficulty. After the first tile we do not yet know the largest score of the row, nor the sum of its weights. How can we begin with the softmax? We keep three things per row: the largest score so far, $m$; the sum of the weights so far, $l$, measured relative to $m$; and the weighted sum of the values so far, $o$, on the same scale.

Follow query 3, whose scores are 0, 2 | 2, 4. In the first tile the largest score is 2. Relative to it, the weights are $2^{0-2}=0.25$ and $2^{2-2}=1$. So $l=1.25$, and for the first entry of the values $o=0.25\cdot1+1\cdot2=2.25$.

In the second tile the largest score is 4. The new reference is 4. All old weights were measured relative to 2, so they are now too large by the factor $2^{4-2}=4$. We divide both old sums by 4 and add the new weights $2^{2-4}=0.25$ and $2^{4-4}=1$:

```math
l=\frac{1.25}4+0.25+1=1.5625,\qquad o=\frac{2.25}4+0.25\cdot3+1\cdot4=5.3125 .
```

At the end we divide: 5.3125/1.5625 = 3.4. This is exactly the result from above. Not one score has left the fast memory.

And the traffic? The first program reads its two queries (4 numbers), all keys and values (16), and writes two outputs (4). These are 24. The second needs the same, so together 48 instead of 96. The keys and values were now read *twice*, once by each program. This is the price, and it falls when a program takes more queries at once.

![The table of scores in tiles of two by two. In the forward pass a block owns query rows, in the backward pass it owns key columns.](../diagrams/attention-tiles.svg)

The next program carries out both versions and counts every number that crosses the border of the slow memory.

```python
import numpy as np

# Scores are counted in units of ln 2, so that e^score is a power of two.
Q = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], dtype=float)
K = np.array([[0, 1], [1, 0], [1, 1], [2, 0]], dtype=float)
V = np.array([[1, 4], [2, 3], [3, 2], [4, 1]], dtype=float)

class SlowMemory:
    """Hands out and takes back arrays, and counts every number that moves."""
    def __init__(self, **arrays):
        self.data = dict(arrays)
        self.moved = 0
    def read(self, name, rows=slice(None)):
        part = self.data[name][rows]
        self.moved += part.size
        return part.copy()
    def write(self, name, value, rows=slice(None)):
        self.data[name][rows] = value
        self.moved += np.size(value)

def three_kernels(mem):
    n = len(mem.data["Q"])
    for name in "SP":
        mem.data[name] = np.empty((n, n))
    mem.data["O"] = np.empty_like(mem.data["Q"])
    mem.write("S", mem.read("Q") @ mem.read("K").T)
    s = mem.read("S")
    w = 2.0 ** (s - s.max(1, keepdims=True))
    mem.write("P", w / w.sum(1, keepdims=True))
    mem.write("O", mem.read("P") @ mem.read("V"))

def in_tiles(mem, size, causal=False, trace=None):
    n = len(mem.data["Q"])
    mem.data["O"] = np.empty_like(mem.data["Q"])
    for first in range(0, n, size):
        rows = np.arange(first, min(first + size, n))
        q = mem.read("Q", rows)
        m = np.full(len(rows), -np.inf)
        l = np.zeros(len(rows))
        o = np.zeros_like(q)
        for start in range(0, first + size if causal else n, size):
            keys = np.arange(start, min(start + size, n))
            k, v = mem.read("K", keys), mem.read("V", keys)
            s = q @ k.T
            if causal:
                s = np.where(keys[None, :] <= rows[:, None], s, -np.inf)
            new = np.maximum(m, s.max(1))
            p = 2.0 ** (s - new[:, None])
            shrink = 2.0 ** (m - new)
            l = shrink * l + p.sum(1)
            o = shrink[:, None] * o + p @ v
            m = new
            if trace in rows:
                i = trace - first
                print(f"  row {trace}, keys {keys}: m = {m[i]:.0f}, l = {l[i]},"
                      f" first weighted value = {o[i, 0]}")
        mem.write("O", o / l[:, None], rows)

mem = SlowMemory(Q=Q, K=K, V=V)
three_kernels(mem)
full, plain = mem.data["O"].copy(), mem.moved
print("scores\n", mem.data["S"].astype(int))
print("first output column:", full[:, 0].round(4), " numbers moved:", plain)
for size in (1, 2, 4):
    mem = SlowMemory(Q=Q, K=K, V=V)
    in_tiles(mem, size, trace=3 if size == 2 else None)
    assert np.allclose(mem.data["O"], full)
    print(f"tiles of {size}: numbers moved {mem.moved}")
mem = SlowMemory(Q=Q, K=K, V=V)
in_tiles(mem, 2, causal=True)
print("causal, tiles of 2: numbers moved", mem.moved, " output",
      mem.data["O"][:, 0].round(4))
```

| version | numbers moved |
|---|---:|
| three kernels | 96 |
| one kernel, tiles of 1 | 80 |
| one kernel, tiles of 2 | 48 |
| one kernel, tiles of 4 | 32 |
| one kernel, tiles of 2, causal | 40 |

Look at the two lines for row 3 in the output. They show 1.25 and 2.25, then 1.5625 and 5.3125, as we calculated. With tiles of 4 the whole table fits, and only inputs and output move. With tiles of 1, each query runs alone over all keys, and the gain is small.

In the last line each position may only look at itself and at earlier positions. This is the **causal mask** of a language model. The first program then does not need the keys 2 and 3 at all, and the traffic falls to 40.

These few lines contain everything that FlashAttention does. The rest of the chapter makes each step precise.

**Quick exercise.** How many numbers move with tiles of 2 if there are 8 positions instead of 4, still with vectors of length 2?

**Solution.** There are four programs. Each reads 4 numbers of the queries, 32 of keys and values, and writes 4. These are 160. Three kernels would move $4\cdot8\cdot2+4\cdot64=320$.

## Why ML needs custom kernels

### Where the time goes

Libraries already provide fast matrix products and convolutions. So why should anybody write a kernel?

Look at one layer of a Transformer. Besides the matrix products there are normalizations, activation functions, additions of the residual path, softmax, dropout, rotary position embeddings, and later the update by the optimizer. Each of these does a few operations per number. Each, run as a separate kernel, reads its inputs from global memory and writes its result back. In the language of Chapter 38 these kernels are **memory-bound**: a multiplication takes far less time than the journey of its operands. On the RTX 3090 a number should be used for about 150 operations before the arithmetic becomes the limit. An activation function uses it for about ten.

The remedy is **fusion**: put several operations into one kernel, so that the numbers between them stay in registers or shared memory. Attention is the extreme case. The first FlashAttention did not save operations. It even calculated some things twice. It saved bytes.

### The fusion budget

How much can fusion save? Two kernels run one after another. The first writes $n$ numbers in FP32, the second reads them. Merged, these $n$ numbers stay on the chip. This saves $4n$ bytes of writing, $4n$ bytes of reading, and one launch.

We tested it with a chain that occurs in every network: add a bias, apply the activation function GELU, multiply by one half, add a residual. In PyTorch without a compiler these are four kernels. They move 3 + 2 + 2 + 3 = 10 numbers per element: each addition reads two and writes one, and each function reads one and writes one. The fused kernel reads three and writes one, so 4. We expect a factor of 2.5 for long arrays. The December run:

| elements | four kernels | torch.compile | hand-written Triton kernel |
|---:|---:|---:|---:|
| about 1 million | 0.044 ms | 0.026 ms | 0.022 ms |
| about 17 million | 0.80 ms | 0.33 ms | 0.32 ms |
| about 67 million | 3.18 ms | 1.26 ms | 1.24 ms |

For the last row the factor is 2.56, as the count of bytes predicts. The other observation is more important. Our hand-written kernel is only about one percent faster than what `torch.compile` produced from one line of Python, and the ranges of the single runs overlap. Whoever writes a kernel for a chain of elementwise operations today competes with a compiler that needs one line. (For 4,096 and 65,536 elements the times are about 0.01 to 0.03 ms. They mostly consist of starting the kernels, and there the compiled version was even the slowest. We draw no conclusion from them.)

Fusion is not free. The merged kernel must keep more values alive at the same time. It may then need so many registers that fewer warps fit on the chip, or that values are moved out to memory. A merged kernel can also have less parallel work. And the intermediate result may be needed elsewhere, for example in the backward pass, which must then calculate it again. Finally the saved bytes must matter. If this traffic is 3 percent of the training step, the step becomes at most 3 percent faster.

Two examples show the difference. A matrix product followed by bias and GELU is easy to fuse: when the product of a tile is finished, its sums lie in registers, and the two operations are applied before they are stored. Such an attachment is called an **epilogue**. A matrix product followed by the sum over a whole column of the result is hard. No single block owns the column, so blocks would have to wait for each other.

### When not to write one

Most of the time the right answer is: not at all. Ask these questions in this order. Does a library have the operation in the required format? Then use it. Is it a chain of elementwise operations and reductions? Then try the compiler. How large is the share of the time? By Amdahl's law (Chapter 38), an operation with a share of 5 percent can give at most 5 percent.

A kernel of one's own is justified by one of four reasons. The *algorithm* is one that a compiler does not find, such as online softmax. The *format* is not supported, such as 4-bit weights with one scale per group. The *shape* is unusual, for example thousands of small products of different size. Or the *memory* does not suffice for the intermediate results, as with the loss over a large vocabulary. And it has a price beyond the writing: tests, new versions for new chips, and errors that show no message.

## Softmax

### Stable softmax and its passes

For a row of $n$ finite scores $x_1,\dots,x_n$, softmax gives $`y_j=e^{x_j}/\sum_ie^{x_i}`$. Written like this it fails for large scores. In FP32, $e^{89}$ is already larger than the largest number, about $3.4\cdot10^{38}$. The result would be infinity divided by infinity.

The remedy subtracts the largest score $m$ first. This changes nothing, because every term above and below the fraction is divided by the same $e^m$ (Chapter 2):

```math
y_j=\frac{e^{x_j-m}}{\ell},\qquad m=\max_ix_i,\qquad \ell=\sum_ie^{x_i-m}.
```

Now all exponents are at most zero, so each term lies between 0 and 1. The largest is exactly 1, so $\ell\ge1$, and we never divide by zero.

How often must the row be read? For the largest score one needs all scores. For the sum one needs $m$ and again all scores. For the results one needs $\ell$ and again all scores. Done naively these are three readings and one writing. If the row fits into the registers of a warp or into shared memory, one reading suffices: load the row, and do all three passes on the copy. This is a good solution for rows of up to a few thousand numbers. One warp takes one row, or for longer rows one block takes one row.

What if the row does not fit? Or if, as in attention, the scores do not exist in memory at all but arise piece by piece?

### Online softmax

Then we calculate the largest score and the sum together, in a single pass. We already did this on paper. Let $m$ and $\ell$ be the values for the numbers seen so far, and let $x$ be the next number. Then

```math
m'=\max(m,x),\qquad \ell'=\ell\thinspace e^{m-m'}+e^{x-m'}.
```

The old sum was measured relative to $m$. The factor $e^{m-m'}$ converts it to the new reference. If the maximum does not grow, the factor is $e^0=1$.

**Example.** The numbers 2, 1, 5 arrive in this order. After 2: $m=2$ and $\ell=1$. After 1: $m=2$ and $\ell=1+e^{-1}\approx1.368$. After 5: $m'=5$ and $\ell'=1.368\cdot e^{-3}+1\approx1.068$. Directly: $e^{-3}+e^{-4}+1\approx1.068$.

One can also combine two parts. Let $A$ and $B$ be two groups of numbers without common members, with the states $(m_A,\ell_A)$ and $(m_B,\ell_B)$. The state of all numbers together is

```math
m=\max(m_A,m_B),\qquad \ell=\ell_A\thinspace e^{m_A-m}+\ell_B\thinspace e^{m_B-m}.
```

*Correctness.* The state of a group is right if $\ell_A$ is the sum of $e^{x_j-m_A}$ over its members. We multiply this sum by $e^{m_A-m}$ and take the factor into every term:

```math
\ell_A\thinspace e^{m_A-m}=\sum_{j\in A}e^{x_j-m_A}\thinspace e^{m_A-m}=\sum_{j\in A}e^{x_j-m}.
```

The reference $m_A$ has disappeared. The same happens for $B$. So $\ell$ is the sum of $e^{x_j-m}$ over all members of both groups, and $m$ is the maximum of all. This is the right state of the union. The first formula is the special case in which $B$ is a single number, whose state is $(x,1)$.

From this follows a useful fact. The state of a group depends only on which numbers are in it, not on the way it was calculated. So threads, warps or blocks may each take a part and combine their states in any order, in pairs, like the sum in Chapter 38. For exact numbers the result is always the same. In a computer the last digits depend on the order, because of rounding. The exponents $m_A-m$ and $m_B-m$ are never positive, so nothing can overflow. Milakov and Gimelshein described this method in 2018.

An **empty group** has $m=-\infty$ and $\ell=0$. Here one must be careful. If both groups are empty, the exponent is $-\infty-(-\infty)$, which is not a number, and this NaN then spreads. So an empty group is treated separately: the other state is the result.

### A softmax kernel in CUDA

This is the kernel of the older run. Each warp handles one row. Lane 0 takes the columns 0, 32, 64 and so on, lane 1 the columns 1, 33, 65, and so on.

```cpp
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
```

The first loop is the formula for a single number, carried out by each lane for its own columns. The second loop combines the 32 states with shuffles, first between lanes at distance 16, then 8, 4, 2 and 1. The comparison with minus infinity is needed for rows with fewer than 32 columns. Then some lanes have seen nothing. After five rounds all lanes know $m$ and the sum, and the last loop writes the results.

Note what the kernel does *not* save. It reads the row twice, once for the state and once for the results, and it calculates every exponential twice. The second reading may come from a cache. Against a reference in FP64, with rows of 1,000 scores with standard deviation 5, its largest error was $2.7\cdot10^{-7}$.

**Quick exercise.** Three lanes hold the states (3, 1), (minus infinity, 0) and (5, 1.5). What is the combined state?

**Solution.** The second lane is empty and is skipped. The maximum is 5, and the sum is $e^{-2}+1.5\approx1.635$.

## Attention and FlashAttention

### The IO problem

Now the same with symbols. For one head, attention calculates

```math
S=\frac{QK^\top}{\sqrt d},\qquad P=\mathrm{softmax}(S)\ \text{row by row},\qquad O=PV .
```

$Q$, $K$ and $V$ have $N$ rows, one per position, and $d$ columns, where $d$ is the size of the head. $S$ and $P$ have $N$ rows and $N$ columns.

As three kernels, this writes and reads both tables. With $N=8{,}192$ and 2 bytes per number, one table takes 128 MiB (a MiB has $2^{20}$ bytes). For 32 heads and a batch of 8 there are 256 tables, 32 GiB together, more than the whole memory of an RTX 3090. So this way of calculating limits the length of the sequence through the *memory size*, and the speed through the *memory traffic*.

The arithmetic is $4N^2d$ operations: for each of the $N^2$ pairs $d$ multiply-adds for the score and $d$ for adding the weighted value, and each multiply-add counts as two. This work remains in every exact method. Long sequences stay expensive. FlashAttention removes the tables and not the operations.

### Tiling with online softmax

FlashAttention (Dao and colleagues, 2022) is our calculation on paper, in general form. Split the queries into blocks of $B_r$ rows and the keys and values into blocks of $B_c$ rows. The letters stand for rows and columns of the score table. Take one block of queries, $Q_i$, and go over all blocks $K_j,V_j$. For each query row we keep in fast memory the largest score so far $m$, the sum $\ell$, and the weighted sum of the values $\tilde o$, a vector with $d$ entries. At the beginning they are $-\infty$, 0 and 0.

For each block $j$ first calculate the scores of the tile and the new maximum of each row:

```math
S_{ij}=\frac{Q_iK_j^\top}{\sqrt d},\qquad m'=\max\left(m,\ \text{largest score of the row in the tile}\right).
```

Then the weights relative to this maximum, and the new sums:

```math
\tilde P=e^{S_{ij}-m'},\qquad \ell'=e^{m-m'}\ell+\text{row sums of }\tilde P,\qquad \tilde o'=e^{m-m'}\tilde o+\tilde PV_j .
```

After the last block, the output row is $\tilde o/\ell$. In addition the kernel saves one number per row,

```math
L=m+\ln\ell .
```

What is this number? $\ell=\sum_je^{s_j-m}$, so $e^L=e^m\ell=\sum_je^{s_j}$. $L$ is the logarithm of the sum of the exponentials of the whole row, the **log-sum-exp**. The backward pass needs it, as we shall see.

**Why is the result exact?** We claim: after each block, $\tilde o=\sum_je^{s_j-m}v_j$, where the sum runs over all keys seen so far. The argument is the one for $\ell$. Multiplying the old sum by $e^{m-m'}$ turns every $e^{s_j-m}$ into $e^{s_j-m'}$, and then the terms of the new tile are added on the same scale. At the end $\tilde o$ and $\ell$ contain all keys, and

```math
\frac{\tilde o}{\ell}=\frac{\sum_je^{s_j-m}v_j}{\sum_je^{s_j-m}}=\sum_jP_jv_j .
```

This is the definition of attention. Nothing has been neglected. FlashAttention is exact except for rounding, unlike the approximate methods that leave out scores.

A frequent wrong idea is to take the softmax of each tile and average the results. Our row with the scores 0, 2 | 2, 4 shows the error. The first tile alone gives the average $(0.25\cdot1+1\cdot2)/1.25=1.8$, the second $(0.25\cdot3+4)/1.25=3.8$. Their mean is 2.8 and not 3.4. The second tile must count more, because its scores are higher. This information is in $m$ and $\ell$.

**A check on the card.** The CUDA kernel `flash_attn_fwd` in [cuda/kernels.cu](../cuda/kernels.cu) follows the formulas in the simplest way. One thread handles one query row and keeps its $d$ sums in registers. The tiles of keys and values lie in shared memory for all threads of the block. In the older run it agreed with a reference in FP64 to $5\cdot10^{-7}$, for full and causal attention with 300 positions and $d=64$. The number 300 was chosen on purpose. It is no multiple of the tile, so the edges are tested too.

### Practice merging two blocks of logits

A row has the scores (1, 2) in the first block and (3, 4) in the second, now with the ordinary base $e$. After the first block the maximum is 2 and the denominator is $e^{-1}+1$. The second block raises the maximum to 4. So the earlier sum is multiplied by $e^{-2}$ and becomes $e^{-3}+e^{-2}$. The second block adds $e^{-1}+1$ on the new scale. The full denominator is $e^{-3}+e^{-2}+e^{-1}+1$, exactly what one gets by subtracting 4 from all four scores.

With the values 10, 20, 30, 40 the numerator on this scale is $10e^{-3}+20e^{-2}+30e^{-1}+40$. Divide only after the last block. If a third block were completely masked, its contributions to both sums would be zero, and the state must stay as it is.

### What happens when a tile has no allowed keys?

A mask forbids certain pairs. The forbidden scores are set to $-\infty$, so that their weight is $e^{-\infty}=0$. The formulas above silently assume that each row has at least one allowed score so far. A tile without allowed keys has the sum zero and contributes nothing. Skip it. If the running state is still empty and the next tile has allowed keys, start with the state of that tile. In particular, never calculate $-\infty-(-\infty)$ to rescale an empty state.

And if the *whole* row has no allowed key? This happens for example for a padding position. Then the softmax is undefined, because its weights cannot add up to one. One has to fix a rule. The programs of this chapter return the value zero and mark the row by $\ell=0$ or $L=-\infty$, and the backward pass sends no gradient through it.

**Practice.** A row sees an empty tile, then one allowed key with score 0 and value 2, then one with score $\ln3$ and value 10. The first state is empty. The next tile gives the maximum 0, the denominator 1 and the weighted value 2. In the last tile the maximum becomes $\ln3$, so both old sums are divided by three. The new denominator is $1/3+1$, the new weighted value $2/3+10$. Their ratio is 8, the same as with the weights 1/4 and 3/4.

```python
import numpy as np


def row_tile_state(scores, values, permitted):
    if not np.any(permitted):
        return -np.inf, 0.0, np.zeros(values.shape[1], dtype=values.dtype)
    allowed_scores = scores[permitted]
    peak = allowed_scores.max()
    weights = np.exp(allowed_scores - peak)
    return peak, weights.sum(), weights @ values[permitted]


def merge_row_states(left, right):
    left_peak, left_mass, left_value = left
    right_peak, right_mass, right_value = right
    if left_mass == 0:
        return right
    if right_mass == 0:
        return left
    peak = max(left_peak, right_peak)
    left_weight = np.exp(left_peak - peak)
    right_weight = np.exp(right_peak - peak)
    return (peak,
            left_weight * left_mass + right_weight * right_mass,
            left_weight * left_value + right_weight * right_value)


def finish_row(state):
    _, mass, weighted = state
    return weighted / mass if mass > 0 else weighted


values = np.array([[999.0], [2.0], [10.0]])
scores = np.array([-np.inf, 0.0, np.log(3)])
empty_tile = row_tile_state(scores[:1], values[:1], np.array([False]))
low_tile = row_tile_state(scores[1:2], values[1:2], np.array([True]))
high_tile = row_tile_state(scores[2:], values[2:], np.array([True]))
state = merge_row_states(merge_row_states(empty_tile, low_tile), high_tile)
np.testing.assert_allclose(finish_row(state), [8.0])
np.testing.assert_array_equal(finish_row(merge_row_states(empty_tile, empty_tile)), [0.0])
```

The first value is 999 and must never appear in a result. The last test merges two empty states. Try to replace `left_mass == 0` by a calculation with the infinite maximum, and the test fails.

### IO complexity

How many numbers does tiling move in general? We count transfers between the global memory (called HBM in most papers, after its type) and the fast memory on the chip. Let $M$ be the number of entries that fit into the fast memory. Convert bytes first: 64 KiB hold 32,768 entries of 2 bytes. Real kernels mix formats. Inputs have 2 bytes, the sums 4. For the size of a real tile use bytes.

**Algorithm 1 of the paper.** The first FlashAttention put the *keys* outside. It loads a block of $B_c$ keys and values, about $M/d$ rows, and lets all query blocks pass by. Each query row meets the first block of keys, then later the second, and so on. In between its unfinished output, $m$ and $\ell$ must be stored in global memory. So the keys and values are read once, $2Nd$ entries. In every pass all queries are read and all unfinished outputs are read and written, about $3Nd$ entries. There are $N/B_c$ passes, about $Nd/M$. Together this is

```math
2Nd+3Nd\cdot\frac{Nd}M\approx\frac{3N^2d^2}M ,
```

if a block uses the whole memory $M$. With smaller blocks the constant grows. The paper states the order, $\Theta(N^2d^2/M)$, for $M$ between $d$ and $Nd$. (The sign $\Theta$ means: up to constant factors, for large sizes.) [FlashAttention, Algorithm 1 and Theorem 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf)

**The order used today.** Our calculation on paper had the *queries* outside. Then no unfinished output ever leaves the chip. FlashAttention-2 uses this order, and its author credits Philippe Tillet's version in Triton with it. Its traffic is derived in the part "in depth" below. The order of magnitude is the same.

What about the memory size? The scores and weights live only inside a tile. The saved numbers $L$ are $N$ entries, the output $Nd$. So the storage per head is of order $Nd$, linear in the length.

**Quick exercise.** Take $N=4096$, $d=64$ and $M=32{,}768$ entries. Use $B_c=M/(4d)$, so that room remains for the queries, the scores and the output. How many passes does Algorithm 1 need, and how many query entries does it read?

**Solution.** The block has $32{,}768/256=128$ rows, so there are $4096/128=32$ passes. Each reads $4096\cdot64=262{,}144$ query entries, together 8,388,608. The unfinished outputs add twice as much. Keys and values are read only once.

### Causal attention, masking, and variable lengths

With a causal mask a query sees only earlier keys. The table is a triangle. Tiles completely above the diagonal are skipped. With $T$ tiles in each direction, $T(T+1)/2$ of $T^2$ remain, for four tiles 10 of 16. For many tiles this approaches one half. The tiles on the diagonal are calculated completely, and the forbidden scores inside are replaced by $-\infty$.

Is it also twice as fast? In the December run with 8,192 positions the causal version needed 1.33 ms and the full one 2.29 ms, 58 percent. The kernel skips almost half of the tiles, but the programs now have different amounts of work. The first query block meets one tile, the last 128. If the long programs start last, a large part of the chip waits for them at the end. Such **load imbalance** is typical of masks. FlashAttention-4 therefore starts the long programs first (*longest processing time first*). Its authors report 4 to 14 percent more speed from this order alone on an H200.

**Several sequences in one batch.** Sequences have different lengths. One can fill the short ones up (**padding**), which wastes work, or write them one behind another into one long list (**packing**, Chapter 35). In a packed list no query may see keys of another sequence. A kernel for *variable lengths* gets a table with the beginning of each sequence. Each program looks up which rows and keys belong together, and calculates nothing else.

**Other masks.** A sliding window allows only the last $w$ keys. Again whole tiles are skipped. If a mask follows from the positions, as here, the kernel should calculate it from the indices. An arbitrary mask can be passed as a table of numbers that are added to the scores. But then a table with $N^2$ entries must be read again, and a part of the gain is lost.

### The backward pass by recomputation

Training needs the gradients of the loss with respect to $Q$, $K$ and $V$. Suppose that the later layers have already delivered the gradient for the output, $dO$. (We write $dX$ for the gradient of the loss with respect to $X$. It has the same shape as $X$.) We go backwards through the three steps (the rules are derived in Chapters 2 and 16).

From $O=PV$ follow the gradients of its two factors:

```math
dV=P^\top dO,\qquad dP=dO\thinspace V^\top .
```

Then through the softmax. A weight $P_{ij}$ depends on all scores of its row. For one row, the derivative of $P_{ik}$ with respect to $S_{ij}$ is $P_{ik}$ times (1 if $j=k$, else 0) minus $P_{ik}P_{ij}$. We multiply by $dP_{ik}$ and add over $k$:

```math
dS_{ij}=P_{ij}\thinspace dP_{ij}-P_{ij}\sum_kP_{ik}\thinspace dP_{ik}=P_{ij}\left(dP_{ij}-D_i\right),\qquad D_i=\sum_kP_{ik}\thinspace dP_{ik}.
```

$D_i$ is the average of the row of $dP$ with the attention weights. It seems to need the whole row. But it can be written differently. Insert $dP_{ik}=\sum_cdO_{ic}V_{kc}$ and exchange the sums:

```math
D_i=\sum_cdO_{ic}\sum_kP_{ik}V_{kc}=\sum_cdO_{ic}\thinspace O_{ic}.
```

It is the inner product of the output row with its gradient. Both are known before the backward pass begins. No table is needed. Finally, from $S=QK^\top/\sqrt d$,

```math
dQ=\frac{dS\thinspace K}{\sqrt d},\qquad dK=\frac{dS^\top Q}{\sqrt d}.
```

Everything is now a product of tables that can be cut into tiles, except that we need $P$. Storing it would bring back the $N^2$ numbers. The trick is to calculate it *again*. And this time it is easier than in the forward pass, because the final log-sum-exp $L_i$ of each row has been saved:

```math
P_{ij}=\frac{e^{S_{ij}}}{\sum_ke^{S_{ik}}}=e^{S_{ij}-L_i}.
```

No running maximum, no corrections. Each tile can compute its final weights at once.

So the forward pass saves only $Q$, $K$, $V$, $O$ and $L$ for the backward pass. For 8,192 positions and $d=64$ these are 2.1 million numbers per head instead of the 67 million of $P$.

Why is calculating again faster than reading? Reading one tile of $64\times64$ weights in FP16 moves 8,192 bytes. On the RTX 3090 one multiprocessor gets about 10.7 GB/s of the memory if all 82 share 874 GB/s, so this takes about 770 ns. Calculating the scores again needs $2\cdot64\cdot64\cdot64=524{,}288$ operations. At the peak of 71 TFLOP/s for all, that is 0.87 TFLOP/s for one multiprocessor, this takes 600 ns, and the queries and keys are there anyway. Here the two are close. On an H100 with $989/132=7.5$ TFLOP/s and $3{,}350/132=25$ GB/s per multiprocessor the same tile needs 70 ns to calculate and 320 ns to read. In addition the table does not have to be stored. This is the same exchange as in **activation checkpointing** (Chapter 2): calculate twice and store less, here inside one kernel.

**A row by hand.** Take query 3 of our example. Its weights are 1/25, 4/25, 4/25 and 16/25, and its first output entry is 3.4. Let $dO$ for this row be (1, 0). Then $dP_{3j}$ is the first entry of the value $j$: 1, 2, 3, 4. And $D_3=1\cdot3.4=3.4$. So

```math
dS_3=\left(\tfrac{1}{25}(1-3.4),\ \tfrac{4}{25}(2-3.4),\ \tfrac{4}{25}(3-3.4),\ \tfrac{16}{25}(4-3.4)\right)=(-0.096,\ -0.224,\ -0.064,\ 0.384).
```

The four numbers add up to zero. This must be so. Adding the same constant to all scores of a row does not change the softmax, so the derivative in this direction is zero. It is a useful test for a kernel.

**Who writes what?** In the forward pass each program owns some query rows and nobody else writes there. In the backward pass this does not work for all three results. A tile contributes to $dQ$ of its *rows* and to $dK$ and $dV$ of its *columns*. If programs own rows, several of them add to the same $dK$ and $dV$. If they own columns, several add to the same $dQ$. FlashAttention-2 chooses columns. Then only one of the three gradients is shared, and it is added to global memory with atomic additions. The right half of the figure above shows this.

**Dropout.** In training, one sometimes sets random weights in $P$ to zero. The backward pass must drop exactly the same weights. Storing a random mask would again need $N^2$ entries. The remedy is a **counter-based random number generator**. It is a function that turns a seed and a counter into a random-looking number, without any state. If the counter is made of batch, head, row and column, the forward and backward passes get the same number for the same pair. The authors' code uses the generator *Philox* in this way. The older edition of this chapter said that the mask was therefore independent of the tiling. That holds only if the counter contains nothing but logical positions. The [published code](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/dropout.h) also mixes the number of the lane into it, so both passes must distribute the tile over the threads in the same way.

**Testing.** Compare the output and all gradients with a simple reference in FP32 or FP64, for small sizes: lengths that are no multiple of the tile, with and without causal mask, every head size that is supported, shared key heads, padding, packing, and dropout with a fixed seed. Check that the rows of $dS$ add up to zero. Check directional derivatives by finite differences in FP64. A bitwise comparison with another implementation is both too strict and too weak. Too strict, since another order of additions changes the last bits. Too weak, since both may contain the same mistake.

### What we measured

We wrote a tiled attention kernel in Triton (the listing comes below) and compared it with the three separate kernels of PyTorch, that is `q @ k.transpose(-1, -2)`, `softmax` and `@ v`, and with the FlashAttention inside PyTorch's `scaled_dot_product_attention`. December run, 8 heads with $d=64$, FP16, tiles of $64\times64$:

| N | three kernels | our tiled kernel | library | three kernels, causal | tiled, causal | library, causal |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.025 ms | 0.019 ms | 0.016 ms | 0.034 ms | 0.018 ms | 0.016 ms |
| 512 | 0.042 | 0.021 | 0.027 | 0.063 | 0.022 | 0.026 |
| 1,024 | 0.161 | 0.058 | 0.053 | 0.257 | 0.058 | 0.053 |
| 2,048 | 0.606 | 0.200 | 0.181 | 1.01 | 0.136 | 0.172 |
| 4,096 | 2.47 | 0.638 | 0.648 | 4.09 | 0.406 | 0.420 |
| 8,192 | 10.4 | 2.29 | 2.26 | 17.0 | 1.33 | 1.31 |

![Left: time of three separate kernels, a tiled kernel and the library. Right: a product with weights of 4 and 16 bits.](../diagrams/kernel-measurements.svg)

At 8,192 positions the tiled kernel is 4.5 times faster without a mask and 12.8 times with a causal mask. The three kernels become *slower* with the mask, because they first calculate all scores and then spend another kernel to overwrite half of them. At 256 positions the gain is small. There the tables fit into the L2 cache of 6 MB, and starting the kernels costs as much as the work.

How far is this from the limit? $4N^2d$ operations for 8 heads are $1.37\cdot10^{11}$. In 2.29 ms these are 60 TFLOP/s, or 84 percent of the 71 TFLOP/s that the card promises for FP16. So the tiled kernel has changed its nature: it is no longer limited by the memory but by the arithmetic. That a kernel of 40 lines of Python equals the library is a statement about this old card. On newer chips the unmodified idea falls behind, and we shall see why.

### Choosing the tiles

By the count, larger query blocks are better: every program streams all keys and values once, so doubling $B_r$ halves this traffic. We tried it, with 8,192 positions and 4 or 8 warps per block. The table shows the better of the two, for $B_c=64$. The third column is the traffic of the count, for 8 heads in FP16.

| $B_r$ | time | traffic by the count | time for this traffic at 874 GB/s |
|---:|---:|---:|---:|
| 16 | 3.94 ms | 8.6 GB | 9.8 ms |
| 32 | 2.85 | 4.3 | 4.9 |
| 64 | 2.31 | 2.2 | 2.5 |
| 128 | 2.29 | 1.1 | 1.2 |
| 256 | 2.94 | 0.55 | 0.6 |

Two things contradict the simple story. First, small blocks are far better than the count allows. Neighbouring programs stream the same keys at nearly the same moment, so the L2 cache delivers many of them, as Chapter 38 explained for matrix products. The count describes a chip without caches. Second, from 64 on, less traffic brings nothing, and at 256 the kernel becomes slower. It has reached the limit of the arithmetic, and larger tiles only need more registers.

How bad can that become? With $B_r=256$ and only 4 warps the same kernel needed 78 ms, more than thirty times as long. The running output of a tile has $256\cdot64$ numbers in FP32. Spread over 128 threads these are 128 registers for each thread, before anything else. Together with scores and queries they no longer fit, and we think that the compiler moved them out to memory (**spilling**). Nothing warned us. The result was still correct. And a tile of $128\times64$ in the backward kernel did not even start with three pipeline stages:

```text
out of resource: shared memory, Required: 141312, Hardware limit: 101376.
Reducing block sizes or `num_stages` may help.
```

So the choice of a tile follows this order. The query block should be large enough that the traffic is below the limit. The sums must fit into the registers. The staged tiles must fit into shared memory. Among the few sizes that remain, measure.

### FlashAttention-2 and -3

**FlashAttention-2** (Dao, 2023) kept the algorithm and changed the division of labour. It observed that the first version reached only 25 to 40 percent of the peak, where matrix products reach far more. Three changes helped. *Fewer operations outside the matrix product.* On an A100 the ordinary units do 19.5 TFLOP/s and the tensor cores 312, so each ordinary operation costs 16 times as much. The kernel therefore keeps the unnormalized output and divides once at the end, and it saves only $L$. *More parallelism.* Not only batch and heads are distributed over blocks, but also the blocks of queries. This matters if there are few long sequences. *A better split among the warps.* The first version gave each warp a part of the keys. Then the results of the warps had to be added through shared memory. The second gives each warp a part of the queries. All read the same keys and values, and none needs another's result. The author reports 50 to 73 percent of the peak on A100 GPUs.

**FlashAttention-3** (Shah and colleagues, 2024) is made for Hopper (compute capability 9.0). There, copies and matrix products run in the background (Chapter 38). Some warps only fetch data, others only calculate. The softmax of one tile overlaps with the matrix products of another. In addition it supports FP8. The authors report up to 740 TFLOP/s in FP16 on the H100, 75 percent of the peak, where FlashAttention-2 reached 35 percent on this chip.

### Decode-time attention

When a language model writes, each step has a *single* new query per sequence. It attends to all keys and values of the past, the **KV cache**. The score table has one row. For each key and value of $d$ numbers there are $4d$ operations, and in FP16 $4d$ bytes must be read. This is one operation per byte. The step is memory-bound, and no tiling helps: every key must be read, and is used once.

Two other problems appear. *Parallelism.* A kernel that gives each query block to one program has only one program per head. With 8 heads, 8 of 82 multiprocessors work. The remedy is **split-K**: cut the keys into pieces, let a program handle each piece, and merge the states $(m,\ell,\tilde o)$ with the formula from above. The merging is a small second step. FlashDecoding was the name of an early implementation. In our kernel each piece is one program, and a second kernel merges:

| pieces per head | 8 heads, 32,768 keys | 8 heads, 131,072 keys | 256 heads, 4,096 keys |
|---:|---:|---:|---:|
| 1 | 0.765 ms | 3.13 ms | 0.315 ms |
| 2 | 0.381 | 1.50 | 0.315 |
| 4 | 0.197 | 0.759 | 0.317 |
| 8 | 0.109 | 0.402 | 0.317 |
| 16 | 0.088 | 0.316 | 0.319 |
| 32 | 0.087 | 0.315 | 0.324 |
| 128 | 0.091 | 0.317 | 0.342 |

In the first two columns the time falls to about a ninth or tenth and then stays. With 16 pieces there are 128 programs, enough for all 82 multiprocessors, and in the second column 268 MB move in 0.315 ms, 853 GB/s. The memory is full. In the last column there are 256 heads. The parallelism is there from the beginning, and splitting only adds work. So split-K repairs a lack of parallel work, and nothing else.

*Reuse.* With **grouped-query attention** (Chapter 18) several query heads share one head of keys and values. If a kernel handles these query heads together, it reads each key once and uses it for all of them. With a group of 8 there are 8 operations per byte instead of 1.

Servers do not store the KV cache in one piece but in pages (Chapter 44). A **paged** attention kernel looks up in a table where the next page lies. And FlashAttention does not make the KV cache smaller. It removes the tables of scores. The size of the cache is a matter of the model and of its format (GQA, MLA, quantization; Chapter 18).

### Distributed attention

A sequence can be too long for one device. Then each device keeps its part of the queries, keys and values. In **ring attention** (Chapter 42) the blocks of keys and values travel around a ring of devices. Each device merges every arriving block into the running states $(m,\ell,\tilde o)$ of its queries, exactly as the kernel does with its tiles. The global memory of the neighbours takes the role of the own global memory. While one block is processed, the next one is already on its way, so that the transfer is hidden if the calculation takes longer.

## Attention kernels in depth

An interview for a kernel or performance role goes on from here with "how many?" and "why?". How many numbers does the kernel move, and is this the least possible? What do the additions of the backward pass cost? Why did the exponential become the slowest part on new chips? What happens to attention in 8 bits? This part answers these questions one by one. The laboratory at its end checks the answers on the CPU.

### FlashAttention's I/O complexity, derived

Take the order of today, with the queries outside. A block of $B_r$ query rows stays in fast memory together with its output sums, while keys and values stream past in blocks of $B_c$ rows. How many numbers cross the border?

The queries are read once and the outputs written once: $2Nd$. For each query block all keys and values are read: $2Nd$ again, and there are $\lceil N/B_r\rceil$ query blocks (the brackets mean rounding up). So

```math
\text{transfers}=2Nd+2Nd\left\lceil\frac N{B_r}\right\rceil .
```

The one number $L$ per row is neglected. For our paper example with $N=4$, $d=2$, $B_r=2$ this gives $16+16\cdot2=48$, as counted.

How large can $B_r$ be? The fast memory must hold the query tile and the output sums, $2B_rd$ entries; the key and value tiles, $2B_cd$; the scores, $B_rB_c$; and $m$ and $\ell$. (If the weights do not overwrite the scores, another $B_rB_c$.) Choose $B_c$ small, at most of the order of $d$. Then the score tile needs at most about as much as the queries, and nearly the whole memory can go to queries and outputs: $B_r\approx M/(2d)$. Insert this:

```math
\text{transfers}\approx2Nd+\frac{4N^2d^2}M .
```

This is of the same order as Algorithm 1, with another constant. All of this holds away from the edges, for tiles that are not tiny, and if every entry has the same size. In a real kernel the output sums have 4 bytes and the queries 2.

Compare with three separate kernels, which move $4N^2$ entries for the two tables. The ratio of the large terms is $d^2/M$. With $d=64$ and $M=50{,}000$ this is 0.08, so twelve times less. With $d=128$ it is 0.33. The saving becomes smaller for large heads. This is one reason why heads of size 64 or 128 are convenient.

**Is it surprising that $M$ stands below and not its root?** Chapter 38 showed that a matrix product cannot get below about $2mnk/\sqrt M$ transfers in general, but that a product with a short inner side allows more: keep rows of one factor resident and stream the other. The rule was that this is better if the inner size is below $2\sqrt M$. In attention the inner size is $d$, and $2\sqrt{50{,}000}\approx450$. So attention is always in this good region. And the $N^2$ outputs of the first product, which one would have to write, disappear, because the next step consumes them immediately.

**The lower bound.** Is there an exact method with fewer transfers? The paper's Proposition 3 says: no exact algorithm needs fewer than the order of $N^2d^2/M$ transfers *for all* $M$ between $d$ and $Nd$. This sounds stronger than it is. The idea of the proof is to look at the end of the range, $M$ of the order $Nd$. There the formula gives the order $Nd$, and every algorithm must at least read its inputs. So nobody can improve the formula everywhere. It does not say that the formula is the best at each single $M$. The authors leave this open.

The laboratory runs the tiled calculation with $N=1024$ and $d=64$ and counts:

| fast memory M | $B_r$ | counted transfers | formula | three kernels, tables only |
|---:|---:|---:|---:|---:|
| 8,192 | 64 | 2,228,224 | 2,228,224 | 4,194,304 |
| 32,768 | 256 | 655,360 | 655,360 | 4,194,304 |
| 131,072 | 1,024 | 262,144 | 262,144 | 4,194,304 |

The outputs agree with a direct calculation to $4\cdot10^{-16}$.

### The backward pass as a tiled algorithm

We derived all formulas above. For the tile of query block $i$ and key block $j$ they are, with $L$ and $D$ per row:

```math
P=e^{S-L},\qquad dV_j\leftarrow dV_j+P^\top dO_i,\qquad dS=P\odot\left(dO_i\thinspace V_j^\top-D\right),
```

```math
dQ_i\leftarrow dQ_i+\frac{dS\thinspace K_j}{\sqrt d},\qquad dK_j\leftarrow dK_j+\frac{dS^\top Q_i}{\sqrt d}.
```

The sign $\odot$ means multiplication entry by entry, and the arrow "is replaced by". Each tile can be done alone, in any order.

**Operations.** Count the matrix products: the scores again, $dV$, $dO\thinspace V^\top$, $dQ$ and $dK$. These are five, each with $N^2d$ multiply-adds. The forward pass has two. So the backward pass has 2.5 times the operations. In the December run our backward kernel needed 0.80 ms where the forward kernel needed 0.136 ms, for 8 heads and 2,048 positions with a causal mask. This is a factor of six. So most of the gap to 2.5 is the weakness of our simple kernel. It works without pipelining and adds in FP32 to global memory in each step. A factor of 2.5 is what one may hope for.

**Transfers.** With the key blocks outside, a program keeps $dK_j$ and $dV_j$. For each query block it reads $Q_i$, $O_i$ and $dO_i$, and adds its part to $dQ_i$ in global memory. Each query block receives $N/B_c$ such additions, one from every key block.

**Why the last digits change.** These additions come from different programs, and the order of their arrival is not fixed. Floating-point addition depends on the order (Chapter 6). We ran the same backward pass 101 times with the same inputs. $dK$ and $dV$ were equal in every bit each time, since a single program owns each of them. $dQ$ differed from the first run in all 100 repetitions. The relative difference was at most $2.7\cdot10^{-8}$, far below the error from FP16 itself. This is not a mistake. But it means that two training runs with the same seed can slowly drift apart.

**Three ways to a fixed result.** The first is a second pass for $dQ$ alone, with the *queries* outside. Then each row of $dQ$ has a single owner, who adds in a fixed order. It calculates the scores and weights once more. In our run all 100 repetitions were then equal, and the time rose from 0.80 to 0.97 ms. (We did not remove the atomic additions from the first pass, so this is an upper estimate.) The second way is an order for the additions: a program waits until its predecessor has added. FlashAttention-4 does this with a lock per tile. Its authors choose the order of the programs so that nobody waits at the beginning, and report up to 75 percent of the speed of the free version without paired blocks. The third way adds *integers*. If every contribution is first rounded to a common grid that was fixed before, the additions are exact and the order no longer matters. The preprint FoldAttention (Achanta, 2026) uses this idea.

The invariant from the example belongs in every test. The row sum of $dS$ is

```math
\sum_jP_{ij}\left(dP_{ij}-D_i\right)=D_i-D_i\sum_jP_{ij}=0 .
```

In the laboratory the tiled backward pass agrees with PyTorch's automatic gradients to $1.4\cdot10^{-15}$ without mask and $3.6\cdot10^{-15}$ with a causal mask.

### Why the exponential limits attention, and what FlashAttention-3 and -4 change

Tiling removed the memory as the limit. Which unit is next? For each pair of query and key there are $4d$ operations on the tensor cores and *one* exponential on the special function unit. This unit is slow, 16 results per tick and multiprocessor. Chapter 38 derived the ratio of the two times:

```math
\frac{\text{time for exponentials}}{\text{time for matrix products}}=\frac{R_{\mathrm{mm}}}{4d\thinspace R_{\exp}},
```

where $R_{\mathrm{mm}}$ and $R_{\exp}$ are the rates of the two units. For $d=128$ it is 0.5 on an H100 and 1.0 on a B200. The reason is that the tensor cores doubled from one generation to the next and the exponentials did not.

**First remedy: at the same time.** Suppose one tile needs 1.0 for the matrix products and 0.5 for the exponentials. One after another this takes 1.5, so the tensor cores work during two thirds of the time at best. If both overlap, 1.0 is enough. FlashAttention-3 overlaps them in two ways. In the **ping-pong** schedule there are two groups of warps. While one calculates its softmax, the other uses the tensor cores, and then they change roles. Barriers enforce the rhythm. The second way is a pipeline within one group: the scores of the next tile are already being multiplied while the softmax of the present one runs. For this, two tiles of scores must be held at the same time, which costs registers.

**Second remedy: cheaper exponentials.** On the B200 the ratio is 1.0. Even perfect overlap leaves both units busy all the time, and in practice something always waits. With $d=64$ the ratio is 2.0, and the tensor cores would have to wait half of the time. FlashAttention-4 (Zadouri and colleagues, 2026) therefore calculates a part of the exponentials *without* the special unit.

How does one calculate an exponential with multiplications and additions? In base 2, split the exponent into its whole part and the rest, $x=n+f$ with $n=\lfloor x\rfloor$ and $f$ between 0 and 1. Then

```math
2^x=2^n\cdot2^f .
```

Multiplying by $2^n$ is almost free. A floating-point number stores its exponent in a separate field of bits (Chapter 6). It suffices to add the integer $n$ to this field. And $2^f$ lies between 1 and 2 and is a smooth function on a short interval, so a polynomial approximates it well:

```math
2^f\approx1+f\left(c_1+f\left(c_2+f\thinspace c_3\right)\right).
```

Evaluated from the inside to the outside (**Horner's rule**), a cubic needs three multiply-adds. The method of splitting is called range reduction, and is usually named after Cody and Waite.

Take $x=-2.7$ as an example. $n=-3$ and $f=0.3$. With $c_1=0.6951$, $c_2=0.2276$ and $c_3=0.0771$ we get $1+0.3\cdot(0.6951+0.3\cdot(0.2276+0.3\cdot0.0771))\approx1.23110$. The true value is $2^{0.3}\approx1.23114$. Divided by 8, this is 0.15389.

**Is this exact enough?** The question is who uses the result. The weights are rounded to BF16 before the product with $V$. BF16 has 8 significant bits, so rounding alone makes a relative error of up to $2^{-9}\approx0.002$. The laboratory fits the cubic and finds a largest relative error of $8.7\cdot10^{-5}$, 22 times smaller. The paper reports $8.8\cdot10^{-5}$. After rounding to BF16, 99.0 percent of a million results in the laboratory are the correctly rounded ones, and all others are the neighbouring number.

**Why only a part?** The ordinary units work in parallel with the special unit. If the special unit does all the work, the others are idle, and the other way round. The best is a mixture in which both finish together. The authors calculate 10 to 25 percent of the entries with the polynomial, because their ordinary units have other work to do and registers are scarce.

We tested this idea on the RTX 3090, although nobody would need it there. A small CUDA kernel calculates chains of exponentials and nothing else. Of every eight, a fixed number is calculated with the cubic:

```cpp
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
```

| of eight exponentials, with the cubic | billions per second |
|---:|---:|
| 0 | 2,390 |
| 1 | 2,700 |
| 2 | 3,190 |
| 3 | 3,330 |
| 4 | 2,880 |
| 6 | 2,290 |
| 8 | 1,760 |

The special unit alone reaches 2.39 trillion per second, 94 percent of the 16 per tick that the documents promise ($82\cdot16\cdot1.93\cdot10^9=2.53\cdot10^{12}$). The cubic alone is slower. But with three of eight in software both work together and give 39 percent more than the special unit alone. The time was measured as in the other experiments. The largest relative errors against FP64, on a million numbers between −30 and 0, were $8.7\cdot10^{-5}$ for the cubic and $1.4\cdot10^{-7}$ for the special unit.

Look at the first function once more. It adds $1.5\cdot2^{23}$ with rounding downwards. At this size the last bit of an FP32 number has the value 1. So the fraction is cut off, and the whole part stands in the lowest bits of the sum, ready to be shifted into the exponent. The paper describes the same trick.

**Third remedy: fewer corrections.** Each time a larger score appears, all $d$ entries of the output sum are multiplied by $e^{m-m'}$. Is this necessary?

For *every* constant $r$ the output is

```math
o=\frac{\sum_je^{s_j-r}\thinspace v_j}{\sum_je^{s_j-r}},
```

because $e^{-r}$ cancels. So the reference need not be the maximum at all. The kernel keeps two sums relative to its present reference $r$. As long as it uses the same $r$ in both, the final division is right. Changing the reference multiplies both sums by the same factor, and not changing it does nothing. Hence *whatever* rule decides about the change, the result is exact, apart from rounding.

Why does one take the maximum then? Only to keep the numbers in range. FP32 reaches up to $3.4\cdot10^{38}$ and has the same relative precision for large and small numbers. So the reference may be too small by a good deal. FlashAttention-4 changes it only if the maximum has grown by more than a threshold $\tau$. The paper uses $\tau=8$ in base 2, a factor of 256. Then every term is at most 256, and a million of them add up to at most $2.6\cdot10^8$.

How many corrections does this save? Suppose the scores are random and independent. The largest score of block $b$ is a new record if it is the largest of the first $b$ blocks, and by symmetry this has probability $1/b$. So over $B$ blocks one expects

```math
1+\frac12+\frac13+\dots+\frac1B\approx\ln B+0.58
```

records. For 128 blocks this is 5.43. The laboratory counts 5.40 on average for the usual rule, and 1.00 with the threshold. If the scores rise slowly along the sequence, the usual rule corrects in all 128 blocks, and the rule with threshold only 5 times.

One can go further and fix the reference *before* looking at any key, for example from the length of the query vector. Then no maximum is needed at all, and parts of the keys can be added without any merging formula. The danger is a score far above the reference, which overflows, or one far below, which becomes zero. Three preprints of 2026 follow this way: CLiS (Tsai and colleagues) for TPUs, with a test that the numbers stay in range and a return to online softmax if it fails; FoldAttention for decoding on the H100; and ScaleShift (An and colleagues) for KV caches in 4 bits.

**Structural changes.** FlashAttention-4 also uses the larger tiles of the Blackwell tensor cores, 128 by 128, and keeps output sums and weights in their tensor memory. In the backward pass the limit is the *shared memory*: each product must be fed, and the authors calculate that this traffic takes about 30 percent longer than the products themselves. The remedy is the mode in which two blocks form a pair, each loads half of an operand, and both use all of it. It also halves the number of atomic additions to $dQ$. The paper reports up to 1,613 TFLOP/s in BF16 on the B200, 71 percent of the peak, up to 1.3 times as fast as NVIDIA's cuDNN 9.13 and 2.7 times as fast as Triton. These are the authors' measurements. We could not repeat them.

### Low-precision attention: block scaling and incoherent processing

In FP8 the tensor cores are twice as fast. But FP8 in the variant E4M3 has only 3 bits after the leading one. Numbers must first be scaled, so that the largest fits into the format, and then rounded. (Chapter 40 treats the formats.)

Attention has a special difficulty. In trained models a few channels of the queries and keys are many times larger than all others (Chapter 16). Imagine a vector with the entries 100, 1, 1, 1, and a format with steps of 4 after scaling. The 100 is represented well. The ones become 0. The **outlier** has taken the scale for itself.

**Block scaling** gives each small block its own scale, so that an outlier spoils only its neighbours. This helps if the outliers sit in few blocks. In FlashAttention-3 a block consists of whole rows of the queries or keys. If the outliers are always in the same channels, then every block contains them.

**Incoherent processing** removes the outlier itself. Multiply queries and keys by the same orthogonal matrix $H$ before rounding. Orthogonal means $HH^\top=I$. So

```math
(QH)(KH)^\top=QHH^\top K^\top=QK^\top ,
```

and the scores do not change. But the entries do. For $H$ one takes a Hadamard matrix, whose entries are all plus or minus $1/\sqrt d$, with random signs for its rows. Our example with $d=4$ and all signs plus shows the effect:

```math
(100,1,1,1)\cdot\frac12\begin{pmatrix}1&1&1&1\cr1&-1&1&-1\cr1&1&-1&-1\cr1&-1&-1&1\end{pmatrix}=(51.5,\ 49.5,\ 49.5,\ 49.5).
```

The length of the vector is the same, but now all entries are of equal size, and one common scale suits all. The outlier has been spread. In general the quality of one scale depends on the ratio of the largest entry to the root mean square of the block, the **crest factor**. If all energy sits in one of $d$ coordinates, it is $\sqrt d$, 11.3 for $d=128$. After a random rotation it is, with high probability, not larger than about $\sqrt{2\ln d}$ to $\sqrt{2\ln(2d)}$, 3.1 to 3.3, whatever the vector was.

Multiplying with a Hadamard matrix does not need $d^2$ operations. It works like the fast Fourier transform with about $d\log_2d$ additions, and it can be fused with the rotary embedding before attention.

The paper measured with invented outliers a root mean square error of 0.024 for simple FP8 and 0.0091 with both techniques, 2.6 times less. Its table also shows which of the two did the work: without block scaling the error was 0.0093, without the rotation 0.024. In this experiment nearly the whole gain came from the rotation. In the laboratory below, with four outlier channels of 50 times the usual size and one scale per 64 entries of a row, the relative error of $QK^\top$ falls from 0.0232 to 0.0062, 3.7 times less, and the crest factor from 8.6 to 1.8. We chose the size of these outliers for illustration. How much one gains in a real model depends on its outliers.

### Start an online softmax with an empty tile

The programs with whole tiles meet the empty state once more, because in one tile some rows may be empty and others not. The state of an empty row is $(-\infty,0,0)$. Such rows need a *stand-in*: wherever the new maximum is still $-\infty$, calculate with 0 instead. The forbidden scores are $-\infty$, so $e^{-\infty-0}=0$, and nothing is added. The maximum itself stays $-\infty$. The stand-in is used only inside the exponent.

For example, the first tile has two forbidden keys, and the second one allowed key with score 2 and the value 7. After the first tile the denominator is 0. After the second it is $e^{2-2}=1$, and the weighted sum is 7, so the output is 7. If a row has no valid key at all, the program returns zeros, saves $L=-\infty$, and sends no gradient through the row. The backward pass must use the same mask. [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135)

### Laboratory: attention kernels

The program has five parts: the count of the transfers, the backward pass against automatic gradients (including a row without any allowed key), the cubic for $2^x$, the rule with the threshold, and FP8 with and without rotation.

```python
# Attention kernels in depth: CPU checks of the I/O count, the tiled backward pass, the exponential emulation,
# conditional rescaling and FP8 incoherent processing. Numerical emulation only; no GPU is used.
import math
import numpy as np
import torch
a39_rng = np.random.default_rng(3901)

# 1. Blocked forward attention with explicit HBM counters (elements), against the formula 2Nd + 2N^2 d / B_r.
def a39_tile_scores(q, k, i0, j0, causal, allowed):
    scores = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        rows = np.arange(i0, i0 + len(q))
        cols = np.arange(j0, j0 + len(k))
        scores = np.where(rows[:, None] >= cols[None, :], scores, -np.inf)
    if allowed is not None:
        keep = allowed[i0:i0 + len(q), j0:j0 + len(k)]
        scores = np.where(keep, scores, -np.inf)
    return scores

def a39_flash_fwd(Q, K, V, Br, Bc, causal=False, allowed=None):
    query_count, d = Q.shape
    O = np.zeros_like(Q)
    L = np.full(query_count, -np.inf)
    io = 0
    for i0 in range(0, query_count, Br):
        q = Q[i0:i0 + Br]
        r = len(q)
        io += q.size
        m = np.full(r, -np.inf)
        l = np.zeros(r)
        acc = np.zeros((r, d))
        hi = min(len(K), i0 + r) if causal else len(K)
        for j0 in range(0, hi, Bc):
            k, v = K[j0:j0 + Bc], V[j0:j0 + Bc]
            io += k.size + v.size
            scores = a39_tile_scores(q, k, i0, j0, causal, allowed)
            next_m = np.maximum(m, scores.max(1))
            safe_m = np.where(np.isfinite(next_m), next_m, 0)
            p = np.exp(scores - safe_m[:, None])
            carry = np.exp(m - safe_m)
            l = l * carry + p.sum(1)
            acc = acc * carry[:, None] + p @ v
            m = next_m
        active = l > 0
        np.divide(acc, l[:, None], out=O[i0:i0 + r], where=active[:, None])
        L[i0:i0 + r][active] = m[active] + np.log(l[active])
        io += r * d
    return O, L, io
def a39_ref(Q, K, V, causal=False):
    s = Q @ K.T / math.sqrt(Q.shape[1])
    if causal: s = np.where(np.tril(np.ones_like(s, dtype=bool)), s, -np.inf)
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p @ V
a39_N, a39_d = 1024, 64
a39_Q, a39_K, a39_V = (a39_rng.standard_normal((a39_N, a39_d)) for _ in range(3))
for a39_M in (8192, 32768, 131072):                       # on-chip budget in elements
    a39_Br = a39_M // (2 * a39_d); a39_Bc = a39_d               # Q block and O accumulator take ~M; K, V blocks are small
    a39_O, _, a39_io = a39_flash_fwd(a39_Q, a39_K, a39_V, a39_Br, a39_Bc)
    a39_err = np.abs(a39_O - a39_ref(a39_Q, a39_K, a39_V)).max()
    print(f"1. M={a39_M:6d}: B_r={a39_Br:4d}, HBM elements {a39_io:9d}, formula 2Nd+2N^2d/B_r = {2 * a39_N * a39_d + 2 * a39_N ** 2 * a39_d // a39_Br:9d}, "
          f"~4N^2d^2/M = {4 * a39_N ** 2 * a39_d ** 2 / a39_M:9.0f}; naive S and P traffic 4N^2 = {4 * a39_N ** 2}; max error {a39_err:.1e}")
a39_Oc, _, a39_ioc = a39_flash_fwd(a39_Q, a39_K, a39_V, 256, 64, causal=True)
_, _, a39_iof = a39_flash_fwd(a39_Q, a39_K, a39_V, 256, 64)
print(f"1. causal: error {np.abs(a39_Oc - a39_ref(a39_Q, a39_K, a39_V, True)).max():.1e}, K/V traffic ratio causal/full "
      f"{(a39_ioc - 2 * a39_N * a39_d) / (a39_iof - 2 * a39_N * a39_d):.3f}")

# 2. Tiled backward pass (outer loop over key blocks, dQ accumulated across blocks) against autograd.
def a39_flash_bwd(Q, K, V, O, L, dO, Br, Bc, causal=False, allowed=None):
    query_count, d = Q.shape
    scale = 1 / math.sqrt(d)
    row_derivative = (dO * O).sum(1)
    safe_L = np.where(np.isfinite(L), L, 0)
    dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    for j0 in range(0, len(K), Bc):
        k, v = K[j0:j0 + Bc], V[j0:j0 + Bc]
        dk, dv = np.zeros_like(k), np.zeros_like(v)
        for i0 in range(0, query_count, Br):
            if causal and i0 + Br - 1 < j0:
                continue
            q, do = Q[i0:i0 + Br], dO[i0:i0 + Br]
            rows = slice(i0, i0 + len(q))
            scores = a39_tile_scores(q, k, i0, j0, causal, allowed)
            p = np.exp(scores - safe_L[rows, None])
            dv += p.T @ do
            dp = do @ v.T
            ds = p * (dp - row_derivative[rows, None])
            dQ[rows] += ds @ k * scale
            dk += ds.T @ q * scale
        dK[j0:j0 + Bc], dV[j0:j0 + Bc] = dk, dv
    return dQ, dK, dV
for a39_causal in (False, True):
    a39_q, a39_k, a39_v = (torch.tensor(x[:200], requires_grad=True) for x in (a39_Q, a39_K, a39_V))
    a39_out = torch.nn.functional.scaled_dot_product_attention(a39_q[None], a39_k[None], a39_v[None], is_causal=a39_causal)[0]
    a39_dO = a39_rng.standard_normal((200, a39_d))
    a39_out.backward(torch.tensor(a39_dO))
    a39_O2, a39_L2, _ = a39_flash_fwd(a39_Q[:200], a39_K[:200], a39_V[:200], 48, 32, a39_causal)
    a39_g = a39_flash_bwd(a39_Q[:200], a39_K[:200], a39_V[:200], a39_O2, a39_L2, a39_dO, 48, 32, a39_causal)
    a39_errs = [np.abs(g - t.grad.numpy()).max() for g, t in zip(a39_g, (a39_q, a39_k, a39_v))]
    print(f"2. tiled backward, causal={a39_causal}: max |dQ|, |dK|, |dV| errors vs autograd {max(a39_errs):.1e}")

# Rectangular inputs, padded keys, an empty early tile and a wholly masked row.
q = torch.tensor(a39_Q[:5], requires_grad=True)
k = torch.tensor(a39_K[:7], requires_grad=True)
v = torch.tensor(a39_V[:7], requires_grad=True)
allowed = np.ones((5, 7), dtype=bool)
allowed[:, 5:] = False
allowed[0, :3] = False
allowed[1, :] = False
keep = torch.from_numpy(allowed)
output = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None],
                                                            attn_mask=keep)[0]
upstream = a39_rng.standard_normal((5, a39_d))
reference_grad = torch.autograd.grad(output, (q, k, v), torch.tensor(upstream))
q_np, k_np, v_np = (x.detach().numpy() for x in (q, k, v))
with np.errstate(invalid="raise", divide="raise"):
    tiled, lse, _ = a39_flash_fwd(q_np, k_np, v_np, 2, 3, allowed=allowed)
    tiled_grad = a39_flash_bwd(q_np, k_np, v_np, tiled, lse,
                                upstream, 2, 3, allowed=allowed)
np.testing.assert_allclose(tiled, output.detach().numpy(), atol=1e-12)
assert np.all(tiled[1] == 0) and np.isneginf(lse[1])
for actual, target in zip(tiled_grad, reference_grad):
    np.testing.assert_allclose(actual, target.numpy(), atol=1e-12)

# 3. Software 2^x: Cody-Waite split x = n + f, 2^n from the exponent field, 2^f from a degree-3 polynomial.
def a39_bf16(x):                                           # round float32 to bfloat16 (nearest even), returned as float32
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.astype(np.uint32).view(np.float32)
a39_f = np.cos(np.pi * (np.arange(64) + 0.5) / 64) * 0.5 + 0.5     # Chebyshev nodes on [0, 1]
a39_V3 = np.vander(a39_f, 4, increasing=True)
a39_c = np.linalg.lstsq(a39_V3[:, 1:] / np.exp2(a39_f)[:, None], 1 - np.exp2(-a39_f), rcond=None)[0]   # relative least squares, p(0) = 1
def a39_exp2(x):
    x = np.maximum(np.asarray(x, np.float32), np.float32(-127.0))
    n = np.floor(x); f = (x - n).astype(np.float32)
    p = np.float32(1) + f * (np.float32(a39_c[0]) + f * (np.float32(a39_c[1]) + f * np.float32(a39_c[2])))  # Horner: 3 FMAs
    bits = p.view(np.int32) + (n.astype(np.int32) << 23)    # add n to the exponent field: multiply by 2^n
    return bits.view(np.float32)
a39_x = a39_rng.uniform(-30, 0, 1_000_000).astype(np.float32)
a39_true = np.exp2(a39_x.astype(np.float64))
a39_rel = np.abs(a39_exp2(a39_x) / a39_true - 1)
a39_ulp = np.abs(a39_bf16(a39_exp2(a39_x)).astype(np.float64) - a39_bf16(a39_true.astype(np.float32))) / (2.0 ** (np.floor(np.log2(a39_true)) - 7))
print(f"3. degree-3 polynomial 2^x: max relative error {a39_rel.max():.1e} in float32 (bf16 half-ulp {2 ** -9:.1e}); "
      f"after bf16 rounding equal to correctly rounded 2^x on {np.mean(a39_ulp == 0):.1%}, within 1 bf16 ulp on {np.mean(a39_ulp <= 1):.1%}")

# 4. Conditional rescaling: keep a stale reference maximum until the new maximum exceeds it by tau (base 2).
def a39_online(scores, values, tau):
    m_ref, l, acc, rescales = -np.inf, 0.0, np.zeros(values.shape[1]), 0
    for s_blk, v_blk in zip(np.array_split(scores, len(scores) // 64), np.array_split(values, len(scores) // 64)):
        m_blk = s_blk.max()
        if m_blk > m_ref + tau:                                # rescale only on a large jump
            c = np.exp2(m_ref - m_blk) if np.isfinite(m_ref) else 0.0
            l, acc, m_ref = l * c, acc * c, m_blk; rescales += 1
        p = np.exp2(s_blk - m_ref)                             # bounded by 2^tau
        l += p.sum(); acc += p @ v_blk
    return acc / l, rescales
for a39_name, a39_s in (("random scores", a39_rng.standard_normal(8192) * 3),
                        ("slowly increasing scores", np.linspace(0, 40, 8192) + a39_rng.standard_normal(8192) * 0.1)):
    a39_vals = a39_rng.standard_normal((8192, 4))
    a39_w = np.exp2(a39_s - a39_s.max()); a39_exact = a39_w @ a39_vals / a39_w.sum()
    for a39_tau in (0.0, 8.0):
        a39_out, a39_n = a39_online(a39_s, a39_vals, a39_tau)
        print(f"4. {a39_name:24s}, tau={a39_tau:3.0f}: {a39_n:3d} rescales over 128 blocks, max error {np.abs(a39_out - a39_exact).max():.1e}")
a39_counts = {0.0: [], 8.0: []}
for _ in range(300):                                       # average over rows of i.i.d. scores
    a39_s = a39_rng.standard_normal(8192) * 3; a39_vals = a39_rng.standard_normal((8192, 1))
    for a39_tau in a39_counts: a39_counts[a39_tau].append(a39_online(a39_s, a39_vals, a39_tau)[1])
print(f"4. i.i.d. scores, mean rescales over 300 rows: tau=0 {np.mean(a39_counts[0.0]):.2f} "
      f"(expected number of records among 128 block maxima H_128 = {sum(1 / k for k in range(1, 129)):.2f}), tau=8 {np.mean(a39_counts[8.0]):.2f}")

# 5. FP8 (E4M3) Q K^T with outlier channels: per-block scaling with and without a random Hadamard rotation.
def a39_hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)
def a39_fp8(x, block=64):                                  # per-row scale for each block of 64 columns, E4M3 cast
    t = torch.tensor(x, dtype=torch.float32).reshape(x.shape[0], -1, block)
    s = 448.0 / t.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    return ((t * s).to(torch.float8_e4m3fn).float() / s).reshape(x.shape).numpy()
a39_dh = 128
a39_q8 = a39_rng.standard_normal((512, a39_dh)); a39_k8 = a39_rng.standard_normal((512, a39_dh))
a39_q8[:, :4] *= 50; a39_k8[:, :4] *= 50                   # a few outlier channels, as in trained models
a39_Hr = a39_hadamard(a39_dh) * a39_rng.choice([-1.0, 1.0], a39_dh)[None, :]   # random signs times Hadamard: orthogonal
a39_S = a39_q8 @ a39_k8.T
a39_e_plain = np.abs(a39_fp8(a39_q8) @ a39_fp8(a39_k8).T - a39_S)
a39_e_rot = np.abs(a39_fp8(a39_q8 @ a39_Hr) @ a39_fp8(a39_k8 @ a39_Hr).T - a39_S)
a39_crest = lambda x: (np.abs(x).max(1) / np.sqrt((x ** 2).mean(1))).mean()
a39_rms = np.sqrt((a39_S ** 2).mean())
print(f"5. QK^T in E4M3 with outlier channels: relative RMS error {np.sqrt((a39_e_plain ** 2).mean()) / a39_rms:.4f} plain, {np.sqrt((a39_e_rot ** 2).mean()) / a39_rms:.4f} with Hadamard "
      f"(ratio {np.sqrt((a39_e_plain ** 2).mean() / (a39_e_rot ** 2).mean()):.1f}); row max/RMS {a39_crest(a39_q8):.1f} -> {a39_crest(a39_q8 @ a39_Hr):.1f}; "
      f"rotation exact in float64: {np.abs((a39_q8 @ a39_Hr) @ (a39_k8 @ a39_Hr).T - a39_S).max():.1e}")
```

| part | result |
|---|---|
| 1. transfers | equal to the formula; the causal mask needs 0.625 of the keys and values with four tiles |
| 2. gradients | equal to automatic differentiation within $4\cdot10^{-15}$ |
| 3. cubic for $2^x$ | largest relative error $8.7\cdot10^{-5}$; 99.0 percent equal after rounding to BF16 |
| 4. corrections, random scores | 5.40 without and 1.00 with threshold, on average over 300 rows |
| 4. corrections, rising scores | 128 without and 5 with threshold |
| 5. error of FP8 scores | 0.0232 plain, 0.0062 rotated |

## Normalization kernels

### Forward

**LayerNorm** (Chapter 2) works on one row, the features of one token. It subtracts the mean, divides by the standard deviation, multiplies by a learned $\gamma$ and adds a learned $\beta$, each with one entry per column. With $D$ features, mean $\mu$ and variance $\sigma^2$:

```math
\hat x_j=(x_j-\mu)\thinspace r,\qquad r=\frac1{\sqrt{\sigma^2+\epsilon}},\qquad y_j=\gamma_j\hat x_j+\beta_j .
```

The small number $\epsilon$ prevents a division by zero. **RMSNorm** leaves out the mean and $\beta$ and divides by the root of the mean square. It needs only one sum.

As a kernel this has the same form as softmax: some numbers must be collected over the row before the first output can be written. The kernel `layernorm_warp` in [cuda/kernels.cu](../cuda/kernels.cu) gives each row to one warp. Each lane goes through its columns, the 32 partial results are combined with shuffles, and a second pass writes the row. It also saves $\mu$ and $r$, two numbers per row, for the backward pass.

Which partial results? Here is a trap. The variance is the mean of the squares minus the square of the mean, and both could be collected in one pass. But with a mean of 100 and a variance of 1 the two are 10,001 and 10,000. FP32 has about 7 decimal digits. The difference keeps only three of them. This loss is called **cancellation** (Chapter 6). **Welford's method** avoids it. It keeps the count $n$, the mean $\mu$ and the sum of squared deviations $s$, and for each new number $x$

```math
\delta=x-\mu,\qquad \mu'=\mu+\frac\delta n,\qquad s'=s+\delta\thinspace(x-\mu').
```

All quantities are now of the size of the deviations. Two partial results can be combined by a similar formula, derived in Chapter 6. The kernel uses this method in one pass over the row, and its largest error on inputs with mean 100 was $2.4\cdot10^{-6}$. If the row is already in registers, two passes over the copy are simpler and just as good: first the mean, then the squared deviations. The Triton kernel below does it this way.

A normalization reads and writes each number once and does a few operations. It is limited by the memory. So the goal is the speed of the memory, and the remedies are those of Chapter 38: neighbouring addresses, wide loads, enough warps. For rows of several thousand features one gives a whole block to a row; for very short rows several rows to one warp. Inputs in BF16 are converted to FP32 for the sums, and the results are converted back.

### Backward

Let $dy_j$ be the gradient of the loss with respect to the output. With $g_j=\gamma_j\thinspace dy_j$, Chapter 2 derives

```math
dx_j=\frac rD\left(D\thinspace g_j-\sum_ig_i-\hat x_j\sum_ig_i\hat x_i\right).
```

The two sums run over the row. So the kernel has the same form as the forward one: collect two numbers over the row, then write the row. The normalized values $\hat x$ are not stored. They are calculated again from $x$, $\mu$ and $r$.

The gradients of the parameters are different:

```math
d\gamma_j=\sum_{\text{rows}}dy_j\thinspace\hat x_j,\qquad d\beta_j=\sum_{\text{rows}}dy_j .
```

These are sums over *columns*, over all tokens of the batch. No program that owns a row can finish them. So each block adds up the columns for its own rows and stores this partial result, and a second small kernel adds the partial results of all blocks. A fused kernel calculates $dx$ and the partial sums in the same pass, so the inputs are read only once.

```python
import numpy as np
import torch

def layernorm_step(x, gamma, beta, dy, eps=1e-5, rows_per_block=4):
    """Forward and backward of LayerNorm as two kernels would do it."""
    T, D = x.shape
    mean = x.mean(1, keepdims=True)
    r = 1 / np.sqrt(((x - mean) ** 2).mean(1, keepdims=True) + eps)
    y = (x - mean) * r * gamma + beta
    # Backward: x-hat is calculated again from the two numbers saved per row.
    hat = (x - mean) * r
    g = gamma * dy
    a = g.sum(1, keepdims=True)
    b = (g * hat).sum(1, keepdims=True)
    dx = r / D * (D * g - a - hat * b)
    # Each block adds up the columns of its own rows. A second step merges them.
    starts = range(0, T, rows_per_block)
    part_gamma = [(dy * hat)[s:s + rows_per_block].sum(0) for s in starts]
    part_beta = [dy[s:s + rows_per_block].sum(0) for s in starts]
    return y, dx, sum(part_gamma), sum(part_beta)

rng = np.random.default_rng(39)
x = rng.normal(100, 1, (10, 48))
gamma, beta = rng.normal(size=48), rng.normal(size=48)
dy = rng.normal(size=x.shape)
tx, tg, tb = (torch.tensor(a, requires_grad=True) for a in (x, gamma, beta))
ty = torch.nn.functional.layer_norm(tx, (48,), tg, tb, 1e-5)
ty.backward(torch.tensor(dy))
want = [ty.detach(), tx.grad, tg.grad, tb.grad]
for name, got, ref in zip(("y", "dx", "dgamma", "dbeta"),
                          layernorm_step(x, gamma, beta, dy), want):
    error = np.abs(got - ref.numpy()).max()
    print(f"{name:6s} largest difference from autograd {error:.1e}")

# Three ways to get a variance in FP32 from one row with mean 100.
row = x[0].astype(np.float32)
exact = np.var(row.astype(np.float64))
n, mu, m2 = 0, np.float32(0), np.float32(0)
for v in row:
    n += 1
    d = v - mu
    mu += d / np.float32(n)
    m2 += d * (v - mu)
squares = np.float32(0)
total = np.float32(0)
for v in row:
    squares += v * v
    total += v
n = np.float32(n)
two_pass = ((row - row.mean()) ** 2).mean()
of_squares = squares / n - (total / n) ** 2
for name, got in (("mean of squares minus square of mean", of_squares),
                  ("Welford, one pass", m2 / n), ("two passes", two_pass)):
    print(f"{name:38s} relative error {abs(got / exact - 1):.1e}")
```

The four differences from automatic differentiation are below $10^{-13}$. The last three lines calculate the variance of one row in FP32. The mean of the squares minus the square of the mean has a relative error of 0.2 percent, Welford's method $10^{-6}$, and two passes $9\cdot10^{-9}$ for this row.

## Fused elementwise epilogues and cross-entropy

### Activation functions, dropout and other epilogues

**Bias and activation.** The kernel `bias_gelu_vec4` of the older run adds a bias and applies GELU in its tanh form:

```math
\mathrm{gelu}(v)\approx\frac v2\left(1+\tanh\left(\sqrt{\tfrac2\pi}\left(v+0.044715\thinspace v^3\right)\right)\right).
```

It loads four numbers with one instruction. Its error against FP64 was $4\cdot10^{-7}$. A useful detail: since $1+\tanh t=2/(1+e^{-2t})$, the same function is $v/(1+e^{-2t})$. This needs one exponential and one division instead of a tanh. Our Triton kernel in the fusion experiment uses it.

In practice this step is fused into the matrix product before it, as an epilogue on the sums of a tile. Additions of the residual path, scaling and conversion to 16 bits are attached in the same way. An activation with a gate, such as SwiGLU, multiplies two products of the same input. There a fused kernel saves the reading of a second large intermediate result.

**What does the backward pass need?** For ReLU a single bit per number suffices, positive or not. For GELU one needs the input $v$. If the fused forward kernel does not store it, the backward kernel must calculate it again or the product must be stored. So a fusion that is good for inference can be useless for training. Plan both passes together.

**Dropout** multiplies by a random mask and by $1/(1-p)$, where $p$ is the probability of dropping. The mask must be the same in the backward pass. As in attention one uses a generator with a counter: seed, number of the layer or call, and position of the element. Then nothing is stored. Two kernels that number the elements differently get different masks. This is a typical error after a fusion.

### Embedding and scatter kernels

An **embedding** (Chapter 38 has an example) selects rows of a table: token 17 gets row 17. The forward pass is a *gather*, many reads from scattered places. If each row has 4,096 numbers in 16 bits, every read is long and well coalesced. Tables with short rows, as in recommendation systems, are harder.

The backward pass is a *scatter*. The gradient of row 17 is the sum over all positions where token 17 occurred. Several threads may want to add to the same row. If they simply write, additions are lost. There are three remedies. Atomic additions are simple. They are slow if a few tokens are very frequent, and the last digits vary. Or one sorts the positions by token, so that equal ones are neighbours, and one owner adds each group. Or, for small tables, each block has its own copy, and the copies are added at the end. These are the ideas of the histogram in Chapter 38.

### Fused cross-entropy

At the end of a language model stands a product with the output matrix. It gives one score per word of the vocabulary for every token. For 16,384 tokens and 128,000 words these are 2.1 billion scores, 7.8 GiB in FP32. Their gradient needs the same again. And yet the loss per token is a single number. It is the same picture as in attention: a large table that nobody has asked for.

The remedy is also the same. Cut the *vocabulary* into chunks. For each chunk calculate the scores, update the running maximum and sum per token, and forget the scores. The backward pass calculates the scores of each chunk again. Liger Kernel and Cut Cross-Entropy do this. The derivation follows in the part on training kernels.

## Quantized matrix multiplication

### Integer arithmetic with zero points

**Quantization** stores a real number as a small integer. Two numbers describe the translation: the **scale** $s$, the size of one step, and the **zero point** $z$, the integer that stands for 0. A real $x$ becomes $q=\mathrm{round}(x/s)+z$, cut off at the ends of the range, and back one gets $\hat x=s(q-z)$. (Chapter 45 explains how $s$ and $z$ are chosen.)

Let the activations have $s_x,z_x$ and integers $q_i$, and the weights $s_w,z_w$ and integers $r_i$. One output is a sum over the inner length $K$:

```math
\sum_i\hat x_i\hat w_i=s_xs_w\sum_i(q_i-z_x)(r_i-z_w).
```

Tensor cores can multiply the integers $q_i$ and $r_i$ quickly, but not subtract zero points on the way. So multiply out the bracket. $(q_i-z_x)(r_i-z_w)=q_ir_i-z_wq_i-z_xr_i+z_xz_w$, and after summing

```math
s_xs_w\left(\sum_iq_ir_i-z_w\sum_iq_i-z_x\sum_ir_i+Kz_xz_w\right).
```

The first sum is the integer matrix product. The third is a sum over a column of the weights. It never changes, so it is calculated once and stored. The second is a sum over a row of the activations. It must be calculated in each call, but it costs only one addition per input. The last is a constant.

By hand: $q=(3,1,4)$, $r=(2,5,0)$, $z_x=2$, $z_w=1$. Directly: $1\cdot1+(-1)\cdot4+2\cdot(-1)=-5$. With the corrections: $11-1\cdot8-2\cdot7+3\cdot2\cdot1=-5$.

Whoever forgets a zero point calculates another function, and with results that look plausible. With **symmetric** quantization $z=0$, and all corrections vanish. This is the usual choice for weights.

**Where do the scales go?** One scale per output channel is a common factor of the whole sum, so it can wait until the epilogue. One scale per *group*, for example for each 128 entries along $K$, is not a common factor. The kernel must multiply the partial sum of each group by its scale before adding it to the total. Fine groups give better accuracy and cost arithmetic inside the loop.

**Can the sum overflow?** Integers of 8 bits with magnitude at most 127 give products up to 16,129. The sum is kept in 32 bits, up to 2,147,483,647. So in the worst case 133,144 products are safe. Usual inner lengths are far below. But the limit has to be checked, and with smaller sums, or 8 bits without sign, it is different. FP8 has no such hard limit. There the *precision* of a long sum is the problem, and kernels move the partial sums of the tensor cores to FP32 registers after a certain number of steps.

```python
import numpy as np

rng = np.random.default_rng(394)
# One output by hand: scales 0.5 and 0.25, zero points 2 and 1.
q, r = np.array([3, 1, 4]), np.array([2, 5, 0])
direct = ((q - 2) * (r - 1)).sum()
corrected = (q * r).sum() - 1 * q.sum() - 2 * r.sum() + 3 * 2 * 1
print("by hand:", direct, corrected, " real value", 0.5 * 0.25 * corrected)

def quantized_product(x, w, groups):
    """W4A16: real x, weights as whole numbers -7..7 with a scale per group."""
    n, k = w.shape
    g = w.reshape(n, groups, k // groups)
    scale = np.abs(g).max(-1) / 7
    whole = np.rint(g / scale[..., None])
    acc = np.zeros((len(x), n))
    for b in range(groups):
        xb = x[:, b * (k // groups):(b + 1) * (k // groups)]
        # The scale belongs to this group: it cannot wait until after the loop.
        acc += (xb @ whole[:, b].T) * scale[:, b]
    real = (whole * scale[..., None]).reshape(n, k)
    return acc, real

x = rng.standard_normal((5, 512))
w = rng.standard_normal((32, 512))
w[:, 7] *= 20
for groups in (1, 4, 16):
    acc, real = quantized_product(x, w, groups)
    assert np.allclose(acc, x @ real.T)
    error = np.linalg.norm(acc - x @ w.T) / np.linalg.norm(x @ w.T)
    bits = 4 + 16 * groups / 512
    print(f"{groups:2d} scale(s) per row: {bits:.3f} bits per weight,"
          f" error of the product {error:.3f}")

# Largest inner length for which an INT32 sum of INT8 products cannot overflow.
print("INT8 products up to length", (2**31 - 1) // 127**2)
```

| scales per row of 512 weights | bits per weight | error of the product |
|---:|---:|---:|
| 1 | 4.03 | 47% |
| 4 | 4.13 | 23% |
| 16 | 4.50 | 15% |

The first line of the output confirms the example. For the table, one column of the weights was made 20 times larger, as an outlier. With one scale per row it spoils all 512 weights. With 16 groups it spoils only 32. The price is half a bit more per weight and 16 multiplications by a scale instead of one.

### Weight-only quantization

When a model writes one token at a time, each step reads all weights once and uses each for one multiply-add per sequence. For a batch of one, FP16 weights give 2 operations for 2 bytes, an intensity of 1. The ridge of the RTX 3090 for FP16 lies at 76. So the arithmetic waits, and the time is given by the bytes of the weights.

Hence the idea of **weight-only quantization**: store the weights in 4 bits and keep the activations in 16 (**W4A16**). The kernel loads the small integers, converts them in registers to FP16, and multiplies as usual. Almost four times fewer bytes, so almost four times faster? This is the kernel from Lena's story. Here are all numbers of the December run, for a weight matrix with 16,384 rows and 4,096 columns and one scale for 128 weights:

| batch | FP16 weights | 4 bits, neighbours share a byte | 4 bits, layout made for the tile |
|---:|---:|---:|---:|
| 1 | 0.175 ms | 0.903 ms | 0.092 ms |
| 4 | 0.176 | 0.911 | 0.093 |
| 16 | 0.176 | 0.913 | 0.093 |
| 64 | 0.214 | 0.998 | 0.283 |
| 256 | 0.590 | 3.61 | 0.962 |
| 1,024 | 2.03 | 12.8 | 3.63 |

All three kernels are Triton kernels with the same tiles of outputs, and all agreed with a calculation in FP64 to about $4\cdot10^{-4}$, which is the rounding of FP16. (The product by NVIDIA's cuBLAS in FP16 took between 0.175 and 2.2 ms.)

**Why is the first 4-bit kernel so slow?** The weights 0 and 1 of a row share byte 0, the weights 2 and 3 share byte 1. For its tile of 64 weights the kernel loads the bytes 0, 0, 1, 1, 2, 2 and so on, and likewise the scale once for *each* weight. These are index lists that are not consecutive. We suppose that the compiler cannot see that a wide load would do, and that each lane fetches a single byte.

**The second kernel** stores the same integers in another order. In each group of 128 weights, byte $j$ contains weight $j$ in its lower half and weight $j+64$ in its upper half. Then the 64 bytes of a group are loaded in one piece. All lower halves together are the first 64 weights in the right order, all upper halves the next 64. Nothing must be rearranged in registers. And one scale per output and group is loaded, not 128 copies. (The listing stands at the end of the part on Triton, when its language has been explained.)

This is the general lesson of quantized kernels: *the layout of the packed weights is a part of the algorithm.* Weights are arranged once, when the model is loaded, in the form that the kernel wants. MARLIN (Frantar and colleagues, 2024) and the kernels for the formats GPTQ and AWQ work this way.

**Why does it not become four times faster?** At batch 1 the gain is 1.9. The weights and scales have 34.6 MB, which at 874 GB/s take 0.040 ms. The kernel needs 0.092, so it is no longer limited by the memory. Unpacking, converting and multiplying now cost more than reading. With batch 1 our kernel also calculates 16 rows of which 15 are empty.

**Why does it lose at large batches?** At batch 64 every weight is used 64 times. The FP16 kernel comes near the limit of the arithmetic, and there the size of the weights does not matter any more. The conversion remains as additional work, repeated for each tile of the batch. Our kernel then needs 1.8 times as long as FP16 at batch 1,024. The authors of MARLIN report that with more refined kernels nearly the full factor can be kept up to batches of 16 to 32, and a smaller gain up to 64 or 128. If the arithmetic is the limit, one must quantize the activations as well, so that the tensor cores can use a faster format.

So a smaller file does not prove a faster kernel. There is a similar condition for **structured sparsity**: the hardware can skip zeros only in the exact pattern it knows, two of four neighbouring weights, with the right description of their places.

## Other training kernels in depth

### Fused cross-entropy, derived

Let $h$ be the final hidden states of $T$ tokens with $D$ entries each, and $W$ the output matrix with $V$ rows, one per word. The scores are $z=hW^\top$, a table of $T$ rows and $V$ columns. The right word of token $t$ is $y_t$. The mean loss is

```math
\mathcal L=\frac1T\sum_t\left(\ell_t-z_{t,y_t}\right),\qquad \ell_t=\ln\sum_ve^{z_{tv}} .
```

$\ell_t$ is again a log-sum-exp. The gradient with respect to one score is the probability minus 1 for the right word and the probability alone for the others (Chapter 2). With the factor $1/T$ we call this table $G$:

```math
G_{tv}=\frac1T\left(e^{z_{tv}-\ell_t}-[v=y_t]\right),
```

where the bracket is 1 if the condition holds and 0 otherwise. From $z=hW^\top$ follow the gradients for the hidden states and for the weights:

```math
dh=G\thinspace W=\sum_cG_c\thinspace W_c,\qquad dW_c=G_c^\top h .
```

Here $c$ numbers the chunks of the vocabulary, $W_c$ are the rows of one chunk and $G_c$ its columns. Both formulas split into chunks. And $G_c$ needs only the scores of its own chunk and the number $\ell_t$.

So the kernel goes over the vocabulary twice. The first sweep finds $\ell_t$ with the online formula. The second calculates the scores of each chunk again, forms $G_c$, adds to $dh$ and writes $dW_c$. For $V_c$ words per chunk only $TV_c$ scores exist at a time. The price is one additional matrix product: the scores are calculated twice.

Two known implementations are Liger Kernel (Hsu and colleagues, 2024) and Cut Cross-Entropy (Wijmans and colleagues, 2024). The second calculates the score of the right word separately as a single inner product. Its authors report for a model with 2 billion parameters that the memory for the loss fell from 24 GB to 1 MB.

**Skipping small gradients.** Most words have a tiny probability. Cut Cross-Entropy can skip a tile if all gradients in it are below a threshold. This is no longer exact. The target word is subtracted *before* the test, so a tile with the right word is never lost by mistake. For equal scores over 8,192 words every probability is $2^{-13}$. With a threshold of $2^{-12}$ every other word may be dropped, while the gradient of the target, $2^{-13}-1$, is kept. The test applies to whole tiles, so small entries in the tile of the target are calculated along with it. [Cut Cross-Entropy backward implementation](https://github.com/apple-aiml-research/ml-cross-entropy/blob/main/cut_cross_entropy/cce_backward.py#L1527-L1555)

Many small entries can add up. Let the hidden state be a single number, the weight of the target word 0 and that of all others 1, and let the hidden state be 0. All scores are equal. The exact gradient for the hidden state is $8191/8192$, the sum of 8,191 tiny probabilities. If all of them are dropped, the whole gradient is lost. In the laboratory the tile of the target survives with its 511 other words, so $511/8192$ remains, 6 percent of the truth. On the other data of the laboratory, which resemble a trained model, the same threshold skips many tiles and changes the gradients little. So the threshold must be judged by the *sum* of what it drops. Be careful at the beginning of the training, when the probabilities are still flat.

### The optimiser step is bandwidth-bound

After the backward pass, AdamW changes every weight. How many bytes does this need per parameter in training with mixed precision? It reads the weight in FP32 (4), the gradient in BF16 (2) and the two running means (4 + 4), together 14 bytes. It writes the weight, the two means, and a copy of the weight in BF16 for the next forward pass, again 14. For about 15 operations it moves 28 bytes. The intensity is about 0.5 operations per byte. This is far to the left on every roofline.

So the time is the number of bytes divided by the bandwidth. For 7 billion parameters at 3.35 TB/s it is 59 ms, or 0.91 ms per device if they are spread over 64 (Chapter 41).

Two things follow. *Touch each number once.* All steps belong in one kernel: unscaling the gradient, clipping, both means, weight decay, the update and the conversion. And *do not launch thousands of kernels.* A model has hundreds or thousands of separate weight tensors, many of them small. Three kernels for each of 1,000 tensors, at 5 microseconds per launch, are 15 ms. The remedy is one launch that gets a list of tensors and works through them in pieces. NVIDIA's Apex called this *multi-tensor apply*.

PyTorch's AdamW offers three versions: a loop over the tensors, `foreach`, which groups the tensors per operation, and `fused`, which does all operations in one kernel over many tensors. The December run, in FP32:

| tensors | loop | foreach | fused |
|---|---:|---:|---:|
| 1,000 tensors of 1,000 numbers | 27.5 ms | 4.35 ms | 2.16 ms |
| 1,000 tensors of 100,000 numbers | 28.2 | 12.4 | 12.5 |
| 20 tensors of 5 million numbers | 10.3 | 10.5 | 7.46 |

The loop needs about 28 microseconds per tensor, whether the tensor has 1,000 or 100,000 numbers. This is the time for launches. With many small tensors `fused` is 13 times faster. With few large ones the difference is small. The middle row surprised us. `fused` was not better than `foreach` there, and the ranges of the single runs overlap widely. Also, 100 million parameters move 2.8 GB in FP32, which would take 3.2 ms at 874 GB/s. No version comes close to this. We have not examined why.

Some newer optimizers, such as Muon and Shampoo, treat a weight matrix as a matrix and multiply it several times by others. These steps are matrix products, limited by the arithmetic. They need the whole matrix in one place, which has consequences for the distribution over devices (Chapter 41).

### Grouped GEMM for mixture-of-experts

In a mixture of experts (Chapter 42) each token is sent to a few experts, and each expert has its own weight matrix. For $E$ experts these are $E$ matrix products, and the number of rows $n_e$ changes in every step. A library function for one product at a time would need many launches. There are three ways.

*Fill up to a fixed capacity.* Every expert gets $C$ rows. Free rows are filled with zeros, and surplus tokens are dropped. Then all products have the same shape, and one batched product suffices. This is simple. But it always calculates $EC$ rows, and dropped tokens change the result.

*One kernel over a list of tiles.* The list contains pairs (expert, tile). Each program takes one entry, finds the weights of its expert and the rows of its tile, and calculates. Only the last tile of each expert has empty rows, on average about half a tile. No token is dropped. This is a **grouped GEMM**.

*A block-sparse product.* MegaBlocks (Gale and colleagues, 2022) writes the whole layer as one product with a matrix that has blocks only at certain places. This also drops nothing.

The laboratory compares the first two for 64 experts and 8,192 tokens, each sent to two experts. The mean load is 256.

| router | capacity 320: tokens dropped | rows wasted | tiles of 128: rows wasted |
|---|---:|---:|---:|
| even | 0 | 20.0% | 18.5% |
| uneven, loads 25 to 867 | 17.8% | 34.2% | 17.4% |

With an uneven router the fixed capacity does both: it drops tokens *and* wastes rows. The waste of the grouped kernel is still large here, because the mean load is only two tiles. With several thousand tokens per expert it falls to a few percent. For small groups one takes lower tiles.

Two costs are easily forgotten. The kernel must know how many tokens each expert gets before it can build its list. If the CPU does this, it must wait for the GPU. So the list is better built on the device. And the work must be spread evenly over the multiprocessors although the experts differ in size. This is the question that Stream-K answers for a single product (Chapter 38).

### Block-scaled matrix multiplication

The low-precision formats for training carry one scale for each small block of numbers along the inner dimension: 32 numbers in the MX formats, 16 in NVFP4, and 128 for the activations in the FP8 scheme of DeepSeek-V3 (Chapter 40). Let $b(k)$ be the block of the inner index $k$. Then $a_{ik}=\alpha_{i,b(k)}\hat a_{ik}$, and similarly for the other factor with the scales $\beta$. The product is

```math
c_{ij}=\sum_b\alpha_{ib}\thinspace\beta_{bj}\sum_{k\in b}\hat a_{ik}\hat b_{kj}.
```

This is the group scale from above, on both sides. The scales do not come out of the sum over $k$. The partial product of each block must be multiplied by its own pair of scales before it is added. On Hopper this is done in software, and DeepSeek-V3 combines it with moving the partial sums from the tensor cores to FP32 registers. Blackwell has instructions that read the scales and apply them in the hardware. Chapter 40 examines the errors.

### Convolution in short

A convolution (Chapter 13) moves a small window over an image. For a window of $3\times3$ and 64 input channels each output is a sum over $9\cdot64=576$ products. If one writes the 576 numbers of each window into one row of a matrix (*im2col*), the convolution becomes a matrix product, and tensor cores can do it. But each input number belongs to nine windows, so this copy is nine times as large as the input. Good kernels do not store it. They calculate the addresses and arrange the window when they fill the tile in shared memory. This is fusion again: the big intermediate table exists only in pieces.

For $3\times3$ windows there is also Winograd's method, which needs fewer multiplications and more additions, and is less exact in low precision. And in a *depthwise* convolution each channel has its own window. Then each output uses 9 numbers and not 576. The intensity is low, and the kernel is limited by the memory. For ordinary work use cuDNN. NVIDIA's library chooses among many kernels by the shape.

## Triton

### The programming model

In CUDA one writes the program of a single thread. In **Triton** (Tillet, Kung and Cox, 2019) one writes the program of a whole block of threads. Its variables are not single numbers but small arrays, for example a tile of $64\times64$ scores. How the 4,096 numbers are distributed over the threads is decided by the compiler.

The language is a part of Python. The decorator `@triton.jit` marks a kernel. When it is first called, it is compiled for the present GPU. A few functions suffice for most kernels:

| function | meaning |
|---|---|
| `tl.program_id(0)` | number of this program in the first dimension of the grid, like `blockIdx` |
| `tl.arange(0, B)` | the array 0, 1, ..., B − 1; the bounds must be known when compiling |
| `tl.load(p, mask=..., other=...)` | read from an array of addresses; where the mask is false, nothing is read and `other` is used |
| `tl.store(p, x, mask=...)` | write; where the mask is false, nothing is written |
| `tl.dot(a, b)` | matrix product of two tiles, on tensor cores if format and shape allow it |
| `tl.max`, `tl.sum` with `axis` | reduction of a tile along one axis |
| `tl.exp`, `tl.where`, `+`, `*` | operations on each entry |
| `tl.atomic_add` | atomic addition for each entry |

A parameter with the type `tl.constexpr` is a constant for the compiler. The sizes of tiles must be of this kind. A different value means a new compilation. A kernel is started with the grid in square brackets behind its name, followed by the arguments in round brackets. The addresses are calculated by hand: `x_ptr + offsets` counts in elements, not in bytes.

What is the gain? There are no barriers, no shuffles, no shared memory and no layouts of tensor cores to be programmed. What remains the task of the author? The tiling. Which program owns which output. The order of the reductions. The format of the sums. The masks at the edges. And everything we said about traffic. Triton hides the threads and not the memory. A program number also promises nothing about where or when the program runs.

For the present state: Triton 3.9.0 appeared on 27 October 2026 ([release notes](https://github.com/triton-lang/triton/releases)). Our measurements use 3.4.0. The listings keep to functions that exist in both, but we have not run them with 3.9. For searching errors, the environment variable `TRITON_INTERPRET=1` executes kernels step by step in Python instead of compiling them.

### Running the listings without a graphics card

The programs of this chapter shall also run on a computer without a GPU or without Triton. In that case the following lines provide an empty stand-in for the module. The listings then only define their functions and skip the launch. (The name `kernel` stands for `triton.jit` if kernels can run, and otherwise for a decorator that does nothing.)

```python
import importlib.util
import sys
import types

if importlib.util.find_spec("triton") is None:
    # A stand-in with just enough names to read the kernels below. It cannot run
    # them: the listings then define their functions and skip the launch.
    def keep(function=None, **options):
        return function if function else (lambda f: f)
    language = types.ModuleType("triton.language")
    language.constexpr = int
    stand_in = types.ModuleType("triton")
    stand_in.jit = stand_in.autotune = keep
    stand_in.Config = lambda *args, **options: None
    stand_in.language = language
    stand_in.is_stand_in = True
    sys.modules["triton"] = stand_in
    sys.modules["triton.language"] = language

import torch
import triton
import triton.language as tl

ready = torch.cuda.is_available() and not hasattr(triton, "is_stand_in")
kernel = triton.jit if ready else (lambda function: function)
print("Triton kernels can run here:", ready)
```

### Examples

The next listing contains four kernels: a vector addition, a softmax, a LayerNorm, and a matrix product with a GELU epilogue. They were run with Triton 3.4 and checked against PyTorch on the RTX 3090. Read the explanations below next to it.

```python
import torch, triton, triton.language as tl
# Runs only on a CUDA device; the measured results quoted below are from the RTX 3090 run.
if not torch.cuda.is_available():
    print("Triton laboratory skipped: no CUDA device")
else:
    torch.manual_seed(0); dev = "cuda"

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n                                   # boundary handling for the last block
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    x, y = torch.randn(1_000_003, device=dev), torch.randn(1_000_003, device=dev); out = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, out, x.numel(), BLOCK=1024)
    print("add:", torch.equal(out, x + y))

    @triton.jit
    def softmax_kernel(x_ptr, y_ptr, stride, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK); mask = cols < n_cols
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)                         # one read of the row, kept in registers
        e = tl.exp(x)
        tl.store(y_ptr + row * stride + cols, e / tl.sum(e, axis=0), mask=mask)

    z = torch.randn(4096, 1000, device=dev) * 5
    yz = torch.empty_like(z)
    softmax_kernel[(z.shape[0],)](z, yz, z.stride(0), z.shape[1], BLOCK=triton.next_power_of_2(z.shape[1]))
    print("softmax max error:", (yz - torch.softmax(z, -1)).abs().max().item())

    @triton.jit
    def layernorm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr, stride, n_cols, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK); mask = cols < n_cols
        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.).to(tl.float32)
        mean = tl.sum(x, axis=0) / n_cols
        xc = tl.where(mask, x - mean, 0.)                 # two-pass statistics from registers
        rstd = 1 / tl.sqrt(tl.sum(xc * xc, axis=0) / n_cols + eps)
        w = tl.load(w_ptr + cols, mask=mask); b = tl.load(b_ptr + cols, mask=mask)
        tl.store(y_ptr + row * stride + cols, xc * rstd * w + b, mask=mask)
        tl.store(mean_ptr + row, mean); tl.store(rstd_ptr + row, rstd)

    h = torch.randn(2048, 1536, device=dev) + 100.0
    w, b = torch.randn(1536, device=dev), torch.randn(1536, device=dev)
    yh, mu, rs = torch.empty_like(h), torch.empty(2048, device=dev), torch.empty(2048, device=dev)
    layernorm_kernel[(2048,)](h, w, b, yh, mu, rs, h.stride(0), 1536, 1e-5, BLOCK=2048)
    ref = torch.nn.functional.layer_norm(h, (1536,), w, b, 1e-5)
    print("layernorm max error:", (yh - ref).abs().max().item())

    @triton.autotune(configs=[triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_stages=3, num_warps=8),
                              triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_stages=4, num_warps=4),
                              triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_stages=3, num_warps=4)],
                     key=["M", "N", "K"])
    @triton.jit
    def matmul_gelu_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)        # fp32 accumulator in registers
        for k0 in range(0, K, BK):
            a = tl.load(a_ptr + rm[:, None] * sam + (k0 + rk)[None, :] * sak, mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.)
            b = tl.load(b_ptr + (k0 + rk)[:, None] * sbk + rn[None, :] * sbn, mask=((k0 + rk)[:, None] < K) & (rn[None, :] < N), other=0.)
            acc += tl.dot(a, b)                           # tensor cores for fp16/bf16 inputs
        t = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        acc = 0.5 * acc * (1 + (2 / (1 + tl.exp(-2 * t)) - 1))     # GELU epilogue: tanh(t) = 2*sigmoid(2t) - 1
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.float16), mask=(rm[:, None] < M) & (rn[None, :] < N))

    M, N, K = 2048, 4096, 1024
    A, B = torch.randn(M, K, device=dev, dtype=torch.float16), torch.randn(K, N, device=dev, dtype=torch.float16)
    C = torch.empty(M, N, device=dev, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))
    matmul_gelu_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1))
    refC = torch.nn.functional.gelu((A.float() @ B.float()), approximate="tanh")
    print("matmul+GELU max relative error:", ((C.float() - refC).abs().max() / refC.abs().max()).item())
    ms = triton.testing.do_bench(lambda: matmul_gelu_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1)))
    ms_ref = triton.testing.do_bench(lambda: torch.nn.functional.gelu(A @ B, approximate="tanh"))
    print(f"fused Triton matmul+GELU {2 * M * N * K / (ms * 1e9):.1f} TFLOP/s; cuBLAS matmul then GELU {2 * M * N * K / (ms_ref * 1e9):.1f} TFLOP/s")
```

**The addition.** `offs` is an array with the 1,024 positions of this program. The length 1,000,003 is no multiple of 1,024. The grid is rounded up with `triton.cdiv`, and in the last program `mask` is false for positions behind the end. Forgetting the mask in the *store* destroys foreign memory, and in the load it reads it. This is the most frequent mistake of beginners.

**The softmax.** One program handles one row. Since the size of a tile must be known to the compiler, the row of 1,000 numbers is loaded into a tile of 1,024. The 24 surplus places get $-\infty$ as `other`. This is the right filling, because they then neither become the maximum nor contribute to the sum. The row is read once, and maximum, exponentials and sum are calculated from the registers. For rows of many thousand numbers the tile no longer fits, and one needs the online form.

**The LayerNorm.** Here the filling is 0, and one must be careful. The mean divides by `n_cols` and not by the size of the tile. And after subtracting the mean, the surplus places would hold minus the mean and not 0. So `tl.where` puts them back to 0 before squaring. The right value for a filled place depends on the *next* operation: $-\infty$ for a maximum, 0 for a sum, 1 for a product.

**The matrix product.** Each program owns a tile of `BM` × `BN` outputs. The loop goes along the inner dimension in steps of `BK`. `rm[:, None]` and `rk[None, :]` make a column and a row out of two lists, and their combination gives the addresses of all entries of the tile. The sums are kept in FP32 while the inputs have 16 bits. After the loop the GELU is applied to the finished sums, and only then the result is stored. This is an epilogue. It uses $\tanh t=2/(1+e^{-2t})-1$.

**The autotuner.** `triton.autotune` gets a list of configurations. At the first call it runs the kernel with each of them, measures, and remembers the fastest one. `key` names the arguments whose change starts a new search.

### Causal flash attention in Triton

This is the tiled attention of the earlier edition. Compare it with the formulas: `m_i`, `l_i` and `acc` are $m$, $\ell$ and $\tilde o$, and `corr` is $e^{m-m'}$.

```python
import math
# Runs only on a CUDA device; the measured results quoted below are from the RTX 3090 run.
if not torch.cuda.is_available():
    print("Triton flash-attention laboratory skipped: no CUDA device")
else:

    @triton.jit
    def flash_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        pid_m, bh = tl.program_id(0), tl.program_id(1)            # query block, (batch*head)
        base = bh * S * D
        rm = pid_m * BM + tl.arange(0, BM); rd = tl.arange(0, D)
        q = tl.load(q_ptr + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < S, other=0.)
        m_i = tl.full((BM,), -float("inf"), tl.float32); l_i = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)
        hi = tl.minimum((pid_m + 1) * BM, S)                       # causal: skip blocks above the diagonal
        for n0 in range(0, hi, BN):
            rn = n0 + tl.arange(0, BN)
            k = tl.load(k_ptr + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < S, other=0.)
            v = tl.load(v_ptr + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < S, other=0.)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where((rm[:, None] >= rn[None, :]) & (rn[None, :] < S), s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            p = tl.exp(s - m_new[:, None]); corr = tl.exp(m_i - m_new)
            l_i = l_i * corr + tl.sum(p, axis=1)
            acc = acc * corr[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        tl.store(o_ptr + base + rm[:, None] * D + rd[None, :], (acc / l_i[:, None]).to(o_ptr.dtype.element_ty), mask=rm[:, None] < S)

    def flash_attention(q, k, v):                                  # q, k, v: (B, H, S, D) contiguous fp16
        Bsz, H, S, D = q.shape; o = torch.empty_like(q); BM, BN = 64, 64
        flash_fwd_kernel[(triton.cdiv(S, BM), Bsz * H)](q, k, v, o, S, 1 / math.sqrt(D), D=D, BM=BM, BN=BN)
        return o

    q, k, v = (torch.randn(2, 8, 1000, 64, device=dev, dtype=torch.float16) for _ in range(3))
    o = flash_attention(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
    print("Triton flash attention max error vs fp32 reference:", (o.float() - ref).abs().max().item())

    # Memory: the naive implementation materializes B*H*S*S scores; the tiled one never does.
    S_long = 8192
    qq, kk, vv = (torch.randn(1, 16, S_long, 64, device=dev, dtype=torch.float16) for _ in range(3))
    torch.cuda.reset_peak_memory_stats(); base_mem = torch.cuda.memory_allocated()
    flash_attention(qq, kk, vv); torch.cuda.synchronize()
    tiled_peak = torch.cuda.max_memory_allocated() - base_mem
    torch.cuda.reset_peak_memory_stats()
    sc = (qq @ kk.transpose(-2, -1)).float().softmax(-1).half() @ vv; torch.cuda.synchronize()
    naive_peak = torch.cuda.max_memory_allocated() - base_mem
    print(f"peak extra memory at S={S_long}: tiled {tiled_peak / 2**20:.0f} MiB, naive {naive_peak / 2**20:.0f} MiB")
```

**Measured results.** These are the numbers of the older run on the RTX 3090 with Triton 3.4, PyTorch 2.8 and CUDA 12.8. They are single runs. We repeated both listings in December. The errors and the memory were the same, and the speeds were 60.6 and 54.7 TFLOP/s.

| check | result |
|---|---|
| addition of vectors | equal in every bit |
| softmax, largest error | $4.8\cdot10^{-7}$ |
| LayerNorm, largest error, inputs with mean 100 | $9.2\cdot10^{-5}$ |
| matrix product with GELU, relative error against FP32 | $3.9\cdot10^{-4}$ |
| speed of the product with GELU | 60.5 TFLOP/s, against 53.6 for cuBLAS and then a GELU kernel |
| causal attention, largest error against FP32 | $9.2\cdot10^{-4}$ |
| additional memory for 8,192 positions and 16 heads | 16 MiB, against 8,192 MiB for the tables |

How should one read them? The error of LayerNorm looks large. But the inputs have a mean of 100, and one rounding step of FP32 near 100 is $7.6\cdot10^{-6}$. Both implementations round differently, and the outputs are of size 3 times $\gamma$. The error of the matrix product is below $4.9\cdot10^{-4}$, the rounding error of FP16, in which the result is stored.

The fused product is 13 percent faster than product and GELU in two kernels. The product itself is not faster. What is saved is one journey of the 16 MiB of outputs there and back. It is one shape and one search of the autotuner, so do not generalize.

The 8,192 MiB have a simple explanation. The scores in FP16 need 2 GiB, their copy in FP32 4 GiB, the probabilities in FP32 4 GiB, and the copy in FP16 2 GiB. Not all live at the same time. The peak is 8 GiB. The tiled kernel needs only its output.

The listing is meant for reading. It calculates the forward pass only, wants tensors without gaps in the order batch, head, position, channel, and does not save $L$.

### A forward and backward pass that belong together

For training we need the missing half. The following kernels are new. The first also returns $L$. Look for the places where it differs from the listing above: the mask can be switched off, there is a stand-in for empty rows, and the last line stores $L$.

```python
import math

@kernel
def attn_forward(Q, K, V, O, L, N, scale, causal: tl.constexpr, D: tl.constexpr,
                 BR: tl.constexpr, BC: tl.constexpr):
    # One program: BR query rows of one head. It streams over all key tiles.
    first = tl.program_id(0) * BR
    base = tl.program_id(1) * N
    row = first + tl.arange(0, BR)
    col = tl.arange(0, D)
    q = tl.load(Q + (base + row[:, None]) * D + col[None, :],
                mask=row[:, None] < N, other=0.0)
    m = tl.full((BR,), -float("inf"), tl.float32)
    l = tl.zeros((BR,), tl.float32)
    acc = tl.zeros((BR, D), tl.float32)
    end = tl.minimum(first + BR, N) if causal else N
    for start in range(0, end, BC):
        key = start + tl.arange(0, BC)
        k = tl.load(K + (base + key[:, None]) * D + col[None, :],
                    mask=key[:, None] < N, other=0.0)
        v = tl.load(V + (base + key[:, None]) * D + col[None, :],
                    mask=key[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        allowed = key[None, :] < N
        if causal:
            allowed = allowed & (key[None, :] <= row[:, None])
        s = tl.where(allowed, s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        # With other masks a row may still be empty here: use 0 as a stand-in.
        safe = tl.where(m_new > -float("inf"), m_new, 0.0)
        p = tl.exp(s - safe[:, None])
        shrink = tl.exp(m - safe)
        l = l * shrink + tl.sum(p, axis=1)
        acc = acc * shrink[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    out = acc / l[:, None]
    tl.store(O + (base + row[:, None]) * D + col[None, :], out.to(O.dtype.element_ty),
             mask=row[:, None] < N)
    tl.store(L + base + row, m + tl.log(l), mask=row < N)

def run_forward(q, k, v, causal=True, BR=64, BC=64):
    H, N, D = q.shape
    o, lse = torch.empty_like(q), torch.empty(H, N, device=q.device)
    grid = (triton.cdiv(N, BR), H)
    attn_forward[grid](q, k, v, o, lse, N, 1 / math.sqrt(D),
                       causal=causal, D=D, BR=BR, BC=BC)
    return o, lse
```

In the backward kernel a program owns a block of *keys*, as in FlashAttention-2. With a causal mask it begins with the query block that contains its first key, because earlier queries do not see it.

```python
@kernel
def attn_backward(Q, K, V, O, L, G, dQ, dK, dV, N, scale, causal: tl.constexpr,
                  D: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    # One program: BC keys of one head. It owns dK and dV of these keys.
    start = tl.program_id(0) * BC
    base = tl.program_id(1) * N
    key = start + tl.arange(0, BC)
    col = tl.arange(0, D)
    k = tl.load(K + (base + key[:, None]) * D + col[None, :],
                mask=key[:, None] < N, other=0.0)
    v = tl.load(V + (base + key[:, None]) * D + col[None, :],
                mask=key[:, None] < N, other=0.0)
    dk = tl.zeros((BC, D), tl.float32)
    dv = tl.zeros((BC, D), tl.float32)
    begin = (start // BR) * BR if causal else 0
    for first in range(begin, N, BR):
        row = first + tl.arange(0, BR)
        at = (base + row[:, None]) * D + col[None, :]
        inside = row[:, None] < N
        q = tl.load(Q + at, mask=inside, other=0.0)
        g = tl.load(G + at, mask=inside, other=0.0)
        o = tl.load(O + at, mask=inside, other=0.0)
        lse = tl.load(L + base + row, mask=row < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        allowed = (key[None, :] < N) & inside
        if causal:
            allowed = allowed & (key[None, :] <= row[:, None])
        p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
        half_p = p.to(q.dtype)
        dv += tl.dot(tl.trans(half_p), g)
        mean = tl.sum(g.to(tl.float32) * o.to(tl.float32), axis=1)
        ds = p * (tl.dot(g, tl.trans(v)) - mean[:, None])
        half_ds = ds.to(q.dtype)
        dk += tl.dot(tl.trans(half_ds), q) * scale
        # Many programs add to the same rows of dQ, in an order that nobody fixes.
        tl.atomic_add(dQ + at, tl.dot(half_ds, k) * scale, mask=inside)
    at = (base + key[:, None]) * D + col[None, :]
    tl.store(dK + at, dk, mask=key[:, None] < N)
    tl.store(dV + at, dv, mask=key[:, None] < N)

def run_backward(q, k, v, o, lse, g, causal=True, BR=64, BC=64):
    H, N, D = q.shape
    # dQ is only added to, so it must start with zeros.
    dq = torch.zeros(H, N, D, device=q.device)
    dk, dv = torch.empty_like(dq), torch.empty_like(dq)
    grid = (triton.cdiv(N, BC), H)
    attn_backward[grid](q, k, v, o, lse, g, dq, dk, dv, N, 1 / math.sqrt(D),
                        causal=causal, D=D, BR=BR, BC=BC, num_stages=1)
    return dq, dk, dv

def slow_reference(q, k, v, g, causal):
    q, k, v = (x.double().cpu().requires_grad_() for x in (q, k, v))
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        s = s.masked_fill(torch.ones(s.shape[-2:]).triu(1) > 0, -math.inf)
    o = s.softmax(-1) @ v
    o.backward(g.double().cpu())
    return o.detach(), q.grad, k.grad, v.grad

if ready:
    torch.manual_seed(0)
    for N, causal in ((65, True), (300, False), (1000, True)):
        q, k, v, g = (torch.randn(3, N, 64, device="cuda", dtype=torch.float16)
                      for _ in range(4))
        o, lse = run_forward(q, k, v, causal)
        got = (o,) + run_backward(q, k, v, o, lse, g, causal)
        errors = [((a.double().cpu() - b).norm() / b.norm()).item()
                  for a, b in zip(got, slow_reference(q, k, v, g, causal))]
        print(N, causal, "relative errors of O, dQ, dK, dV:",
              " ".join(f"{e:.1e}" for e in errors))
else:
    print("forward and backward kernels defined, not launched")
```

Follow the names in the formulas. `mean` is $D_i$, calculated from output and gradient. `p` is $e^{S-L}$, without any maximum. `dk` and `dv` stay in registers until the end. `dQ` is shared, so it receives atomic additions, and the caller must fill it with zeros before the launch.

We tested the two kernels, together with the version that adds in a fixed order, for 1, 63, 64, 65, 300 and 1,000 positions, two head sizes, four shapes of tiles, and with and without causal mask. These are 96 cases. The largest relative error of a gradient, against FP64 on the CPU, stayed below 0.5 percent in all, and was typically $2\cdot10^{-4}$. This is the size of the rounding of FP16, in which inputs, weights and $dS$ are kept.

**What is missing for production?** Dropout, shared key heads, several sequences in one batch, a choice of tiles for each head size, and a check of the arguments. A caller who passes a tensor with gaps gets wrong numbers and no message.

**Quick exercise.** Why does `attn_backward` load $O$ and $dO$ but not $P$? And what happens if the caller forgets to set `dQ` to zero?

**Solution.** $D_i$ needs only the products of $O$ and $dO$ in the same row, and $P$ is calculated again from $S$ and $L$. If `dQ` is not zero, the gradient is added to whatever was there. This is wrong for a fresh buffer, and useful if one wants to accumulate gradients on purpose.

### The kernel for 4-bit weights

This is the fast version of the weight-only kernel, whose times stand in the part on quantized products. Now its details can be read.

```python
@kernel
def matmul_w4_halves(X, W, S, Y, M, KK, NN, BM: tl.constexpr, BN: tl.constexpr):
    # Byte j of a group of 128 weights holds weight j (low) and j + 64 (high).
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    j = tl.arange(0, 64)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(0, KK // 128):
        at = X + m[:, None] * KK + g * 128 + j[None, :]
        x_low = tl.load(at, mask=m[:, None] < M, other=0.0)
        x_high = tl.load(at + 64, mask=m[:, None] < M, other=0.0)
        byte = tl.load(W + n[:, None] * (KK // 2) + g * 64 + j[None, :],
                       mask=n[:, None] < NN, other=0).to(tl.int16)
        low = ((byte & 15) - 8).to(tl.float16)
        high = ((byte >> 4) - 8).to(tl.float16)
        part = tl.dot(x_low, tl.trans(low)) + tl.dot(x_high, tl.trans(high))
        # One scale per output and group: apply it before adding to the total.
        scale = tl.load(S + n * (KK // 128) + g, mask=n < NN, other=0.0)
        acc += part * scale[None, :]
    tl.store(Y + m[:, None] * NN + n[None, :], acc.to(tl.float16),
             mask=(m[:, None] < M) & (n[None, :] < NN))
```

`X` holds the activations, `W` the packed bytes, `S` the scales. A pass of the loop handles one group of 128 weights. `byte & 15` keeps the lower four bits and `byte >> 4` the upper four, and both become signed numbers by subtracting 8. There are two small matrix products, one for each half. Then the partial result of the group is multiplied by one scale per output *before* it is added to the total. This is the rule for group scales that we derived. The caller must pack the weights in the matching order. The function `w4` in [cuda/measure_ch39.py](../cuda/measure_ch39.py) shows this in three lines.

## Tile-level programming models

### What Triton's compiler decides

A Triton program says what happens to a tile. The compiler decides how the machine does it. Its main decisions are these.

*Layouts.* Which thread holds which entry, and in which register? For loading, neighbouring threads should hold neighbouring entries. For `tl.dot` the tensor cores demand another distribution. In shared memory the entries should lie so that no bank conflicts arise. So the same tile changes its layout several times on its way.

*Conversions.* Each change of a layout costs shuffles or a detour through shared memory. The compiler tries to place them where they are cheap.

*The pipeline.* With `num_stages=3` the tiles for later steps are already loaded in the background while the present one is processed. This is the pipeline of Chapter 38. The compiler builds it, but the number of stages comes from the author or the autotuner. Each stage needs room in shared memory. Our error message above came from the third stage.

*Warps.* `num_warps` is the number of warps for one program. It does not change the result, but the number of registers per thread. In our experiment with a tile of $256\times64$, 4 warps needed 78 ms and 8 warps 2.9 ms.

The order of the programs remains with the author. In the tutorial for matrix products the parameter `GROUP_SIZE_M` numbers the tiles in groups of rows. Chapter 38 showed that this order decides how much of the traffic the L2 cache can catch.

### What autotuning can and cannot do

**Autotuning** chooses among given configurations by measuring them. Three limits are worth knowing. The choice is stored for the values of `key`. If the shape does not belong to the key, a configuration is reused for shapes for which it was never tried. Differences of a few percent lie within the noise of a shared computer, so among close candidates chance decides. And the tuner tries only what is in the list. It does not find another algorithm, such as split-K.

A fourth point surprises many. While tuning, the kernel is executed many times with the real arguments. If it *adds* to its output, like our backward pass, the result is wrong. The argument `reset_to_zero` exists for this case. Finally, another configuration means another order of additions, so the last digits can depend on the tuner. A preprint by Yang and colleagues (2026) examines this for matrix products and builds a check into the tuner that admits only configurations with the same bits.

### Layouts as functions

CUTLASS is NVIDIA's open C++ library for matrix products and similar kernels. Its core, **CuTe**, has one idea that helps to understand all others. A **layout** is a *function* that takes a coordinate and returns a place in memory. It is written as two lists, a shape and a stride. With the shape $(n_0,n_1)$ and the stride $(d_0,d_1)$ the coordinate $(x_0,x_1)$ goes to $x_0d_0+x_1d_1$. These are the strides of tensors in PyTorch.

A tile with 8 rows and 64 columns, stored row after row, has the layout ((8, 64), (64, 1)): one row further means 64 places, one column further means 1. Stored column after column it is ((8, 64), (1, 8)). The entry (3, 5) lies at $3\cdot64+5=197$ in the first and at $3+5\cdot8=43$ in the second.

A layout also accepts a single number. The entries are then counted with the *first* coordinate running fastest. Number 10 in a tile with 8 rows is row 2 of column 1, because $10=2+1\cdot8$.

Why is this useful? Because functions can be composed. Suppose one layout says which entry thread $t$ takes as its value number $v$: a **thread–value layout**. Another says where an entry lies. Applying one after the other gives the address for thread $t$ and value $v$. Cutting a matrix into tiles is also such a composition.

And the **swizzle** of Chapter 38, which avoids bank conflicts, is one more function that comes at the end. CuTe writes it as `Swizzle<3,3,3>`. It takes the three bits 6, 7 and 8 of the place, which are the row for rows of 64 numbers, and combines them by exclusive-or with the bits 3, 4 and 5, the number of the piece of 8 numbers:

```math
x\mapsto x\oplus\left(\left(\lfloor x/64\rfloor\bmod8\right)\cdot8\right).
```

For example, $x=72$ is row 1, piece 1. The row 1 is combined with the piece 1 and gives 0, so 72 goes to 64.

With functions one can *check* something. A layout for storing must send different entries to different places, otherwise one overwrites the other. A thread–value layout must hit each entry exactly once. The laboratory below tests both for a swizzled tile and for 32 threads with 16 values each.

The same ideas exist in Python. **CuTe DSL** is a part of CUTLASS 4 and gives full control over threads, layouts and the units of the newest chips. FlashAttention-4 is written in it. The newest version that we saw was CUTLASS 4.9.0 of December 2026.

### FlexAttention and block masks

Many variants of attention differ only in two places. They change each score before the softmax, for example by a penalty for distance. Or they forbid certain pairs. Writing a new kernel for each variant would be a waste. **FlexAttention** (Dong and colleagues, 2024), a part of PyTorch, takes these two places as small functions. `score_mod(score, b, h, q_idx, kv_idx)` returns the changed score, and `mask_mod(b, h, q_idx, kv_idx)` says whether a pair is allowed. The compiler puts both into a finished template of the FlashAttention type.

For speed the mask is examined once in advance. Every pair of a query block and a key block, by default $128\times128$, gets one of three marks. **Empty**: all pairs are forbidden, so the tile is skipped. **Full**: all are allowed, so the mask is not needed inside. **Partial**: the tile is calculated and the mask is applied to each entry. This table is the **block mask**.

So the kernel saves whole tiles and nothing smaller. The laboratory counts for 1,024 positions and blocks of 128, thus 64 tiles:

| mask | allowed pairs | calculated tiles | of these partial |
|---|---:|---:|---:|
| causal | 50% | 36 of 64, 56% | 8 |
| causal, window of 256 | 22% | 21 of 64, 33% | 14 |
| causal, six documents | 11% | 18 of 64, 28% | 18 |

In the last row 11 percent of the pairs are allowed, but 28 percent of the tiles must be calculated, and none of them is full. With many short documents almost every tile near the diagonal contains a boundary. In such a case a kernel for variable lengths is better, which treats each document separately.

Flashlight, a preprint of 2025 by You and colleagues, goes further. There the compiler finds the tiling itself in ordinary PyTorch code, without a fixed template.

### Research state, 2024–2026

What follows was read in the abstracts, unless we say otherwise. The numbers are those of the authors, and we have not repeated any of them. The works of 2026 are preprints.

*Attention.* FlashAttention-3 (2024) and FlashAttention-4 (2026) were treated above. We looked into the full text of both. Three works fix the reference of the softmax in advance: FoldAttention, CLiS and ScaleShift. The last one contains a finding that contradicts a common rule. With a KV cache in 4 bits, decode attention on a B200 was *no longer* limited by the memory. Unpacking the numbers and the running maximum had become the limit. This fits our experiment with 4-bit weights. MALA (Shi and colleagues) leaves out work for scores with a tiny weight. This is no longer exact attention. A work by Klockiewicz arranges the backward pass on a grid of cores so that no atomic additions are needed.

*Languages.* ThunderKittens (Spector and colleagues, 2024) offers tiles of $16\times16$ in C++. TileLang (Wang and colleagues, 2025) separates the flow of data from its distribution over threads. Yadav and colleagues (2026) compared NVIDIA's CUDA Tile with others. On a B200 a kernel of 60 lines for attention was 2.5 times as fast as FlashAttention-2, but on another Blackwell card it reached only 53 percent of it. Triton gave 62 to 101 percent of cuBLAS on all their cards. Ringlein and colleagues (2025) describe how a paged attention kernel in Triton came from 20 percent to 106 percent of the best speed.

*Correctness and automation.* Gao and colleagues (2026) read 300 reports of errors in seven kernel libraries, among them FlashAttention, Triton and CUTLASS. 60 percent did not come from the kernels themselves but from building, compilers and the environment. VeriTile (Li and colleagues, 2026) proves properties of Triton kernels in the proof assistant Lean. KernelFuser (Wang and colleagues, 2026) lets language models write fused kernels. It accepts one only if every change of the parameters stays the same and if it beats the fastest version without fusion.

Two questions remain open in these works. How does one write a kernel that stays fast when the next chip has another ratio between its units? And what is the best way for work that does not consist of dense tiles, such as routing or learned sparse attention (Chapter 21)?

### Laboratory: kernels, layouts and block masks

The last program has five parts: the loss in chunks with and without skipping, the bytes of the optimizer, the waste in a mixture of experts, layouts as functions, and block masks.

```python
# Other training kernels: chunked cross-entropy with gradient filtering, optimiser traffic, grouped-GEMM padding,
# layouts as functions with a swizzle, and block masks. CPU only.
import math
import numpy as np
import torch
k39_rng = np.random.default_rng(3902)

# 1. Chunked (fused) cross-entropy: forward by online log-sum-exp, backward chunk by chunk, against autograd.
k39_T, k39_D, k39_V, k39_Vc = 256, 64, 8192, 512
k39_h = k39_rng.standard_normal((k39_T, k39_D)); k39_W = k39_rng.standard_normal((k39_V, k39_D)) * 0.3
k39_y = k39_rng.integers(0, 600, k39_T)                         # targets drawn from the frequent part of the vocabulary
k39_h = np.hstack([k39_h, np.ones((k39_T, 1))])                # a constant feature carries a Zipf-like log-frequency bias
k39_W = np.hstack([k39_W, -2.0 * np.log1p(np.arange(k39_V))[:, None]])   # vocabulary sorted by frequency
k39_W[k39_y] += 0.25 * k39_h                                   # make the target logit large, as after some training
def k39_chunked_ce(h, W, y, Vc, eps=0.0):
    T = len(h); m = np.full(T, -np.inf); l = np.zeros(T); zy = np.einsum("td,td->t", h, W[y])
    for v0 in range(0, len(W), Vc):                            # forward: logits of one chunk at a time
        z = h @ W[v0:v0 + Vc].T; mn = np.maximum(m, z.max(1)); l = l * np.exp(m - mn) + np.exp(z - mn[:, None]).sum(1); m = mn
    lse = m + np.log(l); loss = (lse - zy).mean()
    dh = np.zeros_like(h); dW = np.zeros_like(W); skipped = 0; blocks = 0
    for v0 in range(0, len(W), Vc):                            # backward: recompute the chunk's logits
        z = h @ W[v0:v0 + Vc].T
        g = np.exp(z - lse[:, None])
        inside = (y >= v0) & (y < v0 + Vc)
        g[np.arange(T)[inside], (y - v0)[inside]] -= 1.0
        for t0 in range(0, T, 64):
            blocks += 1
            tile = g[t0:t0 + 64]
            if eps > 0 and np.abs(tile).max() < eps:
                tile.fill(0)
                skipped += 1
        g /= T; dh += g @ W[v0:v0 + Vc]; dW[v0:v0 + Vc] += g.T @ h
    return loss, dh, dW, skipped / blocks
# All probabilities fall below the filter threshold, but the target derivative remains.
flat_hidden = np.zeros((1, 1))
flat_weights = np.ones((8192, 1))
flat_weights[0] = 0
flat_target = np.array([0])
_, exact_dh, _, _ = k39_chunked_ce(flat_hidden, flat_weights, flat_target, 512)
_, filtered_dh, _, skipped = k39_chunked_ce(flat_hidden, flat_weights, flat_target, 512, 2**-12)
np.testing.assert_allclose(exact_dh, [[8191 / 8192]])
np.testing.assert_allclose(filtered_dh, [[511 / 8192]])
assert skipped == 15 / 16

k39_ht, k39_Wt = torch.tensor(k39_h, requires_grad=True), torch.tensor(k39_W, requires_grad=True)
k39_ref = torch.nn.functional.cross_entropy(k39_ht @ k39_Wt.T, torch.tensor(k39_y)); k39_ref.backward()
for k39_eps in (0.0, 2.0 ** -12):
    k39_loss, k39_dh, k39_dW, k39_frac = k39_chunked_ce(k39_h, k39_W, k39_y, k39_Vc, k39_eps)
    k39_rel = max(np.linalg.norm(k39_dh - k39_ht.grad.numpy()) / np.linalg.norm(k39_ht.grad.numpy()),
                  np.linalg.norm(k39_dW - k39_Wt.grad.numpy()) / np.linalg.norm(k39_Wt.grad.numpy()))
    print(f"1. chunked CE, filter threshold {k39_eps:.1e}: loss error {abs(k39_loss - k39_ref.item()):.1e}, "
          f"gradient relative error {k39_rel:.1e}, blocks skipped {k39_frac:.0%}")
print(f"1. logits held at once: {k39_T * k39_Vc:,} values per chunk instead of {k39_T * k39_V:,}; "
      f"for 16,384 tokens and V = 128,000 in fp32: {16384 * 128000 * 4 / 2 ** 30:.1f} GiB unchunked")

# 2. The optimiser step is bandwidth-bound: bytes moved per parameter by mixed-precision AdamW.
k39_bytes = (4 + 2 + 4 + 4) + (4 + 4 + 4 + 2)                 # read fp32 master, bf16 grad, m, v; write master, m, v, bf16 copy
print(f"2. AdamW moves {k39_bytes} bytes and ~15 FLOPs per parameter (intensity {15 / k39_bytes:.2f} FLOP/B); "
      f"7e9 parameters at 3.35 TB/s: {7e9 * k39_bytes / 3.35e12 * 1e3:.0f} ms unsharded, {7e9 * k39_bytes / 3.35e12 / 64 * 1e3:.2f} ms sharded over 64 ranks")
print(f"2. launch overhead of one kernel per tensor for 1,000 tensors x 3 kernels at 5 us: {1000 * 3 * 5e-3:.0f} ms; a multi-tensor kernel: tens of launches")

# 3. Grouped GEMM for mixture-of-experts: padding to a capacity versus padding each group to a tile multiple.
k39_E, k39_k, k39_tokens, k39_BM = 64, 2, 8192, 128
for k39_name, k39_alpha in (("uniform router", None), ("skewed router", 0.3)):
    k39_p = np.full(k39_E, 1 / k39_E) if k39_alpha is None else k39_rng.dirichlet(np.full(k39_E, k39_alpha * 10))
    k39_n = np.zeros(k39_E, int)
    for _ in range(k39_k): k39_n += np.bincount(k39_rng.choice(k39_E, k39_tokens, p=k39_p), minlength=k39_E)
    k39_cap = int(1.25 * k39_k * k39_tokens / k39_E)
    k39_dropped = np.maximum(k39_n - k39_cap, 0).sum(); k39_kept = k39_n.sum() - k39_dropped
    k39_tile_rows = (np.ceil(k39_n / k39_BM) * k39_BM).sum()
    print(f"3. {k39_name}: loads {k39_n.min()}..{k39_n.max()} (mean {k39_n.mean():.0f}); capacity {k39_cap}: rows computed "
          f"{k39_E * k39_cap}, dropped {k39_dropped} ({k39_dropped / k39_n.sum():.1%}), wasted {1 - k39_kept / (k39_E * k39_cap):.1%}; "
          f"dropless with tiles of {k39_BM}: rows {k39_tile_rows:.0f}, wasted {1 - k39_n.sum() / k39_tile_rows:.1%}")

# 4. Layouts as functions: (shape, stride) maps a coordinate to an offset; a swizzle is a function composed after it.
class K39Layout:
    def __init__(s, shape, stride): s.shape, s.stride = shape, stride
    def size(s): return math.prod(s.shape)
    def __call__(s, i):                                        # colexicographic: the first mode varies fastest
        off = 0
        for n, d in zip(s.shape, s.stride): off += (i % n) * d; i //= n
        return off
k39_rowmajor = K39Layout((8, 64), (64, 1))                      # an 8 x 64 bf16 tile, coordinate (r, c) -> 64 r + c
k39_swz = lambda x: x ^ (((x >> 6) & 7) << 3)                  # CuTe-style Swizzle<3,3,3>: row bits 6..8 xor chunk bits 3..5
k39_offsets = [k39_swz(k39_rowmajor(i)) for i in range(k39_rowmajor.size())]
assert sorted(k39_offsets) == list(range(512))                 # a bijection: no element lost or duplicated
def k39_banks(elem_offsets):                                   # 2-byte elements, 4-byte banks: max distinct words per bank
    per = {}
    for w in {o // 2 for o in elem_offsets}: per.setdefault(w % 32, set()).add(w)
    return max(len(v) for v in per.values())
k39_chunk = lambda f, j: [f(r * 64 + 8 * j + e) for r in range(8) for e in range(8)]   # chunk j of rows 0..7
print(f"4. 16-byte chunk column read: {max(k39_banks(k39_chunk(lambda x: x, j)) for j in range(8))}-way plain, "
      f"{max(k39_banks(k39_chunk(k39_swz, j)) for j in range(8))}-way swizzled; swizzled layout is a bijection on 512 offsets")
k39_tv = K39Layout((32, 16), (16, 1))                          # thread t owns 16 consecutive elements: (t, v) -> 16 t + v
k39_tile = sorted(k39_tv(i) for i in range(k39_tv.size()))
print(f"4. thread-value layout covers the 512-element tile exactly once: {k39_tile == list(range(512))}; "
      f"thread 3, value 5 -> offset {k39_tv(3 + 32 * 5)}")

# 5. Block masks: classify (query block, key block) pairs as empty, partial or full, and skip the empty ones.
k39_N, k39_B = 1024, 128
k39_docs = np.repeat(np.arange(6), np.diff(np.r_[0, np.sort(k39_rng.choice(np.arange(1, k39_N), 5, replace=False)), k39_N]))
k39_masks = {"causal": lambda q, k: q >= k, "causal, window 256": lambda q, k: (q >= k) & (q - k < 256),
             "causal, documents": lambda q, k: (q >= k) & (k39_docs[q] == k39_docs[k])}
k39_q, k39_kk, k39_v = (k39_rng.standard_normal((k39_N, 32)) for _ in range(3))
for k39_name, k39_mm in k39_masks.items():
    k39_full_mask = k39_mm(np.arange(k39_N)[:, None], np.arange(k39_N)[None, :])
    k39_kinds = {"empty": 0, "partial": 0, "full": 0}; k39_out = np.zeros((k39_N, 32))
    for i0 in range(0, k39_N, k39_B):
        s_rows = []; m = np.full(k39_B, -np.inf); l = np.zeros(k39_B); acc = np.zeros((k39_B, 32))
        for j0 in range(0, k39_N, k39_B):
            blk = k39_full_mask[i0:i0 + k39_B, j0:j0 + k39_B]
            kind = "empty" if not blk.any() else ("full" if blk.all() else "partial"); k39_kinds[kind] += 1
            if kind == "empty": continue                       # never computed
            s = k39_q[i0:i0 + k39_B] @ k39_kk[j0:j0 + k39_B].T / math.sqrt(32)
            if kind == "partial": s = np.where(blk, s, -np.inf)   # mask evaluated only on partial blocks
            mn = np.maximum(m, s.max(1)); safe = np.where(np.isfinite(mn), mn, 0.0)   # rows with no allowed key yet
            p = np.exp(s - safe[:, None]); c = np.where(np.isfinite(m), np.exp(m - safe), 0.0)
            l = l * c + p.sum(1); acc = acc * c[:, None] + p @ k39_v[j0:j0 + k39_B]; m = mn
        k39_out[i0:i0 + k39_B] = acc / l[:, None]
    k39_s = np.where(k39_full_mask, k39_q @ k39_kk.T / math.sqrt(32), -np.inf)
    k39_p = np.exp(k39_s - k39_s.max(1, keepdims=True)); k39_refo = (k39_p / k39_p.sum(1, keepdims=True)) @ k39_v
    k39_tot = sum(k39_kinds.values())
    print(f"5. {k39_name:20s}: blocks computed {k39_kinds['partial'] + k39_kinds['full']}/{k39_tot} ({(k39_kinds['partial'] + k39_kinds['full']) / k39_tot:.0%}), "
          f"partial {k39_kinds['partial']}; allowed pairs {k39_full_mask.mean():.0%}; max error {np.abs(k39_out - k39_refo).max():.1e}")
```

In part 1 the chunked loss and its gradients agree with automatic differentiation up to rounding. With the threshold of $2^{-12}$, 73 percent of the tiles are skipped, and the gradients change by 0.1 percent on these data. In part 4 a warp that reads the same piece of eight rows meets an 8-way bank conflict without the swizzle and none with it. The swizzled places are again the numbers 0 to 511, each once.

## Compilers and libraries

### From library to hand-written kernel

There is a ladder of tools. Each step down gives more control and costs more work.

| tool | what you write | what it decides for you | good for |
|---|---|---|---|
| library (cuBLAS, cuDNN, FlashAttention, FlashInfer) | one call | everything | the standard operation in a supported format |
| `torch.compile`, XLA | normal model code | fusion, order, code for fused parts | chains of elementwise operations and reductions |
| FlexAttention | two small functions | the whole kernel | variants of attention |
| Triton, CUDA Tile, TileLang | what happens to a tile | threads, layouts, pipeline | new fusions and formats |
| CuTe DSL, CUTLASS, ThunderKittens | threads, layouts, units | registers, single instructions | the last tens of percent on a certain chip |
| CUDA C++, PTX | everything | little | very special cases, learning |

The rule is: *library first, compiler second, own kernel last.* Go down one step only if a measurement shows that the step above is not enough.

**The libraries.** cuBLAS and cuBLASLt offer matrix products with epilogues such as bias and activation, and with FP8. cuDNN has convolutions, normalizations and fused attention. CUB has reductions, scans, sorting and histograms (Chapter 38). CUTLASS is a collection of building blocks. It describes a product as a hierarchy of tiles for block, warp and instruction. FlashInfer (Ye and colleagues, 2025) is a library of attention kernels for servers, with paged caches and sequences of different lengths.

### What torch.compile does

`torch.compile` (Chapter 47) has three parts. **TorchDynamo** looks at the bytecode of the Python program while it runs and records the operations on tensors as a graph. If it meets something that it cannot record, such as an `if` that depends on a value of a tensor, `.item()`, or a call into a foreign library, it ends the graph, runs this piece normally, and begins a new graph. This is a **graph break**. **AOTAutograd** builds the backward graph in advance, so that it can be improved too. **TorchInductor** fuses operations and writes code: Triton kernels for GPUs, C++ for CPUs. Large matrix products go to cuBLAS, or, if one allows a search, to generated Triton kernels if these are faster.

The gain comes from less memory traffic and fewer launches. So it is large for chains of small operations and small for a model that spends its time in large matrix products and in attention, which are already fused.

The documentation of PyTorch 2.16 names four modes. `default` is the balance between speed and compile time. `reduce-overhead` uses CUDA graphs (Chapter 38), so that starting the kernels costs the host less. `max-autotune` searches among Triton kernels and templates for matrix products, and `max-autotune-no-cudagraphs` does the same without graphs. If a shape changes, the program may be compiled again. With `dynamic=True` it tries to build kernels for variable sizes from the beginning. Two questions reveal most disappointments. How many graph breaks are there? And is the program compiled again and again?

### Other compilers

**XLA** is used by JAX and TensorFlow. It compiles whole programs, fuses strongly, chooses layouts, and can distribute the calculation over many devices. **TVM** and compilers on the basis of **MLIR** translate for very different hardware and search for good schedules.

### Why not fuse an entire Transformer block?

If fusion is good, why not put a whole layer into one kernel? Because the parts want different things. A matrix product wants large tiles in the layout of the tensor cores. Attention wants its own tiles. The next matrix product mixes *all* columns of a row, so it cannot begin with a tile of the last result unless the tile has complete rows. Elementwise operations do not care. One kernel for all would need a compromise in tiles and many registers. And in training, results such as the output of attention are needed for the backward pass and must be stored anyway.

Practical systems therefore fuse *within* groups: epilogues into matrix products, attention into one kernel, chains of elementwise operations together. Kernels that run whole decoding steps without returning to the host are a direction of research for very short response times.

## Testing a kernel

### Tests that find something

Chapter 38 showed kernels with missing barriers that gave the right result every time. The arithmetic has the same problem. A test can pass although the kernel is wrong, because the inputs do not reach the mistake.

We make this visible. The next program contains a tiled attention with six planted mistakes, one at a time, and five tests. Which test finds which mistake?

```python
import numpy as np

def tiled(Q, K, V, B, causal, bug=""):
    """Tiled attention with an optional planted mistake."""
    N, d = Q.shape
    O = np.zeros_like(Q)
    last = N // B * B if bug == "tail dropped" else N
    for i in range(0, last, B):
        q, rows = Q[i:i + B], np.arange(i, min(i + B, N))
        m, l, o = np.full(len(q), -1e30), np.zeros(len(q)), np.zeros_like(q)
        stop = i + (0 if bug == "diagonal tile left out" and i else B) if causal else N
        for j in range(0, min(stop, N), B):
            k, v, keys = K[j:j + B], V[j:j + B], np.arange(j, min(j + B, N))
            s = q @ k.T / (np.sqrt(d) if bug != "scale forgotten" else 1)
            if causal:
                shift = 1 if bug == "mask one too wide" else 0
                s = np.where(keys <= rows[:, None] + shift, s, -np.inf)
            new = np.maximum(m, s.max(1))
            shrink = np.exp(np.maximum(m - new, -700))
            p = np.exp(s - new[:, None])
            l = l * (1 if bug == "sum not rescaled" else shrink) + p.sum(1)
            o = o * (1 if bug == "values not rescaled" else shrink[:, None]) + p @ v
            m = new
        O[i:i + B] = o / l[:, None]
    return O

def reference(Q, K, V, causal):
    s = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        s = np.where(np.tril(np.ones_like(s)) > 0, s, -np.inf)
    p = np.exp(s - s.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True) @ V

rng = np.random.default_rng(393)
draw = lambda n: [rng.standard_normal((n, 16)) for _ in range(3)]
constant = [np.ones((32, 16)) for _ in range(3)]
Q, K, V = draw(32)
tests = {"one tile": (draw(16), False), "constant input": (constant, False),
         "two full tiles": ((Q, K, V), False), "causal": ((Q, K, V), True),
         "causal, N=33": (draw(33), True)}
print(f"{'planted mistake':24s}", "  ".join(tests))
for bug in ("", "sum not rescaled", "values not rescaled", "scale forgotten",
            "mask one too wide", "diagonal tile left out", "tail dropped"):
    found = []
    for name, (data, causal) in tests.items():
        error = np.abs(tiled(*data, 16, causal, bug) - reference(*data, causal)).max()
        found.append(("found" if error > 1e-9 else "-").ljust(len(name)))
    print(f"{bug or 'none':24s}", "  ".join(found))
```

| planted mistake | one tile | constant input | two full tiles | causal | causal, length 33 |
|---|---|---|---|---|---|
| sum not rescaled | – | – | found | found | found |
| values not rescaled | – | – | found | found | found |
| scale forgotten | found | – | found | found | found |
| mask one too wide | – | – | – | found | found |
| diagonal tile left out | – | – | – | found | found |
| tail dropped | – | – | – | – | found |

A constant input finds nothing at all, since any average of equal values is right. A small input that fits into one tile never executes the merging. Only a length that is no multiple of the tile reaches the tail. The last test finds all six. This does not prove that it finds every other mistake. But the method is useful for one's own tests: *plant a mistake and see whether the test complains.* It is called **mutation testing**.

### A checklist in the order of cost

*Compare with a reference.* The reference is simple, slow and more exact, for example FP64 on the CPU. Report the largest error and where it occurs, absolute and relative. State the tolerance beforehand and give a reason. For FP16 outputs one expects relative errors around $5\cdot10^{-4}$, for FP32 with sums over a few thousand numbers around $10^{-6}$. If an error is ten times larger than expected, look for the cause and do not raise the tolerance.

*Choose the shapes.* Size 0 and 1, one less than a tile, exactly a tile, one more, several tiles plus a remainder. And once a tensor with more than $2^{31}$ elements or bytes, if the kernel claims to support it.

*Choose the values.* Large scores such as 1,000, equal values, a row with variance zero, rows without any allowed key. Rising scores force a correction in every tile and falling ones none. Infinity and NaN must propagate if the operation promises this.

*Use what must hold.* Weights add up to one. The rows of $dS$ add up to zero. A softmax does not change if a constant is added to the row. If the keys and values are permuted together, attention without a mask gives the same result up to rounding. Such checks need no reference and work for large inputs.

*Check the backward pass* with finite differences in FP64 for small sizes, `torch.autograd.gradcheck`, or against automatic differentiation of the simple version.

*Use the sanitizers* for kernels in CUDA (Chapter 38). *Run every configuration of the autotuner*, not only the fastest. Another chip will choose another one.

*Repeat.* Run the same input 100 times and compare the bits. If they differ, you should be able to say which addition is responsible.

And keep measurements of speed separate from tests. State the shape, the chip, the versions, the number of repetitions and the spread, and compare with the best existing kernel and not with a weak one.

## A kernel specification template

Before the first line of code, write a page that somebody else could use to build the kernel. Chapter 38 called this the contract. For kernels of machine learning it should answer the following questions. We fill it in for our attention kernel.

| question | example: tiled causal attention, forward |
|---|---|
| What is calculated? | $O=\mathrm{softmax}(QK^\top/\sqrt d)V$ row by row, and $L$ |
| Shapes and layout | $Q,K,V$: heads × N × d, without gaps; no overlap of input and output |
| Formats | inputs and output FP16; scores, sums and $L$ in FP32; weights in FP16 for the product |
| Preconditions | $d$ a power of two; N at least 1; addresses on the device |
| Edges | any N; rows without allowed key do not occur with a causal mask |
| Ownership | each program writes the rows of one query block of one head |
| Synchronization | none between programs |
| Tiles and resources | $64\times64$, 4 warps; fails with a message if shared memory does not suffice |
| Error | largest difference below $2\cdot10^{-3}$ for inputs of size 1, against FP64 |
| Repeatability | same bits for the same tiles; other tiles may give other last digits |
| Traffic | $2Nd+2Nd\lceil N/B_r\rceil$ numbers per head, without caches |
| Speed, measured | 1.33 ms for 8 heads, N = 8,192, d = 64, RTX 3090, December run |

Distinguish a precondition from a preference. "The inner length must be divisible by the tile" is a precondition if there is no path for the rest: otherwise the result is wrong. "Multiples of 64 are faster" is a preference. State also which chips and features are required, whether arrays may be the same, and how the time was measured.

## How to answer "write a kernel for X"

In an interview you have perhaps 30 minutes and no compiler. The interviewers want to see how you think. The following order works for most operations, and we follow it with one example: *write a kernel for RMSNorm with the residual addition before it*, thus $y=\gamma\cdot u/\sqrt{\mathrm{mean}(u^2)+\epsilon}$ with $u=x+r$.

**Clarify.** What are the shapes and formats? Is there a library or a compiler that does it? Forward only, or training too? In the example: 16,384 rows with 4,096 columns in BF16, training.

**Write the formula and find the dependencies.** What can be calculated for each element alone, what needs a whole row, what a column? Here: $u$ for each element, then *one sum over the row*, then the output for each element.

**Count bytes and operations.** Per element two reads and one write in BF16, 6 bytes, plus $\gamma$, which is shared by all rows. About 5 operations. So the intensity is near 1, and the kernel is limited by the memory. The least time is $16{,}384\cdot4{,}096\cdot6$ bytes = 403 MB, on an H100 with 3.35 TB/s 0.12 ms. Two separate kernels would move 10 bytes per element.

**Choose the owner and the tile.** One program per row, since the sum runs over the row. A row has 4,096 numbers. With 128 threads these are 32 for each, which fit into registers. So the row is read once.

**Write the kernel.** Load, add, sum of squares, output, with masks for the edge and sums in FP32.

**Name the numerics.** BF16 to FP32 before squaring. No cancellation, since nothing is subtracted. $\epsilon$ inside the root.

**Speak about the backward pass.** Save one number per row, the reciprocal of the root. $u$ is needed again. It is calculated from $x$ and $r$ if these are stored, otherwise it must be stored. The gradient for $\gamma$ is a sum over the rows and needs partial sums per block.

**Test and measure.** Reference in FP64, a row of zeros, lengths that do not fit the tile, planted mistakes. Then compare with 0.12 ms.

**Say what you would do next.** Wider rows need several programs or a loop. Is the operation before it a matrix product? Then make the whole thing an epilogue of it, if the tile contains complete rows.

Whoever goes through these steps aloud has shown everything that is important, even if the code is not complete. The most frequent mistake is to begin with the code.

The last program checks the calculations that were done by hand in the text and in the exercises. It prints one line if all are right.

```python
# The small hand calculations of this chapter.
from math import ceil, e, exp, log, sqrt

def near(x, y, tol=0.01):
    return abs(x - y) <= tol * abs(y) + 1e-12

# The four queries, online softmax and merging.
assert (1 * 1 + 4 * 2 + 4 * 3 + 16 * 4) / 25 == 3.4 == 5.3125 / 1.5625
assert near(e**-2 + 1.5, 1.635) and near(1.368 * exp(-3) + 1, 1.068, 0.001)
assert 4 * 4 * 2 + 2 * 4 * 2 * 4 * 2 // 2 == 96 and 4 * 4 + 4 * 32 + 4 * 4 == 160
assert near((2 / 3 + 10) / (1 / 3 + 1), 8) and near((0.25 + 2) / 1.25, 1.8)
row = [w / 25 * (v - 3.4) for w, v in zip((1, 4, 4, 16), (1, 2, 3, 4))]
assert abs(sum(row)) < 1e-12 and near(row[3], 0.384)
# Fusion and attention on the RTX 3090.
assert near(3.182 / 1.243, 2.56) and near(10.42 / 2.289, 4.55)
assert near(16.99 / 1.33, 12.8)
operations = 8 * 4 * 8192**2 * 64
assert near(operations / 2.289e-3, 60e12) and near(60 / 71, 0.845)
def streamed(rows, heads=8, n=8192, d=64):
    return heads * 2 * (2 * n * d + 2 * n * n * d / rows)
assert [round(streamed(b) / 1e9, 1) for b in (16, 32, 64, 128)] == [8.6, 4.3, 2.2, 1.1]
assert near(8192 / (874e9 / 82), 770e-9) and near(2 * 64**3 / (71e12 / 82), 605e-9)
assert near(2 * 64**3 / (989e12 / 132), 70e-9) and near(8192 / (3350e9 / 132), 323e-9)
assert near(8 * 131072 * 64 * 4 / 0.3146e-3, 853e9)
# Exponentials.
records = sum(1 / b for b in range(1, 129))
assert near(records, 5.43) and near(82 * 16 * 1.93, 2532) and near(3330 / 2390, 1.39)
cubic = 1 + 0.3 * (0.69512 + 0.3 * (0.22765 + 0.3 * 0.07706))
assert near(cubic, 2**0.3, 1e-4) and near(2**-9 / 8.7e-5, 22, 0.03)
assert near(sqrt(2 * log(128)), 3.1) and near(sqrt(2 * log(256)), 3.3)
# Quantized products, loss, optimizer.
mb = 16384 * 4096 / 2 / 1e6 + 16384 * 32 * 2 / 1e6
assert near(mb, 34.6) and near(mb / 874, 0.040, 0.02) and near(0.1751 / 0.0922, 1.9)
assert near(3.631 / 2.029, 1.8) and near(0.9032 / 0.1751, 5.2) and near(71 / 0.936, 76)
assert near(16384 * 128000 * 4 / 2**30, 7.8) and near(511 / 8191, 0.062)
assert near(7e9 * 28 / 3.35e12, 0.0585) and near(1e8 * 28 / 874e9, 3.2e-3)
assert near(27.51 / 2.161, 12.7) and near(16384 * 4096 * 6 / 3.35e12, 0.12e-3)
# Questions and exercises.
assert near(4 * 128**2 / 5e4, 1.31) and near(4 * 64**2 / 5e4, 1 / 3, 0.02)
assert near(1 - 0.98**32, 0.48) and near(4 * 32768**2 * 16384 / 1.17e5, 6.0e8)
assert ceil(1023 / 128) + 1 == 9 and near(2 * 8192 * 128000 * 4096, 8.6e12)
assert 16 + 16 + 16 + 32 == 80 and near(2**-4.5, 0.04419, 0.001)
assert (64 * 64 * 2) // 128 == 64 and 1000 * 2**20 < 2**31
print("all small calculations of this chapter: passed")
```

## Interview questions with model answers

These answers have the length that one can speak in one or two minutes.

**"Derive online softmax and explain why FlashAttention is exact."** Keep the running maximum $m$ and the sum $\ell$ of $e^{x-m}$. When the maximum rises to $m'$, multiply the sum by $e^{m-m'}$. This converts all old terms to the new reference. Two partial states are merged in the same way, in any order. FlashAttention applies the same factor to a running weighted sum of the values. After all blocks it holds $\sum_je^{s_j-m}v_j$, and dividing by $\ell$ gives the exact output, up to rounding.

**"What does FlashAttention save, and what does it not?"** It never stores the $N\times N$ tables of scores and weights. The memory becomes linear in $N$, and the traffic falls from the order of $N^2$ to $N^2d^2/M$, where $M$ is the size of the fast memory in numbers. It does not save operations, there are still $4N^2d$, and the backward pass even repeats some. It also does not make the KV cache smaller.

**"Why is recomputation in the backward pass faster than storing $P$?"** Reading a stored table costs memory bandwidth, and this is the scarce resource of the simple version. Calculating a tile of $P$ again needs queries and keys that must be loaded anyway, a matrix product on tensor cores that are otherwise waiting, and one exponential per entry. With the saved log-sum-exp the final weights come out at once. And the memory for the table is not needed at all, which is often the more important point.

**"How do you parallelize decode attention?"** There is one query per sequence, so there are no query blocks to distribute. Cut the keys into pieces, let each block calculate the state of its piece, and merge the states with the online-softmax formula. With shared key heads, handle all query heads of a group together, so that each key is read once. Say also when it does not help: if there are already enough heads and sequences to fill the chip.

**"Write the zero-point correction for an INT8 GEMM."** $\sum(q-z_x)(r-z_w)=\sum qr-z_w\sum q-z_x\sum r+Kz_xz_w$. The sums over the weights are calculated once, those over the activations in each call. The scales are applied in the epilogue if they belong to whole channels. With symmetric weights $z_w=0$, and two of the terms vanish.

**"What does Triton automate, and what remains your job?"** It distributes a tile over threads and registers, builds the background loads and the use of tensor cores and shared memory, and measures given configurations. I still choose the tiles and who writes which output, the masks and filling values, the order of reductions, and the format of the sums. And I test every configuration that the tuner may choose.

**"When should you not write a kernel?"** If a library has it, if a compiler produces the same, or if the share of the time is small. In our experiment a hand-written fused chain was one percent faster than `torch.compile`. A kernel pays if the algorithm must change, as with online softmax, or if the format or shape is not supported.

**"You fuse two kernels. How much faster will it get?"** Count the bytes before and after. If both are limited by memory, the ratio of the bytes is the best possible gain, plus the saved launch. Then check three things: does the fused kernel still fit into registers, does anybody else need the intermediate result, and how large is its share of the whole step?

**"Your LayerNorm is wrong only for inputs with a large mean. Why?"** Probably the variance is calculated as the mean of the squares minus the square of the mean. Both numbers are large and nearly equal, and their difference loses most digits. Use Welford's method, or two passes over a copy of the row in registers, and keep the sums in FP32.

## Hard interview questions with worked answers

Interviews about kernels ask for three abilities: to count traffic, to derive the algebra that makes tiling exact, and to test. The questions below go deeper than the short ones above. Try each before reading the answer.

**Q1 (math). "Derive how two partial softmax-attention results are merged, as in split-K or flash-decoding."** Split the keys into two groups. For group $b$ calculate its largest score $m_b$, the sum $\ell_b=\sum_je^{s_j-m_b}$, and the weighted sum of the values $o_b=\sum_je^{s_j-m_b}v_j$, *not* divided. Let $m=\max(m_1,m_2)$. Then

```math
\ell=e^{m_1-m}\ell_1+e^{m_2-m}\ell_2,\qquad o=\frac{e^{m_1-m}o_1+e^{m_2-m}o_2}{\ell}.
```

*Why:* the factor $e^{m_b-m}$ turns every term $e^{s_j-m_b}$ into $e^{s_j-m}$. So numerator and denominator are the complete sums over both groups with a common reference, and their quotient is the softmax average.

The state of a union depends only on its members. So the groups can be merged in any order or in a tree. FlashAttention uses this to stream over the keys, split-K to divide the long cache of one query among many blocks, and ring attention to divide it among devices.

What if a group has already been divided? Let $\bar o_b=o_b/\ell_b$ be its finished output and $L_b=m_b+\ln\ell_b$ its log-sum-exp. Then the merged output is the average of $\bar o_1$ and $\bar o_2$ with the weights $e^{L_1}$ and $e^{L_2}$, because $e^{L_b}$ is the full sum of the exponentials of the group. So the pair of output and log-sum-exp is enough. An empty group has $\ell_b=0$ and is skipped.

**Q2 (math). "What is the HBM traffic of standard attention versus FlashAttention?"** Three separate kernels read inputs and write outputs, $4Nd$ numbers per head, and write and read the tables $S$ and $P$, $4N^2$. FlashAttention keeps the scores on the chip. With queries outside it moves $2Nd+2N^2d/B_r$, and with the largest possible query block, about $4N^2d^2/M$ for the second part.

Now numbers. For $d=128$ and 100 KB of fast memory, or 50,000 numbers of 2 bytes, $4d^2/M=1.3$. This is to be compared with 4 for the tables, so a third. For $d=64$ it is a twelfth. The memory for the tables disappears completely in both cases, and this is often the greater gain.

Two additions show experience. The count has no L2 cache. In practice, neighbouring blocks stream the same keys, and small tiles are better than the count says. And once the traffic is below the ridge, less traffic brings nothing. For what the lower bound in the paper says and does not say, see Q7.

**Q3 (math). "How much does tiling reduce global-memory loads in matrix multiplication?"** In a simple kernel for $C=AB$ with $n\times n$ matrices, one thread calculates one output. It loads a row of $A$ and a column of $B$, $2n$ numbers. For $n^2$ outputs these are $2n^3$ loads. Every number is loaded $n$ times.

With tiles of $T\times T$ a block calculates $T^2$ outputs. It goes over $n/T$ pairs of input tiles and loads $2T^2$ numbers for each, together $2nT$. There are $(n/T)^2$ blocks. So the total is $2n^3/T$, a factor of $T$ less. For $T=32$ and $n=1024$ these are 67 million loads instead of 2.1 billion.

The same idea works one level higher, between shared memory and registers. How far can one go? Chapter 38 proves that $2n^3/\sqrt M$ is about the least possible with a fast memory of $M$ numbers.

**Q4 (depth). "How would you write a fused LayerNorm forward kernel, and what limits its speed?"** Give each row to one warp, or to one block if the rows are wide. Load the row once. Calculate mean and variance, either with Welford's method in one pass or in two passes over the copy in registers. Combine the lanes with shuffles, and the warps through shared memory. Then normalize, scale, shift and write.

The kernel moves each number in once and out once and does a few operations, so the memory is the limit. What matters are loads of 16 bytes and enough requests on their way. The target is the bandwidth and not the operations.

Sums belong in FP32, also for inputs in BF16. Save the mean and the reciprocal of the standard deviation per row for the backward pass. If a residual addition stands before the normalization, take it into the kernel. That saves one writing and one reading of the whole tensor. In a masked tile, remember that the filled places must be zero *after* subtracting the mean.

**Q5 (depth). "Why are weight-only quantized kernels (4-bit weights, 16-bit activations) faster for decoding, and when are they not?"** With a small batch each step reads all weights and uses each once per sequence. The time is given by the bytes. Four bits instead of 16 cut them almost by four, and the arithmetic has time to unpack.

With a growing batch each weight is used more often. At some point the arithmetic is the limit. Then the size of the weights does not matter, and unpacking and scaling are additional work. In our measurement on an RTX 3090 the 4-bit kernel was 1.9 times as fast up to batch 16 and 1.8 times slower at batch 1,024.

There is a second condition. The packed weights must lie in the order in which the kernel wants them. The same kernel with an unsuitable order was five times slower than FP16, even at batch 1. For prefill and large batches one quantizes the activations too, so that the tensor cores can use FP8 or INT8.

**Q6 (debugging). "How do you test a custom kernel properly?"** Against a simple reference in higher precision, with a tolerance that follows from the format and the length of the sums (Chapter 6). Choose shapes that reach every path: 1, one less than a tile, a tile, one more, and a remainder with a mask. Choose values that reach every branch: rising scores, large scores, rows without allowed keys, zero variance. Check what must hold, for example that the rows of $dS$ add up to zero. Check gradients with finite differences or automatic differentiation in FP64.

Then use the sanitizers for wrong addresses and races, since these can give right results by luck. Test tensors with gaps or transposed ones if the kernel claims to accept them, and sizes beyond 32-bit indices. Plant mistakes and see whether the tests find them. In our table a test with constant inputs found none of six. Measure the speed separately.

**Q7 (math). "Derive FlashAttention's HBM traffic from its block sizes, and explain why it beats the matrix-multiplication bound you would naively apply to $QK^\top$."** With query blocks of $B_r$ rows outside, $Q$ is read once and $O$ written once, $2Nd$. $K$ and $V$ are read once for each of the $N/B_r$ query blocks, $2N^2d/B_r$. The fast memory holds the query tile and the running output, so $B_r\approx M/(2d)$, and together $2Nd+4N^2d^2/M$.

For a matrix product with outer sizes $m,n$ and inner size $k$ one knows the rule $2mnk/\sqrt M+mn$. For $QK^\top$ it would give $2N^2d/\sqrt M+N^2$. Both terms are larger. The second is not needed, because the $N^2$ scores are never written. They are consumed on the chip. And the first is not the right one here. It belongs to square tiles, which are the best choice if the inner size is large. Here the inner size $d$ is smaller than $\sqrt M$. Then one can keep $M/d$ complete query rows resident, and every key needs to pass only once per block. Compare $d^2/M$ with $d/\sqrt M$: the first is the square of the second, and smaller if $d< \sqrt M$.

A good interviewer then asks for the lower bound. The paper proves only that no exact method is better *for all* $M$ between $d$ and $Nd$. The proof uses the end of the range, where the formula equals the size of the inputs. Optimality at each single $M$ is not proved there.

**Q8 (depth). "Your FlashAttention backward gives slightly different $dQ$ on every run. Is that a bug?"** Probably not. If each block owns a group of keys, it keeps their $dK$ and $dV$ and adds its part of $dQ$ to global memory with atomic additions. The order of arrival changes from run to run, and floating-point addition depends on the order.

I would check three things. $dK$ and $dV$ must be equal in every bit. $dQ$ may differ only by the size of rounding; in our run the relative difference was below $3\cdot10^{-8}$. And the rows of $dS$ must add up to zero. If $dQ$ differs by much more, look for a race or a buffer that was not set to zero.

If equal bits are required, there are three ways: a separate pass for $dQ$ with the queries outside, additions in a fixed order with a lock, or additions of integers on a grid. In our simple kernel the separate pass cost about 20 percent more.

**Q9 (math). "Why does attention on a B200 need software exponentials when matrix multiplication does not?"** For each score there are $4d$ operations on the tensor cores and one exponential. A B200 does 8,192 and 16 of them per tick and multiprocessor. For $d=128$ the times are $512/8192=1/16$ and $1/16$ tick, thus equal. For $d=64$ the exponential takes twice as long. On an H100, with 4,096 operations, the ratio at $d=128$ is 0.5.

If both overlap, the longer one decides. So on the B200 the exponential unit is at the limit. Calculating a part of the exponentials as $2^n\cdot2^f$, with a cubic for $2^f$ on the ordinary FP32 units, relieves it. The error of about $10^{-4}$ disappears when the weights are rounded to BF16, whose own rounding error is up to $2\cdot10^{-3}$. A matrix product contains no exponential. It needs only larger tiles.

**Q10 (math). "Prove that skipping the online-softmax rescaling when the maximum grows by less than a threshold gives the exact output."** For every constant $r$ the output is $\sum_je^{s_j-r}v_j$ divided by $\sum_je^{s_j-r}$, because $e^{-r}$ cancels. The kernel keeps both sums relative to its present reference $r$.

*Claim:* after each block both sums are right for all keys so far, relative to the present $r$. At the beginning they are empty. If the kernel changes $r$ to $r'$, it multiplies both by $e^{r-r'}$, and the claim holds for $r'$. If it does not change $r$, nothing happens to the old terms. Then it adds the terms of the new block relative to the present reference. So the claim holds after the block, whatever rule decides about the change. At the end the quotient is the exact output, up to rounding.

The rule matters only for the range. If $r$ is changed as soon as the maximum exceeds it by more than $\tau$, no term is larger than $e^\tau$, or $2^\tau$ in base 2. With $\tau=8$ and a million keys the sum stays below $2.6\cdot10^8$, and FP32 reaches $3.4\cdot10^{38}$.

**Q11 (depth). "How does fused cross-entropy save memory, and what does gradient filtering give up?"** The scores of all tokens for all words are needed only to get one log-sum-exp per token, and later the gradients of the hidden states and the output matrix. Go over the vocabulary in chunks. The first sweep finds the log-sum-exp. The second calculates each chunk of scores again, turns it into probabilities, subtracts 1 at the right word, and multiplies with the hidden states and the weights. Only one chunk exists at a time. The price is a second calculation of the scores.

Filtering skips tiles in which all gradients are tiny. This is an approximation. The error is the *sum* of what was dropped, not its largest entry. With equal probabilities over 8,192 words, each is below the threshold $2^{-12}$, and in our example dropping them removed 94 percent of a gradient. With a trained model most of the probability lies on few words, and the error is small. So test it at the beginning of the training too.

**Q12 (depth). "A FlexAttention kernel with a document mask is much slower than its fraction of allowed pairs suggests. Why?"** It can skip only complete tiles. A tile with a single allowed pair is calculated in full, and the mask is applied to every entry. With many short documents nearly every tile near the diagonal contains a boundary. In our example 11 percent of the pairs were allowed, but 28 percent of the tiles were calculated, all of them partial.

Remedies: smaller blocks, which use the tensor cores less well; arranging the documents so that boundaries fall on the edges of blocks; or a kernel for variable lengths that gives each program the rows and keys of one document only.

**Q13 (implementation). "Write a CUDA kernel for softmax over the rows of a matrix. What would you say about memory and divergence?"** *(Listed by techinterview.org for Together AI, 2026, in our wording.)* One warp per row, lane $j$ takes the columns $j$, $j+32$ and so on. So the 32 lanes read 32 neighbours, and the loads are coalesced. Each lane keeps a maximum and a sum, updated with the online formula. Five rounds of shuffles merge the lanes. A second loop writes $e^{x-m}/\ell$. For rows that fit into shared memory, load once, wait at a barrier, and calculate maximum and sum from there.

*Divergence:* the number of columns need not be a multiple of 32. The lanes then leave the loop at different rounds, but by at most one, which costs little. A warp without a row must return as a whole, because the shuffles name all 32 lanes. *Numerics:* subtract the maximum before the exponential. *Edges:* lanes that saw nothing hold minus infinity and need their own case. The kernel in the section on softmax does all this.

**Q14 (depth). "Explain what each version of FlashAttention changed."** *(Listed by techinterview.org for Fireworks AI, 2026, in our wording.)* The first removed the tables from global memory with tiles and online softmax. The memory was no longer the limit, but the kernel reached only 25 to 40 percent of the peak.

The second changed the division of labour: queries instead of keys are split among the warps, so nothing has to be exchanged; query blocks are also distributed over blocks; one division at the end. The author reports 50 to 73 percent on A100.

The third uses Hopper's background copies and products. Softmax and matrix products overlap, and FP8 is supported with block scales and a random rotation. It reaches up to 75 percent of the H100.

The fourth answers a shift of the bottleneck. On the B200 the tensor cores doubled, but not the exponentials and not the shared memory. So it calculates some exponentials with a polynomial, corrects the reference only at large jumps, keeps results in tensor memory, and lets pairs of blocks share operands. It reports up to 71 percent of the B200.

The thread through all four: each version removes the limit that the one before made visible.

**Q15 (math). "What is the arithmetic intensity of one decode step of attention, and how do shared key heads change it?"** One query meets $n$ keys. Per key there are $2d$ operations for the score and $2d$ for the value, and $2d$ numbers are read, in FP16 $4d$ bytes. The intensity is $4d/4d=1$ operation per byte. The ridge of an H100 is at 295. So the time is the size of the cache divided by the bandwidth.

If $g$ query heads share a head of keys and values and are handled together, there are $g$ times as many operations for the same bytes, thus $g$. For $g=8$ this is still far below the ridge. In the same step a cache in 4 bits quarters the bytes. But then unpacking and the softmax can become the limit, as the authors of ScaleShift report for a B200.

**Q16 (debugging). "Your causal attention kernel agrees with the reference for length 1,024 and fails for 1,000. Where do you look?"** 1,024 is a multiple of the tile, 1,000 is not. So the last tile is suspicious. First the load: are places behind the end masked, and with which filling? The keys behind the end must not merely be 0. A key of zeros gives the score 0 and not minus infinity, and so gets a positive weight! Their *scores* must be set to minus infinity. Then the store: does the mask prevent writing behind the end? With several heads one behind another this would destroy the first rows of the next head. Finally the grid: is the number of blocks rounded up?

With a causal mask there is an irony. Keys behind the end are also later than each valid query, so the causal mask hides the mistake. The rows without a mask show it. So test both.

**Q17 (math). "How much on-chip memory does attention need for a tile, and what happens if the tile grows?"** For $B_r=B_c=64$ and $d=64$: the running outputs are $64\cdot64$ numbers in FP32, 16 KB. The scores have the same size. Queries, keys and values in FP16 need 8 KB each. Together this is 56 KB. If the compiler keeps outputs and scores in registers and has 128 threads, these are 64 registers per thread for them alone, of at most 255.

Double $B_r$, and outputs and scores double. With 128 threads that makes 128 registers. Double again, and the kernel does not fit. The compiler then writes registers to memory. In our measurement a kernel with $B_r=256$ and 4 warps became more than 30 times slower. Remedies are more warps for the tile, or a smaller tile. And every additional pipeline stage needs room for another key and value tile in shared memory.

**Q18 (design). "You must merge attention over a shared prefix with attention over a private suffix. How?"** Many requests have the same beginning, for example a system prompt. The keys of the prefix lie in one cache, those of the private parts in others. Compute the attention of the queries over the prefix, together for all requests, so that each key is read once and used for many queries. Then compute for each request the attention over its suffix. Merge the two with Q1. The kernels must return the log-sum-exp in addition to the output.

*Check:* masks do not matter, because all prefix keys come before all queries. The merging costs $d$ operations per query. The gain is that the traffic for the prefix does not grow with the number of requests, as long as the tiles hold many queries. FlashInfer offers such a composition of formats.

**Q19 (depth). "You fuse dropout into an attention kernel. Loss is fine, gradients are wrong. Why?"** Perhaps the forward and backward passes use different masks. The mask must be a function of the logical position, for example of seed, batch, head, row and column. If one pass numbers the entries within its tile, and the other has other tiles or another assignment of threads, the masks differ. The loss looks normal, because each mask alone is a valid dropout.

*Test:* set the values to the unit matrix, so that the output shows the weights, and compare the pattern of zeros in both passes. Or compare the gradient with finite differences while the seed is fixed. Another candidate is the factor $1/(1-p)$, which must appear in both passes.

**Q20 (open). "A new chip has twice the matrix throughput and the same everything else. What do you change in your attention kernel?"** First calculate, then change. Write down for one tile the time on each unit: matrix products, exponentials, shared memory, global memory. Doubling the products halves the first number only.

Then the unit with the longest time decides. If it is the exponential, take the remedies of FlashAttention-4. If it is the shared memory, use larger tiles, because the operations grow with the area and the traffic with the edges, or share operands between blocks. If it is the global memory, take larger query blocks. Then ask whether the units really overlap, or whether they still wait for each other.

Measure afterwards, since the model leaves out L2, registers and energy. And keep the kernel adjustable. The next chip will have another ratio. NVIDIA doubled the exponentials on the B300.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: merging two partial softmax-attention blocks equals full attention.
d, n = 16, 300; q = rng.standard_normal(d); K = rng.standard_normal((n, d)); V = rng.standard_normal((n, 8))
s = K @ q / np.sqrt(d); full = (np.exp(s - s.max()) / np.exp(s - s.max()).sum()) @ V
def partial(idx):
    m = s[idx].max(); e = np.exp(s[idx] - m); return m, e.sum(), e @ V[idx]
(m1, l1, o1), (m2, l2, o2) = partial(np.arange(0, 137)), partial(np.arange(137, n))
m = max(m1, m2); l = np.exp(m1 - m) * l1 + np.exp(m2 - m) * l2; merged = (np.exp(m1 - m) * o1 + np.exp(m2 - m) * o2) / l
print("Q1 merged vs full attention:", np.abs(merged - full).max())

# Q2: d^2 / M ratio for d = 128 and an on-chip budget of 5e4 values.
print("Q2 d^2/M:", round(128 ** 2 / 5e4, 3))

# Q3: global loads, naive vs tiled matmul.
for nn, T in ((1024, 32), (4096, 64)):
    naive = 2 * nn ** 3; tiled = 2 * nn ** 3 // T
    print(f"Q3 n={nn}, T={T}: naive loads {naive:.2e}, tiled {tiled:.2e}, reduction {naive // tiled}x")

# Q3: a tiled matmul in NumPy gives the same result.
A = rng.standard_normal((96, 64)); B = rng.standard_normal((64, 80)); T = 32; C = np.zeros((96, 80))
for i in range(0, 96, T):
    for j in range(0, 80, T):
        for k in range(0, 64, T): C[i:i + T, j:j + T] += A[i:i + T, k:k + T] @ B[k:k + T, j:j + T]
print("Q3 tiled vs direct:", np.abs(C - A @ B).max())
```

The program checks Q1 (a difference of about $10^{-16}$), the ratio $d^2/M$ of Q2, and the count of Q3 together with a tiled product.

## Exercises

The first exercises need only pencil and paper. From 39.21 on they become harder.

**Exercise 39.1.** Merge the online-softmax states $(m,\ell)=(3,2)$ and $(5,1)$.

*Solution.* The maximum is 5. The first sum is multiplied by $e^{3-5}$. So $\ell=2e^{-2}+1\approx1.271$.

**Exercise 39.2.** With $N=16{,}384$, $d=128$, and 100 KB of shared memory per SM, estimate FlashAttention's traffic reduction relative to naive attention.

*Solution.* Take entries of 4 bytes, so $M\approx25{,}000$ and $d^2/M\approx0.66$. The two tables cost $4N^2$ transfers. The query-outer kernel moves about $4N^2d^2/M=2.6N^2$. This is a reduction by about 1.5. With entries of 2 bytes $M$ doubles, and it is about 3. The older edition gave sixfold. It took the order of magnitude $N^2d^2/M$ as if its constant were 1. In addition the memory for the tables, two times 1 GiB per head in FP32, is not needed. For large heads this is the more important gain.

**Exercise 39.3.** Why must the LayerNorm backward compute $\partial L/\partial\gamma$ with a different parallelization from $\partial L/\partial x$?

*Solution.* The gradient for $x$ needs sums over one row, so the owner of a row can finish it. The gradient for $\gamma_j$ is a sum over all rows for one column. No owner of a row has it. Each block adds the columns of its own rows, and a second step adds these partial sums.

**Exercise 39.4.** A W4A16 kernel is 3× faster than fp16 at batch 1 but slower at batch 256. Explain.

*Solution.* At batch 1 the time is given by reading the weights, and 4 bits are almost four times fewer bytes. At batch 256 each weight is used 256 times, and the arithmetic is the limit. The bytes no longer matter, and unpacking is additional work.

**Exercise 39.5.** In the Triton flash-attention kernel, why is the causal loop bound `min((pid_m + 1) * BM, S)` and why is an elementwise mask still needed?

*Solution.* The last query of the block has the number $(\mathrm{pid}+1)\cdot BM-1$, and it sees no later key. So tiles behind it are skipped. The tile on the diagonal contains allowed and forbidden pairs, and the last tile may contain keys behind the end. The mask for each entry handles both.

**Exercise 39.6.** For $N=32{,}768$, $d=128$ and an on-chip budget of $M=1.17\times10^5$ elements, compute FlashAttention's HBM traffic from $2Nd+4N^2d^2/M$, and compare it with the $4N^2$ transfers of the score and probability matrices in standard attention.

*Solution.* $2Nd=8.4\cdot10^6$. $N^2=1.074\cdot10^9$, so $4N^2d^2/M=4\cdot1.074\cdot10^9\cdot16{,}384/117{,}000\approx6.0\cdot10^8$. Together about $6.1\cdot10^8$. The tables need $4.3\cdot10^9$, seven times as much.

**Exercise 39.7.** Show that every row of $dS$ in the attention backward pass sums to zero, and explain how to use this in a test.

*Solution.* $\sum_jP_{ij}(dP_{ij}-D_i)=D_i-D_i\sum_jP_{ij}=0$, since $D_i=\sum_jP_{ij}dP_{ij}$ and the weights add up to one. A kernel that loses a tile or uses a wrong log-sum-exp violates this. The test needs no reference. It does not check $dK$ and $dV$.

**Exercise 39.8.** With the exponential threshold $\tau=8$ in base 2, bound the largest value of the running denominator $\ell$ after $N=10^6$ keys, and show that FP32 cannot overflow.

*Solution.* Each term is at most $2^8=256$, so $\ell\le2.56\cdot10^8$. FP32 reaches $3.4\cdot10^{38}$. The sum of the weighted values is at most this bound times the largest value in $V$.

**Exercise 39.9.** A mixture-of-experts layer has 256 experts, each receiving on average 64 tokens, and the grouped GEMM uses row tiles of 128. Estimate the padding waste and suggest a remedy.

*Solution.* Almost every expert fills one tile about by half, so about half of the calculated rows are empty. Use tiles of 32 or 64 rows for small groups, although the tensor cores work less efficiently with them, or collect more tokens per step.

**Exercise 39.10.** Write the CuTe-style layout of a column-major $8\times64$ tile and the offset of coordinate $(3,5)$, and check that the swizzle $`x\mapsto x\oplus(((x\gg6)\mathbin{\&}7)\ll3)`$ is its own inverse.

*Solution.* The layout is ((8, 64), (1, 8)), and (3, 5) goes to $3+5\cdot8=43$. The swizzle changes only the bits 3 to 5, by exclusive-or with the bits 6 to 8, which remain unchanged. Applying it twice combines the same value twice, and this restores $x$. A function with an inverse sends different places to different places.

**Exercise 39.11.** Calculate the output of query 1 in the example at the beginning, once from the whole row and once with two tiles.

*Solution.* The scores are 1, 0, 1, 0, the weights 2, 1, 2, 1 with the sum 6. The first output is $(2+2+6+4)/6=14/6$. First tile: $m=1$, $l=1.5$, $o=1+0.5\cdot2=2$. Second tile: the maximum stays 1, so no correction. $l=1.5+1.5=3$, and $o=2+3+0.5\cdot4=7$. $7/3=14/6$.

**Exercise 39.12.** A chain of three elementwise kernels, each with one input and one output of $n$ FP16 numbers, is fused. Which factor can one expect?

*Solution.* Separately $3\cdot2\cdot2n=12n$ bytes, fused $4n$. A factor of 3, if all are limited by memory.

**Exercise 39.13.** A causal mask with $T$ tiles per side: which share of the tiles is calculated for $T=2$, 8 and 128?

*Solution.* $T(T+1)/2$ of $T^2$ is $(T+1)/(2T)$: 0.75, 0.5625 and 0.504.

**Exercise 39.14.** A sliding window allows the last 1,024 keys. The sequence has 16,384 positions, the tiles 128. How many tiles does a query block need at most?

*Solution.* The first query of the block at position $p$ sees back to $p-1023$, the last forward to $p+127$. These are 1,151 keys. They begin 1,023 before a tile boundary, so they touch 8 tiles before the block and the block itself: 9 of 128.

**Exercise 39.15.** Attention output by group: the first half of the keys gives the output 2 with log-sum-exp $\ln3$, the second the output 6 with log-sum-exp 0. Merge.

*Solution.* The weights are $e^{\ln3}=3$ and $e^0=1$. $(3\cdot2+1\cdot6)/4=3$. The common log-sum-exp is $\ln4$.

**Exercise 39.16.** A tile load in Triton gets `other=0` in a kernel that calculates the *minimum* of each row of positive numbers. What goes wrong?

*Solution.* The filled places are 0 and become the minimum. The right filling is plus infinity, the value that does not change a minimum.

**Exercise 39.17.** $q=(10,12)$ with zero point 11 and $r=(3,-2)$ with zero point 0, both scales 1. Calculate the product directly and with corrections.

*Solution.* Directly: $(-1)\cdot3+1\cdot(-2)=-5$. With corrections: $30-24=6$; minus $z_w\sum q=0$; minus $11\cdot(3-2)=11$; plus 0. This is −5.

**Exercise 39.18.** How many bits per weight does a 4-bit format need with one FP16 scale for 32 weights, and with one for 128?

*Solution.* $4+16/32=4.5$ and $4+16/128=4.125$.

**Exercise 39.19.** Calculate $2^{-4.5}$ with the splitting method and the cubic of the text.

*Solution.* $n=-5$, $f=0.5$. $1+0.5\cdot(0.6951+0.5\cdot(0.2276+0.5\cdot0.0771))\approx1.4141$. Divided by 32 this is 0.04419. The exact value is $\sqrt2/32\approx0.04419$.

**Exercise 39.20.** A model has 400 weight tensors. An optimizer starts 5 kernels per tensor, each start costs 5 µs. The arithmetic takes 6 ms. What does a fused kernel for all tensors bring at best?

*Solution.* The starts take $400\cdot5\cdot5$ µs = 10 ms. If they do not overlap with the work, the step takes 16 ms and falls to about 6 ms, a factor of 2.7. If the GPU works while the CPU starts further kernels, the longer of the two decides, 10 ms, and the factor is 1.7.

**Exercise 39.21.** Show that the merging of three states does not depend on the order of the merging.

*Solution.* The state of a group is the pair of its maximum and $\sum_{j}e^{x_j-m}$ over its members. We have shown that merging two right states gives the right state of the union. So $(A,B)$ and then $C$ gives the state of all members, and $A$ and then $(B,C)$ as well. The state is a function of the set, so both are equal. In a computer the roundings differ.

**Exercise 39.22.** Derive the traffic of a query-outer kernel with *grouped* queries: $g$ query heads share one head of keys and values. Compare it, per query head, with the ungrouped one, if the fast memory is the same.

*Solution.* One program takes rows of all $g$ heads. If it keeps $B_r$ rows in total, these are $B_r/g$ positions. There are $gN/B_r$ programs per key head, each streaming $2Nd$. For $g$ heads this is $2gN^2d/B_r$, per query head $2N^2d/B_r$, the same as before. So for long sequences with full query blocks nothing is gained in the streaming part. In decoding, with one position, $B_r$ cannot be filled by one head. There the grouping fills the block and divides the traffic by $g$.

**Exercise 39.23.** In the backward pass the key blocks are outside. With $N/B_c$ key blocks, how many bytes of atomic additions to $dQ$ does the FlashAttention-2 order cause per head, without mask, in FP32? Compare with reading the inputs for $N=8{,}192$, $d=64$, $B_c=64$.

*Solution.* Each key block adds to all $Nd$ entries: $N^2d/B_c$ additions of 4 bytes. This is $8192^2\cdot4=268$ MB. Each key block also reads $Q$, $O$ and $dO$ in FP16, $3\cdot2$ bytes for each entry: 403 MB. Atomic additions read and write, so they cause more traffic than their size.

**Exercise 39.24.** A kernel rescales only when *any* row of a warp needs it (as in FlashAttention-4). Each of 32 rows needs a correction in a given block with probability 0.02, independently. How often does the warp rescale? What does this say about the choice of the threshold?

*Solution.* $1-0.98^{32}\approx0.48$. A rare event per row is frequent per warp. So the threshold must make corrections very rare, not only rare.

**Exercise 39.25.** Prove that a mask in which every row allows at least one key in the first tile never needs the stand-in for empty rows. Which common masks have this property?

*Solution.* After the first tile $m$ is finite for each row, and the maximum of a finite number and anything is not $-\infty$. So the stand-in can be needed only before the first allowed key. The causal mask allows key 0 for every row. Sliding windows and document masks do not have this property if one begins with key 0. They do if the loop of each program begins at the first allowed tile and all rows of the block have an allowed key there.

**Exercise 39.26.** Your exponentials take 1.0 ms on the special unit and the matrix products 0.8 ms, perfectly overlapped. A polynomial on the FP32 units costs 1.5 times as much time per exponential as the special unit. The FP32 units are otherwise free. Which share $f$ should be calculated in software, and what is the new time?

*Solution.* The special unit needs $1-f$ and the FP32 units $1.5f$. Both are equal for $f=0.4$ with 0.6 ms. Now the products with 0.8 ms are the limit. So any $f$ between 0.2 (then the special unit needs 0.8) and 0.53 (then the FP32 units need 0.8) gives 0.8 ms. Take the smallest, 0.2, because software costs registers.

**Exercise 39.27.** Explain with the measured table why split-K with 128 pieces is slower than with 1 for 256 heads of 4,096 keys. Estimate the additional traffic for $d=64$.

*Solution.* With 256 heads there are 256 programs for 82 multiprocessors. All work already. Splitting gives 32,768 programs with 32 keys each. In our kernel a piece is rounded up to 64 keys, so half of the pieces are empty. Each writes a state of 66 numbers in FP32, which is read again: $32{,}768\cdot66\cdot4\cdot2=17$ MB in addition to 268 MB. This is 6 percent. The rest of the 9 percent comes from starting programs and the second kernel; we did not separate these.

**Exercise 39.28.** Fused cross-entropy: $T=8{,}192$ tokens, $V=128{,}000$ words, $D=4{,}096$. How much memory do the scores need in FP32 without chunks and with chunks of 4,000 words? How many operations does the second calculation of the scores cost?

*Solution.* $8{,}192\cdot128{,}000\cdot4$ bytes = 4.2 GB, and 131 MB per chunk. The second product costs $2TDV=8.6\cdot10^{12}$ operations. On a device with 500 TFLOP/s this is 17 ms.

**Exercise 39.29.** Integer accumulation for reproducible sums: each contribution has magnitude at most 1 and is rounded to a multiple of $2^{-20}$. Up to 1,000 contributions are added in INT32. Is there an overflow? How large is the error of the sum at most? Why is the result independent of the order?

*Solution.* A contribution becomes an integer up to $2^{20}\approx1.05\cdot10^6$. A thousand add up to at most $1.05\cdot10^9$, below $2.1\cdot10^9$. Each rounding costs at most $2^{-21}$, the sum at most $1000\cdot2^{-21}\approx4.8\cdot10^{-4}$, and typically much less. Integer addition without overflow is exact and therefore independent of the order. The bound on the contributions must be known beforehand.

**Exercise 39.30.** *Implementation.* Change the program with the four queries so that keys and values are outside, as in the first FlashAttention. Count the transfers for tiles of 2 and compare with 48.

*Solution.* For each key block read keys and values: $2\cdot8=16$ in total. For each of the 2 key blocks and each of the 2 query blocks read the queries (4). Except for the first key block, also read the running output, $m$ and $l$ (8). Write output, $m$ and $l$ (8). Queries: 16. States: read 16, written 32. Together $16+16+16+32=80$. In this small example the states cost more than anything else. If $m$ and $l$ are not counted, it is $16+16+8+16=56$. The query-outer order is better here, because no unfinished output travels.

**Exercise 39.31.** *Design.* A colleague fuses "matrix product, then softmax over the columns of the result" into one kernel whose programs own tiles of $128\times128$ outputs. The result has 8,192 columns. What is the difficulty, and which two designs solve it?

*Solution.* The softmax of a row needs all 8,192 columns, and a program has only 128. Design 1: a program owns 128 *complete* rows and goes over the columns in tiles with the online formula. If the individual weights are needed as output, it must go over them twice, because the final sum is known only at the end. This doubles the matrix product. Design 2: two kernels. The first writes the scores and, per tile and row, the state $(m,\ell)$. The second merges the states and writes the weights. It costs a round trip of the scores. Which one is better depends on the inner size of the product: a small inner size makes the second calculation cheap, as in attention.

## Fundamentals and follow-up

### Memory traffic and fusion

**Fundamentals.** A kernel reads two arrays of $n$ 32-bit floats and writes their elementwise sum. Assume one read of each input and one write of each result. How many bytes are transferred?

**Follow-up.** First compute $z=x+y$ and then apply a pointwise function to $z$ to create $w$. Count bytes for separate kernels and a fused kernel if each temporary goes to and from device memory.

### Worked solutions

**Fundamentals.** A float with 32 bits has four bytes. Two reads and one write per element are $12n$ bytes.

**Follow-up.** The addition moves $12n$ bytes. The second kernel reads $z$ and writes $w$, $8n$ more, so $20n$ together. The fused kernel reads $x$ and $y$ and writes $w$, $12n$. Thus $8n$ bytes for the intermediate array are saved, and a factor of at most $20/12\approx1.67$ in time if memory is the limit. The measured gain also depends on caches and on the time for starting kernels.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Revised in December 2026.* The pages and papers below were opened on 26 December 2026. "Abstract" means that only the abstract was read and compared with the statements of this chapter. None of the published measurements was repeated. The works of 2026 are preprints without review, unless their page says otherwise.

**Attention, full text consulted for the passages used.** Dao, Fu, Ermon, Rudra and Ré, ["FlashAttention"](https://arxiv.org/abs/2205.14135) (2022), Algorithm 1, Theorem 2 and Proposition 3; Dao, ["FlashAttention-2"](https://arxiv.org/abs/2307.08691) (2023); Shah et al., ["FlashAttention-3"](https://arxiv.org/abs/2407.08608) (2024), including the table of numerical errors; Zadouri et al., ["FlashAttention-4"](https://arxiv.org/abs/2603.05451) (2026). The proof of the lower bound was not checked beyond the idea given here.

**Attention, abstract.** Rabe and Staats, ["Self-attention does not need O(n²) memory"](https://arxiv.org/abs/2112.05682) (2021); Dong et al., ["Flex Attention"](https://arxiv.org/abs/2412.05496) (2024); Ye et al., ["FlashInfer"](https://arxiv.org/abs/2501.01005) (2025); You et al., ["Flashlight"](https://arxiv.org/abs/2511.02043) (2025); Ringlein et al., ["The anatomy of a Triton attention kernel"](https://arxiv.org/abs/2511.11581) (2025); Achanta, ["FoldAttention"](https://arxiv.org/abs/2609.33410) (2026); Tsai et al., ["CLiS"](https://arxiv.org/abs/2611.00444) (2026); An, Son and Kim, ["ScaleShift"](https://arxiv.org/abs/2612.20134) (2026); Shi et al., ["MassAlloc attention"](https://arxiv.org/abs/2609.32712) (2026); Klockiewicz, ["FlashAttention backward pass on a NoC-connected core grid"](https://arxiv.org/abs/2612.30497) (2026).

**Other kernels, abstract.** Hsu et al., ["Liger Kernel"](https://arxiv.org/abs/2410.10989) (2024); Wijmans et al., ["Cut your losses in large-vocabulary language models"](https://arxiv.org/abs/2411.09009) (2024); Gale et al., ["MegaBlocks"](https://arxiv.org/abs/2211.15841) (2022); Frantar et al., ["MARLIN"](https://arxiv.org/abs/2408.11743) (2024); Jacob et al., ["Quantization and training of neural networks for efficient integer-arithmetic-only inference"](https://arxiv.org/abs/1712.05877) (2018). For the FP8 recipe with scales for 128 activations, the relevant section of the [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) (2024) was looked up.

**Languages, tests and automation, abstract.** Spector et al., ["ThunderKittens"](https://arxiv.org/abs/2410.20399) (2024); Wang et al., ["TileLang"](https://arxiv.org/abs/2504.17577) (2025); Yadav, Zhao and Kumar, ["Evaluating CUDA Tile for AI workloads on Hopper and Blackwell GPUs"](https://arxiv.org/abs/2604.23466) (2026); Yang et al., ["Taming bitwise behavior in GPU kernels with tensor core"](https://arxiv.org/abs/2609.11356) (2026); Gao et al., ["An empirical study of issues in GPU kernel libraries for LLM systems"](https://arxiv.org/abs/2611.09280) (2026); Li et al., ["VeriTile"](https://arxiv.org/abs/2612.23724) (2026); Wang et al., ["KernelFuser"](https://arxiv.org/abs/2612.21258) (2026).

**Documentation.** Triton: [language reference](https://triton-lang.org/main/python-api/triton.language.html), [autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html), the tutorials for [softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), [matrix products](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) and [fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html), on which the older listings are modelled, and the [release notes](https://github.com/triton-lang/triton/releases). PyTorch 2.16: [scaled_dot_product_attention](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html), which lists the implementations it chooses from and warns that results may differ between them, [FlexAttention](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html), [torch.compile](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) and [AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html). [CUTLASS](https://github.com/NVIDIA/cutlass) 4.9.0 with the documentation of CuTe and its [swizzle](https://github.com/NVIDIA/cutlass/blob/main/include/cute/swizzle.hpp). [FlashAttention code](https://github.com/Dao-AILab/flash-attention), looked up for dropout.

**Cited from the older edition or from general knowledge and not opened again.** Milakov and Gimelshein, "Online normalizer calculation for softmax" (2018); Tillet, Kung and Cox, "Triton" (MAPL 2019); Ansel et al., "PyTorch 2" (ASPLOS 2024); Cody and Waite, *Software Manual for the Elementary Functions* (1980); the articles on FlashDecoding.

**Programs.** The CUDA kernels of the older run are in [cuda/kernels.cu](../cuda/kernels.cu). The December run used [cuda/kernels39.py](../cuda/kernels39.py), [cuda/measure_ch39.py](../cuda/measure_ch39.py) and [cuda/exp_ch39.cu](../cuda/exp_ch39.cu) on one RTX 3090 with driver 580.178.04. The clocks were not fixed, and a desktop ran on the same card. Kernels for Hopper and Blackwell are described from the papers and were not tried. The kernels were not run with Triton 3.9.

**Reported questions.** The questions marked with techinterview.org come from its pages on [Together AI](https://www.techinterview.org/companies/together-ai/) and [Fireworks AI](https://www.techinterview.org/companies/fireworks-ai/). The site also names "implement a small attention kernel" and reading or writing Triton code as typical for [inference engineers](https://www.techinterview.org/post/3233475331/ai-inference-infrastructure-interview-prep-2026-vllm-triton/). These are preparation guides. None of the questions was verified as a question of a real interview. On PracHub we found no question on this topic that could be opened.
