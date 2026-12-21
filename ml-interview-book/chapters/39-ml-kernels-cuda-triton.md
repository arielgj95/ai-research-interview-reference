# Writing ML kernels in CUDA and Triton

Take a row of attention scores. A straightforward program writes the scores to device memory, reads them to compute softmax, and writes the probabilities for another kernel to read. With a long sequence, the intermediate matrices are large. We can compute the same output in tiles by keeping just a few statistics per row and combining them as new scores arrive. The same question comes up in other kernels: which intermediate values must survive, and which can be kept close to the computation or recomputed later?

## Why ML needs custom kernels

Libraries already provide fast matrix multiplications and convolutions. Most of the remaining runtime in a Transformer step goes to memory-bound operations: normalization, activations, residual additions, softmax, dropout, rotary embeddings, and optimizer updates. Each, run as a separate kernel, reads its inputs from global memory and writes its outputs back, and the arithmetic is trivial compared with the bytes moved (Chapter 38's roofline). Fusing a chain of such operations into one kernel keeps intermediates in registers or shared memory and removes the round trips. Attention is the extreme case: a naive implementation writes and rereads an $S\times S$ matrix per head, and FlashAttention's main contribution was not fewer FLOPs but far fewer bytes.

**The fusion budget.** Suppose an unfused pair of operations writes an intermediate of $n$ FP32 elements and the next kernel immediately reads it. Fusing them removes about $8n$ bytes of traffic and one launch. Fusion is not free: it lengthens register live ranges (risking spills and lower occupancy), may require holding a larger tile, can reduce parallelism, and prevents reuse of an intermediate needed elsewhere (for example, by the backward pass, which then must recompute it). The saved bytes matter only if that traffic is a meaningful fraction of the step time. A fused bias-plus-GELU epilogue after a GEMM can operate on accumulators before they are stored, a clear win; fusing a global reduction after a GEMM is harder, because output ownership and synchronization scopes differ.

## Softmax

### Stable softmax and its passes

For a nonempty row $x\in\mathbb{R}^n$ of finite scores, stable softmax computes $m=\max_jx_j$, $\ell=\sum_je^{x_j-m}$, and $y_j=e^{x_j-m}/\ell$ (Chapter 2). Done naively, this reads the row three times (max, sum, normalize) and writes it once. If a row fits in registers or shared memory, one global read suffices; one warp per row works well for rows of up to a few thousand elements, one block per row for longer ones.

### Online softmax

The maximum and the sum can be computed in a single pass. Maintain a running maximum $m$ and a running sum $\ell$ of exponentials relative to it. When a new element $x$ arrives,

```math
m'=\max(m,x),\qquad\ell'=\ell\thinspace e^{m-m'}+e^{x-m'}.
```

The first term rescales the old sum to the new reference point, which changes only when the maximum increases. More generally, two partial states $(m_A,\ell_A)$ and $(m_B,\ell_B)$ over disjoint sets of elements combine as

```math
m=\max(m_A,m_B),\qquad\ell=\ell_Ae^{m_A-m}+\ell_Be^{m_B-m}.
```

*Correctness.* Each partial state satisfies the invariant $\ell_A=\sum_{j\in A}e^{x_j-m_A}$. Then $\ell_Ae^{m_A-m}=\sum_{j\in A}e^{x_j-m}$, and similarly for $B$, so the combined $\ell=\sum_{j\in A\cup B}e^{x_j-m}$ with $m$ the overall maximum. The combination is associative and commutative (up to floating-point rounding), so partial states can be computed by different threads, warps, or blocks in any order and merged in a tree, the same pattern as a reduction (Milakov and Gimelshein, 2018). The exponents $m_A-m\le0$, so nothing overflows. The repository’s CUDA kernel `softmax_warp` computes per-lane online states in one read of the row, merges them across the warp with butterfly shuffles, and writes the outputs in a second pass; against a float64 reference on rows of 1,000 logits with standard deviation 5, its maximum error was $2.7\times10^{-7}$. Lanes that saw no elements carry $m=-\infty$, which must be special-cased in the merge to avoid $e^{-\infty+\infty}$.

**Example.** Elements $(2,1,5)$ in order: after 2, $(m,\ell)=(2,1)$; after 1, $(2,1+e^{-1})=(2,1.368)$; after 5, $m'=5$ and $\ell'=1.368e^{-3}+e^0=1.068$. Directly, $e^{-3}+e^{-4}+1=1.068$.

## Attention and FlashAttention

### The IO problem

Standard attention for one head computes $S=QK^\top/\sqrt d\in\mathbb{R}^{N\times N}$, $P=\mathrm{softmax}(S)$, and $O=PV$ with $Q,K,V\in\mathbb{R}^{N\times d}$. Implemented as three kernels, it writes $S$ and $P$ to global memory and reads them back: $\Theta(N^2)$ memory and $\Theta(N^2)$ global traffic per head, in addition to the $\Theta(Nd)$ inputs and outputs. With $N=8192$, one head's $S$ matrix is 128 MiB in fp16; for 32 heads and a batch of 8, 32 GiB. The attention FLOPs, $4N^2d$, are not the bottleneck at moderate $d$; the memory traffic is, and the memory capacity limits sequence length.

### Tiling with online softmax

FlashAttention (Dao et al., 2022) never materializes $S$ or $P$. Split $Q$ into row blocks of $B_r$ queries and $K,V$ into blocks of $B_c$ keys. For each query block, iterate over key blocks, keeping in on-chip memory the query block, the current key and value blocks, and for each query row a running maximum $m_i$, running denominator $\ell_i$, and unnormalized output accumulator $\tilde o_i\in\mathbb{R}^d$. For key block $j$:

```math
S_{ij}=Q_iK_j^\top/\sqrt d,\qquad\tilde m=\mathrm{rowmax}(S_{ij}),\qquad m^{\text{new}}=\max(m,\tilde m),
```

```math
\tilde P=\exp(S_{ij}-m^{\text{new}}),\qquad\ell^{\text{new}}=e^{m-m^{\text{new}}}\ell+\mathrm{rowsum}(\tilde P),\qquad\tilde o^{\text{new}}=e^{m-m^{\text{new}}}\tilde o+\tilde PV_j.
```

After the last key block, $O_i=\tilde o/\ell$, and the log-sum-exp $L_i=m+\log\ell$ is saved for the backward pass. The accumulator update extends the online softmax: the output is a weighted sum of value rows with weights $e^{s-m}/\ell$, and whenever the reference maximum increases, every previously accumulated term must be scaled by the same correction $e^{m-m^{\text{new}}}$ as the denominator. By the invariant argument above, after all blocks $\tilde o=\sum_je^{s_j-m}v_j$ and $\ell=\sum_je^{s_j-m}$ exactly, so $\tilde o/\ell=\sum_jP_jv_j$: the algorithm is exact, not an approximation, up to floating-point rounding. Computing the softmax of each block independently and averaging would be wrong, because each block's normalization uses only its own scores.

### Practice merging two blocks of logits

A row has scores $(1,2)$ in the first block and $(3,4)$ in the second. After the first block the reference maximum is 2 and the denominator is $e^{-1}+1$. The second block raises the maximum to 4, so multiply that earlier sum by $e^{-2}$. The second block contributes $e^{-1}+1$ at the new scale. The full denominator is $e^{-3}+e^{-2}+e^{-1}+1$, exactly what a dense calculation obtains after subtracting 4. With scalar values $(10,20,30,40)$, the numerator at that scale is $10e^{-3}+20e^{-2}+30e^{-1}+40$. Divide by the denominator only after the last block. If a third block were entirely masked, its denominator and numerator contributions would both be zero. Leave the existing reference state unchanged.

### What happens when a tile has no allowed keys?

The expressions above assume that the merged state has at least one finite allowed score. A tile with no allowed keys has denominator zero and contributes no value. Skip it. If the running state is empty but the next tile has allowed keys, start from that tile’s maximum, denominator and weighted value. In particular, never subtract $-\infty$ from $-\infty$ to rescale an empty state. If the whole row has no allowed keys, the usual softmax distribution is undefined. The reference here returns a zero value and uses a separate validity flag or a zero denominator to bypass the corresponding backward row.

**Practice.** An attention row sees an empty tile, then one allowed key with score 0 and value 2, then one with score $\log3$ and value 10. The first state is empty. The next tile gives maximum 0, denominator 1 and weighted value 2. At the final tile, the new maximum is $\log3$, so the old denominator and weighted value are divided by three. The new denominator is $1/3+1$ and the new weighted value is $2/3+10$. Their ratio is 8, the same as weighting the two values by $1/4$ and $3/4$.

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

**Exactness check.** The chapter's CUDA kernel `flash_attn_fwd` (one thread per query row, key and value tiles staged through shared memory) matched a float64 reference to $5\times10^{-7}$ for full and causal attention with $N=300$ and $d=64$, a size that is not a multiple of the tile size, exercising the boundary paths.

### IO complexity

Count data movement between off-chip device memory and on-chip memory in units of scalar entries. Let $M$ be the number of such entries that fit on chip, after converting the capacity from bytes. For example, $64\thinspace\mathrm{KiB}$ holds $32{,}768$ two-byte entries if all entries use two bytes. Real kernels can use different precisions for inputs, scores, and accumulators, so use actual byte counts when sizing their tiles.

The published FlashAttention Algorithm 1 puts the key and value blocks in the outer loop. It loads a block of $B_c=\Theta(M/d)$ key and value rows and processes all query blocks against it. Across all outer passes the key and value loads are $\Theta(Nd)$ entries. For each pass, reading all queries and reading and writing their partial outputs and row statistics costs $\Theta(Nd)$ more. There are $\lceil N/B_c\rceil=\Theta(Nd/M)$ passes in the stated range $d\le M\le Nd$. Thus the total traffic is $\Theta(N^2d^2/M)$. The query-outer loop from the preceding section is another valid schedule for the online recurrence, and its traffic has to be counted using its own tile sizes and what it keeps resident. [FlashAttention, Algorithm 1 and Theorem 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf)

Dense attention still does $\Theta(N^2d)$ arithmetic. The method saves memory by keeping the score and probability tiles temporary. The output itself has $Nd$ entries. The saved row statistics require only $O(N)$ extra entries beyond inputs and output, so the total stored per-head forward state is $O(Nd)$ when those matrices are included. Backward recomputes probabilities from the scores and saved statistics instead of reading a stored $N\times N$ matrix. The lower bound in the original paper rules out an asymptotic improvement across all memory sizes in the stated range. It is not a claim that the same bound is tight at every individual memory size.

**Quick exercise.** In the scalar-entry model, take $N=4096$, $d=64$, and $M=32{,}768$. Use $B_c=M/(4d)$. How many outer passes load a key and value block, and how many query entries are read if each pass reads the whole query matrix once?

**Solution.** The block has $32{,}768/(4\cdot64)=128$ rows. There are $4096/128=32$ passes. Each reads $4096\cdot64=262{,}144$ query entries, or $8{,}388{,}608$ entries in total. The partial outputs and statistics add traffic, while the key and value entries are each read only once in this schedule.

### Causal attention, masking, and variable lengths

With a causal mask, key blocks entirely above the diagonal contribute nothing and are skipped, so about half the block pairs are computed for long square attention. Wall-clock speedup depends on tile occupancy, memory traffic, and other costs. Blocks on the diagonal apply the mask elementwise. Padding and packed sequences (Chapter 35) use variable-length interfaces: cumulative sequence offsets tell each program which rows and keys belong to the same sequence, so no attention crosses sequence boundaries and no padding is computed. Sliding-window attention skips blocks outside the window. Arbitrary masks can be supported as additive biases at a cost in memory traffic; structured masks (causal, local, document) should be computed from indices inside the kernel.

### The backward pass by recomputation

With upstream gradient $dO$, the gradients are (Chapter 16)

```math
dV=P^\top dO,\qquad dP=dO\thinspace V^\top,\qquad dS_{ij}=P_{ij}\big(dP_{ij}-D_i\big),\qquad dQ=\frac{dS\thinspace K}{\sqrt d},\qquad dK=\frac{dS^\top Q}{\sqrt d},
```

with $D_i=\sum_jP_{ij}dP_{ij}=\sum_cdO_{ic}O_{ic}$, the dot product of the output row with its gradient. FlashAttention's backward stores only $Q,K,V,O$, the log-sum-exp $L$, and $dO$. It first computes $D=\mathrm{rowsum}(dO\odot O)$, then iterates over blocks again: for each block it recomputes $S_{ij}$ from $Q_i$ and $K_j$ and the probabilities exactly as $P_{ij}=\exp(S_{ij}-L_i)$ (no running maximum is needed, since $L$ is known), then accumulates $dV_j$, $dK_j$, and $dQ_i$. Recomputing $P$ costs extra FLOPs (roughly one more forward's worth of $QK^\top$) but avoids reading an $N\times N$ matrix from memory, and because attention is memory-bound in its naive form, recomputation is faster than storing. This is the same compute-for-memory trade as activation checkpointing (Chapter 2), applied inside one kernel. Since every block contributes to $dQ_i$, either the kernel parallelizes over key blocks and accumulates $dQ$ with atomics or a separate pass, or it parallelizes over query blocks and accumulates $dK$, $dV$ that way; FlashAttention-2 chooses the partitioning to avoid atomics in the inner loop.

**Dropout.** Attention dropout must apply identical masks in forward and backward. FlashAttention regenerates the mask from a counter-based random number generator (Philox) seeded per call and indexed by the logical position $(b,h,i,j)$, so the mask is reproducible regardless of tiling, without storing it.

**Testing.** Compare outputs and all gradients with an unfused float32 or float64 reference on small sizes, including lengths not divisible by block sizes, causal and non-causal, head dimensions supported, GQA head mappings, padding and packing, and dropout with a fixed seed; check that the score-gradient rows sum to zero (softmax's invariance to adding a constant per row), and run finite-difference directional derivative checks in float64. Bitwise comparison with another implementation is too strict (reduction orders differ) and too weak (a shared systematic mistake passes).

### FlashAttention-2 and -3

FlashAttention-2 (Dao, 2023) reduced non-matrix-multiply FLOPs (deferring the division by $\ell$ to the end), parallelized over the sequence dimension as well as batch and heads (important for long sequences with small batches), and partitioned work among warps so that they share $K$ and $V$ blocks and need not communicate through shared memory, reaching 50% to 73% of peak on A100. FlashAttention-3 (Shah et al., 2024) targets Hopper: warp specialization (producer warps issue asynchronous TMA loads while consumer warps compute), pipelining of the softmax of one block with the matrix multiplications of the next, asynchronous `wgmma` tensor-core instructions, and FP8 support with block quantization and incoherent processing (multiplying $Q$ and $K$ by a random orthogonal matrix to spread outliers), reaching about 75% of H100 peak in BF16.

### Decode-time attention

During decoding, each step has one query per sequence attending to the whole KV cache: a matrix-vector product per head, memory-bound, with intensity about one FLOP per byte of cache. The prefill-style parallelization over query blocks gives too little parallelism (one query), so FlashDecoding splits the key sequence across thread blocks, computes partial online-softmax states for each split in parallel, and merges them with the associative combination above (split-K for attention). With grouped-query attention, the query heads sharing a KV head are processed together so that each cache entry is loaded once for the whole group, multiplying effective intensity by the group size. Paged attention (Chapter 44) reads the KV cache from non-contiguous blocks through a block table. FlashAttention does not reduce the KV cache's size; it reduces the memory of intermediate scores. Cache size is governed by GQA, MLA, and quantization (Chapter 18).

### Distributed attention

For sequences too long for one device, ring attention (Chapter 42) splits the sequence across devices and passes key-value blocks around a ring, each device combining incoming blocks into its queries' online-softmax states exactly as FlashAttention combines blocks within a device; overlapping communication of the next block with computation of the current one hides the transfer.

## Attention kernels in depth

The sections above give the algorithm and its exactness. An expert interview continues with the cost: how many bytes the kernel moves and why that number is right, how the backward pass is tiled and what its accumulations cost, why the exponential became the limiting unit on recent hardware and what FlashAttention-3 and -4 do about it, and how low precision interacts with attention's outliers. This part derives each, and the laboratory at its end checks them with NumPy and PyTorch on the CPU.

### FlashAttention's I/O complexity, derived

For the query-outer schedule, count transfers between HBM and on-chip memory with $M$ scalar slots available for one head. A query block has $B_r$ rows. Hold that block and its output accumulator on chip while processing $K,V$ in blocks of $B_c$ rows. This schedule loads each query once and writes each final output once, $2Nd$ scalar transfers. It also reads all of $K,V$ for each of the $\lceil N/B_r\rceil$ query blocks. Ignoring the small row-statistics term, the transfer count is

```math
Q_{\mathrm{query\ outer}}=2Nd+2Nd\left\lceil\frac{N}{B_r}\right\rceil.
```

In a uniform-slot model, the query tile and output accumulator take $2B_rd$ slots, the key and value tiles $2B_cd$, and the scores $B_rB_c$. This counts one score-sized tile. Allocate another $B_rB_c$ slots if probabilities retain a separate live tile instead of overwriting the scores. The maximum and sum add $O(B_r)$ more. To see the scaling, choose $B_c$ no larger than $d$ or a small constant fraction of $M/d$. Then the score tile is at most $B_rd$ slots, and $B_r$ can scale as $M/d$ if the tiles fit with room for statistics. That gives the same order $\Theta(N^2d^2/M)$ in the idealized transfer model away from rounding and minimum tile size constraints. It does not give the same leading constant as Algorithm 1. In practice the score tile and accumulator can have a different precision from the inputs, and the feasible tile shapes depend on the kernel and device.

Plain attention that materializes scores and probabilities writes and later reads each $N\times N$ matrix, for $4N^2$ transfers in this accounting in addition to the model inputs and output. Fusion removes those transfers by consuming the probability tile as soon as it is computed. A causal mask also skips entire tiles at sufficiently large sequence length. With four equal-size query and key blocks and a causal mask, the allowed block pairs number $1+2+3+4=10$ instead of $16$, so the retained fraction is $10/16=0.625$. A diagonal tile can still contain masked entries. Grouped-query attention can reuse a key and value block across query heads when the schedule processes the group together and has room for their state.

Dao et al. also prove a lower bound (their Proposition 3): no exact attention algorithm has $o(N^2d^2/M)$ HBM accesses for every $M$ in $[d,Nd]$. The proof uses the endpoint $M=\Theta(Nd)$, where the bound is $\Theta(Nd)$ and any algorithm must at least read its inputs. The statement is therefore weaker than it sounds: it shows that the formula cannot be improved uniformly over the whole range, not that $\Theta(N^2d^2/M)$ is optimal at each fixed $M$. The laboratory runs a blocked forward pass with explicit counters for $N=1024$ and $d=64$. With $M=8{,}192$, 32,768 and 131,072 elements it moves 2,228,224, 655,360 and 262,144 elements, exactly $2Nd+2N^2d/B_r$, against 4,194,304 for the four passes over the score matrix, and the outputs match a dense reference to $4\times10^{-16}$.

### The backward pass as a tiled algorithm

With the saved log-sum-exp $L_i$ and $D_i=\sum_c dO_{ic}O_{ic}$, every block pair $(i,j)$ of the backward pass is self-contained:

```math
S_{ij}=\frac{Q_iK_j^\top}{\sqrt d},\quad P_{ij}=\exp(S_{ij}-L_i),\quad dV_j\mathrel{+}=P_{ij}^\top dO_i,\quad dP_{ij}=dO_iV_j^\top,\quad dS_{ij}=P_{ij}\odot(dP_{ij}-D_i),
```

```math
dQ_i\mathrel{+}=\frac{dS_{ij}K_j}{\sqrt d},\qquad dK_j\mathrel{+}=\frac{dS_{ij}^\top Q_i}{\sqrt d}.
```

The pass performs five matrix products of $N^2d$ multiply-adds each (recomputing $S$, then $dV$, $dP$, $dQ$ and $dK$) against two in the forward pass, so its FLOPs are 2.5 times the forward's. Every block pair contributes to one block of $dQ$ and one of $dK$ and $dV$, so whichever loop is outermost, one gradient is accumulated across thread blocks. FlashAttention-2 puts the key–value blocks outside: each thread block keeps $dK_j$ and $dV_j$ on chip and adds its contributions to $dQ_i$ in HBM with atomic FP32 additions, $N/B_c$ partial updates of each query block. The atomics make the summation order, and hence the last bits of $dQ$, depend on scheduling. A deterministic alternative is a separate pass for $dQ$ with the query blocks outside, which recomputes $S$ and $P$ a second time, or an ordered accumulation in which each block waits for its predecessor; FlashAttention-4 offers such a deterministic mode, which matters for reinforcement-learning pipelines that compare runs, and uses the Blackwell 2-CTA mode to halve the number of atomic reductions (Zadouri et al., 2026). A useful invariant for testing is that every row of $dS$ sums to zero, $\sum_jP_{ij}(dP_{ij}-D_i)=D_i-D_i\sum_jP_{ij}=0$, the gradient expression of softmax's invariance to adding a constant to a row. The laboratory's tiled backward, with the key–value loop outside and $dQ$ accumulated across blocks, matches PyTorch's autograd to $1.4\times10^{-15}$ without a mask and $3.6\times10^{-15}$ with a causal mask.

### Why the exponential limits attention, and what FlashAttention-3 and -4 change

Chapter 38 derived the time of the exponentials relative to the matrix products in the forward pass, $R_{\mathrm{mm}}/(4dR_{\exp})$: 0.5 on the H100 and 1.0 on the B200 at $d=128$. FlashAttention-2, which runs the softmax and the GEMMs of one block in sequence, therefore cannot exceed about two thirds of the tensor-core peak on an H100 even with perfect memory overlap, and reached about 35% in practice (Shah et al., 2024). FlashAttention-3 makes the work overlap. Producer warps issue TMA loads into a circular buffer of key–value stages, and consumer warpgroups run the asynchronous `wgmma` products. *Ping-pong* scheduling, enforced by named barriers, makes one consumer warpgroup compute its softmax while the other runs its GEMMs, so the multi-function unit and the tensor cores are busy at the same time. *Intra-warpgroup* pipelining issues the $QK^\top$ product of iteration $j+1$ before the softmax of iteration $j$, at the cost of holding two score blocks in registers. The paper reports up to 740 TFLOP/s in FP16 on the H100 (75% of peak) and close to 1.2 PFLOP/s in FP8.

On the B200 the ratio reaches 1.0, so overlap alone leaves the exponential as long as all the matrix work. FlashAttention-4 attacks the exponential count and the exponential rate directly (Zadouri et al., 2026). *Software exponentials* use the classical Cody–Waite reduction: in base 2, write $x=n+f$ with $n=\lfloor x\rfloor$ and $f\in[0,1)$; then $2^x=2^n\cdot2^f$, where $2^n$ is applied by adding $n$ to the exponent field of the floating-point result with an integer instruction, and $2^f$ is a low-degree polynomial evaluated by Horner's rule on the FMA units, three FMAs for degree 3. Since the FMA pipes run in parallel with the multi-function unit, evaluating a fraction of each row's exponentials in software raises the combined rate; the paper uses software evaluation for 10–25% of the entries, tuned to the tile configuration, because the FMA units also carry the rest of the softmax arithmetic. The accuracy needed is set by the consumer, not by FP32: the probabilities are rounded to BF16 before the $PV$ product, so a polynomial error well below half a BF16 unit in the last place ($2^{-9}\approx2\times10^{-3}$ relative) is invisible. The laboratory fits a degree-3 polynomial to $2^f$ by relative least squares on Chebyshev nodes; its maximum relative error in FP32 is $8.7\times10^{-5}$, much larger than FP32 rounding but 22 times smaller than half a BF16 unit, and after rounding to BF16 the result equals the correctly rounded $2^x$ on 99.0% of a million inputs and is within one BF16 unit on all of them, in line with the paper's report that its degree-3 polynomial matches the hardware instruction to within one BF16 unit on 99% of inputs.

*Conditional rescaling* removes most of the rescaling multiplications of the accumulator. Its correctness rests on a short argument. For any reference value $r$, the attention output is

```math
o=\frac{\sum_je^{s_j-r}v_j}{\sum_je^{s_j-r}},
```

because $e^{-r}$ cancels between numerator and denominator. The online algorithm maintains the invariant that its accumulators are exactly these sums over the keys seen so far, relative to its current reference $r_t$; changing the reference from $r$ to $r'$ only multiplies both accumulators by $e^{r-r'}$. Nothing requires $r_t$ to equal the running maximum. The maximum is used only to keep the terms $e^{s_j-r_t}$ from overflowing, and FP32 represents values up to about $3.4\times10^{38}$ with the same relative precision at any scale. So the reference can be left stale until the running maximum exceeds it by a threshold $\tau$: every term is then at most $2^\tau$ (in base 2), the accumulators grow by at most a factor $2^\tau$ times the number of keys, and the final division is exact. FlashAttention-4 uses a threshold corresponding to a factor of 256, $\tau=8$ in base 2. The saving depends on how often the maximum grows. For independent, identically distributed scores the block maximum sets a new record about $H_B=\sum_{k\le B}1/k\approx\ln B+0.58$ times over $B$ blocks; the laboratory measures 5.47 rescales on average over 128 blocks against $H_{128}=5.43$, and 1.01 with $\tau=8$. For scores that increase slowly along the sequence, the worst case for the plain algorithm, every block rescales (128 of 128) while the thresholded version rescales 5 times. In every case the output agrees with the exact softmax average to $10^{-16}$.

FlashAttention-4's remaining changes are structural: accumulators in tensor memory, larger $128\times128$ tiles, and in the backward pass the 2-CTA mode, in which two SMs share operand staging to reduce shared-memory traffic, which the paper's analysis identifies, together with the exponential, as the binding resource on the B200. It reports up to 1,613 TFLOP/s in BF16 on the B200 (71% of peak), 1.3 times cuDNN 9.13 and 2.7 times Triton. These figures are the paper's measurements; they were not reproduced here.

### Low-precision attention: block scaling and incoherent processing

Running $QK^\top$ in FP8 doubles tensor-core throughput but meets attention's outliers. Trained models have a few channels of $Q$ and $K$ with magnitudes tens of times the rest (Chapter 16). With one scale per row block, the outlier sets the scale, and the other elements of the block are represented with few effective bits. FlashAttention-3 combines block quantisation with *incoherent processing*: multiply $Q$ and $K$ by the same random orthogonal matrix $H$, a Hadamard matrix with random signs, before quantising. Because $H$ is orthogonal, $(QH)(KH)^\top=QK^\top$ exactly, so the transformation changes nothing in exact arithmetic. It does change the distribution of entries: each entry of $qH$ is a signed sum of all entries of $q$ divided by $\sqrt d$, so an outlier's energy is spread over all $d$ coordinates. The ratio of a block's largest entry to its root mean square sets its quantisation error; it is $\sqrt d$ (11.3 for $d=128$) for a vector whose energy sits in one coordinate, and after a random rotation it is of order $\sqrt{2\ln d}$ or less with high probability, whatever the input. A Hadamard transform of size $d$ costs $O(d\log d)$ operations and can be fused with the rotary embedding. The paper reports 2.6 times lower error than per-tensor FP8 attention on data with outlier features. In the laboratory, with four outlier channels of 50 times the typical magnitude in $d=128$ and an E4M3 cast with one scale per 64-element row block, the relative RMS error of $QK^\top$ is 0.0231 without the rotation and 0.0063 with it, 3.7 times lower, and the ratio of the largest entry to the RMS of a row falls from 8.7 to 1.8. The magnitudes in this emulation are chosen for illustration; the size of the gain depends on how concentrated the outliers are.

### Start an online softmax with an empty tile

An online row keeps its largest valid score $m$, the sum $l$ of the exponentials after subtracting $m$, and the weighted sum of values using those same exponentials. With no valid scores, the state is $(-\infty,0,0)$. A wholly masked tile leaves it unchanged. Trying to rescale it by subtracting $-\infty$ from $-\infty$ would produce a NaN. Use a finite arithmetic placeholder while the state is empty. Exponentiating the masked scores then gives zeros, and the placeholder never becomes a valid maximum.

For example, the first tile contains two masked keys. The second tile contains one valid score 2 with scalar value 7. After the first tile the denominator is zero. After the second it is $e^{2-2}=1$ and the weighted sum is 7, so the row output is 7. If the row contains no valid keys at all, this reference returns a zero vector, records log-sum-exp as $-\infty$, and sends no gradient through the row. The same mask must be applied in backward. [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135)

### Laboratory: attention kernels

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

## Normalization kernels

### Forward

LayerNorm and RMSNorm are memory-bound row operations. The chapter's `layernorm_warp` kernel assigns one warp per row, accumulates Welford statistics per lane in one read, merges them across lanes with the parallel combination of Chapter 6, normalizes in a second pass, and saves the mean and reciprocal standard deviation for the backward pass. With inputs of mean 100 (where the one-pass $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ formula loses precision to cancellation), its maximum error was $2.4\times10^{-6}$. RMSNorm needs only the sum of squares. For wide rows (8,192 and beyond), one block per row with a block reduction is used; for very narrow rows, several rows per warp. Inputs in bf16 are loaded, converted to float32 for statistics, and outputs converted back.

### Backward

The input gradient of LayerNorm (Chapter 2) is, with $\hat x$ the normalized input, $g=\gamma\odot\partial L/\partial y$, and $r=1/\sigma$,

```math
\frac{\partial L}{\partial x}=\frac{r}{D}\Big(Dg-\sum_jg_j-\hat x\sum_jg_j\hat x_j\Big),
```

which needs two row reductions ($\sum g$ and $\sum g\hat x$) and is computed per row like the forward pass, recomputing $\hat x$ from the saved mean and $r$ rather than storing it. The parameter gradients $\partial L/\partial\gamma_j=\sum_{\text{rows}}(\partial L/\partial y_j)\hat x_j$ and $\partial L/\partial\beta_j=\sum_{\text{rows}}\partial L/\partial y_j$ are column reductions over all rows of the batch, a different parallelization: each block accumulates partial column sums for its rows, and a second small kernel (or atomics) combines them. Fused implementations compute the input gradient and the partial column sums in one pass.

## Fused elementwise epilogues and cross-entropy

**Bias and activation.** The chapter's `bias_gelu_vec4` kernel adds a broadcast bias and applies the tanh-approximation GELU with `float4` loads and stores, four elements per memory instruction; its error against float64 was $4\times10^{-7}$. In practice this epilogue is fused into the preceding GEMM, applied to accumulator tiles before they are written. Residual additions, dropout, scaling, and casts to lower precision are fused the same way.

**Fused cross-entropy.** The output projection of a language model produces logits of size $B\cdot S\cdot V$; for $B\cdot S=16{,}384$ tokens and $V=128{,}000$, that is 2.1 billion values, 8 GiB in float32, plus the same again for their gradient. A fused cross-entropy kernel never stores all of them: it processes the vocabulary in chunks, computes each chunk's logits by a matrix multiplication with the corresponding slice of the output weight, maintains online log-sum-exp statistics per token, and computes the gradient with respect to the hidden states and weights chunk by chunk, using $\partial L/\partial z=\mathrm{softmax}(z)-\mathrm{onehot}(y)$ (Chapter 2) with the final log-sum-exp. Memory falls from $O(BSV)$ to $O(BS\cdot V_{\text{chunk}})$, which is what allows large-vocabulary models to train with long sequences (Liger kernels, "cut cross-entropy").

## Quantized matrix multiplication

### Integer arithmetic with zero points

Affine quantization maps a real tensor to integers, $q=\mathrm{clip}\big(\mathrm{round}(x/s)+z,\ q_{\min},q_{\max}\big)$, with scale $s>0$ and integer zero point $z$, and dequantizes as $\hat x=s(q-z)$ (Chapter 45). For a dot product of length $K$ between quantized activations $(s_x,z_x)$ and weights $(s_w,z_w)$,

```math
\sum_i\hat x_i\hat w_i=s_xs_w\sum_i(q_i-z_x)(r_i-z_w)=s_xs_w\Big(\sum_iq_ir_i-z_w\sum_iq_i-z_x\sum_ir_i+Kz_xz_w\Big).
```

The first term is the integer matrix multiplication that tensor cores accelerate; the others are corrections: the row sums of the activations and the column sums of the weights can be precomputed (weights) or computed alongside (activations). Ignoring nonzero zero points computes a different function. Symmetric quantization ($z=0$) removes the corrections and is standard for weights. Per-channel weight scales factor out of the sum over $K$ and are applied in the epilogue; per-group scales (a separate scale for each group of, say, 128 elements along $K$) do not factor out of the full sum, so the kernel must apply them per group inside the $K$ loop.

**Accumulator range.** An INT8 dot product accumulates in INT32. With symmetric operands of magnitude at most 127, the worst case is $K\cdot127^2$, which exceeds $2^{31}-1\approx2.1\times10^9$ only for $K$ above about 133,000; typical hidden sizes are safe, but the bound must be checked, and FP8 accumulation in FP32 has its own precision limits over long $K$ (FP8 GEMMs on Hopper promote partial sums to FP32 periodically for this reason).

### Weight-only quantization

For LLM decoding, which is memory-bound on weight reads, storing weights in 4 bits and activations in 16 bits (W4A16) cuts weight traffic by four relative to fp16, and the kernel dequantizes weights in registers before multiplying, so arithmetic remains in 16-bit. The speedup is real only when the kernel is memory-bound (small batches) and when unpacking, scale loading, and layout conversion are efficient; at large batch sizes the GEMM becomes compute-bound and dequantization overhead can make W4A16 slower than fp16. A smaller checkpoint does not by itself establish a faster kernel. Weights are prearranged offline into layouts that make unpacking and tensor-core loading efficient (as in Marlin and the AWQ and GPTQ kernels). Structured 2:4 sparsity is accelerated only with the exact supported pattern, metadata format, and alignment.

## Other training kernels in depth

### Fused cross-entropy, derived

Let $h\in\mathbb R^{T\times D}$ be the final hidden states of $T$ tokens, $W\in\mathbb R^{V\times D}$ the output projection, $z=hW^\top$ the logits and $y_t$ the targets. The mean loss is $\mathcal L=\frac1T\sum_t(\ell_t-z_{t,y_t})$ with $\ell_t=\log\sum_ve^{z_{tv}}$. Its gradient with respect to the logits is $G=\frac1T(\mathrm{softmax}(z)-E_y)$, with $E_y$ the one-hot targets, and the chain rule through $z=hW^\top$ gives

```math
\nabla_h\mathcal L=GW=\sum_c G_{:,c}W_c,\qquad\nabla_{W_c}\mathcal L=G_{:,c}^\top h,
```

where $c$ indexes chunks of the vocabulary and $W_c$ the corresponding rows of $W$. Both sums decompose over chunks, and each chunk of $G$ needs only that chunk's logits and the final $\ell_t$, since $`\mathrm{softmax}(z)_{tv}=e^{z_{tv}-\ell_t}`$. A fused kernel therefore computes the loss in a forward sweep over vocabulary chunks that maintains the online log-sum-exp of each token (the same merge as in attention), and the gradient in a second sweep that recomputes each chunk's logits, forms $G_{:,c}$, and accumulates into $\nabla_h$ and $\nabla_{W_c}$. The memory for logits falls from $TV$ values to $TV_c$, at the cost of computing the logits a second time in the backward pass: one extra $T\times D\times V$ product beside the forward product and the two of the backward. For $T=16{,}384$ tokens and $V=128{,}000$, the unchunked FP32 logits alone are 7.8 GiB, and their gradient the same again. Liger kernels and Cut Cross-Entropy (Wijmans et al., 2024) implement this fusion; CCE computes the target logit by an indexed dot product and never forms the full logit row.

Cut Cross-Entropy can also use approximate gradient filtering. For one unweighted token the logit gradient is $p_v-\mathbf 1\lbrace v=y\rbrace$, where $p_v$ is its softmax probability and $y$ is the target class. The implementation subtracts the target indicator first and can skip a tile when all absolute gradients in it fall below the configured threshold. For uniform logits over 8,192 classes, all probabilities are $2^{-13}$. At a threshold of $2^{-12}$, each non-target entry is small enough to discard, while the target derivative is $2^{-13}-1$ and must be kept. The check applies to whole tiles, so small entries in the target tile may be computed along with it. [Cut Cross-Entropy backward implementation](https://github.com/apple-aiml-research/ml-cross-entropy/blob/main/cut_cross_entropy/cce_backward.py#L1527-L1555)

Small entries can add up. For a scalar hidden state, set its output weights to 1 for every non-target class and 0 for the target. At hidden state zero the logits are uniform. The exact hidden gradient is $(8191/8192)$, from the sum of all the small non-target terms. Dropping every such term would lose the whole contribution. In the seeded laboratory the same numerical threshold gives a small relative error. That is a measurement on those logits and weights. Check the effect separately when the distribution is flatter, training is early or the vocabulary is large.

### The optimiser step is bandwidth-bound

A mixed-precision AdamW step reads, per parameter, the FP32 master weight, the BF16 gradient and the two FP32 moments (14 bytes), and writes the master weight, the moments and a BF16 copy for the next forward pass (14 bytes), about 28 bytes for roughly 15 FLOPs: an arithmetic intensity near 0.5 FLOP/byte, two orders of magnitude below any GPU's ridge point. Its time is therefore set by bandwidth: for $7\times10^9$ unsharded parameters at 3.35 TB/s, 59 ms per step, and 0.91 ms per rank when the states are sharded over 64 ranks (Chapter 41). Two implementation consequences follow. The step should touch each byte once, so all of Adam's elementwise operations, weight decay, the gradient unscaling and clipping factors, and the BF16 cast belong in one fused kernel. And a model has hundreds to thousands of parameter tensors; launching three kernels per tensor at about 5 µs each costs about 15 ms per thousand tensors, comparable to the arithmetic itself, which is why fused optimisers use *multi-tensor apply*, one launch that processes a list of tensor pointers in chunks. Matrix-whitening optimisers such as Muon or Shampoo change the balance: their Newton–Schulz iterations or matrix roots are GEMMs, compute-bound, and need whole matrices, which interacts with sharding (Chapter 41).

### Grouped GEMM for mixture-of-experts

An expert layer multiplies the tokens routed to each expert by that expert's weights: $E$ independent GEMMs whose row counts $n_e$ vary from step to step. There are three ways to execute them. A *capacity-padded batched GEMM* pads every expert to a fixed capacity $C$, drops tokens beyond it, and runs one batched product of $E$ equal problems; it is simple and static but computes $EC$ rows whatever the load. A *dropless grouped GEMM* launches one kernel over a list of $(e,\text{tile})$ work items, padding each expert only to a multiple of the row tile $B_M$; its waste is about $B_M/2$ rows per expert on average. MegaBlocks (Gale et al., 2022) formulates the same computation as a block-sparse product, which avoids both dropping and capacity padding. In the laboratory, with 64 experts, top-2 routing of 8,192 tokens (mean load 256) and capacity factor 1.25 ($C=320$), a uniform router drops nothing but wastes 20.0% of the 20,480 computed rows, and a skewed router (loads from 25 to 867) drops 17.8% of the assignments while wasting 34.2% of the rows; the grouped kernel with $B_M=128$ computes every assignment with 18.5% and 17.4% padding. The grouped kernel's padding is large here because the mean load is only twice the tile height; with thousands of tokens per expert it falls to a few percent, and kernels use smaller row tiles for small groups. A grouped kernel also needs the per-expert counts before it can build its work list, which is a device-to-host synchronisation unless the schedule is computed on the device, and its load balance across SMs is a scheduling problem of the kind Stream-K solves for one GEMM (Chapter 38).

### Block-scaled matrix multiplication

The FP8 and FP4 formats used for training carry a scale for each block of elements along the inner dimension: 32 elements for the MX formats, 16 for NVFP4, and 128 in DeepSeek-V3's FP8 recipe (Chapter 40). With $a_{ik}=\alpha_{i,b(k)}\hat a_{ik}$ and $b_{kj}=\beta_{b(k),j}\hat b_{kj}$ for the block $b(k)$ containing $k$, the product is

```math
c_{ij}=\sum_b\alpha_{ib}\beta_{bj}\sum_{k\in b}\hat a_{ik}\hat b_{kj}.
```

Unlike per-row or per-column scales, block scales do not factor out of the sum over $k$: each block's partial product must be multiplied by its own pair of scales before it is added to the accumulator. On Hopper this is done in software, which DeepSeek-V3 combines with promoting the tensor-core partial sums to FP32 registers every 128 elements; on Blackwell, block-scaled MMA instructions read the scale factors and apply them in hardware. The quantisation error that the scales control, and the precision of the accumulation, are analysed in Chapter 40.

## Triton

### The programming model

Triton (Tillet, Kung, and Cox, 2019) is a Python-embedded language and compiler for GPU kernels. A Triton kernel is written from the perspective of one program instance (analogous to a thread block) operating on blocks of data: `tl.program_id` identifies the instance, `tl.arange` creates index vectors, `tl.load` and `tl.store` move blocks between memory and registers with masks for out-of-bounds elements, and operations such as `tl.dot`, `tl.max`, `tl.sum`, and elementwise math act on whole blocks. The compiler decides how to map blocks to threads, warps, shared memory, and tensor-core instructions, inserts synchronization, coalesces accesses, and pipelines loads. Block sizes are compile-time constants (`tl.constexpr`), and `triton.autotune` benchmarks a list of configurations (block sizes, warps, pipeline stages) and caches the fastest per input shape.

Triton removes much CUDA boilerplate but not hardware reasoning: the programmer still chooses the tiling, the data ownership of each program, the order of reductions, the precision of accumulators, and masks for boundaries. A program ID says nothing about residency or ordering, and an autotuned configuration optimal for one shape need not be for another. PyTorch's compiler (Inductor) generates Triton kernels for fused operations automatically.

### Examples

The following kernels run with Triton 3.4 and were checked against PyTorch on the RTX 3090.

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

### Causal flash attention in Triton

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

**Measured results.** On the RTX 3090 (Triton 3.4, PyTorch 2.8, CUDA 12.8) the two listings printed: exact equality for vector addition; maximum softmax error $4.8\times10^{-7}$; LayerNorm maximum error $9.2\times10^{-5}$ on inputs with mean 100, where outputs are of order $|\gamma|\cdot3$ and both implementations round the centred values differently in float32; matrix multiplication with GELU, relative error $3.9\times10^{-4}$ against float32 (the output is stored in fp16, whose unit roundoff is $4.9\times10^{-4}$); fused Triton matmul-GELU at 60.5 TFLOP/s against 53.6 TFLOP/s for cuBLAS followed by a separate GELU kernel at $2048\times4096\times1024$ (the gain is the avoided round trip of the 16 MiB output, not a faster GEMM, and the comparison is for one shape and one autotuning run); causal flash attention with maximum error $9.2\times10^{-4}$ against a float32 reference, consistent with fp16 inputs and probabilities; and, at $S=8192$ with 16 heads, 16 MiB of extra peak memory for the tiled kernel (its output) against 8,192 MiB for the naive implementation, which materializes the fp16 scores, their float32 copy, the float32 probabilities, and an fp16 copy. The Triton kernel is forward-only and assumes contiguous $(B,H,S,D)$ tensors with $D$ a power of two; a production kernel adds the backward pass, the log-sum-exp output, strides, and GQA.

## Tile-level programming models

### What Triton's compiler decides

A Triton program describes one tile's computation; the compiler chooses how the tile maps onto the hardware. Its main decisions are the *layouts* of each block-valued variable (which thread and register holds which element: a blocked layout for coalesced loads, a tensor-core layout for the operands and accumulator of `tl.dot`, and a shared-memory layout, swizzled to avoid bank conflicts, for operands staged between them), the *conversions* between those layouts, and the *software pipeline* of the loop. `num_stages` sets the pipeline depth: with $s$ stages the compiler prefetches the loads of iterations $k+1,\dots,k+s-1$ into shared memory while iteration $k$ computes, which is the multistage pipeline of Chapter 38, with the stage count chosen by the user or the autotuner rather than derived from the latency. `num_warps` sets the number of warps that share a program's tile, and with it the registers available per thread. The launch order of programs is the user's: the grouped ordering in Triton's matrix-multiplication tutorial (`GROUP_M`) is the tile rasterisation that Chapter 38 showed decides whether the DRAM ceiling binds.

Autotuning chooses among configurations by timing them, which has three limits worth stating in an interview. The choice is cached per value of the `key` arguments, so a configuration tuned at one shape is reused at another unless the shape is part of the key. Timing differences of a few percent are within run-to-run noise on a shared machine, so close winners are arbitrary. And autotuning searches only the configurations listed; it cannot discover a different algorithm, such as Stream-K for a quantised shape or split-K for a small problem.

### Layouts as functions

CUTLASS's CuTe library, and the CuTe DSL in which FlashAttention-4 is written, describe every data and thread arrangement with one abstraction: a *layout* is a pair of tuples, a shape and a stride, read as a function from coordinates to offsets. A layout with shape $(n_0,n_1,\dots)$ and stride $(d_0,d_1,\dots)$ maps a coordinate $(x_0,x_1,\dots)$ to $\sum_ix_id_i$, and a one-dimensional index $x$ to the coordinate obtained by writing $x$ in the mixed radix $(n_0,n_1,\dots)$ with the first mode varying fastest. A row-major $8\times64$ tile is the layout $((8,64),(64,1))$; a column-major one is $((8,64),(1,8))$. The power of the abstraction is that operations on data become function composition. Tiling a layout by a tile shape is the composition of the layout with a layout that enumerates one tile's coordinates; a *thread–value* layout maps a pair (thread, value index) to the coordinate a thread owns, and composing it with the data layout gives each thread's offsets; a swizzle is a function on offsets composed after the layout. The swizzle that CuTe writes as `Swizzle<3,3,3>` maps an offset $x$ to $`x\oplus(((x\gg6)\mathbin{\&}7)\ll3)`$: it exclusive-ors the three bits that index the row of a 64-element BF16 row into the three bits that index the 8-element (16-byte) chunk, which is exactly the chunk swizzle $j\oplus(r\bmod8)$ that Chapter 38 proved conflict-free. Because layouts are functions, correctness questions become checkable: a layout used to store a tile must be a bijection onto its offsets, and a thread–value layout must cover each element exactly once. The laboratory implements layouts as functions and checks both properties for a swizzled $8\times64$ tile and a thread–value layout of 32 threads with 16 values each, and confirms that the swizzle turns an 8-way bank conflict into none.

### FlexAttention and block masks

Attention variants differ mainly in two places: a modification of each score before the softmax (relative-position biases, ALiBi, soft-capping) and a mask (causal, sliding window, document boundaries, prefix-LM). FlexAttention (Dong et al., 2024) lets the user write these as two small functions, `score_mod(score, b, h, q_idx, kv_idx)` and `mask_mod(b, h, q_idx, kv_idx)`, which the compiler inlines into a FlashAttention-style template. The performance comes from a precomputed *block mask*: for every pair of query block and key block, the mask function is evaluated once to classify the pair as empty (skipped entirely), full (computed without evaluating the mask) or partial (computed with the elementwise mask). The kernel's cost is proportional to the number of non-empty block pairs, so the mask's sparsity is converted into speed only at block granularity. In the laboratory, with $N=1024$ and blocks of 128, a causal mask computes 36 of the 64 block pairs (56%) for 50% allowed pairs, a causal sliding window of 256 computes 21 (33%) for 22%, and a causal document mask with six random documents computes 18 (28%) for 11%, every one of the 18 being partial; the blockwise outputs match the dense masked reference to $7\times10^{-16}$. The gap between allowed pairs and computed blocks is the cost of block granularity, and it is largest for masks with many boundaries, which is why document masks are often handled instead by variable-length interfaces that pack documents and restrict each program to its own document.

### Research state, 2024–2026

The attention kernels of this period are FlashAttention-3 for Hopper (Shah et al., 2024) and FlashAttention-4 for Blackwell (Zadouri et al., 2026), the latter written in the CuTe DSL. ThunderKittens (Spector et al., 2024) provides tile-level primitives in C++ for attention-like and linear-attention kernels; Liger kernels (Hsu et al., 2024) collect fused Triton kernels for training (normalisation, rotary embeddings, SwiGLU, fused linear cross-entropy); Cut Cross-Entropy (Wijmans et al., 2024) and FlexAttention (Dong et al., 2024) are treated above. The trend these share is that the programming abstraction is the tile, with layouts and pipelines explicit, rather than the thread. Open questions are portability across generations whose unit ratios differ (Chapter 38), compile-time and autotuning cost, and kernels for operations that are not dense tiles, such as the dynamic sparsity of routing and of trainable sparse attention (Chapter 21).

### Laboratory: kernels, layouts and block masks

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

## Compilers and libraries

**torch.compile.** TorchDynamo captures Python-level PyTorch programs into FX graphs by intercepting bytecode, falling back to eager execution at unsupported constructs (graph breaks: data-dependent Python control flow, calls to unsupported libraries, `.item()`). AOTAutograd traces the backward graph ahead of time. TorchInductor lowers the graph, fuses pointwise and reduction operations, and generates Triton kernels for GPUs (C++/OpenMP for CPUs), calling cuBLAS or cuDNN for matrix multiplications or generating Triton GEMMs when autotuning finds them faster. Dynamic shapes cause recompilation unless marked dynamic; CUDA graphs can be enabled with `mode="reduce-overhead"`. The typical gains come from fusion of memory-bound operations and removal of Python overhead (Chapter 47).

**XLA** (used by JAX and TensorFlow) compiles whole programs from a functional intermediate representation, fuses aggressively, and performs layout assignment and SPMD partitioning for distributed execution. **TVM** and **MLIR**-based compilers target diverse hardware with schedule search. **cuBLAS/cuBLASLt** provide tuned GEMMs with epilogue fusion (bias, activation) and FP8 support; **cuDNN** provides convolutions, normalization, and fused attention; **CUTLASS** is a C++ template library exposing the GEMM hierarchy (thread block, warp, and instruction tiles; pipelined mainloops; epilogues), and its CuTe layout algebra describes tensor layouts and their mappings to threads; **CUB** provides device-wide reductions, scans, sorts, and histograms. ThunderKittens and similar libraries offer tile-level abstractions for writing attention-like kernels. The rule is library first, compiler second, hand-written kernel last, for fusions or formats nobody else supports.

**Why not fuse an entire Transformer block?** Matrix multiplications need large tiles with specific data layouts and occupy the tensor cores; attention needs its own tiling; elementwise operations want different parallelization. Fusing across these boundaries forces compromises in tile shapes, register pressure, and parallelism, and intermediate results such as attention outputs are needed by the backward pass anyway. Practical systems fuse within categories (epilogues into GEMMs, attention into one kernel, chains of elementwise operations together) rather than across all of them; "megakernels" that run whole decode steps in one persistent kernel are an active research direction for latency-bound inference.

## A kernel specification template

A useful kernel specification records: the logical operation and its mathematical definition; input and output shapes, strides, layouts, data types, and alignment; whether inputs and outputs may alias; supported shape ranges and which are correctness preconditions (requiring $K$ divisible by a tile size is a precondition if no tail path exists; preferring multiples for speed is not); the launch configuration and resource budget (threads, shared memory, expected registers); the synchronization protocol and ownership of each output; storage, multiply, accumulation, and output precisions; the error criterion and the reference against which it is tested; determinism guarantees; the target architectures and required features; and the measured performance on stated shapes and hardware with the method of measurement. Tests cover small and large shapes, non-divisible sizes, size 1 and empty inputs, extreme values (large logits, zero variance, infinities if they must propagate), all supported data types, gradients by finite differences in float64 where applicable, sanitizers, and comparison with a trusted unfused implementation.

## Interview questions with model answers

**"Derive online softmax and explain why FlashAttention is exact."** Keep a running max $m$ and sum $\ell$ of $e^{x-m}$; when the max rises, rescale the sum by $e^{m-m'}$. Partial states combine associatively. FlashAttention applies the same rescaling to an unnormalized output accumulator, so after all blocks it holds exactly $\sum_je^{s_j-m}v_j$ and dividing by $\ell$ gives the exact attention output.

**"What does FlashAttention save, and what does it not?"** It avoids materializing the $N\times N$ score and probability matrices, reducing memory from quadratic to linear and global traffic by a factor of about $M/d^2$; it does not reduce FLOPs (the backward pass adds recomputation) or the KV cache.

**"Why is recomputation in the backward pass faster than storing $P$?"** Reading an $N\times N$ matrix from memory costs more time than recomputing it from $Q$ and $K$ blocks already in on-chip memory, because the naive version is memory-bound while recomputation uses spare tensor-core throughput.

**"How do you parallelize decode attention?"** Split the key sequence across blocks, compute partial online-softmax states and outputs in parallel, and merge them; process all query heads sharing a KV head together under GQA.

**"Write the zero-point correction for an INT8 GEMM."** $\sum(q-z_x)(r-z_w)=\sum qr-z_w\sum q-z_x\sum r+Kz_xz_w$; precompute weight column sums, compute activation row sums, apply scales in the epilogue.

**"What does Triton automate, and what remains your job?"** It maps block-level programs to threads, shared memory, synchronization, coalescing, and tensor-core instructions, and autotunes configurations; you still choose tiling and ownership, masks, reduction order, accumulator precision, and must validate every configuration.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Kernel interviews ask candidates to reason about memory traffic, to derive the algebra that makes tiling exact, and to test kernels properly; the questions below complement the short ones above.

**Q1 (math). "Derive how two partial softmax-attention results are merged, as in split-K or flash-decoding."** Split the keys into two blocks. For block $b$, compute the running maximum $m_b=\max_js_j$, the partial normalizer $\ell_b=\sum_je^{s_j-m_b}$, and the unnormalized output $o_b=\sum_je^{s_j-m_b}v_j$. With $m=\max(m_1,m_2)$, the combined normalizer is $\ell=e^{m_1-m}\ell_1+e^{m_2-m}\ell_2$ and the combined output $o=(e^{m_1-m}o_1+e^{m_2-m}o_2)/\ell$, which equals the full softmax-weighted average exactly, because each block's terms have simply been rescaled to the common maximum. The operation is associative, so blocks can be processed in any order or tree, which is what lets FlashAttention stream over keys and lets flash-decoding split one query's long KV cache across many thread blocks and merge the results in a second small kernel. Storing $\log\ell+m$, the log-sum-exp, is enough to merge normalized outputs too, and is the statistic FlashAttention saves for the backward pass.

**Q2 (math). "What is the HBM traffic of standard attention versus FlashAttention?"** Standard attention writes and reads the $N\times N$ score and probability matrices, so its HBM accesses are $\Theta(Nd+N^2)$ per head. FlashAttention with on-chip memory of size $M$ processes blocks of queries and keys so that the scores never leave SRAM; Dao et al. (2022) showed its HBM accesses are $\Theta(N^2d^2/M)$, and that no exact algorithm improves on this for every $M$ in the range $[d,Nd]$ (Q7 discusses what that proposition does and does not establish). With $d=128$ and $M$ of order $100$ KB (about $5\times10^4$ bfloat16 values), $d^2/M$ is about $0.3$, so FlashAttention moves a fraction of the bytes; more importantly it removes the $N^2$ term's dependence on materialization, so memory is linear in $N$. Because naive attention at moderate $N$ is memory-bound, the reduced traffic translates into several-fold speedups despite extra recomputation, and the remaining work is dominated by matrix multiplications on tensor cores.

**Q3 (math). "How much does tiling reduce global-memory loads in matrix multiplication?"** A naive kernel computing $C=AB$ with $n\times n$ matrices, one thread per output, loads a row of $A$ and a column of $B$ for every output element, $2n$ loads each, so $2n^3$ loads in total, each element of $A$ and $B$ loaded $n$ times. With square tiles of size $T$ held in shared memory, a thread block computes a $T\times T$ output tile by iterating over $n/T$ pairs of input tiles, each loaded once per block, so the total is $2n^3/T$ loads: a reduction by a factor $T$. With $T=32$, global traffic falls 32-fold, which turns the kernel from memory-bound to compute-bound for large $n$. Register tiling, in which each thread computes a small block of outputs, adds a further reuse factor from registers, and on modern GPUs tensor-core instructions with asynchronous copies into shared memory complete the hierarchy. The laboratory counts loads for the naive and tiled schemes.

**Q4 (depth). "How would you write a fused LayerNorm forward kernel, and what limits its speed?"** Assign one row (one token's feature vector) to one thread block or warp, load the row once into registers or shared memory, compute the mean and variance in a single pass with Welford's algorithm or a two-pass computation on the on-chip copy, reduce within the warp with shuffle instructions and across warps through shared memory, then normalize, scale, and shift, writing the output once. The kernel is memory-bound, moving about $2\times$ the row size in bytes (read and write), so its performance target is HBM bandwidth, not FLOPs; vectorized 16-byte loads and enough rows in flight to cover latency (Chapter 38, Q2) are what matter. Compute statistics in float32 even for bfloat16 inputs, and save the mean and inverse standard deviation per row for the backward pass, which avoids recomputing them. Fusing the residual addition that precedes the norm saves another read and write of the row.

**Q5 (depth). "Why are weight-only quantized kernels (4-bit weights, 16-bit activations) faster for decoding, and when are they not?"** Decoding with small batches is memory-bound: each step reads every weight once and performs about two FLOPs per weight per sequence. Storing weights in 4 bits cuts the bytes read by about four times relative to bfloat16, and the kernel dequantizes them in registers just before the multiply-accumulate, so the speedup approaches the compression ratio, minus the overhead of reading scales and of dequantization arithmetic. At large batch sizes the computation becomes compute-bound, the dequantization becomes overhead rather than being hidden behind memory, and 16-bit tensor-core throughput is the limit, so weight-only quantization gives little speedup or even a slowdown for prefill and high-throughput serving; using low-precision activations as well (8-bit or FP8 matrix multiplication) is needed there. The short questions above make the related point that a 4-bit model is not four times faster in general.

**Q6 (debugging). "How do you test a custom kernel properly?"** Compare against a reference computed in higher precision (float64 on the CPU or a trusted library in float32), reporting the maximum and relative errors and where they occur, with tolerances derived from the precision and the reduction length (Chapter 6, Q11). Test shapes that are not multiples of the block size, including sizes 1 and block size plus one, to exercise masking; non-contiguous and transposed inputs, if the kernel claims to support them; large tensors near the 32-bit indexing limit (Chapter 6, Q10); special values (zeros, very large and very small magnitudes, infinities and NaNs if the operation should propagate them); and the backward pass with `gradcheck` on small sizes in float64 if a custom autograd function is involved. Run the compute-sanitizer memcheck and racecheck tools to find out-of-bounds accesses and shared-memory races, which can produce correct results by luck. Benchmark separately from correctness tests, after warm-up and with synchronization (Chapter 38, Q3).

**Q7 (math). "Derive FlashAttention's HBM traffic from its block sizes, and explain why it beats the matrix-multiplication bound you would naively apply to $QK^\top$."** With query blocks of $B_r$ rows outside and key–value blocks inside, $Q$ and $O$ cross HBM once ($2Nd$ elements) and $K$ and $V$ once per query block ($2N^2d/B_r$). The on-chip memory holds the query block and its FP32 accumulator, so $B_r\approx M/(2d)$ and the traffic is $2Nd+4N^2d^2/M$. Applying the square-tile bound $2mnk/\sqrt M+mn$ to $QK^\top$ would give $2N^2d/\sqrt M+N^2$, larger in both terms. The first term is not the right bound because the inner dimension $d$ is below $\sqrt M$: a resident block of $M/d$ query rows can see every key once, so the streaming cost is $N^2d^2/M$ (Chapter 38). The second term, storing $N^2$ outputs, disappears because the scores are consumed on chip by the softmax and the second product. The interviewer may ask for the lower bound: Dao et al. prove only that no algorithm is $o(N^2d^2/M)$ for every $M$ in $[d,Nd]$, using the endpoint where the bound equals the input size, which does not establish optimality at a fixed $M$.

**Q8 (depth). "Your FlashAttention backward gives slightly different $dQ$ on every run. Is that a bug?"** Probably not. With the key–value loop outermost, each thread block keeps $dK_j$ and $dV_j$ on chip and adds its contribution to every $dQ_i$ in HBM with atomic FP32 additions. The $N/B_c$ contributions to a block of $dQ$ arrive in an order set by scheduling, and floating-point addition is not associative, so the last bits vary. The checks are that $dK$ and $dV$ are bitwise stable, that $dQ$ varies only at the level of rounding (relative differences near $10^{-7}$ in FP32 accumulation), and that the rows of $dS$ sum to zero within rounding. If bitwise reproducibility is required, use a deterministic mode: a separate $dQ$ pass with the query loop outside, which recomputes the probabilities once more, or ordered accumulation, as in FlashAttention-4's deterministic backward. The cost is extra recomputation or some serialisation, which is why it is optional.

**Q9 (math). "Why does attention on a B200 need software exponentials when matrix multiplication does not?"** Per score, the forward pass performs $4d$ tensor-core FLOPs and one exponential. With per-SM rates of 8,192 tensor-core operations and 16 exponentials per clock, the exponentials take $8192/(4\cdot128\cdot16)=1.0$ times as long as the matrix products at $d=128$, and twice as long at $d=64$; on the H100 the same ratio is 0.5 at $d=128$. Overlap can at best hide the shorter of the two, so on the B200 the exponential unit sets the time. Computing $2^x=2^{\lfloor x\rfloor}2^{f}$ with the exponent-field trick and a degree-3 polynomial for $2^f$ uses the FMA pipes, which run in parallel with the multi-function unit, so splitting the exponentials between the two raises the combined rate. A cubic is accurate enough because the probabilities are rounded to BF16: a maximum relative error near $10^{-4}$ is invisible after rounding to 8 significant bits, as the laboratory shows. A GEMM has no exponentials, so it is limited only by the tensor cores and by shared-memory bandwidth.

**Q10 (math). "Prove that skipping the online-softmax rescaling when the maximum grows by less than a threshold gives the exact output."** The attention output equals $\sum_je^{s_j-r}v_j/\sum_je^{s_j-r}$ for every constant $r$, since $e^{-r}$ cancels. The algorithm keeps a reference $r_t$ and accumulators equal to these two sums over the keys seen so far, relative to $r_t$. Changing the reference multiplies both accumulators by the same factor, and keeping it does nothing, so the invariant holds whichever rule decides when to change it; the final division then returns the exact output up to rounding. The maximum matters only for range: if the reference is updated whenever the running maximum exceeds it by more than $\tau$, every term is at most $e^\tau$ (or $2^\tau$ in base 2), and with $\tau=8$ in base 2 the accumulators stay far from FP32's range. The saving is the number of avoided rescalings: for independent scores the running maximum sets a record about $\ln B$ times over $B$ blocks, and the threshold removes nearly all of them.

**Q11 (depth). "How does fused cross-entropy save memory, and what does gradient filtering give up?"** A forward sweep over vocabulary chunks computes each token's log-sum-exp and target logit. The backward pass recomputes logits for one chunk at a time, subtracts the target indicator from each softmax row, and contracts with the corresponding output weights. It never needs the full token-by-vocabulary matrix at once. Skipping entire tiles of tiny logit derivatives reduces work and can change the hidden-state and weight gradients. Whether the error is small depends on the combined contribution of the skipped entries, not just the cutoff on an individual derivative.

**Q12 (depth). "A FlexAttention kernel with a document mask is much slower than its fraction of allowed pairs suggests. Why?"** FlexAttention converts sparsity into speed at block granularity: a block pair is skipped only if every pair in it is masked, and a block that contains any document boundary is computed in full with the elementwise mask. With many short documents nearly every block near the diagonal straddles a boundary, so the computed fraction is much larger than the allowed fraction; in the laboratory 11% of pairs are allowed but 28% of the blocks are computed, all of them partial. Remedies are smaller blocks (more scheduling overhead, lower tensor-core efficiency), sorting or packing documents so that boundaries align with block edges, or a variable-length kernel that restricts each program to one document's rows and keys and therefore never touches cross-document blocks.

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

## Exercises

**Exercise 39.1.** Merge the online-softmax states $(m,\ell)=(3,2)$ and $(5,1)$.

*Solution.* $m=5$, $\ell=2e^{-2}+1\approx1.271$.

**Exercise 39.2.** With $N=16{,}384$, $d=128$, and 100 KB of shared memory per SM, estimate FlashAttention's traffic reduction relative to naive attention.

*Solution.* Naive moves about $N^2$ scores (several times, for $S$ and $P$, read and write); FlashAttention moves about $N^2d^2/M$ elements. With $M\approx25{,}000$ fp32 elements, $d^2/M\approx0.66$, and counting the naive reads and writes of $S$ and $P$ (about 4 passes over $N^2$), the reduction is roughly sixfold in traffic, and memory falls from $O(N^2)$ to $O(Nd)$. (The precise constants depend on block sizes; the asymptotic statement is $\Theta(N^2d^2/M)$ versus $\Theta(N^2)$.)

**Exercise 39.3.** Why must the LayerNorm backward compute $\partial L/\partial\gamma$ with a different parallelization from $\partial L/\partial x$?

*Solution.* $\partial L/\partial x$ is a per-row computation with row reductions, while $\partial L/\partial\gamma_j$ sums over all rows for each column; computing both in a row-parallel kernel requires partial column sums per block followed by a reduction across blocks.

**Exercise 39.4.** A W4A16 kernel is 3× faster than fp16 at batch 1 but slower at batch 256. Explain.

*Solution.* At batch 1 the GEMV is memory-bound on weights, and 4-bit weights cut traffic by about 4×. At batch 256 the GEMM becomes compute-bound; weight traffic no longer dominates, and dequantization adds work to the critical path.

**Exercise 39.5.** In the Triton flash-attention kernel, why is the causal loop bound `min((pid_m + 1) * BM, S)` and why is an elementwise mask still needed?

*Solution.* Key blocks starting beyond the last query of the block are entirely masked and are skipped. Blocks overlapping the diagonal contain both allowed and disallowed pairs, and keys beyond $S$ in the last block are padding; the elementwise mask handles both.

**Exercise 39.6.** For $N=32{,}768$, $d=128$ and an on-chip budget of $M=1.17\times10^5$ elements, compute FlashAttention's HBM traffic from $2Nd+4N^2d^2/M$, and compare it with the $4N^2$ transfers of the score and probability matrices in standard attention.

*Solution.* $2Nd=8.4\times10^6$ and $4N^2d^2/M=4\times1.07\times10^9\times16{,}384/1.17\times10^5\approx6.0\times10^8$, about $6.1\times10^8$ elements in all, against $4N^2=4.3\times10^9$: seven times fewer, and no $N^2$ storage.

**Exercise 39.7.** Show that every row of $dS$ in the attention backward pass sums to zero, and explain how to use this in a test.

*Solution.* $\sum_jdS_{ij}=\sum_jP_{ij}dP_{ij}-D_i\sum_jP_{ij}=D_i-D_i=0$, because $D_i=\sum_jP_{ij}dP_{ij}$ and the probabilities sum to one. A tiled backward that loses a block's contribution, or uses a stale log-sum-exp, violates it; checking the row sums on random inputs catches such errors cheaply, although it does not check $dK$ or $dV$.

**Exercise 39.8.** With the exponential threshold $\tau=8$ in base 2, bound the largest value of the running denominator $\ell$ after $N=10^6$ keys, and show that FP32 cannot overflow.

*Solution.* Each term is at most $2^8=256$, so $\ell\le256\times10^6\approx2.6\times10^8$, far below FP32's $3.4\times10^{38}$. The accumulator $\sum e^{s_j-r}v_j$ is bounded by the same factor times $\max|v|$.

**Exercise 39.9.** A mixture-of-experts layer has 256 experts, each receiving on average 64 tokens, and the grouped GEMM uses row tiles of 128. Estimate the padding waste and suggest a remedy.

*Solution.* With loads around 64, almost every expert is padded to one tile of 128 rows, wasting about half of the computed rows. Remedies are a smaller row tile for small groups (64 or 32 rows, at lower tensor-core efficiency), a larger token batch per step so that each expert receives more tokens, or fewer, larger experts.

**Exercise 39.10.** Write the CuTe-style layout of a column-major $8\times64$ tile and the offset of coordinate $(3,5)$, and check that the swizzle $`x\mapsto x\oplus(((x\gg6)\mathbin{\&}7)\ll3)`$ is its own inverse.

*Solution.* The layout is $((8,64),(1,8))$ and $(3,5)$ maps to $3+5\cdot8=43$. The swizzle changes only bits 3–5 and does so by exclusive-or with bits 6–8, which it leaves unchanged; applying it twice exclusive-ors the same value twice and restores $x$, so it is an involution and in particular a bijection.

## Fundamentals and follow-up

### Memory traffic and fusion

**Fundamentals.** A kernel reads two arrays of $n$ 32-bit floats and writes their elementwise sum. Assume one read of each input and one write of each result. How many bytes are transferred?

**Follow-up.** First compute $z=x+y$ and then apply a pointwise function to $z$ to create $w$. Count bytes for separate kernels and a fused kernel if each temporary goes to and from device memory.

### Worked solutions

**Fundamentals.** A 32-bit float occupies four bytes. The two reads and one write transfer $12n$ bytes under the stated model.

**Follow-up.** The addition transfers $12n$ bytes. The next kernel reads $z$ and writes $w$, adding $8n$ for $20n$ total. The fused kernel reads $x,y$ and writes $w$, transferring $12n$. This saves $8n$ intermediate bytes. Cache behavior and launch overhead affect the measured gain.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Milakov and Gimelshein, "Online normalizer calculation for softmax" (2018); Dao et al., "FlashAttention" (2022); Dao, "FlashAttention-2" (2023); Shah et al., "FlashAttention-3" (2024); Rabe and Staats, "Self-attention does not need $O(n^2)$ memory" (2021); the FlashDecoding and FlashInfer write-ups; Tillet, Kung, and Cox, "Triton" (MAPL 2019) and the Triton tutorials (vector add, fused softmax, layer norm, matmul, fused attention), on which the examples above are modelled; Ansel et al., "PyTorch 2" (ASPLOS 2024) for TorchDynamo and Inductor; Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference" (2018) for zero-point arithmetic; Frantar et al., "Marlin" (2024) for mixed-precision kernels; Wijmans et al., "Cut your losses in large-vocabulary language models" (2024). The CUTLASS and CuTe documentation describe production GEMM design. [Full CUDA kernel listings in the book repository](https://github.com/arielgj95/ai-research-interview-reference/blob/main/ml-interview-book/cuda/kernels.cu). For the theory parts: Dao et al. (2022), Theorem 2 and Proposition 3, for the I/O analysis ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)); Shah et al. (2024), FlashAttention-3 ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608)); Zadouri et al. (2026), FlashAttention-4 ([arXiv:2603.05451](https://arxiv.org/abs/2603.05451)); Cody and Waite, *Software Manual for the Elementary Functions* (1980), for range reduction; Wijmans et al. (2024), Cut Cross-Entropy ([arXiv:2411.09009](https://arxiv.org/abs/2411.09009)); Hsu et al. (2024), Liger kernels ([arXiv:2410.10989](https://arxiv.org/abs/2410.10989)); Gale et al. (2022), MegaBlocks ([arXiv:2211.15841](https://arxiv.org/abs/2211.15841)); Dong et al. (2024), FlexAttention ([arXiv:2412.05496](https://arxiv.org/abs/2412.05496)); Spector et al. (2024), ThunderKittens ([arXiv:2410.20399](https://arxiv.org/abs/2410.20399)); the DeepSeek-V3 report for block-scaled FP8 GEMMs with promotion ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)); and the CuTe documentation in the CUTLASS repository for layouts and swizzles.
