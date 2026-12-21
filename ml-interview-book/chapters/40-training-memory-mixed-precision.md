# Training memory, mixed precision, accumulation, and checkpointing

A model with ten billion weights in BF16 needs 20 GB to store those weights. To decide whether a training step fits on a device, we also need the gradients, optimizer statistics, and the forward values needed later by backpropagation. Those arrays have different lifetimes. We will count the arrays that are live at each part of a step and use the count to understand when smaller microbatches or recomputation help.

## The decomposition

At a particular time $t$ in a training step, count the live allocations in four categories and add them. Peak memory is the largest of those totals:

```math
M_{\mathrm{peak}}=\max_t\left(
M_{\mathrm{states}}(t)+M_{\mathrm{activations}}(t)+
M_{\mathrm{temporary}}(t)+M_{\mathrm{runtime}}(t)\right).
```

For capacity planning, adding the peak of each category gives an upper estimate. Those separate peaks may occur at different times. Allocator reports also distinguish memory used by live tensors from memory reserved from the device, so state which quantity a measurement reports.

Model states are parameters, gradients, and optimizer states. They scale with the parameter count $P$ and are independent of batch size and sequence length. Activations are the tensors saved during the forward pass for use in the backward pass. They scale with microbatch size $b$, sequence length $s$, hidden size $h$, and depth $L$, and depend heavily on implementation choices such as fused attention, dropout, and recomputation. Temporary memory includes GEMM workspaces, attention scratch, communication buckets, and parameters gathered temporarily under sharding. Runtime memory includes the CUDA context, library handles, allocator metadata, and fragmentation. Only the first category is a function of $P$ alone.

**Units.** FP32 storage uses 4 bytes per scalar. TF32 is a compute precision for matrix operations on FP32-stored operands. FP16 and BF16 each use 2 bytes, FP8 uses 1 byte, and packed INT4 uses half a byte before scales or metadata. $10^{10}$ BF16 parameters occupy $2\times10^{10}$ bytes, which is 20 GB (decimal) or 18.6 GiB ($1\ \text{GiB}=2^{30}$ bytes). Vendor capacities are usually stated in GB, while `nvidia-smi` and PyTorch report MiB and GiB. An "80 GB" A100 has 80 GiB of physical memory, of which somewhat less is usable.

## Model states per parameter

**FP32 with SGD.** Weights take 4 bytes per parameter and gradients 4, for 8 bytes in total. **SGD with momentum** adds a 4-byte velocity, for 12. **Adam in FP32** stores the first moment $m$ and the second moment $v$, each 4 bytes, for 16 bytes per parameter. A 10B model therefore needs 160 GB of model state before a single activation is stored.

**Mixed precision with a master copy.** The standard recipe (Micikevicius et al., 2018) computes the forward and backward passes in FP16 or BF16 while the optimizer updates an FP32 master copy of the weights. The ZeRO paper's accounting (Rajbhandari et al., 2020) counts 2 bytes for the 16-bit weights, 2 for the 16-bit gradients, and 12 for the optimizer ($4$ master weights, $4$ for $m$, and $4$ for $v$). That makes **16 bytes per parameter**, the same as pure FP32 Adam. Mixed precision saves compute time and activation memory, not model-state memory. PyTorch's autocast keeps parameters in FP32 and casts them on the fly to 16-bit inside each autocast region. Its persistent state is therefore FP32 weights, FP32 gradients, and FP32 moments (16 bytes), plus transient 16-bit copies of weights. Some frameworks also keep FP32 gradient accumulation buffers in addition to 16-bit gradients, reaching 18 or 20 bytes. When asked "how many bytes per parameter", state the recipe first.

**Why the master copy and moments stay in FP32.** BF16 has 8 significand bits (7 stored), so the spacing of representable numbers near 1.0 is $2^{-7}\approx0.0078$. An Adam update of $10^{-4}$ applied to a weight of magnitude 1 in BF16 rounds to no change at all (round-to-nearest discards any increment below half the spacing). Thousands of such updates are lost and the model stops learning, an effect the laboratory demonstrates. FP32 has spacing $2^{-23}\approx1.2\times10^{-7}$ near 1 and keeps them. The second moment $v$ accumulates squared gradients that can be as small as $10^{-12}$ and spans many orders of magnitude, beyond FP16's range (its smallest normal number is $6\times10^{-5}$). BF16 has the range but too little precision for an exponential moving average with $\beta_2=0.999$, whose increments are a thousandth of the current value. Alternatives that keep 16-bit weights work by restoring the lost information. **Stochastic rounding** rounds up with probability proportional to the remainder, so updates are unbiased in expectation. **Kahan summation** carries the rounding error in a separate 16-bit compensation buffer.

**Smaller optimizer states.** 8-bit Adam (Dettmers et al., 2022) stores $m$ and $v$ with block-wise quantization (blocks of 2,048 values with their own scale, and a dynamic nonlinear quantization map), cutting optimizer state from 8 to about 2 bytes per parameter with little loss in quality. Adafactor (Shazeer and Stern, 2018) factors the second moment of an $n\times m$ matrix into row and column statistics, $O(n+m)$ instead of $O(nm)$, and can drop the first moment. Lion keeps only a momentum. SGD keeps one or none. The choice trades memory against the robustness that Adam's per-parameter scaling provides (Chapter 5).

| Recipe | Weights | Gradients | Optimizer | Bytes/param |
|---|---|---|---|---|
| FP32, SGD | 4 | 4 | 0 | 8 |
| FP32, SGD + momentum | 4 | 4 | 4 | 12 |
| FP32, Adam | 4 | 4 | 8 | 16 |
| Mixed (16-bit weights/grads, FP32 master + Adam) | 2 | 2 | 12 | 16 |
| Autocast (FP32 params, 16-bit compute), Adam | 4 | 4 | 8 | 16 (+ transient 16-bit copies) |
| Mixed with 8-bit Adam | 2 | 2 | 4 + 2 | 10 |
| Inference, BF16 weights only | 2 | 0 | 0 | 2 |

## Mixed precision

### Autocast

Automatic mixed precision runs each operation in the precision suited to it. Matrix multiplications and convolutions run in FP16 or BF16 on tensor cores. Reductions and numerically sensitive operations (softmax, log-softmax, layer norm statistics, losses, exponentials, and large sums) run in FP32. PyTorch's `torch.autocast` implements these per-operation lists. Inputs are cast at each operation's boundary, and casts are cached within the region, so each weight is cast once per forward pass. The gains are tensor-core throughput (on the RTX 3090, 71 TFLOP/s dense FP16 with FP32 accumulation against 35.6 TFLOP/s FP32), halved activation memory and memory traffic for saved 16-bit tensors, and faster communication of 16-bit gradients.

### Loss scaling for FP16

FP16's smallest normal number is $2^{-14}\approx6.1\times10^{-5}$, and its smallest subnormal is $2^{-24}\approx6\times10^{-8}$. Gradients of deep networks often fall below these and flush to zero. Loss scaling multiplies the loss by a factor $S$ before the backward pass, which multiplies every gradient by $S$ through linearity of differentiation and shifts gradients into the representable range. The gradients are then divided by $S$ (in FP32) before the optimizer step. **Dynamic loss scaling** starts with a large $S$ (for example $2^{16}$). If any gradient is infinite or NaN, it skips the step and halves $S$. After $N$ consecutive successful steps (for example 2,000), it doubles $S$. Skipped steps should be counted, because they are silent if not logged. Gradient clipping must be applied to the unscaled gradients (`scaler.unscale_` before clipping in PyTorch). BF16 has the same 8-bit exponent as FP32, so its range matches FP32, and it normally needs no loss scaling. That is the main reason BF16 replaced FP16 for training on hardware that supports it. Its cost is lower precision (8 bits against FP16's 11), which matters for accumulations and is why accumulation is done in FP32 inside GEMMs.

### FP8 training

Hopper and later GPUs support two FP8 formats. E4M3 has more precision and a maximum of 448. E5M2 has more range and a maximum of 57,344. A typical recipe uses E4M3 for weights and activations in the forward pass and E5M2 for gradients. Because FP8's range is so narrow, each tensor carries a scale factor. **Delayed scaling** chooses the scale from the history of absolute maxima in previous iterations. **Current scaling** computes it from the tensor itself at the cost of an extra reduction. Finer **block scaling** (a scale per block of 128 values, or the MX formats' per-32-element shared exponent) handles outliers better. Accumulation is in FP32, master weights stay in higher precision, and sensitive operations (normalization, softmax, the first and last layers, and often attention) stay in BF16. Transformer Engine implements these recipes, and DeepSeek-V3 reported FP8 training at scale with fine-grained block scaling. The gains are roughly double the tensor-core throughput of BF16 and halved activation storage for FP8-saved tensors. The risk is silent divergence from overflow or underflow, so the amax statistics should be monitored.

## Activation memory

### What the backward pass needs

For each operation, the backward pass needs certain forward quantities (Chapter 2). A linear layer $y=xW$ needs $x$ to compute $\nabla W=x^\top\nabla y$ (and $W$, which is already stored, for $\nabla x$). An elementwise nonlinearity needs its input, or its output when the derivative can be written in terms of it. Dropout needs its mask. Softmax needs its output. Layer normalization needs its input (or its normalized output) and per-row statistics. Additions need nothing. The total activation memory is the sum, over all operations, of the tensors saved for these purposes, kept alive from the forward pass until the corresponding backward step frees them.

### A Transformer layer, term by term

Korthikanti et al. (2022) counted the activations of a standard GPT layer with 16-bit storage. Here $s$ is the sequence length, $b$ the microbatch size, $h$ the hidden size, and $a$ the number of attention heads. The MLP has width $4h$, the attention is unfused, and there is dropout after the attention probabilities, after the attention output, and after the MLP. Byte counts follow, with one byte per element for dropout masks.

*Attention block.* The layer norm's output feeds the QKV projection: $2sbh$. The $QK^\top$ product needs $Q$ and $K$: $4sbh$. Softmax saves its output, $a$ heads of $s\times s$: $2as^2b$. Attention dropout saves its mask, $as^2b$, and its output, which feeds the product with $V$: $2as^2b$. That product also needs $V$: $2sbh$. The output projection needs its input: $2sbh$. The output dropout mask is $sbh$. The total is $11sbh+5as^2b$.

*MLP block.* The layer norm's output feeds the first linear layer: $2sbh$. The first linear layer's output feeds GELU: $8sbh$. GELU's output feeds the second linear layer: $8sbh$. The dropout mask is $sbh$. The total is $19sbh$.

*Layer norms.* Each of the two saves its input: $4sbh$.

Summing gives the activation memory per layer:

```math
M_{\text{act/layer}}=sbh\Big(34+\frac{5as}{h}\Big)\ \text{bytes}.
```

The $5as/h$ term is quadratic in sequence length and dominates for long contexts. With $s=4096$, $a=32$, and $h=4096$, it equals 160, against 34 for the linear terms. **Fused attention** (Chapter 39) removes it. FlashAttention saves only $Q$, $K$, $V$, the output, and the log-sum-exp per row, and regenerates dropout masks from the random seed. **Removing dropout**, as most LLM pretraining does, removes the mask terms. **Tensor parallelism** of degree $t$ with sequence parallelism divides every term by $t$ (Chapter 42), giving $sbh(34/t+5as/(ht))$. **Selective recomputation** recomputes only the attention core (the $5as^2b$ part), which is cheap in FLOPs relative to its memory.

These formulas are a model, not a measurement. Real implementations differ. SwiGLU MLPs have three projections with intermediate width about $\tfrac83h$. RMSNorm may save different tensors. Fused kernels save fewer tensors. Some frameworks keep FP32 copies for numerical safety. The autograd engine may save a tensor that is shared between two consumers once rather than twice. The formula is for estimating; the profiler is for knowing.

**Embeddings and logits.** The output layer produces $sbV$ logits. For a vocabulary of $V=128{,}000$ and $sb=8192$ tokens, these are 2.1 GB in BF16. A naive cross-entropy upcasts them to FP32 and saves the softmax, adding 8 GB or more. That can exceed all other activations of a moderately sized model, which is why chunked or fused cross-entropy (Chapter 39) matters.

### Worked example

A 7B-class model with $L=32$, $h=4096$, $a=32$, $s=4096$, $b=1$, and $V=32{,}000$ has the following budget. Model states with Adam and mixed precision come to $16\times6.7\times10^9\approx107$ GB. With unfused attention and dropout, activations per layer are $sbh(34+5as/h)=4096\cdot4096\cdot(34+160)\approx3.25$ GB, so 104 GB across 32 layers. With fused attention and no dropout, about $32sbh\approx0.54$ GB per layer, or 17 GB across 32 layers. One microbatch needs about 124 GB of states plus activations even with fused attention. The stated optimizer state alone exceeds the 80 GB device capacity. A smaller microbatch cannot make this configuration fit by itself. Change where states are stored or how much state training uses before tuning the activation budget. For activations alone, fused attention turns a quadratic problem into a linear one.

## Gradient accumulation

Gradient accumulation runs $k$ microbatches forward and backward before one optimizer step, summing gradients into the persistent gradient buffers. The effective batch is $k$ times the microbatch. Peak activation memory is that of one microbatch, because each microbatch's activations are freed by its backward pass. Model-state memory is unchanged, because gradients occupy the same buffers whatever $k$ is. Accumulation therefore cannot rescue a model whose states do not fit. It trades time (serial microbatches) for activation memory. With data parallelism, gradient synchronization should happen only on the last microbatch (DDP's `no_sync` context), otherwise communication is repeated $k$ times.

**Normalization with unequal token counts.** Suppose microbatches contain different numbers of non-padding tokens $n_1,\dots,n_k$. The full-batch objective is the mean over all tokens,

```math
\mathcal{L}=\frac{1}{\sum_jn_j}\sum_{j=1}^k\sum_{t\in\text{mb}_j}\ell_t .
```

If each microbatch instead computes its own mean loss and the results are averaged, the result is $\frac1k\sum_j\frac1{n_j}\sum_t\ell_t$. That weights a token in a short microbatch more heavily than one in a long microbatch, so it is a different objective whose gradient is not the full-batch gradient. The correct procedure sums token losses in each microbatch and divides by the total token count across all microbatches (and across data-parallel ranks, which requires an all-reduce of the counts). Equal $n_j$ makes the two weightings identical for all possible losses. With unequal counts the numerical losses can still happen to agree, but their weights differ. If $R$ equal-weight data-parallel ranks average gradients, each rank can backpropagate $R/N$ times its summed loss, where $N$ is the total unmasked token count across all ranks and microbatches. The rank average divides by $R$, leaving the target gradient $\nabla\sum_t\ell_t/N$. When $N=0$, skip the update because the token average is undefined. If a rank has no tokens but another rank does, it still has to participate in the gradient collective.

**Statistical effect.** Accumulation reproduces the gradient of a sum of separable per-example losses when the weights are held fixed and the loss and any random draws match. In floating-point arithmetic the summation order can change low-order bits. BatchNorm in training mode uses statistics from each microbatch, so splitting the batch changes the forward computation and can change the gradient. Learning rates tuned for one effective batch size need retuning for another.

**Zero versus None.** PyTorch's `optimizer.zero_grad(set_to_none=True)`, the default since 2.0, frees gradient tensors instead of filling them with zeros. That saves memory between steps and a memset kernel. It means "no gradient" differs from "zero gradient": optimizers skip parameters whose `.grad` is None, so a parameter unused in a step is not decayed by AdamW's weight decay in that step. With zeros it would be decayed, and its moments would be updated.

### Practice when splitting a batch changes its gradients

Four examples have scalar features 0, 0, 2 and 2. A batch-normalization layer in training mode subtracts the mean of its current batch and divides by the square root of that batch's variance plus a small positive constant. With all four examples in one batch, mean one and variance one give two negative and two positive standardized values. Put the two zeros in one microbatch and the two twos in another. Each microbatch has zero variance, so every centered value and every normalized output is zero. Summing both microbatch gradients cannot reproduce the full-batch result in general because the layer performed a different forward computation. This is separate from the correct token-count weighting. To verify accumulation, first use a model with no cross-example loss or normalization, then test the real model's stateful components explicitly.

## Activation checkpointing

Checkpointing (rematerialization) stores the inputs to selected segments of the network during the forward pass and discards the internal activations. During the backward pass, each segment's forward is recomputed from its stored input to regenerate the activations just before they are needed (Chen et al., 2016; Griewank and Walther's revolve algorithm for the optimal schedule).

**Choosing a segment length.** Consider $L$ identical layers. Let $A$ bytes be the saved internal activations of one layer, and $C$ bytes be the saved input of one checkpoint segment. If each segment has $k$ layers, there are about $L/k$ saved boundaries. During backwards recomputation, one segment can also have $k$ layers of internal activations live at once. Ignoring temporary workspaces and rounding to whole layers gives the estimate

```math
M(k)\approx \frac{LC}{k}+kA.
```

Differentiating gives $-LC/k^2+A$. It vanishes at $k=\sqrt{LC/A}$ and the second derivative $2LC/k^3$ is positive. Clamp the choice to the range $1\le k\le L$ and check nearby integer segment lengths. If $C=A$, this is the usual $\sqrt L$ segment length. If the boundary tensor is much cheaper than the full saved activations of a layer, shorter segments can use less memory. In this simple schedule each segment forward is repeated once. If an ordinary backward pass takes two forward-equivalents of work, one training step rises from three to four, about $`33\%`$ more compute. The measured time depends on how much of the step comes from communication, memory traffic, and other operations.

**Quick exercise.** Suppose $L=64$, the boundary per segment costs $C=2$ MiB, and the saved internal activations of a layer cost $A=8$ MiB. Compare $k=4$ and $k=8$.

**Solution.** With four layers per segment, the estimate is $(64/4)\cdot2+4\cdot8=64$ MiB. With eight it is $(64/8)\cdot2+8\cdot8=80$ MiB. The optimum of the continuous estimate is $\sqrt{64\cdot2/8}=4$ layers, so it already gives a whole segment size in this example.

**Selective checkpointing** recomputes only operations with a high memory-to-FLOP ratio (attention scores and softmax, elementwise activations) and keeps matrix-multiplication outputs. It recovers most of the memory savings for a few percent of extra compute. **Offloading** moves saved activations to CPU memory over PCIe during the forward pass and prefetches them for the backward pass. That works when the transfer can overlap compute.

**Correctness subtleties.** Backward must see the same saved quantities it would have seen without checkpointing. If a recomputed segment contains dropout, reuse the random draws that the original forward pass used. If it contains stateful layers, check which state changes are repeated. For example, take a BatchNorm running mean of zero, a batch mean of ten, and running update weight $0.1$. A single update gives $1$. Recomputing the update in backward gives $0.9\cdot1+0.1\cdot10=1.9$ even though there was only one training batch. Whether a checkpoint implementation executes the whole segment again can depend on its variant and early stopping. When testing a checkpointed implementation, compare parameter gradients and persistent buffers, and fix any state update that is repeated inadvertently. [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/main/utils/checkpoint.html).

Checkpointing reduces saved activations. Parameter and optimizer storage are determined separately by the chosen representation and sharding scheme.

## Temporary and runtime memory

**CUDA context and libraries.** Initializing CUDA takes a few hundred MiB per process for the context and kernel images, and cuBLAS, cuDNN, and NCCL allocate workspaces and communication buffers. This memory does not appear in `torch.cuda.memory_allocated()`, but it does appear in `nvidia-smi`.

**The caching allocator.** PyTorch does not return freed memory to the driver. It caches blocks for reuse, because `cudaMalloc` and `cudaFree` are slow and synchronizing. `memory_allocated` reports live tensors, and `memory_reserved` reports what the cache holds. Fragmentation arises when free cached blocks cannot satisfy a request of a different size. Variable sequence lengths are a common cause, because every step requests differently sized buffers. Remedies include `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (which grows segments through virtual-memory mapping), padding or bucketing sequence lengths, and avoiding `torch.cuda.empty_cache()` in the loop, which only releases cache and slows later allocations. `torch.cuda.memory_summary()` and the memory snapshot visualizer show which allocations are alive at the peak.

**Peak versus steady state.** Training can peak near the start of backward, when saved activations are still live, or at the first optimizer step, when Adam allocates its moments. Evaluation can peak at a different shape when a batch has longer sequences. A snapshot from the end of one training step can miss all three. For a diagnostic run, record live, reserved and peak bytes after synchronizing at each boundary. Also record the batch shape and whether gradients have been cleared.

| Boundary | What to check |
| --- | --- |
| Before forward | Model state, gradient buffers left from earlier steps, and reserved bytes |
| End of forward | Saved activations, logits, and peak allocation since the boundary |
| End of backward | Live gradients after some activations have been released |
| End of optimizer step | Newly allocated moments and temporary optimizer buffers |
| Evaluation at the longest supported shape | Logits, attention workspace or cache, measured separately from training |

For asynchronous or overlapped work, a synchronized diagnostic run can change how allocations overlap. Also measure the end-to-end peak without inserting phase barriers. Most in-place operations are allowed when no later operation needs the overwritten value. If an autograd operation saved that value and its version changes, backward can raise an error.

**Inference.** Exactly seven billion BF16 weights take $7\cdot10^9\cdot2=14$ billion bytes, or about 13.04 GiB. Inference also needs transient buffers and, for key–value cached attention, a cache. Let $L$ be the layer count, $h_{\mathrm{kv}}$ the key/value heads per layer, $d$ the coordinates per head, and $S$ the sum of cached token counts across requests. The cache contains $2Lh_{\mathrm{kv}}dS$ scalars. The factor of two counts keys and values. Multiply by bytes per scalar to get bytes. For one request with 8,192 tokens, 32 layers, 8 KV heads and 128 coordinates per head, BF16 gives $2\cdot32\cdot8\cdot128\cdot8192\cdot2=1{,}073{,}741{,}824$ bytes. That is exactly 1 GiB before allocator or page metadata.

## Preview: sharding model states

With $N_d$ data-parallel replicas, plain data parallelism replicates all 16 bytes per parameter on every device. ZeRO stage 1 shards the 12 bytes of optimizer states, giving $4+12/N_d$ bytes per parameter per device. Stage 2 also shards gradients, giving $2+14/N_d$. Stage 3 (FSDP) also shards parameters, giving $16/N_d$ plus temporarily gathered layers. Tensor parallelism shards the computation of each layer, so it divides both parameters and activations. ZeRO-3 divides storage, but each device still computes whole layers on gathered parameters. Chapter 41 derives the communication cost of each.

## Numerics of low-precision training

The sections above state the recipes; an expert is expected to explain why they work and when they fail. This part analyses the four numerical mechanisms behind them: the error of a low-precision inner product and the accumulator that controls it, the error of block-scaled formats as a function of block size and scale encoding, stochastic rounding and the random Hadamard transform, and dynamic loss scaling as a control loop. It then summarises what FP8 and FP4 training at scale reported in 2024–2026. The laboratory at the end of the next section emulates each format and accumulator in NumPy; it tests the arithmetic, not a GPU's implementation of it.

### The error of a low-precision inner product

In the standard model of floating-point arithmetic each operation is exact up to a relative error, $\mathrm{fl}(a+b)=(a+b)(1+\delta)$ with $|\delta|\le u$, where $u$ is the unit roundoff of the accumulator ($2^{-24}$ for FP32 with rounding to nearest). Summing $K$ products one after another gives (Higham, 2002, Chapter 3)

```math
|\hat s-s|\le\gamma_K\sum_{i=1}^K|a_ib_i|,\qquad\gamma_K=\frac{Ku}{1-Ku}.
```

The bound is linear in $K$ because each partial sum is rounded and each rounding error persists. It is pessimistic for random data: when the rounding errors are independent with mean zero they add like a random walk, and the error is of order $\sqrt Ku$ with high probability (Higham and Mary, 2019). Blocked summation, which sums blocks of $b$ terms and then sums the block results, has the bound $\gamma_{b+K/b}$, smallest at $b=\sqrt K$; a tensor core's internal adder tree and a kernel's split of $K$ into tiles are blocked summations of this kind.

The model assumes rounding to nearest in an accumulator of known precision. Two features of FP8 tensor cores break that assumption. The DeepSeek-V3 report describes the H800's FP8 path as aligning groups of 32 products to the largest exponent and keeping only the top 14 bits of each, with the running sum also held to about 14 bits, and truncating rather than rounding. A precision of 14 bits means $u\approx2^{-13}$, and truncation always rounds toward zero, so the errors no longer average out: each addition shrinks the partial sum by a fraction of a unit in its last place, and the shrinkage accumulates linearly in $K$ with a consistent sign. The report measures a maximum relative error of nearly 2% for $K=4096$. The fix it adopts, *promotion*, bounds the length of the low-precision chain: after $N_C=128$ products the tensor-core partial sum is added to an FP32 accumulator in registers on the CUDA cores, so the 14-bit chain never exceeds 128 terms and the FP32 sum of the $K/128$ partial results contributes negligible error. The same step is where the per-block dequantisation scales are applied (Chapter 39). Promotion costs CUDA-core instructions, which DeepSeek-V3 overlaps with the next tensor-core operation by alternating two warpgroups.

The laboratory emulates this mechanism: products of E4M3 values in groups of 32, aligned and truncated to 14 bits, with a 14-bit truncated running sum. Measured as the largest error divided by the largest output, the error is $4.1\times10^{-4}$ at $K=512$, $3.3\times10^{-3}$ at $K=4096$ and $1.2\times10^{-2}$ at $K=16{,}384$, growing roughly linearly in $K$, and the mean signed error is negative ($-2.7\times10^{-3}$ of the mean magnitude at $K=4096$), the signature of truncation bias. With promotion every 128 products the error is $1.0$ to $1.1\times10^{-4}$ at every $K$, and with FP32 accumulation it is below $2\times10^{-7}$. The emulation follows the report's description and measures a different statistic, so it reproduces the mechanism and its scaling, not the report's 2% figure.

### Block-scaled formats and the error they control

A block-scaled format stores $n$ elements $q_i$ in a narrow format and one scale $s$, and represents $x_i\approx sq_i$. Two quantities set the error. The first is the element format's relative precision near the top of its range: rounding to nearest with $m$ fraction bits has relative error at most $2^{-(m+1)}$, 6.25% for E4M3 ($m=3$) and 25% for E2M1 ($m=1$, whose values are $0,\pm0.5,\pm1,\pm1.5,\pm2,\pm3,\pm4,\pm6$). The second is the *crest factor* of the block, the ratio of its largest magnitude to its root mean square. The scale maps the block maximum near the top of the element range, so an element $c$ times smaller than the maximum sits $\log_2c$ binades lower, where an FP4 grid has few or no values: in E2M1 every element below a quarter of the step from 0 to the smallest nonzero value, about $1/24$ of the block maximum, rounds to zero. Heavy-tailed data have large crest factors, and smaller blocks have smaller ones, which is why block size matters most for heavy tails.

The scale's own encoding matters too. The MX formats (Rouhani et al., 2023) use a shared power-of-two scale (E8M0). The OCP specification sets its exponent to $\lfloor\log_2\max|x|\rfloor-e_{\max}$, where $e_{\max}$ is the exponent of the element format's largest normal value (2 for E2M1, 8 for E4M3), so the scaled maximum lies in $[2^{e_{\max}},2^{e_{\max}+1})$, which can exceed the largest representable element ($6<8$ for E2M1, $448<512$ for E4M3) and is then saturated. Mishra et al. (2025) round the scale up instead, $\lceil\log_2(\max|x|/x_{\max})\rceil$, so that nothing saturates, at the cost of using as little as half the element range; they attribute MXFP8 training problems under the OCP rule to the overflowing values and report MXFP8 runs matching BF16 with their rule. NVIDIA's NVFP4 uses blocks of 16 with an E4M3 scale, which has three fraction bits and therefore maps the block maximum to within about 6% of the top of the element range, and a second, per-tensor FP32 scale that brings the block scales into E4M3's range.

The laboratory quantises $2^{16}$ Gaussian and Student-$`t`$ (three degrees of freedom) values. With Gaussian data, per-tensor FP8 and MXFP8 both give 31.5 dB of signal-to-noise ratio, MXFP4 gives 18.8 dB with the OCP scale and 18.7 dB with the rounded-up scale, NVFP4 20.4 dB, and FP4 with blocks of 128 18.0 dB. With the heavy-tailed data the block size matters more: MXFP4 gives 17.0 and 16.4 dB, NVFP4 20.8 dB, and FP4 blocks of 128 only 13.7 dB. The two MX scale rules are within 1 dB on this aggregate measure, but they differ on the elements that matter most: the relative error of each block's largest element is 0.121 with the OCP rule and 0.098 with the rounded-up one on Gaussian data (0.113 and 0.089 on heavy tails), because the OCP rule saturates it. For gradients, whose few large entries carry much of the update, that is the more relevant number. Per-tensor FP8 does as well as MXFP8 on these synthetic data because E4M3 spans about 18 binades, more than their dynamic range; real activations with outlier channels are where per-tensor scaling fails (Q5 below), and that is what fine-grained scaling buys.

### Stochastic rounding and the random Hadamard transform

Stochastic rounding (SR) rounds $x$, lying between neighbouring representable values $\ell< x< h$, up to $h$ with probability $(x-\ell)/(h-\ell)$ and down otherwise. Its expectation is $\ell+(x-\ell)=x$, so it is unbiased, and its variance is $(x-\ell)(h-x)\le(h-\ell)^2/4$. Its mean squared error is the same $(x-\ell)(h-x)$, while rounding to nearest has error $\min(x-\ell,h-x)^2$, which is never larger. Stochastic rounding therefore trades mean squared error for the absence of bias, and the trade is worth it only where errors accumulate over many terms that should average out: gradient tensors, whose quantisation errors are summed into weight updates over many steps, and not forward activations and weights, whose errors enter one computation each. This is exactly what the NVFP4 study observed at 12B parameters: stochastic rounding on gradients was essential for convergence, while applying it to forward tensors was harmful (NVIDIA, 2025). The laboratory rounds 2.3 to the FP4 grid 200,000 times: the mean is 2.3016 and the variance 0.2106, against the predicted 0.21 and the bound 0.25, while rounding to nearest returns 2.0 every time.

For a dot product of two vectors quantised independently by stochastic rounding, the estimate is unbiased and its variance is a sum of terms proportional to the squared spacing of each operand's grid, and the spacing is proportional to the block's scale, that is, to its largest element. One outlier therefore inflates the variance of every product the block takes part in. Tseng et al. (2025) bound this variance by applying a random Hadamard transform (RHT) to the operands before quantisation: multiplying both by the same random orthogonal $H$ leaves the product unchanged, $(aH)(bH)^\top=ab^\top$, and spreads an outlier's energy over the whole block (Chapter 39's incoherent processing). In the laboratory, blocks of 32 Student-$`t`$ values with sparse large outliers have a mean crest factor of 3.17, and 2.27 after the transform, slightly below the 2.37 of Gaussian blocks; for FP4 stochastic-rounding dot products with one outlier channel of 20 times the typical magnitude, the estimator is unbiased in both cases (mean deviations of $+0.008$ and $-0.018$, within sampling noise) and the transform reduces its variance from 24.3 to 18.5. The gain in this emulation is modest; the NVFP4 study found the transform measurably helpful only for the weight-gradient GEMM at 12B scale and restricted it to that GEMM.

The NVFP4 recipe adds one more consistency argument worth knowing. The forward product uses $W$ with scaling blocks along its input dimension, and the input-gradient product uses $W^\top$, whose natural blocks run along the other dimension. With one-dimensional blocks the two quantised copies of $W$ differ, so the backward pass differentiates a different function from the one evaluated in the forward pass. Scaling $W$ in two-dimensional $16\times16$ tiles makes one quantised weight serve both products.

### Dynamic loss scaling as a control loop

Consider a model of loss scaling with a fixed maximum unscaled gradient $g>0$ and a simple overflow rule. A step is clean if $Sg\le M$, where $S$ is the loss scale and $M=65{,}504$ is the threshold used by this toy model. The scaler doubles $S$ after $N$ consecutive clean steps and halves it after one overflow. Let $S^\ast$ be the largest available power-of-two scale with $S^\ast g\le M$. After warm-up, the model takes $N$ clean steps at $S^\ast$, tries one step at $2S^\ast$, skips that step, and returns to $S^\ast$. There is one skip per $N+1$ attempted steps.

**Practice.** Set $g=1/4$ and $N=3$. The scale $2^{17}$ gives $Sg=32{,}768$. Doubling it gives $65{,}536$, above the toy threshold. Once the cycle starts, the attempted scales repeat $2^{17},2^{17},2^{17},2^{18}$. One attempt in four is skipped. Counting successful optimizer steps instead would give a different denominator.

Real training has varying gradients, scale factors and numerical operations. An overflow can arise in an intermediate, and a nonfinite value may already exist in the unscaled forward pass. A higher observed skip rate does not identify which case caused it. Track the scale, the first nonfinite tensor, and the unscaled gradient magnitudes around skipped updates. The simulation below isolates the control loop by comparing a constant gradient with log-normal fluctuations in its maximum.

### FP8 and FP4 training, 2024–2026

The following results are reported by their authors and were not reproduced here.

*FP8 at the trillion-token scale.* Fishman et al. (2024) trained with FP8 on up to 2 trillion tokens and found instabilities that shorter runs had not shown, which they traced to outlier amplification by the SwiGLU activation, arising late in training from an alignment of the weight vectors of SwiGLU's two input projections; their Smooth-SwiGLU rescaling removes it without changing the function, and they also quantised both Adam moments to FP8. DeepSeek-V3 trained a 671B-parameter mixture-of-experts model with FP8 GEMMs using 1×128 activation tiles and 128×128 weight blocks, scales computed online from each tile rather than from a history, E4M3 for all GEMM inputs, promotion to FP32 every 128 products, BF16 Adam moments, and FP32 master weights and gradients.

*Microscaling.* Mishra et al. (2025) report MXFP8 pretraining of models up to 8B parameters on up to 15 trillion tokens matching BF16, with E4M3 for all tensors and the rounded-up scale. Tseng et al. (2025) train GPT models up to 6.7B parameters with more than half of the training FLOPs in MXFP4, using stochastic rounding and the random Hadamard transform in the backward GEMMs. NVIDIA (2025) trained a 12B hybrid Mamba–Transformer on 10 trillion tokens in NVFP4, matching an FP8 baseline in loss and downstream accuracy, with the transform on weight-gradient inputs, two-dimensional weight scaling, stochastic rounding on gradients and the linear layers of the last blocks in BF16; their ablation found the last layers the most sensitive. Castro et al. (2025) propose Quartet, an end-to-end FP4 training method chosen by a low-precision scaling law.

*Scaling laws and design.* Kumar et al. (2024) model training in lower precision as reducing a model's effective parameter count, and find that post-training quantisation degrades a model more the more data it was trained on. Unit scaling (Blake et al., 2023) designs a model so that weights, activations and gradients have unit variance at initialisation, so that low-precision formats need fewer per-tensor scales; u-μP combines it with μP's hyperparameter transfer.

The common lesson is that low-precision training is an accounting problem: which tensors, which block shape, which scale encoding, which rounding mode, which accumulator, and which layers stay in higher precision. An answer that names only the format misses most of it.

## Memory theory in depth

### Activation memory of a modern decoder block

The term-by-term count of the activation section was for the 2022 GPT block. Count again for a block of 2024–2026 practice: RMSNorm, grouped-query attention with $a$ query heads and a key–value width $h_{\mathrm{kv}}$, a fused attention kernel, a SwiGLU MLP of width $f$, and no dropout. With $n=sb$ tokens and fused normalisation kernels, the saved tensors per layer are: the first norm's input and its per-token reciprocal RMS ($nh$ and $n$); the normalised input, shared by the three projections ($nh$); the attention kernel's $Q$ ($nh$), $K$ and $V$ ($2nh_{\mathrm{kv}}$), output ($nh$) and per-head log-sum-exp ($na$); the output projection's input, a contiguous copy of the attention output after the head transpose ($nh$); the second norm's input, statistics and output ($nh$, $n$, $nh$); the gate and up projections' outputs, which SiLU and the product need ($2nf$); SiLU's output ($nf$); and the down projection's input ($nf$). In elements,

```math
M_{\mathrm{act/layer}}=n\big(7h+2h_{\mathrm{kv}}+4f\big)+n(2+a),
```

the last term in FP32. For an 8B-class configuration ($h=4096$, $h_{\mathrm{kv}}=1024$, $f=14{,}336$, $a=32$) in BF16 this is 172 KiB per token per layer, against 136 KiB from the classic $34h$ bytes without the attention-score terms; the SwiGLU MLP's $4f$ is now the largest part. One sequence of 8,192 tokens needs 1.44 GB per layer and 46 GB for 32 layers, which is why such models train with per-layer checkpointing or tensor and context parallelism. The formula depends on implementation details and must be checked against the code: the laboratory builds this block in PyTorch with an attention function that saves what FlashAttention saves, counts the storages that autograd actually keeps with saved-tensor hooks, and finds 1,346,048 elements for a small configuration, which is the formula's 1,214,976 plus 131,072: PyTorch's composite RMSNorm also keeps its normalised input before the weight multiply, $nh$ for each of the two norms, which a fused kernel would recompute. The attention function passes a gradient check.

### Optimal checkpointing: the binomial schedule

The $\sqrt L$ schedule of the checkpointing section is not optimal. The exact problem is: a chain of $l$ steps must be reversed (its backward run in reverse order) with memory for $s$ checkpoints of the state between steps; what is the least number of forward step evaluations? If the first checkpoint is advanced $j$ steps and a new checkpoint stored there, the remaining $l-j$ steps must be reversed with $s-1$ free slots, after which the first $j$ steps are reversed with all $s$ slots again. The minimal count $F(l,s)$ therefore satisfies

```math
F(l,s)=\min_{1\le j< l}\big[j+F(l-j,s-1)+F(j,s)\big],\qquad F(1,s)=0.
```

Griewank (1992; Griewank and Walther, 2000) solved it in closed form. With $s$ checkpoints, a chain can be reversed with no step evaluated more than $r$ times if and only if its length is at most $\beta(s,r)=\binom{s+r}{s}$, and for $\beta(s,r-1)< l\le\beta(s,r)$ the minimal number of forward evaluations is

```math
F(l,s)=r\thinspace l-\binom{s+r}{s+1}.
```

The binomial growth has two consequences. Memory can fall to $O(\log l)$ checkpoints if each step is recomputed $O(\log l)$ times, and with $s\approx\sqrt{2l}$ checkpoints no step is recomputed more than once. The laboratory solves the recurrence by dynamic programming and confirms the closed form for every $l\le60$ and $s\le5$. A chain of 64 steps with 8 checkpoints needs 137 forward evaluations, 2.17 times the 63 of storing everything, with no step evaluated more than 3 times; with 3 checkpoints it needs 258 (4.10 times); a chain of 1,000 steps with 10 checkpoints needs 3,636 (3.64 times). Revolve, the algorithm that realises these schedules, is used for adjoint codes with long time loops. For Transformers the per-layer schedule is close enough in practice, because a layer's input is small relative to its internal activations and a second evaluation of each layer is acceptable. General computation graphs, with operations of different memory and time costs, need the integer-programming formulation of Checkmate (Jain et al., 2019). Selective recomputation is the knapsack version of the same trade: choose the tensors to recompute so as to free the most memory per recomputed FLOP, which is why the attention scores and elementwise activations, large in memory and cheap to recompute, are chosen first.

### When offloading can be hidden

Offloading moves saved activations to host memory during the forward pass and back for the backward pass. It is free only if each transfer fits under computation: for a layer whose saved activations are $A$ bytes and whose forward pass takes $t_{\mathrm{f}}$, the condition is $A/B_{\mathrm{link}}\le t_{\mathrm{f}}$, and likewise for the prefetch under the backward pass. For the 8B-class layer above with 8,192 tokens, $A=1.44$ GB takes 22.6 ms over a 64 GB/s link, while the layer's forward pass ($218\times10^6$ parameters, plus causal attention) takes about 10.3 ms at an assumed 400 TFLOP/s. Offloading all activations would therefore double the step time; offloading only part of them, or only the checkpointed layer inputs, can be hidden. The ratio is independent of the sequence length for the linear terms, since both $A$ and the projection FLOPs grow with $n$, so a faster GPU on the same link makes offloading harder to hide.

### Laboratory: low-precision numerics and memory

```python
# Low-precision numerics and memory theory: CPU emulations and exact counts. No GPU is used.
import math
import numpy as np
import torch
m40_rng = np.random.default_rng(4001)

# 1. Limited-precision accumulation (a model of the FP8 tensor-core behaviour described in the DeepSeek-V3 report):
#    products in groups of 32 are aligned to the group's largest exponent and truncated to p bits, and the running
#    sum is truncated to p bits; optionally the partial sum is promoted to an FP32 accumulator every 128 products.
def m40_trunc(x, p):
    m, e = np.frexp(x); return np.ldexp(np.trunc(m * 2.0 ** p) / 2.0 ** p, e)
def m40_dot_limited(a, b, p=14, promote=None):
    prods = a * b; acc = np.zeros(prods.shape[:-1]); total = np.zeros(prods.shape[:-1], np.float32)
    for g0 in range(0, prods.shape[-1], 32):
        g = prods[..., g0:g0 + 32]
        emax = np.frexp(np.abs(g).max(-1, keepdims=True))[1]
        q = np.trunc(g / 2.0 ** (emax - p)) * 2.0 ** (emax - p)      # keep the top p bits after alignment
        acc = m40_trunc(acc + q.sum(-1), p)
        if promote and (g0 + 32) % promote == 0:
            total = (total + acc.astype(np.float32)).astype(np.float32); acc = np.zeros_like(acc)
    return total.astype(np.float64) + acc
def m40_e4m3(x):
    return torch.tensor(x, dtype=torch.float32).to(torch.float8_e4m3fn).double().numpy()
for m40_K in (512, 4096, 16384):
    m40_A = m40_e4m3(m40_rng.standard_normal((64, m40_K))); m40_B = m40_e4m3(m40_rng.standard_normal((64, m40_K)))
    m40_ref = m40_A @ m40_B.T
    m40_lim = m40_dot_limited(m40_A[:, None, :], m40_B[None, :, :])
    m40_pro = m40_dot_limited(m40_A[:, None, :], m40_B[None, :, :], promote=128)
    m40_f32 = (m40_A.astype(np.float32) @ m40_B.T.astype(np.float32)).astype(np.float64)
    m40_err = lambda C: np.abs(C - m40_ref).max() / np.abs(m40_ref).max()
    print(f"1. K={m40_K:5d}: max error / max |C|: 14-bit accumulation {m40_err(m40_lim):.2e}, "
          f"with FP32 promotion every 128 {m40_err(m40_pro):.2e}, FP32 accumulation {m40_err(m40_f32):.2e}; "
          f"mean signed relative error, 14-bit {np.mean((m40_lim - m40_ref) * np.sign(m40_ref)) / np.abs(m40_ref).mean():+.2e}")

# 2. Block-scaled formats: quantisation SNR on Gaussian and heavy-tailed data.
m40_FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
def m40_round_grid(x, grid):                                  # round to nearest on a symmetric grid, saturating
    g = np.concatenate([-grid[::-1], grid]); idx = np.abs(x[..., None] - g).argmin(-1); return g[idx]
def m40_quant(x, fmt, block, scale="ceil"):
    xb = x.reshape(-1, block); amax = np.abs(xb).max(1, keepdims=True) + 1e-30
    elem_max = 448.0 if fmt == "e4m3" else 6.0
    if scale == "e4m3":                                        # NVFP4: per-block scale in E4M3, per-tensor FP32 scale
        t = np.abs(x).max() / (448.0 * 6.0)
        s = m40_e4m3(amax / elem_max / t) * t
    else:                                                      # E8M0 power-of-two scale, rounded up (ceil) or down (floor)
        emax_elem = 8 if fmt == "e4m3" else 2                    # exponent of the largest normal element: 448 = 1.75*2^8, 6 = 1.5*2^2
        s = 2.0 ** (np.ceil(np.log2(amax / elem_max)) if scale == "ceil" else np.floor(np.log2(amax)) - emax_elem)
    y = xb / s
    q = m40_e4m3(np.clip(y, -448, 448)) if fmt == "e4m3" else m40_round_grid(y, m40_FP4)
    return (q * s).reshape(x.shape)
m40_snr = lambda x, q: 10 * np.log10((x ** 2).sum() / ((x - q) ** 2).sum())
m40_data = {"Gaussian": m40_rng.standard_normal(2 ** 16), "Student-t(3)": m40_rng.standard_t(3, 2 ** 16)}
for m40_name, m40_x in m40_data.items():
    m40_rows = [("per-tensor FP8 E4M3", m40_quant(m40_x, "e4m3", m40_x.size, "ceil")),
                ("MXFP8 (E4M3, 32, E8M0 up)", m40_quant(m40_x, "e4m3", 32, "ceil")),
                ("MXFP4 (E2M1, 32, E8M0 down)", m40_quant(m40_x, "e2m1", 32, "floor")),
                ("MXFP4 (E2M1, 32, E8M0 up)", m40_quant(m40_x, "e2m1", 32, "ceil")),
                ("NVFP4 (E2M1, 16, E4M3 scale)", m40_quant(m40_x, "e2m1", 16, "e4m3")),
                ("FP4 E2M1, 128, E8M0 up", m40_quant(m40_x, "e2m1", 128, "ceil"))]
    print(f"2. {m40_name}: " + "; ".join(f"{n} {m40_snr(m40_x, q):.1f} dB" for n, q in m40_rows))
    m40_xb = m40_x.reshape(-1, 32); m40_im = np.abs(m40_xb).argmax(1); m40_r = np.arange(len(m40_xb))
    m40_maxerr = {c: np.mean(np.abs(m40_quant(m40_x, "e2m1", 32, c).reshape(-1, 32)[m40_r, m40_im] - m40_xb[m40_r, m40_im]) / np.abs(m40_xb[m40_r, m40_im]))
                  for c in ("floor", "ceil")}
    print(f"2. {m40_name}: MXFP4 relative error of each block's largest element: {m40_maxerr['floor']:.3f} with the OCP floor scale, "
          f"{m40_maxerr['ceil']:.3f} with the rounded-up scale")

# 3. Stochastic rounding: unbiased, variance at most spacing^2 / 4; a random Hadamard transform shrinks block maxima.
def m40_sr(x, grid, rng):
    g = np.concatenate([-grid[::-1], grid]); g = np.unique(g)
    i = np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2); lo, hi = g[i], g[i + 1]
    return np.where(rng.random(x.shape) < (x - lo) / (hi - lo), hi, lo)
m40_v = np.full(200000, 2.3)
m40_draw = m40_sr(m40_v, m40_FP4, m40_rng)
print(f"3. SR of 2.3 on the FP4 grid: mean {m40_draw.mean():.4f}, variance {m40_draw.var():.4f} "
      f"(theory (2.3-2)(3-2.3) = {0.3 * 0.7:.2f}, bound spacing^2/4 = 0.25); nearest rounding gives 2.0 (bias -0.3)")
def m40_rht(n, rng):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n) * rng.choice([-1.0, 1.0], n)[None, :]
m40_g = m40_rng.standard_t(3, (4096, 32)); m40_g[::97, 5] *= 30          # heavy tails plus sparse outliers
m40_H = m40_rht(32, m40_rng)
m40_crest = lambda x: np.mean(np.abs(x).max(1) / np.sqrt((x ** 2).mean(1)))
print(f"3. block of 32, max/RMS: {m40_crest(m40_g):.2f} raw, {m40_crest(m40_g @ m40_H):.2f} after RHT "
      f"(Gaussian reference {m40_crest(m40_rng.standard_normal((4096, 32))):.2f})")
def m40_fp4_sr_dot_var(a, b, rng, trials=200):                # variance of an SR-quantised dot product estimator
    sa = np.abs(a).max(-1, keepdims=True) / 6; sb = np.abs(b).max(-1, keepdims=True) / 6
    est = [((m40_sr(a / sa, m40_FP4, rng) * sa) * (m40_sr(b / sb, m40_FP4, rng) * sb)).sum(-1) for _ in range(trials)]
    est = np.array(est); return np.mean(est.mean(0) - (a * b).sum(-1)), est.var(0).mean()
m40_a, m40_b = m40_rng.standard_normal((256, 32)), m40_rng.standard_normal((256, 32)); m40_a[:, 7] = 20.0   # one outlier channel
m40_bias0, m40_var0 = m40_fp4_sr_dot_var(m40_a, m40_b, m40_rng)
m40_bias1, m40_var1 = m40_fp4_sr_dot_var(m40_a @ m40_H, m40_b @ m40_H, m40_rng)
print(f"3. SR FP4 dot products (block 32): mean bias {m40_bias0:+.3f} raw, {m40_bias1:+.3f} with RHT; "
      f"variance {m40_var0:.2f} raw, {m40_var1:.2f} with RHT (ratio {m40_var0 / m40_var1:.1f})")

# 4. Dynamic loss scaling as a control loop: halve on overflow, double after N clean steps.
def m40_scaler(N, steps=200000, sigma=0.0, rng=m40_rng):
    S, clean, skipped = 2.0 ** 16, 0, 0
    gmax = 2.0 ** -2 * np.exp(sigma * rng.standard_normal(steps))     # largest gradient magnitude per step
    for t in range(steps):
        if S * gmax[t] > 65504:
            S /= 2; clean = 0; skipped += 1
        else:
            clean += 1
            if clean == N: S *= 2; clean = 0
    return skipped / steps
for m40_N in (100, 1000, 2000):
    print(f"4. growth interval N={m40_N:4d}: skipped fraction {m40_scaler(m40_N):.5f} constant gradients "
          f"(theory 1/(N+1) = {1 / (m40_N + 1):.5f}), {m40_scaler(m40_N, sigma=0.5):.5f} with log-normal jitter sigma=0.5")

# 5. Activation memory of a modern decoder block, counted from the tensors autograd actually saves.
class M40Attn(torch.autograd.Function):
    """Causal GQA attention that saves what a FlashAttention kernel saves: q, k, v, the output and the log-sum-exp."""
    @staticmethod
    def forward(ctx, q, k, v):
        g = q.shape[1] // k.shape[1]; ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        s = q @ ke.transpose(-1, -2) / math.sqrt(q.shape[-1])
        s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), -math.inf)
        lse = torch.logsumexp(s, -1, keepdim=True); o = torch.exp(s - lse) @ ve
        ctx.save_for_backward(q, k, v, o, lse); return o
    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors; g = q.shape[1] // k.shape[1]
        ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1); sc = 1 / math.sqrt(q.shape[-1])
        s = (q @ ke.transpose(-1, -2) * sc).masked_fill(torch.ones(q.shape[2], k.shape[2], dtype=torch.bool).triu(1), -math.inf)
        p = torch.exp(s - lse)                                  # recomputed probabilities
        dv = p.transpose(-1, -2) @ do; dp = do @ ve.transpose(-1, -2)
        ds = p * (dp - (do * o).sum(-1, keepdim=True))
        dq = ds @ ke * sc; dk = ds.transpose(-1, -2) @ q * sc
        fold = lambda t: t.view(t.shape[0], k.shape[1], g, *t.shape[2:]).sum(2)   # sum over the query heads of a group
        return dq, fold(dk), fold(dv)
class M40Block(torch.nn.Module):
    def __init__(s, h, a, kv, f):
        super().__init__(); s.a, s.kv, s.dh = a, kv, h // a
        s.n1, s.n2 = torch.nn.RMSNorm(h), torch.nn.RMSNorm(h)
        s.wq, s.wk, s.wv = torch.nn.Linear(h, h, bias=False), torch.nn.Linear(h, kv * s.dh, bias=False), torch.nn.Linear(h, kv * s.dh, bias=False)
        s.wo = torch.nn.Linear(h, h, bias=False)
        s.wg, s.wu, s.wd = torch.nn.Linear(h, f, bias=False), torch.nn.Linear(h, f, bias=False), torch.nn.Linear(f, h, bias=False)
    def forward(s, x):
        B, T, H = x.shape; y = s.n1(x)
        q = s.wq(y).view(B, T, s.a, s.dh).transpose(1, 2)
        k = s.wk(y).view(B, T, s.kv, s.dh).transpose(1, 2); v = s.wv(y).view(B, T, s.kv, s.dh).transpose(1, 2)
        o = M40Attn.apply(q, k, v)
        x = x + s.wo(o.transpose(1, 2).reshape(B, T, H))
        z = s.n2(x)
        return x + s.wd(torch.nn.functional.silu(s.wg(z)) * s.wu(z))
def m40_saved_elements(model, x):
    seen = {}
    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if t.requires_grad is False and t.grad_fn is None and t.is_leaf and key[0] in {p.untyped_storage().data_ptr() for p in model.parameters()}:
            return t                                           # parameters are model state, not activations
        seen[key] = t.untyped_storage().nbytes() // t.element_size(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x).sum()
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    return sum(n for (ptr, _), n in seen.items() if ptr not in params and ptr != x.untyped_storage().data_ptr()) + x.numel()
m40_h, m40_a, m40_kv, m40_f, m40_B, m40_T = 256, 8, 2, 704, 2, 128
with torch.random.fork_rng():
    torch.manual_seed(4002)
    m40_blk = M40Block(m40_h, m40_a, m40_kv, m40_f)
    m40_x = torch.randn(m40_B, m40_T, m40_h, requires_grad=True)
m40_n = m40_B * m40_T; m40_hkv = m40_kv * m40_h // m40_a
m40_meas = m40_saved_elements(m40_blk, m40_x)
with torch.random.fork_rng():
    torch.manual_seed(4003)
    m40_qc, m40_kc, m40_vc = (torch.randn(1, h_, 6, 4, dtype=torch.float64, requires_grad=True) for h_ in (4, 2, 2))
m40_gc = torch.autograd.gradcheck(M40Attn.apply, (m40_qc, m40_kc, m40_vc))
m40_pred = m40_n * (7 * m40_h + 2 * m40_hkv + 4 * m40_f) + m40_n * (2 + m40_a)
print(f"5. saved activation elements for one block: measured {m40_meas:,}; formula with fused norms n(7h + 2h_kv + 4f) + n(2 + a) = {m40_pred:,}; "
      f"plus the normalised input each composite RMSNorm keeps, 2nh = {2 * m40_n * m40_h:,}: {m40_pred + 2 * m40_n * m40_h:,}; "
      f"attention function passes gradcheck: {m40_gc}")

# 6. Binomial checkpointing: dynamic programming for the minimal number of forward steps to reverse a chain
#    of l steps with s checkpoint slots, against Griewank's closed form.
from functools import lru_cache
@lru_cache(None)
def m40_F(l, s):
    if l <= 1: return 0
    if s == 0: return math.inf
    return min(j + m40_F(l - j, s - 1) + m40_F(j, s) for j in range(1, l))
def m40_beta(s, r): return math.comb(s + r, s)
def m40_closed(l, s):
    r = 0
    while m40_beta(s, r) < l: r += 1
    return r * l - m40_beta(s + 1, r - 1)
m40_ok = all(m40_F(l, s) == m40_closed(l, s) for s in range(1, 6) for l in range(2, 61))
print(f"6. DP equals the closed form r*l - C(s+r, s+1) for all l <= 60, s <= 5: {m40_ok}")
for m40_L, m40_s in ((21, 5), (64, 8), (64, 3), (1000, 10)):
    m40_r = 0
    while m40_beta(m40_s, m40_r) < m40_L: m40_r += 1
    m40_tot = m40_closed(m40_L, m40_s)
    print(f"6. chain of {m40_L:4d} steps, {m40_s:2d} checkpoint slots: {m40_tot} forward steps in the reversal "
          f"(unlimited memory: {m40_L - 1}), {m40_tot / (m40_L - 1):.2f} times as many; no step evaluated more than r={m40_r} times")

# 7. The formula at the scale of an 8B-class block (h=4096, h_kv=1024, f=14336, 32 heads, bf16), and offloading.
m40_hh, m40_hk, m40_ff, m40_aa, m40_s = 4096, 1024, 14336, 32, 8192
m40_tok = 2 * (7 * m40_hh + 2 * m40_hk + 4 * m40_ff) + 4 * (2 + m40_aa)          # bytes per token per layer
m40_layer = m40_tok * m40_s
m40_P = m40_hh * (m40_hh + 2 * m40_hk) + m40_hh * m40_hh + 3 * m40_hh * m40_ff
m40_fwd = (2 * m40_P * m40_s + 2 * m40_s * m40_s * m40_hh) / 400e12           # projections + causal attention at 400 TFLOP/s
print(f"7. {m40_tok / 1024:.0f} KiB per token per layer (classic 34h = {34 * m40_hh / 1024:.0f} KiB); one 8,192-token sequence: "
      f"{m40_layer / 1e9:.2f} GB per layer, {32 * m40_layer / 1e9:.0f} GB for 32 layers")
print(f"7. offloading one layer's activations over 64 GB/s: {m40_layer / 64e9 * 1e3:.1f} ms; its forward at 400 TFLOP/s: "
      f"{m40_fwd * 1e3:.1f} ms ({m40_P / 1e6:.0f}M parameters per layer)")
```

## Implementation laboratory

The following code, run on the RTX 3090, checks the model-state formula against the allocator, measures activation memory as a function of microbatch size with and without checkpointing, demonstrates BF16 update loss and the FP16 underflow that loss scaling fixes, and verifies the token-weighted accumulation rule.

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
# Runs only on a CUDA device; the measured results quoted below are from the RTX 3090 run.
if not torch.cuda.is_available():
    print("GPU laboratory skipped: no CUDA device")
else:
    torch.manual_seed(0); dev = "cuda"
    MiB = 2 ** 20

    class Block(nn.Module):
        def __init__(s, h, a):
            super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
            s.qkv, s.proj = nn.Linear(h, 3 * h), nn.Linear(h, h)
            s.fc1, s.fc2 = nn.Linear(h, 4 * h), nn.Linear(4 * h, h); s.a = a
        def forward(s, x):
            B, S, H = x.shape
            q, k, v = s.qkv(s.ln1(x)).view(B, S, 3, s.a, H // s.a).permute(2, 0, 3, 1, 4)
            x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, H))
            return x + s.fc2(F.gelu(s.fc1(s.ln2(x))))

    class Model(nn.Module):
        def __init__(s, L=8, h=1024, a=16, ckpt=False):
            super().__init__(); s.blocks = nn.ModuleList(Block(h, a) for _ in range(L)); s.ckpt = ckpt
        def forward(s, x):
            for blk in s.blocks:
                x = checkpoint(blk, x, use_reentrant=False) if s.ckpt else blk(x)
            return x

    # 1. Model states: FP32 weights + FP32 grads + Adam m, v = 16 bytes per parameter.
    model = Model().to(dev); P = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    base = torch.cuda.memory_allocated()
    x = torch.randn(1, 128, 1024, device=dev)
    model(x).float().pow(2).mean().backward(); opt.step()
    del x; torch.cuda.synchronize()
    print(f"P = {P / 1e6:.1f}M; allocated after step: {torch.cuda.memory_allocated() / P:.2f} bytes/param (predicted 16)")
    opt.zero_grad(set_to_none=True)
    print(f"after zero_grad(set_to_none=True): {torch.cuda.memory_allocated() / P:.2f} bytes/param (predicted 12)")

    # 2. Activation memory under BF16 autocast: linear in microbatch size; checkpointing per layer shrinks it.
    def act_mem(b, ckpt, S=1024):
        model.ckpt = ckpt; x = torch.randn(b, S, 1024, device=dev)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x)
        after_fwd = torch.cuda.memory_allocated() - before
        y.float().pow(2).mean().backward(); model.zero_grad(set_to_none=True)
        return after_fwd / MiB
    L, h, s = 8, 1024, 1024
    for b in (1, 2, 4):
        print(f"b={b}: saved activations {act_mem(b, False):7.1f} MiB (no ckpt), {act_mem(b, True):6.1f} MiB (ckpt per layer); "
              f"rough model 34*s*b*h*L = {34 * s * b * h * L / MiB:.0f} MiB")

    # 3. BF16 cannot hold small updates to weights of magnitude 1; FP32 can.
    w32, w16 = torch.ones(1000, device=dev), torch.ones(1000, device=dev, dtype=torch.bfloat16)
    for _ in range(1000):
        w32 -= 1e-4; w16 -= 1e-4
    print(f"after 1000 updates of -1e-4: fp32 weight {w32[0].item():.4f}, bf16 weight {w16[0].item():.4f} (exact 0.9000)")

    # 4. FP16 gradient underflow and loss scaling.
    g = torch.tensor([1e-8, 3e-6, 1e-3])
    print("fp16 without scaling:", g.half().tolist(), "| scaled by 2^16 then unscaled in fp32:", ((g * 2 ** 16).half().float() / 2 ** 16).tolist())

    # 5. Gradient accumulation with unequal token counts.
    torch.manual_seed(1)
    lin = nn.Linear(16, 50).to(dev)
    mbs = [(torch.randn(n, 16, device=dev), torch.randint(0, 50, (n,), device=dev)) for n in (7, 120, 33)]
    full_x, full_y = torch.cat([m[0] for m in mbs]), torch.cat([m[1] for m in mbs])
    lin.zero_grad(); F.cross_entropy(lin(full_x), full_y).backward(); g_full = lin.weight.grad.clone()
    lin.zero_grad()
    for xb, yb in mbs: (F.cross_entropy(lin(xb), yb) / len(mbs)).backward()          # mean of microbatch means
    g_wrong = lin.weight.grad.clone(); lin.zero_grad()
    ntok = sum(len(yb) for _, yb in mbs)
    for xb, yb in mbs: (F.cross_entropy(lin(xb), yb, reduction="sum") / ntok).backward()  # sum / total tokens
    g_right = lin.weight.grad.clone()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print(f"relative gradient error: mean of means {rel(g_wrong, g_full):.3f}, token-weighted {rel(g_right, g_full):.1e}")

    # 6. sqrt(L) segment checkpointing: memory in layer units L/k + k.
    import math
    for Ln in (16, 64, 256):
        k = round(math.sqrt(Ln)); print(f"L={Ln}: no ckpt {Ln}, segments of k={k}: {Ln / k + k:.0f} layer-activations")
```

**Measured results.** On the RTX 3090 with PyTorch 2.8 the script printed the following. For the 100.8M-parameter model, allocated memory after the first step was 16.18 bytes per parameter, falling to 12.17 after `zero_grad(set_to_none=True)` freed the gradients. The predictions are 16 and 12; the excess is the small input and loss tensors and allocator rounding. Saved activations at $s=1024$ were 481, 770, and 1,347 MiB for $b=1,2,4$. The increments are 289 MiB per sequence, against $34sbhL=272$ MiB from the formula. The model is approximate here: this block uses fused attention, no dropout, and BF16 autocast, which saves some FP32 tensors (the residual stream and layer-norm inputs). The intercept of about 192 MiB is not activation memory. It is autocast's cache of BF16 weight copies ($2\times100.8$ million bytes), which lives until the forward region ends and is part of the forward peak. With per-layer checkpointing, saved activations were 32, 64, and 128 MiB, exactly the 8 stored FP32 layer inputs of $4sbh$ bytes each. That is a 15-fold reduction at $b=1$ and a 10-fold reduction in the slope. After 1,000 updates of $-10^{-4}$, the FP32 weight reached 0.9000 while the BF16 weight stayed at 1.0000. Unscaled FP16 flushed a gradient of $10^{-8}$ to zero and stored $3\times10^{-6}$ as the subnormal $2.98\times10^{-6}$; scaling by $2^{16}$ preserved both. Averaging microbatch means with token counts 7, 120, and 33 gave a gradient with relative error 1.66 against the full-batch gradient, while token-weighted accumulation agreed to $1.3\times10^{-7}$.

### Check a skipped optimizer step and a recomputed forward pass

A loss scaler multiplies the loss before backward to keep small gradient values representable. It unscales the accumulated gradients before clipping. If any unscaled gradient is nonfinite, the scaler skips the optimizer step. For Adam that means the weights, moments and optimizer step counter all stay as they were. A training loop should track attempted batches and successful updates separately. The following test uses the CPU scaler to exercise this state transition. It can test the optimizer contract without measuring GPU overflow rates. [PyTorch, Automatic Mixed Precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

Checkpointing calls part of the forward computation again during backward. For dropout, preserving the random-number state produces the same mask on both calls. Train-mode BatchNorm also updates running statistics. Replaying a block containing BatchNorm can update its buffers twice, even if its gradient is otherwise correct. Freeze the running statistics, move that layer out of the replayed region, or choose a checkpoint strategy with an explicit state-update contract.

```python
import copy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

parameter = nn.Parameter(torch.tensor([2.0]))
optimizer = torch.optim.AdamW([parameter], lr=0.1)
scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=2)
scaler.scale(parameter.square().sum()).backward()
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
saved_weight = parameter.detach().clone()
saved_state = {key: value.clone() for key, value in optimizer.state[parameter].items()}
scaler.scale(parameter.square().sum()).backward()
parameter.grad.fill_(torch.inf)
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()
torch.testing.assert_close(parameter, saved_weight)
for key, value in saved_state.items():
    torch.testing.assert_close(optimizer.state[parameter][key], value)
assert scaler.get_scale() == 4.0

x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
dropout = nn.Dropout(p=0.25)

def gradient(use_checkpoint):
    torch.manual_seed(43)
    inputs = x.clone().requires_grad_()
    f = lambda samples: dropout(samples.square())
    output = checkpoint(f, inputs, use_reentrant=True, preserve_rng_state=True) if use_checkpoint else f(inputs)
    output.sum().backward()
    return output, inputs.grad

ordinary, ordinary_grad = gradient(False)
recomputed, recomputed_grad = gradient(True)
torch.testing.assert_close(ordinary, recomputed)
torch.testing.assert_close(ordinary_grad, recomputed_grad)

normal = nn.BatchNorm1d(4)
replayed = copy.deepcopy(normal)
normal(x.clone().requires_grad_()).square().sum().backward()
checkpoint(replayed, x.clone().requires_grad_(), use_reentrant=True).square().sum().backward()
assert normal.num_batches_tracked.item() == 1
assert replayed.num_batches_tracked.item() == 2
assert not torch.equal(normal.running_mean, replayed.running_mean)
```

## Interview questions with model answers

**"How much memory does training a 7B model with Adam need?"** Model states take about 16 bytes per parameter with mixed precision and FP32 master weights and moments, so about 112 GB for 7B. That is before activations, which depend on batch, sequence length, and whether attention is fused and layers are checkpointed. It does not fit on one 80 GB GPU without sharding, 8-bit optimizer states, or offloading.

**"Does mixed precision halve memory?"** It halves activation memory and communication volume for 16-bit tensors. It does not halve model-state memory in the standard recipe, because the FP32 master weights and Adam moments remain. The 16-bit weights and gradients add to them.

**"Why do we need loss scaling with FP16 but not BF16?"** FP16's exponent range is narrow, and small gradients underflow to zero. Scaling the loss shifts them into range. BF16 has FP32's exponent range.

**"Derive the activation memory of a Transformer layer."** Go through each operation and what its backward needs, as above, arriving at $sbh(34+5as/h)$ bytes for 16-bit storage with unfused attention and dropout. Then say what removes each term: fused attention, no dropout, sequence parallelism, and recomputation.

**"What does gradient accumulation save, and what does it not?"** It saves activation memory, because only one microbatch is alive at a time. It does not save model-state memory. It costs serial time, it requires normalizing by total tokens, and with DDP it requires skipping synchronization on the intermediate microbatches.

**"What is the cost of activation checkpointing?"** Per-layer checkpointing costs one extra forward pass, about a third more compute, and reduces activation memory to one layer input per layer plus one layer's internals. Segment checkpointing with $\sqrt L$ segments gives $O(\sqrt L)$ memory. Selective recomputation of attention recovers most of the savings for a few percent more compute.

**"Training fits in step one but OOMs in step two. Why?"** Adam's states are allocated during the first `step()`, so steady-state memory is reached only after it. Other causes are fragmentation from varying shapes and gradients kept alive by a reference such as a logged loss that was not detached.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Memory questions are the most common systems questions for model-training roles, usually as quick arithmetic followed by "and how would you make it fit?"

**Q1 (math). "How much memory does the model state of a 70B model need with mixed-precision Adam, and how is it divided under ZeRO-3 on 64 GPUs?"** With bfloat16 weights (2 bytes) and gradients (2 bytes), and float32 master weights, first moment, and second moment (12 bytes), the model state is 16 bytes per parameter: $70\times10^9\times16=1.12$ TB, before activations. Fully sharding all of it across 64 GPUs (ZeRO-3 or FSDP) leaves 17.5 GB per GPU, which fits on 80 GB devices with room for activations, temporary all-gathered layer weights, and communication buffers. ZeRO-1 (sharding optimizer states only) would leave each GPU holding the full bfloat16 weights and gradients, $4\times70\times10^9=280$ GB, which does not fit, so for this model full sharding or tensor and pipeline parallelism is required. The interviewer usually follows with the communication cost of ZeRO-3, about 1.5 times that of plain data parallelism (Chapter 41).

**Q2 (depth). "What do 8-bit optimizers save, and how do they avoid destroying Adam's statistics?"** Adam's two moments in float32 take 8 bytes per parameter; 8-bit Adam (Dettmers et al., 2022) stores them in 8 bits, about 2 bytes per parameter, saving 6 bytes, for a 7B model 42 GB. Naive 8-bit quantization of the moments fails because they span many orders of magnitude, and a few outliers would force a coarse grid for everything. The method uses block-wise quantization, splitting each tensor into blocks of 2,048 values with their own scale, so outliers affect only their block, and dynamic (non-linear) quantization grids that allocate more resolution to small magnitudes, together with keeping embedding layers' statistics more stable. The update is computed by dequantizing to float32, applying Adam, and requantizing. Reported results matched 32-bit Adam on the tested tasks; it is a standard choice when optimizer memory is the bottleneck, alongside sharding and offloading.

**Q3 (math). "Why is CPU offloading of the optimizer slow, and when is it worth it?"** Offloading keeps optimizer states (and possibly master weights) in host memory and runs the Adam step on the CPU, so each step must transfer gradients to the host and updated weights back. For a 7B model in bfloat16 that is $14$ GB each way; over PCIe 5.0 at about 64 GB/s nominal (less in practice) that is at least $0.22$ s per direction, plus a CPU Adam step over 7 billion parameters, which even with vectorized code takes on the order of a second. If a training step on the GPU takes a few seconds, overlapping transfers with the backward pass can hide much of this, but for fast steps offloading dominates. It is worth it when the alternative is not fitting at all, as in single-GPU fine-tuning of large models (ZeRO-Offload, ZeRO-Infinity), and not for large clusters, where sharding across GPUs is faster.

**Q4 (math). "Bfloat16 weights cannot absorb small updates. Show how stochastic rounding fixes that."** A weight near $1$ has spacing $2^{-7}=0.0078$ in bfloat16 (Chapter 6, Q2), so an update of $10^{-4}$ rounds to no change with round-to-nearest, every time, and the weight never moves. Stochastic rounding rounds a value $x$ lying between representable neighbours $a< x< b$ up to $b$ with probability $(x-a)/(b-a)$ and down otherwise, so the rounded value has expectation exactly $x$. Over many steps, small updates accumulate correctly in expectation: 1,000 updates of $10^{-4}$ move the weight by about $0.1$ on average, as they should, with some added noise. This allows training with bfloat16 master weights without a float32 copy, saving 4 bytes per parameter, and is supported in hardware on some accelerators and implemented in software in some optimizers; Kahan-compensated summation of updates is an alternative that keeps a small correction buffer instead of randomness.

**Q5 (depth). "How does FP8 training choose scaling factors?"** FP8 formats have very limited range (E4M3: maximum 448, Chapter 6, Q1), so each tensor is multiplied by a scale before casting so that its largest magnitude maps near the format's maximum. Per-tensor current scaling computes the absolute maximum of the tensor at each step, which costs an extra pass over the data before the cast. Delayed scaling, used in NVIDIA's Transformer Engine, predicts the scale from a history of absolute maxima over recent steps, avoiding the extra pass but risking overflow when values grow suddenly. Finer granularity, per block of 128 elements or per row, as in DeepSeek-V3's FP8 recipe and the MXFP8 microscaling format, handles outliers far better: in the laboratory, a tensor of values around $10^{-3}$ with a few outliers of $1000$ loses almost everything (mean relative error $0.97$ on the ordinary values) with one per-tensor scale, because the ordinary values fall below E4M3's smallest subnormal, while per-block scales of 128 elements reduce the error to $0.26$, all of it in the blocks that contain an outlier. Matrix multiplications accumulate in higher precision, and sensitive operations (normalization, softmax, the output layer, optimizer states, and often the first and last layers) stay in bfloat16 or float32. The interview point is that FP8 is a scaling and accounting problem, not just a cast.

**Q6 (debugging). "Training OOMs with 70 GB reported as reserved but only 50 GB allocated. Why?"** The difference between reserved and allocated memory is held by PyTorch's caching allocator in blocks that are free but fragmented: a new request needs a contiguous block larger than any free one, even though the total free memory is large. Fragmentation is worse with varying tensor sizes, for example variable sequence lengths, which create blocks of many sizes. Remedies are setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which lets segments grow and greatly reduces fragmentation; bucketing sequence lengths or padding to a few fixed sizes; avoiding unnecessary intermediate tensors; and, for diagnosis, `torch.cuda.memory_summary()` and the memory snapshot visualizer, which show which allocations are live at the peak. Calling `torch.cuda.empty_cache()` releases cached blocks to the driver but rarely helps within a single process, since the allocator would have reused them anyway.

**Q7 (depth). "Gradient accumulation gives the same gradient as a large batch. When does it not?"** For a loss that is an average over independent examples, accumulating micro-batch gradients, each scaled by the number of micro-batches, gives exactly the large-batch gradient. It differs when the loss is not separable across examples: batch normalization computes statistics per micro-batch, so its normalization and its gradient differ from a large batch's; contrastive losses with in-batch negatives (Chapter 25) see only the negatives within each micro-batch, which weakens them, unless embeddings are cached across micro-batches (gradient caching); and per-token loss normalization over variable-length sequences differs if each micro-batch is normalized by its own token count instead of the total across micro-batches, a subtle bug that was found in several popular training libraries in 2024 (in the laboratory's two micro-batches of 10 and 200 tokens, the two normalizations give $1.0095$ and $1.0050$). Accumulation also changes nothing about the number of optimizer steps per example seen, so a schedule tuned for the large batch transfers, while one tuned for the micro-batch does not.

**Q8 (math). "Why does an FP8 GEMM need FP32 promotion every 128 elements if the hardware already accumulates in a wider format?"** The worst-case error of summing $K$ terms in an accumulator with unit roundoff $u$ is $\gamma_K\approx Ku$ times the sum of magnitudes, and for random rounding errors it is of order $\sqrt Ku$. Both assume rounding to nearest. The DeepSeek-V3 report describes the H800's FP8 path as keeping only about 14 bits of the aligned products and of the running sum, with truncation, so $u\approx2^{-13}$ and the errors all shrink the partial sum: they add linearly in $K$ instead of averaging out. At $K=4096$ the report measured nearly 2% maximum relative error. Promotion limits the 14-bit chain to 128 products and adds each partial result to an FP32 accumulator on the CUDA cores, where the per-block scales are also applied; the error then no longer grows with $K$. In the chapter's emulation the error falls from $3.3\times10^{-3}$ of the largest output at $K=4096$ (and $1.2\times10^{-2}$ at 16,384) to about $1\times10^{-4}$ at every $K$. The cost is extra instructions on the CUDA cores, which DeepSeek-V3 overlaps with the next tensor-core operation.

**Q9 (depth). "Compare MXFP4 and NVFP4, and explain why the MXFP8 recipe rounds the scale up."** Both store E2M1 elements with a shared scale. MXFP4 uses blocks of 32 and a power-of-two (E8M0) scale; NVFP4 uses blocks of 16, an E4M3 scale and a per-tensor FP32 scale. The smaller block has a smaller crest factor, and the E4M3 scale places the block maximum within about 6% of the top of the element range instead of anywhere within a factor of two, so NVFP4 wastes less of FP4's tiny grid; in the chapter's emulation it gains about 2 dB on Gaussian data and 4 dB on heavy-tailed data. For power-of-two scales, the OCP specification's rule $\lfloor\log_2\max|x|\rfloor-e_{\max}$ can map the block maximum above the largest representable element, which is then saturated; rounding the scale up, $\lceil\log_2(\max|x|/x_{\max})\rceil$, never saturates but uses as little as half the range. The aggregate error of the two rules is similar, but the OCP rule distorts the largest element of each block most (relative error 0.121 against 0.098 in the emulation), and Mishra et al. attribute MXFP8 training problems to that overflow.

**Q10 (depth). "Why do FP4 training recipes use stochastic rounding for gradients but not for activations or weights?"** Stochastic rounding is unbiased, with variance $(x-\ell)(h-x)$, but its mean squared error is never smaller than that of rounding to nearest, $\min(x-\ell,h-x)^2$. For gradients the errors are summed over many steps into the weights, so a bias accumulates linearly while zero-mean noise averages out: unbiasedness is worth the extra variance. A forward activation or weight enters one computation, where only the size of the error matters, so rounding to nearest is better. The NVFP4 study found exactly this at 12B parameters: stochastic rounding on gradients was essential, on forward tensors harmful. The follow-up is the random Hadamard transform, which reduces the variance of stochastically rounded dot products by spreading block outliers, since the variance scales with the square of the block's scale.

**Q11 (math). "A model trains in FP16 with a dynamic loss scaler whose growth interval is 2,000 steps. How many steps does it skip, and when is a high skip rate a symptom of something else?"** With a constant largest gradient, the scale settles at the largest power of two that does not overflow, doubles after 2,000 clean steps, overflows once, and halves: one skipped step per 2,001, a rate of 0.05%. Gradient fluctuations change the rate somewhat (0.044% in the chapter's simulation with log-normal fluctuations of standard deviation 0.5). A rate far above $1/(N+1)$ means that the scale keeps falling, because the gradients themselves keep growing or contain infinities that no scale fixes; that is an instability to diagnose (Chapter 43), not a scaler setting to tune. The follow-ups are that skipped steps must be logged, that clipping must act on unscaled gradients, and that BF16 removes the problem.

**Q12 (math). "Estimate the activation memory per token of a Llama-style 8B block, and say which term dominates."** With fused attention, fused RMSNorm and no dropout, the saved tensors are seven $h$-wide tensors (the two norm inputs and outputs, $Q$, the attention output and the output projection's input), $K$ and $V$ of width $h_{\mathrm{kv}}$ each, and four $f$-wide tensors of the SwiGLU MLP (gate and up outputs, SiLU output, product), plus a few FP32 scalars per token. With $h=4096$, $h_{\mathrm{kv}}=1024$ and $f=14{,}336$ in BF16 that is 172 KiB per token per layer, of which the MLP's $4f$ is two thirds. An 8,192-token sequence then needs 1.44 GB per layer. The answer should state the assumptions, mention that composite kernels save more (PyTorch's unfused RMSNorm keeps its normalised input as well), and propose a measurement with saved-tensor hooks or the memory snapshot.

**Q13 (math). "Is checkpointing every $\sqrt L$ layers optimal?"** No. Reversing a chain of $l$ steps with $s$ checkpoint slots is a dynamic program, and Griewank's binomial solution shows that with $s$ checkpoints a chain of up to $\binom{s+r}{s}$ steps can be reversed with no step evaluated more than $r$ times, with minimal total work $rl-\binom{s+r}{s+1}$ forward steps. With $r=2$ (one recomputation) about $\sqrt{2l}$ checkpoints suffice, slightly better than the $2\sqrt l$ of the segment scheme, and with $r$ of order $\log l$ the memory falls to $O(\log l)$. For a 64-layer chain, 8 checkpoints need 137 forward evaluations (2.17 times the unlimited-memory 63) and 3 checkpoints 258. Transformers use per-layer checkpoints because a layer's input is small and one recomputation is affordable; heterogeneous graphs need Checkmate's integer program, and selective recomputation is a knapsack over memory saved per recomputed FLOP.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0); torch.manual_seed(0)   # seeded here so the checks are reproducible without the GPU block

# Q1: model-state memory.
P = 70e9; print(f"Q1 total {P * 16 / 1e12:.2f} TB, per GPU with ZeRO-3 on 64: {P * 16 / 64 / 1e9:.1f} GB, ZeRO-1 replicated weights+grads {P * 4 / 1e9:.0f} GB")

# Q2: 8-bit optimizer savings for 7B.
print(f"Q2 savings for 7B: {7e9 * 6 / 1e9:.0f} GB")

# Q3: offload transfer time.
print(f"Q3 7B bf16 weights {7e9 * 2 / 1e9:.0f} GB, PCIe at 64 GB/s: {7e9 * 2 / 64e9:.2f} s per direction")

# Q4: round-to-nearest loses small updates; stochastic rounding preserves them in expectation.
def to_bf16_stochastic(x):
    xi = x.float().view(torch.int32); noise = torch.randint(0, 1 << 16, xi.shape, dtype=torch.int32)
    return ((xi + noise) & ~0xFFFF).view(torch.float32).bfloat16()
w_rn = torch.ones(10000, dtype=torch.bfloat16); w_sr = torch.ones(10000, dtype=torch.bfloat16)
for _ in range(1000):
    w_rn = (w_rn.float() + 1e-4).bfloat16(); w_sr = to_bf16_stochastic(w_sr.float() + 1e-4)
print("Q4 after 1000 updates of 1e-4: round-to-nearest mean", w_rn.float().mean().item(), " stochastic mean", round(w_sr.float().mean().item(), 4), " target 1.1")

# Q5: per-tensor vs per-block scaling error for FP8 E4M3 on a tensor with outliers.
if hasattr(torch, 'float8_e4m3fn'):
    x = torch.randn(4096) * 1e-3; x[::512] = 1000.0   # outliers 10^6 times larger than typical values
    def fp8_roundtrip(t, block):
        out = torch.empty_like(t)
        for i in range(0, t.numel(), block):
            b = t[i:i + block]; s = 448.0 / b.abs().max(); out[i:i + block] = (b * s).to(torch.float8_e4m3fn).float() / s
        return out
    small = x.abs() < 1
    for block in (4096, 128):
        err = (fp8_roundtrip(x, block) - x)[small].abs().mean() / x[small].abs().mean()
        print(f"Q5 FP8 block size {block}: mean relative error on non-outlier values {err:.3f}")

# Q7: per-micro-batch token normalization differs from global normalization with variable lengths.
lens = [10, 200]; losses = [torch.full((L,), 1.0 + 0.01 * i) for i, L in enumerate(lens)]   # per-token losses
glob = torch.cat(losses).sum() / sum(lens); per_mb = sum(l.mean() for l in losses) / len(losses)
print(f"Q7 global token mean {glob.item():.5f} vs average of micro-batch means {per_mb.item():.5f}")
```

## Exercises

**Exercise 40.1.** Compute the model-state memory per GPU for a 70B model trained with mixed-precision Adam under ZeRO-3 on 64 GPUs.

*Solution.* $16\times70\times10^9/64=17.5$ GB per GPU, plus temporarily gathered parameters for the layers in flight.

**Exercise 40.2.** For $s=8192$, $b=1$, $h=8192$, and $a=64$, compare the two terms of $sbh(34+5as/h)$.

*Solution.* $5as/h=5\cdot64\cdot8192/8192=320$, against 34. The quadratic attention term is nearly 90% of the total, about 17.6 GB per layer of a total of 19.5 GB. Fused attention removes it.

**Exercise 40.3.** Show that averaging per-microbatch mean losses gives the full-batch gradient if and only if all microbatches have equal token counts (assuming the per-token gradients are generic).

*Solution.* The averaged objective weights token $t$ in microbatch $j$ by $1/(kn_j)$, while the full objective weights it by $1/\sum n$. These agree for all tokens if and only if $kn_j=\sum n$ for all $j$, that is, if all $n_j$ are equal. For generic gradients, different weights produce different sums.

**Exercise 40.4.** A BF16 weight equals 4.0. What is the smallest update that changes it?

*Solution.* The spacing of BF16 numbers in $[4,8)$ is $4\cdot2^{-7}=2^{-5}=0.03125$. Round to nearest changes the value only for decrements larger than half a spacing, $0.0156$. Smaller updates are lost unless they are accumulated in higher precision or rounded stochastically. (Near 4.0, a decrement crosses into $[2,4)$, where the spacing is $2^{-6}$. The threshold for decrements is therefore $2^{-7}\approx0.0078$, and for increments $2^{-6}$.)

**Exercise 40.5.** With per-layer checkpointing and BF16, what activation memory remains for the 7B example?

*Solution.* There are 32 stored layer inputs of $2sbh=32$ MiB each, about 1 GiB, plus one layer's internal activations during recomputation, about 0.5 GiB with fused attention, plus logits. The total is under 3 GiB, against 17 GB without checkpointing.

**Exercise 40.6.** Using $\gamma_K\approx Ku$, bound the relative error of an FP32-accumulated dot product of length $K=16{,}384$ with positive terms, and compare it with the typical $\sqrt Ku$.

*Solution.* $Ku=16{,}384\times2^{-24}\approx9.8\times10^{-4}$; $\sqrt Ku=128\times6\times10^{-8}\approx7.6\times10^{-6}$. The laboratory's FP32 accumulation, $1.7\times10^{-7}$ of the largest output, is below both because its terms have random signs and the tensor-style summation is partly blocked.

**Exercise 40.7.** A block of 32 values has maximum magnitude 5.0. Give the MXFP4 scale under the OCP rule and under the rounded-up rule, and the representation of the value 5.0 under each.

*Solution.* OCP: $\lfloor\log_25\rfloor-2=0$, scale 1, and 5.0 is rounded on the grid to 4 or 6 (it is the midpoint; ties to even give 4), an error of 1.0. Rounded up: $\lceil\log_2(5/6)\rceil=0$, also scale 1, so the two rules agree here. For a maximum of 7.0 the OCP scale is still 1 and 7.0 saturates to 6, while the rounded-up rule chooses $\lceil\log_2(7/6)\rceil=1$, scale 2, and represents 7.0 as $2\times3=6$ or $2\times4=8$, error 1.0 either way, without saturation.

**Exercise 40.8.** Show that stochastic rounding's mean squared error is at least that of rounding to nearest.

*Solution.* With $d=x-\ell$ and $\Delta=h-\ell$, stochastic rounding has mean squared error $\frac d\Delta(\Delta-d)^2+\frac{\Delta-d}\Delta d^2=d(\Delta-d)$. Rounding to nearest has error $\min(d,\Delta-d)^2$. If $d\le\Delta/2$, then $d(\Delta-d)\ge d\cdot d$; otherwise $d(\Delta-d)\ge(\Delta-d)^2$. Equality holds only when $x$ is representable.

**Exercise 40.9.** With $s=4$ checkpoint slots, what is the longest chain that can be reversed with each step evaluated at most three times, and how many forward evaluations does a chain of that length need?

*Solution.* $\beta(4,3)=\binom73=35$ steps. The work is $3\times35-\binom75=105-21=84$ forward evaluations, against 34 with unlimited memory.

**Exercise 40.10.** A layer saves 0.6 GB of activations per microbatch and its forward pass takes 4 ms. Can offloading over a 50 GB/s link be hidden, and what fraction of the activations can be?

*Solution.* Moving 0.6 GB takes 12 ms, three times the forward time, so not all of it. About $4/12$, one third of the activations (for example the checkpointed layer input and some of the MLP tensors), can be offloaded under the forward pass, assuming the transfers overlap perfectly and the link is not shared.

## Fundamentals and follow-up

### Activation checkpointing

**Fundamentals.** An activation consumes 10 MiB per layer. Four such activations coexist. How much storage do these four objects require?

**Follow-up.** A backward pass can reconstruct two of those activations by rerunning their forward operations. How much persistent activation storage is saved, and what must be handled if one operation uses dropout?

### Worked solutions

**Fundamentals.** They occupy $4\cdot10=40$ MiB. This count excludes parameters, gradients, temporaries and allocator overhead.

**Follow-up.** Omitting two checkpoints saves 20 MiB of retained storage. The recomputation must reproduce the relevant forward values, including the dropout mask. Save and restore the necessary random-number state or use a deterministic keyed generator so the backward pass differentiates the computation that produced the loss.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Micikevicius et al., "Mixed precision training" (ICLR 2018), introduces master weights and loss scaling. Rajbhandari et al., "ZeRO" (SC 2020), gives the 16-bytes-per-parameter accounting and the sharding stages. Korthikanti et al., "Reducing activation recomputation in large Transformer models" (MLSys 2023), derives the activation formula and selective recomputation. Chen et al., "Training deep nets with sublinear memory cost" (2016), and Griewank and Walther, *Evaluating Derivatives*, cover checkpointing. Dettmers et al., "8-bit optimizers via block-wise quantization" (ICLR 2022), and Shazeer and Stern, "Adafactor" (2018), cover compact optimizer states. Micikevicius et al., "FP8 formats for deep learning" (2022), and the DeepSeek-V3 technical report (2024) cover FP8 training. For the GPU memory hierarchy behind these numbers, see Chapter 38 and [D2L](source:B02), Chapter 13. For optimizers, see Chapter 5 and [Algorithms for Optimization](source:B06). For the theory parts: Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed., 2002), Chapter 3, and Higham and Mary, "A new approach to probabilistic rounding error analysis" (SIAM J. Sci. Comput., 2019); the DeepSeek-V3 report on FP8 accumulation and promotion ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)); Rouhani et al., "Microscaling data formats for deep learning" ([arXiv:2310.10537](https://arxiv.org/abs/2310.10537)); Mishra et al., "Recipes for pre-training LLMs with MXFP8" ([arXiv:2506.08027](https://arxiv.org/abs/2506.08027)); Tseng et al., "Training LLMs with MXFP4" ([arXiv:2502.20586](https://arxiv.org/abs/2502.20586)); NVIDIA, "Pretraining large language models with NVFP4" ([arXiv:2509.25149](https://arxiv.org/abs/2509.25149)); Castro et al., "Quartet" ([arXiv:2505.14669](https://arxiv.org/abs/2505.14669)); Fishman et al., "Scaling FP8 training to trillion-token LLMs" ([arXiv:2409.12517](https://arxiv.org/abs/2409.12517)); Kumar et al., "Scaling laws for precision" ([arXiv:2411.04330](https://arxiv.org/abs/2411.04330)); Blake et al., "Unit scaling" ([arXiv:2303.11257](https://arxiv.org/abs/2303.11257)) and "u-μP" ([arXiv:2407.17465](https://arxiv.org/abs/2407.17465)); Croci et al., "Stochastic rounding: implementation, error analysis and applications" (Royal Society Open Science, 2022); Griewank, "Achieving logarithmic growth of temporal and spatial complexity in reverse automatic differentiation" (Optimization Methods and Software, 1992) and Griewank and Walther, "Algorithm 799: revolve" (ACM TOMS, 2000); Jain et al., "Checkmate" ([arXiv:1910.02653](https://arxiv.org/abs/1910.02653)).
