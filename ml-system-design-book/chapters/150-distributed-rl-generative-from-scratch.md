# Distributed training, reinforcement learning and generative models from scratch

Start with a training step small enough to check on one device. What should happen when you split its examples, its layers, or even one matrix across several devices? The answers depend on which results can be added together, which have to be shared, and when each device needs them. These details explain both why a parallel implementation can change the update and why an implementation that gives the right update can still be slow.

The second half uses the same approach on learning from experience and generating samples. We will turn a recorded transition into a Q-learning update, calculate a policy gradient on a two-step task, and follow the noise in a diffusion model from the first forward step to the reverse sampler. The examples also show what can go wrong with stale gradients, simultaneous updates in a GAN, and sampling variables one at a time.

Run the Python blocks in order. The first block sets the random seeds and imports NumPy and PyTorch. Where an example trains a model, compare the result with the property checked by the assertions, since floating-point operations can differ between environments.

```python
import math
import numpy as np
import torch
torch.manual_seed(150); rng = np.random.default_rng(150)
```

## Data parallelism and gradient accumulation

In **data parallelism**, each worker keeps a copy of the model at the same parameters and receives a different slice of the data. A **gradient** is the derivative of the loss with respect to the parameters. A collective operation called an **all-reduce** combines a tensor across workers and gives the result back to every worker. If it sums the tensors, each worker can divide the result by the worker count to obtain their mean.

Let $P$ be the number of workers, $B$ the total number of training examples in a step, and $g_j$ the gradient for example $j$ at the current parameters. Suppose worker $i$ holds the examples in $S_i$, exactly $B/P$ of them. Its local mean gradient is $g^{(i)}=(P/B)\sum_{j\in S_i}g_j$. Adding these local means and dividing by $P$ gives

```math
\frac{1}{P}\sum_{i=1}^{P}g^{(i)}
=\frac{1}{P}\sum_{i=1}^{P}\frac{P}{B}\sum_{j\in S_i}g_j
=\frac{1}{B}\sum_{j=1}^{B}g_j.
```

Each example contributes once, with weight $1/B$. **Gradient accumulation** splits the same computation across time. Divide a batch into smaller pieces called *micro-batches*, accumulate their gradient sums, divide by the total number of examples, and update the parameters once after all pieces have been processed. Taking an optimiser step between pieces changes the point at which the later gradients are evaluated.

For a loss defined per valid token, count valid tokens instead of sequences. If worker $i$ has $n_i$ valid tokens, its local token mean must get weight $n_i/\sum_j n_j$. An unweighted average gives a worker with 3 valid tokens the same influence as one with 200. This equivalence also assumes that the loss for an example is computed the same way after splitting. Batch normalisation, for instance, uses statistics from the examples processed together. Computing those statistics independently on each worker can change the loss and gradient even if the final averaging is correct.

```python
X = rng.normal(size=(64, 5)); y = rng.normal(size=64); w = rng.normal(size=5)
grad = lambda Xs, ys: Xs.T @ (Xs @ w - ys) / len(ys)                       # gradient of the mean squared error / 2
full = grad(X, y)
shards = np.array_split(np.arange(64), 4)
assert np.allclose(np.mean([grad(X[s], y[s]) for s in shards], 0), full)     # equal shards: average of means is right
# Variable token counts: per-worker means must be weighted by tokens.
tok_losses = [rng.random(n) for n in (10, 200, 35, 3)]
true_mean = np.concatenate(tok_losses).mean()
naive = np.mean([t.mean() for t in tok_losses])
weighted = sum(t.sum() for t in tok_losses) / sum(len(t) for t in tok_losses)
assert abs(weighted - true_mean) < 1e-12 and abs(naive - true_mean) > 1e-3
print("data parallel ok; naive per-worker averaging error %.4f" % abs(naive - true_mean))
```

### Testing data-parallel code without a cluster

Most bugs in data-parallel code can be found on one machine, by simulating the ranks in one process and comparing with the single-process computation on the same data, because the identity "mean of shard means equals the global mean" (with equal shards, or with token counts reduced as above) must hold exactly in real arithmetic. Two classes of discrepancy remain, and a test must tell them apart. The first is a semantic bug, which shows up as a difference far above rounding. The classic one is clipping before the reduction: global-norm clipping is defined on the norm of the *global* gradient, but clipping each rank's local gradient and then averaging can produce a different vector once local clipping changes any rank contribution. Since local gradients are noisier than their average, their norms are larger, so clipping before the reduction clips far more often than intended. In the laboratory, eight simulated ranks clipping at norm 1 before the all-reduce produce an update of norm 0.818 instead of 1.000, with cosine 0.9988 to the correct direction, while reducing first and then clipping reproduces the single-process result exactly.

The second class is floating-point non-associativity. Summation in a different order gives a different rounding, so a reduction over a different number of ranks, a different ring order or a different bucketing changes the last bits, and in float32 the change is about $10^{-7}$ relative per sum. In the laboratory the float32 sum of a million standard normal values is 839.985413, 839.985229, 839.985535 and 839.985291 when computed in 1, 2, 8 and 64 shards, against 839.985484 in float64. Such differences are not bugs, but they can grow through training, which is why bitwise reproducibility across different parallel layouts is not a reasonable test; reproducibility with a fixed layout and deterministic kernels is. Tests therefore compare with tolerances set from the precision and the number of summed terms, and they compare semantics (the gradient of a known loss, the parameters after one step) rather than loss curves over thousands of steps.

```python
# Testing data-parallel code in one process: clipping placement and reduction order.
dt_r = np.random.default_rng(1501)
dt_X = dt_r.normal(size=(256, 20)); dt_y = dt_r.normal(size=256); dt_w = dt_r.normal(size=20) * 3
dt_grad = lambda Xs, ys: Xs.T @ (Xs @ dt_w - ys) / len(ys)
dt_shards = np.array_split(np.arange(256), 8)
def dt_clip(g, c):
    if c < 0:
        raise ValueError("the clip threshold must be nonnegative")
    norm = np.linalg.norm(g)
    if norm <= c:
        return g
    return g * (c / norm)

with np.errstate(divide="raise", invalid="raise"):
    assert np.array_equal(dt_clip(np.zeros(3), 0.0), np.zeros(3))
dt_global = dt_clip(np.mean([dt_grad(dt_X[s], dt_y[s]) for s in dt_shards], 0), 1.0)          # reduce, then clip
dt_local = np.mean([dt_clip(dt_grad(dt_X[s], dt_y[s]), 1.0) for s in dt_shards], 0)           # clip, then reduce (bug)
dt_single = dt_clip(dt_grad(dt_X, dt_y), 1.0)
dt_cos = dt_local @ dt_single / np.linalg.norm(dt_local) / np.linalg.norm(dt_single)
assert np.allclose(dt_global, dt_single) and np.linalg.norm(dt_local - dt_single) > 0.01
dt_vals = dt_r.normal(size=1_000_000).astype(np.float32)
dt_sums = {P: np.float32(sum(np.float32(s.sum(dtype=np.float32)) for s in np.array_split(dt_vals, P))) for P in (1, 2, 8, 64)}
dt_exact = dt_vals.astype(np.float64).sum()
print("clip after reduction equals single-process clipping; clip before reduction: norm %.3f vs %.3f, cosine %.4f; "
      "float32 sum of 1e6 values with 1, 2, 8, 64 shards: %s (float64 %.6f)"
      % (np.linalg.norm(dt_local), np.linalg.norm(dt_single), dt_cos, ", ".join("%.6f" % v for v in dt_sums.values()), dt_exact))
```

### Practice when one rank has fewer training tokens

Rank A has three valid tokens whose scalar gradient contributions are $2,2,2$. Rank B has one token whose contribution is $-2$. Averaging the rank means gives $(2-2)/2=0$. The token mean is $(2+2+2-2)/4=1$. Sum the contributions across ranks and divide by the global valid-token count. Masked padding contributes neither a gradient nor a token to the denominator. If a data-parallel library averages rank gradients, scale each rank's summed loss by the number of ranks divided by the global token count before backpropagation. Then the library's average recovers the intended global mean. If the count is zero, all ranks should agree to skip the update.

## Tensor parallelism

**Tensor parallelism** splits the arrays of a layer across devices. Consider a feed-forward block with two weight matrices, $A$ and $B$. Each row of $X$ is an input vector. The product $XA$ expands the input into hidden features, the activation function $\mathrm{GELU}$ transforms each entry independently, and $B$ maps the result back to the output: $Y=\mathrm{GELU}(XA)B$.

Give device $i$ a block $A_i$ of columns of $A$ and the matching block $B_i$ of rows of $B$. The hidden output on that device is $H_i=\mathrm{GELU}(XA_i)$. The device can compute it using its local $A_i$ and a copy of $X$ because the activation acts on one number at a time. The multiplication by $B$ then splits by the same hidden features:

```math
Y=[H_1\ \cdots\ H_P]
\begin{bmatrix}B_1\\ \vdots\\ B_P\end{bmatrix}
=\sum_{i=1}^{P}H_iB_i.
```

Every device computes one output contribution, and one all-reduce sums them. If you split the other way, by rows of $A$ and matching columns of $X$, each device instead computes a *partial contribution to every hidden feature*. Those contributions must be summed before applying GELU, since GELU of a sum generally differs from the sum of the separately activated terms.

Attention can use the same pattern when query, key and value projections are split into whole attention heads and the output projection is split by rows. In this layout, a Transformer block needs one output sum for attention and one for the feed-forward block. The backward pass also needs two sums. These operations lie on the critical path of each layer, so tensor-parallel groups are often placed within one node on a fast interconnect.

```python
def gelu(x): return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
Xm = rng.normal(size=(8, 16)); A = rng.normal(size=(16, 64)); Bm = rng.normal(size=(64, 16))
Y = gelu(Xm @ A) @ Bm
P = 4; Ac = np.split(A, P, axis=1); Br = np.split(Bm, P, axis=0)
partials = [gelu(Xm @ Ac[i]) @ Br[i] for i in range(P)]                    # no communication until here
assert np.allclose(sum(partials), Y)                                       # one all-reduce (sum)
Ar = np.split(A, P, axis=0); Xc = np.split(Xm, P, axis=1)
assert not np.allclose(sum(gelu(Xc[i] @ Ar[i]) for i in range(P)) @ Bm, Y) # splitting A by rows needs a sync before GELU
print("tensor parallel MLP ok with one all-reduce of", Y.size, "values per layer")
```

**The backward pass.** Let $L$ be the scalar loss and $G=\partial L/\partial Y$ the gradient arriving from the rest of the model. In the previous expression for $Y$, each $H_iB_i$ is added to the output, so the gradient reaching each partial output is the same $G$. On device $i$, first differentiate its output product with respect to $B_i$ and $H_i$. Then multiply the gradient of $H_i$ entry by entry by the derivative of GELU. If $Z_i=XA_i$ and $D_i=\partial L/\partial Z_i$, these steps give

```math
\frac{\partial L}{\partial B_i}=H_i^\top G,
\qquad
\frac{\partial L}{\partial H_i}=G B_i^\top,
\qquad D_i=(G B_i^\top)\odot\mathrm{GELU}'(Z_i).
```

The symbol $\odot$ means element-wise multiplication. Differentiating $Z_i=XA_i$ now gives the local weight gradient $X^\top D_i$ and a partial input gradient $D_iA_i^\top$. Each weight block belongs to one device, so its gradient is already complete. All of the devices used $X$, so its full gradient is $\sum_i D_iA_i^\top$ and needs one all-reduce. The code checks both claims against PyTorch's automatic differentiation on the unsplit block.

The Megatron-LM description places two operators around the split block. The operator before the column split copies the input through on the forward pass and sums its gradient on the backward pass. The operator after the row split sums the partial outputs on the forward pass and passes the gradient through on the backward pass. The sequence-parallel variant replaces each all-reduce by an operation that sums then shards the result (reduce-scatter) and an operation that assembles the shards again (all-gather).

```python
# The backward pass of the tensor-parallel MLP needs one all-reduce of the input gradient.
tp_r = np.random.default_rng(1504)
tp_X = tp_r.normal(size=(8, 16)); tp_A = tp_r.normal(size=(16, 64)) / 4; tp_B = tp_r.normal(size=(64, 16)) / 8; tp_G = tp_r.normal(size=(8, 16))
def gelu_grad(x):
    c = math.sqrt(2 / math.pi); t = np.tanh(c * (x + 0.044715 * x ** 3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * c * (1 + 3 * 0.044715 * x ** 2)
tp_Ac, tp_Br = np.split(tp_A, 4, axis=1), np.split(tp_B, 4, axis=0)
tp_dX_parts, tp_dA, tp_dB = [], [], []
for Ai, Bi in zip(tp_Ac, tp_Br):                     # each device: local backward, no communication
    Zi = tp_X @ Ai; Hi = gelu(Zi)
    tp_dB.append(Hi.T @ tp_G); dZi = (tp_G @ Bi.T) * gelu_grad(Zi)
    tp_dA.append(tp_X.T @ dZi); tp_dX_parts.append(dZi @ Ai.T)
tp_Xt = torch.tensor(tp_X, requires_grad=True); tp_At = torch.tensor(tp_A, requires_grad=True); tp_Bt = torch.tensor(tp_B, requires_grad=True)
(torch.nn.functional.gelu(tp_Xt @ tp_At, approximate="tanh") @ tp_Bt * torch.tensor(tp_G)).sum().backward()
assert np.allclose(np.hstack(tp_dA), tp_At.grad.numpy()) and np.allclose(np.vstack(tp_dB), tp_Bt.grad.numpy())
assert np.allclose(sum(tp_dX_parts), tp_Xt.grad.numpy()) and not np.allclose(tp_dX_parts[0], tp_Xt.grad.numpy())
print("tensor-parallel backward: weight gradients are local shards; input gradient = all-reduce (sum) of the 4 partial gradients")
```

## Pipeline parallelism: bubbles and memory

**Pipeline parallelism** gives each device a consecutive group of layers, called a stage, and sends micro-batches through the stages in order. Suppose there are $p$ stages and $m$ micro-batches, every stage takes time $t_f$ for a forward pass and $t_b$ for a backward pass, and transfers take negligible time.

In the **GPipe** schedule, all forward passes finish before the backward phase. The $m$ micro-batches take $m+p-1$ forward slots. The first micro-batch needs $p$ slots to finish, and one more micro-batch finishes in each of the next $m-1$ slots. The backward phase follows the same count in reverse. The total time is $(m+p-1)(t_f+t_b)$. Each stage spends only $m(t_f+t_b)$ computing, so its idle fraction, or *pipeline bubble*, is

```math
\frac{(m+p-1)(t_f+t_b)-m(t_f+t_b)}{(m+p-1)(t_f+t_b)}
=\frac{p-1}{m+p-1}.
```

The **1F1B** schedule starts alternating backward and forward passes after filling the pipeline. Under the same assumptions, it has the same idle fraction but can release each micro-batch's saved activations when its backward pass finishes. GPipe has to save all $m$ sets of activations on the first stage. The first stage of 1F1B holds at most $\min(m,p)$ sets. These counts describe the saved activations; parameters and optimiser buffers take memory of their own. The simulation tests the timing and activation counts with a backward pass that takes twice as long as a forward pass.

```python
def simulate(p, m, schedule):
    """Event simulation of a pipeline; forward costs 1, backward 2. Returns makespan, busy time, max in flight on stage 0."""
    tf, tb = 1, 2
    fwd_done = {}; bwd_done = {}; free = [0] * p; inflight = [0] * p; peak = 0
    order = []
    for s in range(p):                                   # per-stage operation order
        if schedule == "gpipe":
            ops = [("F", i) for i in range(m)] + [("B", i) for i in reversed(range(m))]
        else:                                            # 1F1B: warm-up, steady state, cool-down
            warm = min(p - s, m); ops = [("F", i) for i in range(warm)]
            nf, nb = warm, 0
            while nb < m:
                ops.append(("B", nb)); nb += 1
                if nf < m: ops.append(("F", nf)); nf += 1
        order.append(ops)
    ptr = [0] * p; t_guard = 0
    while any(ptr[s] < len(order[s]) for s in range(p)):
        progressed = False
        for s in range(p):
            if ptr[s] == len(order[s]): continue
            kind, i = order[s][ptr[s]]
            if kind == "F":
                dep = fwd_done.get((s - 1, i)) if s > 0 else 0
                if dep is None: continue
                start = max(free[s], dep); free[s] = fwd_done[(s, i)] = start + tf; inflight[s] += 1
            else:
                dep = bwd_done.get((s + 1, i)) if s < p - 1 else fwd_done.get((s, i))
                if dep is None: continue
                start = max(free[s], dep); free[s] = bwd_done[(s, i)] = start + tb; inflight[s] -= 1
            if s == 0: peak = max(peak, inflight[0])
            ptr[s] += 1; progressed = True
        t_guard += 1; assert progressed and t_guard < 10_000
    makespan = max(free); busy = m * (tf + tb)
    return makespan, busy, peak

for p_, m_ in [(4, 8), (4, 32), (8, 16)]:
    for sched in ("gpipe", "1f1b"):
        span, busy, peak = simulate(p_, m_, sched)
        bubble = 1 - busy / span
        assert abs(bubble - (p_ - 1) / (m_ + p_ - 1)) < 1e-9
        assert peak == (m_ if sched == "gpipe" else p_)
print("pipeline ok: bubble (p-1)/(m+p-1); in-flight micro-batches m (GPipe) vs p (1F1B)")
```

### Interleaved and zero-bubble schedules

The bubble of GPipe and 1F1B, $(p-1)$ forward–backward slots out of $m+p-1$, comes from the time it takes the first micro-batch to reach the last stage and the last one to drain. **Interleaved 1F1B** (Narayanan et al., 2021) shortens that time by giving each device $v$ non-consecutive chunks of layers, for example layers 1–2 and 9–10 on device 1 of 4 with 16 layers and $v=2$. Each chunk takes $1/v$ of a stage's forward and backward time, the fill and drain still pass through $p-1$ device boundaries per chunk round, and so the idle time falls to $(p-1)(t_f+t_b)/v$: the bubble relative to the ideal compute time drops from $(p-1)/m$ to $(p-1)/(vm)$. With $p=8$ and $m=32$ it falls from 21.9 to 5.5 percent at $v=4$. The price is $v$ times as many point-to-point transfers of activations, and the schedule needs the number of micro-batches to be a multiple of $p$.

**Zero-bubble schedules** (Qi, Wan, Huang and Lin, ICLR 2024) observe that the backward pass of a layer consists of two computations with different dependencies: the gradient with respect to the layer's input ($B$), which the previous stage is waiting for, and the gradient with respect to its weights ($W$), which nobody downstream needs until the optimiser step. Scheduling $B$ as early as possible and moving $W$ into the slots that would otherwise be idle removes most of the bubble at the memory cost of 1F1B, and a variant that uses more memory removes almost all of it; the remaining synchronisation at the optimiser step (global-norm clipping, overflow checks) is handled by a post-hoc validation instead of a barrier. The authors report up to 23 percent higher throughput than 1F1B at a similar memory limit and up to 31 percent when the memory constraint is relaxed. DeepSeek-V3's *DualPipe* (DeepSeek-AI, 2024) is a bidirectional schedule that feeds micro-batches from both ends of the pipeline and overlaps the expert-parallel all-to-all communication with computation; the description here follows the report's summary only.

## Memory of data-parallel, ZeRO and FSDP training

First separate persistent model state from tensors created temporarily in a training step. For each parameter, the mixed-precision Adam setup used here stores a 2-byte BF16 weight, a 2-byte BF16 gradient, a 4-byte FP32 master weight used for the update, and two 4-byte FP32 running moments. That is $2+2+4+4+4=16$ bytes per parameter. A 7-billion-parameter model therefore needs $7\times10^9\times16=112\times10^9$ bytes, or 112 GB, on each full replica before counting saved activations. Here 1 GB means $10^9$ bytes and the byte counts assume BF16 gradient storage.

**ZeRO** cuts the amount of model state kept by each replica by *sharding* it, giving each of $N$ workers one $1/N$ share of the chosen state. The stages are cumulative.

| Stage | What each worker shards | Bytes per parameter on one worker |
| --- | --- | --- |
| 0 | None | $2+2+12=16$ |
| 1 | Optimiser state, including the master weights | $2+2+12/N$ |
| 2 | Optimiser state and gradients | $2+14/N$ |
| 3 | Optimiser state, gradients and weights | $16/N$ |

A fully sharded arrangement such as FSDP assembles a layer's weights from the workers before using it. In a configuration that reshards those weights after the forward pass, it gathers them again for the backward pass and reduces and shards the resulting gradients. With the same sizes and dtypes for weights and gradients, each of these three collective operations moves the same number of bytes per worker as one half of a ring all-reduce. That gives the rough $3/2$ communication-volume ratio to one data-parallel all-reduce. Peak device memory also includes the layer being gathered, any prefetched layer, activations and other buffers.

```python
def zero_bytes_per_param(stage, N):
    w, g, o = 2.0, 2.0, 12.0
    return {0: w + g + o, 1: w + g + o / N, 2: w + (g + o) / N, 3: (w + g + o) / N}[stage]
params = 7e9
gb = {s: zero_bytes_per_param(s, 64) * params / 1e9 for s in range(4)}
assert gb[0] == 112.0 and gb[3] == 1.75 and gb[0] > gb[1] > gb[2] > gb[3]
print("model-state GB per GPU for 7B params on 64 GPUs:", {k: round(v, 2) for k, v in gb.items()})
```

## Communication cost of collectives

A simple cost model for sending $n$ bytes is $\alpha+n/\beta$, with latency $\alpha$ and bandwidth $\beta$. **Ring all-reduce** of $n$ bytes over $p$ devices performs a reduce-scatter and an all-gather of $p-1$ steps each, every step sending $n/p$ bytes per device: time $2(p-1)\alpha+2\frac{p-1}{p}\frac{n}{\beta}$. The bandwidth term is nearly independent of $p$, which makes rings efficient for large gradient buffers; the latency term grows linearly, and with 1,024 devices and 5 µs per step it already adds about 10 ms to a 1 GB all-reduce that takes 20 ms of transfer, which is why small messages and very large rings use tree or hierarchical algorithms ($O(\log p)$ latency steps) and why frameworks bucket many small gradients into large messages. Reduce-scatter and all-gather each cost half of an all-reduce; all-to-all, used by expert parallelism, sends a distinct block to every device and is limited by the bisection bandwidth of the network (Chapter 42).

```python
def ring_allreduce_time(n_bytes, p, alpha, beta): return 2 * (p - 1) * alpha + 2 * (p - 1) / p * n_bytes / beta
def tree_allreduce_time(n_bytes, p, alpha, beta): return 2 * math.ceil(math.log2(p)) * (alpha + n_bytes / beta)
alpha, beta = 5e-6, 100e9                                     # 5 microseconds, 100 GB/s
big, small = 1e9, 1e3
assert ring_allreduce_time(big, 64, alpha, beta) < tree_allreduce_time(big, 64, alpha, beta)
assert tree_allreduce_time(small, 64, alpha, beta) < ring_allreduce_time(small, 64, alpha, beta)
t1 = ring_allreduce_time(big, 8, alpha, beta); t2 = ring_allreduce_time(big, 1024, alpha, beta)
bw = lambda p: 2 * (p - 1) / p * big / beta
assert bw(1024) / bw(8) < 1.15                                # bandwidth term almost independent of p
assert 2 * 1023 * alpha > 0.3 * t2                            # but at 1024 devices the latency term is a third or more
print("all-reduce of 1 GB: ring %.1f ms on 8 GPUs, %.1f ms on 1024 (latency term %.1f ms)" % (1e3 * t1, 1e3 * t2, 1e3 * 2 * 1023 * alpha))
```

## Communicating less: compression, local steps and stale gradients

When the network, not the accelerators, limits data-parallel training, the options are to send less per step, to communicate less often, or to stop waiting for each other. Each changes the optimisation algorithm, and an interviewer will ask what it changes.

### Gradient compression and error feedback

A compressor $\mathcal{C}$ maps a gradient to a message that is cheaper to send: the $k$ largest-magnitude coordinates (top-$`k`$), their signs, a low-rank factorisation (PowerSGD; Vogels et al., 2019), or a lower-precision cast. Most useful compressors are biased, $\mathbb{E}\thinspace\mathcal{C}(g)\ne g$, and in data-parallel training bias does more than add noise: it moves the fixed points. At the minimiser $w^\ast$ of the average loss the local gradients $g_i(w^\ast)$ are not zero when the workers' data differ; only their average is. With compression, the update at $w^\ast$ is $\frac1P\sum_i\mathcal{C}(g_i(w^\ast))$, which is in general not zero, so $w^\ast$ is not a fixed point of compressed gradient descent, and no choice of step size makes the method converge to it.

*Error feedback* (Seide et al., 2014; Stich, Cordonnier and Jaggi, 2018; Karimireddy et al., 2019) keeps on each worker a residual $e_i$ of what it did not send. Worker $i$ forms $p_i=\eta g_i(w_t)+e_i$, sends $c_i=\mathcal{C}(p_i)$, and keeps $e_i\leftarrow p_i-c_i$; the parameters move by $-\frac1P\sum_ic_i$. Define the *virtual iterate* $\tilde w_t=w_t-\bar e_t$ with $\bar e=\frac1P\sum_ie_i$. Then

```math
\tilde w_{t+1}=w_t-\bar c_t-(\bar p_t-\bar c_t)=w_t-\bar p_t=w_t-\bar e_t-\eta\bar g(w_t)=\tilde w_t-\eta\bar g(w_t),
```

so the virtual iterate performs exactly uncompressed gradient descent, with the gradient evaluated at the nearby point $w_t=\tilde w_t+\bar e_t$ instead of at $\tilde w_t$. Nothing is lost, only delayed. For a compressor that is a contraction, $\lVert\mathcal{C}(x)-x\rVert^2\le(1-\delta)\lVert x\rVert^2$ (top-$`k`$ satisfies this with $\delta=k/d$), the residuals stay bounded, of order $\eta G/\delta$ for gradients of size $G$, and the analysis of gradient descent carries over with a perturbation proportional to the step: with a constant step the iterates reach a neighbourhood of $w^\ast$ whose size shrinks in proportion to $\eta$, and with a decreasing step they converge. Without feedback the error does not shrink with $\eta$ at all. Top-$`k`$ communicates $k$ values and $k$ indices instead of $d$ values; it pays only when communication is exposed rather than overlapped with computation, since selecting the top $k$ costs time and sparse messages do not map onto bandwidth-optimal ring collectives.

The laboratory gives four workers different least-squares problems in 50 dimensions and sends the top 5 coordinates per worker per step. At $w^\ast$ the averaged compressed gradient has norm 2.20, so $w^\ast$ is not a fixed point. Averaged over the last 2,000 of 12,000 steps, the distance to $w^\ast$ is 4.01, 4.03 and 4.03 without feedback at steps 0.08, 0.04 and 0.02, but 0.87, 0.44 and 0.22 with feedback, proportional to the step as derived, and the virtual-iterate identity holds to $9\times10^{-16}$ at every step.

```python
# Top-k gradient compression across workers, with and without error feedback.
ef_r = np.random.default_rng(1502); ef_P, ef_d, ef_k = 4, 50, 5
ef_A = [ef_r.normal(size=(80, ef_d)) / math.sqrt(80) for _ in range(ef_P)]
ef_b = [ef_r.normal(size=80) + 2 * ef_r.normal() for _ in range(ef_P)]            # heterogeneous workers
ef_H = sum(A.T @ A for A in ef_A) / ef_P; ef_wstar = np.linalg.solve(ef_H, sum(A.T @ b for A, b in zip(ef_A, ef_b)) / ef_P)
ef_g = lambda i, w: ef_A[i].T @ (ef_A[i] @ w - ef_b[i])
def topk(v, k):
    out = np.zeros_like(v); idx = np.argpartition(np.abs(v), -k)[-k:]; out[idx] = v[idx]; return out
ef_local_at_opt = [ef_g(i, ef_wstar) for i in range(ef_P)]
ef_fixed_point_gap = np.linalg.norm(np.mean([topk(g, ef_k) for g in ef_local_at_opt], 0))   # nonzero: w* is not a fixed point
def ef_run(feedback, eta, steps=12000):
    w = np.zeros(ef_d); e = [np.zeros(ef_d) for _ in range(ef_P)]; dist = []; virt_err = 0.0
    for _ in range(steps):
        grads = [ef_g(i, w) for i in range(ef_P)]; msgs = []
        x_virtual = w - np.mean(e, 0)                                                  # w minus the unsent residuals
        for i in range(ef_P):
            p = eta * grads[i] + (e[i] if feedback else 0)
            c = topk(p, ef_k); msgs.append(c)
            if feedback: e[i] = p - c                                                    # remember what was not sent
        w = w - np.mean(msgs, 0); dist.append(np.linalg.norm(w - ef_wstar))
        if feedback:                                                                     # x~_{t+1} = x~_t - eta * mean gradient at w_t
            virt_err = max(virt_err, np.abs((w - np.mean(e, 0)) - (x_virtual - eta * np.mean(grads, 0))).max())
    return np.mean(dist[-2000:]), virt_err
ef_rows = [(eta, ef_run(False, eta)[0], *ef_run(True, eta)) for eta in (0.08, 0.04, 0.02)]
assert ef_fixed_point_gap > 1e-2 and all(no > 3 for _, no, _, _ in ef_rows) and max(v for *_, v in ef_rows) < 1e-12
assert ef_rows[2][2] < 0.6 * ef_rows[0][2] and all(yes < 0.5 * no for _, no, yes, _ in ef_rows)
print("top-%d of %d per worker (traffic %.0f%% of dense with indices); averaged compressed gradient at w* has norm %.2f; "
      "mean distance to w* over the last 2000 of 12000 steps (step, no feedback, feedback): %s; virtual-iterate identity holds to %.1e"
      % (ef_k, ef_d, 100 * 2 * ef_k / ef_d, ef_fixed_point_gap, ", ".join("(%.2f, %.2f, %.2f)" % r_[:3] for r_ in ef_rows), max(v for *_, v in ef_rows)))
```
### Local SGD, client drift and DiLoCo

*Local SGD* lets each worker take $H$ optimiser steps on its own data and then averages the parameters, so communication falls by a factor $H$. With identical data distributions the local trajectories differ only by sampling noise and averaging behaves much like large-batch training (Stich, 2019). With heterogeneous data each worker drifts toward its own optimum between averages, the effect called *client drift* in federated learning (Karimireddy et al., 2020, who correct it with control variates in SCAFFOLD). The bias can be computed exactly for quadratic losses $f_i(w)=\frac12(w-c_i)^\top A_i(w-c_i)$, whose average has minimiser $w^\ast=(\sum_iA_i)^{-1}\sum_iA_ic_i$. Each local gradient step maps $w-c_i$ to $(I-\eta A_i)(w-c_i)$, so after $H$ steps a worker returns $c_i+M_i(w-c_i)$ with $M_i=(I-\eta A_i)^H$, and the averaged round is $w\mapsto\bar M w+\frac1P\sum_i(I-M_i)c_i$ with $\bar M=\frac1P\sum_iM_i$. Its fixed point is

```math
w_H=(I-\bar M)^{-1}\frac1P\sum_i(I-M_i)c_i .
```

For $H=1$, $I-M_i=\eta A_i$ and $w_1=w^\ast$: one local step is ordinary gradient descent. As $H$ grows, $M_i\to0$ and $w_H$ tends to the plain average of the local optima $\frac1P\sum_ic_i$, which ignores the curvatures that weight $w^\ast$. Between the two, the method converges quickly to the wrong point, and the error grows with $H$ and with the heterogeneity. In the laboratory, with four workers in six dimensions, the simulated fixed point equals the formula for every $H$, and its distance from $w^\ast$ is 0, 0.268, 1.049 and 1.712 for $H=1$, 4, 16 and 64, approaching 1.798, the distance of the average of local optima.

*DiLoCo* (Douillard et al., 2023) applies this scheme to language-model training across poorly connected clusters: each worker runs hundreds of inner AdamW steps, the averaged change of the parameters is treated as a "pseudo-gradient", and an outer optimiser (Nesterov momentum worked best) applies it; on C4 with eight workers it matched synchronous training while communicating 500 times less. Two observations from this section explain why it works there: the shards of a pretraining corpus are statistically similar, so drift is small, and the outer momentum acts on a direction that averages many inner steps. *Streaming DiLoCo* (Douillard et al., 2025) synchronises fragments of the parameters in sequence rather than all at once, overlaps that communication with computation and quantises what is exchanged, and reports quality similar to data parallelism at the 1-billion-parameter scale with about 400 times less bandwidth. These results are summarised from the papers' abstracts.

```python
# Local SGD with heterogeneous workers converges to a biased fixed point.
ls_r = np.random.default_rng(1503); ls_P, ls_d = 4, 6
ls_A = []
for _ in range(ls_P):
    Q, _ = np.linalg.qr(ls_r.normal(size=(ls_d, ls_d))); ls_A.append(Q @ np.diag(ls_r.uniform(0.2, 3.0, ls_d)) @ Q.T)
ls_c = [ls_r.normal(size=ls_d) * 2 for _ in range(ls_P)]
ls_wstar = np.linalg.solve(sum(ls_A), sum(A @ c for A, c in zip(ls_A, ls_c)))          # minimiser of the average loss
ls_eta = 0.1
def ls_fixed_point(H):
    M = [np.linalg.matrix_power(np.eye(ls_d) - ls_eta * A, H) for A in ls_A]
    Mbar = sum(M) / ls_P
    return np.linalg.solve(np.eye(ls_d) - Mbar, sum((np.eye(ls_d) - Mi) @ c for Mi, c in zip(M, ls_c)) / ls_P)
def ls_simulate(H, rounds=3000):
    w = np.zeros(ls_d)
    for _ in range(rounds):
        locals_ = []
        for A, c in zip(ls_A, ls_c):
            v = w.copy()
            for _ in range(H): v -= ls_eta * A @ (v - c)
            locals_.append(v)
        w = np.mean(locals_, 0)                                                         # one communication per H steps
    return w
ls_rows = []
for H in (1, 4, 16, 64):
    fp = ls_fixed_point(H); sim = ls_simulate(H)
    assert np.linalg.norm(sim - fp) < 1e-8
    ls_rows.append((H, np.linalg.norm(fp - ls_wstar)))
ls_mean_c = np.mean(ls_c, 0)
assert ls_rows[0][1] < 1e-10 and ls_rows[1][1] < ls_rows[2][1] < ls_rows[3][1]
print("local SGD fixed point = simulation; distance from the true minimiser for H = %s; H -> infinity limit (mean of local optima) at %.3f"
      % (", ".join("%d: %.3f" % r_ for r_ in ls_rows), np.linalg.norm(ls_mean_c - ls_wstar)))
```
### Stale gradients and the stability of asynchronous training

In asynchronous training (parameter servers, Hogwild-style shared memory; Niu et al., 2011) a worker computes its gradient on parameters that are $\tau$ updates old by the time the gradient is applied. On a quadratic with curvature $h$ along some direction, the error then obeys $x_{t+1}=x_t-\alpha x_{t-\tau}$ with $\alpha=\eta h$. Without delay the condition is $\alpha<2$. With delay, the characteristic equation is $z^{\tau+1}-z^\tau+\alpha=0$, and stability is lost when a root crosses the unit circle. Putting $z=e^{i\theta}$ gives $\alpha=e^{i\tau\theta}(1-e^{i\theta})$, and since $1-e^{i\theta}=2\sin(\theta/2)\thinspace e^{i(\theta/2-\pi/2)}$, $\alpha$ is real and positive only when $(\tau+\frac12)\theta=\frac\pi2$, that is $\theta=\pi/(2\tau+1)$, which gives the threshold

```math
\eta h<2\sin\frac{\pi}{2(2\tau+1)}\approx\frac{\pi}{2\tau+1}\quad\text{for large }\tau .
```

The admissible learning rate falls roughly in proportion to the staleness: a delay of one step halves it (the threshold is exactly 1), a delay of 4 cuts it to 0.347, a delay of 16 to 0.095. Since the staleness of an asynchronous system grows with the number of workers, adding workers at a fixed learning rate eventually makes training diverge along the high-curvature directions first; this is the mechanism behind the rule of scaling the learning rate down with staleness, and one reason synchronous training with large batches displaced asynchronous parameter servers. The laboratory finds the threshold by bisection on the spectral radius of the delayed recursion's companion matrix for delays from 0 to 16 and recovers the formula to nine digits; at $\tau=4$, 2,000 steps at 0.8 times the threshold shrink the error to $2\times10^{-31}$ and at 1.2 times grow it to $2\times10^{24}$.

```python
# Stability of gradient descent with stale gradients.
def delayed_stable(alpha, tau):
    C = np.zeros((tau + 1, tau + 1)); C[0, 0] = 1; C[0, tau] -= alpha             # x_{t+1} = x_t - alpha x_{t-tau}
    if tau > 0: C[1:, :-1] = np.eye(tau)
    if tau == 0: C[0, 0] = 1 - alpha
    return np.abs(np.linalg.eigvals(C)).max() < 1
dl_rows = []
for tau in (0, 1, 2, 4, 8, 16):
    lo, hi = 0.0, 2.5
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if delayed_stable(mid, tau) else (lo, mid)
    pred = 2 * math.sin(math.pi / (2 * (2 * tau + 1)))
    assert abs(lo - pred) < 1e-9
    dl_rows.append((tau, lo, pred))
def dl_sim(alpha, tau, steps=2000):
    xs = [1.0] * (tau + 1)
    for _ in range(steps): xs.append(xs[-1] - alpha * xs[-1 - tau])
    return abs(xs[-1])
dl_lo, dl_hi = dl_sim(0.8 * dl_rows[3][2], 4), dl_sim(1.2 * dl_rows[3][2], 4)
assert dl_lo < 1e-3 and dl_hi > 1e3
print("largest stable eta*h for delay tau: " + ", ".join("%d: %.4f (formula %.4f)" % r_ for r_ in dl_rows) + "; tau = 4 after 2000 steps at 0.8x and 1.2x the threshold: %.1e, %.1e" % (dl_lo, dl_hi))
```

## Q-learning and SARSA

Read a training transition as $(s,a,r,s')$: take action $a$ in state $s$, receive reward $r$, and arrive in state $s'$. The table entry $Q(s,a)$ estimates the cumulative future reward when starting with that action. The discount $\gamma$ controls how much the next step counts, and the learning rate $\alpha$ controls how far the current estimate moves toward its target.

Both methods make the same kind of update, $Q(s,a)\leftarrow Q(s,a)+\alpha(y-Q(s,a))$. They choose different targets for a step that leaves the episode running.

- **Q-learning** takes $y=r+\gamma\max_b Q(s',b)$. It estimates the value of continuing with the highest-valued action, even when the data come from an exploring policy. Learning about one policy using experience from another is called *off-policy* learning.
- **SARSA** takes $y=r+\gamma Q(s',a')$, where $a'$ is the next action sampled by the policy that generated the transition. Learning about this same policy is called *on-policy* learning. The name SARSA comes from the five quantities $s,a,r,s',a'$.

For a transition that ends the episode, both use $y=r$. For a concrete non-terminal update, suppose $Q(s,a)=2$, $r=1$, $\gamma=0.9$, $\alpha=0.5$, and the next state offers actions valued at $5$ and $1$. Q-learning uses $y=1+0.9\times5=5.5$ and updates the entry to $2+0.5(5.5-2)=3.75$. If the exploring policy picks the action valued at $1$, SARSA uses $y=1+0.9\times1=1.9$ and updates the entry to $1.95$.

In the finite discounted tabular setting with bounded rewards, Q-learning converges to the optimal table when every state-action pair is visited infinitely often and the learning rates for its visits have divergent sum but finite sum of squares. A grid with a cliff makes the policy difference visible. A greedy agent can walk along the edge, so Q-learning prefers that short route. An agent that keeps exploring can step off the cliff, so SARSA can prefer a longer route that gives better returns while exploration continues.

```python
H, Wd = 4, 12; START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
def env_step(s, a):
    r_, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    r_, c = min(max(r_, 0), H - 1), min(max(c, 0), Wd - 1)
    if r_ == 3 and 0 < c < 11: return START, -100.0, False       # the cliff
    return (r_, c), -1.0, (r_, c) == GOAL

def value_iteration(gamma=1.0, iters=500):
    Q = np.zeros((H, Wd, 4))
    for _ in range(iters):
        for r_ in range(H):
            for c in range(Wd):
                if (r_, c) == GOAL or (r_ == 3 and 0 < c < 11): continue
                for a in range(4):
                    (s2, rew, done) = env_step((r_, c), a)
                    Q[r_, c, a] = rew + (0 if done else gamma * Q[s2].max())
    return Q

def td_control(method, episodes=1500, alpha=0.5, eps=0.1, seed=0):
    r = np.random.default_rng(seed); Q = np.zeros((H, Wd, 4))
    pick = lambda s: r.integers(4) if r.random() < eps else int(np.argmax(Q[s] + 1e-9 * r.random(4)))
    for _ in range(episodes):
        s = START; a = pick(s)
        for _ in range(1000):
            s2, rew, done = env_step(s, a); a2 = pick(s2)
            target = rew if done else rew + (Q[s2].max() if method == "q" else Q[s2][a2])
            Q[s][a] += alpha * (target - Q[s][a]); s, a = s2, a2
            if done: break
    return Q

def greedy_path_rows(Q):
    s, rows = START, []
    for _ in range(100):
        s, _, done = env_step(s, int(np.argmax(Q[s]))); rows.append(s[0])
        if done: return rows
    return None

Qstar = value_iteration(); Qq = td_control("q"); Qs = td_control("sarsa")
assert Qstar[START].max() == -13                                            # 13 steps along the edge
assert np.isclose(Qq[START].max(), -13, atol=0.5)
q_rows, s_rows = greedy_path_rows(Qq), greedy_path_rows(Qs)
assert max(q_rows[:-1]) == 2 and min(s_rows) < min(q_rows)                  # Q-learning hugs the cliff; SARSA keeps away
print("Q-learning ok: V*(start)=%d, greedy path length Q-learning %d, SARSA %d" % (Qstar[START].max(), len(q_rows), len(s_rows)))
```

### Q-learning as stochastic approximation

Q-learning is a stochastic version of value iteration: the update $Q(s,a)\leftarrow Q(s,a)+\alpha_n\big(r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big)$ moves $Q(s,a)$ toward a noisy sample of $(\mathcal{T}Q)(s,a)$, where $\mathcal{T}$ is the Bellman optimality operator, a $\gamma$-contraction in the maximum norm (Chapter 27). The theory of stochastic approximation then gives the convergence conditions that interviewers ask for (Watkins and Dayan, 1992): every state–action pair must be updated infinitely often, and the step sizes of each pair must satisfy $\sum_n\alpha_n=\infty$ (enough total movement to reach the fixed point from anywhere) and $\sum_n\alpha_n^2< \infty$ (noise averages out). Steps $\alpha_n=1/n^\omega$ with $\frac12< \omega\le1$ satisfy both. The choice matters: with $\alpha_n=1/n$ the convergence time can grow exponentially in $1/(1-\gamma)$, whereas $\omega<1$ gives polynomial rates (Even-Dar and Mansour, 2003). With a constant step the conditions fail: the estimate keeps fluctuating around $Q^\ast$ with a variance proportional to $\alpha$, so its error is proportional to $\sqrt\alpha$; constant steps are still common in practice because they track non-stationary targets, which is exactly the situation with function approximation and exploration that changes over time. The laboratory runs Q-learning from a generative model on a random six-state MDP with noisy rewards. Over the last 50,000 of 300,000 updates the mean maximum error is 0.057 with $\alpha_n=1/n^{0.7}$, against 0.649 and 0.306 with constant steps 0.1 and 0.025, whose ratio of 2.12 is close to the predicted $\sqrt4=2$.

```python
# Q-learning as stochastic approximation: decaying versus constant step sizes.
qs_r = np.random.default_rng(1505); qs_S, qs_A, qs_gamma = 6, 2, 0.8
qs_P = qs_r.dirichlet(np.ones(qs_S), size=(qs_S, qs_A)); qs_R = qs_r.normal(size=(qs_S, qs_A)); qs_sd = 1.0
qs_Q = np.zeros((qs_S, qs_A))
for _ in range(2000): qs_Q = qs_R + qs_gamma * qs_P @ qs_Q.max(1)                # value iteration: Q*
def qs_learn(step, n_updates=300_000, seed=0):
    r = np.random.default_rng(seed); Q = np.zeros((qs_S, qs_A)); n = np.zeros((qs_S, qs_A)); errs = []
    ss = r.integers(0, qs_S, n_updates); aa = r.integers(0, qs_A, n_updates); uu = r.random(n_updates); noise = r.normal(size=n_updates)
    cdf = qs_P.cumsum(-1)
    for t in range(n_updates):                        # generative model: sample (s, a) uniformly, then s' and a noisy reward
        s, a = ss[t], aa[t]; s2 = min(np.searchsorted(cdf[s, a], uu[t]), qs_S - 1)
        n[s, a] += 1; alpha = step(n[s, a])
        Q[s, a] += alpha * (qs_R[s, a] + qs_sd * noise[t] + qs_gamma * Q[s2].max() - Q[s, a])
        if t >= n_updates - 50_000 and t % 100 == 0: errs.append(np.abs(Q - qs_Q).max())
    return np.mean(errs)
qs_res = {"1/n^0.7": qs_learn(lambda k: 1 / k ** 0.7), "0.1": qs_learn(lambda k: 0.1), "0.025": qs_learn(lambda k: 0.025)}
assert qs_res["1/n^0.7"] < qs_res["0.025"] < qs_res["0.1"] and 1.5 < qs_res["0.1"] / qs_res["0.025"] < 2.6
print("Q-learning, mean max-error over the last 50,000 updates: " + ", ".join("step %s: %.3f" % kv for kv in qs_res.items())
      + "; ratio for constant steps 0.1 / 0.025 = %.2f (sqrt(4) = 2)" % (qs_res["0.1"] / qs_res["0.025"]))
```

## REINFORCE and the role of a baseline

**REINFORCE** adjusts a policy directly. Write $\pi_\theta(a_t\mid s_t)$ for the probability of choosing action $a_t$ at step $t$ in state $s_t$, with trainable parameters $\theta$. Consider a finite episode with undiscounted total reward $R(\tau)$, where $\tau$ is the trajectory of states, actions and rewards. The objective $J(\theta)=\sum_\tau p_\theta(\tau)R(\tau)$ averages that total over the trajectories sampled by the policy.

To differentiate the objective, use $\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)$. The log probability of a trajectory is a sum of the log probabilities of its action selections and environment transitions. The environment and the initial-state distribution are assumed fixed, so only action-selection terms have derivatives with respect to $\theta$. An action at time $t$ cannot change rewards already received. In expectation those earlier rewards multiply a score term with conditional mean zero, since $\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)=\nabla_\theta\sum_a\pi_\theta(a\mid s)=0$. This leaves the **return-to-go** $G_t$, the sum of rewards from time $t$ to the end of the episode:

```math
\nabla_\theta J=\mathbb E\left[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right].
```

The same zero-mean identity lets us subtract a baseline $b(s_t)$ before multiplying by the log-probability gradient. At a fixed state, $b(s_t)$ is the same for all sampled actions, so its expected contribution is $b(s_t)\cdot0$. A good baseline reduces the variability between sampled updates. A common choice is the expected return from the state. If the baseline has trainable parameters, treat its value as constant in the policy update and train it through its own objective. The laboratory uses a two-step task with an exactly computable gradient to check the estimator's mean and variance.

```python
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
# Two-step MDP: at step 1 choose a1 in {0,1,2}; at step 2 choose a2 in {0,1}; reward R[a1, a2].
R = np.array([[1.0, 0.0], [0.5, 2.0], [0.0, 3.0]]) + 5.0                    # +5 makes baselines matter
def policy(theta): return softmax(theta[:3]), np.array([softmax(theta[3 + 2 * a:5 + 2 * a]) for a in range(3)])
def exact_grad(theta, eps=1e-6):
    def J(th): p1, p2 = policy(th); return sum(p1[a] * p2[a] @ R[a] for a in range(3))
    return np.array([(J(theta + eps * u) - J(theta - eps * u)) / (2 * eps) for u in np.eye(len(theta))])
def reinforce_sample(theta, r, baseline):
    p1, p2 = policy(theta)
    a1 = r.choice(3, p=p1); a2 = r.choice(2, p=p2[a1]); G = R[a1, a2]
    g = np.zeros_like(theta)
    g[:3] += (np.eye(3)[a1] - p1) * (G - (baseline if baseline else 0))          # grad log softmax = onehot - p
    g[3 + 2 * a1:5 + 2 * a1] += (np.eye(2)[a2] - p2[a1]) * (G - (baseline if baseline else 0))
    return g
theta = rng.normal(size=9); true = exact_grad(theta); r = np.random.default_rng(7)
p1, p2 = policy(theta); value = sum(p1[a] * p2[a] @ R[a] for a in range(3))
est_plain = np.array([reinforce_sample(theta, r, None) for _ in range(40_000)])
est_base = np.array([reinforce_sample(theta, r, value) for _ in range(40_000)])
se = lambda e: e.std(0) / math.sqrt(len(e))
assert np.all(np.abs(est_plain.mean(0) - true) < 4 * se(est_plain))
assert np.all(np.abs(est_base.mean(0) - true) < 4 * se(est_base))
assert est_base.var(0).sum() < 0.2 * est_plain.var(0).sum()
print("REINFORCE unbiased; baseline cuts gradient variance by a factor %.0f" % (est_plain.var(0).sum() / est_base.var(0).sum()))
```

## A denoising diffusion model, trained and sampled

A denoising diffusion probabilistic model (**DDPM**) learns to reverse a sequence of small corruptions. Let $x_0$ be a clean data vector, and let $\beta_t\in(0,1)$ determine how much noise we add at step $t$. Write $\alpha_t=1-\beta_t$. The forward step is $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\varepsilon_t$, where each $\varepsilon_t$ is an independent standard Gaussian vector.

Write $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$. The mean of $x_t$ conditional on $x_0$ is obtained by multiplying the previous mean by $\sqrt{\alpha_t}$, giving $\sqrt{\bar\alpha_t}x_0$. To see what happens to the variance, suppose the noise variance in $x_{t-1}$ is $1-\bar\alpha_{t-1}$ per coordinate. Scaling the old noise multiplies its variance by $\alpha_t$. The fresh noise adds $\beta_t$ because it is independent. The resulting variance is

```math
\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t,
```

which holds at $t=1$ as well because the conditional variance at $t=0$ is zero. A sum of independent Gaussian vectors is Gaussian, so a training example at any chosen noise level can be drawn in one operation as $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\thinspace\varepsilon$ with one standard Gaussian draw $\varepsilon$.

The training target is that sampled $\varepsilon$. The network takes the noisy vector and the step index, and minimises the mean squared error $\mathbb E\lVert\varepsilon-\varepsilon_\theta(x_t,t)\rVert^2$. The loss reweights the variational bound for the diffusion model. It also learns a score, the gradient of a log density with respect to $x_t$. The conditional Gaussian score is $-(x_t-\sqrt{\bar\alpha_t}x_0)/(1-\bar\alpha_t)=-\varepsilon/\sqrt{1-\bar\alpha_t}$. Averaging that conditional score over the possible clean inputs given $x_t$ gives the noisy-data score that the network estimates up to the known scale and sign.

For sampling, choose a schedule whose final signal contribution is small, draw $x_T$ from a standard Gaussian, and step backwards. At step $t$ the network's estimate gives the reverse mean $\big(x_t-\beta_t\varepsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}\big)/\sqrt{\alpha_t}$. Add random noise $\sigma_t z$ with a fresh standard Gaussian $z$ at intermediate steps. The first sampler below uses $\sigma_t^2=\beta_t$ and omits the fresh noise at the final step. The example learns a two-dimensional mixture where we can check both the frequency of each mode and where those modes are located.

```python
T = 100
betas = torch.linspace(1e-4, 0.05, T, dtype=torch.float32)
alphas = 1 - betas; abar = torch.cumprod(alphas, 0)
centres = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]]); weights = torch.tensor([0.5, 0.3, 0.2])
def sample_data(n, g):
    k = torch.multinomial(weights, n, replacement=True, generator=g)
    return centres[k] + 0.25 * torch.randn(n, 2, generator=g), k
g = torch.Generator().manual_seed(0)
# forward closed form: x_t has mean sqrt(abar) x0 and variance 1 - abar (checked for a fixed x0)
x0 = torch.tensor([[1.0, -1.0]]).repeat(200_000, 1); t_ = 60
xt = abar[t_].sqrt() * x0 + (1 - abar[t_]).sqrt() * torch.randn(x0.shape, generator=g)
assert torch.allclose(xt.mean(0), abar[t_].sqrt() * x0[0], atol=0.01) and torch.allclose(xt.var(0), 1 - abar[t_], atol=0.01)

net = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
                          torch.nn.Linear(128, 2)).float()
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(4000):
    x0b, _ = sample_data(512, g); tb = torch.randint(0, T, (512,), generator=g)
    eps = torch.randn(512, 2, generator=g)
    xtb = abar[tb, None].sqrt() * x0b + (1 - abar[tb, None]).sqrt() * eps
    loss = ((net(torch.cat([xtb, (tb[:, None].float() / T)], 1)) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    x = torch.randn(4000, 2, generator=g)
    for t in reversed(range(T)):
        e = net(torch.cat([x, torch.full((len(x), 1), t / T)], 1))
        x = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
        if t > 0: x = x + betas[t].sqrt() * torch.randn(x.shape, generator=g)
assign = torch.cdist(x, centres).argmin(1)
frac = torch.bincount(assign, minlength=3).float() / len(x)
means = torch.stack([x[assign == k].mean(0) for k in range(3)])
assert torch.allclose(frac, weights, atol=0.06) and torch.allclose(means, centres, atol=0.25)
print("DDPM ok: final loss %.3f, component weights" % loss.item(), np.round(frac.numpy(), 3), "target", weights.numpy())
```

**Choosing the reverse variance.** The sampler above uses $\sigma_t^2=\beta_t$. The other standard choice is the variance of the true posterior $q(x_{t-1}\mid x_t,x_0)$, $\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$, which is smaller. Ho et al. (2020) observed that the two give similar sample quality and that they are the optimal choices in two extreme cases: $\beta_t$ when the data are themselves standard normal, $\tilde\beta_t$ when the data are a single point, so they bracket the right amount of noise; Nichol and Dhariwal (2021) learn an interpolation between them, which matters when few sampling steps are used. With an imperfect noise predictor the choice shows in the spread of the samples. In the laboratory, the model trained above produces components with spreads 0.244, 0.246 and 0.255 with $\sigma_t^2=\beta_t$ (the data have 0.25) and 0.233, 0.223 and 0.244 with $\tilde\beta_t$, slightly too narrow, with the same component weights. Two other implementation details matter as much in practice: the exponential moving average of the weights used for sampling (Chapter 149), and the time embedding, which here is simply $t/T$ appended to the input, while image models use sinusoidal features.

```python
# The reverse-process variance: beta_t versus the posterior variance beta-tilde_t.
dv_g = torch.Generator().manual_seed(1506)
dv_btilde = torch.cat([betas[:1], betas[1:] * (1 - abar[:-1]) / (1 - abar[1:])])
def dv_sample(var, n=4000):
    with torch.no_grad():
        x = torch.randn(n, 2, generator=dv_g)
        for t in reversed(range(T)):
            e = net(torch.cat([x, torch.full((n, 1), t / T)], 1))
            x = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
            if t > 0: x = x + var[t].sqrt() * torch.randn(x.shape, generator=dv_g)
    k = torch.cdist(x, centres).argmin(1)
    spread = torch.stack([(x[k == j] - centres[j]).std(0).mean() for j in range(3)])
    return torch.bincount(k, minlength=3).float() / n, spread
dv_res = {name: dv_sample(v) for name, v in (("beta", betas), ("beta-tilde", dv_btilde))}
for name, (fr, sp) in dv_res.items():
    assert torch.allclose(fr, weights, atol=0.06)
assert dv_res["beta-tilde"][1].mean() < dv_res["beta"][1].mean()
print("DDPM reverse variance: per-component spread (data 0.25): sigma^2 = beta %s, beta-tilde %s"
      % (np.round(dv_res["beta"][1].numpy(), 3), np.round(dv_res["beta-tilde"][1].numpy(), 3)))
```

## Classifier-free guidance

A conditional diffusion model learns $\epsilon_\theta(x_t,t,c)$; *classifier-free guidance* (Ho and Salimans, 2022) trains the same network to be unconditional as well, by replacing the condition with a null token on a random 10 to 20 percent of training examples, and at sampling combines the two predictions,

```math
\tilde\epsilon=\epsilon_\theta(x_t,t,\varnothing)+s\big(\epsilon_\theta(x_t,t,c)-\epsilon_\theta(x_t,t,\varnothing)\big),
```

where $s=1$ is the conditional model, $s=0$ the unconditional one, and $s>1$ extrapolates (Ho and Salimans write $s=1+w$). Since $\epsilon_\theta=-\sqrt{1-\bar\alpha_t}\thinspace\nabla\log p_t$, the guided prediction corresponds to the score $\nabla\log p_t(x)+s\nabla\log p_t(c\mid x)$, the score at noise level $t$ of the tilted density $p_t(x)p_t(c\mid x)^s$: guidance raises the implicit classifier's probability to the power $s$. This is where the usual explanation stops and where the 2024 analyses begin. The tilted densities at different noise levels are not the noised versions of one tilted data distribution, because adding noise does not commute with raising to a power, so the sampler does not produce samples from $p_0(x)p_0(c\mid x)^s$. Chidambaram et al. (NeurIPS 2024) show in mixtures of Gaussians and of compactly supported distributions that guidance indeed does not sample the tilted distribution, that it pushes samples away from the other classes toward the extremes of their own class, and that with any error in the learned score, large guidance pushes samples off the support of the data. Bradley and Nakkiran (2024) show that, in the limit of small steps, DDPM with guidance is equivalent to a predictor–corrector method: a denoising step followed by Langevin corrector steps toward a sharpened distribution. Kynkäänniemi et al. (NeurIPS 2024) found that guidance is harmful at high noise levels and nearly useless at low ones, and that applying it only in a middle interval of noise levels improves results (on ImageNet-512 the FID of their model fell from 1.81 to 1.40).

**Implementation.** Training needs only the label dropout and one extra input value for the null condition. Sampling needs two network evaluations per step, which are batched together, so guidance doubles the sampling cost unless it is distilled into the model. Guidance applies unchanged to flow-matching models, with velocities in place of noise predictions (Chapter 24).

The laboratory trains a conditional model on three overlapping classes (centres $(-1,0)$, $(1,0)$ and $(0,1.5)$, standard deviation 0.5) and samples class 2. Without guidance ($s=0$) 20.8 percent of samples are nearest to class 2's centre, its share of the data. With the conditional model ($s=1$) the fraction is 0.911, close to the 0.934 of true class-2 data, with spread 0.504 (true 0.5) and the sample mean on the centre. At $s=3$ every sample is nearest to class 2's centre, the spread shrinks to 0.348, and the mean moves 0.46 away from the other two classes. At $s=7$ the mean moves further, by 0.62, and the spread grows again to 0.443: the samples are not concentrating on the class mode but being pushed away from the other classes, as the analyses predict.

```python
# Classifier-free guidance on a labelled mixture: adherence rises, diversity falls.
cf_g = torch.Generator().manual_seed(1507)
with torch.random.fork_rng():
    torch.manual_seed(1507)
    cf_net = torch.nn.Sequential(torch.nn.Linear(2 + 1 + 4, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
                                 torch.nn.Linear(128, 2)).float()
cf_opt = torch.optim.Adam(cf_net.parameters(), lr=2e-3)
cf_centres = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.5]])                  # overlapping classes, so guidance matters
def cf_in(x, t, c):                                          # c in {0, 1, 2}, or 3 = null (unconditional)
    return torch.cat([x, t[:, None].float() / T, torch.nn.functional.one_hot(c, 4).float()], 1)
for step in range(5000):
    k = torch.multinomial(weights, 512, replacement=True, generator=cf_g)
    x0b = cf_centres[k] + 0.5 * torch.randn(512, 2, generator=cf_g)
    tb = torch.randint(0, T, (512,), generator=cf_g); eps = torch.randn(512, 2, generator=cf_g)
    c = torch.where(torch.rand(512, generator=cf_g) < 0.15, torch.full_like(k, 3), k)    # drop the label 15% of the time
    xt_b = abar[tb, None].sqrt() * x0b + (1 - abar[tb, None]).sqrt() * eps
    cf_loss = ((cf_net(cf_in(xt_b, tb, c)) - eps) ** 2).mean()
    cf_opt.zero_grad(); cf_loss.backward(); cf_opt.step()
def cf_sample(cls, s, n=3000):
    with torch.no_grad():
        x = torch.randn(n, 2, generator=cf_g); c = torch.full((n,), cls); null = torch.full((n,), 3)
        for t in reversed(range(T)):
            tt = torch.full((n,), t)
            e_c, e_u = cf_net(cf_in(x, tt, c)), cf_net(cf_in(x, tt, null))
            e = e_u + s * (e_c - e_u)                                            # s = 1: conditional model, s > 1: guided
            x = (x - betas[t] / (1 - abar[t]).sqrt() * e) / alphas[t].sqrt()
            if t > 0: x = x + betas[t].sqrt() * torch.randn(x.shape, generator=cf_g)
    nearest = torch.cdist(x, cf_centres).argmin(1)
    return ((nearest == cls).float().mean().item(), (x - cf_centres[cls]).std(0).mean().item(),
            (x.mean(0) - cf_centres[cls]).tolist())
cf_res = {s: cf_sample(2, s) for s in (0.0, 1.0, 3.0, 7.0)}
assert cf_res[1.0][0] > cf_res[0.0][0] and cf_res[3.0][0] > cf_res[1.0][0] and cf_res[7.0][1] < cf_res[1.0][1]
cf_true = (torch.cdist(cf_centres[2] + 0.5 * torch.randn(100_000, 2, generator=cf_g), cf_centres).argmin(1) == 2).float().mean().item()
print("guidance scale s: (fraction nearest to class 2's centre, spread, mean offset from the centre): " +
      ", ".join("%g: (%.3f, %.3f, [%.2f, %.2f])" % (s, a_, b_, *m_) for s, (a_, b_, m_) in cf_res.items()) + "; true class-2 data: (%.3f, 0.5)" % cf_true)
```

## Training a GAN, and why it oscillates

A GAN alternates a discriminator update, which increases $\mathbb{E}\log D(x)+\mathbb{E}\log(1-D(G(z)))$, and a generator update, which with the *non-saturating* loss increases $\mathbb{E}\log D(G(z))$ so that its gradient does not vanish when the discriminator rejects fakes confidently (Chapter 23). It is a two-player game, and gradient methods for games do not inherit the convergence guarantees of minimisation. The simplest example that shows why is the *Dirac-GAN* of Mescheder, Geiger and Nowozin (2018). The data are a point mass at 0, the generator a point mass at $\theta$, the discriminator $D_\psi(x)=\sigma(\psi x)$, and the game value is $L(\theta,\psi)=f(\psi\theta)+f(0)$ with $f(t)=-\log(1+e^{-t})$, which the discriminator maximises over $\psi$ and the generator minimises over $\theta$. The unique equilibrium is $(\theta,\psi)=(0,0)$. The gradient vector field of simultaneous play is $(-\psi f'(\psi\theta),\ \theta f'(\psi\theta))$, whose Jacobian at the equilibrium is

```math
J=\begin{pmatrix}0&-f'(0)\\ f'(0)&0\end{pmatrix},\qquad f'(0)=\tfrac12,
```

with purely imaginary eigenvalues $\pm\frac i2$: the continuous dynamics circle the equilibrium without approaching it. *Simultaneous* gradient steps of size $h$ multiply the distance to the equilibrium by $\lvert1\pm\frac{ih}2\rvert=\sqrt{1+h^2/4}>1$ per step near it, so they spiral outwards. *Alternating* steps (update $\theta$, then $\psi$ with the new $\theta$) give a linear map with determinant one, which preserves area and, for small $h$, keeps the iterates on closed orbits: no divergence, but no convergence either. Adding the *R1 penalty* $\frac\gamma2\lVert\nabla_xD(x)\rVert^2$ on real data to the discriminator's loss adds $-\gamma\psi$ to its dynamics, which gives the Jacobian eigenvalues with negative real part $-\gamma/2$, and the iterates converge. This is the mechanism behind the practice of training GANs with alternating updates, gradient penalties on real data, and discriminator learning rates or step counts tuned separately from the generator's.

The laboratory runs the Dirac-GAN for 500 steps of size 0.1 from $(\theta,\psi)=(1,0)$. Simultaneous steps reach distance 1.756 (the linearised prediction is 1.867; the actual growth is slower because $f'$ decreases away from the equilibrium), alternating steps stay at 0.993, and simultaneous steps with R1 ($\gamma=1$) converge to $6\times10^{-10}$. It then trains a small GAN with the non-saturating loss, alternating Adam updates and R1 on the three-component mixture of the diffusion laboratory: after 3,000 steps the fractions of samples nearest each component are 0.498, 0.312 and 0.189 (the data have 0.5, 0.3 and 0.2) and 92 percent of samples lie within 0.75 of a centre. This is one seed of a small problem; GAN results vary across seeds far more than diffusion results, and a claim about a GAN recipe needs several.

```python
# The Dirac-GAN shows why simultaneous gradient play spirals, then a small GAN on a mixture.
def dirac(mode, h=0.1, steps=500, reg=0.0):
    th, ps = 1.0, 0.0; fp = lambda t: 1 / (1 + math.exp(t))      # f(t) = -log(1 + e^{-t}), f'(t) = sigmoid(-t)
    for _ in range(steps):
        if mode == "simultaneous":
            th, ps = th - h * ps * fp(ps * th), ps + h * (th * fp(ps * th) - reg * ps)
        else:
            th = th - h * ps * fp(ps * th); ps = ps + h * (th * fp(ps * th) - reg * ps)
    return math.hypot(th, ps)
dg_res = {"simultaneous": dirac("simultaneous"), "alternating": dirac("alternating"), "simultaneous + R1": dirac("simultaneous", reg=1.0)}
dg_pred = math.sqrt(1 + 0.1 ** 2 / 4) ** 500                           # linearised growth near the equilibrium
assert dg_res["simultaneous"] > 1.5 and 0.5 < dg_res["alternating"] < 1.5 and dg_res["simultaneous + R1"] < 1e-3
gn_g = torch.Generator().manual_seed(1508)
with torch.random.fork_rng():
    torch.manual_seed(1508)
    gn_G = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2)).float()
    gn_D = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.LeakyReLU(0.2), torch.nn.Linear(64, 64), torch.nn.LeakyReLU(0.2), torch.nn.Linear(64, 1)).float()
gn_oG = torch.optim.Adam(gn_G.parameters(), lr=1e-3, betas=(0.5, 0.999)); gn_oD = torch.optim.Adam(gn_D.parameters(), lr=1e-3, betas=(0.5, 0.999))
gn_bce = torch.nn.functional.binary_cross_entropy_with_logits
for step in range(3000):
    real, _ = sample_data(256, gn_g); fake = gn_G(torch.randn(256, 2, generator=gn_g))
    real.requires_grad_(True); d_real = gn_D(real)
    r1 = torch.autograd.grad(d_real.sum(), real, create_graph=True)[0].pow(2).sum(1).mean()   # R1 penalty on real data
    d_loss = gn_bce(d_real, torch.ones_like(d_real)) + gn_bce(gn_D(fake.detach()), torch.zeros(256, 1)) + 0.5 * r1
    gn_oD.zero_grad(); d_loss.backward(); gn_oD.step()
    g_loss = gn_bce(gn_D(gn_G(torch.randn(256, 2, generator=gn_g))), torch.ones(256, 1))     # non-saturating generator loss
    gn_oG.zero_grad(); g_loss.backward(); gn_oG.step()
with torch.no_grad():
    gn_x = gn_G(torch.randn(4000, 2, generator=gn_g))
gn_frac = torch.bincount(torch.cdist(gn_x, centres).argmin(1), minlength=3).float() / 4000
gn_close = (torch.cdist(gn_x, centres).min(1).values < 0.75).float().mean().item()
assert (gn_frac > 0.05).sum() >= 2
print("Dirac-GAN radius after 500 steps from 1: simultaneous %.3f (linearised prediction %.3f), alternating %.3f, simultaneous with R1 %.1e; "
      "2D GAN: mode fractions %s (target %s), %.0f%% of samples within 0.75 of a centre"
      % (dg_res["simultaneous"], dg_pred, dg_res["alternating"], dg_res["simultaneous + R1"], np.round(gn_frac.numpy(), 3), weights.numpy(), 100 * gn_close))
```

## Gibbs sampling

Markov chain Monte Carlo draws dependent samples whose distribution converges to a target known up to a constant. **Metropolis–Hastings** proposes a move and accepts it with probability $\min\big(1,\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}\big)$, which makes the chain satisfy detailed balance with respect to $\pi$ (Chapter 55 implements it with diagnostics). **Gibbs sampling** updates one coordinate at a time from its exact conditional distribution, a special case of Metropolis–Hastings whose acceptance probability is always one. For a bivariate normal with correlation $\rho$, the conditionals are $x_1\mid x_2\sim\mathcal{N}(\rho x_2,1-\rho^2)$, and the chain's lag-one autocorrelation of $x_1$ across sweeps is $\rho^2$; as $\rho\to1$ the chain moves slowly along the narrow ridge, the effective sample size $n\frac{1-\rho^2}{1+\rho^2}$ collapses, and reparameterisation or joint (blocked) updates become necessary. The test checks the stationary correlation, the autocorrelation formula and the effective sample size.

```python
def gibbs(rho, n, seed=0):
    r = np.random.default_rng(seed); x1 = x2 = 0.0; out = np.empty((n, 2)); s = math.sqrt(1 - rho ** 2)
    for i in range(n):
        x1 = rho * x2 + s * r.normal(); x2 = rho * x1 + s * r.normal(); out[i] = x1, x2
    return out
for rho in (0.5, 0.95):
    S = gibbs(rho, 200_000)[1000:]
    ac1 = np.corrcoef(S[:-1, 0], S[1:, 0])[0, 1]
    assert abs(np.corrcoef(S.T)[0, 1] - rho) < 0.01 and abs(ac1 - rho ** 2) < 0.01
ess_fraction = lambda rho: (1 - rho ** 2) / (1 + rho ** 2)
assert ess_fraction(0.99) < 0.011
print("Gibbs ok: lag-1 autocorrelation equals rho^2; ESS fraction at rho=0.99 is %.4f" % ess_fraction(0.99))
```

## Research directions, 2024–2026

Three lines of work bear on the implementations of this chapter. Low-communication training has moved from federated learning into pretraining: DiLoCo (Douillard et al., 2023) and Streaming DiLoCo (Douillard et al., 2025) train language models across islands of accelerators with hundreds of times less communication, and the analysis of local steps above explains both why this works for statistically similar shards and where it would fail. Pipeline schedules have been redesigned around the dependency structure of the backward pass: zero-bubble schedules (Qi et al., ICLR 2024) split it into input and weight gradients, and DeepSeek-V3's DualPipe (DeepSeek-AI, 2024) runs the pipeline in both directions to hide expert-parallel communication. And the theory of guidance has caught up with practice: classifier-free guidance does not sample the distribution it is usually said to sample (Chidambaram et al., 2024), it behaves as a predictor–corrector method (Bradley and Nakkiran, 2024), and restricting it to a middle interval of noise levels works better than applying it everywhere (Kynkäänniemi et al., 2024). The open questions follow from the derivations: how much heterogeneity local-step methods tolerate at scale, how to schedule communication and computation when the slowest link changes during a run, and what distribution a guided sampler actually targets and how to choose the guidance schedule from it.

## Interview questions with model answers

**"Data-parallel training on 64 GPUs gives a different loss curve from one GPU with the same global batch. Why?"** Possible reasons: per-worker batch-norm statistics; averaging per-worker mean losses with unequal token counts; different data order or sharding; non-deterministic reduction order (small differences that can grow); learning-rate scaling or warmup tied to the number of workers; or gradient clipping applied before the all-reduce (on local instead of global gradient norms).

**"Why is tensor parallelism kept inside a node and data parallelism across nodes?"** Tensor parallelism needs two all-reduces of activations per layer in each direction on the critical path, so it needs the highest bandwidth and lowest latency (NVLink); data parallelism communicates gradients once per step and overlaps the communication with the backward pass, so it tolerates the slower inter-node network.

**"How would you reduce the pipeline bubble?"** Increase the number of micro-batches per batch (bounded by the global batch size and memory), use interleaved virtual stages, balance the stages so that no device is slower than the others, or use fewer pipeline stages and more data or tensor parallelism.

**"Q-learning or SARSA?"** Q-learning learns the greedy policy's values from any behaviour data, which suits off-policy reuse but can be optimistic and unstable with function approximation (the deadly triad of function approximation, bootstrapping and off-policy learning); SARSA learns the values of the policy being followed, which is safer when exploration is costly.

**"Why predict the noise rather than the clean image in a diffusion model?"** The two are equivalent reparameterisations of the same mean, but predicting $\varepsilon$ gives a target of unit scale at every noise level, which makes the simple unweighted loss well conditioned; at high noise levels, predicting $x_0$ or the velocity $v$ can be better, and modern models choose among $\varepsilon$, $x_0$ and $v$ parameterisations with matching loss weights.

## Hard interview questions with worked answers

**Q1. "Our asynchronous trainer was stable with 8 workers and diverges with 64 at the same learning rate. Why?"** The staleness $\tau$ of each gradient grows with the number of workers. On a quadratic direction with curvature $h$ the delayed iteration $x_{t+1}=x_t-\eta hx_{t-\tau}$ is stable only for $\eta h<2\sin(\pi/(2(2\tau+1)))\approx\pi/(2\tau+1)$, so the admissible learning rate falls roughly as $1/\tau$, and the highest-curvature directions diverge first. Scale the learning rate down with the measured staleness, bound the staleness, or move to synchronous training with a larger batch.

**Q2. "We added top-1-percent gradient sparsification and training plateaus at a worse loss. Why, and what fixes it?"** Biased compression changes the fixed points: at the optimum the workers' local gradients are not zero, only their average is, and the average of their compressed versions is not zero. Error feedback keeps each worker's unsent residual and adds it to the next message; the virtual iterate $w-\bar e$ then performs exact gradient descent and the error shrinks with the step size. Also check that the compression pays: if communication was already overlapped with the backward pass, it only adds the cost of selecting the top $k$.

**Q3. "We train with DiLoCo-style local steps on data sharded by language. Which value of $H$, and what goes wrong if it is too large?"** With heterogeneous shards each worker drifts toward its own optimum between synchronisations; for quadratics the fixed point $(I-\bar M)^{-1}\frac1P\sum_i(I-M_i)c_i$ with $M_i=(I-\eta A_i)^H$ moves from the true minimiser at $H=1$ toward the plain average of local optima as $H$ grows. Choose $H$ as large as the communication budget requires and no larger; reduce heterogeneity by mixing data across workers, add control variates (SCAFFOLD) or tune the outer optimiser, and monitor the gap to a synchronous baseline on a small model.

**Q4. "Gradient clipping behaves differently on 64 GPUs than on one, although the loss is identical at step 0."** Clipping is applied to local gradients before the all-reduce instead of to the reduced gradient: local norms are larger than the global norm because they are noisier, so clipping triggers more often and changes the direction. Clip after the reduction (with sharded states, compute the global norm by reducing the squared norms of the shards). Small last-bit differences in the loss are expected from the summation order; a systematic difference in the clipping statistics is a bug.

**Q5. "Raising the guidance scale makes images more faithful to the prompt but oversaturated and less diverse. Explain and propose fixes."** Guidance extrapolates from the unconditional to the conditional prediction, which corresponds to raising the implicit classifier $p_t(c\mid x)$ to the power $s$ at every noise level. This sharpens each class and pushes samples away from other classes, and with any error in the learned scores it pushes samples off the data manifold, which appears as saturation; the sampler does not even target the tilted data distribution. Use a moderate scale, apply guidance only in a middle interval of noise levels, or use rescaled or distilled guidance; measure fidelity and diversity separately rather than one combined score.

**Q6. "The GAN's losses oscillate and never settle. Is that a bug?"** Not necessarily. In the Dirac-GAN the Jacobian of the game at its equilibrium has purely imaginary eigenvalues, so simultaneous gradient steps spiral away and alternating steps orbit. Convergence needs damping: a gradient penalty on real data (R1), which gives the eigenvalues a negative real part, or other regularisation of the discriminator. Evaluate the generator by sample metrics (precision, recall, FID), not by the losses, which do not decrease in a converging game.

**Q7. "Tabular Q-learning with a learning rate of 0.1 stops improving at a noticeable error. Why?"** A constant step violates $\sum\alpha_n^2< \infty$: the estimates keep fluctuating around $Q^\ast$ with a variance proportional to $\alpha$, so the error floor scales as $\sqrt\alpha$ (halving it needs a quarter of the step). Use per-pair steps $1/n^\omega$ with $\frac12< \omega<1$, or decay the step, while keeping exploration that visits every pair.

**Q8. "How would you cut the pipeline bubble from 20 percent without more micro-batches?"** With $p=8$ and $m=32$ the 1F1B bubble is $(p-1)/m=22$ percent of the ideal time. Interleaving $v=4$ chunks per device divides it by 4, at four times the activation transfers; zero-bubble scheduling fills the remaining slots with weight-gradient computations, at a small memory cost and with a post-hoc check instead of a barrier at the optimiser step; or reduce $p$ and use more tensor or data parallelism.

## Exercises

**Exercise 150.1.** With $p=8$ pipeline stages, how many micro-batches are needed to keep the bubble below 10 percent? What memory does 1F1B need compared with GPipe for that $m$?

*Solution.* $(p-1)/(m+p-1)<0.1$ gives $m>63$, so $m=64$. GPipe holds activations for 64 micro-batches on the first stage, 1F1B for 8.

**Exercise 150.2.** A 70-billion-parameter model is trained with mixed-precision Adam on 512 GPUs with ZeRO stage 3. How much model state does each GPU hold, and what dominates the remaining memory?

*Solution.* $16\times70\times10^9/512\approx2.2$ GB per GPU; the remaining memory is dominated by activations (and the temporarily gathered parameters of the layer in use), which are reduced with activation checkpointing and tensor or sequence parallelism.

**Exercise 150.3.** Show that a state-dependent baseline leaves the policy gradient unbiased.

*Solution.* $`\mathbb{E}_{a\sim\pi(\cdot\mid s)}[\nabla_\theta\log\pi_\theta(a\mid s)b(s)]=b(s)\sum_a\pi_\theta(a\mid s)\frac{\nabla_\theta\pi_\theta(a\mid s)}{\pi_\theta(a\mid s)}=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=b(s)\nabla_\theta1=0`$. The baseline must not depend on the action.

**Exercise 150.4.** Derive $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ from $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\varepsilon_t$.

*Solution.* By induction: if $x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{1-\bar\alpha_{t-1}}\varepsilon'$, then $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\varepsilon'+\sqrt{\beta_t}\varepsilon_t$; the sum of two independent zero-mean Gaussians has variance $\alpha_t-\alpha_t\bar\alpha_{t-1}+1-\alpha_t=1-\bar\alpha_t$.

**Exercise 150.5.** Derive the stability threshold of $x_{t+1}=x_t-\alpha x_{t-\tau}$ and evaluate it for $\tau=1$ and $\tau=2$.

*Solution.* On the boundary a root $z=e^{i\theta}$ of $z^{\tau+1}-z^\tau+\alpha=0$ satisfies $\alpha=z^\tau(1-z)=2\sin(\theta/2)e^{i((\tau+1/2)\theta-\pi/2)}$, which is real and positive when $(\tau+\frac12)\theta=\frac\pi2$; the smallest such $\alpha$ is $2\sin(\pi/(2(2\tau+1)))$. For $\tau=1$ it is $2\sin(\pi/6)=1$, and for $\tau=2$ it is $2\sin(\pi/10)=0.618$, the golden-ratio conjugate.

**Exercise 150.6.** Show that with error feedback $\tilde w_{t+1}=\tilde w_t-\eta\bar g(w_t)$ for $\tilde w=w-\bar e$, whatever the compressor.

*Solution.* $w_{t+1}=w_t-\bar c_t$ and $\bar e_{t+1}=\bar p_t-\bar c_t=\eta\bar g(w_t)+\bar e_t-\bar c_t$. Subtracting, $w_{t+1}-\bar e_{t+1}=w_t-\bar e_t-\eta\bar g(w_t)$. The compressor cancels, so only the size of the residual, which depends on the compressor's contraction factor, enters the convergence analysis.

**Exercise 150.7.** For local gradient descent on quadratics, show that $H=1$ recovers the minimiser of the average loss and find the limit as $H\to\infty$ when $\eta<2/\lambda_{\max}(A_i)$ for all $i$.

*Solution.* For $H=1$, $I-M_i=\eta A_i$ and $I-\bar M=\frac\eta P\sum_iA_i$, so $w_1=(\sum_iA_i)^{-1}\sum_iA_ic_i=w^\ast$. If every $\lVert I-\eta A_i\rVert<1$, then $M_i\to0$, and $w_H\to\frac1P\sum_ic_i$.

**Exercise 150.8.** Compute the eigenvalues of the linearised Dirac-GAN with R1 penalty $\gamma$, and the condition on the step $h$ for simultaneous gradient steps to converge.

*Solution.* $`J=\begin{pmatrix}0&-\frac12\cr \frac12&-\gamma\end{pmatrix}`$ has eigenvalues $\lambda=-\frac\gamma2\pm\sqrt{\frac{\gamma^2}4-\frac14}$, with real part $-\gamma/2$ when $\gamma<1$ and both real and negative when $\gamma\ge1$. The step matrix $I+hJ$ has eigenvalues $1+h\lambda$, which lie inside the unit circle when $\lvert1+h\lambda\rvert<1$ for both, for example $h< \gamma/(\lvert\lambda\rvert^2)$ for complex $\lambda$, since $\lvert1+h\lambda\rvert^2=1-h\gamma+h^2\lvert\lambda\rvert^2$; with $\gamma<1$, $\lvert\lambda\rvert^2=\frac14$ and the condition is $h<4\gamma$.

**Exercise 150.9.** With $p=8$ stages and $m=32$ micro-batches, compute the 1F1B bubble as a fraction of the total time and of the ideal time, and the same with interleaving $v=4$.

*Solution.* Without interleaving the idle fraction of the total time is $(p-1)/(m+p-1)=7/39=17.9$ percent, which is $(p-1)/m=21.9$ percent of the ideal compute time. With $v=4$ the idle time is divided by 4: $7/128=5.5$ percent of the ideal time, or $7/(128+7)=5.2$ percent of the total.

**Exercise 150.10.** A model runs on four pipeline stages with eight micro-batches. Each stage takes 2 ms for a forward pass and 4 ms for a backward pass. A set of saved activations for one micro-batch on the first stage takes 750 MiB, where one MiB is $2^{20}$ bytes. After reserving space for parameters and temporary buffers, the first device has 3,500 MiB available for those activations. Can GPipe or 1F1B run within that budget? If the last stage is changed and its backward pass takes 5 ms, can you still use the same elapsed-time estimate?

*Solution.* One complete forward and backward pass for one micro-batch uses $2+4=6$ ms of a stage's time, so each stage is busy for $8\times6=48$ ms. Under the equal-stage assumption, fill and drain add $(4-1)\times6=18$ ms, so the step takes $48+18=66$ ms before transfer overhead. The first stage holds $8\times750=6{,}000$ MiB for GPipe and $4\times750=3{,}000$ MiB for 1F1B. Only 1F1B fits the stated budget, with 500 MiB left. Once the last stage takes longer, the 66 ms calculation loses its equal-stage premise. That stage now needs $8(2+5)=56$ ms of busy time on its own. Use a schedule trace or an event simulation with the new stage times to account for waiting at each boundary.

```python
from fractions import Fraction

stages, microbatches = 4, 8
forward_ms, backward_ms = 2, 4
busy_ms = microbatches * (forward_ms + backward_ms)
idle_ms = (stages - 1) * (forward_ms + backward_ms)
assert busy_ms + idle_ms == 66
assert Fraction(idle_ms, busy_ms + idle_ms) == Fraction(3, 11)

activation_mib, budget_mib = 750, 3500
required_gpipe = microbatches * activation_mib
required_1f1b = min(microbatches, stages) * activation_mib
assert required_1f1b <= budget_mib < required_gpipe
assert budget_mib - required_1f1b == 500
```

## Fundamentals and follow-up

### Distributed and generative implementation

**Fundamentals.** A parallel simulation uses two workers. Why should its random draws be generated from distinct streams?

**Follow-up.** A nominal average of four rollouts includes two exact duplicates caused by repeated seeds. Explain the resulting evaluation issue and a recovery.

### Worked solutions

**Fundamentals.** Distinct streams avoid unintentionally duplicating trajectories. Reproducible stream keys let the same trial be repeated while maintaining distinct draws across workers.

**Follow-up.** The duplicate rollouts are dependent and give repeated trajectories disproportionate weight. Regenerate independent seed keys recorded by logical rollout, rerun the comparison at matched budgets, and compute uncertainty over genuinely independent runs or independent parent seeds. Keeping an identity for each rollout also distinguishes retries from independently requested samples.

## Further reading

Mohammad Shoeybi et al., "Megatron-LM" (2019), introduces the tensor-parallel MLP and attention split; Yanping Huang et al., "GPipe" (NeurIPS 2019), and Deepak Narayanan et al., "Efficient large-scale language model training on GPU clusters using Megatron-LM" (SC 2021) treat pipeline schedules; Samyam Rajbhandari et al., "ZeRO" (SC 2020); Richard Sutton and Andrew Barto, *Reinforcement Learning: An Introduction* (2nd edition, 2018), chapters 6 and 13, for Q-learning, SARSA and REINFORCE; Jonathan Ho, Ajay Jain and Pieter Abbeel, "Denoising diffusion probabilistic models" (NeurIPS 2020); Christian Robert and George Casella, *Monte Carlo Statistical Methods* (2004), for MCMC. Chapters 24, 27–29, 41–42 and 55 develop the theory.

For the material added in this edition: Frank Seide et al., "1-bit stochastic gradient descent and its application to data-parallel distributed training of speech DNNs" (Interspeech 2014); Sebastian Stich, Jean-Baptiste Cordonnier and Martin Jaggi, "Sparsified SGD with memory" (NeurIPS 2018); Sai Praneeth Karimireddy et al., "Error feedback fixes SignSGD and other gradient compression schemes" (ICML 2019) and "SCAFFOLD: stochastic controlled averaging for federated learning" (ICML 2020); Thijs Vogels, Sai Praneeth Karimireddy and Martin Jaggi, "PowerSGD" (NeurIPS 2019); Sebastian Stich, "Local SGD converges fast and communicates little" (ICLR 2019); Arthur Douillard et al., "DiLoCo: distributed low-communication training of language models" (arXiv:2311.08105, 2023) and "Streaming DiLoCo with overlapping communication" (arXiv:2501.18512, 2025); Feng Niu et al., "Hogwild!" (NeurIPS 2011); Penghui Qi, Xinyi Wan, Guangxing Huang and Min Lin, "Zero bubble (almost) pipeline parallelism" (ICLR 2024); DeepSeek-AI, "DeepSeek-V3 technical report" (arXiv:2412.19437, 2024); Christopher Watkins and Peter Dayan, "Q-learning" (*Machine Learning*, 1992); Eyal Even-Dar and Yishay Mansour, "Learning rates for Q-learning" (*JMLR*, 2003); Alexander Nichol and Prafulla Dhariwal, "Improved denoising diffusion probabilistic models" (ICML 2021); Jonathan Ho and Tim Salimans, "Classifier-free diffusion guidance" (2022); Muthu Chidambaram et al., "What does guidance do? A fine-grained analysis in a simple setting" (NeurIPS 2024); Arwen Bradley and Preetum Nakkiran, "Classifier-free guidance is a predictor-corrector" (arXiv:2408.09000, 2024; TMLR 2025); Tuomas Kynkäänniemi et al., "Applying guidance in a limited interval improves sample and distribution quality in diffusion models" (NeurIPS 2024); Lars Mescheder, Andreas Geiger and Sebastian Nowozin, "Which training methods for GANs do actually converge?" (ICML 2018).
