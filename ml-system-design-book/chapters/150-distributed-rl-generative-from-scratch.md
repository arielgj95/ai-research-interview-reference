# Distributed training, reinforcement learning and generative models from scratch

This chapter builds three kinds of programs at a size that one computer can check. The first part splits a training step over several workers. The second part learns from rewards: Q-learning, REINFORCE, PPO and GRPO. The third part generates samples: diffusion, flow matching, a GAN and Markov chain Monte Carlo.

The three parts share one habit. Before you trust a program, find a small case where you know the right answer, and compare. A parallel program must give the same gradient as one worker with all the data. A policy gradient must agree with the derivative of an objective that can be computed exactly. A generative model trained on three known clusters must return the three clusters in the right proportions. Many mistakes in these programs do not crash. They only give a slightly wrong update, and only such a comparison shows it.

You need to know what a derivative, a matrix product, a mean and a variance are. The other terms are explained when they appear. Earlier chapters contain the longer theory: Chapters 41 and 42 for parallel training, 27 to 29 for reinforcement learning, and 22 to 24 for generative models.

Run the Python blocks in order. The first one imports the libraries and fixes the random seeds. Your last digits can differ from the ones printed here, because libraries and processors round differently.

```python
import math
import numpy as np
import torch
torch.manual_seed(150); rng = np.random.default_rng(150)
```

## Data parallelism and gradient accumulation

Suppose one worker needs a second to compute the gradient of a batch. With two workers, each can take half of the batch. This is **data parallelism**: every worker has a full copy of the model with the same parameters, and each worker sees different examples.

The workers must then combine what they found, so that all copies make the same update. They do this with a **collective operation**, which is a communication step in which every worker of a group takes part. The most important one is the **all-reduce**. Every worker brings a tensor, and every worker receives the sum of all of them. Dividing the sum by the number of workers gives the mean.

**A small example.** The model is $\hat y=wx$ with $w=1$. The loss of one example is $\frac12(\hat y-y)^2$, so its gradient with respect to $w$ is $(\hat y-y)x$. The batch has the inputs $1,2,3,4$, and every target is $2$. The four gradients are

```math
(1-2)\cdot1=-1,\qquad(2-2)\cdot2=0,\qquad(3-2)\cdot3=3,\qquad(4-2)\cdot4=8.
```

One worker with the whole batch gets the mean $10/4=2.5$. Now give the first two examples to worker A and the last two to worker B. Worker A finds $-0.5$ and worker B finds $5.5$. Their mean is $5/2=2.5$, the same number.

**Why this works in general.** Let $P$ be the number of workers and $B$ the number of examples in the batch. Let $g_j$ be the gradient of example $j$, and let $S_i$ be the set of examples on worker $i$. Every worker has the same number of examples, $B/P$. So its local mean is its local sum divided by $B/P$, which is $\frac PB\sum_{j\in S_i}g_j$. Average these local means over the workers:

```math
\frac1P\sum_{i=1}^{P}\Big(\frac PB\sum_{j\in S_i}g_j\Big)
=\frac1B\sum_{i=1}^{P}\sum_{j\in S_i}g_j
=\frac1B\sum_{j=1}^{B}g_j.
```

In the first step the two factors $P$ cancel. In the second step, going through all workers and all their examples means going through every example once. The result is the ordinary mean over the batch.

**When the shares are unequal.** Give worker A only the first example and worker B the other three. The local means are $-1$ and $11/3=3.67$. Their plain average is $1.33$, which is wrong, because the single example of A counts as much as three examples of B. The right combination gives each worker a weight equal to its share of the examples: $\frac14\cdot(-1)+\frac34\cdot\frac{11}3=2.5$.

This matters for language models. Their loss is a mean over **valid tokens**, the tokens that count in the loss. Padding does not count. Two workers with the same number of sequences can have very different numbers of valid tokens. The safe recipe has three steps. Every worker computes the *sum* of its token losses. All workers add up their numbers of valid tokens with an all-reduce. Then every gradient sum is divided by this global number.

One more detail causes real bugs. Libraries for data parallelism usually compute the average of the workers' gradients themselves. If you already divided by the global token count, you must multiply the local loss by the number of workers, so that the library's division by $P$ is cancelled.

**Gradient accumulation** is the same idea on one device, spread over time. If a batch does not fit in memory, cut it into **micro-batches**. Compute the gradient of each one, add the gradients up, divide by the total number of examples or tokens, and only then update the parameters. If you update after every micro-batch, the second gradient is measured at other parameters, and you have simply trained with a smaller batch.

**When the equality fails.** The proof needs the loss of an example to be the same, whichever worker computes it. Batch normalisation breaks this. It uses the mean and variance of the examples that are processed together, so an example gets a different output in a smaller group. The usual repair is synchronised batch normalisation, which computes these statistics over all workers. Layer normalisation has no such problem, because it uses only one example.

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

The tokens in this test are split $10,200,35,3$. The plain average of the four means is wrong by $0.046$. The weighted one is correct to the last digits.

### Practice: two ranks with 3 tokens and 1 token

In a distributed program each process has a number, called its **rank**. Rank A has three valid tokens whose gradient contributions are $2,2,2$. Rank B has one valid token with the contribution $-2$.

Averaging the two local means gives $(2-2)/2=0$: the model would not learn anything from this batch. The correct mean over tokens is $(2+2+2-2)/4=1$.

If the library averages the ranks, let rank A use the loss sum times $2/4$ and rank B do the same, where 2 is the number of ranks and 4 is the global number of tokens. Rank A then has the gradient $6\cdot\frac24=3$, rank B has $-2\cdot\frac24=-1$, and the library's average is $(3-1)/2=1$. That is right.

If the global count is zero, all ranks must agree to skip the update. Take this decision from the *global* count. If one rank skips a communication step because its own count is zero, while the others wait for it, the program hangs.

### Testing data-parallel code without a cluster

You can find most of these bugs on one machine. Simulate the workers one after the other in a single process, and compare the result with one computation on all the data. There are two kinds of differences, and a good test separates them.

**Real bugs: a large difference.** A typical one concerns **gradient clipping**. Clipping limits the length of the gradient. If the length $\lVert g\rVert$ is larger than a threshold $c$, the gradient is multiplied by $c/\lVert g\rVert$. The rule is meant for the *global* gradient. So first reduce, then clip.

Look at two workers with the one-dimensional gradients $4$ and $-2$, and the threshold $1$. The mean is $1$, which needs no clipping, so the correct update uses $1$. If each worker clips first, they have $1$ and $-1$, and the mean is $0$. The update has disappeared. In general the gradient of a single worker is noisier than the average, so it is usually longer, and local clipping acts too often.

The test below uses eight simulated workers and the threshold 1. Clipping first gives an update of length $0.818$ in place of $1.000$. The direction is nearly the same here (the cosine is $0.9988$), so a look at the direction alone would not reveal the mistake.

**Rounding: a tiny difference.** Computers round after every addition, so $(a+b)+c$ and $a+(b+c)$ can differ in the last digits. Another number of workers means another order of additions. In the test, the sum of a million random numbers in 32-bit floating point is $839.985413$, $839.985229$, $839.985535$ and $839.985291$ for 1, 2, 8 and 64 parts. The 64-bit value is $839.985484$. Nothing is broken here.

Such small differences can grow during a long training run. So do not demand that two different layouts give the same bits. Demand it only for the *same* layout with deterministic operations. Between layouts, compare one gradient or the parameters after one step, with a tolerance that fits the precision. Comparing two loss curves after thousands of steps shows little: they may separate without any bug, and a small bug may not be visible.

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

### Write a ring all-reduce

How do the workers actually build the sum? One simple way is to send everything to a single worker, which adds and sends the result back. That worker becomes a bottleneck: with $P$ workers it has to receive $P-1$ full gradients. The **ring all-reduce** spreads the work evenly. Each worker sends only to its right neighbour and receives only from its left one.

Take three workers and cut every vector into three chunks.

| Worker | Chunk 0 | Chunk 1 | Chunk 2 |
| --- | --- | --- | --- |
| A | 1 | 2 | 3 |
| B | 10 | 20 | 30 |
| C | 100 | 200 | 300 |

The first phase is called **reduce-scatter**. In step 1, A sends its chunk 0 to B, B sends its chunk 1 to C, and C sends its chunk 2 to A, all at the same time. The receiver adds what arrives. So B now has $10+1=11$ in chunk 0, C has $200+20=220$ in chunk 1, and A has $3+300=303$ in chunk 2. In step 2, everyone passes on the chunk that it has just updated. C now has $100+11=111$ in chunk 0, A has $2+220=222$ in chunk 1, and B has $30+303=333$ in chunk 2. Each chunk is now complete on exactly one worker.

The second phase is called **all-gather**. The finished chunks travel around the ring for two more steps. This time the receiver replaces its old chunk and does not add. At the end every worker has $111,222,333$.

With $P$ workers each phase takes $P-1$ steps, and each step sends one chunk, which is $1/P$ of the vector. So a worker sends $2(P-1)/P$ times the size of the vector. For three workers that is $4/3$ of three numbers, which is the four numbers we just counted. For many workers it approaches twice the vector size and does not grow any further.

```python
def ring_all_reduce(vectors):
    """Return each worker's result and the number of values each worker sent."""
    P = len(vectors)
    if P == 0 or any(np.shape(v) != np.shape(vectors[0]) or np.ndim(v) != 1 for v in vectors):
        raise ValueError("give one vector per worker, all of the same length")
    data = [np.array_split(np.array(v, float), P) for v in vectors]     # copies, cut into P chunks
    sent = [0] * P
    for phase in ("reduce", "gather"):
        for step in range(P - 1):
            messages = []
            for i in range(P):                                  # first read all messages: sends are simultaneous
                k = (i - step + (phase == "gather")) % P
                messages.append((k, data[i][k].copy())); sent[i] += data[i][k].size
            for i, (k, chunk) in enumerate(messages):
                right = (i + 1) % P
                data[right][k] = data[right][k] + chunk if phase == "reduce" else chunk
    return [np.concatenate(d) for d in data], sent

ring_out, ring_sent = ring_all_reduce([[1, 2, 3], [10, 20, 30], [100, 200, 300]])
assert all(np.array_equal(v, [111, 222, 333]) for v in ring_out) and ring_sent == [4, 4, 4]
ring_r = np.random.default_rng(1510)
for P_ in (1, 2, 5, 8):                                         # also lengths that P does not divide
    for n_ in (1, 7, 40):
        vs = ring_r.normal(size=(P_, n_))
        out, sent_ = ring_all_reduce(vs)
        assert all(np.allclose(v, vs.sum(0)) for v in out) and sum(sent_) == 2 * (P_ - 1) * n_
print("ring all-reduce ok; values sent per worker in the example:", ring_sent)
```

Two details are easy to miss. All messages of a step are read before any chunk is changed, because real workers send at the same time. And the length need not be divisible by $P$, so some chunks can be one number longer than others, or even empty. A real program uses the version in a communication library such as NCCL. But writing the ring once makes its cost easy to remember, and we need that cost below.

## Tensor parallelism

Data parallelism does not help if the model itself is too large for one device. **Tensor parallelism** splits the matrices inside a layer.

Look at the feed-forward block of a Transformer. Each row of the matrix $X$ is the input vector of one token. The block computes $Y=\mathrm{GELU}(XA)B$. The matrix $A$ makes the vector wider, GELU is an activation function applied to every number on its own, and $B$ makes the vector narrow again. The numbers after the activation are called hidden features.

**A small example.** To calculate by hand, use ReLU in place of GELU: negative numbers become 0 and the others stay. Let

```math
X=\begin{bmatrix}1&2\end{bmatrix},\qquad
A=\begin{bmatrix}1&-1\\0.5&1\end{bmatrix},\qquad
B=\begin{bmatrix}2\\3\end{bmatrix}.
```

Then $XA$ has the entries $1\cdot1+2\cdot0.5=2$ and $1\cdot(-1)+2\cdot1=1$. ReLU keeps both. The output is $2\cdot2+1\cdot3=7$.

Give device 1 the first *column* of $A$ and the first *row* of $B$. It can compute the hidden feature $2$ and the contribution $2\cdot2=4$ completely alone. Device 2 has the second column and the second row, and computes $1\cdot3=3$. One addition across the devices gives $4+3=7$.

Now try the other split, by rows of $A$. Device 1 has $x_1=1$ and the first row, and gets $(1,-1)$. Device 2 has $x_2=2$ and the second row, and gets $(1,2)$. These are only parts of the hidden features. The true ones are the sum, $(2,1)$. If each device applies ReLU to its own part, we get $(1,0)+(1,2)=(2,2)$ and the output $2\cdot2+2\cdot3=10$, which is wrong. The activation of a sum is not the sum of the activations. This split needs a communication step *before* the activation.

**The general formula.** Device $i$ holds a block of columns $A_i$ and the matching block of rows $B_i$. It computes $H_i=\mathrm{GELU}(XA_i)$ without any communication. Multiplying the joined hidden features by the stacked rows gives a sum over the devices:

```math
Y=\begin{bmatrix}H_1&\cdots&H_P\end{bmatrix}
\begin{bmatrix}B_1\\\vdots\\B_P\end{bmatrix}
=\sum_{i=1}^{P}H_iB_i.
```

So the forward pass needs one all-reduce, at the end. Attention can be split in the same way: every device takes some whole attention heads, and the output projection is split by rows. A Transformer block then needs two all-reduces in the forward pass, one for attention and one for the feed-forward block. The backward pass needs two more, as we see next.

The devices cannot continue until these sums are ready, and this happens in every layer. That is why the devices of a tensor-parallel group should sit close together, usually in one machine with a fast connection.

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

**The backward pass.** Let $L$ be the loss, a single number. Let $G=\partial L/\partial Y$ be the gradient that arrives from the later layers. It has the same shape as $Y$. Because $Y$ is a plain sum of the parts $H_iB_i$, every part receives the same $G$.

What is the gradient of a matrix product? Look at one entry, $Y_{ac}=\sum_kH_{ak}B_{kc}$. The number $B_{kc}$ appears in column $c$ of $Y$, for every row $a$, each time multiplied by $H_{ak}$. The chain rule adds up these effects: $\sum_aH_{ak}G_{ac}$, which is an entry of $H^\top G$. In the same way, the gradient for $H_{ak}$ is $\sum_cG_{ac}B_{kc}$, an entry of $GB^\top$. The shapes confirm this, because each gradient must have the shape of its own matrix.

Now apply it on device $i$. Write $Z_i=XA_i$ for the numbers before the activation, and $D_i$ for the gradient of $L$ with respect to $Z_i$. The activation acts on single numbers, so its derivative multiplies entry by entry, written $\odot$:

```math
\frac{\partial L}{\partial B_i}=H_i^\top G,\qquad
D_i=(GB_i^\top)\odot\mathrm{GELU}'(Z_i),\qquad
\frac{\partial L}{\partial A_i}=X^\top D_i .
```

All three need only what device $i$ already has. The gradients of the weights are local. The input $X$ is different, because *all* devices used it. Each one finds only its own part $D_iA_i^\top$ of the gradient, and the full gradient is the sum of these parts. This sum is the all-reduce of the backward pass.

There is a nice symmetry. Where the forward pass copies $X$ to all devices, the backward pass must add. Where the forward pass adds, the backward pass copies $G$. The Megatron-LM system places one small operator at each of these two points. If the hidden states are also split along the sequence, each all-reduce is replaced by its two halves: a reduce-scatter where the layer ends, and an all-gather where the next one begins.

The code compares every formula with PyTorch's automatic differentiation of the block without a split.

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

There is a third way to split a model. **Pipeline parallelism** gives each device some consecutive layers, called a **stage**. The data go through the stages like a product through an assembly line. If a whole batch went through at once, only one device would work at a time. So the batch is cut into micro-batches, and several of them are on the way together.

**A small example.** Two stages process three micro-batches, and we look only at the forward pass.

| Time slot | Stage 1 | Stage 2 |
| --- | --- | --- |
| 1 | micro-batch 1 | idle |
| 2 | micro-batch 2 | micro-batch 1 |
| 3 | micro-batch 3 | micro-batch 2 |
| 4 | idle | micro-batch 3 |

This takes 4 slots, and each stage works in 3 of them. A quarter of the time is lost. The lost part is called the **pipeline bubble**.

**The general count.** Let $p$ be the number of stages and $m$ the number of micro-batches. The first micro-batch needs $p$ slots to pass through all stages. After that, one more finishes in every slot, so the other $m-1$ need $m-1$ slots. Together these are $m+p-1$ slots, and a stage works in $m$ of them.

In the schedule called **GPipe**, all forward passes come first, and then all backward passes run through the stages in the opposite direction with the same count. Let a stage need the time $t_f$ for one forward pass and $t_b$ for one backward pass, and ignore the time for sending. The whole step takes $(m+p-1)(t_f+t_b)$, and a stage works for $m(t_f+t_b)$. The common factor cancels, and the idle part is

```math
\frac{(m+p-1)-m}{m+p-1}=\frac{p-1}{m+p-1}.
```

For $p=4$ and $m=8$ this is $3/11$, or 27 percent. With $m=32$ it is $3/35$, or 8.6 percent. More micro-batches make the bubble smaller.

**The price is memory.** The backward pass needs the numbers that the forward pass computed, called **activations**. In GPipe the first stage has finished the forward pass of all $m$ micro-batches before the first backward pass comes back, so it must store $m$ sets of activations. The schedule **1F1B** ("one forward, one backward") starts the backward pass of a micro-batch as soon as it can, and then alternates. The bubble is the same, but a set of activations is deleted earlier. The first stage never holds more than $p$ sets, or $m$ if $m$ is smaller. With 4 stages and 32 micro-batches that is 4 sets in place of 32.

The code does not use these formulas. It simulates every operation, with a backward pass that takes twice as long as a forward pass, and then checks that time and memory agree with the formulas.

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

**Interleaving** makes the bubble smaller without more micro-batches (Narayanan et al., 2021). Each device gets $v$ smaller pieces of the model that do not follow each other. With 16 layers, 4 devices and $v=2$, device 1 holds the layers 1–2 and 9–10. Each piece needs only $1/v$ of the time of a full stage.

Why does this help? The idle time comes from filling and emptying the pipeline. The last device waits until the first micro-batch has passed the $p-1$ devices before it. Now each of these $p-1$ steps is $v$ times shorter. When the first micro-batch comes back to device 1 for its second piece, $p$ short steps have passed, and in this time device 1 has computed the first piece of $p$ micro-batches. For this pattern to fit, $m$ should be a multiple of $p$.

So the idle time falls from $(p-1)(t_f+t_b)$ to this value divided by $v$. Compare it with the useful time $m(t_f+t_b)$. The ratio falls from $(p-1)/m$ to $(p-1)/(vm)$. For $p=8$ and $m=32$ it is $7/32=21.9$ percent, and with $v=4$ it is $7/128=5.5$ percent. The price is $v$ times as many transfers between the devices.

Be careful with percentages here. $(p-1)/m$ compares the idle time with the *useful* time. $(p-1)/(m+p-1)$ compares it with the *total* time. For the same example the second number is $7/39=17.9$ percent. Always say which one you mean.

**Zero-bubble schedules** (Qi et al., 2024) use a fact that we saw in the last section. The backward pass of a layer computes two things: the gradient for the layer's *input* and the gradient for its *weights*. The previous stage is waiting for the first one. Nobody waits for the second one until the optimiser step at the end. So the schedule computes the input gradients as early as possible and moves the weight gradients into time slots that would be idle. The authors report up to 23 percent more throughput than 1F1B with a similar memory limit, and up to 31 percent if more memory is allowed.

There is one more obstacle. Before the update, all stages normally wait for a common decision, for example the global gradient norm. The authors let the stages continue and check afterwards, and undo the update if it turns out to be wrong.

DeepSeek-V3 uses a schedule called *DualPipe* (DeepSeek-AI, 2024). It sends micro-batches into the pipeline from both ends and lets communication and computation run at the same time. This description follows the summary in the report.

## Memory of data-parallel, ZeRO and FSDP training

How much memory does a training run need, before any data? Count the bytes for one parameter. A common setup uses two number formats: BF16 with 2 bytes and FP32 with 4 bytes. With the Adam optimiser, each parameter needs four things. The weight that the forward pass uses takes 2 bytes (BF16), and its gradient takes another 2 bytes. A precise copy of the weight, called the **master weight**, takes 4 bytes (FP32). It is needed because a tiny update would be lost by rounding if we added it to the BF16 weight. Finally, Adam keeps two running averages for each parameter, with 4 bytes each, so 8 bytes.

The sum is $2+2+4+8=16$ bytes. A model with 7 billion parameters needs $7\times10^9\times16=112\times10^9$ bytes, or 112 GB, where 1 GB is $10^9$ bytes. In plain data parallelism *every* device stores all of this.

That is a waste, because all copies are the same. **ZeRO** removes it step by step. With $N$ workers, each worker stores only one part in $N$ of some of these numbers. This is called **sharding**. The optimiser state with the master weight has $4+8=12$ bytes.

| Stage | What is sharded | Bytes per parameter on one worker | 7B model, $N=64$ |
| --- | --- | --- | --- |
| 0 | nothing | $2+2+12=16$ | 112 GB |
| 1 | optimiser state | $2+2+12/N$ | 29.3 GB |
| 2 | optimiser state, gradients | $2+14/N$ | 15.5 GB |
| 3 | optimiser state, gradients, weights | $16/N$ | 1.75 GB |

For stage 1, insert $N=64$: $4+12/64=4.1875$ bytes, times $7\times10^9$, is 29.3 GB.

Stage 3 raises a question. How can a device compute with a layer if it holds only $1/64$ of the weights? It collects them just in time. **FSDP** in PyTorch works like this. Before the forward pass of a layer, an all-gather brings the full weights. After it, they are deleted again. Before the backward pass they are gathered a second time. After it, a reduce-scatter adds the gradients of all workers and leaves each worker with its own part.

These are three operations: two all-gathers and one reduce-scatter. We saw above that a ring all-reduce is one reduce-scatter plus one all-gather, so each operation costs half an all-reduce. Together they cost $3/2$ all-reduces. FSDP therefore sends about 1.5 times as much as plain data parallelism, if weights and gradients use the same number format.

The table is not the whole memory. The peak also contains the full weights of the layer that is being used, perhaps those of the next layer that is loaded in advance, the activations, and temporary buffers. A run can fail although the table says that it fits.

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

A simple model says that sending $n$ bytes takes the time

```math
\alpha+\frac n\beta .
```

Here $\alpha$ is the **latency**, a fixed delay for each message, and $\beta$ is the **bandwidth** in bytes per second. The model ignores much, but it explains which algorithm is good for which message.

**The ring.** With $p$ devices the ring all-reduce has $2(p-1)$ steps, and each step sends $n/p$ bytes. So it takes

```math
2(p-1)\alpha+2\thinspace\frac{p-1}p\thinspace\frac n\beta .
```

Take $n=1$ GB, $\beta=100$ GB/s and $\alpha=5$ microseconds. Sending 1 GB once takes 10 ms. With 8 devices the second part is $2\cdot\frac78\cdot10=17.5$ ms, and the first part is only $14\cdot5$ microseconds, or $0.07$ ms. With 1,024 devices the second part is nearly the same, $20.0$ ms. But the first part is now $2046\cdot5$ microseconds, which is $10.2$ ms, a third of the total.

**A tree** first adds pairs of devices, then pairs of pairs, and sends the result back the same way. This needs only $2\log_2p$ steps, rounded up, but each step sends the full $n$ bytes. For a small message of 1 kB and 64 devices, the tree takes $12$ steps of about 5 microseconds, so 60 microseconds. The ring takes $126$ steps, so 630 microseconds. For a large message the tree sends too much and loses.

This explains two habits of real systems. They use trees, or a mixture of both, when messages are small or groups are very large. And they put many small gradients together into one large message, called a **bucket**, so that the fixed delay is paid only once.

**All-to-all** is another collective. Every device sends a *different* part to every other device. Mixture-of-experts models use it to send tokens to the devices that hold their experts (Chapter 42). Its limit is the bandwidth between the two halves of the network, called the bisection bandwidth.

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

Sometimes the network is the slow part, and the accelerators wait for it. There are three ways to reduce the waiting. You can send less in each step. You can communicate less often. Or you can stop waiting for each other. All three change the training algorithm itself. An interviewer will ask what exactly changes, and small examples answer this well.

### Gradient compression and error feedback

A **compressor** turns a gradient into a message that is cheaper to send. **Top-$`k`$** keeps the $k$ entries with the largest absolute values and sets the others to zero. Other methods send only the signs, use fewer bits per number, or send two thin matrices whose product is close to the gradient (PowerSGD; Vogels et al., 2019).

**What goes wrong.** Suppose the parameters are already perfect. The average gradient is then zero. But the gradients of the *single* workers are usually not zero, because each worker has different data. Take three workers with these gradients at the best point:

```math
g_1=(3,1),\qquad g_2=(-2,1),\qquad g_3=(-1,-2).
```

They add up to $(0,0)$. Now each worker sends only its largest entry: $(3,0)$, $(-2,0)$ and $(0,-2)$. These add up to $(1,-2)$. So the update is not zero, and training walks away from the best point. A smaller learning rate makes the steps smaller, but it does not make this wrong direction disappear. The final error does not go to zero.

**The repair is error feedback** (Seide et al., 2014; Stich, Cordonnier and Jaggi, 2018; Karimireddy et al., 2019). Each worker remembers what it did not send, and adds it to the next message. Let one worker have the gradient $(3,2)$ in every step, let the learning rate be 1, and send only one entry.

| Step | New gradient plus remainder | Sent | New remainder |
| --- | --- | --- | --- |
| 1 | $(3,2)+(0,0)=(3,2)$ | $(3,0)$ | $(0,2)$ |
| 2 | $(3,2)+(0,2)=(3,4)$ | $(0,4)$ | $(3,0)$ |
| 3 | $(3,2)+(3,0)=(6,2)$ | $(6,0)$ | $(0,2)$ |

After three steps the worker has sent $(9,4)$, and $(0,2)$ is waiting. Together they are $(9,6)$, exactly three times the gradient. Nothing is lost. It only arrives later. Without the memory, the second entry would never have been sent.

**The same argument with symbols.** Let $w_t$ be the parameters at step $t$ and $\eta$ the learning rate. Let $\bar g(w_t)$ be the average of the workers' gradients, $\bar e_t$ the average of their remainders, and $\bar c_t$ the average of the messages. The bar always means "average over the workers". Three facts describe one step:

```math
\bar p_t=\eta\bar g(w_t)+\bar e_t,\qquad
w_{t+1}=w_t-\bar c_t,\qquad
\bar e_{t+1}=\bar p_t-\bar c_t .
```

The first is what the workers would like to send. The second is the update with what they did send. The third is what stays behind. Now look at the point $\tilde w_t=w_t-\bar e_t$. This is where the parameters would be if everything waiting had already been applied. Subtract the third equation from the second. The message $\bar c_t$ cancels:

```math
\tilde w_{t+1}=w_{t+1}-\bar e_{t+1}=w_t-\bar p_t
=w_t-\bar e_t-\eta\bar g(w_t)=\tilde w_t-\eta\bar g(w_t).
```

So $\tilde w$ makes ordinary gradient steps without any compression. There is only one difference: the gradient is measured at $w_t$, and not at $\tilde w_t$. The distance between the two points is the remainder. If the remainder stays small, the method behaves almost like ordinary gradient descent.

**Does it stay small?** For top-$`k`$ it does. Among $d$ entries, the $k$ largest contain at least the fraction $\delta=k/d$ of the squared length, because their average square is at least the average over all entries. So after sending, at most the fraction $1-\delta$ of the squared length is left. In every step the old remainder shrinks a little and a new part of size about $\eta G$ is added, where $G$ limits the length of a gradient. The two effects balance at a size of order $\eta G/\delta$. This is proportional to the learning rate $\eta$. So with feedback a smaller learning rate really gives a smaller final error.

**When it is worth it.** Top-$`k`$ sends $k$ values and also their $k$ positions. Finding the largest entries takes time. And different workers choose different positions, so the messages do not fit into a simple ring all-reduce. If the communication was already hidden behind the backward pass, compression makes training slower and gains nothing.

In the test, four workers have different regression problems with 50 parameters, and each sends 5 entries per step. The table shows the average distance to the best point near the end.

| Learning rate | Without feedback | With feedback |
| --- | --- | --- |
| 0.08 | 4.01 | 0.87 |
| 0.04 | 4.03 | 0.44 |
| 0.02 | 4.03 | 0.22 |

Without feedback, a smaller learning rate does not help. With feedback, half the learning rate gives half the error, as the argument says.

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

In **local SGD**, each worker makes $H$ steps alone, only with its own data. Then all workers average their *parameters* and continue from the average. They communicate $H$ times less often.

If all workers have similar data, they walk in similar directions, and the method works much like training with large batches (Stich, 2019). If the data differ, each worker walks towards the best point for its *own* data. This is called **client drift**. The name comes from federated learning, where the workers are called clients.

**A small example.** There is one parameter $w$ and two workers with the losses

```math
f_1(w)=\tfrac12w^2,\qquad f_2(w)=\tfrac32(w-4)^2 .
```

Worker 1 wants $w=0$ and worker 2 wants $w=4$. The derivative of the sum is $w+3(w-4)=4w-12$, so the best common point is $w=3$. It is closer to 4 because the second loss is three times as steep.

Use the learning rate $0.25$. A step of worker 1 gives $w-0.25w=0.75w$. A step of worker 2 multiplies the distance to 4 by $1-0.25\cdot3=0.25$. Start both at the correct point $w=3$.

With $H=1$, worker 1 goes to $2.25$, and worker 2 goes from distance $-1$ to distance $-0.25$, so to $3.75$. The average is $3$. The best point stays where it is, as it should.

With $H=2$, worker 1 reaches $0.75^2\cdot3=1.6875$, and worker 2 reaches $4-0.0625=3.9375$. The average is $2.81$. The method walks away from the best point, and after many rounds it stops at $2.73$. With very many local steps, each worker reaches its own best point, and the average is $(0+4)/2=2$. The method then ignores that one loss is steeper than the other.

**The general formula.** Let worker $i$ have the loss $f_i(w)=\frac12(w-c_i)^\top A_i(w-c_i)$. Here $w$ is a vector, $c_i$ is the best point of this worker, and the matrix $A_i$ says how steep its loss is in each direction. Its gradient is $A_i(w-c_i)$. One local step therefore multiplies the distance $w-c_i$ by the matrix $I-\eta A_i$, where $I$ is the identity matrix. After $H$ steps the factor is $M_i=(I-\eta A_i)^H$. The worker ends at $c_i+M_i(w-c_i)=M_iw+(I-M_i)c_i$. With $\bar M$ for the average of the $M_i$ over the $P$ workers, one round changes the common point $w$ into

```math
\bar Mw+\frac1P\sum_{i=1}^{P}(I-M_i)c_i .
```

The method stops moving at the point $w_H$ that this rule does not change. Set the result equal to $w_H$, bring $\bar Mw_H$ to the other side, and solve:

```math
w_H=(I-\bar M)^{-1}\frac1P\sum_{i=1}^{P}(I-M_i)c_i .
```

Check it with the example and $H=2$. There $M_1=0.5625$ and $M_2=0.0625$, so $\bar M=0.3125$. The sum has only the part $0.9375\cdot4=3.75$, and half of it is $1.875$. Dividing by $1-0.3125=0.6875$ gives $2.73$. This is the number from above.

The code does the same with four workers and six parameters. The distance from the best point is $0$, $0.268$, $1.049$ and $1.712$ for $H=1$, 4, 16 and 64. It approaches $1.798$, the distance of the plain average of the workers' own best points.

**What to do about it.** Mix the data, so that all workers see similar examples. Use a smaller $H$. Or correct the drift: SCAFFOLD (Karimireddy et al., 2020) estimates how far each worker's gradient differs from the average and subtracts this difference.

**DiLoCo** (Douillard et al., 2023) uses local steps to train language models on clusters with a slow connection between them. Each worker makes hundreds of AdamW steps. The average change of the parameters is then treated like a gradient, and a second optimiser, called the outer optimiser, applies it with momentum. On the C4 text collection with eight workers, the authors matched synchronous training while communicating 500 times less. *Streaming DiLoCo* (Douillard et al., 2025) sends the parameters in pieces, at different times, while the computation continues, and with fewer bits per number. It reports a similar quality to data parallelism for a model with one billion parameters and about 400 times less bandwidth. These numbers come from the abstracts of the papers. A likely reason for the success is that randomly divided text gives every worker similar data, so the drift is small.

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

In **asynchronous** training nobody waits. A worker reads the parameters, computes a gradient, and sends it. In the meantime other workers have changed the parameters. So the gradient belongs to old parameters. It is called **stale**, and the number of updates made in between is the delay $\tau$ (the Greek letter tau).

Why is that a problem? Imagine a shower whose water temperature reacts late. You turn towards hot, nothing happens, you turn further, and then it is far too hot. A delay turns a sensible correction into an overreaction.

**A small example.** Let the loss in one direction be $\frac12hx^2$. The number $h$ is the **curvature**, which says how steep the loss gets, and $x$ is the distance from the best point. The gradient is $hx$. With $\alpha=\eta h$, a step without delay gives $x-\alpha x=(1-\alpha)x$. This converges for $0<\alpha<2$. For $\alpha=1$ it even reaches zero in one step.

Now let the gradient be one update old: $x_{t+1}=x_t-\alpha x_{t-1}$. Take $\alpha=1$ again, with the two starting values 1 and 1. The next values are

```math
1-1=0,\quad 0-1=-1,\quad -1-0=-1,\quad -1+1=0,\quad 0+1=1,\quad 1-0=1 .
```

We are back at $1,1$, and the pattern repeats every six steps. It never converges. The best possible step without delay is already the border of instability with a delay of one.

**The general limit.** For the rule $x_{t+1}=x_t-\alpha x_{t-\tau}$, try a solution of the form $x_t=z^t$, where $z$ is an unknown number. Insert it and divide by $z^{t-\tau}$:

```math
z^{\tau+1}=z^\tau-\alpha,\qquad\text{so}\qquad\alpha=z^\tau(1-z).
```

The number $z$ may be a complex number. If its length $\lvert z\rvert$ is below 1, then $z^t$ shrinks. If it is above 1, it grows. At the border the length is exactly 1. Then $z$ lies on the unit circle, and we can write $z=e^{i\theta}$, where $\theta$ is its angle. Raising it to the power $\tau$ gives $e^{i\tau\theta}$: the angle is multiplied by $\tau$.

We also need $1-e^{i\theta}$. This is the arrow from the point $e^{i\theta}$ to the point $1$ on the circle. Its length is $2\sin(\theta/2)$, the length of a chord with the angle $\theta$. Its direction has the angle $\theta/2-\pi/2$. When complex numbers are multiplied, the lengths are multiplied and the angles are added. So $z^\tau(1-z)$ has the length $2\sin(\theta/2)$ and the angle $\tau\theta+\theta/2-\pi/2$.

But $\alpha$ is an ordinary positive number, so its angle must be zero. This gives $(\tau+\frac12)\theta=\frac\pi2$, or $\theta=\pi/(2\tau+1)$. (Adding full turns to the angle gives other solutions, but they have larger $\alpha$. The smallest one is the first border that we meet when the learning rate grows.) Insert this angle into the length. Training is stable for

```math
0<\eta h<2\sin\frac{\pi}{2(2\tau+1)} .
```

Check two cases. For $\tau=0$ the limit is $2\sin(\pi/2)=2$, the known one. For $\tau=1$ it is $2\sin(\pi/6)=1$, as in the example. The angle there is $\theta=\pi/3$, or 60 degrees, and six such steps make a full turn. This is why the pattern had the length six.

For a small angle the sine is close to the angle itself, so for a large delay the limit is about $\pi/(2\tau+1)$. It is $0.347$ for a delay of 4 and $0.095$ for a delay of 16. More workers mean longer delays, and longer delays need a smaller learning rate. If the learning rate stays the same, the directions with the largest curvature become unstable first. Real training is not a quadratic function, but this effect is one reason why large systems usually prefer synchronous training.

The code finds the limit by trying many values, without using the formula. At a delay of 4, a learning rate 20 percent below the limit shrinks the error to $1.8\times10^{-31}$ in 2,000 steps. A learning rate 20 percent above it blows the error up to $1.6\times10^{24}$.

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

Now we leave the supervised setting. In **reinforcement learning** nobody shows the right answer. An **agent** is in a **state** $s$, chooses an **action** $a$, receives a **reward** $r$ (a number), and arrives in a new state $s'$. These four items $(s,a,r,s')$ are called a **transition**. The rule by which the agent chooses its actions is called its **policy**.

A reward now can be less important than the rewards that follow. So we want to know the **action value** $Q(s,a)$: the expected sum of all future rewards if we start with the action $a$ in the state $s$. Later rewards are often made a little less important. A reward that comes one step later is multiplied by the **discount** $\gamma$, a number between 0 and 1. With few states and actions we can keep all these values in a table.

**The idea of the update.** After a transition we have a better estimate of $Q(s,a)$ than before, because we have seen one real reward: the reward $r$ plus the discounted value of the next state. Call this better estimate the **target** $y$. Move the table entry a part $\alpha$ of the way towards it:

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big(y-Q(s,a)\big).
```

Two methods differ only in how they judge the next state.

**Q-learning** uses the target $y=r+\gamma\max_bQ(s',b)$. It assumes that the agent will choose the best action from now on, even if the agent is only exploring at the moment. It learns about one policy (always the best action) from the experience of another policy (the one that explores). This is called **off-policy** learning.

**SARSA** uses $y=r+\gamma Q(s',a')$, where $a'$ is the action that the agent really chooses next. It learns the value of the policy that it follows, with all its exploration. This is called **on-policy** learning. The name lists the five things in the update: $s,a,r,s',a'$.

If the transition ends the episode, nothing follows, and both use $y=r$. Forgetting this case is one of the most common mistakes.

**A small example.** Let $Q(s,a)=2$, $r=1$, $\gamma=0.9$ and $\alpha=0.5$. In the next state the two actions have the values 5 and 1. Q-learning takes the larger one: $y=1+0.9\cdot5=5.5$. The new entry is $2+0.5\cdot(5.5-2)=3.75$. Suppose the agent explores and takes the action with value 1. SARSA then uses $y=1+0.9\cdot1=1.9$, and the new entry is $2+0.5\cdot(1.9-2)=1.95$.

**The cliff.** A famous example shows what this difference means. The agent walks through a grid from the start to the goal. Every step costs 1. Between start and goal lies a cliff, and falling costs 100 and brings the agent back to the start. The shortest way runs along the edge. The agent usually takes the action that looks best, but with probability $0.1$ it takes a random one. This rule is called **$`\varepsilon`$-greedy**.

Q-learning finds the shortest way, 13 steps along the edge, because it values each step as if no random step would follow. SARSA knows from experience that near the edge a random step can end in the cliff. In our run it learns a way of 17 steps at a safe distance. If you switch off the exploration at the end, the way of Q-learning is better. As long as the agent explores, SARSA's way earns more on average.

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

### Why Q-learning converges, and how to choose the step size

The target $y$ is random: the next state and the reward can differ each time. If we moved the entry completely to the newest target ($\alpha=1$), it would jump around forever. We need to average the noise away.

**Averages as small steps.** Take the step size $1/n$ at the $n$-th visit of an entry. Let the targets be 4, 8 and 6, and start at 0. The entry becomes $0+1\cdot4=4$, then $4+\frac12(8-4)=6$, then $6+\frac13(6-6)=6$. This is the mean of the three targets. So steps of size $1/n$ compute an ordinary average.

There is one difficulty. In Q-learning the targets themselves improve during training, because they use the table. Old targets were computed with a bad table, and a plain average never forgets them completely. So we want steps that become small, but not too fast.

**The two conditions.** Let $\alpha_n$ be the step size at visit $n$. Convergence is proved under two conditions on the steps (Watkins and Dayan, 1992):

```math
\sum_{n=1}^{\infty}\alpha_n=\infty,\qquad\sum_{n=1}^{\infty}\alpha_n^2<\infty .
```

The first says that the steps together can cover any distance, so a bad start can always be corrected. The second says that the steps become small fast enough for the noise to die out. (Noise with variance $\sigma^2$, multiplied by $\alpha_n$, contributes the variance $\alpha_n^2\sigma^2$, which is where the square comes from.) In addition, the rewards must be bounded, the discount must be below 1, and every pair of state and action must be visited again and again without end.

For $\alpha_n=1/n^\omega$ both conditions hold if $\omega$ is larger than $\frac12$ and at most 1. The choice matters. With $\omega=1$ the time to converge can grow exponentially with $1/(1-\gamma)$, while a smaller $\omega$ avoids this (Even-Dar and Mansour, 2003).

Why does learning move towards the right table at all? The averaged update computes a reward plus a discounted maximum. Apply this rule to two different tables. The largest difference between them shrinks by at least the factor $\gamma$, because the difference enters only through the discounted next value. Repeating such a shrinking rule leads to one single table, the optimal one. Chapter 27 proves this.

**A constant step** violates the second condition. The entry then keeps moving around the right value. For independent targets with variance $\sigma^2$, let $v$ be the variance of the entry in the long run. One update multiplies the old error by $1-\alpha$ and adds $\alpha$ times fresh noise. In the long run the variance no longer changes, so $v=(1-\alpha)^2v+\alpha^2\sigma^2$. Solving gives

```math
v=\frac{\alpha^2\sigma^2}{1-(1-\alpha)^2}=\frac{\alpha}{2-\alpha}\thinspace\sigma^2,
```

which is about $\alpha\sigma^2/2$ for small $\alpha$. The size of the error is the square root of the variance. So a step four times smaller only halves the error. In practice constant steps are still common, because they keep following a target that changes, and this is the normal case with neural networks.

The test uses a small problem with six states and noisy rewards. Near the end of the run, the mean of the largest error in the table is $0.057$ with $1/n^{0.7}$, $0.649$ with the constant step $0.1$ and $0.306$ with $0.025$. The last two have the ratio $2.12$, close to the predicted 2.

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

Q-learning learns values and then chooses the best action. We can also train the policy directly. Let $\pi_\theta(a\mid s)$ be the probability that the policy chooses action $a$ in state $s$. The vector $\theta$ contains its parameters, for example the weights of a network. We want to change $\theta$ so that the expected total reward becomes larger.

The difficulty is that the reward is not a differentiable function of $\theta$. The environment is a black box: we cannot differentiate through it. What we can differentiate is the *probability* of the actions.

**The basic trick.** Take one decision with the possible actions $a$ and the rewards $R(a)$. The expected reward is $J=\sum_a\pi_\theta(a)R(a)$. Its gradient is $\sum_aR(a)\nabla\pi_\theta(a)$, where $\nabla$ means the gradient with respect to $\theta$. This is a sum over all actions, but we only see the one that was sampled. So we want to write it as an *expected value*. The chain rule gives $\nabla\log\pi=\nabla\pi/\pi$, and therefore $\nabla\pi=\pi\nabla\log\pi$. Insert it:

```math
\nabla J=\sum_a\pi_\theta(a)\thinspace R(a)\nabla\log\pi_\theta(a)
=\mathbb E\big[R(a)\nabla\log\pi_\theta(a)\big].
```

Now we can sample an action and use $R(a)\nabla\log\pi_\theta(a)$ as an estimate. In words: make an action more likely in proportion to the reward it brought.

**A small example.** There are two actions with the rewards 6 and 5. The policy is a softmax of two numbers $\theta_1,\theta_2$, both zero at first, so each action has the probability $\frac12$. For a softmax, the gradient of $\log\pi(a)$ is the vector with a 1 at the chosen action, minus the vector of probabilities. For the first action it is $(1,0)-(0.5,0.5)=(0.5,-0.5)$, and for the second it is $(-0.5,0.5)$.

Look at the first component. If action 1 is sampled, the estimate is $6\cdot0.5=3$. If action 2 is sampled, it is $5\cdot(-0.5)=-2.5$. The mean is $\frac12(3-2.5)=0.25$. The direct derivative says the same: for a softmax with two actions it is $\pi_1\pi_2(R_1-R_2)=0.25\cdot1$. So the estimate is right *on average*. But the single samples, $3$ and $-2.5$, are more than ten times larger than the answer. They are extremely noisy.

**The baseline.** Subtract a number $b$ from the reward. With $b=5.5$ the two samples are $0.5\cdot0.5=0.25$ and $(-0.5)\cdot(-0.5)=0.25$. Both are now exactly right. The mean has not changed, and here the noise is gone completely.

Why is this allowed? The subtracted part has the expected value

```math
\mathbb E\big[b\nabla\log\pi_\theta(a)\big]=b\sum_a\pi_\theta(a)\frac{\nabla\pi_\theta(a)}{\pi_\theta(a)}
=b\nabla\sum_a\pi_\theta(a)=b\nabla1=0 .
```

The probabilities always add up to 1, and the derivative of a constant is zero. The baseline may depend on the state, but not on the chosen action. Otherwise we could not take it out of the sum. A good choice is the expected reward from the state. A sample is then positive if the action was *better than expected*, and negative if it was worse.

**Several steps.** An episode has the actions $a_0,a_1,\ldots$ in the states $s_0,s_1,\ldots$. The probability of the whole episode is a product of action probabilities and of environment probabilities. The logarithm turns the product into a sum. The environment does not depend on $\theta$, so its terms have the gradient zero and disappear. This is why we do not need to know how the environment works.

An action cannot change the rewards that came before it. By the zero-mean argument above, these earlier rewards add only noise, and we leave them out. What remains is the **return-to-go** $G_t$, the sum of the rewards from step $t$ to the end. With a baseline $b(s_t)$ the estimate is

```math
\nabla J=\mathbb E\Big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\thinspace\big(G_t-b(s_t)\big)\Big].
```

This method is called **REINFORCE**. If the baseline is itself a network, treat its output as a constant in this formula and train it with its own loss.

The test uses a task with two decisions whose exact gradient we can compute. Both versions, with and without a baseline, agree with it on average. The baseline makes the variance 38 times smaller.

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

## From REINFORCE to PPO and GRPO

REINFORCE has two weaknesses. The return-to-go is noisy, because it adds up many random rewards. And every batch of experience may be used for only one update, because after the update the policy has changed. PPO improves both. GRPO is a simpler relative that is used for language models. Interviewers like to ask for the few lines of code at the core of both. Chapters 29 and 36 give the full theory.

### Generalised advantage estimation

The **state value** $V(s)$ is the expected return from the state $s$. The **advantage** of an action says how much better it was than this expectation. Let a second network, called the **critic**, estimate $V$. The network that chooses the actions is called the **actor**.

There are two extreme ways to estimate the advantage. We can use only one real reward and trust the critic for the rest. The result is the **TD error**:

```math
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
```

It has little noise, but it is wrong if the critic is wrong. Or we can use all real rewards, $G_t-V(s_t)$. This does not trust the critic about the future, but it is noisy. **Generalised advantage estimation** (GAE) mixes both with a number $\lambda$ between 0 and 1. It is computed from the end to the beginning:

```math
A_t=\delta_t+\gamma\lambda A_{t+1}.
```

For $\lambda=0$ we get only the TD error. For $\lambda=1$ we get the full return minus $V(s_t)$, because in the sum the values $V(s_{t+1}),V(s_{t+2}),\ldots$ appear once with plus and once with minus and cancel.

**By hand.** An episode has the rewards $1,0,2$ and then ends. The critic says $1$ for all three states. Use $\gamma=1$ and $\lambda=0.5$. The TD errors are $1+1-1=1$, then $0+1-1=0$, and at the end $2+0-1=1$, because after the end there is no value. Now go backwards: $A_2=1$, $A_1=0+0.5\cdot1=0.5$, $A_0=1+0.5\cdot0.5=1.25$. With $\lambda=1$ the first one would be $1+0+1=2$. That is the full return 3 minus the critic's value 1.

**A trap at the end.** Did the episode really end, or did a time limit stop it? If it really ended, the value after the last state is 0. If it was only cut off, more rewards would have followed, and we must use the critic's value of the last state.

### The PPO loss

We want to use a batch of experience for several updates. After the first update, the policy is no longer the one that collected the data. The **probability ratio** corrects for this:

```math
\rho=\frac{\pi_{\text{new}}(a\mid s)}{\pi_{\text{old}}(a\mid s)}=\exp\big(\log\pi_{\text{new}}(a\mid s)-\log\pi_{\text{old}}(a\mid s)\big).
```

An action that is now twice as likely gets the weight 2. The old log probability is saved when the data are collected, and it does not change. In the first update both policies are equal and $\rho=1$. After every optimiser step $\rho$ moves away from 1. This is intended.

Large ratios are dangerous, because they multiply the noise and can push the policy far away from the data. **PPO** removes the reward for moving further than a small distance $\epsilon$, for example $0.2$. It maximises the average of

```math
\min\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\big),
```

where $A$ is the advantage and "clip" cuts the ratio to the range from $1-\epsilon$ to $1+\epsilon$. Look at the four cases with $\epsilon=0.2$.

| $A$ | $\rho$ | Unclipped | Clipped | Minimum | Is there a gradient? |
| --- | --- | --- | --- | --- | --- |
| $2$ | $1.5$ | $3$ | $2.4$ | $2.4$ | no: good action, already much more likely |
| $2$ | $0.5$ | $1$ | $1.6$ | $1$ | yes: good action became less likely, repair it |
| $-2$ | $1.5$ | $-3$ | $-2.4$ | $-3$ | yes: bad action became more likely, repair it |
| $-2$ | $0.5$ | $-1$ | $-1.6$ | $-1.6$ | no: bad action, already much less likely |

The minimum stops the push only when the policy has already moved far in the *wanted* direction. It never stops a repair. But clipping is not a hard limit. Other examples in the batch share the same parameters and can still move the ratio of this action. So programs also watch the distance between the old and the new policy (the KL divergence) and stop early if it is too large.

The full loss usually has two more parts: a squared error that trains the critic, and a small bonus for **entropy**, which rewards a policy that still tries different actions. It is also common to normalise the advantages of a batch to mean 0 and standard deviation 1.

### The core of GRPO

For a language model, a state is a prompt with the tokens written so far, and an action is the next token. Training a critic as large as the model is expensive. **GRPO** (Shao et al., 2024) replaces it by a comparison. Sample a group of several answers to the *same* prompt and give each answer one reward. The advantage of answer $i$ with reward $R_i$ is

```math
A_i=\frac{R_i-\mathrm{mean}(R)}{\mathrm{std}(R)+\epsilon_0},
```

where the mean and the standard deviation are taken over the group, and $\epsilon_0$ is a tiny number. All tokens of an answer get its advantage. The rest is the clipped PPO loss for each token. Often a penalty is added that keeps the policy close to a fixed reference model.

**By hand.** Four answers have the rewards $0,0,1,1$. The mean is $0.5$ and the standard deviation is $0.5$. The advantages are $-1,-1,1,1$. If all four answers are right, all rewards are equal, and every advantage is $0$. The group then teaches nothing from the reward: it does not know which answer was better. The tiny number $\epsilon_0$ matters exactly here, because without it the computer would divide zero by zero.

**Three mistakes that do not crash.** The first is the **mask**. Only generated tokens may count, neither the prompt nor the padding. The second is a **shift by one**: the output of the model at position $t$ predicts the token at position $t+1$. The third is mixing up the policies. The old log probabilities must come from the model that wrote the answers, with the same temperature, and they must not carry a gradient.

A good test for the last two is the ratio before the first update. It must be 1 for every token. If a different program generated the answers, small differences from rounding are normal. Large ones show a real mistake: a wrong shift, other sampling settings, or old weights in the generating program.

```python
def gae(rewards, values, last_value, terminated, gamma=0.99, lam=0.95):
    """One segment without an inner episode end. last_value is V of the state after the last step."""
    adv, nxt_adv, nxt_v = np.zeros(len(rewards)), 0.0, 0.0 if terminated else last_value
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * nxt_v - values[t]
        nxt_adv = delta + gamma * lam * nxt_adv
        adv[t], nxt_v = nxt_adv, values[t]
    return adv

def clipped_policy_loss(logp_new, logp_old, adv, mask, clip=0.2):
    """Mean over the valid tokens; adv and logp_old are data and must not carry a gradient."""
    if mask.sum() == 0: raise ValueError("no valid tokens")
    ratio = (logp_new - logp_old.detach()).exp(); adv = adv.detach()
    per_token = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return (per_token * mask).sum() / mask.sum()

def group_advantages(rewards, eps=1e-8):                         # rewards: (prompts, answers per prompt)
    return (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True, unbiased=False) + eps)

def check_policy_losses():
    assert np.allclose(gae([1, 0, 2], [1, 1, 1], 9.0, True, 1.0, 0.5), [1.25, 0.5, 1.0])      # 9.0 is ignored: real end
    assert np.allclose(gae([1, 0, 2], [1, 1, 1], 9.0, True, 1.0, 1.0)[0], 2.0)
    assert np.allclose(gae([1], [1], 4.0, False, 1.0, 1.0), [4.0])                           # cut off: use the critic
    A, rho = torch.tensor([2., 2., -2., -2.]), torch.tensor([1.5, 0.5, 1.5, 0.5])
    lp = rho.log().requires_grad_(True); one = torch.ones(4)
    loss_ = clipped_policy_loss(lp, torch.zeros(4), A, one)
    assert abs(loss_.item() + (2.4 + 1 - 3 - 1.6) / 4) < 1e-6
    loss_.backward(); assert (lp.grad.abs() > 0).tolist() == [False, True, True, False]
    adv = group_advantages(torch.tensor([[0., 0., 1., 1.], [1., 1., 1., 1.]]))
    assert torch.allclose(adv, torch.tensor([[-1., -1., 1., 1.], [0., 0., 0., 0.]]), atol=1e-6)
    lp = torch.tensor([[-1., -2., -3.]], requires_grad=True)                                 # last token is padding
    clipped_policy_loss(lp, lp, torch.tensor([[2.0]]), torch.tensor([[1., 1., 0.]])).backward()
    assert torch.allclose(lp.grad, torch.tensor([[-1., -1., 0.]]))                            # ratio 1: gradient is -A / 2 tokens

def tiny_grpo(rounds=60, group=16, epochs=4):
    """A 'language model' that is only a table of logits: 3 positions, 5 tokens. Reward: fraction of correct tokens."""
    gen = torch.Generator().manual_seed(1511); goal = torch.tensor([3, 0, 4])
    logits = torch.zeros(3, 5, requires_grad=True); opt_ = torch.optim.Adam([logits], lr=0.1)
    logp = lambda tok: logits.log_softmax(-1)[torch.arange(3), tok]                        # (group, 3) log probabilities
    curve, biggest = [], 1.0
    for _ in range(rounds):
        with torch.no_grad():
            tok = torch.multinomial(logits.softmax(-1), group, replacement=True, generator=gen).T
            old, rew = logp(tok), (tok == goal).float().mean(1)
        adv = group_advantages(rew[None])[0][:, None].expand(-1, 3); curve.append(rew.mean().item())
        for epoch in range(epochs):
            new = logp(tok); r_max = (new - old).exp().max().item(); biggest = max(biggest, r_max)
            if epoch == 0: assert abs(r_max - 1) < 1e-5                                    # same policy before the first step
            loss_ = clipped_policy_loss(new, old, adv, torch.ones_like(new))
            opt_.zero_grad(); loss_.backward(); opt_.step()
    return curve[0], np.mean(curve[-10:]), biggest

check_policy_losses(); gr_first, gr_last, gr_ratio = tiny_grpo()
assert gr_last > 0.9 and gr_ratio > 1.05
print("GAE, PPO clipping and GRPO advantages ok; tiny GRPO reward %.2f -> %.2f, largest ratio seen %.2f" % (gr_first, gr_last, gr_ratio))
```

The small training run rewards the fraction of correct tokens. The "model" is only a table, so this checks the arithmetic of the update and nothing about real language models. The largest ratio shows that the policy does move away from the old one inside a round.

## A denoising diffusion model, trained and sampled

We now want to create new samples that look like the training data. A **diffusion model** does this in two directions. The **forward process** destroys a data point step by step by adding noise, until only noise is left. This direction needs no learning. The **reverse process** learns to remove a little noise at a time. If we start from pure noise and apply it many times, a new sample appears. The basic version is called **DDPM**, denoising diffusion probabilistic model.

**One forward step.** Let $x_0$ be a clean data point. Step $t$ uses a small number $\beta_t$ between 0 and 1, the amount of noise. Write $\alpha_t=1-\beta_t$. Then

```math
x_t=\sqrt{\alpha_t}\thinspace x_{t-1}+\sqrt{\beta_t}\thinspace\varepsilon_t,
```

where $\varepsilon_t$ is fresh noise from the standard normal distribution, with mean 0 and variance 1. The old value shrinks a little, and noise is added. Why the square roots? Multiplying a random number by $c$ multiplies its variance by $c^2$. So if $x_{t-1}$ has the variance 1, then $x_t$ has the variance $\alpha_t+\beta_t=1$. The numbers neither explode nor vanish.

**Many steps at once.** For training we need $x_t$ at a random step, and it would be slow to simulate all steps before it. We can jump. Let $\bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t$ be the product of all factors so far. The part that comes from $x_0$ is multiplied by $\sqrt{\alpha}$ in each step, so after $t$ steps it is $\sqrt{\bar\alpha_t}\thinspace x_0$.

For the noise, take two steps with $\alpha_1=0.64$ and $\alpha_2=0.25$. After the first step the noise has the variance $1-0.64=0.36$. The second step multiplies it by $0.25$, which gives $0.09$, and adds fresh noise with the variance $0.75$. The sum is $0.84$. And $1-\bar\alpha_2=1-0.64\cdot0.25=0.84$ as well. In general, if the noise variance after $t-1$ steps is $1-\bar\alpha_{t-1}$, then after the next step it is

```math
\alpha_t(1-\bar\alpha_{t-1})+\beta_t=\alpha_t-\bar\alpha_t+1-\alpha_t=1-\bar\alpha_t .
```

A sum of independent normal variables is again normal. So we can draw $x_t$ in a single operation:

```math
x_t=\sqrt{\bar\alpha_t}\thinspace x_0+\sqrt{1-\bar\alpha_t}\thinspace\varepsilon .
```

For $x_0=2$, $\bar\alpha_t=0.64$ and the noise $\varepsilon=0.5$ this gives $0.8\cdot2+0.6\cdot0.5=1.9$.

**What the network learns.** We mixed the noise in ourselves, so we know it. The network $\varepsilon_\theta(x_t,t)$ sees the noisy point and the step number, and must guess the noise. The loss is the squared error $\lVert\varepsilon-\varepsilon_\theta(x_t,t)\rVert^2$. That is the whole training: draw a data point, a random step and some noise, mix them, and predict the noise.

The network cannot guess the noise exactly, because different clean points can lead to the same noisy point. A squared error makes it learn the *average* noise that fits to what it sees. This average is closely related to the **score**, the gradient of the log density. For a normal distribution with mean $m$ and variance $v$, the log density is $-(x-m)^2/(2v)$ plus a constant, and its derivative is $-(x-m)/v$. Here $x_t-m=\sqrt{1-\bar\alpha_t}\thinspace\varepsilon$ and $v=1-\bar\alpha_t$, so the score is $-\varepsilon/\sqrt{1-\bar\alpha_t}$. The score points towards places with more data. Predicting the noise means knowing this direction, up to a known factor.

**One reverse step.** We are at $x_t$ and want $x_{t-1}$. Suppose for a moment that we know $x_0$. Then two things tell us where $x_{t-1}$ was. From the start, it is near $\sqrt{\bar\alpha_{t-1}}\thinspace x_0$, with the variance $1-\bar\alpha_{t-1}$. From the end, $x_t$ was made from it with the variance $\beta_t$. Two normal pieces of information are combined by adding their **precisions**, which are one divided by the variance. (The variance of the second piece, seen as a statement about $x_{t-1}$, is $\beta_t/\alpha_t$, because $x_{t-1}$ was multiplied by $\sqrt{\alpha_t}$.) The variance $\tilde\beta_t$ of the combination satisfies

```math
\frac1{\tilde\beta_t}=\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}}
=\frac{\alpha_t(1-\bar\alpha_{t-1})+\beta_t}{\beta_t(1-\bar\alpha_{t-1})}
=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}.
```

The mean is the average of the two pieces, weighted by their precisions:

```math
\tilde\beta_t\Big(\frac{\sqrt{\alpha_t}}{\beta_t}\thinspace x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}\thinspace x_0\Big).
```

We do not know $x_0$, but the network's guess of the noise gives a guess of it. Solve the mixing formula: $x_0=(x_t-\sqrt{1-\bar\alpha_t}\thinspace\varepsilon)/\sqrt{\bar\alpha_t}$. Insert this and use $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t}=1/\sqrt{\alpha_t}$. The factor of $x_t$ becomes

```math
\frac{\tilde\beta_t}{\sqrt{\alpha_t}}\Big(\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}}\Big)=\frac1{\sqrt{\alpha_t}},
```

because the bracket is exactly $1/\tilde\beta_t$. The factor of the noise is $-\frac{\tilde\beta_t\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}$. Put in $\tilde\beta_t$, and it shortens to $-\beta_t/(\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t})$. So the mean of the reverse step is

```math
\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\thinspace\varepsilon_\theta(x_t,t)\Big).
```

In words: subtract a part of the predicted noise, then undo the shrinking. After that, add a little fresh noise $\sigma_tz$, with $z$ from the standard normal distribution. Only the last step adds none. The fresh noise is important. Without it, this sampler would pull the samples too close together.

The example learns three clusters in the plane with the shares $0.5$, $0.3$ and $0.2$. We check the shares and the centres of the samples. They come out as $0.463$, $0.320$ and $0.217$.

One detail of the example is not ideal. Sampling starts from pure noise, so the last forward step should leave almost nothing of the data. Here 100 steps with $\beta_t$ from $0.0001$ to $0.05$ give $\bar\alpha_T=0.078$. The data are still multiplied by $\sqrt{0.078}=0.28$ at the end of training, but this remainder is missing when we sample. This small mismatch can shift the shares. In a real model, compute $\bar\alpha_T$ and choose more steps or more noise until it is close to zero.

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

### Choosing the reverse variance

How much fresh noise should a reverse step add? The program above uses $\sigma_t^2=\beta_t$. The other common choice is the smaller $\tilde\beta_t$ that we just derived,

```math
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\thinspace\beta_t .
```

Neither is exactly right. $\tilde\beta_t$ is right if we know $x_0$, for example if the data consist of a single point. In reality we do not know $x_0$, so there is more uncertainty. $\beta_t$ is right in the other extreme, when the data are themselves standard normal. Then every $x_t$ is standard normal too, and the step backwards looks like the step forwards. Real data are between the two (Ho et al., 2020). Nichol and Dhariwal (2021) let the network learn a value in between. This helps when only a few steps are used.

With $\alpha_t=0.25$, $\beta_t=0.75$ and $\bar\alpha_{t-1}=0.64$ from above, $\tilde\beta_t=0.75\cdot0.36/0.84=0.32$. For the first steps of a chain the difference can be this large. With many small steps it is small almost everywhere.

In the test, the clusters of the data have the standard deviation $0.25$. With $\beta_t$ the samples have $0.244$, $0.246$ and $0.255$. With $\tilde\beta_t$ they have $0.233$, $0.223$ and $0.244$, a little too narrow.

Two more details matter in practice. Samples are usually drawn with an exponential moving average of the weights (Chapter 149). And image models do not give the network the plain number $t/T$, as we do here, but a vector of sine and cosine values.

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

### Sampling in fewer steps with DDIM

The sampler needs one network call per step, so 100 steps are slow. **DDIM** (Song, Meng and Ermon, 2021) uses the same trained network with fewer steps and without fresh noise.

The idea has two parts. First, use the predicted noise $\hat\varepsilon$ to guess the clean point. Second, mix this guess with the *same* predicted noise again, but at an earlier noise level $s$, which may be many steps away:

```math
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\thinspace\hat\varepsilon}{\sqrt{\bar\alpha_t}},\qquad
x_s=\sqrt{\bar\alpha_s}\thinspace\hat x_0+\sqrt{1-\bar\alpha_s}\thinspace\hat\varepsilon .
```

**By hand.** Let $x_t=1.9$, $\bar\alpha_t=0.64$ and $\hat\varepsilon=0.5$. The guess is $(1.9-0.6\cdot0.5)/0.8=2$. Let the earlier level have $\bar\alpha_s=0.9216$, whose root is $0.96$. The noise factor is $\sqrt{0.0784}=0.28$. So $x_s=0.96\cdot2+0.28\cdot0.5=2.06$.

If the noise guess were perfect, one jump would be enough. It is only an average, and it changes along the way. So we take several jumps and guess anew after each one. Because there is no fresh noise, the same starting point always gives the same sample. This makes it possible, for example, to move smoothly between two samples.

### Flow matching from scratch

**Flow matching** has the same purpose, with a simpler path. Draw a noise point $x_0$ and a data point $x_1$. (Careful: here 0 means noise and 1 means data, which is the usual notation for this method.) Connect them by a straight line. At the time $t$ between 0 and 1 we are at

```math
x_t=(1-t)x_0+tx_1 .
```

The velocity along this line is the derivative with respect to $t$, which is $x_1-x_0$. The network $v_\theta(x_t,t)$ learns to predict this velocity with a squared error. To create a sample, start at a noise point and follow the predicted velocity in small steps: $x\leftarrow x+v_\theta(x,t)\thinspace\Delta t$.

**By hand.** With the noise $-1$ and the data point $3$, the velocity is $4$. At $t=0.25$ we are at $0.75\cdot(-1)+0.25\cdot3=0$. Four steps of length $0.25$ lead from $-1$ to $-1+4\cdot0.25\cdot4=3$.

Why are many steps needed, if the lines are straight? Lines from different pairs cross. At a crossing point the network cannot know which line it is on, so it learns the average velocity. The paths that follow this average are curved, and a curved path needs several small steps. Chapter 24 proves that the average velocity still leads the noise to the data distribution.

The code tests both methods on the three clusters. DDIM uses the network that is already trained, with 20 jumps in place of 100 steps.

```python
def cluster_report(x):                                          # uses the three centres of the DDPM example
    k = torch.cdist(x, centres).argmin(1)
    share = torch.bincount(k, minlength=3).float() / len(x)
    return share, torch.stack([(x[k == j] - centres[j]).std(0).mean() for j in range(3)])

def ddim_sample(start, steps):
    levels = torch.linspace(T - 1, 0, steps).round().long().tolist()
    with torch.no_grad():
        x = start.clone()
        for t, s in zip(levels, levels[1:] + [None]):
            e = net(torch.cat([x, torch.full((len(x), 1), t / T)], 1))
            x0_hat = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()
            x = x0_hat if s is None else abar[s].sqrt() * x0_hat + (1 - abar[s]).sqrt() * e
    return x

def train_flow(gen, updates=4000):
    with torch.random.fork_rng():
        torch.manual_seed(1512)
        v = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
                                torch.nn.Linear(128, 2)).float()
    opt_ = torch.optim.Adam(v.parameters(), lr=2e-3)
    for _ in range(updates):
        x1, _ = sample_data(512, gen); noise = torch.randn(512, 2, generator=gen); time = torch.rand(512, 1, generator=gen)
        x_time = (1 - time) * noise + time * x1
        loss_ = ((v(torch.cat([x_time, time], 1)) - (x1 - noise)) ** 2).mean()
        opt_.zero_grad(); loss_.backward(); opt_.step()
    return v

def flow_sample(v, start, steps):
    x = start.clone()
    with torch.no_grad():
        for i in range(steps):
            x = x + v(torch.cat([x, torch.full((len(x), 1), i / steps)], 1)) / steps      # one Euler step
    return x

fm_g = torch.Generator().manual_seed(1513); fm_start = torch.randn(4000, 2, generator=fm_g)
assert torch.equal(ddim_sample(fm_start, 20), ddim_sample(fm_start, 20))                  # no fresh noise: repeatable
fm_net = train_flow(fm_g)
for name_, x_ in [("DDIM, 20 jumps", ddim_sample(fm_start, 20)), ("flow matching, 2 steps", flow_sample(fm_net, fm_start, 2)),
                  ("flow matching, 50 steps", flow_sample(fm_net, fm_start, 50))]:
    share_, spread_ = cluster_report(x_)
    print("%s: shares %s, spreads %s" % (name_, np.round(share_.numpy(), 3), np.round(spread_.numpy(), 3)))
    if "2 steps" not in name_: assert torch.allclose(share_, weights, atol=0.08) and spread_.max() < 0.4
```

The true shares are $0.5$, $0.3$ and $0.2$, and the true spread is $0.25$. DDIM with 20 jumps gives the shares $0.461$, $0.344$ and $0.194$, and spreads between $0.28$ and $0.31$. That is about as good as the 100 steps for the shares, and a little too wide, with a fifth of the work. Flow matching with 50 steps gives $0.475$, $0.316$ and $0.209$, with spreads between $0.26$ and $0.29$. With only 2 steps it gives $0.546$, $0.188$ and $0.266$, and the clusters are almost twice as wide as they should be. This is the effect of the curved paths. The numbers come from one run of two small networks, so they do not show which method is better.

## Classifier-free guidance

Often we want a sample of a certain kind, for example an image that fits a text. The condition $c$ (a class or a text) is given to the network as an extra input: $\varepsilon_\theta(x_t,t,c)$. In practice the samples often follow the condition too weakly. **Classifier-free guidance** (Ho and Salimans, 2022) makes the condition stronger.

**Training.** Use one network for two tasks. In a small part of the training examples, often 10 to 20 percent, replace the condition by a special "empty" value $\varnothing$. So the network also learns to predict the noise without a condition.

**Sampling.** Ask the network twice, with and without the condition, and go further in the direction of the difference:

```math
\tilde\varepsilon=\varepsilon_\theta(x_t,t,\varnothing)+s\thinspace\big(\varepsilon_\theta(x_t,t,c)-\varepsilon_\theta(x_t,t,\varnothing)\big).
```

The number $s$ is the **guidance scale**. Suppose that one coordinate is predicted as $0.2$ without and $0.5$ with the condition. The difference is $0.3$. With $s=0$ we use $0.2$, so the condition is ignored. With $s=1$ we use $0.5$, the ordinary conditional model. With $s=3$ we use $0.2+3\cdot0.3=1.1$, far beyond both predictions. Check the notation when you compare numbers: Ho and Salimans write $s=1+w$ and report $w$.

**What does the difference mean?** Remember that the noise prediction is the score times a negative factor. Bayes' rule says $p(x\mid c)=p(x)\thinspace p(c\mid x)/p(c)$. Take the logarithm and then the gradient with respect to $x$. The term $p(c)$ does not contain $x$ and disappears:

```math
\nabla\log p(x\mid c)-\nabla\log p(x)=\nabla\log p(c\mid x).
```

So the difference points to where the condition is recognised more clearly. It acts like a classifier, although we never trained one. This explains the name. Guidance uses the score $\nabla\log p(x)+s\nabla\log p(c\mid x)$. That is the score of a density proportional to $p(x)\thinspace p(c\mid x)^s$. With $s>1$, points that clearly belong to the class are preferred.

**A common claim that is not correct.** People often say that guided sampling produces samples from $p(x)\thinspace p(c\mid x)^s$. It does not. The formula holds at each noise level separately. But if you first sharpen the data distribution and then add noise, you get something else than if you first add noise and then sharpen. So the densities at the different noise levels do not belong to one common process. Chidambaram et al. (2024) prove this for mixtures of simple distributions. They show that guidance pushes samples away from the other classes, to the outer side of their own class. With a large scale, small errors of the network can even push samples to places where there are no data. Bradley and Nakkiran (2024) describe guidance as normal denoising followed by a correction towards a sharper distribution. Kynkäänniemi et al. (2024) found that guidance hurts at high noise levels and does little at low ones. Using it only in the middle improved their results: the FID on ImageNet-512, where lower is better, fell from $1.81$ to $1.40$.

**The cost.** Each step needs two predictions. They can run together in one batch, but the amount of computation doubles. The same formula works for flow matching, with velocities in place of noise predictions.

The test has three overlapping classes and samples the third one. "Shift" is the distance of the mean of the samples from the centre of the class.

| Scale $s$ | Share nearest to the class centre | Spread (data: 0.5) | Shift |
| --- | --- | --- | --- |
| 0 | 0.208 | 0.871 | 1.24 |
| 1 | 0.911 | 0.504 | 0.06 |
| 3 | 1.000 | 0.348 | 0.46 |
| 7 | 1.000 | 0.443 | 0.65 |

For real data of this class the share is $0.934$, so $s=1$ is close to the truth. With $s=3$ all samples are clearly in the class, but they are less varied, and they have moved away from the other two classes. This agrees with the analysis: guidance does not simply collect samples around the centre. With $s=7$ the shift is larger still. The spread does not fall any further, but rises again. We did not study why in this example.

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

A **GAN** (generative adversarial network) has two networks that play against each other. The **generator** $G$ turns random noise $z$ into a sample $G(z)$. The **discriminator** $D$ sees a sample and estimates the probability that it is real. The discriminator is trained to increase $\log D(x)$ for real samples $x$ and $\log(1-D(G(z)))$ for generated ones. The generator wants to fool it.

The generator could try to decrease $\log(1-D(G(z)))$. But early in training the discriminator recognises every fake, $D(G(z))$ is close to 0, and this loss is almost flat. The generator then learns very slowly. The **non-saturating** loss increases $\log D(G(z))$ instead. It wants the same thing, but it has a strong gradient exactly when the generator is bad. Chapter 23 computes both gradients.

**Why the losses do not go down.** In ordinary training, one loss is made smaller. Here each player changes the problem of the other. The smallest example is the **Dirac-GAN** (Mescheder, Geiger and Nowozin, 2018). All real data are at the point 0. The generator has one parameter: it always produces the point $\theta$. The discriminator also has one parameter $\psi$ (psi) and gives a point $x$ the score $\psi x$. In the sign convention that we use here, a high score means "fake".

The generated point has the score $\psi\theta$. The discriminator wants to increase the function $f(\psi\theta)$ and the generator wants to decrease it, where $f(u)=-\log(1+e^{-u})$ is an increasing function with the slope $f'(0)=\frac12$. The derivative with respect to $\theta$ is $\psi f'(\psi\theta)$, and with respect to $\psi$ it is $\theta f'(\psi\theta)$. The game is at rest only at $\theta=\psi=0$. Then the generator is perfect, and the discriminator cannot tell anything apart.

Near this point we can use the slope $\frac12$ everywhere. One step of size $h$ for both players at the same time is then

```math
\theta\leftarrow\theta-\frac h2\psi,\qquad\psi\leftarrow\psi+\frac h2\theta .
```

**By hand.** Take $h=1$, to see it clearly, and start at $\theta=1$, $\psi=0$. The first step gives $(1,0.5)$, with the distance $\sqrt{1.25}=1.118$ from the goal. The second gives $(0.75,1)$, with the distance $1.25$. The third gives $(0.25,1.375)$, with the distance $1.40$. The point runs around the goal in a circle and moves *away* from it.

This happens for every step size. The new squared distance is

```math
\Big(\theta-\frac h2\psi\Big)^2+\Big(\psi+\frac h2\theta\Big)^2
=\Big(1+\frac{h^2}4\Big)(\theta^2+\psi^2),
```

because the two mixed terms $-h\theta\psi$ and $+h\theta\psi$ cancel. The factor is always larger than 1. A smaller learning rate makes it slower, but never makes it converge.

**Alternating updates** let the second player already see the new value of the first. Near the goal the points then stay on a closed curve: they neither run away nor arrive. In the language of matrices, the determinant of one step is 1, so areas are preserved.

**A penalty brings convergence.** The **R1 penalty** adds $\frac\gamma2\lVert\nabla_xD(x)\rVert^2$, measured on real data, to the loss of the discriminator. (This $\gamma$ is the strength of the penalty, not a discount.) It punishes a discriminator that is steep around the real data. In the example the score is $\psi x$, its slope is $\psi$, and the penalty is $\frac\gamma2\psi^2$. Its derivative adds the term $-h\gamma\psi$ to the update of $\psi$. This acts like friction. The circle becomes a spiral that leads to the goal, if the step size is small enough. Exercise 150.8 finds out how small.

This explains three habits in GAN training: alternating updates, a gradient penalty on real data, and separate learning rates for the two networks. It also explains why the losses alone say little about the quality of the samples.

In the test with $h=0.1$ and 500 steps from distance 1, simultaneous steps reach the distance $1.756$. (The rule for small distances predicts $1.867$. The real growth is slower because the slope of $f$ changes away from the goal.) Alternating steps end at $0.993$. With the penalty the distance falls to $6\times10^{-10}$. Then a small GAN learns the three clusters. It finds the shares $0.498$, $0.312$ and $0.189$, and 92 percent of its samples are closer than $0.75$ to a centre. This is one run. GAN results can change a lot with the random seed, so a real comparison needs several runs.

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

## Markov chain Monte Carlo

Suppose we know a density only up to a constant. We can say "this point is three times as likely as that one", but not how likely it is in total. This is normal in Bayesian statistics. **Markov chain Monte Carlo** can still draw samples. It walks from point to point, and the next point depends only on the present one. The rules are chosen so that in the long run the walk visits each region as often as it should.

### Metropolis–Hastings

Let $\pi(x)$ be the target density, known up to a constant. We are at $x$. Propose a new point $x'$, for example by adding a small random step. Accept it with the probability

```math
\min\Big(1,\frac{\pi(x')}{\pi(x)}\Big).
```

If the proposal is rejected, stay at $x$ and *count this point again*. A better point is always accepted. A worse one is accepted sometimes. The unknown constant cancels in the ratio.

**By hand.** There are two states, A with weight 1 and B with weight 3. The correct shares are $\frac14$ and $\frac34$. Always propose the other state. From A to B the ratio is 3, so we always go. From B to A it is $\frac13$, so we go in one of three cases. Suppose the shares are right at some moment. From A to B flows $\frac14\cdot1=\frac14$. From B to A flows $\frac34\cdot\frac13=\frac14$. Both flows are equal, so the shares stay right. This balance for every pair of points is called **detailed balance**.

If the proposal goes from $x$ to $x'$ more easily than back, we must correct for it. Let $q(x'\mid x)$ be the probability density of proposing $x'$ from $x$. The ratio becomes

```math
\frac{\pi(x')\thinspace q(x\mid x')}{\pi(x)\thinspace q(x'\mid x)} .
```

For symmetric steps the two $q$ are equal and cancel. The size of the steps matters. Tiny steps are almost always accepted, but the walk hardly moves. Huge steps are almost always rejected, and the walk stands still. Both give samples that are very similar to each other.

### Gibbs sampling

**Gibbs sampling** changes one coordinate at a time. It draws the new value from the exact distribution of this coordinate, given the present values of all others. No proposal is ever rejected.

Take two standard normal variables with the correlation $\rho$. If $x_2$ is known, then $x_1$ is normal with the mean $\rho x_2$ and the variance $1-\rho^2$. With $\rho=0.8$ and $x_2=1$, we draw $x_1$ with the mean $0.8$ and the variance $0.36$. Then we draw $x_2$ in the same way from the new $x_1$, and so on.

**How fast does it forget?** Follow one full round. First $x_2$ is made from the old $x_1$: it is $\rho x_1$ plus noise. Then the new $x_1$ is $\rho x_2$ plus noise, which is $\rho^2$ times the old $x_1$ plus noise. So the correlation between two successive values of $x_1$ is $\rho^2$, and after $k$ rounds it is $\rho^{2k}$.

Similar samples carry less information. The **effective sample size** says how many independent samples would give the same precision for the mean. For $n$ samples it is $n$ divided by $1+2(\rho^2+\rho^4+\rho^6+\cdots)$. The geometric series in the bracket adds up to $\rho^2/(1-\rho^2)$. So the divisor is $(1+\rho^2)/(1-\rho^2)$, and

```math
n_{\text{eff}}=n\thinspace\frac{1-\rho^2}{1+\rho^2} .
```

For $\rho=0.5$ this is $0.6n$. For $\rho=0.99$ it is $0.01n$: one hundred samples are worth one. The density is then a narrow diagonal ridge, and steps along the axes can only be tiny. The remedies are to draw both variables together, to rotate the coordinates, or to use another method, such as Hamiltonian Monte Carlo (Chapter 55).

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

```python
def metropolis(log_weight, start, step, n, seed):
    """Random-walk Metropolis for a one-dimensional density known up to a constant."""
    r_ = np.random.default_rng(seed); x, lw = start, log_weight(start); out, moved = np.empty(n), 0
    for i in range(n):
        x_new = x + step * r_.normal(); lw_new = log_weight(x_new)
        if math.log(1 - r_.random()) < lw_new - lw: x, lw, moved = x_new, lw_new, moved + 1
        out[i] = x                                              # a rejected step counts the old point again
    return out, moved / n

def lag_one(v): return np.corrcoef(v[:-1], v[1:])[0, 1]
for step_ in (0.1, 2.4, 50.0):
    mh_x, mh_rate = metropolis(lambda x: -(x - 1) ** 2 / 2 + 7.0, 1.0, step_, 100_000, 1514)   # the 7.0 is an arbitrary constant
    print("Metropolis step %.1f: accepted %.2f, neighbour correlation %.3f, mean %.2f, variance %.2f"
          % (step_, mh_rate, lag_one(mh_x), mh_x.mean(), mh_x.var()))
    if step_ == 2.4: assert abs(mh_x.mean() - 1) < 0.03 and abs(mh_x.var() - 1) < 0.04
```

The target is a normal density with mean 1 and variance 1, and each walk has 100,000 steps. With the tiny step $0.1$ the program accepts 97 percent of the proposals, but neighbouring samples have the correlation $0.995$. With the huge step 50 it accepts only 3 percent, and the correlation is $0.966$. With the step $2.4$ it accepts 44 percent, and the correlation is $0.627$. So a high acceptance rate is not a sign of a good sampler. All three walks have a mean and a variance close to 1, because they are long. With fewer steps, the first and the last would be much less reliable.

## Research directions, 2024–2026

**Less communication.** Local steps come from federated learning, where telephones train together. DiLoCo and Streaming DiLoCo bring them to the training of language models. The analysis above says when they should work: when the workers have similar data. How much difference is acceptable for large models is still an open question.

**Better pipelines.** Zero-bubble schedules and DualPipe use the exact dependencies inside the backward pass to fill idle time. A practical question remains: what should a schedule do if one connection becomes slow during the run?

**Understanding guidance.** Guidance is used almost everywhere, but it does not sample the distribution that is usually named. It is still open which distribution it does sample in realistic models, and how the scale should change with the noise level.

**Simpler reinforcement learning for language models.** GRPO works without a critic. Its followers discuss how to normalise a group, how to weight long and short answers, and what to do with groups in which all rewards are equal. Chapter 36 treats these variants.

## Interview questions with model answers

**"Data-parallel training on 64 GPUs gives a different loss curve from one GPU with the same global batch. Why?"** First I separate small from large differences. Tiny differences in the last digits are normal, because the sums are computed in another order, and they can grow slowly. A clear difference after one step is a bug. Then I check the usual causes. Are the local means weighted by the number of valid tokens? Is the gradient clipped after the all-reduce? Does batch normalisation use only the local examples? Do the workers get different data, and together the same data as the single GPU? Is the learning rate or the warmup tied to the number of workers? To find the cause, I give both programs the same batch and the same weights and compare the gradient of a single step.

**"Why is tensor parallelism kept inside a node and data parallelism across nodes?"** Tensor parallelism communicates inside every layer. A Transformer block needs two all-reduces forward and two backward, and the next operation cannot start before they finish. So it needs the fastest connection with the smallest delay, which exists inside a machine. Data parallelism only has to combine the gradients once per step. This can run in the background, while the backward pass works on the earlier layers. So it tolerates the slower network between machines.

**"How would you reduce the pipeline bubble?"** The idle part is $(p-1)/(m+p-1)$ for $p$ stages and $m$ micro-batches. So I can use more micro-batches, as long as the batch size and the memory allow it. I can use fewer stages and more tensor or data parallelism. I can give each device several smaller pieces of the model, which divides the bubble but needs more transfers. Or I can move the weight gradients into the idle slots, as zero-bubble schedules do. Before all this I check that the stages are balanced, because the slowest stage sets the speed.

**"Q-learning or SARSA?"** Q-learning uses the best next action in its target, so it learns the value of the best policy, even from data that another policy collected. That is good if I want to reuse old data. SARSA uses the next action that the agent really takes, so it learns the value of its own behaviour, including the exploration. If exploring is dangerous, SARSA learns the safer behaviour. With neural networks, Q-learning needs extra care. It combines three things that can make learning unstable together: function approximation, targets that use its own estimates, and data from another policy.

**"Why predict the noise rather than the clean image in a diffusion model?"** If I know the noisy image and the noise level, each of the two can be computed from the other. So the network could learn either. The difference is how the errors are weighted. The noise has the same scale at every step, so the simple squared error works well without any weights. At very high noise levels, this has a weakness. Computing the clean image means dividing by a small number, so a small error in the noise becomes a large error in the image. There it is better to predict the clean image or a mixture of both, called the velocity. Many modern models do that, with a weighting of the loss that fits.

**"Explain PPO. What does it improve over plain policy gradients?"** A plain policy gradient uses each batch once, because afterwards the policy has changed. PPO uses it for several updates. It weights each action by the ratio between its new and its old probability. That ratio becomes unreliable when the policies differ too much. So PPO takes the smaller of two numbers: the ratio times the advantage, and the same with the ratio cut to about $0.8$ to $1.2$. This removes the reward for moving further once an action has moved far enough in the wanted direction. It does not strictly limit the change of the policy, so I also watch the KL divergence. TRPO has a real constraint on this distance, but it is harder to implement. The advantages usually come from GAE, and an entropy bonus keeps the policy exploring.

## Hard interview questions with worked answers

**Q1. "Our asynchronous trainer was stable with 8 workers and diverges with 64 at the same learning rate. Why?"** With more workers, more updates happen between reading the parameters and applying the gradient. If all workers are equally fast, the delay is about the number of the other workers, so 7 with 8 workers and 63 with 64.

In a direction with the curvature $h$, the rule $x_{t+1}=x_t-\eta hx_{t-\tau}$ is stable only if $\eta h$ is smaller than $2\sin(\pi/(2(2\tau+1)))$. For $\tau=7$ this is $0.209$. For $\tau=63$ it is $0.0247$, about 8.5 times smaller. The directions with the largest curvature diverge first.

I would measure the delay, because slow workers can have a much larger one. Then I would reduce the learning rate with the delay, throw away gradients that are too old, or change to synchronous training. The formula is for a quadratic function, so I take it as a guide and not as the exact limit.

**Q2. "We added top-1-percent gradient sparsification and training stops at a worse loss. Why, and what fixes it?"** At the best point only the *average* gradient is zero. The gradients of the single workers are not. If each worker sends only its largest entries, the average of these messages is usually not zero, and the parameters are pushed away. A smaller learning rate does not remove this.

The repair is error feedback. Each worker keeps what it did not send and adds it to its next message. Then nothing is lost, only delayed, and the error shrinks with the learning rate. I would check that the memory is really kept between steps, that it is saved in checkpoints, and that it contains the learning rate in the right place if the learning rate changes.

I would also measure whether it is worth it. If the communication was already hidden behind the backward pass, sparsification only adds the cost of finding the largest entries.

**Q3. "We train with DiLoCo-style local steps on data sharded by language. Which $H$, and what goes wrong if it is too large?"** With data split by language, each worker walks towards the best model for its own language. The more local steps $H$, the further they separate. For quadratic losses I can compute where training ends. With $H=1$ it is the true best point. For very large $H$ it is the plain average of the workers' own best points, which ignores how steep each loss is.

So first I would mix the languages over the workers, if the rules for the data allow it. Then $H$ can be much larger. I would choose the smallest $H$ that makes communication cheap enough. If a round of 100 steps takes 100 seconds and the exchange takes 5, a larger $H$ gains almost nothing. Finally I would compare several values of $H$ with a synchronous run on a small model, and look at each language separately, because the average can hide a language that gets worse.

**Q4. "Gradient clipping behaves differently on 64 GPUs than on one, although the loss is the same at step 0."** I suspect that every GPU clips its own gradient before the all-reduce. A local gradient is noisier than the average and therefore usually longer. So it is clipped more often. Clipping also changes the weights in the average, so even the direction can change. With the gradients $4$ and $-2$ and the threshold 1, the right update is $1$, but local clipping gives $0$.

The right order is: reduce, compute the global norm, clip, update. If the gradient is sharded, each GPU has only a part. Then I add the *squared* norms of the parts over the GPUs and take the root at the end. To confirm it, I log the norm before clipping. With the same batch it must be the same on 1 and 64 GPUs, up to rounding.

**Q5. "Raising the guidance scale makes images more faithful to the prompt but oversaturated and less diverse. Explain and propose fixes."** Guidance takes the difference between the predictions with and without the prompt and multiplies it by $s$. This difference points to where the prompt is recognised more easily. With $s>1$ the samples move to clear, typical cases, so there is less variety. They are also pushed away from everything that does not fit the prompt, to the outer side of the class. If $s$ is large, the prediction is far from anything the network learned. Numbers then leave the usual range, and that shows as too strong colours.

I would use a smaller scale, or apply guidance only at the middle noise levels. I could also rescale the guided prediction to the usual size of the conditional one. I would measure faithfulness and variety separately, because a single score can hide the exchange between them. I would not say that guidance samples from $p(x)\thinspace p(c\mid x)^s$, because this is not true.

**Q6. "The GAN's losses oscillate and never settle. Is that a bug?"** Not necessarily. Each network changes the problem of the other. In the smallest example, one parameter for each player, the point runs around the solution in a circle. With simultaneous steps the distance grows by the factor $\sqrt{1+h^2/4}$ in every step, for every step size $h$. With alternating steps it stays about the same.

To make it settle, one needs damping, for example a penalty on the slope of the discriminator at real data. I would not judge the generator by the losses. I would look at samples and measure quality and variety. A real warning sign is a discriminator that wins completely, or samples that all look alike.

**Q7. "Tabular Q-learning with a learning rate of 0.1 stops improving at a noticeable error. Why?"** The targets are random. With a constant step, each new target moves the entry by a tenth of the difference, forever. So the entry jumps around the right value. For independent targets with variance $\sigma^2$ the variance of the entry is $\sigma^2\alpha/(2-\alpha)$. With $\alpha=0.1$ the standard deviation is $0.23\sigma$. To halve the error, I need a step about four times smaller.

A better choice is a step that shrinks with the number of visits $n$ of this pair, such as $1/n^{0.7}$. A step of $1/n$ also converges, but it can be very slow if the discount is close to 1, because old, bad targets keep too much weight. And I check that every pair is still visited, since no step size helps an entry that is never updated.

**Q8. "How would you cut a pipeline bubble of about 20 percent without more micro-batches?"** With 8 stages and 32 micro-batches the idle time is $7/32=21.9$ percent of the useful time, or $17.9$ percent of the total. If I give each device 4 smaller pieces of the model, the idle time is divided by 4, so $5.5$ percent of the useful time. This costs four times as many transfers. A zero-bubble schedule computes weight gradients in the idle slots. It needs a little more memory and a way to undo an update that was made too early. Or I use 4 stages and twice as much tensor or data parallelism, which gives $3/32=9.4$ percent. I would measure all of them, because the extra communication can be more expensive than the bubble.

## Exercises

**Exercise 150.1.** With $p=8$ pipeline stages, how many micro-batches are needed to keep the bubble below 10 percent? What memory does 1F1B need compared with GPipe for that $m$?

*Solution.* The idle part must be below one tenth: $7/(m+7)<0.1$. Multiply by $m+7$ and divide by $0.1$: $70< m+7$, so $m>63$. The smallest number is $m=64$. In GPipe the first stage stores the activations of all 64 micro-batches. In 1F1B it stores at most 8 sets, one for each stage.

**Exercise 150.2.** A 70-billion-parameter model is trained with mixed-precision Adam on 512 GPUs with ZeRO stage 3. How much model state does each GPU hold, and what dominates the remaining memory?

*Solution.* Mixed-precision Adam needs 16 bytes per parameter: 2 for the weight, 2 for the gradient, 4 for the master weight and 8 for the two averages. That is $16\cdot70\times10^9=1.12\times10^{12}$ bytes. Divided over 512 GPUs it is $2.19$ GB each. The rest of the memory is mostly filled by the activations, and by the full weights of the layer that is being used. Activation checkpointing reduces the activations: it stores only some of them and computes the others again. Splitting the layers or the sequence over several devices helps too.

**Exercise 150.3.** Show that a state-dependent baseline leaves the policy gradient unbiased.

*Solution.* Fix a state $s$ and take the expected value over the action. Write it as a sum: $`\sum_a\pi_\theta(a\mid s)\thinspace b(s)\nabla\log\pi_\theta(a\mid s)`$. The baseline is the same number for every action, so it moves in front of the sum. Now use $\nabla\log\pi=\nabla\pi/\pi$. The probability cancels, and $`b(s)\sum_a\nabla\pi_\theta(a\mid s)`$ remains. The gradient of a sum is the sum of the gradients, so this is $b(s)$ times the gradient of $`\sum_a\pi_\theta(a\mid s)=1`$, which is zero. If $b$ depended on the action, it could not be moved in front of the sum, and the argument would fail.

**Exercise 150.4.** Derive $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ from $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\varepsilon_t$.

*Solution.* Show it step by step from $t-1$ to $t$. For $t=1$ the formula is the definition of the first step, because $\bar\alpha_1=\alpha_1$. Now suppose it holds for $t-1$, with the noise $\varepsilon'$. Insert it into the next step:

```math
x_t=\sqrt{\alpha_t\bar\alpha_{t-1}}\thinspace x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\thinspace\varepsilon'+\sqrt{\beta_t}\thinspace\varepsilon_t .
```

The first factor is $\sqrt{\bar\alpha_t}$. The two noises are independent and normal with mean 0, so their sum is normal, and the variances add: $\alpha_t(1-\bar\alpha_{t-1})+1-\alpha_t=1-\bar\alpha_t$. So the sum of the two noises can be written as $\sqrt{1-\bar\alpha_t}\thinspace\varepsilon$ with one standard normal $\varepsilon$.

**Exercise 150.5.** Derive the stability threshold of $x_{t+1}=x_t-\alpha x_{t-\tau}$ and evaluate it for $\tau=1$ and $\tau=2$.

*Solution.* Insert $x_t=z^t$ and divide by $z^{t-\tau}$. This gives $\alpha=z^\tau(1-z)$. At the border of stability $z$ has the length 1, so $z=e^{i\theta}$. The number $1-e^{i\theta}$ has the length $2\sin(\theta/2)$ and the angle $\theta/2-\pi/2$. Multiplying by $z^\tau$ adds the angle $\tau\theta$. Since $\alpha$ is a positive number, the total angle is zero: $(\tau+\frac12)\theta=\frac\pi2$. The length then gives the limit $2\sin(\pi/(2(2\tau+1)))$. For $\tau=1$ it is $2\sin30^\circ=1$. For $\tau=2$ it is $2\sin18^\circ=0.618$. (This is the golden ratio minus 1.)

**Exercise 150.6.** Show that with error feedback $\tilde w_{t+1}=\tilde w_t-\eta\bar g(w_t)$ for $\tilde w=w-\bar e$, whatever the compressor.

*Solution.* Write the two updates below each other. The parameters change by $w_{t+1}=w_t-\bar c_t$. The remainder changes by $\bar e_{t+1}=\eta\bar g(w_t)+\bar e_t-\bar c_t$. Subtract the second from the first. The messages $\bar c_t$ cancel, and $w_{t+1}-\bar e_{t+1}=(w_t-\bar e_t)-\eta\bar g(w_t)$ remains. We never used how the message was made, so this holds for every compressor. The compressor matters only for the size of the remainder. If the remainder grew without limit, the equation would still be true, but it would not help.

**Exercise 150.7.** For local gradient descent on quadratics, show that $H=1$ recovers the minimiser of the average loss and find the limit as $H\to\infty$ when $\eta<2/\lambda_{\max}(A_i)$ for all $i$.

*Solution.* For $H=1$ we have $I-M_i=\eta A_i$. So $I-\bar M=\frac\eta P\sum_iA_i$, and the formula becomes $`\big(\frac\eta P\sum_iA_i\big)^{-1}\frac\eta P\sum_iA_ic_i`$. The factors $\eta/P$ cancel. What remains is $`w_1=\big(\sum_iA_i\big)^{-1}\sum_iA_ic_i`$. This is the best common point, because the sum of the gradients $\sum_iA_i(w-c_i)$ is zero exactly there.

For large $H$, look at one direction in which the loss of a worker has the curvature $\lambda$. The factor is $(1-\eta\lambda)^H$. For $0<\eta\lambda<2$ the number in the bracket lies between $-1$ and 1, so its powers go to zero. All $M_i$ disappear, and the formula becomes the plain average $\frac1P\sum_ic_i$. This needs positive curvature in every direction.

**Exercise 150.8.** Compute the eigenvalues of the linearised Dirac-GAN with R1 penalty $\gamma$, and the condition on the step $h$ for simultaneous gradient steps to converge.

*Solution.* Near the goal, one step adds $h$ times the matrix $`J=\begin{pmatrix}0&-\frac12\cr \frac12&-\gamma\end{pmatrix}`$ applied to $(\theta,\psi)$. Its eigenvalues $\lambda$ solve $\lambda(\lambda+\gamma)+\frac14=0$, so $\lambda=-\frac\gamma2\pm\sqrt{\frac{\gamma^2}4-\frac14}$. One step multiplies the part in each eigendirection by $1+h\lambda$. The method converges if both of these numbers have a length below 1.

For $\gamma<1$ the root is imaginary, and the point moves in a spiral. The real part is $-\gamma/2$, and $\lvert\lambda\rvert^2$ is the product of the two eigenvalues, which is $\frac14$. So

```math
\lvert1+h\lambda\rvert^2=1-h\gamma+\frac{h^2}4 .
```

This is below 1 exactly for $h<4\gamma$. For $\gamma=0$ no step size works, as the text found. For $\gamma\ge1$ both eigenvalues are real and negative, and the condition is $h<2/\lvert\lambda\rvert$ for the one with the larger absolute value, $\frac\gamma2+\sqrt{\frac{\gamma^2}4-\frac14}$. For a very large $\gamma$ this is about $h<2/\gamma$. So a penalty that is too strong also forces small steps.

**Exercise 150.9.** With $p=8$ stages and $m=32$ micro-batches, compute the 1F1B bubble as a fraction of the total time and of the ideal time, and the same with interleaving $v=4$.

*Solution.* Without interleaving, the idle time is as long as 7 micro-batches, and the useful time is as long as 32. Compared with the total it is $7/39=17.9$ percent, and compared with the useful time it is $7/32=21.9$ percent. With $v=4$ the idle time is only a quarter, $7/4=1.75$ micro-batches. Compared with the useful time that is $1.75/32=5.5$ percent, and compared with the total it is $1.75/33.75=5.2$ percent.

**Exercise 150.10.** A model runs on four pipeline stages with eight micro-batches. Each stage takes 2 ms for a forward pass and 4 ms for a backward pass. A set of saved activations for one micro-batch on the first stage takes 750 MiB, where one MiB is $2^{20}$ bytes. After reserving space for parameters and temporary buffers, the first device has 3,500 MiB available for those activations. Can GPipe or 1F1B run within that budget? If the last stage is changed and its backward pass takes 5 ms, can you still use the same elapsed-time estimate?

*Solution.* One micro-batch keeps a stage busy for $2+4=6$ ms. Eight of them need 48 ms. Filling and emptying the pipeline adds $(4-1)\cdot6=18$ ms, so the step takes 66 ms, without the time for transfers. The first stage stores $8\cdot750=6{,}000$ MiB with GPipe and at most $4\cdot750=3{,}000$ MiB with 1F1B. Only 1F1B fits into 3,500 MiB, with 500 MiB left.

If the last stage needs 5 ms for its backward pass, the formula is no longer valid, because it assumes equal stages. The last stage alone is now busy for $8\cdot(2+5)=56$ ms, and the others sometimes wait for it. The right tool is a simulation of all operations with the real times, like the one in the text.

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

### More practice, from easy to hard

Some of these exercises follow questions that are published as interview questions. Exercise 150.14 follows part of a question that the page reports for a [software engineer interview at NVIDIA](https://prachub.com/interview-questions/explain-optimization-and-tensor-vs-pipeline-parallelism). Exercise 150.15 follows one reported for a [machine learning engineer interview at XPeng](https://prachub.com/interview-questions/explain-ppo-and-transformer-basics). Exercise 150.23 follows one reported for a [software engineer interview at Anthropic](https://prachub.com/interview-questions/debug-a-grpo-training-loop-and-explain-ratios). Exercise 150.21 is based on an [article about preparing for GRPO questions](https://prachub.com/resources/grpo-interview-what-happens-to-a-grpo-update-when-every-completion-gets-the-same-reward). We cannot check who really asked them. The wording, the numbers, the planted errors and all solutions here are ours.

**Exercise 150.11 (easy).** An agent goes from state 1 to state 2 with reward 0, and then to the end with reward 10. There is only one action in each state. Start with the table at zero and use $\gamma=1$ and $\alpha=0.5$. Compute the table after each of three episodes. What goes wrong if the program uses a stored value of 4 for the state after the end?

*Solution.* In episode 1 the first target is $0+0=0$, so $Q(1)$ stays 0. The second target is 10, so $Q(2)=5$. In episode 2, $Q(1)=0+0.5\cdot5=2.5$ and $Q(2)=5+0.5\cdot5=7.5$. In episode 3, $Q(1)=2.5+0.5(7.5-2.5)=5$ and $Q(2)=8.75$. The reward travels backwards, one state per episode. Both values approach 10.

With the wrong target $10+4=14$, both values would approach 14. Nothing crashes, and the learning curve looks normal. A test with one step and a known reward finds this at once.

**Exercise 150.12 (easy).** Four workers are connected with 50 GB/s and a latency of 10 microseconds. How long does a ring all-reduce take for 2 GB, and how long for 4 kB? Which part of the time matters in each case?

*Solution.* A ring with 4 workers has $2\cdot3=6$ steps, so the latency part is 60 microseconds in both cases. It sends $2\cdot\frac34=1.5$ times the data. For 2 GB that is 3 GB, which takes $3/50=0.06$ s, or 60 ms. The latency is one part in a thousand of this. For 4 kB it is 6 kB, which takes $0.12$ microseconds. Now almost all the time is latency. So one should not send a thousand small gradients one after the other. Put them into one message.

**Exercise 150.13 (easy to medium).** One worker has the gradient $(1,4,3)$ in every step. The learning rate is $0.5$ and it sends only the largest entry, with error feedback. Write down the messages and remainders of three steps. Check that nothing was lost. When will the first entry be sent?

*Solution.* Every step adds $(0.5,2,1.5)$. Step 1 sends the 2 and keeps $(0.5,0,1.5)$. Step 2 has $(1,2,3)$, sends the 3 and keeps $(1,2,0)$. Step 3 has $(1.5,4,1.5)$, sends the 4 and keeps $(1.5,0,1.5)$. In total $(0,6,3)$ was sent and $(1.5,0,1.5)$ is waiting. The sum is $(1.5,6,4.5)$, which is three times $(0.5,2,1.5)$.

Continue. Step 4 has $(2,2,3)$, sends the 3 and keeps $(2,2,0)$. Step 5 has $(2.5,4,1.5)$, sends the 4 and keeps $(2.5,0,1.5)$. In step 6 the worker has $(3,2,3)$, so the first entry has now grown as large as the largest one. Even a small entry is sent sooner or later, because it grows while it waits.

**Exercise 150.14 (medium).** Compare tensor and pipeline parallelism. What is split? What is communicated, and when? What limits each one? A model with 80 layers has to run on 32 GPUs in 4 machines with 8 GPUs each. Which layout would you try first?

*Solution.* Tensor parallelism splits the matrices *inside* a layer, so all devices work on the same tokens at the same time. After attention and after the feed-forward block the partial results are added with an all-reduce, in the forward and in the backward pass. The limit is this communication, because it happens in every layer and the devices wait for it. With more devices, each one computes less but the waiting stays.

Pipeline parallelism splits the *list* of layers. Each device sends the activations at its last layer to the next device, and gradients come back. These are simple messages between two neighbours and much less data. The limits are the bubble, unequal stages, and the memory for micro-batches that are on the way.

For the example I would first use tensor parallelism with 8 GPUs inside each machine, where the connection is fast, and a pipeline of 4 stages with 20 layers each across the machines. With 16 micro-batches the bubble is $3/19=15.8$ percent of the total time, and with 32 it is $3/35=8.6$ percent. The first stage also has the embedding and the last one the output layer and the loss, so equal numbers of layers may not mean equal times. I would measure the stages and move layers. If the model already fits on 16 GPUs, I would run two copies with data parallelism in place of a longer pipeline.

**Exercise 150.15 (medium).** A piece of experience has the rewards $0,1$ and the critic's values $0.5,0.4$. Then a time limit stops the episode in a state with the value $0.8$. Use $\gamma=0.5$ and $\lambda=0.5$. Compute the TD errors, the advantages and the targets for the critic. What changes if the episode had really ended? The second action had the log probability $-1.2$ and now has $-0.8$. What does PPO with $\epsilon=0.2$ do with it?

*Solution.* Start from the end. $\delta_1=1+0.5\cdot0.8-0.4=1$ and $\delta_0=0+0.5\cdot0.4-0.5=-0.3$. So $A_1=1$ and $A_0=-0.3+0.25\cdot1=-0.05$. The targets for the critic are $A+V$: $0.45$ and $1.4$.

If the episode had really ended, the value $0.8$ would be replaced by 0. Then $\delta_1=A_1=0.6$ and $A_0=-0.3+0.25\cdot0.6=-0.15$. A program that treats a time limit as a real end teaches the agent that the last states are worse than they are.

The ratio is $e^{-0.8+1.2}=e^{0.4}=1.49$. The advantage is positive and the ratio is above $1.2$, so the minimum is $1.2\cdot1$, a constant. This action gives no gradient any more. PPO has pushed it far enough for this batch.

**Exercise 150.16 (medium).** Take the two workers of the text, $f_1(w)=\frac12w^2$ and $f_2(w)=\frac32(w-4)^2$, with the learning rate $0.25$. Where does local SGD with $H=3$ stop? Then replace the second loss by $\frac12(w-4)^2$. Show that now every $H$ gives the right answer. What does this tell you?

*Solution.* The factors are $M_1=0.75^3=0.4219$ and $M_2=0.25^3=0.0156$, with the mean $0.2188$. The sum of the formula is $\frac12(1-0.0156)\cdot4=1.9688$. Dividing by $1-0.2188=0.7812$ gives $2.52$. The true answer is 3, and $H=2$ gave $2.73$.

With equal steepness both factors are the same number $M$. The formula becomes $\frac{1}{1-M}\cdot\frac12(1-M)\cdot4=2$. The factor cancels, and 2 is the best common point, whatever $H$ is. So different best points alone do not cause the error for quadratic losses. The error appears when the losses also have different *shapes*. The workers still separate during a round, but in this special case their errors cancel in the average.

**Exercise 150.17 (medium).** Let all data together have a standard normal distribution, with mean 0 and variance 1. Let one class have the mean 1 and the variance $0.5$. Compute the density that belongs to the guided score with the scale $s$, at the noise level zero. What happens to its mean and its variance for $s=0,1,3$ and for very large $s$?

*Solution.* The score of a normal density with mean $m$ and variance $v$ is $-(x-m)/v$. Without the condition it is $-x$, and with it $-2(x-1)$. The guided score is

```math
-x+s\big(-2x+2+x\big)=-(1+s)x+2s=-(1+s)\Big(x-\frac{2s}{1+s}\Big).
```

This is the score of a normal density with the mean $2s/(1+s)$ and the variance $1/(1+s)$. For $s=0$ we get 0 and 1, all the data. For $s=1$ we get 1 and $0.5$, the class. For $s=3$ we get $1.5$ and $0.25$: narrower, and beyond the centre of the class. For very large $s$ the mean goes to 2 and the variance to 0. So even with perfect scores, guidance moves the samples away from the other data and reduces the variety. Remember that a real sampler does not exactly produce this density, because the scores at the higher noise levels do not fit to it.

**Exercise 150.18 (medium).** A training job on 16 GPUs stops making progress. There is no error message, and most GPUs show full use. How can this happen, and how do you find the cause?

*Solution.* A collective operation waits until *every* rank takes part. If one rank does not come, all others wait forever, and waiting can look like work in the display. Typical causes are these. One rank has one batch less and has left the loop. One rank skipped a step because its loss was not finite, and it decided this alone. Only rank 0 computes a validation loss or saves a checkpoint, and this contains a collective operation. Two ranks call the operations in a different order. Or one process has crashed, for example because its memory was full.

To find it, I print the call stack of every process and compare: which rank is at another line? I log a counter of steps and collectives for every rank and look for the first difference. I set a timeout, so that a hang becomes an error with a message. The repair is a rule: every decision that changes the sequence of collectives must be taken together. For example, all ranks add up a flag "my loss is not finite", and all skip if the sum is not zero.

**Exercise 150.19 (medium).** Two data centres train a model with $10^9$ parameters. They are connected with 1 gigabit per second. A local step takes 1 second. For one exchange, 4 bytes per parameter must pass through the connection. What part of the time is useful with $H=1$, $H=100$ and $H=500$? What changes with 1 byte per parameter? What do these numbers not tell you?

*Solution.* One gigabit per second is $0.125$ GB/s. The 4 GB need 32 seconds. With $H=1$ the useful part is $1/33=3$ percent. With $H=100$ it is $100/132=76$ percent, and with $H=500$ it is $500/532=94$ percent. With 1 byte the exchange takes 8 seconds, and $H=100$ already gives $100/108=93$ percent. If the exchange runs in the background while the next round computes, the waiting can disappear completely, but the received change is then older.

These numbers say nothing about quality. More local steps can make every step less useful. What counts is the time until a given validation loss is reached.

**Exercise 150.20 (medium to hard).** A colleague writes a Metropolis sampler and stores a point only when a proposal is *accepted*. Test the program with two states that have the weights 1 and 3, and always propose the other state. Which shares does it report? Then consider positive numbers $x$ with a proposal $x'=xe^{\sigma z}$, where $z$ is standard normal. Why is it wrong to accept with $\min(1,\pi(x')/\pi(x))$, and what is right?

*Solution.* If only accepted points are stored, every stored point is the other state. The list is A, B, A, B, and both shares are $\frac12$. The right shares are $\frac14$ and $\frac34$. The chain must stay in state B for a while, and exactly this staying was thrown away. So a rejected proposal must store the old point again.

In the second part the proposal is symmetric for $\log x$, but not for $x$. The density of $x'$ is the normal density of $\log x'$, divided by $x'$, because an interval of length $dx'$ corresponds to an interval of length $dx'/x'$ on the logarithmic scale. So $q(x'\mid x)$ contains $1/x'$, and the reverse $q(x\mid x')$ contains $1/x$. The normal parts are equal. The quotient is $q(x\mid x')/q(x'\mid x)=x'/x$. The right acceptance probability is $\min\big(1,\frac{\pi(x')\thinspace x'}{\pi(x)\thinspace x}\big)$. Without the correction, the sampler draws from the density proportional to $\pi(x)/x$, so small values come too often. The code shows it for $\pi(x)=xe^{-x}$, which has the mean 2. The wrong program samples from $e^{-x}$, which has the mean 1.

```python
def positive_sampler(corrected, n=200_000, sigma=1.5, seed=1515):
    r_ = np.random.default_rng(seed); x, total = 1.0, 0.0
    log_pi = lambda v: math.log(v) - v
    for _ in range(n):
        x_new = x * math.exp(sigma * r_.normal())
        log_ratio = log_pi(x_new) - log_pi(x) + (math.log(x_new / x) if corrected else 0.0)
        if math.log(1 - r_.random()) < log_ratio: x = x_new
        total += x
    return total / n

ps_right, ps_wrong = positive_sampler(True), positive_sampler(False)
assert abs(ps_right - 2) < 0.06 and abs(ps_wrong - 1) < 0.06
print("Metropolis-Hastings on positive numbers: mean %.3f with the correction (true 2), %.3f without" % (ps_right, ps_wrong))
```

**Exercise 150.21 (hard).** In GRPO, a group has four answers with the rewards $0,0,1,1$ and the lengths $2,2,1,3$ tokens. (a) Compute the advantages. (b) The policy has not changed yet. What is the value of the loss if you average over all tokens? Is there a gradient? (c) How much weight does each answer get in the gradient with an average over all tokens, and how much if you first average inside each answer? (d) A second group has the rewards $1,1,1,1$ and also 8 tokens. What changes if you divide by the tokens of both groups?

*Solution.* (a) The mean and the standard deviation are both $0.5$, so the advantages are $-1,-1,1,1$.

(b) All ratios are 1, so each token contributes its advantage. The sum is $-2-2+1+3=0$, and the loss is 0. But there *is* a gradient. The derivative of the ratio with respect to the new log probability is 1 at this point, so each token of answer $i$ has the derivative $-A_i/8$. The value of this loss does not show whether training works. Watch the reward, the ratios and the KL divergence.

(c) With an average over tokens, each token has the weight $\frac18$, so the answers have the weights $\frac28,\frac28,\frac18,\frac38$. The long right answer counts three times as much as the short right one. With an average inside each answer first, every answer has the weight $\frac14$, and one token of the short answer counts three times as much as one of the long answer. Both are used, and they are different objectives. The choice can change how the length of the answers develops. You must state it and compare like with like.

(d) All advantages of the second group are 0, so it adds nothing to the numerator. But its 8 tokens double the denominator, and the gradient is half as large. If many groups are all right or all wrong, the updates become small, with or without this division. Many programs keep such groups but log how many there are. Others remove them and sample new prompts, which changes the distribution of the training prompts. With AdamW, a constant factor of the gradient hardly changes the step, but a factor that varies from batch to batch does.

**Exercise 150.22 (hard).** A **variational autoencoder** (VAE) has an encoder, which turns a data point $x$ into a normal distribution of a hidden variable $z$, and a decoder, which turns $z$ back into $x$. Its loss is a squared error plus the KL divergence between the encoder's distribution $N(\mu,\sigma^2)$ and $N(0,1)$, which is $\frac12(\mu^2+\sigma^2-1-\log\sigma^2)$. (a) Let $x=3$, $\mu=1$, $\sigma=0.5$ and the decoder be $\hat x=2z$. Draw $\varepsilon=0.4$. Compute the loss with the squared error $\frac12(x-\hat x)^2$ and its gradients for $\mu$ and $\sigma$. (b) Write and train a VAE for one-dimensional data with a linear encoder and a linear decoder, and compare it with the exact solution.

*Solution.* (a) We cannot differentiate through "draw a random number". So write $z=\mu+\sigma\varepsilon$ with $\varepsilon$ from $N(0,1)$. The randomness is now outside, and $z$ depends smoothly on $\mu$ and $\sigma$. This is the **reparameterisation trick**. Here $z=1+0.5\cdot0.4=1.2$ and $\hat x=2.4$. The squared error part is $\frac12\cdot0.6^2=0.18$. The KL part is $\frac12(1+0.25-1+1.3863)=0.8181$. The loss is $0.998$.

The derivative of the error part with respect to $z$ is $(\hat x-x)\cdot2=-1.2$. With respect to $\mu$ it is the same, because $dz/d\mu=1$. With respect to $\sigma$ it is $-1.2\cdot0.4=-0.48$. The KL part has the derivatives $\mu=1$ and $\sigma-1/\sigma=0.5-2=-1.5$. Together they are $-0.2$ for $\mu$ and $-1.98$ for $\sigma$.

(b) Let the data be $x=2+1.5z+0.5\varepsilon$, with independent standard normal $z$ and $\varepsilon$. So the mean is 2 and the variance is $2.25+0.25=2.5$. The decoder has the mean $wz+b$ and the fixed standard deviation $0.5$. Then the squared error must be divided by $2\cdot0.25$. The best decoder reproduces the data variance: $w^2+0.25=2.5$, so $w=\pm1.5$, and $b=2$. The sign cannot be known, because $z$ and $-z$ are equally good.

The exact distribution of $z$ for a given $x$ follows by adding precisions, as in the reverse step of diffusion. The prior gives the precision 1, and the data give $w^2/0.25=9$. The variance is therefore $\frac1{10}$, and the mean is $\frac1{10}\cdot\frac{w}{0.25}(x-2)=0.6(x-2)$ for $w=1.5$. A linear encoder can represent this exactly, so the VAE can reach the true optimum. A typical mistake is to average the squared error over the entries of $x$ but not to scale the KL part in the same way. This changes their balance.

```python
def vae_by_hand():
    mu, sigma = torch.tensor(1.0, requires_grad=True), torch.tensor(0.5, requires_grad=True)
    z = mu + sigma * 0.4
    value = 0.5 * (3 - 2 * z) ** 2 + 0.5 * (mu ** 2 + sigma ** 2 - 1 - torch.log(sigma ** 2)); value.backward()
    assert np.allclose([value.item(), mu.grad.item(), sigma.grad.item()], [0.9981, -0.2, -1.98], atol=1e-4)

def train_linear_vae(updates=6000):
    gen = torch.Generator().manual_seed(1516)
    par = torch.tensor([0.3, 0.0, 0.3, 0.0, 0.0], requires_grad=True)      # w, b, encoder slope, encoder offset, log variance
    opt_ = torch.optim.Adam([par], lr=0.01)
    for _ in range(updates):
        x_ = 2 + 1.5 * torch.randn(1024, generator=gen) + 0.5 * torch.randn(1024, generator=gen)
        w_, b_, slope, off, logvar = par
        mu = slope * x_ + off
        z = mu + (0.5 * logvar).exp() * torch.randn(1024, generator=gen)   # the random part does not depend on the parameters
        err = (x_ - w_ * z - b_) ** 2 / (2 * 0.25)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar)
        loss_ = (err + kl).mean(); opt_.zero_grad(); loss_.backward(); opt_.step()
    w_, b_, slope, off, logvar = par.tolist()
    return abs(w_), b_, abs(slope), math.exp(logvar)

vae_by_hand(); vae_fit = train_linear_vae()
assert np.allclose(vae_fit, [1.5, 2.0, 0.6, 0.1], atol=[0.08, 0.1, 0.04, 0.02])
print("linear VAE: |w| %.3f (1.5), b %.3f (2), encoder slope %.3f (0.6), variance %.3f (0.1)" % vae_fit)
```

**Exercise 150.23 (hard).** Someone wrote this loss for GRPO. The tensor `logits` has the shape (prompts, answers, length, vocabulary), `tokens` has (prompts, answers, length) and `rewards` has (prompts, answers). The rewards rise at first and then training becomes unstable. Find the errors, explain what each one does, and write a correct version with tests. When is the ratio 1, and when not?

```text
for epoch in range(4):
    logp     = logits(model).log_softmax(-1).gather(-1, tokens[..., None])[..., 0]
    logp_old = logits(model).log_softmax(-1).gather(-1, tokens[..., None])[..., 0].detach()
    adv      = (rewards - rewards.mean(1)) / rewards.std(1)
    ratio    = (logp - logp_old).exp()
    loss     = -torch.min(ratio * adv[..., None], ratio.clamp(0.8, 1.2) * adv[..., None]).mean()
    step(loss)
```

*Solution.* There are five errors.

*The old policy moves.* `logp_old` is computed again in each epoch with the present model. So the ratio is always exactly 1, the clipping never acts, and nothing holds the policy back. The old log probabilities must be saved once, when the answers are generated. You find this error by logging the ratio: if it is still 1 after the first update, something is wrong.

*The shift is missing.* The output at position $t$ predicts the token at position $t+1$. The code asks how likely the model thinks the token is that it has just read. Use the outputs without the last one, and the tokens without the first one.

*There is no mask.* Prompt and padding tokens are trained as if the model had written them. The mean also divides by them.

*The mean has the wrong shape.* `rewards.mean(1)` has the shape (prompts). The subtraction then lines it up with the *answers*. If the two numbers differ, the program crashes. If they are equal, it runs and subtracts the mean of a wrong prompt. Use `keepdim=True`. A test with equal numbers of prompts and answers would hide a crash, so also test unequal ones.

*There is no protection for equal rewards.* The standard deviation is then 0, and $0/0$ gives NaN, which destroys all parameters in one step.

The ratio must be 1 for every token before the first update, if the same program computes both numbers with the same weights. After that it moves away from 1, by design, because we update several times. Before the first update it can also differ for technical reasons: another program generated the answers, with other rounding, with weights that were not updated in time, or with a temperature that is not part of the training computation. Small random differences are harmless. A systematic one must be repaired.

```python
def grpo_loss(logits, tokens, logp_old, rewards, answer_mask, clip=0.2):
    """logits (P, G, L, V); tokens, answer_mask (P, G, L), the mask is 1 on generated tokens; logp_old (P, G, L-1); rewards (P, G)."""
    if logp_old.requires_grad: raise ValueError("logp_old must be saved data")
    logp = logits[:, :, :-1].log_softmax(-1).gather(-1, tokens[:, :, 1:, None])[..., 0]     # output t predicts token t+1
    adv = group_advantages(rewards)[..., None].expand_as(logp)
    return clipped_policy_loss(logp, logp_old, adv, answer_mask[:, :, 1:].float(), clip), logp

def test_grpo_loss():
    gen = torch.Generator().manual_seed(1517); P_, G_, L_, V_ = 2, 4, 6, 7                   # unequal sizes on purpose
    logits = torch.randn(P_, G_, L_, V_, generator=gen, dtype=torch.float64).requires_grad_(True)
    tokens = torch.randint(V_, (P_, G_, L_), generator=gen)
    mask = torch.zeros(P_, G_, L_); mask[:, :, 2:5] = 1                                     # 2 prompt tokens, 3 answer tokens, 1 padding
    rewards = torch.tensor([[0., 0., 1., 1.], [1., 1., 1., 1.]], dtype=torch.float64)       # second prompt: all equal
    old = torch.stack([logits.detach()[:, :, t].log_softmax(-1).gather(-1, tokens[:, :, t + 1, None])[..., 0]
                       for t in range(L_ - 1)], -1)                                          # written in a second way
    loss_, new = grpo_loss(logits, tokens, old, rewards, mask)
    assert torch.allclose((new - old).exp(), torch.ones_like(old)) and abs(loss_.item()) < 1e-6
    loss_.backward(); size = logits.grad.abs().sum(-1)                                       # which outputs are trained?
    assert (size[0, :, 1:4] > 0).all() and size[0, :, [0, 4, 5]].sum() == 0                  # outputs 1..3 predict tokens 2..4
    assert size[1].max() < 1e-12 and torch.isfinite(logits.grad).all()                       # equal rewards: no signal, no NaN
    with torch.no_grad():                                                                    # a small step helps good answers
        after = grpo_loss(logits - 0.5 * logits.grad, tokens, old, rewards, mask)[1] - old
    gain = (after * mask[:, :, 1:]).sum(-1)[0]; assert (gain[2:] > 0).all() and (gain[:2] < 0).all()

test_grpo_loss(); print("GRPO loss: shift, mask, equal rewards and direction of the update ok")
```

The last test is the most useful one. After a small step the rewarded answers must be more likely and the others less likely. A wrong sign does not pass it.

### Check the small calculations of this chapter

This block recomputes the numbers of the hand examples in the text and the exercises.

```python
def check_hand_numbers():
    near = lambda a, b, tol=6e-4: np.testing.assert_allclose(a, b, atol=tol, rtol=0)
    # parallel training
    x_ = np.array([1., 2, 3, 4]); g_ = (x_ - 2) * x_
    near([g_.mean(), g_[:2].mean(), g_[2:].mean(), (g_[0] + g_[1:].mean()) / 2], [2.5, -.5, 5.5, 1.333])
    relu = lambda z: np.maximum(z, 0); X_, A_, B_ = np.array([1., 2]), np.array([[1., -1], [.5, 1]]), np.array([2., 3])
    near([relu(X_ @ A_) @ B_, sum(relu(X_[i] * A_[i]) for i in range(2)) @ B_], [7, 10])
    near([3 / 11, 3 / 35, 7 / 39, 7 / 32, 7 / 128, 3 / 32, 3 / 19], [.273, .086, .179, .219, .055, .094, .158])
    near([7 * b for b in (16, 4 + 12 / 64, 2 + 14 / 64, 16 / 64)], [112, 29.3, 15.5, 1.75], .04)
    ring = lambda p, n, bw, lat: (2 * (p - 1) * lat, 2 * (p - 1) / p * n / bw)
    near(np.array(ring(1024, 1e9, 1e11, 5e-6)) * 1e3, [10.2, 20.0], .04); near(np.array(ring(4, 2e9, 5e10, 1e-5)) * 1e3, [.06, 60])
    # compression, local steps, delays
    def feedback(v, n):
        e_, sent = np.zeros(len(v)), np.zeros(len(v)); log_ = []
        for _ in range(n):
            q = e_ + v; k = q.argmax(); c_ = np.zeros(len(v)); c_[k] = q[k]; e_ = q - c_; sent += c_; log_.append((k, q[k]))
        return sent, e_, log_
    s_, e_, _ = feedback(np.array([3., 2]), 3); near(s_, [9, 4]); near(e_, [0, 2])
    s_, e_, _ = feedback(np.array([.5, 2, 1.5]), 3); near(s_, [0, 6, 3]); near(e_, [1.5, 0, 1.5])
    near(feedback(np.array([.5, 2, 1.5]), 5)[1], [2.5, 0, 1.5])
    def stop(H_, a2=3.0):
        w_ = 3.0
        for _ in range(3000): w_ = (.75 ** H_ * w_ + 4 + (1 - .25 * a2) ** H_ * (w_ - 4)) / 2
        return w_
    near([stop(1), stop(2), stop(3), stop(60), stop(1, 1.0), stop(5, 1.0)], [3, 2.727, 2.52, 2, 2, 2])
    seq = [1, 1]
    for _ in range(6): seq.append(seq[-1] - seq[-2])
    assert seq == [1, 1, 0, -1, -1, 0, 1, 1]
    near([2 * math.sin(math.pi / (2 * (2 * d + 1))) for d in (0, 1, 4, 7, 16, 63)], [2, 1, .347, .209, .095, .0247])
    near([1 / 33, 100 / 132, 500 / 532, 100 / 108], [.03, .758, .94, .926])
    # reinforcement learning
    near([2 + .5 * (1 + .9 * 5 - 2), 2 + .5 * (1 + .9 * 1 - 2), math.sqrt(.1 / 1.9)], [3.75, 1.95, .229])
    q1 = q2 = 0.0
    for _ in range(3): q1, q2 = q1 + .5 * (q2 - q1), q2 + .5 * (10 - q2)
    near([q1, q2], [5, 8.75]); near([(3 - 2.5) / 2, .25 * (6 - 5)], [.25, .25])
    near(gae([0, 1], [.5, .4], .8, False, .5, .5), [-.05, 1]); near(gae([0, 1], [.5, .4], .8, True, .5, .5), [-.15, .6]); near(math.exp(.4), 1.492)
    # generative models
    near([.8 * 2 + .6 * .5, .25 * .36 + .75, 1 - .64 * .25, .75 * .36 / .84], [1.9, .84, .84, .3214])
    x0h = (1.9 - .6 * .5) / .8; near([x0h, .96 * x0h + .28 * .5, .2 + 3 * .3], [2, 2.06, 1.1])
    al, ab1, v0, n0 = .25, .64, 2.0, .5; ab2 = al * ab1; xt_ = math.sqrt(ab2) * v0 + math.sqrt(1 - ab2) * n0   # reverse mean, two ways
    tb_ = (1 - ab1) / (1 - ab2) * (1 - al)
    near(tb_ * (math.sqrt(al) / (1 - al) * xt_ + math.sqrt(ab1) / (1 - ab1) * v0), (xt_ - (1 - al) / math.sqrt(1 - ab2) * n0) / math.sqrt(al), 1e-9)
    a_, b_ = 1.0, 0.0; want = [(1, .5), (.75, 1), (.25, 1.375)]
    for w_ in want: a_, b_ = a_ - b_ / 2, b_ + a_ / 2; near([a_, b_], w_)
    near([math.hypot(1, .5), math.hypot(.75, 1), math.hypot(.25, 1.375)], [1.118, 1.25, 1.3975]); near((1 + .01 / 4) ** 250, 1.867)
    near([.75 / 1.25, (1 - .99 ** 2) / (1 + .99 ** 2)], [.6, .01005])

check_hand_numbers(); print("all small examples agree")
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

For the sections on PPO, GRPO, DDIM, flow matching and variational autoencoders: John Schulman et al., "High-dimensional continuous control using generalized advantage estimation" (ICLR 2016) and "Proximal policy optimization algorithms" (arXiv:1707.06347, 2017); Zhihong Shao et al., "DeepSeekMath" (arXiv:2402.03300, 2024), for GRPO; Jiaming Song, Chenlin Meng and Stefano Ermon, "Denoising diffusion implicit models" (ICLR 2021); Yaron Lipman et al., "Flow matching for generative modeling" (ICLR 2023); Diederik Kingma and Max Welling, "Auto-encoding variational Bayes" (ICLR 2014). Chapters 22, 24, 29 and 36 treat them in full.
